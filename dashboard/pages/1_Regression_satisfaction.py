import numpy as np
import pandas as pd
import streamlit as st

import data

st.set_page_config(page_title="Satisfaction des jeux", page_icon="⭐", layout="wide")
NB = data.NB_REGRESSION

st.title("⭐ Qu'est-ce qui fait qu'un jeu Steam est bien noté ?")
st.markdown(
    "Pour chaque jeu, on regarde la **part d'avis positifs** laissés par les joueurs "
    "(85 % = 85 avis positifs sur 100). On cherche ensuite si des informations connues à l'avance "
    "(prix, genre, ancienneté, plateformes, thèmes...) permettent de **deviner cette note**."
)

metrics = data.get("metrics", NB)
data.require(metrics, "01_regression_satisfaction_steam")
imp = data.get("importance", NB)
preds = data.get("predictions_satisfaction", NB)
runs = data.get("runs", NB)

# --- Chiffres clés -------------------------------------------------------------
run = runs.iloc[0] if not runs.empty else None
best = None if run is None else str(run["meilleur_modele"])
if best is None:
    cand = metrics[(metrics["etape"] == "satisfaction") & (metrics["split"] == "test")
                   & (metrics["metrique"] == "R2") & (metrics["modele"] != "Baseline (moyenne)")]
    best = None if cand.empty else str(cand.loc[cand["valeur"].idxmax(), "modele"])


def test_metric(model, metric):
    return data.metric_value(metrics, etape="satisfaction", split="test", modele=model, metrique=metric)


explained = data.percent_explained(test_metric(best, "R2"))
mae_model = test_metric(best, "MAE")
mae_base = test_metric("Baseline (moyenne)", "MAE")
mae_model = None if mae_model is None else mae_model * 100
mae_base = None if mae_base is None else mae_base * 100

k = st.columns(4)
if run is not None:
    k[0].metric("Jeux analysés", f"{int(run['n_jeux']):,}",
                help=f"Jeux Steam ayant au moins {int(run['min_reviews'])} avis.")
k[1].metric("Différences de note expliquées", "n.d." if explained is None else f"{explained:.0f} %",
            help="Part des écarts de note entre les jeux que le modèle sait expliquer. "
                 "0 % : aucun intérêt ; 100 % : prédiction parfaite.")
k[2].metric("Erreur moyenne du modèle", "n.d." if mae_model is None else f"± {mae_model:.1f} points",
            delta=None if mae_model is None or mae_base is None else f"{mae_model - mae_base:+.1f} pt vs sans modèle",
            delta_color="inverse",
            help="Écart moyen entre la note prédite et la note réelle, en points de pourcentage d'avis positifs.")
k[3].metric("Erreur sans modèle", "n.d." if mae_base is None else f"± {mae_base:.1f} points",
            help="Erreur si l'on donnait à tous les jeux la même note : la note moyenne.")

if explained is not None and mae_model is not None and mae_base is not None:
    if explained < 10:
        niveau = ("un lien **faible** : la note d'un jeu dépend surtout de sa qualité propre, "
                  "que ces informations ne mesurent pas")
    elif explained < 30:
        niveau = ("un lien **modéré** : ces caractéristiques comptent, mais l'essentiel de la note vient d'ailleurs")
    else:
        niveau = "un lien **marqué** : ces caractéristiques racontent une bonne partie de l'histoire"
    st.info(
        f"**En bref** : en connaissant seulement ses caractéristiques, le modèle devine la note d'un jeu à "
        f"**± {mae_model:.1f} points** près en moyenne, contre ± {mae_base:.1f} points si l'on donnait la note "
        f"moyenne à tous les jeux. Il explique **{explained:.0f} %** des différences de notes : c'est {niveau}. "
        "(Seuils de lecture indicatifs : moins de 10 % faible, 10 à 30 % modéré, plus de 30 % marqué.)"
    )

tab_fact, tab_err, tab_play, tab_how = st.tabs(
    ["Ce qui joue sur la note", "Où le modèle se trompe", "Et le temps de jeu ?", "Comment ça marche"])

# --- Ce qui joue ---------------------------------------------------------------
with tab_fact:
    st.markdown("**Quelles caractéristiques vont de pair avec une meilleure (ou moins bonne) note ?**")
    d = imp[imp["type"] == "coefficient_lasso"].copy()
    d = d[d["valeur"] != 0]
    if d.empty:
        st.info("Aucune caractéristique n'a d'effet marqué sur la note.")
    else:
        d["Caractéristique"] = d["variable"].map(data.pretty_variable)
        d["effet"] = d["valeur"] * 100
        n = st.slider("Nombre de caractéristiques affichées", 5, 20, 10)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("🟢 **Associées à de meilleures notes**")
            pos = d[d["effet"] > 0].nlargest(n, "effet")
            if pos.empty:
                st.caption("Aucune.")
            else:
                st.bar_chart(pos.set_index("Caractéristique")["effet"].rename("Effet sur la note (points)"))
        with c2:
            st.markdown("🔴 **Associées à de moins bonnes notes**")
            neg = d[d["effet"] < 0].nsmallest(n, "effet")
            if neg.empty:
                st.caption("Aucune.")
            else:
                st.bar_chart(neg.set_index("Caractéristique")["effet"].rename("Effet sur la note (points)"))
        st.caption(
            "Lecture : une barre de +2 signifie qu'une variation typique de cette caractéristique va de pair "
            "avec environ +2 points d'avis positifs, les autres informations restant égales. "
            "Il s'agit d'**associations**, pas de causes : un jeu n'est pas mieux noté *parce que* il a "
            "cette caractéristique. Les caractéristiques sans effet notable sont masquées."
        )

# --- Où le modèle se trompe ----------------------------------------------------
with tab_err:
    if preds.empty:
        st.info("Pas de prédictions enregistrées.")
    else:
        min_rev = st.number_input("Ne garder que les jeux ayant au moins ce nombre d'avis",
                                  min_value=0, value=0, step=100)
        d = preds[preds["n_reviews"] >= min_rev].copy()
        if d.empty:
            st.info("Aucun jeu ne dépasse ce seuil.")
        else:
            d["Note réelle (%)"] = d["y_true"] * 100
            d["Note prédite (%)"] = d["y_pred"] * 100
            d["Écart (points)"] = d["Note prédite (%)"] - d["Note réelle (%)"]
            st.caption(f"{len(d):,} jeux que le modèle n'avait jamais vus pendant son apprentissage.")
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Note réelle et note prédite**")
                st.scatter_chart(d.sample(min(len(d), 2000), random_state=0),
                                 x="Note prédite (%)", y="Note réelle (%)")
                st.caption("Plus les points s'alignent en diagonale, plus le modèle est juste "
                           "(échantillon de 2 000 jeux au plus).")
            with c2:
                st.markdown("**De combien le modèle se trompe-t-il ?**")
                counts, edges = np.histogram(d["Écart (points)"], bins=30)
                hist = pd.Series(counts, index=np.round((edges[:-1] + edges[1:]) / 2, 1), name="Nombre de jeux")
                st.bar_chart(hist)
                st.caption("Écart en points entre note prédite et réelle : 0 = prédiction exacte, "
                           "négatif = le modèle voit trop bas, positif = trop haut.")
            st.markdown("**Les jeux qui l'ont le plus surpris**")
            pires = d.reindex(d["Écart (points)"].abs().sort_values(ascending=False).index).head(15)
            st.dataframe(pires.rename(columns={"game_name": "Jeu", "n_reviews": "Nombre d'avis"})[
                ["Jeu", "Nombre d'avis", "Note réelle (%)", "Note prédite (%)", "Écart (points)"]].round(1))

# --- Temps de jeu --------------------------------------------------------------
with tab_play:
    st.markdown("**Et si l'on tient aussi compte du temps de jeu moyen ?**")
    ext = metrics[(metrics["etape"] == "extension_temps_de_jeu") & (metrics["metrique"] == "R2")]
    ext = ext.set_index("variables")["valeur"]
    sans, avec = ext.get("Sans temps de jeu"), ext.get("Avec temps de jeu")
    c1, c2 = st.columns(2)
    c1.metric("Différences de note expliquées, sans le temps de jeu",
              "n.d." if sans is None else f"{data.percent_explained(sans):.0f} %")
    c2.metric("Différences de note expliquées, avec le temps de jeu",
              "n.d." if avec is None else f"{data.percent_explained(avec):.0f} %")
    st.caption("On joue plus longtemps aux jeux qu'on aime (le temps de jeu est une conséquence de la satisfaction), "
               "mais un jeu long donne aussi plus d'occasions de le noter. Les deux sens sont possibles : "
               "le temps de jeu n'est donc pas utilisé dans le modèle principal.")

# --- Comment ça marche ---------------------------------------------------------
with tab_how:
    n_jeux = "" if run is None else f" ({int(run['n_jeux']):,} jeux)"
    n_test = "les jeux restants" if run is None else f"les {int(run['n_test']):,} jeux restants"
    st.markdown(
        f"""
1. **Les jeux étudiés** : tous les jeux Steam de la base ayant reçu assez d'avis pour que leur note soit fiable{n_jeux}.
2. **Ce qu'on cherche à deviner** : la part d'avis positifs de chaque jeu.
3. **Ce qu'on utilise pour la deviner** : le prix et la gratuité, l'ancienneté, le nombre de DLC, une estimation du
   nombre de joueurs, les genres, les plateformes et les thèmes les plus courants.
   Les avis et la note des utilisateurs ne sont **pas** utilisés, sinon la réponse serait donnée d'avance.
4. **Comment on vérifie** : le modèle apprend sur environ 80 % des jeux, puis on le teste sur {n_test}, qu'il n'a
   jamais vus. Tous les résultats de cette page viennent de ce test.
5. **Limites** : les genres et thèmes sont déclarés par les éditeurs et les joueurs ; la taille de l'audience est
   une estimation par fourchette ; les résultats décrivent des associations, pas des causes.
"""
    )
