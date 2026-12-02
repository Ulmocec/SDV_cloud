import numpy as np
import pandas as pd
import streamlit as st

import data

st.set_page_config(page_title="Steam ↔ Twitch", page_icon="🔗", layout="wide")
NB = data.NB_FORET

st.title("🔗 Un jeu populaire sur Steam passe-t-il sur Twitch ?")
st.markdown(
    "On compare l'activité des jeux sur **Steam** (nombre de joueurs, classement) et leur présence sur "
    "**Twitch** (le streaming). Deux questions : un jeu **entrera-t-il dans le top 20 de Twitch** le mois "
    "prochain ? Et, s'il y est, **combien de spectateurs** va-t-il attirer ?"
)
st.warning(
    "**À savoir sur les données Twitch** : elles ne contiennent que les 20 plus gros streams de chaque jour. "
    "Un jeu absent n'est donc pas « ignoré » : il n'a simplement jamais été assez gros pour entrer dans ce "
    "classement. On parle ainsi de *présence dans le top 20*, et non d'audience totale."
)

metrics = data.get("metrics", NB)
data.require(metrics, "02_foret_steam_twitch")
imp = data.get("importance", NB)
curves = data.get("curves", NB)
pv = data.get("predictions_visibility", NB)
pi = data.get("predictions_intensity", NB)
runs = data.get("runs", NB)
run = runs.iloc[0] if not runs.empty else None
hasard = None if run is None else float(run["prevalence_test"]) * 100

if run is not None:
    k = st.columns(4)
    k[0].metric("Mois pour apprendre", data.months_label(run["mois_train"]))
    k[1].metric("Mois pour tester", data.months_label(run["mois_test"]),
                help="Mois que le modèle n'a jamais vus : il doit les prédire à partir du mois précédent.")
    k[2].metric("Jeux Steam présents sur Twitch", f"{hasard:.1f} %",
                help="Part des jeux suivis sur Steam qui entrent dans le top 20 Twitch un mois donné (mois de test).")
    k[3].metric("Jeux du top 20 observés (test)", f"{int(run['n_visibles_test_etape2']):,}")

tab_cons, tab_pres, tab_aud, tab_jeux, tab_how = st.tabs([
    "Le constat", "Entrera-t-il sur Twitch ?", "Combien de spectateurs ?", "Explorer les jeux",
    "Comment ça marche"])

# --- Le constat ----------------------------------------------------------------
with tab_cons:
    st.markdown("**Plus un jeu est joué sur Steam, plus il a de chances d'être sur Twitch le mois suivant ?**")
    dec = curves[curves["graphique"] == "visibilite_par_decile"]
    if not dec.empty:
        st.bar_chart(dec.assign(Groupe=dec["x"].astype(int).astype(str).str.zfill(2))
                     .set_index("Groupe")["y"].rename("% de jeux présents sur Twitch"))
        st.caption("Les jeux sont répartis en 10 groupes selon leur nombre de joueurs Steam le mois précédent : "
                   "groupe 01 = les moins joués, groupe 10 = les plus joués. "
                   "Chaque barre indique la part de ces jeux présents dans le top 20 Twitch le mois suivant.")
    st.markdown("**Les jeux les plus joués sont-ils aussi les plus regardés ?**")
    expl = metrics[metrics["etape"] == "exploration"][["modele", "valeur"]]
    if not expl.empty:
        noms = {
            "Steam(M) vs Twitch(M)": "Le même mois : joueurs Steam et spectateurs Twitch",
            "Steam(M-1) -> Twitch(M)": "Joueurs Steam d'un mois → spectateurs Twitch du mois suivant",
            "Twitch(M-1) -> Steam(M)": "Spectateurs Twitch d'un mois → joueurs Steam du mois suivant",
        }
        tableau = pd.DataFrame({
            "Relation étudiée": expl["modele"].map(noms).fillna(expl["modele"]),
            "Force du lien": expl["valeur"].map(data.strength_label),
            "Indice (de -1 à 1)": expl["valeur"].round(2),
        })
        st.dataframe(tableau)
        st.caption("Indice : 0 = aucun lien, 1 = les jeux les plus joués sont toujours les plus regardés. "
                   "Calculé uniquement sur les jeux présents des deux côtés, sur 6 mois : "
                   "cela montre un lien, pas une cause (Steam peut nourrir Twitch, et inversement).")

# --- Entrera-t-il sur Twitch ? --------------------------------------------------
with tab_pres:
    st.markdown("**Peut-on deviner, d'un mois sur l'autre, quels jeux entreront dans le top 20 Twitch ?**")
    vis = metrics[(metrics["etape"] == "visibilite") & (metrics["metrique"] == "précision@k")
                  & (metrics["modele"] == "Random Forest")]
    vals = {data.scenario_key(v): float(x) * 100 for v, x in zip(vis["variables"], vis["valeur"])}
    a, b, c = vals.get("A"), vals.get("B"), vals.get("C")

    chart = {}
    if hasard is not None:
        chart["1. Au hasard"] = hasard
    for i, key in enumerate("ABC", start=2):
        if vals.get(key) is not None:
            chart[f"{i}. {data.SCENARIOS[key]}"] = vals[key]
    if chart:
        st.markdown("**Parmi les jeux que le modèle désigne comme « futurs jeux du top 20 », "
                    "quelle part y entre vraiment ?** (mois de test)")
        st.bar_chart(pd.Series(chart, name="% de bonnes prédictions"))
        st.caption("On demande au modèle de désigner autant de jeux qu'il y en a eu réellement dans le top 20, "
                   "puis on compte combien il en a trouvé. Le premier repère montre ce que donnerait un tirage au sort.")

    if None not in (a, b, hasard):
        phrase = (f"En s'appuyant sur l'activité Steam du mois précédent, le modèle a raison **{b:.0f} %** du temps, "
                  f"contre **{a:.0f} %** avec les seules caractéristiques du jeu et **{hasard:.0f} %** au hasard. ")
        if b - a >= 5:
            phrase += "L'activité Steam aide donc **nettement** à anticiper l'arrivée d'un jeu sur Twitch. "
        elif b - a >= 1:
            phrase += "L'activité Steam aide donc **un peu** à anticiper l'arrivée d'un jeu sur Twitch. "
        else:
            phrase += "L'activité Steam n'apporte donc **pas d'information supplémentaire** utile. "
        if c is not None and c - b >= 5:
            phrase += (f"Savoir si le jeu était déjà sur Twitch le mois précédent aide encore plus (**{c:.0f} %**) : "
                       "un jeu présent un mois a de fortes chances de l'être le suivant.")
        st.info(phrase)

    st.markdown("**Ce qui pèse le plus dans la décision du modèle** (activité Steam + caractéristiques du jeu)")
    d = imp[(imp["etape"] == "visibilite") & (imp["type"] == "permutation")].copy()
    d["poids"] = d["valeur"].clip(lower=0)
    if d["poids"].sum() > 0:
        d["Information"] = d["variable"].map(data.pretty_variable)
        d["Poids (%)"] = d["poids"] / d["poids"].sum() * 100
        n = st.slider("Nombre d'informations affichées", 5, 15, 8, key="n_pres")
        st.bar_chart(d.nlargest(n, "Poids (%)").set_index("Information")["Poids (%)"])
        st.caption("Poids relatif de chaque information : plus la barre est haute, plus le modèle s'en sert pour décider. "
                   "Les genres, plateformes et thèmes sont regroupés.")
    else:
        st.info("Aucune information ne ressort nettement.")

# --- Combien de spectateurs ? ---------------------------------------------------
with tab_aud:
    st.info("Cette partie ne concerne que les jeux **déjà dans le top 20 Twitch** : elle ne dit rien des jeux "
            "qui n'y entrent jamais.")
    inten = metrics[metrics["etape"] == "intensite"]
    rf = inten[inten["modele"] == "Random Forest"]
    r2 = {data.scenario_key(v): x for v, x in zip(rf[rf["metrique"] == "R2"]["variables"],
                                                  rf[rf["metrique"] == "R2"]["valeur"])}
    mae = {data.scenario_key(v): x for v, x in zip(rf[rf["metrique"] == "MAE"]["variables"],
                                                   rf[rf["metrique"] == "MAE"]["valeur"])}
    base_r2 = data.metric_value(metrics, etape="intensite", modele="Baseline (moyenne)", metrique="R2")
    base_mae = data.metric_value(metrics, etape="intensite", modele="Baseline (moyenne)", metrique="MAE")

    if not rf.empty:
        k = st.columns(2)
        if mae.get("B") is not None:
            k[0].metric("Erreur typique du modèle (audience)", f"× {np.exp(mae['B']):.1f}",
                        help="Facteur moyen entre l'audience estimée et la réalité, dans un sens ou dans l'autre. "
                             "Exemple : × 2 = 1 000 spectateurs réels sont estimés entre 500 et 2 000.")
        if base_mae is not None:
            k[1].metric("Erreur typique sans modèle", f"× {np.exp(base_mae):.1f}",
                        help="Erreur si l'on donnait à tous les jeux l'audience moyenne.")

        serie = {}
        if base_r2 is not None:
            serie["1. Sans modèle"] = data.percent_explained(base_r2)
        for i, key in enumerate("ABC", start=2):
            if r2.get(key) is not None:
                serie[f"{i}. {data.SCENARIOS[key]}"] = data.percent_explained(r2[key])
        st.markdown("**Part des différences d'audience entre jeux que le modèle sait expliquer**")
        st.bar_chart(pd.Series(serie, name="% expliqué"))
        st.caption("0 % : aucun intérêt ; 100 % : estimation parfaite. Comparaison selon les informations fournies au modèle.")
    else:
        st.info("Pas de résultats pour cette partie.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Audience réelle et audience estimée**")
        if pi.empty:
            st.info("Pas d'estimations enregistrées.")
        else:
            st.scatter_chart(pi.rename(columns={"log_viewers_predits": "Audience estimée (échelle log)",
                                                "log_viewers_reels": "Audience réelle (échelle log)"}),
                             x="Audience estimée (échelle log)", y="Audience réelle (échelle log)")
            st.caption("Échelle logarithmique : chaque cran correspond à une audience multipliée. "
                       "Plus les points s'alignent en diagonale, plus l'estimation est juste.")
    with c2:
        st.markdown("**Ce qui pèse le plus dans l'estimation**")
        d = imp[(imp["etape"] == "intensite") & (imp["type"] == "permutation")].copy()
        d["poids"] = d["valeur"].clip(lower=0)
        if d["poids"].sum() > 0:
            d["Information"] = d["variable"].map(data.pretty_variable)
            d["Poids (%)"] = d["poids"] / d["poids"].sum() * 100
            st.bar_chart(d.nlargest(8, "Poids (%)").set_index("Information")["Poids (%)"])
            st.caption("Poids relatif de chaque information dans l'estimation.")
        else:
            st.info("Aucune information ne ressort nettement.")

    if not pi.empty:
        st.markdown("**Les audiences les plus surprenantes**")
        t = pi.copy()
        t["facteur"] = np.exp((t["log_viewers_reels"] - t["log_viewers_predits"]).abs())
        t["Mois"] = t["month_key"].map(data.month_label)
        st.dataframe(t.sort_values("facteur", ascending=False).head(15).rename(columns={
            "game_name": "Jeu", "viewers_reels": "Audience réelle", "viewers_predits": "Audience estimée",
            "facteur": "Écart (facteur)"})[["Jeu", "Mois", "Audience réelle", "Audience estimée", "Écart (facteur)"]].round(1))

# --- Explorer les jeux ----------------------------------------------------------
with tab_jeux:
    st.markdown("**Le classement du modèle, jeu par jeu, sur les mois de test**")
    if pv.empty:
        st.info("Pas de scores enregistrés.")
    else:
        options = {data.SCENARIOS[key]: f"score_{key}" for key in "ABC"}
        c1, c2, c3 = st.columns(3)
        mois = sorted(pv["month_key"].unique())
        mois_choisi = c1.selectbox("Mois", mois, format_func=data.month_label)
        info = c2.selectbox("Informations utilisées par le modèle", list(options), index=1)
        filtre = c3.selectbox("Jeux affichés", ["Tous", "Réellement sur Twitch ce mois-là", "Pas sur Twitch ce mois-là"])
        d = pv[pv["month_key"] == mois_choisi].copy()
        if filtre.startswith("Réellement"):
            d = d[d["on_twitch"] == 1]
        elif filtre.startswith("Pas"):
            d = d[d["on_twitch"] == 0]
        col = options[info]
        recherche = st.text_input("Rechercher un jeu", value="")
        if recherche:
            d = d[d["game_name"].astype(str).str.contains(recherche, case=False, na=False)]
        d = d.sort_values(col, ascending=False).head(100)
        d["Sur Twitch ce mois-là ?"] = d["on_twitch"].map({1: "oui", 0: "non"})
        if d.empty:
            st.info("Aucun jeu ne correspond à ces filtres.")
        else:
            st.dataframe(d.rename(columns={
                "game_name": "Jeu", col: "Score du modèle",
                "steam_mean_players_lag1": "Joueurs Steam moyens (mois précédent)",
                "steam_best_rank_lag1": "Meilleur rang Steam (mois précédent)",
            })[["Jeu", "Score du modèle", "Sur Twitch ce mois-là ?",
                "Joueurs Steam moyens (mois précédent)", "Meilleur rang Steam (mois précédent)"]].round(3))
            st.caption("Le score sert à classer les jeux : plus il est élevé, plus le modèle pense que le jeu "
                       "entrera dans le top 20 Twitch. Ce n'est pas un pourcentage de chances. 100 lignes au plus.")

# --- Comment ça marche ----------------------------------------------------------
with tab_how:
    apprentissage = "" if run is None else f" ({data.months_label(run['mois_train'])})"
    test = "les derniers mois" if run is None else f"les mois de test ({data.months_label(run['mois_test'])})"
    st.markdown(
        f"""
1. **Le principe** : pour chaque jeu suivi sur Steam, on regarde ce qu'il faisait le **mois précédent**
   (nombre de joueurs, classement, ancienneté, genre, prix...) et on cherche à **anticiper le mois suivant** sur Twitch.
2. **Deux questions, dans l'ordre** :
   - le jeu entrera-t-il dans le top 20 de Twitch ce mois-ci ?
   - s'il y est, avec combien de spectateurs ?
3. **Trois niveaux d'information comparés** : les caractéristiques du jeu seules, puis avec l'activité Steam du mois
   précédent, puis avec en plus sa présence sur Twitch le mois précédent. Cela permet de mesurer ce que Steam
   apporte réellement.
4. **Comment on vérifie** : le modèle apprend sur les premiers mois{apprentissage}, puis est testé sur {test}, qu'il n'a
   jamais vus. Il prédit donc l'avenir à partir du passé.
5. **Limites** :
   - seulement 6 mois de données, donc pas de saisonnalité et des résultats qui peuvent varier ;
   - Twitch ne montre que le top 20 quotidien : l'audience des petits jeux est invisible ;
   - les jeux hors Steam (beaucoup de gros jeux gratuits) ne sont pas dans l'analyse ;
   - ces résultats montrent des liens, pas des causes : un streamer peut aussi faire exploser un jeu sur Steam.
"""
    )
