import streamlit as st

import data

st.set_page_config(page_title="Jeux à surveiller", page_icon="🔭", layout="wide")
NB = data.NB_FORET

st.title("🔭 Jeux à surveiller le mois prochain")

fc = data.get("forecast", NB)
data.require(fc, "02_foret_steam_twitch")
metrics = data.get("metrics", NB)

mois = int(fc["mois_prevu"].iloc[0])
st.markdown(
    f"Classement des jeux les plus susceptibles d'entrer dans le **top 20 Twitch en {data.month_label(mois)}**, "
    "à partir de leur activité Steam du dernier mois observé (Random Forest, jeu de variables B, "
    "réentraîné sur tous les mois disponibles)."
)

pr_b = data.metric_value(metrics, "B.", etape="visibilite", metrique="PR-AUC", modele="Random Forest")
pr_rand = data.metric_value(metrics, etape="visibilite", metrique="PR-AUC", modele="Aléatoire")
prec_k = data.metric_value(metrics, "B.", etape="visibilite", metrique="précision@k", modele="Random Forest")
k = st.columns(3)
k[0].metric("PR-AUC du modèle (test passé)", data.fmt(pr_b))
k[1].metric("PR-AUC d'un modèle aléatoire", data.fmt(pr_rand))
k[2].metric("précision@k (test passé)", data.fmt(prec_k))
st.caption("Fiabilité mesurée sur les mois de test déjà observés. La prévision du mois à venir n'est pas "
           "vérifiable tant que les données Twitch de ce mois n'existent pas.")

c1, c2, c3 = st.columns(3)
masquer = c1.checkbox("Masquer les jeux déjà visibles le mois précédent", value=True)
n = c2.slider("Nombre de jeux", 10, 100, 25)
recherche = c3.text_input("Rechercher un jeu", value="")

d = fc.copy()
if masquer:
    d = d[d["visible_mois_precedent"] == 0]
if recherche:
    d = d[d["game_name"].astype(str).str.contains(recherche, case=False, na=False)]
d = d.sort_values("score_visibilite", ascending=False)

if d.empty:
    st.info("Aucun jeu ne correspond à ces filtres.")
else:
    top = d.head(n)
    st.bar_chart(top.set_index("game_name")["score_visibilite"])
    st.dataframe(top.assign(visible_mois_precedent=top["visible_mois_precedent"].map({1: "oui", 0: "non"}))[
        ["game_name", "score_visibilite", "steam_mean_players_last", "visible_mois_precedent"]]
        .rename(columns={"steam_mean_players_last": "joueurs_steam_moyens_dernier_mois"}).round(3))

st.warning("Ce classement repose sur 6 mois de données et sur un top 20 Twitch censuré : "
           "il signale des jeux dont le profil Steam ressemble à celui de jeux devenus visibles, "
           "il ne prédit pas un succès.")
