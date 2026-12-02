import streamlit as st

import data

st.set_page_config(page_title="Steam x Twitch : résultats ML", page_icon="🎮", layout="wide")

st.title("🎮 Steam ↔ Twitch : résultats des modèles")
st.markdown(
    "Ce dashboard présente les résultats de deux notebooks de machine learning construits "
    "sur la base `twitch_project` (6 mois de données Steam et Twitch)."
)

metrics = data.get("metrics")
data.require(metrics, "01_regression_satisfaction_steam ou 02_foret_steam_twitch")
runs_reg = data.get("runs", data.NB_REGRESSION)
runs_foret = data.get("runs", data.NB_FORET)

best_r2 = None
if not metrics.empty:
    sat = metrics[(metrics["etape"] == "satisfaction") & (metrics["split"] == "test")
                  & (metrics["metrique"] == "R2") & (metrics["modele"] != "Baseline (moyenne)")]
    best_r2 = None if sat.empty else sat.loc[sat["valeur"].idxmax()]

pr_b = data.metric_value(metrics, "B.", etape="visibilite", metrique="PR-AUC", modele="Random Forest")
pr_rand = data.metric_value(metrics, etape="visibilite", metrique="PR-AUC", modele="Aléatoire")
r2_int = data.metric_value(metrics, "B.", etape="intensite", metrique="R2", modele="Random Forest")

c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("⭐ Satisfaction (notebook 1)")
    st.metric("Meilleur R² sur le test", data.fmt(None if best_r2 is None else best_r2["valeur"]),
              help="Part de la variance du ratio d'avis positifs expliquée par les caractéristiques du jeu.")
    if best_r2 is not None:
        st.caption(f"Modèle : {best_r2['modele']}")
with c2:
    st.subheader("👁️ Visibilité Twitch (notebook 2)")
    st.metric("PR-AUC, Random Forest (Steam M-1)", data.fmt(pr_b),
              delta=None if pr_b is None or pr_rand is None else f"{pr_b - pr_rand:+.3f} vs hasard",
              help="À comparer au score d'un modèle aléatoire, égal à la part de jeux visibles.")
    st.caption(f"Hasard : {data.fmt(pr_rand)}")
with c3:
    st.subheader("📈 Intensité des viewers (notebook 2)")
    st.metric("R², Random Forest (Steam M-1)", data.fmt(r2_int),
              help="Uniquement sur les jeux déjà présents dans le top 20 Twitch.")

st.divider()
st.subheader("À lire avant d'interpréter les résultats")
st.markdown(
    """
- **Censure du top 20** : les données Twitch ne contiennent que les 20 plus gros streams de chaque jour.
  Un jeu absent n'a pas « zéro viewer » : il n'a jamais été assez gros pour entrer dans le top 20.
- **Deux étapes** : on prédit d'abord *si* un jeu devient visible, puis, *s'il l'est*, combien de viewers il attire.
  La seconde étape est conditionnelle à la visibilité.
- **6 mois seulement** : 5 transitions M-1 → M, un test sur les 2 derniers mois, pas de saisonnalité.
- **Association, pas causalité** : Steam peut nourrir Twitch, mais l'inverse est aussi possible.
"""
)

st.subheader("Pages")
st.markdown(
    "- **Régression : satisfaction** : performances, facteurs associés, erreurs du modèle.\n"
    "- **Forêt : Steam ↔ Twitch** : visibilité, intensité, importance des variables, exploration jeu par jeu.\n"
    "- **Jeux à surveiller** : classement des jeux les plus susceptibles d'entrer dans le top 20 le mois suivant."
)

if not runs_reg.empty or not runs_foret.empty:
    with st.expander("Détails des dernières exécutions"):
        if not runs_reg.empty:
            st.markdown("**Notebook 1 (régression)**")
            st.dataframe(runs_reg.drop(columns=["notebook"], errors="ignore"))
        if not runs_foret.empty:
            st.markdown("**Notebook 2 (forêt)**")
            st.dataframe(runs_foret.drop(columns=["notebook"], errors="ignore"))
