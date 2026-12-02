"""Accès aux résultats des modèles (collections ml_* de la base twitch_project)."""
from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

DB_NAME = "twitch_project"
NB_REGRESSION = "regression_satisfaction"
NB_FORET = "foret_steam_twitch"


def _mongo_uri():
    try:
        return st.secrets["MONGO_URI"]
    except Exception:
        return os.getenv("MONGO_URI")


@st.cache_data(ttl=600, show_spinner="Chargement des résultats...")
def _load(name: str, uri, data_dir) -> pd.DataFrame:
    collection = f"ml_{name}"
    if data_dir:  # mode local : exports JSON écrits par les notebooks (DATA_DIR)
        path = os.path.join(data_dir, "results", f"{collection}.json")
        if not os.path.exists(path):
            return pd.DataFrame()
        with open(path, encoding="utf-8") as f:
            return pd.DataFrame(json.load(f))
    from pymongo import MongoClient

    with MongoClient(uri, serverSelectionTimeoutMS=8000) as client:
        docs = list(client[DB_NAME][collection].find({}, {"_id": 0}))
    return pd.DataFrame(docs)


def get(name: str, notebook: str | None = None) -> pd.DataFrame:
    """Résultats d'une collection ml_<name>, éventuellement filtrés sur un notebook."""
    data_dir = os.getenv("DATA_DIR")
    uri = None if data_dir else _mongo_uri()
    if not data_dir and not uri:
        st.error("MONGO_URI introuvable. Renseigne-la dans .streamlit/secrets.toml "
                 "(ou dans les secrets de Streamlit Cloud).")
        st.stop()
    df = _load(name, uri, data_dir)
    if notebook and not df.empty:
        df = df[df["notebook"] == notebook]
    return df.reset_index(drop=True)


def require(df: pd.DataFrame, notebook_name: str) -> None:
    if df.empty:
        st.warning(f"Aucun résultat trouvé. Lance le notebook « {notebook_name} » "
                   "jusqu'à sa dernière cellule (enregistrement des résultats), puis recharge la page.")
        st.stop()


def metric_value(df: pd.DataFrame, variables_prefix: str | None = None, **conditions):
    """Valeur d'une métrique (première ligne correspondante) ou None."""
    if df.empty:
        return None
    m = df
    for col, val in conditions.items():
        m = m[m[col] == val]
    if variables_prefix is not None:
        m = m[m["variables"].astype(str).str.startswith(variables_prefix)]
    return None if m.empty else float(m["valeur"].iloc[0])


def fmt(value, digits: int = 3) -> str:
    return "n.d." if value is None else f"{value:.{digits}f}"


def month_label(month_key) -> str:
    month_key = int(month_key)
    return f"{month_key % 100:02d}/{month_key // 100}"


# --------------------------------------------------------------------------- #
# Vocabulaire grand public (pages 1 et 2)
# --------------------------------------------------------------------------- #
VARIABLE_LABELS = {
    "is_free": "Jeu gratuit",
    "log_price": "Prix",
    "age_years": "Ancienneté du jeu",
    "dlc_count": "Nombre de DLC (contenus additionnels)",
    "log_owners": "Nombre de joueurs possédant le jeu (estimé)",
    "n_genres": "Nombre de genres",
    "n_platforms": "Nombre de plateformes",
    "log_steam_mean_players_lag1": "Joueurs Steam moyens (mois précédent)",
    "log_steam_peak_lag1": "Pic de joueurs Steam (mois précédent)",
    "steam_mean_rank_lag1": "Rang Steam moyen (mois précédent)",
    "steam_best_rank_lag1": "Meilleur rang Steam (mois précédent)",
    "twitch_present_lag1": "Présent sur Twitch le mois précédent",
    "log_twitch_viewers_lag1": "Audience Twitch (mois précédent)",
    "genres (groupe)": "Genres",
    "plateformes (groupe)": "Plateformes",
    "tags (groupe)": "Thèmes (tags Steam)",
}

SCENARIOS = {
    "A": "Caractéristiques du jeu seules",
    "B": "+ activité Steam du mois précédent",
    "C": "+ présence sur Twitch du mois précédent",
}


def pretty_variable(name: str) -> str:
    """Nom lisible d'une variable (genre_xxx -> « Genre : Xxx », etc.)."""
    if name in VARIABLE_LABELS:
        return VARIABLE_LABELS[name]
    for prefix, label in (("genre_", "Genre : "), ("plat_", "Plateforme : "), ("tag_", "Thème : ")):
        if name.startswith(prefix):
            return label + name[len(prefix):].replace("_", " ").capitalize()
    return name


def scenario_key(variables) -> str:
    """'A. Jeu seul' -> 'A' ; '-' -> '-'."""
    return str(variables)[:1]


def strength_label(rho) -> str:
    """Intensité d'un lien (corrélation de rang) en mots."""
    if rho is None or pd.isna(rho):
        return "n.d."
    a = abs(float(rho))
    if a < 0.1:
        return "quasi nul"
    level = "faible" if a < 0.3 else "modéré" if a < 0.5 else "marqué" if a < 0.7 else "fort"
    return level + (" (sens inverse)" if rho < 0 else "")


def percent_explained(r2) -> float | None:
    """R² -> pourcentage (0 si le modèle ne fait pas mieux qu'une moyenne)."""
    return None if r2 is None else max(0.0, float(r2)) * 100


def months_label(txt) -> str:
    """'202407, 202408' -> '07/2024, 08/2024'."""
    return ", ".join(month_label(m.strip()) for m in str(txt).split(",") if m.strip())
