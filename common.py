"""Utilitaires partagés par les deux notebooks : chargement (MongoDB ou exports JSON)
et préparation des tables Steam / Twitch.

Configuration :
  - MONGO_URI : URI MongoDB (défaut : l'URI Atlas écrite en dur ci-dessous)
  - DATA_DIR  : (optionnel) dossier contenant un export JSON par collection
                (<collection>.json = liste de documents). S'il est défini,
                MongoDB n'est pas utilisé.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

DB_NAME = "twitch_project"
MONGO_URI = os.getenv(
    "MONGO_URI",
    "mongodb+srv://UTILISATEUR_LECTURE_SEULE:MOT_DE_PASSE@sdv.i2kln7t.mongodb.net",
)
DATA_DIR = os.getenv("DATA_DIR")

DATE_COLS = [
    "month_start", "month_end", "release_date", "snapshot_timestamp",
    "snapshot_date", "last_snapshot_at", "_ingested_at", "_gold_created_at",
]


# --------------------------------------------------------------------------- #
# Chargement
# --------------------------------------------------------------------------- #
def load_collection(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Charge une collection complète dans un DataFrame (colonne _id supprimée)."""
    if DATA_DIR:
        with open(os.path.join(DATA_DIR, f"{name}.json"), encoding="utf-8") as f:
            df = pd.DataFrame(json.load(f))
        if columns is not None:
            df = df[[c for c in columns if c in df.columns]]
    else:
        from pymongo import MongoClient

        projection = None
        if columns is not None:
            projection = {c: 1 for c in columns}
            projection["_id"] = 0
        with MongoClient(MONGO_URI) as client:
            df = pd.DataFrame(list(client[DB_NAME][name].find({}, projection)))
    df = df.drop(columns=["_id"], errors="ignore")
    for c in DATE_COLS:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def slug(text: str) -> str:
    return re.sub(r"\W+", "_", str(text).strip().lower()).strip("_")


def parse_estimated_owners(value) -> float:
    """'100000 - 200000' -> 150000.0 (milieu de la fourchette)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    nums = re.findall(r"\d+", str(value).replace(",", "").replace(" ", ""))
    nums = [float(n) for n in nums]
    if len(nums) >= 2:
        return (nums[0] + nums[1]) / 2
    if len(nums) == 1:
        return nums[0]
    return np.nan


# --------------------------------------------------------------------------- #
# Table des jeux (Steam, statique)
# --------------------------------------------------------------------------- #
def load_dim_game() -> pd.DataFrame:
    """dim_game indexée par game_key, avec estimated_owners converti en nombre."""
    dim = load_collection("dim_game")
    dim = dim.drop_duplicates("game_key").set_index("game_key")
    dim["owners_mid"] = dim["estimated_owners"].map(parse_estimated_owners)
    return dim


def get_reference_date() -> pd.Timestamp:
    """Date de référence pour l'âge des jeux : dernier snapshot Steam."""
    s = load_collection("fact_steam_player_counts", ["snapshot_date"])
    return s["snapshot_date"].max()


def _one_hot_from_bridge(bridge: pd.DataFrame, label_col: str, index: pd.Index,
                         prefix: str, min_games: int) -> tuple[pd.DataFrame, pd.Series]:
    """One-hot d'une table bridge (game_key, <label_col>), en ne gardant que les
    modalités présentes dans au moins `min_games` jeux. Renvoie aussi le nombre
    total de modalités par jeu (avant filtrage)."""
    b = bridge[["game_key", label_col]].dropna().drop_duplicates()
    b = b[b["game_key"].isin(index)]
    counts = b[label_col].value_counts()
    keep = counts[counts >= min_games].index
    onehot = pd.crosstab(b["game_key"], b[label_col]).gt(0).astype(int)
    n_total = onehot.sum(axis=1).reindex(index).fillna(0)
    onehot = onehot.reindex(index=index, columns=keep, fill_value=0).fillna(0)
    onehot.columns = [f"{prefix}_{slug(c)}" for c in onehot.columns]
    return onehot, n_total


def build_static_features(dim: pd.DataFrame, ref_date: pd.Timestamp,
                          min_genre_games: int = 30, min_platform_games: int = 30,
                          n_tags: int = 30) -> pd.DataFrame:
    """Variables explicatives statiques d'un jeu (index = game_key).

    Exclues volontairement : positive_reviews, negative_reviews, user_score,
    peak_concurrent_users, recommendations (trop proches des cibles / de
    l'audience), et les colonnes quasi vides (metacritic_score, achievements).
    """
    X = pd.DataFrame(index=dim.index)
    price = pd.to_numeric(dim["price"], errors="coerce")
    X["is_free"] = (price == 0).astype(float).where(price.notna())
    X["log_price"] = np.log1p(price)
    X["age_years"] = ((ref_date - dim["release_date"]).dt.days / 365.25).clip(lower=0)
    X["dlc_count"] = pd.to_numeric(dim["dlc_count"], errors="coerce")
    X["log_owners"] = np.log1p(dim["owners_mid"])

    genres, n_genres = _one_hot_from_bridge(
        load_collection("bridge_game_genre", ["game_key", "genre_name"]),
        "genre_name", dim.index, "genre", min_genre_games)
    plats, n_plats = _one_hot_from_bridge(
        load_collection("bridge_game_platform", ["game_key", "platform_name"]),
        "platform_name", dim.index, "plat", min_platform_games)
    X["n_genres"] = n_genres
    X["n_platforms"] = n_plats
    X = X.join(genres).join(plats)

    # Tags : part des votes de chaque tag parmi les n_tags tags les plus fréquents
    tags = dim["tags"].map(lambda t: t if isinstance(t, dict) else {})
    freq = pd.Series([k for d in tags for k in d], dtype="object").value_counts()
    total_votes = tags.map(lambda d: float(sum(v for v in d.values()
                                               if isinstance(v, (int, float)))))
    total_votes = total_votes.where(total_votes > 0)
    for t in freq.head(n_tags).index:
        X[f"tag_{slug(t)}"] = (tags.map(lambda d, t=t: d.get(t, 0)) / total_votes).fillna(0)
    return X


# --------------------------------------------------------------------------- #
# Tables mensuelles Steam / Twitch et panel
# --------------------------------------------------------------------------- #
STEAM_COLS = ["game_key", "snapshot_timestamp", "snapshot_date",
              "player_count_rank", "current_players", "peak_in_game"]


def steam_monthly_from_snapshots(snaps: pd.DataFrame) -> pd.DataFrame:
    """Agrège les snapshots Steam par jeu et par mois (month_key = AAAAMM)."""
    s = snaps.dropna(subset=["game_key", "snapshot_date"]).copy()
    s["month_key"] = (s["snapshot_date"].dt.year * 100 + s["snapshot_date"].dt.month).astype(int)
    return s.groupby(["game_key", "month_key"], as_index=False).agg(
        steam_mean_players=("current_players", "mean"),
        steam_peak=("peak_in_game", "max"),
        steam_mean_rank=("player_count_rank", "mean"),
        steam_best_rank=("player_count_rank", "min"),
        steam_n_snapshots=("current_players", "size"),
    )


def load_twitch_monthly() -> pd.DataFrame:
    """fact_twitch_monthly avec month_key recalculé (AAAAMM) pour rester
    cohérent avec le côté Steam ; doublons éventuels supprimés."""
    t = load_collection("fact_twitch_monthly")
    if "month_start" in t.columns:
        t["month_key"] = (t["month_start"].dt.year * 100 + t["month_start"].dt.month).astype(int)
    return t.drop_duplicates(["game_key", "month_key"], keep="last")


def build_panel(steam_m: pd.DataFrame, twitch_m: pd.DataFrame,
                static: pd.DataFrame) -> pd.DataFrame:
    """Panel jeu x mois M pour prédire Twitch(M) à partir de Steam(M-1).

    Univers : jeux observés côté Steam au mois M-1 et présents dans dim_game.
    Colonnes cibles : on_twitch (présence dans le top 20 au mois M),
    y_log_viewers (log1p des viewers moyens, NaN si absent).
    """
    months = sorted(set(steam_m["month_key"]) | set(twitch_m["month_key"]))
    nxt = dict(zip(months[:-1], months[1:]))

    # Variables Steam du mois précédent, rattachées au mois cible M
    s = steam_m.copy()
    s["month_key"] = s["month_key"].map(nxt)
    s = s.dropna(subset=["month_key"])
    s["month_key"] = s["month_key"].astype(int)
    s["log_steam_mean_players_lag1"] = np.log1p(s["steam_mean_players"])
    s["log_steam_peak_lag1"] = np.log1p(s["steam_peak"])
    s["steam_mean_rank_lag1"] = s["steam_mean_rank"]
    s["steam_best_rank_lag1"] = s["steam_best_rank"]
    s = s[["game_key", "month_key", "log_steam_mean_players_lag1", "log_steam_peak_lag1",
           "steam_mean_rank_lag1", "steam_best_rank_lag1"]]

    # Variables Twitch du mois précédent (jeu présent ? viewers ?)
    tp = twitch_m[["game_key", "month_key", "average_snapshot_viewer_count"]].copy()
    tp["month_key"] = tp["month_key"].map(nxt)
    tp = tp.dropna(subset=["month_key"])
    tp["month_key"] = tp["month_key"].astype(int)
    tp["twitch_present_lag1"] = 1
    tp["log_twitch_viewers_lag1"] = np.log1p(tp["average_snapshot_viewer_count"])
    tp = tp[["game_key", "month_key", "twitch_present_lag1", "log_twitch_viewers_lag1"]]
    panel = s.merge(tp, how="left", on=["game_key", "month_key"])
    panel[["twitch_present_lag1", "log_twitch_viewers_lag1"]] = (
        panel[["twitch_present_lag1", "log_twitch_viewers_lag1"]].fillna(0))

    # Cibles au mois M
    tw = twitch_m[["game_key", "month_key", "average_snapshot_viewer_count"]]
    panel = panel.merge(tw, how="left", on=["game_key", "month_key"])
    panel["on_twitch"] = panel["average_snapshot_viewer_count"].notna().astype(int)
    panel["y_log_viewers"] = np.log1p(panel["average_snapshot_viewer_count"])

    static = static.copy()
    static.index.name = "game_key"
    return panel.join(static, on="game_key", how="inner")


def lagged_correlations(steam_m: pd.DataFrame, twitch_m: pd.DataFrame) -> pd.DataFrame:
    """Corrélations de Spearman (descriptives) entre joueurs Steam et viewers Twitch,
    sur les couples jeu-mois où le jeu est observé des deux côtés."""
    months = sorted(set(steam_m["month_key"]) | set(twitch_m["month_key"]))
    nxt = dict(zip(months[:-1], months[1:]))
    key = ["game_key", "month_key"]
    tw = twitch_m[key + ["average_snapshot_viewer_count"]]
    st = steam_m[key + ["steam_mean_players"]]

    def shifted(df):
        d = df.copy()
        d["month_key"] = d["month_key"].map(nxt)
        d = d.dropna(subset=["month_key"])
        d["month_key"] = d["month_key"].astype(int)
        return d

    pairs = {
        "Steam(M) vs Twitch(M)": st.merge(tw, on=key),
        "Steam(M-1) -> Twitch(M)": shifted(st).merge(tw, on=key),
        "Twitch(M-1) -> Steam(M)": shifted(tw).merge(st, on=key),
    }
    rows = []
    for name, d in pairs.items():
        rho = d["steam_mean_players"].corr(d["average_snapshot_viewer_count"], method="spearman")
        rows.append({"relation": name, "spearman": rho, "n_couples_jeu_mois": len(d)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Importance des variables par permutation (groupée)
# --------------------------------------------------------------------------- #
def make_groups(columns) -> dict[str, list[str]]:
    """Regroupe les colonnes one-hot (genres, plateformes, tags) pour que
    l'importance soit lisible ; les autres colonnes restent individuelles."""
    groups: dict[str, list[str]] = {}
    for c in columns:
        if c.startswith("genre_"):
            groups.setdefault("genres (groupe)", []).append(c)
        elif c.startswith("plat_"):
            groups.setdefault("plateformes (groupe)", []).append(c)
        elif c.startswith("tag_"):
            groups.setdefault("tags (groupe)", []).append(c)
        else:
            groups[c] = [c]
    return groups


def grouped_permutation_importance(model, X: pd.DataFrame, y, score_fn, groups=None,
                                   n_repeats: int = 5, random_state: int = 0) -> pd.DataFrame:
    """Baisse du score quand on mélange un groupe de colonnes (plus c'est grand,
    plus le groupe compte). À calculer sur un jeu de test."""
    rng = np.random.default_rng(random_state)
    groups = groups or make_groups(X.columns)
    base = score_fn(model, X, y)
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].to_numpy()[perm]
            drops.append(base - score_fn(model, Xp, y))
        rows.append((name, float(np.mean(drops)), float(np.std(drops))))
    return (pd.DataFrame(rows, columns=["variable", "baisse_moyenne", "ecart_type"])
            .sort_values("baisse_moyenne", ascending=False).reset_index(drop=True))


# --------------------------------------------------------------------------- #
# Prévision du mois suivant (jeux « à surveiller »)
# --------------------------------------------------------------------------- #
def build_forecast_frame(steam_m: pd.DataFrame, twitch_m: pd.DataFrame,
                         static: pd.DataFrame) -> pd.DataFrame:
    """Même variables que build_panel, mais pour le mois qui suit le dernier mois
    observé : les jeux vus sur Steam le dernier mois, à scorer pour le mois suivant."""
    last = int(steam_m["month_key"].max())
    nxt = last + 1 if last % 100 < 12 else (last // 100 + 1) * 100 + 1
    s = steam_m[steam_m["month_key"] == last]
    f = pd.DataFrame({
        "game_key": s["game_key"].to_numpy(),
        "log_steam_mean_players_lag1": np.log1p(s["steam_mean_players"].to_numpy()),
        "log_steam_peak_lag1": np.log1p(s["steam_peak"].to_numpy()),
        "steam_mean_rank_lag1": s["steam_mean_rank"].to_numpy(),
        "steam_best_rank_lag1": s["steam_best_rank"].to_numpy(),
        "steam_mean_players_last": s["steam_mean_players"].to_numpy(),
    })
    tp = twitch_m[twitch_m["month_key"] == last][["game_key", "average_snapshot_viewer_count"]].copy()
    tp["twitch_present_lag1"] = 1
    tp["log_twitch_viewers_lag1"] = np.log1p(tp["average_snapshot_viewer_count"])
    f = f.merge(tp.drop(columns="average_snapshot_viewer_count"), how="left", on="game_key")
    f[["twitch_present_lag1", "log_twitch_viewers_lag1"]] = (
        f[["twitch_present_lag1", "log_twitch_viewers_lag1"]].fillna(0))
    f["month_key"] = nxt
    static = static.copy()
    static.index.name = "game_key"
    return f.join(static, on="game_key", how="inner")


# --------------------------------------------------------------------------- #
# Enregistrement des résultats (alimentent le dashboard Streamlit)
# --------------------------------------------------------------------------- #
def thin_points(x, y, max_points: int = 150):
    """Réduit une courbe à ~max_points points (pour garder des documents légers)."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) > max_points:
        idx = np.unique(np.linspace(0, len(x) - 1, max_points).astype(int))
        x, y = x[idx], y[idx]
    return x, y


def save_results(name: str, df: pd.DataFrame, notebook: str) -> None:
    """Enregistre un DataFrame de résultats dans la collection ml_<name>.

    Les lignes précédentes du même notebook sont remplacées (relancer un notebook
    ne crée pas de doublons ; l'autre notebook n'est pas touché).
    Si DATA_DIR est défini, écrit à la place <DATA_DIR>/results/ml_<name>.json.
    """
    df = df.copy()
    df["notebook"] = notebook
    df["run_at"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    records = json.loads(df.to_json(orient="records", date_format="iso"))
    collection = f"ml_{name}"

    if DATA_DIR:
        folder = os.path.join(DATA_DIR, "results")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{collection}.json")
        kept = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                kept = [r for r in json.load(f) if r.get("notebook") != notebook]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(kept + records, f, ensure_ascii=False)
    else:
        from pymongo import MongoClient

        with MongoClient(MONGO_URI) as client:
            coll = client[DB_NAME][collection]
            coll.delete_many({"notebook": notebook})
            if records:
                coll.insert_many(records)
    print(f"{collection} : {len(records):,} lignes enregistrées ({notebook})")
