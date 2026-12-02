# Projet Steam x Twitch : notebooks ML + dashboard Streamlit

```
twitch_ml/
├── common.py                              # chargement, préparation, enregistrement des résultats
├── 01_regression_satisfaction_steam.ipynb # régression : satisfaction (Steam seul)
├── 02_foret_steam_twitch.ipynb            # Random Forest : visibilité / intensité Twitch
├── requirements.txt                       # dépendances des notebooks
└── dashboard/                             # application Streamlit (lit les résultats dans MongoDB)
```

## 1. Lancer les notebooks (dans l'ordre, jusqu'à la dernière cellule)

```bash
pip install -r requirements.txt
jupyter notebook
```

La dernière section de chaque notebook écrit les résultats dans les collections `ml_*`
(`ml_metrics`, `ml_importance`, `ml_curves`, `ml_predictions_*`, `ml_forecast`, `ml_runs`).
Relancer un notebook remplace ses propres résultats, sans toucher à ceux de l'autre.

## 2. Tester le dashboard en local

```bash
cd dashboard
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # puis renseigner MONGO_URI
streamlit run app.py
```

## 3. Mettre le dashboard en ligne (Streamlit Community Cloud)

1. Créer un dépôt GitHub contenant **uniquement le contenu du dossier `dashboard/`** à la racine
   (`app.py`, `data.py`, `pages/`, `requirements.txt`). Ne pas y mettre `common.py` ni les notebooks :
   `common.py` contient l'URI MongoDB avec son mot de passe.
2. Sur share.streamlit.io : « New app », choisir le dépôt, fichier principal `app.py`.
3. Dans « Advanced settings > Secrets », coller :
   ```toml
   MONGO_URI = "mongodb+srv://UTILISATEUR_LECTURE_SEULE:MOT_DE_PASSE@sdv.i2kln7t.mongodb.net"
   ```
4. Dans Atlas :
   - créer un utilisateur **en lecture seule** (Database Access > Add user > rôle « Only read any database »,
     ou « read » limité à `twitch_project`) pour le dashboard ;
   - autoriser l'accès réseau (Network Access). Streamlit Cloud n'a pas d'IP fixe, il faut donc
     `0.0.0.0/0` ; c'est acceptable seulement avec cet utilisateur en lecture seule et un mot de passe fort.

## Mode hors ligne (sans MongoDB)

Si la variable d'environnement `DATA_DIR` est définie, `common.py` lit des exports JSON
(`<DATA_DIR>/<collection>.json`) et écrit les résultats dans `<DATA_DIR>/results/`.
Le dashboard lit ce même dossier (`DATA_DIR=... streamlit run app.py`).
