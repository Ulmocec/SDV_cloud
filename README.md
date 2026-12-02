# Du cloud à la décision : un pipeline de données autour de Steam

Chaîne de données complète autour de Steam : ingestion automatisée sur Databricks, schéma en étoile,
publication dans MongoDB Atlas, machine learning, dashboard Streamlit, avec un volet exploratoire sur Twitch.

Ce dépôt sert de support après la présentation : il explique **ce que fait le projet** (contexte, choix,
résultats, limites), puis **comment tout faire tourner**.

---

## 1. Contexte

- **Steam** est la plateforme de référence du jeu PC : un catalogue très large, mis à jour chaque jour.
- Le défi est avant tout un **défi de chaîne de données** : ingérer des sources hétérogènes, les unifier
  dans un modèle commun, puis les exploiter.
- **Problématique** : comment bâtir une chaîne de données automatisée et fiable autour de Steam, et que
  peut-on en tirer ?
- **Axe principal** : comprendre ce qui fait la satisfaction des jeux Steam.
- **Axe complémentaire** : tester un lien entre l'activité Steam et la présence sur Twitch. Source plus
  limitée (top 20 quotidien), donc traitée comme un **test exploratoire**.

## 2. Sources de données

Trois datasets Kaggle, sans clé ni granularité commune.

| Source | Format | Lignes (bronze) | Rôle |
|---|---|---|---|
| Steam Games | CSV, mis à jour chaque jour | 151 888 | Source principale : catalogue (prix, avis, genres, tags, plateformes) |
| Steam Player Counts | Parquet, snapshots quotidiens | 14 700 | Activité : classement et joueurs connectés |
| Twitch Top Categories and Streams | Parquet, snapshots quotidiens | 939 | Complément : plus gros streams du jour, volume limité |

## 3. Architecture

Architecture en **médaillon** : conserver, structurer, servir.

```
Kaggle (3 datasets) → Volume UC → Tables Delta bronze → star_model (Spark)
    → MongoDB Atlas (8 collections) → Notebooks ML → collections ml_* → Streamlit
```

- **Bronze** : données brutes dans Databricks (Unity Catalog, tables Delta `workspace.nuage.bronze_*`),
  avec métadonnées d'ingestion (fichier source, chemin, horodatage `_ingested_at`).
- **Gold** : schéma en étoile construit avec Spark.
- **Service** : MongoDB Atlas (base `twitch_project`), lu par les notebooks ML et le dashboard.

### Schéma en étoile

- **Faits** : `fact_twitch_monthly` (un jeu par mois), `fact_steam_player_counts` (un jeu par snapshot)
- **Dimensions** : `dim_game`, `dim_date`, `dim_platform`, `dim_genre`
- **Tables de liaison** : `bridge_game_genre`, `bridge_game_platform`

### Choix techniques

- **Clé commune** : Twitch parle de catégories, Steam d'`app_id`. Le nom du jeu est normalisé (minuscules,
  caractères non alphanumériques remplacés par un espace), puis `game_key` = empreinte SHA-256 du nom
  normalisé et de l'identifiant Steam. Twitch est rattaché par le nom, les snapshots Steam par `app_id`.
- **Agrégation mensuelle** de Twitch (streams et streamers distincts, somme, maximum et moyenne des
  viewers) : c'est ce qui permet le lien avec Steam.
- **Écritures répétables** : identifiants `_id` calculés par hachage et écriture MongoDB par upsert
  (`ReplaceOne`), donc relancer le job ne crée pas de doublons côté Mongo. Écriture par lots de
  10 000 documents (un envoi unique faisait fermer la connexion à Atlas).
- **PyMongo** plutôt que le connecteur Spark, indisponible sur Databricks Free Edition (calcul serverless).

## 4. Exploitation et résultats

### Satisfaction des jeux (régression), axe principal

- **Cible** : part d'avis positifs (jeux avec au moins 50 avis), à partir du prix, de l'âge, des genres,
  des plateformes et des tags. Avis et note utilisateur sont exclus pour éviter la fuite de données.
- **Modèles** : régression linéaire, Ridge, Lasso, comparés à une baseline (moyenne).
- **Résultat** : environ 20 % de la variance expliquée (R² test ≈ 0,196), erreur moyenne de ± 10,9 points
  contre ± 12,2 sans modèle. Les trois modèles donnent des résultats quasi identiques.
- **Plus associés aux bonnes notes** : nombre de plateformes, thème *great_soundtracks*.
  **Moins associés** : ancienneté du jeu, thème *simulation*.
- **Lecture** : un lien modeste est un résultat en soi, la note dépend surtout de la qualité du jeu.

### Steam et Twitch (forêt aléatoire), volet exploratoire

- **Pourquoi exploratoire** : Twitch ne fournit que 939 lignes (top 20 quotidien). Un jeu absent n'a pas
  « zéro spectateur », il n'est simplement pas dans le classement : les données sont **censurées**.
  Seuls 17,8 % des jeux Steam sont présents sur Twitch.
- **Question** : l'activité Steam du mois M-1 aide-t-elle à anticiper la présence d'un jeu dans le top 20
  Twitch le mois M ?
- **Méthode** : deux étapes (présence, puis audience pour les jeux présents), test sur les deux derniers
  mois, forêt aléatoire.
- **Résultats** (bonnes prédictions de présence) :

| Niveau | Variables | Score |
|---|---|---|
| Hasard | : | 17,8 % |
| A | caractéristiques du jeu seules | 48,9 % |
| B | + activité Steam (M-1) | 57,5 % |
| C | + présence Twitch M-1 | 61,7 % |

  L'écart A → B (+ 8,6 points) mesure l'apport de Steam.
- **Réserve** : seulement 47 jeux du top 20 observés en test, résultats fragiles à lire avec prudence.

### Conclusion

Prédire le succès d'un jeu est difficile : la renommée des éditeurs, la mise en avant sur les réseaux et
les effets de mode ne sont pas dans les données, alors qu'ils pèsent sur le succès, sur Steam comme sur
Twitch.

## 5. Limites

- Twitch : top 20 seulement, 6 mois d'historique, jeux hors Steam exclus.
- Rapprochement Twitch ↔ Steam par nom : à vérifier pour les homonymes et les caractères non latins
  (risque d'associer la même audience à plusieurs jeux).
- Steam Games est lancé manuellement : le catalogue n'est pas rafraîchi automatiquement.
- **Sécurité** : l'URI MongoDB est écrite en clair dans le notebook.

## 6. Perspectives

- Stocker l'URI dans les secrets Databricks (`dbutils.secrets`) plutôt que dans le code.
- Ingestion incrémentale avec `MERGE` Delta plutôt que suppression puis ajout.
- Tests de qualité automatiques qui font échouer le job (unicité des clés, taux de rapprochement).
- Rapprochement par identifiant plutôt que par nom ; plus d'historique pour capter la saisonnalité.

---

## 7. Structure du dépôt

```
notebooks/
└── collab/
    └── databricks/     # notebooks à exécuter sur Databricks : ingestion bronze (3 sources),
                        # star_model (schéma en étoile), notebooks ML (régression, forêt aléatoire)
dashboard/              # application Streamlit (lit les résultats dans MongoDB Atlas)
```

> **Les notebooks ne sont pas faits pour être lancés en local** : ils s'exécutent dans un workspace
> Databricks (Unity Catalog, calcul serverless). Seul le dashboard se lance en local.

## 8. Faire tourner la chaîne

### Prérequis

- Un workspace Databricks (Free Edition suffit) avec Unity Catalog.
- Un accès Kaggle pour télécharger les 3 datasets.
- Un cluster MongoDB Atlas et son URI de connexion.

### Exécution sur Databricks

1. Importer `notebooks/collab/databricks/` dans le workspace (dossier Git ou import manuel).
2. Renseigner l'URI MongoDB (voir *Sécurité* plus haut) et les accès Kaggle dans les notebooks.
3. Exécuter dans l'ordre, jusqu'à la dernière cellule de chacun :
   1. les **3 notebooks bronze** (Steam Games, Steam Player Counts, Twitch) : téléchargement Kaggle, copie
      dans le Volume `raw_kaggle`, écriture en tables Delta `workspace.nuage.bronze_*` ;
   2. **star_model** : construction du schéma en étoile et publication des 8 collections dans MongoDB ;
   3. les **notebooks ML** : leurs résultats sont écrits dans les collections `ml_*`
      (`ml_metrics`, `ml_importance`, `ml_curves`, `ml_predictions_*`, `ml_forecast`, `ml_runs`).
      Relancer un notebook remplace ses propres résultats, sans toucher à ceux de l'autre.
4. **Automatisation** : un job Databricks enchaîne les notebooks quotidiens (player counts et Twitch), puis
   star_model, sans intervention manuelle. Steam Games est lancé à la main.

### Dashboard : tester en local

```bash
cd dashboard
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # puis renseigner MONGO_URI
streamlit run app.py
```

Pages : accueil, satisfaction, Steam ↔ Twitch, jeux à surveiller. Le dashboard ne recalcule rien, il lit
les collections `ml_*` déjà préparées.

### Dashboard : mettre en ligne (Streamlit Community Cloud)

1. Créer un dépôt GitHub contenant **uniquement le contenu du dossier `dashboard/`** à la racine
   (`app.py`, `data.py`, `pages/`, `requirements.txt`). Ne jamais y mettre de notebook ni de fichier
   contenant l'URI MongoDB avec son mot de passe.
2. Sur share.streamlit.io : « New app », choisir le dépôt, fichier principal `app.py`.
3. Dans « Advanced settings > Secrets », coller :
   ```toml
   MONGO_URI = "mongodb+srv://UTILISATEUR_LECTURE_SEULE:MOT_DE_PASSE@<cluster>.mongodb.net"
   ```
4. Dans Atlas :
   - créer un utilisateur **en lecture seule** pour le dashboard (Database Access > Add user > rôle
     « Only read any database », ou « read » limité à `twitch_project`) ;
   - autoriser l'accès réseau (Network Access). Streamlit Cloud n'a pas d'IP fixe, il faut donc
     `0.0.0.0/0` ; c'est acceptable seulement avec cet utilisateur en lecture seule et un mot de passe fort.