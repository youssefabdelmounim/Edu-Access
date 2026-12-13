# EduAccess — Détection précoce des difficultés d'apprentissage

Projet 1 du cahier des charges MLOps (Pr. Soukaina Gouraguine) — module
*Développement et déploiement d'applications intelligentes*.

EduAccess est une application intelligente qui exploite le jeu de données
**OULAD (Open University Learning Analytics Dataset)** pour identifier, dès les
premières semaines d'une présentation de cours, les profils présentant des
signes de difficulté académique (*Fail* ou *Withdrawn*). C'est un **outil
d'aide à l'analyse**, jamais un système de décision automatique.

---

## 1. Contenu du dépôt

```
.
├── dataset/                  # OULAD — 7 CSV d'origine (jamais modifiés)
├── src/                      # cœur ML
│   ├── config.py             # chemins relatifs + paramètres
│   ├── data_loader.py        # chargements + agrégations chunkées (453 Mo)
│   ├── features.py           # ingénierie des features anti-leakage
│   ├── train.py              # comparaison de 3 modèles + registration
│   └── indicators.py         # indicateurs du tableau de bord
├── api/main.py               # API FastAPI
├── app/streamlit_app.py      # interface Streamlit
├── tests/                    # 33 tests pytest (données, features, modèle, API, UI)
├── artifacts/                # modèle entraîné, métriques, figures, features
├── presentation/             # support pédagogique (Markdown + PPTX)
├── TP/                       # TP guidé + corrigé exécutable
├── tools/build_slides.py     # génère le PPTX du support de cours
└── requirements.txt
```

## 2. Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Tous les chemins sont **relatifs à la racine du projet** (résolus dans
`src/config.py`) : les commandes fonctionnent depuis n'importe quel dossier.

## 3. Démarrage rapide (4 commandes)

```bash
# 1. Construire les features (lecture chunkée de studentVle.csv, ~20 s)
python -m src.features

# 2. Comparer / entraîner les modèles et enregistrer le meilleur
python -m src.train

# 3. Lancer l'API (documentation interactive sur /docs)
python -m uvicorn api.main:app --port 8000

# 4. Lancer l'interface (dans un second terminal)
python -m streamlit run app/streamlit_app.py
```

Lancer les indicateurs du tableau de bord (optionnel, aussi calculés à la
demande par l'API) : `python -m src.indicators`.

**Démonstration scriptée du prototype** (livrable « démonstration » du cahier
des charges) : `python tools/demo.py` si l'API tourne, sinon
`python tools/demo.py --offline` (démonstration embarquée sans serveur) —
santé du service, indicateurs, prédictions désengagé/engagé, imputation
transparente, étudiant réel, contrats d'erreur.

## 4. Données (OULAD, dans `dataset/`, non modifiées)

| Fichier | Contenu | Volume |
|---|---|---|
| `studentInfo.csv` | profil + `final_result` (cible) | 32 593 inscriptions |
| `studentRegistration.csv` | dates d'inscription/retrait | 32 593 |
| `studentAssessment.csv` | remises et notes | 173 913 |
| `assessments.csv` | 206 évaluations (TMA/CMA/Exam) | 206 |
| `courses.csv` | 7 modules × présentations = 22 | 22 |
| `studentVle.csv` | clics sur la plateforme | **10 655 280 lignes (453 Mo)** |
| `vle.csv` | catalogue des activités | 6 365 |

**Cible binaire** `at_risk` : 1 si `final_result ∈ {Fail, Withdrawn}`
(17 208 inscriptions, 52,8 %), 0 sinon {Pass, Distinction} (15 385).

## 5. Méthodologie et garde-fous anti-leakage

La détection **précoce** n'utilise que ce qui est connu au bout de 60 jours :

* **Fenêtres d'observation** : engagement VLE agrégé sur les jours 14/30/60
  (clics, jours actifs, sites distincts, types d'activités, clics par type) et
  évaluations remises jusqu'au jour 60 (taux de remise, note moyenne/dernière).
* **Sentinelle OULAD corrigée** : `date_submitted == -1` signifie « remis à la
  date d'échéance » ; une remise anticipée est datée de sa **date d'échéance**,
  sinon une note du jour 215 fuiterait dans la fenêtre du jour 60.
* **Exclusions** : `date_unregistration` (révèle le retrait = cible),
  `final_result`, notes finales, toute donnée postérieure au jour 60.
* **Prétraitement dans le pipeline scikit-learn** (fit sur le train uniquement) :
  imputation médiane (numérique) + « Missing » (catégoriel), standardisation,
  one-hot encoding (`handle_unknown="ignore"`).
* 55 features : 8 catégorielles + 47 numériques.

## 6. Résultats (reproductibles, jeu de test 20 % stratifié, seed 42)

| Modèle | Accuracy | Précision | Rappel | F1 | ROC-AUC | F1 CV (5-fold) |
|---|---|---|---|---|---|---|
| Régression logistique | 0.799 | 0.834 | 0.774 | 0.803 | 0.884 | 0.791 ± 0.006 |
| Forêt aléatoire | 0.815 | 0.868 | 0.766 | 0.814 | 0.894 | 0.798 ± 0.006 |
| **Gradient Boosting (retenu)** | **0.820** | **0.864** | **0.782** | **0.821** | **0.898** | **0.805 ± 0.005** |

Modèle retenu : **HistGradientBoostingClassifier** (meilleur F1, seuil 0.5).
Les figures ROC, matrices de confusion, précision/rappel et importances par
permutation sont dans `artifacts/figures/`, les métriques complètes dans
`artifacts/metrics.json`.

## 7. API FastAPI

`python -m uvicorn api.main:app --port 8000` — Swagger : `http://localhost:8000/docs`

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/health` | état du service et des artefacts |
| GET | `/model/info` | modèle déployé, features, métriques |
| GET | `/metrics` | comparaison des 3 modèles |
| GET | `/indicators` | indicateurs du tableau de bord |
| GET | `/figures/{name}` | figures d'évaluation (liste blanche) |
| GET | `/students/sample` | échantillon d'inscriptions réelles |
| POST | `/predict` | prédiction depuis un dictionnaire de features |
| POST | `/predict/student/{id}` | prédiction par recherche d'un étudiant réel |

Les champs absents sont imputés comme à l'entraînement ; la réponse liste les
features imputées. Probabilité ≥ 0,66 → risque élevé ; ≥ 0,33 → intermédiaire.

```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" \
  -d '{"features":{"code_module":"BBB","code_presentation":"2014J","gender":"F","region":"Scotland","vle_clicks_30d":2,"vle_active_days_30d":1,"assess_submit_rate_60d":0}}'
```

## 8. Interface Streamlit

`python -m streamlit run app/streamlit_app.py` (API attendue sur
`http://127.0.0.1:8000`, surchargeable via `EDUACCESS_API_URL`).

Quatre pages : **Indicateurs** (KPI, distributions, taux de risque par profil),
**Tester une prédiction** (étudiant réel du jeu de données ou saisie manuelle),
**Modèle & métriques** (comparaison, courbes), **À propos** (architecture,
limites).

## 9. Tests

```bash
python -m pytest tests -q          # 33 tests
```

Couverture : résolution des chemins (depuis un autre CWD), chargement des
données réelles, ingénierie des features (tests unitaires sur frames
synthétiques + tables réelles), contrôle de non-leakage, format de la prédiction
et probabilités, cohérence métriques/bundle, bornes des prédictions
(AUC > 0,75 ; l'engagement faible augmente le risque), tous les endpoints API
(200/404/422/503), et smoke tests UI via `streamlit.testing.v1.AppTest`
(l'UI ne plante jamais, message d'erreur propre si l'API est absente).

## 10. Livrables pédagogiques

* **Support de cours** : `presentation/Support_pedagogique_EduAccess.md`
  (+ `presentation/EduAccess_Support_Cours.pptx` régénérable via
  `python tools/build_slides.py`) — concepts MLOps, architecture, exemples,
  limites.
* **TP guidé** : `TP/TP_EduAccess.md` — objectifs, prérequis, étapes,
  manipulations, résultats attendus.
* **Correction du TP** : `TP/correction/tp_correction.py` (exécutable) et
  `TP/correction/CORRECTION_TP.md` (explication des résultats).

## 11. Limites

* Données historiques de l'Open University (2013–2014) : la transferabilité à
  d'autres contextes n'est pas garantie.
* ~3 % de `imd_band` manquant (imputé avec la catégorie « Missing »).
* Fenêtres 14/30/60 jours choisies pédagogiquement, non optimisées par
  recherche d'hyperparamètres.
* Une prédiction à risque n'est **pas** une décision : elle doit s'accompagner
  d'un accompagnement pédagogique et respecter la vie privée des étudiants
  (RGPD : minimisation, finalité, explicabilité).
