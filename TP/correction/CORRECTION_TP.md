# Correction du TP EduAccess — explication des résultats

Ce document accompagne le corrigé **exécutable**
`TP/correction/tp_correction.py` (lancer `python TP/correction/tp_correction.py`,
ajouter `--train` pour ré-entraîner).

---

## Étape 1 — Exploration

```text
studentInfo.csv          3.46 Mo   32 593 inscriptions
studentVle.csv         453.84 Mo   10 655 280 lignes (lu par paquets de 1 M)
```

* Distribution de `final_result` : Pass 12 361 · Withdrawn 10 156 ·
  Fail 7 052 · Distinction 3 024.
* Qualité : 1 111 `imd_band` manquants, valeur sale `10-20` (sans `%`),
  45 `date_registration` manquantes, 173 notes `NaN` (examens non passés).
* **Explication du chunking** : `pd.read_csv(..., chunksize=1_000_000)`
  itère sur des morceaux de 1 M de lignes ; on agrège chaque morceau puis on
  concatène — le fichier de 453 Mo n'est jamais entièrement en mémoire.

## Étape 2 — Cible et fuites

* `at_risk = 1` pour Fail/Withdrawn : **17 208 (52,8 %)** — classes quasi
  équilibrées, pas de rééchantillonnage nécessaire.
* Colonnes interdites et pourquoi :
  * `final_result` — source directe de la cible ;
  * `date_unregistration` — un étudiant qui se retire a forcément `Withdrawn`,
    la feature « prédit » la cible ;
  * notes finales/examens — inconnues à J60 ;
  * `date_submitted == -1` — **sentinelle OULAD** signifiant « remis à la date
    d'échéance ». Traiter `-1` comme un nombre placerait la remise avant le
    début de cours ; pire, une évaluation due au jour 215 mais marquée `-1`
    serait comptée dans la fenêtre J60, faisant fuiter une note du futur.
    Correction appliquée dans `aggregate_early_assessments` : la date
    effective devient la date d'échéance.

## Étape 3 — Features

`artifacts/features.csv` : 32 593 × 58 (dont 55 features de modélisation).

* VLE par fenêtre 14/30/60 j : clics, interactions, jours actifs, sites
  distincts, types d'activités touchées, première activité, clics par type
  (resource, subpage, oucontent, url, forumng, quiz) — les étudiants sans
  activité reçoivent 0 (pas d'imputation médiane : l'absence est une
  information en soi).
* Évaluations ≤ J60 : dues, remises (30 j/60 j), taux de remise, manquantes,
  note moyenne et dernière note **des seules remises effectuées** dans la
  fenêtre (médiane imputée dans le pipeline sinon).
* Inscription : `date_registration` (négatif = jours avant le début),
  tentatives précédentes, crédits, durée de présentation.
* Profil : genre, région, diplôme, IMD (nettoyé), tranche d'âge, handicap,
  module, présentation (one-hot).

## Étape 4 — Modèles (seed 42, test 20 % stratifié, CV 5 plis)

| Modèle | Accuracy | Rappel | F1 | ROC-AUC | F1 CV |
|---|---|---|---|---|---|
| Régression logistique | 0.799 | 0.774 | 0.803 | 0.884 | 0.791 ± 0.006 |
| Forêt aléatoire | 0.815 | 0.766 | 0.814 | 0.894 | 0.798 ± 0.006 |
| **Gradient Boosting** | **0.820** | **0.782** | **0.821** | **0.898** | **0.805 ± 0.005** |

* Critère de sélection : **F1** (équilibre précision/rappel sur la classe à
  risque), tie-break ROC-AUC. Le rappel privilégie la détection : un faux
  négatif (difficulté non détectée) coûte plus cher qu'un accompagnement
  inutile.
* Lecture de la matrice de confusion du modèle retenu (jeu de test, 6 519
  lignes) : 2 654 vrais succès / 423 faux succès ; 752 faux à risque /
  2 690 vrais à risque.
* La courbe ROC montre un AUC ≈ 0,90 : le classement est bon même si le seuil
  0,5 n'est pas optimal — en production on calerait le seuil sur le coût
  métier (ex. rappel cible 0,90).

## Étape 5 — API

* `GET /health` : vérifie artefacts + features chargés (utilisable par un
  orchestrateur/k8s probe).
* `POST /predict` avec 11 features sur 55 : réponse
  `provided_features: 11`, `imputed_features: 44` — **transparence sur
  l'imputation** (médiane numérique, catégorie `Missing` catégorielle), les
  mêmes règles qu'à l'entraînement.
* Profil faiblement engagé (2 clics, taux de remise 0) : P(at-risque) ≈ 0,51 ;
  même profil avec engagement élevé (150 clics, taux 1,0, moyenne 90) :
  P ≈ 0,19 — la direction est cohérente avec la métier.
* `POST /predict/student/{id}` : recherche dans `features.csv` puis prédiction ;
  404 si inconnu ; `POST /predict` sans features → 422 (validation Pydantic).

## Étape 6 — Interface

* 4 pages Streamlit ; l'UI ne consomme que l'API (`EDUACCESS_API_URL`).
* Fermer l'API ne fait pas planter l'UI : message explicite
  (couvert par `tests/test_ui.py`, `AppTest` de Streamlit).

## Étape 7 — Tests

`python -m pytest tests -q` → **33 passed** (~1 min, dont ~50 s pour les tests
UI). Les tests les plus instructifs :

* `test_paths.py::test_paths_work_from_another_working_directory` — les
  chemins ne dépendent pas du CWD ;
* `test_features.py::test_no_leakage_columns_in_feature_list` — garantit
  l'absence de colonnes interdites ;
* `test_model.py::test_engagement_direction_is_plausible` — vérifie sur 100
  étudiants que désengager (clics 0, taux 0, moyenne 30) augmente la
  probabilité prédite dans ≥ 90 % des cas ;
* `test_api.py` — contrat de chaque endpoint (200/404/422) ;
* `test_ui.py` — l'application Streamlit s'exécute sans exception sur les 4
  pages.

## Erreurs classiques du TP (et leur diagnostic)

| Symptôme | Cause | Correction |
|---|---|---|
| AUC ≈ 0,999 | fuite : `date_unregistration` ou notes finales en features | retirer la colonne (étape 2) |
| `MemoryError` sur studentVle | `read_csv` complet | `chunksize` + agrégation |
| Score `NaN` partout | fusion sans `id_assessment` | jointure `studentAssessment ⋈ assessments` |
| UI « connection refused » | API non lancée | `uvicorn api.main:app` d'abord |
| Tests ignorés | artefacts absents | `python -m src.train` |
