# TP guidé — EduAccess : détection précoce des difficultés d'apprentissage

Module : Développement et déploiement d'applications intelligentes
Durée conseillée : 3 h · Niveau : ingénieur (Python, pandas de base)

---

## Objectifs pédagogiques

À la fin du TP, vous saurez :

1. explorer et contrôler un jeu de données réel (OULAD, 453 Mo) ;
2. concevoir des features **sans fuite d'information** (détection précoce) ;
3. entraîner et comparer plusieurs classifieurs avec scikit-learn ;
4. sérialiser un pipeline complet et le servir via une API FastAPI ;
5. tester l'application (pytest) et documenter la reproduction.

## Prérequis

* Python ≥ 3.10, `pip install -r requirements.txt` ;
* le dossier `dataset/` présent à la racine du projet (OULAD, 7 CSV) ;
* terminaux : un pour l'API, un pour l'UI, un pour le code.

> Règle du TP : ne **jamais** modifier les fichiers de `dataset/`, et toujours
> charger les données via `src/config.py` (chemins relatifs à la racine).

---

## Étape 1 — Explorer les données (20 min)

1. Listez les fichiers de `dataset/` et comptez leurs lignes.
2. Dans un interpreter Python : chargez `studentInfo.csv` avec pandas et
   relevez la distribution de `final_result`.
3. Identifiez les valeurs manquantes (`imd_band`, `date_registration`) et la
   valeur sale de `imd_band` (`10-20` sans `%`).
4. Dans `studentVle.csv` (10,6 M de lignes) : comptez les lignes **sans tout
   charger** (chunksize).

**Résultat attendu** : 32 593 inscriptions ; Pass 12 361 / Withdrawn 10 156 /
Fail 7 052 / Distinction 3 024 ; 1 111 `imd_band` manquants ; 45
`date_registration` manquantes ; 10 655 280 lignes VLE (excl. en-tête).

## Étape 2 — Définir la cible et les garde-fous (20 min)

1. Créez la cible binaire `at_risk` : 1 si `final_result ∈ {Fail, Withdrawn}`,
   sinon 0. Vérifiez : 17 208 à risque / 15 385 succès (52,8 %).
2. Listez les colonnes qui **fuiteraient** la cible si on les utilisait comme
   features (`final_result`, `date_unregistration`, notes finales…).
3. Expliquez pourquoi `date_submitted == -1` est dangereuse si on la traite
   comme un nombre de jours négatif (sentinelle OULAD = « remis à échéance »).

**Résultat attendu** : justification écrite des 3 points ; aucune colonne
interdite dans `src/config.py::FEATURE_COLUMNS`.

## Étape 3 — Construire les features précoces (40 min)

1. Exécutez `python -m src.features` (~20 s) : le fichier
   `artifacts/features.csv` apparaît (32 593 × 58).
2. Lisez `src/data_loader.py::aggregate_vle_activity` : expliquez le rôle du
   `chunksize` et du `pivot_table`.
3. Vérifiez l'absence de fuite : aucune colonne interdite, fenêtres 14/30/60
   jours uniquement.

**Résultat attendu** : features 55 (8 cat. + 47 num.) ; par exemple
`vle_clicks_30d`, `assess_submit_rate_60d`, `date_registration`.

## Étape 4 — Entraîner et comparer les modèles (40 min)

1. Exécutez `python -m src.train`.
2. Remplissez le tableau : accuracy, rappel, F1, ROC-AUC des 3 modèles.
3. Quel modèle est retenu et pourquoi (critère de sélection) ?
4. Ouvrez `artifacts/figures/roc_comparison.png` et commentez.

**Résultat attendu** (seed 42, jeu de test 20 %) : le Gradient Boosting est
retenu avec F1 = 0,821 et ROC-AUC = 0,898 ; la régression logistique sert de
baseline (F1 = 0,803).

## Étape 5 — Exposer le modèle via une API (30 min)

1. Lancez `python -m uvicorn api.main:app --port 8000`.
2. Ouvrez `/docs`, appelez `GET /health`, `GET /indicators`.
3. Appelez `POST /predict` avec un profil **volontairement incomplet**
   (ex. seulement module, région, clics 30j) et observez le champ
   `imputed_features`.
4. Appelez `POST /predict/student/{id}` pour un étudiant de
   `GET /students/sample` et comparez avec `final_result`.

**Résultat attendu** : probabilité entre 0 et 1 ; features manquantes listées ;
réponses 404/422 pour les cas invalides.

## Étape 6 — Développer l'interface (20 min)

1. Dans un second terminal : `python -m streamlit run app/streamlit_app.py`.
2. Parcourez les 4 pages ; testez une prédiction sur un étudiant réel puis en
   saisie manuelle.
3. Arrêtez l'API et observez le comportement de l'UI (message d'erreur propre).

## Étape 7 — Tester et automatiser (20 min)

1. Exécutez `python -m pytest tests -q` : tous les tests doivent passer.
2. Identifiez le test qui **garantit** l'absence de leakage et celui qui
   vérifie la cohérence du sens des prédictions (engagement faible ⇒ risque
   plus élevé).
3. Bonus : ajoutez un test qui vérifie que `/predict` renvoie 503 quand le
   bundle est absent.

**Résultat attendu** : 33 tests passés.

---

## Critères d'évaluation

| Critère | Points |
|---|---|
| Exploration et constats de qualité | /5 |
| Cible + analyse de leakage argumentée | /5 |
| Features précoces et pipeline | /5 |
| Comparaison de modèles et métriques | /5 |
| API fonctionnelle + contrats d'erreur | /5 |
| UI + tests + reproduction | /5 |

Le corrigé exécutable est dans `TP/correction/tp_correction.py`
(explications dans `TP/correction/CORRECTION_TP.md`).
