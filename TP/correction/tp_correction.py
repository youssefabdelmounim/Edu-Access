"""Correction exécutable du TP EduAccess.

Usage (depuis n'importe quel dossier)::

    python TP/correction/tp_correction.py            # utilise les artefacts existants
    python TP/correction/tp_correction.py --train    # (re)entraîne les modèles

Le script rejoue chaque étape du TP, affiche les résultats attendus et
vérifie les points de contrôle par des asserts.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):  # affichage correct des accents
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import (  # noqa: E402
    DATASET_DIR,
    FEATURE_COLUMNS,
    METRICS_FILE,
    MODEL_BUNDLE,
    TARGET_COLUMN,
    dataset_path,
)

BAR = "=" * 72


def section(title: str) -> None:
    print(f"\n{BAR}\n{title}\n{BAR}")


# --------------------------------------------------------------------------- #
def etape1_exploration() -> pd.DataFrame:
    section("ÉTAPE 1 — Exploration des données")
    print("1. Fichiers du jeu de données (chemins relatifs à la racine) :")
    for path in sorted(DATASET_DIR.glob("*.csv")):
        print(f"   - {path.name:28s} {path.stat().st_size / 1e6:8.2f} Mo")

    info = pd.read_csv(dataset_path("student_info"))
    print(f"\n2. studentInfo : {len(info)} inscriptions")
    print(info["final_result"].value_counts().to_string())

    print("\n3. Qualité :")
    print(f"   - imd_band manquant        : {info['imd_band'].isna().sum()}")
    print(f"   - valeur sale '10-20'      : "
          f"{(info['imd_band'] == '10-20').sum()} occurrences")
    reg = pd.read_csv(dataset_path("student_registration"))
    print(f"   - date_registration manquante : {reg['date_registration'].isna().sum()}")

    n_rows = 0
    for chunk in pd.read_csv(dataset_path("student_vle"), chunksize=1_000_000,
                             usecols=["id_student"]):
        n_rows += len(chunk)
    print(f"\n4. studentVle lu par paquets de 1 000 000 lignes : {n_rows:,} lignes"
          .replace(",", " "))

    assert len(info) == 32593
    assert n_rows == 10655280
    print("\n[OK] Points de contrôle de l'étape 1 validés.")
    return info


# --------------------------------------------------------------------------- #
def etape2_cible(info: pd.DataFrame) -> pd.Series:
    section("ÉTAPE 2 — Cible binaire et garde-fous anti-leakage")
    target = info["final_result"].isin(["Fail", "Withdrawn"]).astype(int)
    print(f"at_risk = 1 (Fail/Withdrawn) : {target.sum()} "
          f"({target.mean():.1%}) | succès : {(target == 0).sum()}")

    print("\nColonnes interdites en features (fuite de la cible) :")
    print("   - final_result      : EST la source de la cible")
    print("   - date_unregistration : un retrait prédit = cible prédite")
    print("   - notes finales / examens : connues uniquement en fin de cours")
    print("   - date_submitted == -1 : sentinelle « remis à échéance » -> si on")
    print("     l'utilisait comme nombre, une note du jour 215 fuiterait dans")
    print("     la fenêtre du jour 60 (voir src/data_loader.py).")

    assert target.sum() == 17208
    print("\n[OK] Étape 2 validée.")
    return target


# --------------------------------------------------------------------------- #
def etape3_features() -> pd.DataFrame:
    section("ÉTAPE 3 — Features précoces (fenêtres 14/30/60 jours)")
    from src.features import load_features

    frame = load_features()
    print(f"artifacts/features.csv : {frame.shape[0]} lignes x {frame.shape[1]} colonnes")
    print(f"features de modélisation : {len(FEATURE_COLUMNS)} "
          f"({sum(c in FEATURE_COLUMNS for c in frame.columns
                 if not c.startswith(('final_', 'at_')))} disponibles)")

    forbidden = {"final_result", TARGET_COLUMN, "date_unregistration",
                 "date_submitted", "score"}
    assert not forbidden.intersection(FEATURE_COLUMNS)
    assert len(frame) == 32593 and len(FEATURE_COLUMNS) == 55
    print("Aucune colonne interdite dans FEATURE_COLUMNS : pas de fuite.")
    print("Exemples : vle_clicks_30d, vle_active_days_60d, "
          "assess_submit_rate_60d, date_registration, imd_band…")
    print("\n[OK] Étape 3 validée.")
    return frame


# --------------------------------------------------------------------------- #
def etape4_modeles(train: bool) -> dict:
    section("ÉTAPE 4 — Entraînement et comparaison des modèles")
    if train:
        from src.train import train as train_models

        payload = train_models(rebuild_features=False)
    else:
        if not (MODEL_BUNDLE.exists() and METRICS_FILE.exists()):
            from src.train import train as train_models

            payload = train_models(rebuild_features=False)
        else:
            payload = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
            print("(artefacts existants — utilisez --train pour ré-entraîner)")

    print(f"\nJeu de test : {payload['test_size']:.0%} stratifié, seed 42 ; "
          f"CV : {payload['cv_folds']} plis\n")
    header = f"{'Modèle':28s} {'Acc':>6s} {'Rappel':>7s} {'F1':>6s} {'AUC':>6s}"
    print(header)
    print("-" * len(header))
    labels = {"logistic_regression": "Regréssion logistique",
              "random_forest": "Forêt aléatoire",
              "hist_gradient_boosting": "Gradient Boosting"}
    for name, m in payload["models"].items():
        print(f"{labels.get(name, name):28s} {m['accuracy']:6.3f} "
              f"{m['recall']:7.3f} {m['f1']:6.3f} {m['roc_auc']:6.3f}")
    best = payload["best_model"]
    print(f"\nModèle retenu : {labels.get(best, best)} "
          f"(critère : F1 maximum, tie-break ROC-AUC)")
    assert set(payload["models"]) == set(labels)
    assert payload["best_model"] == "hist_gradient_boosting"
    assert payload["models"][best]["f1"] > 0.80
    print("[OK] Étape 4 validée.")
    return payload


# --------------------------------------------------------------------------- #
def etape5_api() -> None:
    section("ÉTAPE 5 — API FastAPI (démonstration du contrat)")
    print("Lancement :  python -m uvicorn api.main:app --port 8000")
    print("Documentation interactive : http://localhost:8000/docs\n")

    from fastapi.testclient import TestClient

    from api.main import app

    with TestClient(app) as client:
        health = client.get("/health").json()
        print(f"GET /health   -> {health['status']} "
              f"(modèle chargé : {health['model_loaded']})")

        partial = {"features": {
            "code_module": "BBB", "code_presentation": "2014J", "gender": "F",
            "region": "Scotland", "highest_education": "A Level or Equivalent",
            "imd_band": "20-30%", "age_band": "35-55", "disability": "N",
            "vle_clicks_30d": 2, "vle_active_days_30d": 1,
            "assess_submit_rate_60d": 0.0,
        }}
        pred = client.post("/predict", json=partial).json()
        print(f"\nPOST /predict (profil volontairement incomplet) ->")
        print(f"   prédiction      : {pred['risk_label']} "
              f"(P={pred['probability_at_risk']:.3f}, niveau {pred['risk_level']})")
        print(f"   features fournies : {pred['provided_features']}/"
              f"{pred['total_features']} — imputées : "
              f"{len(pred['imputed_features'])} (médiane / catégorie Missing)")

        full_engaged = dict(partial["features"])
        full_engaged.update({"vle_clicks_30d": 150, "vle_active_days_30d": 22,
                             "assess_submit_rate_60d": 1.0,
                             "assess_mean_score_60d": 90,
                             "assess_submitted_60d": 4})
        pred2 = client.post("/predict", json={"features": full_engaged}).json()
        print(f"\nPOST /predict (même profil + engagement élevé)  ->")
        print(f"   prédiction      : {pred2['risk_label']} "
              f"(P={pred2['probability_at_risk']:.3f})")

        sample = client.get("/students/sample", params={"n": 1}).json()["students"][0]
        by_id = client.post(
            f"/predict/student/{sample['id_student']}",
            params={"code_module": sample["code_module"],
                    "code_presentation": sample["code_presentation"]},
        ).json()
        print(f"\nPOST /predict/student/{sample['id_student']} "
              f"({sample['code_module']} {sample['code_presentation']}) ->")
        print(f"   modèle : {by_id['risk_label']} "
              f"(P={by_id['probability_at_risk']:.3f}) | "
              f"réel : {sample['final_result']}")

        print("\nContrats d'erreur vérifiés :")
        print(f"   POST /predict sans features -> "
              f"{client.post('/predict', json={'features': {}}).status_code} (422 attendu)")
        print(f"   POST /predict/student inconnu -> "
              f"{client.post('/predict/student/1', params={'code_module': 'XX',
                                                            'code_presentation': '1'}).status_code}"
              f" (404 attendu)")

        assert pred["probability_at_risk"] > pred2["probability_at_risk"]
    print("\n[OK] Étape 5 validée.")


# --------------------------------------------------------------------------- #
def etape6_ui() -> None:
    section("ÉTAPE 6 — Interface Streamlit")
    print("Lancement (second terminal) :")
    print("   python -m streamlit run app/streamlit_app.py\n")
    print("Pages : Indicateurs | Tester une prédiction | Modèle & métriques | À propos")
    print("L'UI ne parle qu'à l'API (variable EDUACCESS_API_URL) :")
    print("arrêt de l'API -> message d'erreur propre, aucun crash "
          "(testé par tests/test_ui.py via streamlit.testing.v1.AppTest).")
    print("\n[OK] Étape 6 : voir README section 8 pour la capture d'écran.")


# --------------------------------------------------------------------------- #
def etape7_tests() -> None:
    section("ÉTAPE 7 — Tests automatisés")
    import subprocess

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q", "--no-header"],
        cwd=PROJECT_ROOT, capture_output=True, text=True,
    )
    print(result.stdout.strip().splitlines()[-1] if result.stdout else result.stderr)
    assert result.returncode == 0, "la suite de tests a échoué"
    print("\nPoints clés de la suite :")
    print("   - test_paths : chemins relatifs depuis un autre répertoire de travail")
    print("   - test_features : ingénierie + contrôle de non-leakage")
    print("   - test_model : format des prédictions, AUC > 0,75,")
    print("     engagement faible => risque plus élevé (cohérence métier)")
    print("   - test_api : 200/404/422 sur chaque endpoint")
    print("   - test_ui : l'interface ne plante jamais")
    print("\n[OK] Étape 7 validée.")


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true",
                        help="ré-entraîne les modèles avant la correction")
    args = parser.parse_args()

    start = time.time()
    info = etape1_exploration()
    etape2_cible(info)
    etape3_features()
    etape4_modeles(train=args.train)
    etape5_api()
    etape6_ui()
    etape7_tests()
    section(f"TP TERMINÉ EN {time.time() - start:.0f}s — toutes les étapes validées")
    print("Livrables associés : README.md, presentation/, artifacts/.")


if __name__ == "__main__":
    main()
