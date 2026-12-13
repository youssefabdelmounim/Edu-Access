"""Démonstration scriptée du prototype EduAccess.

Usage::

    python tools/demo.py                     # API attendue sur :8000
    EDUACCESS_API_URL=http://host:8000 python tools/demo.py
    python tools/demo.py --offline           # démo sans serveur (TestClient)

Parcourt la démonstration attendue par le cahier des charges :
santé du service, indicateurs, prédiction sur profil incomplet vs engagé,
prédiction sur un étudiant réel, et contrats d'erreur de l'API.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import httpx  # noqa: E402

BAR = "=" * 70
API_URL = os.environ.get("EDUACCESS_API_URL", "http://127.0.0.1:8000").rstrip("/")


class DemoClient:
    """Thin wrapper: live HTTP client, or FastAPI TestClient in offline mode."""

    def __init__(self, offline: bool) -> None:
        self.offline = offline
        if offline:
            from fastapi.testclient import TestClient

            from api.main import app

            self._client = TestClient(app)
            self._client.__enter__()
            print("Mode hors-ligne : TestClient embarqué (aucun serveur requis)\n")
        else:
            self._client = httpx.Client(base_url=API_URL, timeout=60.0)
            print(f"API cible : {API_URL}\n")

    def get(self, path: str, **kwargs) -> Any:
        response = self._client.get(path, **kwargs)
        response.raise_for_status()
        return response.json()

    def post(self, path: str, **kwargs) -> Any:
        response = self._client.post(path, **kwargs)
        response.raise_for_status()
        return response.json()

    def status(self, path: str, **kwargs) -> int:
        return self._client.post(path, **kwargs).status_code

    def get_status(self, path: str, **kwargs) -> int:
        return self._client.get(path, **kwargs).status_code

    def close(self) -> None:
        if self.offline:
            self._client.__exit__(None, None, None)
        else:
            self._client.close()


def step(title: str) -> None:
    print(f"\n{BAR}\n{title}\n{BAR}")


def demo(client: DemoClient) -> None:
    step("1. Santé du service et modèle déployé")
    health = client.get("/health")
    print(json.dumps(health, indent=2, ensure_ascii=False))
    info = client.get("/model/info")
    print(f"\nModèle : {info['model_name']} | entraîné le {info['trained_at']} | "
          f"{info['n_features']} features")
    print("Choix techniques : pipeline unique (imputation + one-hot + modèle) "
          "sérialisé,\nvalidation croisée 5 plis, seuil 0.5, rappel prioritaire "
          "pour la détection.")

    step("2. Indicateurs (tableau de bord)")
    indicators = client.get("/indicators")
    overview = indicators["overview"]
    print(f"Étudiants : {overview['n_students']} | modules/présentations : "
          f"{overview['n_modules']}/{overview['n_presentations']} | "
          f"taux à risque : {overview['at_risk_rate']:.1%}")
    comparison = indicators["group_comparison"]
    print("\nEngagement précoce moyen (clics VLE 30 j) : "
          f"succès {comparison['vle_clicks_30d']['success']} vs "
          f"à risque {comparison['vle_clicks_30d']['at_risk']}")
    for row in indicators["at_risk_by_education"][:3]:
        print(f"  top risque - formation '{row['highest_education']}': "
              f"{row['at_risk_rate']:.1%} (n={row['n_students']})")

    step("3. Prédiction : profil désengagé vs engagé (même démographie)")
    base_features: Dict[str, Any] = {
        "code_module": "BBB", "code_presentation": "2014J", "gender": "F",
        "region": "Scotland", "highest_education": "A Level or Equivalent",
        "imd_band": "20-30%", "age_band": "35-55", "disability": "N",
        "date_registration": -60, "num_of_prev_attempts": 0,
        "studied_credits": 60,
    }
    disengaged = dict(base_features, vle_clicks_30d=2, vle_active_days_30d=1,
                      assess_submitted_60d=0, assess_submit_rate_60d=0.0,
                      assess_mean_score_60d=40)
    engaged = dict(base_features, vle_clicks_30d=150, vle_active_days_30d=22,
                   assess_submitted_60d=4, assess_submit_rate_60d=1.0,
                   assess_mean_score_60d=90)
    for label, features in [("désengagé", disengaged), ("engagé", engaged)]:
        result = client.post("/predict", json={"features": features})
        print(f"\nProfil {label:11s} -> {result['risk_label']:9s} "
              f"P(at-risque)={result['probability_at_risk']:.3f} "
              f"[{result['risk_level']}]")

    step("4. Prédiction partielle : transparence de l'imputation")
    partial = client.post("/predict", json={"features": {
        "code_module": "FFF", "code_presentation": "2014J", "gender": "M",
        "vle_clicks_30d": 5}})
    print(f"Features fournies : {partial['provided_features']}/"
          f"{partial['total_features']} | imputées : "
          f"{len(partial['imputed_features'])} (médiane / Missing, "
          f"comme à l'entraînement)")
    print(f"Résultat : {partial['risk_label']} "
          f"(P={partial['probability_at_risk']:.3f})")

    step("5. Prédiction sur un étudiant réel du jeu de données")
    sample = client.get("/students/sample", params={"n": 1})["students"][0]
    prediction = client.post(
        f"/predict/student/{sample['id_student']}",
        params={"code_module": sample["code_module"],
                "code_presentation": sample["code_presentation"]})
    print(f"Étudiant {sample['id_student']} ({sample['code_module']} "
          f"{sample['code_presentation']}) : modèle -> "
          f"{prediction['risk_label']} (P={prediction['probability_at_risk']:.3f})"
          f" | réel -> {sample['final_result']}")
    print("(l'outil d'aide estime un risque ; l'humain décide de l'accompagnement)")

    step("6. Contrats d'erreur (qualité de service)")
    print(f"POST /predict sans features        -> "
          f"{client.status('/predict', json={'features': {}})} (422)")
    print(f"POST /predict/student inconnu      -> "
          f"{client.status('/predict/student/1', params={'code_module': 'XX',
                                                          'code_presentation': 'X'})}"
          f" (404)")
    print(f"GET /figures/roc_comparison.png   -> "
          f"{client.get_status('/figures/roc_comparison.png')} (200 = PNG servi)")

    step("Démonstration terminée")
    print("Interface : python -m streamlit run app/streamlit_app.py")
    print("Swagger    : " + (API_URL if not client.offline else "http://localhost:8000")
          + "/docs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true",
                        help="démo embarquée (TestClient) sans serveur actif")
    args = parser.parse_args()

    offline = args.offline
    if not offline:
        try:
            probe = httpx.get(f"{API_URL}/health", timeout=3.0)
            probe.raise_for_status()
        except httpx.HTTPError:
            print(f"API injoignable sur {API_URL} : bascule automatique en mode "
                  "hors-ligne (--offline pour l'imposer, ou lancez "
                  "`python -m uvicorn api.main:app`).\n")
            offline = True

    client = DemoClient(offline=offline)
    try:
        demo(client)
    finally:
        client.close()


if __name__ == "__main__":
    main()
