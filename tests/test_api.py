"""API endpoint tests (live app with loaded artifacts)."""

from __future__ import annotations


def test_root(client):
    body = client.get("/").json()
    assert "EduAccess" in body["project"]
    assert "/predict" in body["endpoints"]


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["features_loaded"] is True


def test_model_info(client):
    body = client.get("/model/info").json()
    assert body["n_features"] > 0
    assert "metrics" in body


def test_metrics_endpoint(client):
    body = client.get("/metrics").json()
    assert len(body["models"]) >= 2


def test_indicators_endpoint(client):
    body = client.get("/indicators").json()
    overview = body["overview"]
    assert overview["n_students"] == 32593
    assert 0 < overview["at_risk_rate"] < 1
    assert body["group_comparison"]["vle_clicks_30d"]["at_risk"] < \
        body["group_comparison"]["vle_clicks_30d"]["success"]


def test_students_sample(client):
    body = client.get("/students/sample", params={"n": 5}).json()
    assert body["count"] == 5
    assert {"id_student", "code_module", "code_presentation",
            "final_result"} <= set(body["students"][0])


def test_students_sample_unknown_module(client):
    response = client.get("/students/sample", params={"module": "ZZZ"})
    assert response.status_code == 404


def test_predict_manual_endpoint(client):
    response = client.post("/predict", json={"features": {
        "code_module": "BBB",
        "code_presentation": "2014J",
        "gender": "F",
        "region": "Scotland",
        "highest_education": "A Level or Equivalent",
        "imd_band": "20-30%",
        "age_band": "35-55",
        "disability": "N",
        "vle_clicks_30d": 120,
        "vle_active_days_30d": 18,
        "assess_submit_rate_60d": 1.0,
        "assess_mean_score_60d": 88,
    }})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability_at_risk"] <= 1.0
    assert body["risk_level"] in ("low", "medium", "high")


def test_predict_empty_features_rejected(client):
    response = client.post("/predict", json={"features": {}})
    assert response.status_code == 422


def test_predict_student_lookup(client):
    student = client.get("/students/sample", params={"n": 1}).json()["students"][0]
    response = client.post(
        f"/predict/student/{student['id_student']}",
        params={"code_module": student["code_module"],
                "code_presentation": student["code_presentation"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["provided_features"] == body["total_features"]
    assert body["imputed_features"] == []


def test_predict_unknown_student_404(client):
    response = client.post(
        "/predict/student/999999999",
        params={"code_module": "BBB", "code_presentation": "2014J"},
    )
    assert response.status_code == 404


def test_figures_whitelist(client):
    assert client.get("/figures/roc_comparison.png").status_code == 200
    assert client.get("/figures/../../etc/passwd.png").status_code in (404, 400)
