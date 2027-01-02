from fastapi.testclient import TestClient

from src.api.app import create_app

client = TestClient(create_app())


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "fitsense-ml",
        "version": "1.0.0",
    }


def test_models_endpoint_reports_the_registry() -> None:
    response = client.get("/models")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["modelVersion"] == "fitsense-ml-v3"
    assert body["modules"]
    assert set(body["locales"]) == {"id", "en"}


def test_api_key_is_enforced_only_when_configured(monkeypatch) -> None:
    import src.api.dependencies as dependencies

    monkeypatch.setattr(dependencies, "API_KEY", "secret")

    denied = client.post("/analyze", json={"height_cm": 170})
    assert denied.status_code == 401

    allowed = client.post(
        "/analyze", json={"height_cm": 170}, headers={"x-api-key": "secret"}
    )
    assert allowed.status_code == 200


def test_analyze_returns_the_bilingual_envelope() -> None:
    response = client.post(
        "/analyze?locale=en",
        json={
            "height_cm": 175,
            "body_weight_kg": 70,
            "heart_rate": 78,
            "systolic_bp": 120,
            "diastolic_bp": 80,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["locale"] == "en"
    assert body["status"] in {"ok", "insufficient_data"}
    assert body["result"]["health"]["bmiCategoryLabel"]
    assert "result" in body


def test_analyze_includes_the_trained_models() -> None:
    response = client.post(
        "/analyze?locale=id",
        json={
            "activity_kind": "running",
            "duration_minutes": 30,
            "distance_km": 4.5,
            "average_heart_rate": 150,
            "height_cm": 170,
            "body_weight_kg": 65,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["models"]["modelVersion"]
    assert body["models"]["predictions"]["calories"]["status"] == "ok"
    assert body["models"]["recommendations"] is not None


def test_predict_endpoint_serves_the_registry() -> None:
    response = client.post(
        "/predict?locale=id",
        json={
            "activity_kind": "running",
            "duration_minutes": 30,
            "distance_km": 4.5,
            "average_heart_rate": 150,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["locale"] == "id"
    assert body["predictions"]["intensity"]["status"] == "ok"
    assert set(body["disclaimers"]) == {"id", "en"}


def test_goal_plan_endpoint_returns_a_complete_muscle_flow() -> None:
    response = client.post(
        "/goal-plan?locale=id",
        json={
            "goal": "gain_muscle",
            "height_cm": 175,
            "body_weight_kg": 70,
            "age_years": 28,
            "sex": "male",
            "activity_kind": "gym",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["goal"] == "gain_muscle"
    assert body["profileComplete"] is True
    assert len(body["steps"]) >= 5
    assert body["training"]["category"] == "gym"
    assert body["modelVersion"] == "body-intelligence-v1"


def test_predict_gives_gym_its_own_recommendation() -> None:
    response = client.post(
        "/predict?locale=id", json={"activity_kind": "gym", "duration_minutes": 30}
    )

    keys = [item["key"] for item in response.json()["recommendations"]]
    assert "rec_gym_recovery" in keys


def test_predict_gives_fitness_its_own_recommendation() -> None:
    response = client.post(
        "/predict?locale=en", json={"activity_kind": "fitness", "duration_minutes": 30}
    )

    keys = [item["key"] for item in response.json()["recommendations"]]
    assert "rec_fitness_mix" in keys


def test_analyze_abstains_on_an_empty_observation() -> None:
    response = client.post("/analyze", json={})

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "insufficient_data"
    assert body["confidence"] == 0
    assert body["result"] == {}


def test_analyze_rejects_an_unknown_locale() -> None:
    response = client.post("/analyze?locale=fr", json={"height_cm": 175})

    assert response.status_code == 422


def test_motion_predict_returns_backend_fallback_with_model_metadata() -> None:
    response = client.post(
        "/motion/predict",
        json={
            "window_id": "window-1",
            "samples": [
                {
                        "accelerometer_x": 0.1,
                    "accelerometer_y": 0.1,
                        "accelerometer_z": 9.8,
                        "gyroscope_x": 0.0,
                        "gyroscope_y": 0.0,
                        "gyroscope_z": 0.1,
                    },
                    {
                        "accelerometer_x": 0.2,
                        "accelerometer_y": 0.1,
                        "accelerometer_z": 10.0,
                        "gyroscope_x": 0.0,
                        "gyroscope_y": 0.0,
                        "gyroscope_z": 0.5,
                    },
                    {
                        "accelerometer_x": 0.1,
                        "accelerometer_y": 0.2,
                        "accelerometer_z": 9.7,
                        "gyroscope_x": 0.0,
                        "gyroscope_y": 0.0,
                        "gyroscope_z": 0.2,
                    },
                    {
                        "accelerometer_x": 0.2,
                        "accelerometer_y": 0.2,
                        "accelerometer_z": 10.1,
                        "gyroscope_x": 0.0,
                        "gyroscope_y": 0.0,
                        "gyroscope_z": 0.4,
                    },
            ],
        },
    )

    assert response.status_code == 200
    assert response.json()["source"] == "backend_ml"
    assert response.json()["modelType"] == "MLPClassifier"
    assert response.json()["activity"] == "walking"


def test_resolve_port_uses_env_with_default(monkeypatch) -> None:
    from src.api.main import resolve_port

    monkeypatch.delenv("PORT", raising=False)
    assert resolve_port() == 8082

    monkeypatch.setenv("PORT", "9090")
    assert resolve_port() == 9090

    monkeypatch.setenv("PORT", "   ")
    assert resolve_port() == 8082


def test_config_accepts_ml_api_key_fallback(monkeypatch) -> None:
    import importlib

    import src.config as cfg

    monkeypatch.delenv("FITSENSE_ML_API_KEY", raising=False)
    monkeypatch.setenv("ML_API_KEY", "shared-backend-secret")
    reloaded = importlib.reload(cfg)
    assert reloaded.API_KEY == "shared-backend-secret"

    monkeypatch.setenv("FITSENSE_ML_API_KEY", "primary-ml-secret")
    reloaded = importlib.reload(cfg)
    assert reloaded.API_KEY == "primary-ml-secret"

    monkeypatch.delenv("FITSENSE_ML_API_KEY", raising=False)
    monkeypatch.delenv("ML_API_KEY", raising=False)
    importlib.reload(cfg)

