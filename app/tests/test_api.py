"""API tests with a tiny model and a temporary database."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.storage import ResultStore
from ml.src import config as ml_config
from ml.src.inference import (
    EMPTY_INPUT_MESSAGE,
    NO_KNOWN_SYMPTOMS_MESSAGE,
    PREDICTION_FAILURE_MESSAGE,
    SymptomPredictor,
)
from ml.tests.test_inference import write_artifacts


def make_settings(tmp_path: Path) -> Settings:
    return Settings(db_path=tmp_path / "test.db", artifacts_dir=tmp_path,
                    host="127.0.0.1", port=8000)


@pytest.fixture()
def predictor(tmp_path: Path) -> SymptomPredictor:
    write_artifacts(tmp_path)
    return SymptomPredictor.load(tmp_path)


@pytest.fixture()
def client(tmp_path: Path, predictor: SymptomPredictor):
    with TestClient(create_app(make_settings(tmp_path), predictor=predictor)) as c:
        yield c


# --- pages and health --------------------------------------------------------
def test_pages_are_served(client: TestClient) -> None:
    for path in ("/", "/saved", "/static/app.js", "/static/styles.css"):
        assert client.get(path).status_code == 200


def test_security_headers(client: TestClient) -> None:
    headers = client.get("/").headers
    assert "default-src 'self'" in headers["content-security-policy"]
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["x-frame-options"] == "DENY"


def test_health_reports_model(client: TestClient) -> None:
    assert client.get("/api/health").json() == {"status": "ok", "model_loaded": True}


def test_symptom_list(client: TestClient) -> None:
    names = [s["name"] for s in client.get("/api/symptoms").json()]
    assert "fever" in names and names == sorted(names)


# --- predictions ------------------------------------------------------------
def test_predict_returns_three_conditions(client: TestClient) -> None:
    response = client.post("/api/predict", json={"symptoms": ["fever", "cough"]})
    body = response.json()
    assert response.status_code == 200
    assert body["status"] == "ok" and len(body["predictions"]) == 3
    assert body["predictions"][0]["condition"] == "influenza"
    confidences = [p["confidence"] for p in body["predictions"]]
    assert confidences == sorted(confidences, reverse=True)


@pytest.mark.parametrize("payload", [{"symptoms": []}, {"symptoms": ["  "]}, {}, {"symptoms": None}])
def test_empty_input_rejected(client: TestClient, payload: dict) -> None:
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 400
    assert response.json() == {"error": EMPTY_INPUT_MESSAGE}


@pytest.mark.parametrize("payload", [{"symptoms": "fever"}, {"symptoms": [1, 2]}])
def test_wrong_types_rejected(client: TestClient, payload: dict) -> None:
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 400
    assert response.json()["error"] == "Symptoms must be a list of text"


def test_too_many_symptoms_rejected(client: TestClient) -> None:
    response = client.post("/api/predict", json={"symptoms": ["fever"] * 51})
    assert response.status_code == 400
    assert "no more than 50" in response.json()["error"]


def test_invalid_json_rejected(client: TestClient) -> None:
    response = client.post("/api/predict", content="not json",
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 400


def test_unknown_symptoms(client: TestClient) -> None:
    mixed = client.post("/api/predict", json={"symptoms": ["fever", "glowing ears"]}).json()
    assert mixed["unknown_symptoms"] == ["glowing ears"]
    only_unknown = client.post("/api/predict", json={"symptoms": ["glowing ears"]})
    assert only_unknown.status_code == 400
    assert only_unknown.json() == {"error": NO_KNOWN_SYMPTOMS_MESSAGE}


def test_model_failure_returns_safe_message(client: TestClient, predictor, monkeypatch) -> None:
    def broken(_):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(predictor.model, "predict_proba", broken)
    response = client.post("/api/predict", json={"symptoms": ["fever"]})
    assert response.status_code == 503
    assert response.json() == {"error": PREDICTION_FAILURE_MESSAGE}


def test_missing_model_returns_safe_message(tmp_path: Path) -> None:
    app = create_app(make_settings(tmp_path / "no_model"), load_model=False)
    with TestClient(app) as c:
        assert c.get("/api/health").json()["model_loaded"] is False
        response = c.post("/api/predict", json={"symptoms": ["fever"]})
    assert response.status_code == 503
    assert response.json() == {"error": PREDICTION_FAILURE_MESSAGE}


def test_corrupt_artifacts_do_not_crash_startup(tmp_path: Path) -> None:
    (tmp_path / "model.joblib").write_text("not a model")
    with TestClient(create_app(make_settings(tmp_path))) as c:
        assert c.get("/api/health").json()["model_loaded"] is False


# --- saved results ----------------------------------------------------------
def test_save_list_get_delete(client: TestClient) -> None:
    created = client.post("/api/results", json={"symptoms": ["fever", "cough"], "note": " test "})
    assert created.status_code == 201
    saved = created.json()
    assert saved["note"] == "test" and saved["symptoms"] == ["fever", "cough"]
    assert len(saved["predictions"]) == 3

    assert [r["id"] for r in client.get("/api/results").json()] == [saved["id"]]
    assert client.get(f"/api/results/{saved['id']}").json() == saved
    assert client.delete(f"/api/results/{saved['id']}").status_code == 204
    missing = client.get(f"/api/results/{saved['id']}")
    assert missing.status_code == 404 and missing.json() == {"error": "Saved result not found"}
    assert client.delete(f"/api/results/{saved['id']}").status_code == 404


def test_saved_prediction_is_recomputed_not_trusted(client: TestClient) -> None:
    forged = {"symptoms": ["fever", "cough"],
              "predictions": [{"condition": "forged", "confidence": 100.0}]}
    saved = client.post("/api/results", json=forged).json()
    assert all(p["condition"] != "forged" for p in saved["predictions"])


def test_save_requires_symptoms(client: TestClient) -> None:
    response = client.post("/api/results", json={"symptoms": []})
    assert response.status_code == 400
    assert response.json() == {"error": EMPTY_INPUT_MESSAGE}
    assert client.get("/api/results").json() == []


def test_note_length_limited(client: TestClient) -> None:
    response = client.post("/api/results", json={"symptoms": ["fever"], "note": "x" * 201})
    assert response.status_code == 400


def test_store_uses_parameterised_queries(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "s.db")
    nasty = "'); DROP TABLE saved_results; --"
    result = {"status": "ok", "predictions": [], "recognised_symptoms": [nasty],
              "unknown_symptoms": [], "message": None}
    saved = store.save([nasty], result, note=nasty, model_version=None)
    assert store.get(saved["id"])["note"] == nasty
    assert len(store.list()) == 1


# --- real exported model (skipped until the model is exported) ---------------
@pytest.mark.skipif(not ml_config.MODEL_PATH.exists(), reason="model not exported yet")
def test_real_model_end_to_end(tmp_path: Path) -> None:
    settings = Settings(db_path=tmp_path / "real.db", artifacts_dir=ml_config.ARTIFACTS_DIR,
                        host="127.0.0.1", port=8000)
    with TestClient(create_app(settings)) as c:
        symptoms = [s["name"] for s in c.get("/api/symptoms").json()]
        assert len(symptoms) == 322
        body = c.post("/api/predict", json={"symptoms": symptoms[:4]}).json()
    assert body["status"] in {"ok", "low_confidence", "insufficient_information"}
    assert np.isfinite([p["confidence"] for p in body["predictions"]]).all()
