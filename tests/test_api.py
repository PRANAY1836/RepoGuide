from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    settings = Settings(APP_ENV="test", DATA_DIR=tmp_path, SQLITE_DB_PATH=tmp_path / "api.db")
    return TestClient(create_app(settings_override=settings))


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_diagnoses_missing_dependency(client):
    response = client.post("/diagnose", json={
        "repository": "demo/service",
        "run_id": "local-001",
        "log": "ModuleNotFoundError: No module named 'requests'",
    })
    assert response.status_code == 200
    data = response.json()
    assert any("dependency" in item.lower() for item in data["extracted_signals"])
    assert data["candidate_causes"]
    assert data["limitations"]


def test_unknown_failure_does_not_claim_root_cause(client):
    response = client.post("/diagnose", json={"log": "step terminated with code 74"})
    assert response.status_code == 200
    data = response.json()
    assert data["candidate_causes"][0]["title"] == "No known failure signature matched"


def test_rejects_empty_log(client):
    response = client.post("/diagnose", json={"log": ""})
    assert response.status_code == 422
