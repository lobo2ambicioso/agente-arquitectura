import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.main import app

client = TestClient(app)


def test_health_sin_servicios() -> None:
    """Sin Qdrant/Ollama accesibles, la API sigue viva y los reporta como False."""
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert isinstance(body["qdrant"], bool)
    assert isinstance(body["ollama"], bool)
    assert isinstance(body["llm"], bool)


def test_health_con_servicios(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_check(settings: object) -> dict[str, bool]:
        return {"qdrant": True, "ollama": True}

    monkeypatch.setattr(main, "check_services", fake_check)
    resp = client.get("/health")
    assert resp.json() == {"status": "ok", "qdrant": True, "ollama": True}
