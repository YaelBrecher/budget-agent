"""Desktop backend (track B): streamed events, HITL resume, upload, summary, client header."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from agent import server
from tests.conftest import SAMPLE
from tests.fake_llm import FakeLLM, install

H = {"X-Budget-Agent": "1"}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-123")
    monkeypatch.setattr(server, "_graph", None)
    server._threads.clear()
    return TestClient(server.app)


def _events(response: Any) -> list[dict[str, Any]]:
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_info(client: TestClient) -> None:
    data = client.get("/api/info").json()
    assert data["has_key"] is True
    assert data["default_model"] in data["models"]
    assert any(t["name"] == "search_budget_tips" for t in data["tools"])


def test_post_requires_client_header(client: TestClient) -> None:
    assert client.post("/api/chat", json={"thread_id": "t", "text": "x"}).status_code == 403


def test_refusal_stream(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, FakeLLM(route="refuse"))
    body = {"thread_id": "t1", "text": "מי ניצח?"}
    events = _events(client.post("/api/chat", headers=H, json=body))
    types = [e["type"] for e in events]
    assert {"type": "node", "name": "guardrail"} in events
    assert "message" in types and types[-2:] == ["usage", "done"]


def test_upload_analyze_approve(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, FakeLLM())
    content = base64.b64encode(SAMPLE.read_bytes()).decode()
    path = client.post("/api/upload", headers=H, json={"name": "bank.csv", "content_b64": content})
    assert path.status_code == 200
    body = {"thread_id": "t2", "text": f'נתח את הקובץ "{path.json()["path"]}"'}
    events = _events(client.post("/api/chat", headers=H, json=body))
    names = [e["name"] for e in events if e["type"] == "node"]
    assert {"load_transactions", "categorize", "evaluate_report", "approve_save"} <= set(names)
    approval = next(e for e in events if e["type"] == "approval")
    assert approval["action"] == "save_budget_report"

    decision = {"thread_id": "t2", "approved": True}
    resumed = _events(client.post("/api/resume", headers=H, json=decision))
    assert any(e["type"] == "message" and "הדוח נשמר" in e["content"] for e in resumed)
    assert Path("reports/budget_report_2026-11.md").is_file()

    summary = client.post("/api/summary", headers=H, json={"thread_id": "t2"}).json()
    assert Path(summary["path"]).is_file() and "תקציר" in summary["text"]


def test_missing_key_is_a_clear_error(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENROUTER_API_KEY")
    events = _events(client.post("/api/chat", headers=H, json={"thread_id": "t3", "text": "שלום"}))
    assert events[0]["type"] == "error" and "OPENROUTER_API_KEY" in events[0]["message"]


def test_upload_rejects_non_csv(client: TestClient) -> None:
    bad = client.post("/api/upload", headers=H, json={"name": "a.exe", "content_b64": "AA=="})
    assert bad.status_code == 400
