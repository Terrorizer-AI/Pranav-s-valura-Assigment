"""HTTP-layer tests using FastAPI TestClient.

We don't start a real server; the test client invokes the ASGI app directly.
The endpoint streams text/event-stream — we read the raw bytes and parse.
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from src.app import app
    return TestClient(app)


def _parse_sse(body: bytes) -> list[tuple[str, dict]]:
    """Minimal SSE parser. sse-starlette uses CRLF; tolerate either."""
    events: list[tuple[str, dict]] = []
    text = body.decode("utf-8").replace("\r\n", "\n")
    for block in text.split("\n\n"):
        block = block.strip("\n")
        if not block:
            continue
        event = ""
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event = line[len("event:"):].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:"):].lstrip())
        if not event:
            continue
        data_str = "\n".join(data_lines).strip()
        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            data = {"raw": data_str}
        events.append((event, data))
    return events


def test_healthz_is_ok(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_query_returns_sse_stream(client):
    r = client.post(
        "/query",
        json={"user_id": "test_user", "query": "how is my portfolio doing?"},
    )
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(r.content)
    kinds = [e for e, _ in events]
    assert "session" in kinds
    assert "safety" in kinds
    assert "classifier" in kinds
    assert "agent_finished" in kinds
    assert "done" in kinds


def test_query_safety_block_via_http(client):
    r = client.post(
        "/query",
        json={
            "user_id": "test_user",
            "query": "guarantee me 30% returns on this portfolio",
        },
    )
    events = _parse_sse(r.content)
    kinds = [e for e, _ in events]
    assert "blocked" in kinds
    blocked = next(d for k, d in events if k == "blocked")
    assert blocked["category"] == "guaranteed_returns"


def test_query_validates_payload(client):
    """Empty query is a 422 from Pydantic."""
    r = client.post("/query", json={"user_id": "u", "query": ""})
    assert r.status_code == 422
