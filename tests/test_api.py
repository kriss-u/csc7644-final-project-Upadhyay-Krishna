"""
API route tests covering the four required scenarios:
  1. Valid turn → opponent + coach in response
  2. Invalid input → 422
  3. Exit turn → evaluation in response
  4. GET /v1/models → correct shape
"""
import json
import uuid
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.api.server import app

client = TestClient(app)

FAKE_EVAL_JSON = json.dumps(
    {
        "clarity": 4,
        "logical_consistency": 3,
        "evidence_quality": 4,
        "rebuttal_strength": 3,
        "summary": "Good session.",
    }
)

_SYSTEM_MSG = {"role": "system", "content": "TOPIC: Universal Basic Income | MODE: conversational"}
_USER_MSG = {"role": "user", "content": "Universal Basic Income reduces poverty significantly."}
_EXIT_MSG = {"role": "user", "content": "exit"}


@pytest.fixture(autouse=True)
def patch_db(sqlite_engine):
    """Redirect all DB access to in-memory SQLite."""
    TestSession = sessionmaker(bind=sqlite_engine)
    with patch("app.core.orchestrator.SessionLocal", TestSession), \
         patch("app.core.token_counter.SessionLocal", TestSession):
        yield


# ── 1. Valid turn ─────────────────────────────────────────────────────────────

@patch("app.agents.opponent.Crew")
@patch("app.agents.opponent.Agent")
@patch("app.agents.coach.Crew")
@patch("app.agents.coach.Agent")
def test_valid_turn(mock_c_agent, mock_c_crew, mock_o_agent, mock_o_crew):
    mock_o_crew.return_value.kickoff.return_value = "UBI would cause inflation."
    mock_c_crew.return_value.kickoff.return_value = "Your structure is clear."

    response = client.post(
        "/v1/chat/completions",
        json={"model": "debate-coach", "messages": [_SYSTEM_MSG, _USER_MSG]},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "chat.completion"
    content = data["choices"][0]["message"]["content"]
    assert "**Opponent:**" in content
    assert "**Coach:**" in content


# ── 2. Invalid input (too short) → 422 ────────────────────────────────────────

def test_invalid_input_returns_422():
    short_msg = {"role": "user", "content": "x"}
    response = client.post(
        "/v1/chat/completions",
        json={"model": "debate-coach", "messages": [_SYSTEM_MSG, short_msg]},
    )
    assert response.status_code == 422


# ── 3. Exit turn → evaluation in response ─────────────────────────────────────

@patch("app.agents.evaluator.Crew")
@patch("app.agents.evaluator.Agent")
def test_exit_turn_returns_evaluation(mock_agent, mock_crew):
    mock_crew.return_value.kickoff.return_value = FAKE_EVAL_JSON

    response = client.post(
        "/v1/chat/completions",
        json={"model": "debate-coach", "messages": [_SYSTEM_MSG, _EXIT_MSG]},
    )
    assert response.status_code == 200
    content = response.json()["choices"][0]["message"]["content"]
    assert "**Session Evaluation**" in content
    assert "Clarity:" in content


# ── 4. Streaming rejected ──────────────────────────────────────────────────────

def test_stream_returns_400():
    response = client.post(
        "/v1/chat/completions",
        json={"model": "debate-coach", "messages": [_SYSTEM_MSG, _USER_MSG], "stream": True},
    )
    assert response.status_code == 400


# ── 5. GET /v1/models ─────────────────────────────────────────────────────────

def test_list_models():
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    assert data["data"][0]["id"] == "debate-coach"
