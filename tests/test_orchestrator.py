"""
Orchestrator tests.
DB uses in-memory SQLite (via conftest). Agents are mocked.
"""
import json
import uuid
from unittest.mock import patch

import pytest

from app.core.orchestrator import TurnResult, get_or_create_session, handle_turn
from app.db.models import Evaluation, Session, Turn
from app.db.session import SessionLocal


FAKE_EVAL_JSON = json.dumps(
    {
        "clarity": 4,
        "logical_consistency": 3,
        "evidence_quality": 4,
        "rebuttal_strength": 3,
        "summary": "Good session.",
    }
)


@pytest.fixture(autouse=True)
def patch_session_local(sqlite_engine):
    """Redirect SessionLocal to the in-memory SQLite engine for all orchestrator tests."""
    from sqlalchemy.orm import sessionmaker
    TestSession = sessionmaker(bind=sqlite_engine)
    with patch("app.core.orchestrator.SessionLocal", TestSession), \
         patch("app.core.token_counter.SessionLocal", TestSession):
        yield


def _make_session(topic: str = "UBI", mode: str = "conversational") -> uuid.UUID:
    sid = str(uuid.uuid4())
    return get_or_create_session(session_id=sid, topic=topic, mode=mode)


@patch("app.agents.opponent.Crew")
@patch("app.agents.opponent.Agent")
@patch("app.agents.coach.Crew")
@patch("app.agents.coach.Agent")
def test_handle_turn_returns_turn_result(mock_c_agent, mock_c_crew, mock_o_agent, mock_o_crew):
    mock_o_crew.return_value.kickoff.return_value = "Counter: UBI causes inflation."
    mock_c_crew.return_value.kickoff.return_value = "Your structure is good."

    session_id = _make_session()
    result = handle_turn(session_id=session_id, user_input="UBI reduces poverty.")

    assert isinstance(result, TurnResult)
    assert result.evaluation is None
    assert "inflation" in result.opponent
    assert "structure" in result.coach


@patch("app.agents.evaluator.Crew")
@patch("app.agents.evaluator.Agent")
def test_handle_turn_exit_returns_evaluation(mock_agent, mock_crew):
    mock_crew.return_value.kickoff.return_value = FAKE_EVAL_JSON

    session_id = _make_session()
    result = handle_turn(session_id=session_id, user_input="exit")

    assert result.evaluation is not None
    assert result.opponent == ""
    assert result.coach == ""
    assert 1 <= result.evaluation.clarity <= 5


def test_handle_turn_invalid_input_raises():
    from app.core.validator import ValidationError
    session_id = _make_session()
    with pytest.raises(ValidationError):
        handle_turn(session_id=session_id, user_input="")


def test_get_or_create_session_is_idempotent():
    sid_str = str(uuid.uuid4())
    first = get_or_create_session(session_id=sid_str, topic="Topic A", mode="conversational")
    second = get_or_create_session(session_id=sid_str, topic="Topic A", mode="conversational")
    assert first == second
