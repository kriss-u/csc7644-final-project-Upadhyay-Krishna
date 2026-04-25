"""
Agent output structure tests.
All CrewAI / Ollama calls are mocked — no network required.
"""

import json
from unittest.mock import MagicMock, patch

from app.agents.coach import run_coach
from app.agents.evaluator import EvaluationOutput, run_evaluator
from app.agents.opponent import run_opponent
from app.agents.researcher import DebateSide, ResearchOutput, run_researcher
from app.agents.summarizer import run_summarizer


def _make_crew_mock(return_value: str):
    """Return a mock that makes Crew().kickoff() return return_value."""
    mock_crew_instance = MagicMock()
    mock_crew_instance.kickoff.return_value = return_value
    mock_crew_cls = MagicMock(return_value=mock_crew_instance)
    return mock_crew_cls


FAKE_RESEARCH_JSON = json.dumps(
    {
        "sides": [
            {
                "side": "UBI reduces poverty and inequality",
                "arguments": [
                    {
                        "claim": "UBI provides a guaranteed income floor.",
                        "reasoning": "It ensures no one falls below a minimum standard of living.",
                    },
                    {
                        "claim": "UBI reduces the stigma of welfare.",
                        "reasoning": "Universal payments carry no means-test and no shame.",
                    },
                    {
                        "claim": "UBI enables workers to leave exploitative jobs.",
                        "reasoning": "A safety net gives workers bargaining power.",
                    },
                ],
            },
            {
                "side": "UBI is fiscally unsustainable",
                "arguments": [
                    {
                        "claim": "UBI is prohibitively expensive.",
                        "reasoning": "Funding it requires major tax increases or cuts to other programs.",
                    },
                    {
                        "claim": "UBI may reduce labour supply.",
                        "reasoning": "Guaranteed income could discourage some people from working.",
                    },
                    {
                        "claim": "UBI does not target those most in need.",
                        "reasoning": "Giving equal payments to wealthy citizens wastes resources.",
                    },
                ],
            },
        ]
    }
)

FAKE_EVAL_JSON = json.dumps(
    {
        "clarity": 4,
        "logical_consistency": 3,
        "evidence_quality": 4,
        "rebuttal_strength": 3,
        "summary": "The user made solid arguments overall.",
    }
)

FAKE_EVAL_ALT_JSON = json.dumps(
    {
        "score": 4.5,
        "critique": "Strong argument flow overall, with minor inconsistency.",
    }
)


@patch("app.agents.researcher.Crew")
@patch("app.agents.researcher.Agent")
def test_researcher_output_structure(mock_agent, mock_crew):
    mock_crew.return_value.kickoff.return_value = FAKE_RESEARCH_JSON
    result = run_researcher("Universal Basic Income")
    assert isinstance(result, ResearchOutput)
    assert len(result.sides) == 2
    for debate_side in result.sides:
        assert isinstance(debate_side, DebateSide)
        assert debate_side.side
        assert len(debate_side.arguments) == 3
        assert debate_side.arguments[0].claim
        assert debate_side.arguments[0].reasoning


@patch("app.agents.coach.Crew")
@patch("app.agents.coach.Agent")
def test_coach_returns_string(mock_agent, mock_crew):
    mock_crew.return_value.kickoff.return_value = (
        "Structure is good. Clarity needs work. Try adding evidence."
    )
    result = run_coach(topic="UBI", user_input="UBI helps everyone", history="")
    assert isinstance(result, str)
    assert len(result) > 0


@patch("app.agents.opponent.Crew")
@patch("app.agents.opponent.Agent")
def test_opponent_returns_string(mock_agent, mock_crew):
    mock_crew.return_value.kickoff.return_value = "UBI would cause inflation."
    result = run_opponent(topic="UBI", user_input="UBI helps everyone", history="")
    assert isinstance(result, str)
    assert len(result) > 0


@patch("app.agents.summarizer.Crew")
@patch("app.agents.summarizer.Agent")
def test_summarizer_returns_string(mock_agent, mock_crew):
    mock_crew.return_value.kickoff.return_value = (
        "The user argued for UBI while the opponent raised cost concerns."
    )
    result = run_summarizer(turns_text="[USER]: UBI is good\n[OPPONENT]: Too expensive")
    assert isinstance(result, str)
    assert len(result) > 0


@patch("app.agents.evaluator.Crew")
@patch("app.agents.evaluator.Agent")
def test_evaluator_output_structure(mock_agent, mock_crew):
    mock_crew.return_value.kickoff.return_value = FAKE_EVAL_JSON
    result = run_evaluator(history_text="[USER]: UBI is good")
    assert isinstance(result, EvaluationOutput)
    assert 1 <= result.clarity <= 5
    assert 1 <= result.logical_consistency <= 5
    assert 1 <= result.evidence_quality <= 5
    assert 1 <= result.rebuttal_strength <= 5
    assert isinstance(result.summary, str)


@patch("app.agents.evaluator.Crew")
@patch("app.agents.evaluator.Agent")
def test_evaluator_accepts_score_critique_shape(mock_agent, mock_crew):
    mock_crew.return_value.kickoff.return_value = FAKE_EVAL_ALT_JSON
    result = run_evaluator(history_text="[USER]: UBI is good")

    assert isinstance(result, EvaluationOutput)
    assert result.clarity == 4
    assert result.logical_consistency == 4
    assert result.evidence_quality == 4
    assert result.rebuttal_strength == 4
    assert "Strong argument flow" in result.summary
