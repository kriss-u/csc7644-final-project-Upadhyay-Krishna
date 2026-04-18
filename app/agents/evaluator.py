"""Evaluator agent: scores the user's overall debate performance."""
import logging
from collections.abc import Callable

from crewai import Agent, Crew, Task
from pydantic import BaseModel

from app.agents import _ChunkListener, make_llm
from app.prompts import load_template

logger = logging.getLogger(__name__)


class EvaluationOutput(BaseModel):
    clarity: int
    logical_consistency: int
    evidence_quality: int
    rebuttal_strength: int
    summary: str


def run_evaluator(
    history_text: str,
    user_position: str = "",
    on_chunk: Callable[[str], None] | None = None,
) -> EvaluationOutput:
    """Score the user's overall debate performance across the full session."""
    template = load_template("evaluator")
    prompt = template.format(history=history_text, user_position=user_position)

    llm = make_llm()
    agent = Agent(
        role="Debate Evaluator",
        goal="Score the user's overall debate performance across the full session.",
        backstory=(
            "You are a rigorous debate judge who evaluates speakers on clarity, "
            "logical consistency, evidence quality, and rebuttal strength."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    task = Task(
        description=prompt,
        expected_output=(
            "A JSON object with scores for clarity, logical_consistency, "
            "evidence_quality, rebuttal_strength, and a summary string."
        ),
        agent=agent,
        output_pydantic=EvaluationOutput,
    )

    _listener = (
        _ChunkListener(str(agent.id), on_chunk) if on_chunk else None
    )  # noqa: F841
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = crew.kickoff()
    return result.pydantic
