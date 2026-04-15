"""Evaluator agent: scores the user's overall debate performance."""
import json
import logging
from collections.abc import Callable

from crewai import Agent, Task
from pydantic import BaseModel

from app.agents import make_llm, run_crew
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
    on_chunk: Callable[[str], None] | None = None,
) -> EvaluationOutput:
    """Score the user's overall debate performance across the full session."""
    template = load_template("evaluator")
    prompt = template.format(history=history_text)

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
    )

    raw = run_crew(agent, task, on_chunk=on_chunk)

    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start == -1 or end == 0:
        logger.error("Evaluator returned no JSON: %s", raw)
        raise ValueError("Evaluator agent returned no parseable JSON output.")

    data = json.loads(raw[start:end])
    return EvaluationOutput.model_validate(data)
