"""Evaluator agent: scores the user's overall debate performance."""
import json
import logging
import re
from collections.abc import Callable
from typing import Any

from crewai import Agent, Crew, Task
from json_repair import repair_json
from pydantic import BaseModel, Field, ValidationError, model_validator

from app.agents import _ChunkListener, make_llm
from app.config import settings
from app.prompts import load_template

logger = logging.getLogger(__name__)

_MAX_RETRIES = 2


class EvaluationOutput(BaseModel):
    clarity: int = Field(ge=1, le=5)
    logical_consistency: int = Field(ge=1, le=5)
    evidence_quality: int = Field(ge=1, le=5)
    rebuttal_strength: int = Field(ge=1, le=5)
    summary: str

    @model_validator(mode="before")
    @classmethod
    def _coerce_common_alt_shape(cls, value: Any) -> Any:
        """Normalize alternate shapes the LLM sometimes returns."""
        if not isinstance(value, dict):
            return value

        if all(
            key in value
            for key in [
                "clarity",
                "logical_consistency",
                "evidence_quality",
                "rebuttal_strength",
                "summary",
            ]
        ):
            return value

        # {'scores': {'clarity': N, ..., 'summary'?: '...'}, 'summary'?: '...'}
        if "scores" in value and isinstance(value.get("scores"), dict):
            scores = value["scores"]
            summary = (
                value.get("summary")
                or scores.get("summary")
                or value.get("critique")
                or ""
            )
            if isinstance(summary, list):
                summary = " ".join(str(s) for s in summary)
            return {
                "clarity": scores.get("clarity"),
                "logical_consistency": scores.get("logical_consistency"),
                "evidence_quality": scores.get("evidence_quality"),
                "rebuttal_strength": scores.get("rebuttal_strength"),
                "summary": str(summary),
            }

        return value


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of a freeform string and repair it."""
    # Try direct parse first.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find the first {...} block in the text.
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(repair_json(match.group()))
        except Exception:
            pass

    raise ValueError(f"No valid JSON object found in evaluator output: {text[:200]!r}")


def _parse_evaluator_result(result: Any) -> EvaluationOutput:
    """Normalize Crew kickoff output across object/string/dict variants."""
    if isinstance(result, EvaluationOutput):
        return result

    if isinstance(result, dict):
        return EvaluationOutput.model_validate(result)

    raw: str | None = None
    if isinstance(result, str):
        raw = result
    elif hasattr(result, "raw") and isinstance(result.raw, str):
        raw = result.raw

    if raw is not None:
        return EvaluationOutput.model_validate(_extract_json(raw))

    raise ValueError(f"Unrecognized evaluator result type: {type(result)}")


def run_evaluator(
    history_text: str,
    user_position: str = "",
    on_chunk: Callable[[str], None] | None = None,
) -> EvaluationOutput:
    """Score the user's overall debate performance across the full session."""
    template = load_template("evaluator")
    prompt = template.format(history=history_text, user_position=user_position)

    llm = make_llm(model=settings.ollama_evaluator_model, thinking=settings.ollama_thinking_evaluator, kv_cache_type=settings.ollama_kv_cache_type)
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
            "A JSON object with exactly these five keys: clarity, logical_consistency, "
            "evidence_quality, rebuttal_strength (each an integer 1-5), and summary (a string)."
        ),
        agent=agent,
    )

    _listener = (
        _ChunkListener(str(agent.id), on_chunk) if on_chunk else None
    )  # noqa: F841
    crew = Crew(agents=[agent], tasks=[task], verbose=False)

    last_exc: Exception | None = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            result = crew.kickoff()
            return _parse_evaluator_result(result)
        except (ValidationError, ValueError, Exception) as exc:
            last_exc = exc
            logger.warning("Evaluator attempt %d/%d failed: %s", attempt, _MAX_RETRIES, exc)

    raise RuntimeError(
        f"Evaluator failed after {_MAX_RETRIES} attempts."
    ) from last_exc
