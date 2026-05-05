"""Position agent: converts a debate topic into two clear statement-form positions."""
import logging
from collections.abc import Callable

from crewai import Agent, Crew, Task
from pydantic import BaseModel

from app.agents import make_llm, _ChunkListener
from app.config import settings
from app.prompts import load_template

logger = logging.getLogger(__name__)


class PositionPair(BaseModel):
    """Two opposing declarative positions for a debate topic."""

    for_statement: str
    against_statement: str


def generate_positions(
    topic: str,
    on_chunk: Callable[[str], None] | None = None,
) -> PositionPair:
    """Return a for/against position pair for the given debate topic."""
    template = load_template("position")
    prompt = template.format(topic=topic)

    llm = make_llm(model=settings.ollama_position_model, thinking=settings.ollama_thinking_position, kv_cache_type=settings.ollama_kv_cache_type, temperature=0)
    agent = Agent(
        role="Debate Facilitator",
        goal="Convert the debate topic into two clear, concise, statement-form positions.",
        backstory=(
            "You are an experienced debate facilitator who specialises in framing "
            "complex topics as clear, actionable positions that participants can argue."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    task = Task(
        description=prompt,
        expected_output=(
            "A JSON object with 'for_statement' and 'against_statement', "
            "each a single declarative sentence."
        ),
        agent=agent,
        output_pydantic=PositionPair,
    )

    _listener = (
        _ChunkListener(str(agent.id), on_chunk) if on_chunk else None
    )  # noqa: F841
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = crew.kickoff()

    if result.pydantic is None:
        raise ValueError("Position agent returned no structured output.")

    return result.pydantic
