"""Researcher agent: generates named debate sides with supporting arguments."""
import logging
from collections.abc import Callable

from crewai import Agent, Crew, Task
from pydantic import BaseModel

from app.agents import make_llm, _ChunkListener
from app.prompts import load_template

logger = logging.getLogger(__name__)


class Argument(BaseModel):
    """A single debate argument with a claim and its reasoning."""

    claim: str
    reasoning: str


class DebateSide(BaseModel):
    """One side of a debate: a descriptive name and its supporting arguments."""

    side: str
    arguments: list[Argument]


class ResearchOutput(BaseModel):
    """Structured output from the Researcher agent: two named sides, each with eight arguments."""

    sides: list[DebateSide]


_FMT_PLAIN = "Do NOT use markdown formatting inside any JSON string values (no bold, italics, or LaTeX). Write reasoning in clear plain prose."
_FMT_RICH = "You may use markdown formatting inside JSON string values where appropriate."


def run_researcher(
    topic: str,
    on_chunk: Callable[[str], None] | None = None,
    plain_text: bool = False,
) -> ResearchOutput:
    """Generate two named debate positions with supporting arguments for a topic."""
    template = load_template("researcher")
    prompt = template.format(
        topic=topic,
        format_instructions=_FMT_PLAIN if plain_text else _FMT_RICH,
    )

    llm = make_llm()
    agent = Agent(
        role="Debate Researcher",
        goal=(
            "Identify the two opposing positions on the debate topic, give each a "
            "descriptive name, and generate eight supporting arguments per side."
        ),
        backstory=(
            "You are an expert researcher with deep knowledge across many domains. "
            "You produce rigorous, balanced arguments without taking sides."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    task = Task(
        description=prompt,
        expected_output=(
            "Two named debate sides, each with exactly 8 arguments "
            "(claim and reasoning per argument)."
        ),
        agent=agent,
        output_pydantic=ResearchOutput,
    )

    _listener = (
        _ChunkListener(str(agent.id), on_chunk) if on_chunk else None
    )  # noqa: F841
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = crew.kickoff()

    output: ResearchOutput = result.pydantic
    _validate_counts(output)
    return output


def _validate_counts(output: ResearchOutput) -> None:
    if len(output.sides) != 2:
        raise ValueError(
            f"Researcher returned {len(output.sides)} sides; expected exactly 2."
        )
    for debate_side in output.sides:
        if len(debate_side.arguments) != 8:
            raise ValueError(
                f"Researcher returned {len(debate_side.arguments)} arguments for side "
                f"'{debate_side.side}'; expected exactly 8."
            )
