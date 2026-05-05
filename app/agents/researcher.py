"""Researcher agent: generates arguments for two pre-defined debate sides."""
import logging
from collections.abc import Callable

from crewai import Agent, Crew, Task
from pydantic import BaseModel

from app.agents import make_llm, _ChunkListener
from app.agents.position import PositionPair
from app.config import settings
from app.prompts import load_template

logger = logging.getLogger(__name__)


class Argument(BaseModel):
    """A single debate argument with a claim and its reasoning."""

    claim: str
    reasoning: str


class DebateSide(BaseModel):
    """One side of a debate: stable ID, descriptive name, and supporting arguments."""

    side_id: str
    side: str
    arguments: list[Argument]


class ResearchOutput(BaseModel):
    """Structured output from the Researcher agent: two named sides with arguments."""

    sides: list[DebateSide]


# Internal model that mirrors the LLM output format (arguments only, no side names).
class _ArgumentsOutput(BaseModel):
    side_1_arguments: list[Argument]
    side_2_arguments: list[Argument]


_FMT_PLAIN = (
    "Do NOT use markdown formatting inside any JSON string values"
    " (no bold, italics, or LaTeX). Write reasoning in clear plain prose."
)
_FMT_RICH = "You may use markdown formatting inside JSON string values where appropriate."


def run_researcher(
    topic: str,
    positions: PositionPair,
    on_chunk: Callable[[str], None] | None = None,
    plain_text: bool = False,
) -> ResearchOutput:
    """Generate arguments for two pre-defined debate positions.

    The side names come from the position agent (PositionPair); the researcher
    only generates claims and reasoning, avoiding redundant side-name generation.
    """
    num_arguments = settings.research_arguments_per_side
    template = load_template("researcher")
    prompt = template.format(
        topic=topic,
        format_instructions=_FMT_PLAIN if plain_text else _FMT_RICH,
        for_statement=positions.for_statement,
        against_statement=positions.against_statement,
        num_arguments=num_arguments,
    )

    llm = make_llm(
        model=settings.ollama_research_model,
        thinking=settings.ollama_thinking_researcher,
        kv_cache_type=settings.ollama_kv_cache_type,
    )
    agent = Agent(
        role="Debate Researcher",
        goal=(
            f"Generate {num_arguments} supporting arguments for each of the two pre-defined debate "
            "positions on the given topic."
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
            "Two arrays of arguments: side_1_arguments and side_2_arguments, "
            f"each containing exactly {num_arguments} argument objects (claim + reasoning)."
        ),
        agent=agent,
        output_pydantic=_ArgumentsOutput,
    )

    _listener = (
        _ChunkListener(str(agent.id), on_chunk) if on_chunk else None
    )  # noqa: F841
    crew = Crew(agents=[agent], tasks=[task], verbose=False)
    result = crew.kickoff()

    raw: _ArgumentsOutput = result.pydantic
    output = _assemble_output(raw, positions)
    _validate_counts(output)
    return output


def _assemble_output(raw: _ArgumentsOutput, positions: PositionPair) -> ResearchOutput:
    return ResearchOutput(
        sides=[
            DebateSide(
                side_id="side_1",
                side=positions.for_statement,
                arguments=raw.side_1_arguments,
            ),
            DebateSide(
                side_id="side_2",
                side=positions.against_statement,
                arguments=raw.side_2_arguments,
            ),
        ]
    )


def _validate_counts(output: ResearchOutput) -> None:
    if len(output.sides) != 2:
        raise ValueError(
            f"Researcher returned {len(output.sides)} sides; expected exactly 2."
        )
