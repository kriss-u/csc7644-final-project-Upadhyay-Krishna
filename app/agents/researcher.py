"""Researcher agent: generates balanced pro/con arguments for a debate topic."""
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


class ResearchOutput(BaseModel):
    """Structured output from the Researcher agent: three pro and three con arguments."""

    pro: list[Argument]
    con: list[Argument]


def run_researcher(
    topic: str,
    on_chunk: Callable[[str], None] | None = None,
) -> ResearchOutput:
    """Generate balanced pro/con arguments for a debate topic."""
    template = load_template("researcher")
    prompt = template.format(topic=topic)

    llm = make_llm()
    agent = Agent(
        role="Debate Researcher",
        goal="Generate balanced pro and con arguments for the given debate topic.",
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
        expected_output="Exactly 3 pro and 3 con arguments with claim and reasoning.",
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
    for side, args in (("pro", output.pro), ("con", output.con)):
        if len(args) != 3:
            raise ValueError(
                f"Researcher returned {len(args)} {side} arguments; expected exactly 3."
            )
