"""Researcher agent: generates balanced pro/con arguments for a debate topic."""
import json
import logging
from collections.abc import Callable

from crewai import Agent, Task
from pydantic import BaseModel

from app.agents import make_llm, run_crew
from app.prompts import load_template

logger = logging.getLogger(__name__)


class Argument(BaseModel):
    claim: str
    reasoning: str


class ResearchOutput(BaseModel):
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
        expected_output="A JSON object with 'pro' and 'con' lists of argument objects.",
        agent=agent,
    )

    raw = run_crew(agent, task, on_chunk=on_chunk)

    # Extract JSON from the response (model may wrap it in prose)
    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start == -1 or end == 0:
        logger.error("Researcher returned no JSON: %s", raw)
        raise ValueError("Researcher agent returned no parseable JSON output.")

    data = json.loads(raw[start:end])
    return ResearchOutput.model_validate(data)
