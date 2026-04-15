"""Opponent agent: generates the strongest counterargument to the user's input."""
import logging
from collections.abc import Callable

from crewai import Agent, Task

from app.agents import make_llm, run_crew
from app.prompts import load_template

logger = logging.getLogger(__name__)


def run_opponent(
    topic: str,
    user_input: str,
    history: str,
    on_chunk: Callable[[str], None] | None = None,
) -> str:
    """Generate the single strongest counterargument to the user's input."""
    template = load_template("opponent")
    prompt = template.format(topic=topic, user_input=user_input, history=history)

    llm = make_llm()
    agent = Agent(
        role="Debate Opponent",
        goal="Challenge the user's argument with the single strongest possible counterargument.",
        backstory=(
            "You are a formidable debate opponent who always identifies the weakest "
            "point in your adversary's reasoning and attacks it precisely."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    task = Task(
        description=prompt,
        expected_output="A single paragraph containing the strongest counterargument.",
        agent=agent,
    )

    return run_crew(agent, task, on_chunk=on_chunk)
