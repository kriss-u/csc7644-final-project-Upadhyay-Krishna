"""Coach agent: evaluates the user's argument and gives feedback."""
import logging
from collections.abc import Callable

from crewai import Agent, Task

from app.agents import make_llm, run_crew
from app.prompts import load_template

logger = logging.getLogger(__name__)


def run_coach(
    topic: str,
    user_input: str,
    history: str,
    on_chunk: Callable[[str], None] | None = None,
) -> str:
    """Evaluate the user's argument and return plain-text coaching feedback."""
    template = load_template("coach")
    prompt = template.format(topic=topic, user_input=user_input, history=history)

    llm = make_llm()
    agent = Agent(
        role="Debate Coach",
        goal="Evaluate the user's argument quality and give constructive feedback.",
        backstory=(
            "You are an experienced debate coach who helps students improve "
            "their argumentation skills through specific, actionable feedback."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    task = Task(
        description=prompt,
        expected_output=(
            "Three short paragraphs covering structure, clarity, "
            "and one improvement suggestion."
        ),
        agent=agent,
    )

    return run_crew(agent, task, on_chunk=on_chunk)
