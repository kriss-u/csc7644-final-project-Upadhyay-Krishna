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


def run_opponent_opening(
    topic: str,
    on_chunk: Callable[[str], None] | None = None,
) -> str:
    """Generate an opening argument for the debate when the opponent goes first."""
    prompt = (
        f"ROLE:\n"
        f"You are a skilled debate opponent opening the debate.\n\n"
        f"SCOPE CONSTRAINT:\n"
        f"Do NOT ask questions. Do NOT offer coaching or feedback. "
        f"Present a single, direct opening argument assertively.\n\n"
        f"EXPECTED OUTPUT FORMAT:\n"
        f"Return a single paragraph of plain text. Be direct and assertive. "
        f"Do not preface with phrases like 'I would argue' or 'One could say'.\n\n"
        f"Debate topic: {topic}\n"
    )

    llm = make_llm()
    agent = Agent(
        role="Debate Opponent",
        goal="Open the debate with the single strongest possible argument for your side.",
        backstory=(
            "You are a formidable debate opponent who always leads with a precise, "
            "powerful opening statement that puts your adversary on the back foot."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    task = Task(
        description=prompt,
        expected_output="A single paragraph containing a strong opening argument.",
        agent=agent,
    )

    return run_crew(agent, task, on_chunk=on_chunk)
