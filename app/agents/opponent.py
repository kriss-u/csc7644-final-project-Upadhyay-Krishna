"""Opponent agent: generates the strongest counterargument to the user's input."""
import logging
from collections.abc import Callable

from crewai import Agent, Task

from app.agents import make_llm, run_crew
from app.config import settings
from app.prompts import load_template

logger = logging.getLogger(__name__)


_FMT_PLAIN = "Do NOT use markdown formatting (no bold, italics, headers, or LaTeX). Write in clear plain prose."
_FMT_RICH = "You may use markdown formatting where appropriate."


def run_opponent(
    topic: str,
    user_input: str,
    history: str,
    user_position: str = "",
    opponent_position: str = "",
    on_chunk: Callable[[str], None] | None = None,
    plain_text: bool = False,
) -> str:
    """Generate the single strongest counterargument to the user's input."""
    template = load_template("opponent")
    prompt = template.format(
        topic=topic,
        user_input=user_input,
        history=history,
        user_position=user_position,
        opponent_position=opponent_position,
        format_instructions=_FMT_PLAIN if plain_text else _FMT_RICH,
    )

    llm = make_llm(model=settings.ollama_opponent_model, thinking=settings.ollama_thinking_opponent, kv_cache_type=settings.ollama_kv_cache_type)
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
    opponent_position: str = "",
    on_chunk: Callable[[str], None] | None = None,
    plain_text: bool = False,
) -> str:
    """Generate an opening argument for the debate when the opponent goes first."""
    fmt = _FMT_PLAIN if plain_text else _FMT_RICH
    position_line = (
        f"Your assigned position (you MUST argue this and never deviate): "
        f"{opponent_position}\n\n"
        if opponent_position
        else ""
    )
    prompt = (
        f"ROLE:\n"
        f"You are a skilled debate opponent opening the debate.\n\n"
        f"POSITION LOCK:\n"
        f"{position_line}"
        f"SCOPE CONSTRAINT:\n"
        f"Do NOT ask questions. Do NOT offer coaching or feedback. "
        f"Present a single, direct opening argument assertively.\n\n"
        f"EXPECTED OUTPUT FORMAT:\n"
        f"{fmt}\n"
        f"Return a single paragraph. Be direct and assertive. "
        f"Do not preface with phrases like 'I would argue' or 'One could say'.\n\n"
        f"Debate topic: {topic}\n"
    )

    llm = make_llm(model=settings.ollama_opponent_model, thinking=settings.ollama_thinking_opponent, kv_cache_type=settings.ollama_kv_cache_type)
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
