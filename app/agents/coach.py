"""Coach agent: evaluates the user's argument and gives feedback."""
import logging
from collections.abc import Callable

from crewai import Agent, Task

from app.agents import make_llm, run_crew
from app.config import settings
from app.prompts import load_template

logger = logging.getLogger(__name__)


_FMT_PLAIN = "Do NOT use markdown formatting (no bold, italics, headers, or LaTeX). Write in clear plain prose."
_FMT_RICH = "You may use markdown formatting where appropriate."


def run_coach(
    topic: str,
    user_input: str,
    history: str,
    user_position: str = "",
    on_chunk: Callable[[str], None] | None = None,
    plain_text: bool = False,
) -> str:
    """Evaluate the user's argument and return coaching feedback."""
    template = load_template("coach")
    prompt = template.format(
        topic=topic,
        user_input=user_input,
        history=history,
        user_position=user_position,
        format_instructions=_FMT_PLAIN if plain_text else _FMT_RICH,
    )

    llm = make_llm(model=settings.ollama_coach_model, thinking=settings.ollama_thinking_coach, kv_cache_type=settings.ollama_kv_cache_type)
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
