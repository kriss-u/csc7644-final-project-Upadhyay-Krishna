"""Summarizer agent: compresses old conversation turns into a prose summary."""
import logging
from collections.abc import Callable

from crewai import Agent, Task

from app.agents import make_llm, run_crew
from app.config import settings
from app.prompts import load_template

logger = logging.getLogger(__name__)


def run_summarizer(
    turns_text: str,
    on_chunk: Callable[[str], None] | None = None,
) -> str:
    """Compress a set of old conversation turns into a single prose summary."""
    template = load_template("summarizer")
    prompt = template.format(turns=turns_text)

    llm = make_llm(settings.ollama_summarizer_model, thinking=settings.ollama_thinking_summarizer, kv_cache_type=settings.ollama_kv_cache_type)
    agent = Agent(
        role="Conversation Summarizer",
        goal="Condense older debate turns into a compact prose summary that preserves key context.",
        backstory=(
            "You are an expert at distilling long conversations into concise "
            "summaries without losing the essential points."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
    )

    task = Task(
        description=prompt,
        expected_output=(
            "A single prose paragraph of at most 200 words summarising the debate turns."
        ),
        agent=agent,
    )

    return run_crew(agent, task, on_chunk=on_chunk)
