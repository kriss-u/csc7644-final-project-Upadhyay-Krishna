"""Summarizer agent: compresses old conversation turns into a prose summary."""
import logging

from crewai import Agent, Task

from app.agents import make_llm, run_crew
from app.prompts import load_template

logger = logging.getLogger(__name__)


def run_summarizer(turns_text: str) -> str:
    """Compress a set of old conversation turns into a single prose summary."""
    template = load_template("summarizer")
    prompt = template.format(turns=turns_text)

    llm = make_llm()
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

    # No on_chunk: summarizer runs silently as an internal background operation.
    return run_crew(agent, task)
