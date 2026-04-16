"""
CLI entrypoint for the debate coach system.

Usage:
    docker compose exec app python app/main.py \
        --mode conversational --topic "Universal Basic Income"
    docker compose exec app python app/main.py \
        --mode report --topic "Remote work productivity"
"""
import argparse
import itertools
import sys
import threading
import time
import uuid
from collections.abc import Callable
from typing import TypeVar

from app.agents.position import PositionPair, generate_positions
from app.agents.researcher import ResearchOutput, run_researcher
from app.core import orchestrator
from app.core.validator import ValidationError

_T = TypeVar("_T")

_SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
_SPINNER_CLEAR = "\r" + " " * 24 + "\r"


def _stream(text: str) -> None:
    """Print each token as it arrives from Ollama."""
    print(text, end="", flush=True)


def _with_spinner(fn: Callable[[], _T]) -> _T:
    """Run fn() on the main thread while displaying a spinner; return its result."""
    stop = threading.Event()

    def _spin() -> None:
        for frame in itertools.cycle(_SPINNER_FRAMES):
            if stop.is_set():
                break
            sys.stdout.write(f"\r{frame} Waiting for response...")
            sys.stdout.flush()
            time.sleep(0.08)

    t = threading.Thread(target=_spin, daemon=True)
    t.start()
    try:
        return fn()
    finally:
        stop.set()
        t.join()
        sys.stdout.write(_SPINNER_CLEAR)
        sys.stdout.flush()


def _make_spinner_stream() -> Callable[[str], None]:
    """
    Returns an on_chunk callback that animates a spinner between the agent
    label and the first LLM token, then switches to plain streaming.

    The orchestrator injects the agent label (e.g. '\\nCoach: ') as the very
    first on_chunk call before the LLM begins.  The spinner overwrites that
    line while waiting.  When the first real token arrives the spinner is
    cleared, the label is reprinted, and streaming continues as normal.
    """
    _stop = threading.Event()
    _state: dict = {"label": None, "thread": None}

    def _spin() -> None:
        for frame in itertools.cycle(_SPINNER_FRAMES):
            if _stop.is_set():
                break
            sys.stdout.write(f"\r{frame} Waiting for response...")
            sys.stdout.flush()
            time.sleep(0.08)

    def on_chunk(text: str) -> None:
        if _state["label"] is None:
            # First call is the orchestrator label, e.g. "\nCoach: "
            _state["label"] = text
            sys.stdout.write(text)
            sys.stdout.flush()
            t = threading.Thread(target=_spin, daemon=True)
            _state["thread"] = t
            t.start()
        elif not _stop.is_set():
            # First real LLM token: stop spinner, restore label, begin streaming
            _stop.set()
            _state["thread"].join()
            label = _state["label"].lstrip("\n")
            sys.stdout.write(_SPINNER_CLEAR)
            sys.stdout.write(label)
            sys.stdout.write(text)
            sys.stdout.flush()
        else:
            sys.stdout.write(text)
            sys.stdout.flush()

    return on_chunk


def _print_research(topic: str) -> ResearchOutput:
    """Run the researcher, print the formatted output, and return the result."""
    print(f"\n=== Research: {topic} ===")
    output = _with_spinner(lambda: run_researcher(topic))
    print()

    for debate_side in output.sides:
        print(f"{debate_side.side}:")
        for i, arg in enumerate(debate_side.arguments, 1):
            print(f"  {i}. {arg.claim}")
            print(f"     {arg.reasoning}")
        print()

    return output


def _run_report(topic: str) -> None:
    session_id = orchestrator.get_or_create_session(
        session_id=str(uuid.uuid4()),
        topic=topic,
        mode="report",
    )
    output = _print_research(topic)
    orchestrator.persist_research(session_id, output)


def _ask_choice(prompt: str, choices: dict[str, str]) -> str:
    """Display a numbered menu from *choices* and return the selected key."""
    print(prompt)
    keys = list(choices.keys())
    for i, key in enumerate(keys, 1):
        print(f"  {i}. {choices[key]}")
    while True:
        raw = input("Enter choice: ").strip()
        if raw in keys:
            return raw
        if raw.isdigit() and 1 <= int(raw) <= len(keys):
            return keys[int(raw) - 1]
        print(f"Please enter a number between 1 and {len(keys)}.")


def _run_conversational(topic: str) -> None:
    sub_mode = _ask_choice(
        "\nHow would you like to practice?",
        {
            "coach": "Coach mode — present your argument, get feedback",
            "opponent": "Opponent mode — debate against the AI",
        },
    )

    llm_opens = False
    if sub_mode == "opponent":
        starter = _ask_choice(
            "\nWho should open the debate?",
            {
                "user": "I will present the first argument",
                "llm": "The opponent should open",
            },
        )
        llm_opens = starter == "llm"

    session_id = orchestrator.get_or_create_session(
        session_id=str(uuid.uuid4()),
        topic=topic,
        mode=sub_mode,
    )

    # Generate and display clear position statements so the user knows what they're arguing
    print("\nGenerating debate positions...")
    pair: PositionPair = _with_spinner(lambda: generate_positions(topic))

    chosen_side = _ask_choice(
        f"\nDebate topic: {topic}\nWhich position would you like to argue?",
        {
            "for": f"FOR:     {pair.for_statement}",
            "against": f"AGAINST: {pair.against_statement}",
        },
    )
    position_text = pair.for_statement if chosen_side == "for" else pair.against_statement
    orchestrator.persist_position(session_id, position_text)

    print(f"\nYou are arguing: {position_text}")
    if sub_mode == "coach":
        print("Present your argument and the coach will give you feedback.")
    else:
        print("Debate against the AI opponent.")
    print("Type 'exit' or 'quit' to end the session and receive an evaluation.\n")

    if llm_opens:
        orchestrator.generate_opponent_opening(session_id, on_chunk=_make_spinner_stream())
        print("\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession interrupted.")
            break

        if not user_input:
            continue

        is_exit = user_input.lower() in ("exit", "quit")
        if is_exit:
            print("Evaluating your session (this may take a moment)...\n")

        # Use a spinner while waiting for the agent; plain stream for evaluation
        # (the eval path already shows a "please wait" message above)
        callback = _stream if is_exit else _make_spinner_stream()

        try:
            result = orchestrator.handle_turn(
                session_id=session_id,
                user_input=user_input,
                on_chunk=callback,
            )
        except ValidationError as exc:
            print(f"\n[Validation error] {exc}\n")
            continue

        print("\n")

        if result.evaluation is not None:
            ev = result.evaluation
            print("=== Session Evaluation ===")
            print(f"Clarity:              {ev.clarity}/5")
            print(f"Logical Consistency:  {ev.logical_consistency}/5")
            print(f"Evidence Quality:     {ev.evidence_quality}/5")
            print(f"Rebuttal Strength:    {ev.rebuttal_strength}/5")
            print(f"\n{ev.summary}\n")
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="Debate Coach CLI")
    parser.add_argument(
        "--mode",
        choices=["conversational", "report"],
        default="conversational",
        help=(
            "Session mode: 'conversational' for live debate, "
            "'report' for one-shot argument generation."
        ),
    )
    parser.add_argument(
        "--topic",
        required=True,
        help="The debate topic.",
    )
    args = parser.parse_args()

    if args.mode == "report":
        _run_report(args.topic)
    else:
        _run_conversational(args.topic)


if __name__ == "__main__":
    main()
