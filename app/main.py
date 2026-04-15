"""
CLI entrypoint for the debate coach system.

Usage:
    docker compose exec app python app/main.py \
        --mode conversational --topic "Universal Basic Income"
    docker compose exec app python app/main.py \
        --mode report --topic "Remote work productivity"
"""
import argparse
import uuid

from app.agents.researcher import run_researcher
from app.core import orchestrator
from app.core.validator import ValidationError


def _stream(text: str) -> None:
    """Print each token as it arrives from Ollama."""
    print(text, end="", flush=True)


def _print_research(topic: str) -> None:
    print(f"\n=== Research: {topic} ===")
    print("Researching topic (this may take a moment)...\n")

    output = run_researcher(topic, on_chunk=_stream)
    print("\n")

    print("PRO arguments:")
    for i, arg in enumerate(output.pro, 1):
        print(f"  {i}. {arg.claim}")
        print(f"     {arg.reasoning}")

    print("\nCON arguments:")
    for i, arg in enumerate(output.con, 1):
        print(f"  {i}. {arg.claim}")
        print(f"     {arg.reasoning}")
    print()


def _run_report(topic: str) -> None:
    _print_research(topic)


def _run_conversational(topic: str) -> None:
    session_id = orchestrator.get_or_create_session(
        session_id=str(uuid.uuid4()),
        topic=topic,
        mode="conversational",
    )

    _print_research(topic)

    print(f"Debate topic: {topic}")
    print("Type your argument and press Enter. Type 'exit' or 'quit' to end the session.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession interrupted.")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("Evaluating your session (this may take a moment)...\n")

        try:
            result = orchestrator.handle_turn(
                session_id=session_id,
                user_input=user_input,
                on_chunk=_stream,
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
