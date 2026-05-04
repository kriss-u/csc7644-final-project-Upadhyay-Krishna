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

try:
    import readline  # noqa: F401 — activates GNU readline keybindings for input()
except ImportError:
    pass  # not available on Windows; basic terminal line-editing still works

from app.agents.position import PositionPair, generate_positions
from app.agents.researcher import ResearchOutput, run_researcher
from app.core import colors as C
from app.core import orchestrator
from app.core.validator import ValidationError

_T = TypeVar("_T")

_SPINNER_FRAMES = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
_SPINNER_CLEAR = "\r" + " " * 36 + "\r"


# ── Low-level streaming / spinner helpers ─────────────────────────────────────

def _stream(text: str, color: str = "") -> None:
    """Print each token as it arrives, optionally in *color*."""
    sys.stdout.write(f"{color}{text}" if color else text)
    sys.stdout.flush()


_HINT = f"{C.INFO}  (Press Enter to send, or keep writing…){C.RESET}"
_ERASE_HINT = "\033[2A\r\033[J"  # move up 2 lines, go to start, clear to end of screen


def _read_argument() -> str:
    """
    Read a potentially multi-line argument from stdin using input().

    - Importing readline (above) activates GNU readline keybindings:
      Ctrl+W / Option+Backspace to delete a word, arrow keys, Ctrl+A/E, etc.
    - Blank lines before any content are ignored.
    - After the first content line: print a send/continue hint immediately.
    - Next blank line: erase the hint and submit.
    - Typing more content after the hint: append the line and keep waiting.

    Raises EOFError / KeyboardInterrupt for Ctrl-D / Ctrl-C.
    """
    lines: list[str] = []
    hint_visible = False
    while True:
        line = input()                       # EOFError on Ctrl-D, KeyboardInterrupt on Ctrl-C
        if line == "":
            if not lines:
                continue                     # nothing typed yet — ignore
            # Blank line after content → erase hint and submit
            if hint_visible and sys.stdout.isatty():
                sys.stdout.write(_ERASE_HINT)
                sys.stdout.flush()
            break
        lines.append(line)
        if not hint_visible:
            hint_visible = True
            sys.stdout.write(_HINT + "\n")
            sys.stdout.flush()
    return "\n".join(lines)


def _with_spinner(fn: Callable[[], _T], message: str = "Thinking…") -> _T:
    """
    Run *fn()* on the main thread while displaying a coloured spinner.
    Returns fn's result.
    """
    stop = threading.Event()

    def _spin() -> None:
        for frame in itertools.cycle(_SPINNER_FRAMES):
            if stop.is_set():
                break
            sys.stdout.write(
                f"\r{C.SPINNER}{C.BOLD}{frame}{C.RESET} "
                f"{C.INFO}{message}{C.RESET}"
            )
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


def _make_spinner_stream(role_color: str = C.COACH) -> Callable[[str], None]:
    """
    Returns an on_chunk callback that:
      1. Receives the agent label (e.g. '\\nCoach: ') as the very first call.
      2. Animates a spinner while waiting for the first real LLM token.
      3. Clears the spinner, reprints the coloured label, and streams the rest.

    All streamed text is printed in *role_color*.
    """
    _stop = threading.Event()
    _state: dict = {"label": None, "thread": None}

    def _spin() -> None:
        for frame in itertools.cycle(_SPINNER_FRAMES):
            if _stop.is_set():
                break
            sys.stdout.write(
                f"\r{C.SPINNER}{C.BOLD}{frame}{C.RESET} "
                f"{C.INFO}Waiting for response…{C.RESET}"
            )
            sys.stdout.flush()
            time.sleep(0.08)

    def on_chunk(text: str) -> None:
        if _state["label"] is None:
            # First call is the orchestrator label, e.g. "\nOpponent: "
            _state["label"] = text
            # Print newline only (label reprinted after spinner clears)
            if text.startswith("\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
            t = threading.Thread(target=_spin, daemon=True)
            _state["thread"] = t
            t.start()
        elif not _stop.is_set():
            # First real LLM token: stop spinner, print coloured label + token
            _stop.set()
            _state["thread"].join()
            clean_label = _state["label"].lstrip("\n")
            sys.stdout.write(_SPINNER_CLEAR)
            sys.stdout.write(f"{C.BOLD}{role_color}{clean_label}{C.RESET}{role_color}")
            sys.stdout.write(text)
            sys.stdout.flush()
        else:
            sys.stdout.write(text)
            sys.stdout.flush()

    return on_chunk


def _show_eval_json(ev) -> None:
    """Print the raw evaluation JSON in dim before the structured display."""
    import json
    raw = json.dumps(ev.model_dump(), indent=2)
    sys.stdout.write(f"{C.EVAL_STREAM}{raw}{C.RESET}\n\n")
    sys.stdout.flush()


# ── Research output ───────────────────────────────────────────────────────────

def _stream_research(topic: str) -> ResearchOutput:
    """Run researcher with streaming: spinner until first token, then dim JSON."""
    _stop = threading.Event()
    _started = [False]

    def _spin() -> None:
        for frame in itertools.cycle(_SPINNER_FRAMES):
            if _stop.is_set():
                break
            sys.stdout.write(
                f"\r{C.SPINNER}{C.BOLD}{frame}{C.RESET} "
                f"{C.INFO}Researching topic…{C.RESET}"
            )
            sys.stdout.flush()
            time.sleep(0.08)

    def on_chunk(text: str) -> None:
        if not _started[0]:
            _started[0] = True
            _stop.set()
            t.join()
            sys.stdout.write(_SPINNER_CLEAR)
            sys.stdout.write(C.EVAL_STREAM)
            sys.stdout.flush()
        sys.stdout.write(text)
        sys.stdout.flush()

    t = threading.Thread(target=_spin, daemon=True)
    t.start()
    positions = generate_positions(topic, on_chunk=on_chunk)
    output = run_researcher(topic, positions=positions, on_chunk=on_chunk, plain_text=True)
    _stop.set()
    t.join()
    if _started[0]:
        sys.stdout.write(C.RESET)
    else:
        sys.stdout.write(_SPINNER_CLEAR)
    sys.stdout.flush()
    return output


def _print_research(topic: str) -> ResearchOutput:
    """Run the researcher, stream raw JSON in dim, then print formatted output."""
    print(f"\n{C.header('Research Mode', C.RESEARCH_HEADER)}")
    print(f"{C.BOLD}{C.INFO}Debate topic:{C.RESET} {C.BOLD}{C.RESEARCH_HEADER}{topic}{C.RESET}\n")
    output = _stream_research(topic)
    print()

    for idx, debate_side in enumerate(output.sides):
        sc = C.side_color(idx)
        print(f"{C.BOLD}{sc}{debate_side.side}:{C.RESET}")
        for i, arg in enumerate(debate_side.arguments, 1):
            print(f"  {C.BOLD}{C.RESEARCH_NUM}{i}.{C.RESET} {C.RESEARCH_CLAIM}{arg.claim}{C.RESET}")
            print(f"     {C.RESEARCH_REASON}{arg.reasoning}{C.RESET}")
        print()

    return output


# ── Session modes ─────────────────────────────────────────────────────────────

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
    print(f"\n{C.BOLD}{C.MENU_PROMPT}{prompt}{C.RESET}")
    keys = list(choices.keys())
    for i, key in enumerate(keys, 1):
        print(f"  {C.MENU_NUMBER}{i}.{C.RESET} {choices[key]}")
    while True:
        raw = input(f"{C.INFO}Enter choice:{C.RESET} ").strip()
        if raw in keys:
            return raw
        if raw.isdigit() and 1 <= int(raw) <= len(keys):
            return keys[int(raw) - 1]
        print(f"{C.c(C.OPPONENT, f'Please enter a number between 1 and {len(keys)}.')}")


def _print_evaluation(ev) -> None:
    """Print the structured session evaluation with colour."""
    print(f"\n{C.header('═══ Session Evaluation ═══', C.EVAL_HEADER)}\n")

    scores = [
        ("Clarity              ", ev.clarity),
        ("Logical Consistency  ", ev.logical_consistency),
        ("Evidence Quality     ", ev.evidence_quality),
        ("Rebuttal Strength    ", ev.rebuttal_strength),
    ]
    for name, value in scores:
        sc = C.score_color(value)
        bar = "█" * value + "░" * (5 - value)
        print(
            f"  {C.EVAL_SCORE}{name}{C.RESET}"
            f"{C.BOLD}{sc}{value}/5{C.RESET}  "
            f"{sc}{bar}{C.RESET}"
        )

    print(f"\n{C.BOLD}{C.EVAL_SUMMARY}{ev.summary}{C.RESET}\n")


def _run_conversational(topic: str) -> None:
    sub_mode = _ask_choice(
        "How would you like to practice?",
        {
            "coach": "Coach mode — present your argument, get feedback",
            "opponent": "Opponent mode — debate against the AI",
        },
    )

    # Assign role colours based on mode
    agent_color = C.OPPONENT if sub_mode == "opponent" else C.COACH

    llm_opens = False
    if sub_mode == "opponent":
        starter = _ask_choice(
            "Who should open the debate?",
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

    # Generate and display position statements
    pair: PositionPair = _with_spinner(
        lambda: generate_positions(topic), message="Generating positions…"
    )

    chosen_side = _ask_choice(
        f"Debate topic: {C.BOLD}{topic}{C.RESET}\n"
        f"{C.BOLD}{C.MENU_PROMPT}Which position would you like to argue?{C.RESET}",
        {
            "for": f"{C.c(C.COACH, 'FOR:')}     {pair.for_statement}",
            "against": f"{C.c(C.OPPONENT, 'AGAINST:')} {pair.against_statement}",
        },
    )
    position_text = pair.for_statement if chosen_side == "for" else pair.against_statement
    opponent_position_text = pair.against_statement if chosen_side == "for" else pair.for_statement
    orchestrator.persist_position(session_id, position_text)
    orchestrator.persist_opponent_position(session_id, opponent_position_text)

    print(
        f"\n{C.BOLD}{C.POSITION}You are arguing:{C.RESET} "
        f"{C.POSITION}{position_text}{C.RESET}"
    )
    if sub_mode == "coach":
        print(C.info("Present your argument and the coach will give you feedback."))
    else:
        print(C.info("Debate against the AI opponent."))
    print(C.info("Press Enter on a blank line to submit your turn."))
    print(C.info("Type '/exit' or '/quit' then a blank line to end the session.\n"))

    if llm_opens:
        orchestrator.generate_opponent_opening(
            session_id, on_chunk=_make_spinner_stream(C.OPPONENT), plain_text=True
        )
        sys.stdout.write(C.RESET + "\n\n")
        sys.stdout.flush()

    while True:
        try:
            user_color = C.USER_OPPONENT if sub_mode == "opponent" else C.USER
            sys.stdout.write(f"{C.BOLD}{user_color}You:{C.RESET} ")
            sys.stdout.flush()
            user_input = _read_argument()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{C.info('Session interrupted.')}")
            break

        if not user_input:
            continue

        is_exit = user_input.strip() in ("/exit", "/quit")

        try:
            if is_exit:
                # Spinner while the LLM generates; then show raw JSON + structured output.
                # (The CrewAI chunk-event mechanism does not reliably fire for the
                # evaluator task, so we display the reconstructed JSON after the fact.)
                result = _with_spinner(
                    lambda: orchestrator.handle_turn(
                        session_id=session_id,
                        user_input=user_input,
                        on_chunk=None,
                        plain_text=True,
                    ),
                    message="Evaluating your session…",
                )
                print()
                if result.evaluation is not None:
                    _show_eval_json(result.evaluation)
            else:
                result = orchestrator.handle_turn(
                    session_id=session_id,
                    user_input=user_input,
                    on_chunk=_make_spinner_stream(agent_color),
                    plain_text=True,
                )
                sys.stdout.write(C.RESET + "\n\n")
                sys.stdout.flush()
        except ValidationError as exc:
            print(f"\n{C.c(C.OPPONENT, f'[Validation error] {exc}')}\n")
            continue

        if result.evaluation is not None:
            _print_evaluation(result.evaluation)
            break


# ── Entry point ───────────────────────────────────────────────────────────────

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
