"""POST /v1/chat/completions — OpenAI-compatible endpoint with full debate setup flow.

OpenWebUI journey (conversational mode):
  1. User sends topic as first message.
  2. Bot asks: coach vs opponent mode.
  3. (Opponent only) Bot asks: who opens.
  4. Bot generates positions with a loading indicator, asks user to choose.
  5. Debate begins; each turn calls the relevant agent with streaming.
  6. User types "exit" / "quit" → evaluation with formatted score table.

Report mode (system message TOPIC: … | MODE: report):
  One-shot researcher run with loading indicator + formatted markdown output.
"""
import hashlib
import json
import logging
import queue
import re
import threading
import time
import uuid
from collections.abc import Iterator
from datetime import datetime

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.agents.position import generate_positions
from app.agents.researcher import run_researcher
from app.api.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Choice,
    StreamChunk,
    StreamChoice,
    StreamDelta,
)
from app.core import orchestrator
from app.core.validator import ValidationError
from app.db.models import Turn
from app.db.session import SessionLocal

logger = logging.getLogger(__name__)

router = APIRouter()

_TOPIC_MODE_RE = re.compile(
    r"TOPIC:\s*(.+?)\s*\|\s*MODE:\s*(conversational|report)", re.IGNORECASE
)
_THINK_OPEN_HTML = '<span style="opacity:0.45;font-style:italic;">'
_THINK_CLOSE_HTML = "</span>"
_EXIT_COMMANDS = {"exit", "quit"}

# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------


def _derive_session_id(messages: list[ChatMessage]) -> str:
    first_user = next((m.content for m in messages if m.role == "user"), "")
    system = next((m.content for m in messages if m.role == "system"), "")
    return hashlib.sha256(f"{system}:{first_user}".encode()).hexdigest()[:32]


def _parse_system_message(content: str) -> tuple[str, str]:
    match = _TOPIC_MODE_RE.search(content)
    if match:
        return match.group(1).strip(), match.group(2).lower()
    return "", "conversational"


def _resolve_session(
    messages: list[ChatMessage],
) -> tuple[uuid.UUID, str, str, str]:
    """Return (session_uuid, user_input, topic, mode)."""
    system_msg = next((m for m in messages if m.role == "system"), None)
    topic, mode = _parse_system_message(system_msg.content) if system_msg else ("", "conversational")

    user_msg = next((m for m in reversed(messages) if m.role == "user"), None)
    if user_msg is None:
        raise HTTPException(status_code=400, detail="No user message found in request.")

    session_key = _derive_session_id(messages)
    if not topic:
        first_user = next((m.content for m in messages if m.role == "user"), "")
        topic = first_user[:200]

    session_uuid = orchestrator.get_or_create_session(
        session_id=session_key,
        topic=topic,
        mode=mode,
    )
    return session_uuid, user_msg.content, topic, mode


# ---------------------------------------------------------------------------
# Setup state  (persisted as special Turn rows so it survives restarts)
# ---------------------------------------------------------------------------

_SETUP_ROLE = "setup_state"
_POSITIONS_ROLE = "positions"


def _get_setup_state(session_id: uuid.UUID) -> dict | None:
    with SessionLocal() as db:
        row = (
            db.query(Turn)
            .filter(Turn.session_id == session_id, Turn.role == _SETUP_ROLE)
            .order_by(Turn.created_at.desc())
            .first()
        )
    return json.loads(row.content) if row else None


def _save_setup_state(session_id: uuid.UUID, state: dict) -> None:
    with SessionLocal() as db:
        db.add(Turn(
            session_id=session_id,
            role=_SETUP_ROLE,
            content=json.dumps(state),
            token_count=0,
            is_archived=False,
            created_at=datetime.utcnow(),
        ))
        db.commit()


def _get_stored_positions(session_id: uuid.UUID) -> dict | None:
    with SessionLocal() as db:
        row = (
            db.query(Turn)
            .filter(Turn.session_id == session_id, Turn.role == _POSITIONS_ROLE)
            .order_by(Turn.created_at.desc())
            .first()
        )
    return json.loads(row.content) if row else None


def _save_stored_positions(session_id: uuid.UUID, for_stmt: str, against_stmt: str) -> None:
    with SessionLocal() as db:
        db.add(Turn(
            session_id=session_id,
            role=_POSITIONS_ROLE,
            content=json.dumps({"for": for_stmt, "against": against_stmt}),
            token_count=0,
            is_archived=False,
            created_at=datetime.utcnow(),
        ))
        db.commit()


# ---------------------------------------------------------------------------
# User input parsers
# ---------------------------------------------------------------------------


def _parse_mode_choice(text: str) -> str | None:
    t = text.strip().lower()
    if t in ("1", "coach", "coach mode"):
        return "coach"
    if t in ("2", "opponent", "opponent mode"):
        return "opponent"
    return None


def _parse_starter_choice(text: str) -> str | None:
    t = text.strip().lower()
    if t in ("1", "me", "i", "user", "i will", "i'll go first"):
        return "user"
    if t in ("2", "ai", "opponent", "llm", "you", "you go first"):
        return "llm"
    return None


def _parse_position_choice(text: str) -> str | None:
    t = text.strip().lower()
    if t in ("1", "for", "in favor", "in favour", "pro"):
        return "for"
    if t in ("2", "against", "con", "anti", "opposed"):
        return "against"
    return None


# ---------------------------------------------------------------------------
# Think-block transformer  (<think>…</think> → faint HTML span)
# ---------------------------------------------------------------------------


class _ThinkTransformer:
    """Rewrites <think>...</think> blocks to faint HTML spans, chunk by chunk.

    Handles tag boundaries split across consecutive chunks via a lookahead buffer.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, text: str) -> str:
        output: list[str] = []
        remaining = self._buf + text
        self._buf = ""

        while remaining:
            tag = self._CLOSE if self._in_think else self._OPEN
            replacement = _THINK_CLOSE_HTML if self._in_think else _THINK_OPEN_HTML

            idx = remaining.find(tag)
            if idx == -1:
                partial = self._partial_prefix(remaining, tag)
                if partial:
                    output.append(remaining[: -len(partial)])
                    self._buf = partial
                else:
                    output.append(remaining)
                remaining = ""
            else:
                output.append(remaining[:idx])
                output.append(replacement)
                self._in_think = not self._in_think
                remaining = remaining[idx + len(tag):]

        return "".join(output)

    def flush(self) -> str:
        result = self._buf
        self._buf = ""
        if self._in_think:
            result += _THINK_CLOSE_HTML
            self._in_think = False
        return result

    @staticmethod
    def _partial_prefix(text: str, tag: str) -> str:
        for n in range(min(len(tag) - 1, len(text)), 0, -1):
            if text.endswith(tag[:n]):
                return tag[:n]
        return ""


# ---------------------------------------------------------------------------
# SSE / streaming helpers
# ---------------------------------------------------------------------------


def _sse_content_chunk(chunk_id: str, created: int, content: str) -> str:
    data = StreamChunk(
        id=chunk_id,
        created=created,
        model="debate-coach",
        choices=[StreamChoice(index=0, delta=StreamDelta(content=content), finish_reason=None)],
    )
    return f"data: {data.model_dump_json()}\n\n"


def _sse_done_chunk(chunk_id: str, created: int) -> str:
    data = StreamChunk(
        id=chunk_id,
        created=created,
        model="debate-coach",
        choices=[StreamChoice(index=0, delta=StreamDelta(), finish_reason="stop")],
    )
    return f"data: {data.model_dump_json()}\n\ndata: [DONE]\n\n"


def _stream_text(text: str) -> StreamingResponse:
    """Minimal streaming response for a static string (no background thread needed)."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())

    def generate() -> Iterator[str]:
        yield _sse_content_chunk(chunk_id, created, text)
        yield _sse_done_chunk(chunk_id, created)

    return StreamingResponse(generate(), media_type="text/event-stream")


def _stream_via_queue(worker) -> StreamingResponse:
    """Run worker(q) in a daemon thread; stream every string it enqueues (None = done)."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    q: queue.Queue[str | None] = queue.Queue()

    threading.Thread(target=worker, args=(q,), daemon=True).start()

    def generate() -> Iterator[str]:
        while True:
            text = q.get()
            if text is None:
                yield _sse_done_chunk(chunk_id, created)
                return
            yield _sse_content_chunk(chunk_id, created, text)

    return StreamingResponse(generate(), media_type="text/event-stream")


def _non_streaming_response(content: str) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        object="chat.completion",
        created=int(time.time()),
        model="debate-coach",
        choices=[Choice(
            index=0,
            message=ChatMessage(role="assistant", content=content),
            finish_reason="stop",
        )],
    )


# ---------------------------------------------------------------------------
# Formatted output builders
# ---------------------------------------------------------------------------


def _format_evaluation(ev) -> str:
    def bar(n: int) -> str:
        return "█" * n + "░" * (5 - n)

    return (
        "## Session Evaluation\n\n"
        "| Metric | Score | Rating |\n"
        "|--------|-------|--------|\n"
        f"| Clarity | {ev.clarity}/5 | {bar(ev.clarity)} |\n"
        f"| Logical Consistency | {ev.logical_consistency}/5 | {bar(ev.logical_consistency)} |\n"
        f"| Evidence Quality | {ev.evidence_quality}/5 | {bar(ev.evidence_quality)} |\n"
        f"| Rebuttal Strength | {ev.rebuttal_strength}/5 | {bar(ev.rebuttal_strength)} |\n\n"
        f"**Summary:** {ev.summary}"
    )


def _format_research(output, topic: str) -> str:
    icons = ["🟢", "🔴"]
    lines: list[str] = [f"# Research Report: {topic}\n"]
    for idx, side in enumerate(output.sides):
        icon = icons[idx] if idx < len(icons) else "•"
        lines.append(f"\n## {icon} {side.side}\n")
        for i, arg in enumerate(side.arguments, 1):
            lines.append(f"**{i}. {arg.claim}**\n\n{arg.reasoning}\n")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Static setup prompts
# ---------------------------------------------------------------------------


def _mode_prompt(topic: str) -> str:
    return (
        f"**Welcome to Debate Coach!**\n\n"
        f"**Topic:** {topic}\n\n"
        "How would you like to practice?\n\n"
        "**1.** Coach mode — present your argument, get feedback\n"
        "**2.** Opponent mode — debate against the AI\n\n"
        "Type `1` or `2` to choose."
    )


_STARTER_PROMPT = (
    "Who should open the debate?\n\n"
    "**1.** I will present the first argument\n"
    "**2.** The opponent should open\n\n"
    "Type `1` or `2` to choose."
)

_INVALID_INPUT = "Please type **1** or **2** to choose."


# ---------------------------------------------------------------------------
# Streaming setup-step handlers
# ---------------------------------------------------------------------------


def _stream_position_selection(
    session_id: uuid.UUID,
    topic: str,
    partial_state: dict,
) -> StreamingResponse:
    """Generate positions with a loading indicator, display them, persist state."""

    def worker(q: queue.Queue) -> None:
        try:
            q.put("*Generating positions for the debate...*\n\n")
            pair = generate_positions(topic)
            _save_stored_positions(session_id, pair.for_statement, pair.against_statement)
            _save_setup_state(session_id, {**partial_state, "step": "position_selection"})
            q.put(
                "**Choose your position:**\n\n"
                f"**1. FOR:** {pair.for_statement}\n\n"
                f"**2. AGAINST:** {pair.against_statement}\n\n"
                "Type `for` (or `1`) or `against` (or `2`) to choose your side."
            )
        except Exception:
            logger.exception("Error generating positions for session %s", session_id)
            q.put("⚠️ Error generating positions. Please try again.")
        finally:
            q.put(None)

    return _stream_via_queue(worker)


def _stream_debate_start(
    session_id: uuid.UUID,
    user_position: str,
    sub_mode: str,
    llm_opens: bool,
) -> StreamingResponse:
    """Confirm debate start; if llm_opens, stream the opponent's opening too."""

    def worker(q: queue.Queue) -> None:
        try:
            if sub_mode == "coach":
                q.put(
                    f"✅ **You are arguing:** {user_position}\n\n"
                    "Present your argument and I'll give you coaching feedback.\n\n"
                    "*Type `exit` at any time to end the session and get your evaluation.*"
                )
            else:
                q.put(
                    f"✅ **You are arguing:** {user_position}\n\n"
                    "Debate against the AI opponent.\n\n"
                    "*Type `exit` at any time to end the session and get your evaluation.*"
                )
                if llm_opens:
                    q.put("\n\n---\n\n*Generating opponent's opening argument...*\n\n")
                    transformer = _ThinkTransformer()

                    def on_chunk(text: str) -> None:
                        transformed = transformer.feed(text)
                        if transformed:
                            q.put(transformed)

                    orchestrator.generate_opponent_opening(session_id, on_chunk=on_chunk)
                    tail = transformer.flush()
                    if tail:
                        q.put(tail)
        except Exception:
            logger.exception("Error in debate start for session %s", session_id)
            q.put("\n\n⚠️ An error occurred. Please try again.")
        finally:
            q.put(None)

    return _stream_via_queue(worker)


def _stream_evaluation(session_id: uuid.UUID) -> StreamingResponse:
    """Run the evaluator (suppressing raw LLM output) and stream a formatted score table."""

    def worker(q: queue.Queue) -> None:
        try:
            q.put("*Evaluating your session...*\n\n")
            result = orchestrator.handle_turn(
                session_id=session_id,
                user_input="exit",
                on_chunk=None,
            )
            if result.evaluation:
                q.put(_format_evaluation(result.evaluation))
        except ValidationError as exc:
            q.put(f"**Validation error:** {exc}")
        except Exception:
            logger.exception("Error evaluating session %s", session_id)
            q.put("⚠️ **Internal error** — check server logs.")
        finally:
            q.put(None)

    return _stream_via_queue(worker)


def _stream_report(session_id: uuid.UUID, topic: str) -> StreamingResponse:
    """Run the researcher with a loading indicator, then stream formatted markdown."""

    def worker(q: queue.Queue) -> None:
        try:
            def on_chunk(text: str) -> None:
                q.put(text)

            positions = generate_positions(topic, on_chunk=on_chunk)
            output = run_researcher(topic, positions=positions, on_chunk=on_chunk)
            orchestrator.persist_research(session_id, output)
            q.put(_format_research(output, topic))
        except Exception:
            logger.exception("Error in report mode for session %s", session_id)
            q.put("⚠️ Error while researching. Please try again.")
        finally:
            q.put(None)

    return _stream_via_queue(worker)


def _stream_debate_turn(session_id: uuid.UUID, user_input: str) -> StreamingResponse:
    """Run the agent pipeline in a background thread and yield SSE chunks with think-transform."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    q: queue.Queue[str | None] = queue.Queue()
    transformer = _ThinkTransformer()

    def on_chunk(text: str) -> None:
        transformed = transformer.feed(text)
        if transformed:
            q.put(transformed)

    def worker() -> None:
        try:
            orchestrator.handle_turn(
                session_id=session_id,
                user_input=user_input,
                on_chunk=on_chunk,
            )
        except ValidationError as exc:
            q.put(f"\n\n**Validation error:** {exc}")
        except Exception:
            logger.exception("Unhandled error in streaming turn for session %s", session_id)
            q.put("\n\n⚠️ **Internal error** — check server logs.")
        finally:
            tail = transformer.flush()
            if tail:
                q.put(tail)
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    def generate() -> Iterator[str]:
        while True:
            text = q.get()
            if text is None:
                yield _sse_done_chunk(chunk_id, created)
                return
            yield _sse_content_chunk(chunk_id, created, text)

    return StreamingResponse(generate(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# State machine — streaming path
# ---------------------------------------------------------------------------


def _handle_streaming(
    session_uuid: uuid.UUID,
    user_input: str,
    topic: str,
    setup_state: dict | None,
) -> StreamingResponse:
    # ── New session: show mode selection ─────────────────────────────────────
    if setup_state is None:
        _save_setup_state(session_uuid, {"step": "mode_selection"})
        return _stream_text(_mode_prompt(topic))

    step = setup_state.get("step")

    # ── User is choosing mode ─────────────────────────────────────────────────
    if step == "mode_selection":
        choice = _parse_mode_choice(user_input)
        if choice is None:
            return _stream_text(f"{_INVALID_INPUT}\n\n{_mode_prompt(topic)}")
        if choice == "coach":
            return _stream_position_selection(
                session_uuid, topic,
                {"sub_mode": "coach", "llm_opens": False},
            )
        _save_setup_state(session_uuid, {"step": "starter_selection", "sub_mode": "opponent"})
        return _stream_text(_STARTER_PROMPT)

    # ── User is choosing who opens (opponent mode only) ───────────────────────
    if step == "starter_selection":
        choice = _parse_starter_choice(user_input)
        if choice is None:
            return _stream_text(f"{_INVALID_INPUT}\n\n{_STARTER_PROMPT}")
        return _stream_position_selection(
            session_uuid, topic,
            {"sub_mode": "opponent", "llm_opens": choice == "llm"},
        )

    # ── User is choosing their debate position ────────────────────────────────
    if step == "position_selection":
        positions = _get_stored_positions(session_uuid)
        if positions is None:
            return _stream_position_selection(session_uuid, topic, setup_state)

        choice = _parse_position_choice(user_input)
        if choice is None:
            return _stream_text(
                "Please choose your side:\n\n"
                f"**1. FOR:** {positions['for']}\n\n"
                f"**2. AGAINST:** {positions['against']}\n\n"
                "Type `for` (or `1`) or `against` (or `2`)."
            )

        user_pos = positions[choice]
        opp_pos = positions["for" if choice == "against" else "against"]
        sub_mode = setup_state["sub_mode"]
        llm_opens = setup_state.get("llm_opens", False)

        orchestrator.persist_position(session_uuid, user_pos)
        orchestrator.persist_opponent_position(session_uuid, opp_pos)
        orchestrator.update_session_mode(session_uuid, sub_mode)
        _save_setup_state(session_uuid, {"step": "ready", "sub_mode": sub_mode, "llm_opens": llm_opens})
        return _stream_debate_start(session_uuid, user_pos, sub_mode, llm_opens)

    # ── Debate in progress ────────────────────────────────────────────────────
    if user_input.strip().lower() in _EXIT_COMMANDS:
        return _stream_evaluation(session_uuid)
    return _stream_debate_turn(session_uuid, user_input)


# ---------------------------------------------------------------------------
# State machine — non-streaming path
# ---------------------------------------------------------------------------


def _handle_non_streaming(
    session_uuid: uuid.UUID,
    user_input: str,
    topic: str,
    setup_state: dict | None,
) -> ChatCompletionResponse:
    if setup_state is None:
        _save_setup_state(session_uuid, {"step": "mode_selection"})
        return _non_streaming_response(_mode_prompt(topic))

    step = setup_state.get("step")

    if step == "mode_selection":
        choice = _parse_mode_choice(user_input)
        if choice is None:
            return _non_streaming_response(f"{_INVALID_INPUT}\n\n{_mode_prompt(topic)}")
        if choice == "coach":
            pair = generate_positions(topic)
            _save_stored_positions(session_uuid, pair.for_statement, pair.against_statement)
            _save_setup_state(session_uuid, {"step": "position_selection", "sub_mode": "coach", "llm_opens": False})
            return _non_streaming_response(
                "**Choose your position:**\n\n"
                f"**1. FOR:** {pair.for_statement}\n\n"
                f"**2. AGAINST:** {pair.against_statement}\n\n"
                "Type `for` (or `1`) or `against` (or `2`) to choose your side."
            )
        _save_setup_state(session_uuid, {"step": "starter_selection", "sub_mode": "opponent"})
        return _non_streaming_response(_STARTER_PROMPT)

    if step == "starter_selection":
        choice = _parse_starter_choice(user_input)
        if choice is None:
            return _non_streaming_response(f"{_INVALID_INPUT}\n\n{_STARTER_PROMPT}")
        llm_opens = choice == "llm"
        pair = generate_positions(topic)
        _save_stored_positions(session_uuid, pair.for_statement, pair.against_statement)
        _save_setup_state(session_uuid, {"step": "position_selection", "sub_mode": "opponent", "llm_opens": llm_opens})
        return _non_streaming_response(
            "**Choose your position:**\n\n"
            f"**1. FOR:** {pair.for_statement}\n\n"
            f"**2. AGAINST:** {pair.against_statement}\n\n"
            "Type `for` (or `1`) or `against` (or `2`) to choose your side."
        )

    if step == "position_selection":
        positions = _get_stored_positions(session_uuid)
        if positions is None:
            return _non_streaming_response("Something went wrong. Please start a new conversation.")
        choice = _parse_position_choice(user_input)
        if choice is None:
            return _non_streaming_response(
                "Please choose your side:\n\n"
                f"**1. FOR:** {positions['for']}\n\n"
                f"**2. AGAINST:** {positions['against']}\n\n"
                "Type `for` (or `1`) or `against` (or `2`)."
            )
        user_pos = positions[choice]
        opp_pos = positions["for" if choice == "against" else "against"]
        sub_mode = setup_state["sub_mode"]
        llm_opens = setup_state.get("llm_opens", False)

        orchestrator.persist_position(session_uuid, user_pos)
        orchestrator.persist_opponent_position(session_uuid, opp_pos)
        orchestrator.update_session_mode(session_uuid, sub_mode)
        _save_setup_state(session_uuid, {"step": "ready", "sub_mode": sub_mode, "llm_opens": llm_opens})

        if sub_mode == "coach":
            content = (
                f"✅ **You are arguing:** {user_pos}\n\n"
                "Present your argument and I'll give you coaching feedback.\n\n"
                "*Type `exit` at any time to end the session and get your evaluation.*"
            )
        else:
            content = f"✅ **You are arguing:** {user_pos}\n\n"
            if llm_opens:
                opening = orchestrator.generate_opponent_opening(session_uuid)
                content += f"**Opponent:** {opening}\n\nNow it's your turn."
            else:
                content += (
                    "Debate against the AI opponent.\n\n"
                    "*Type `exit` at any time to end the session and get your evaluation.*"
                )
        return _non_streaming_response(content)

    # step == "ready"
    if user_input.strip().lower() in _EXIT_COMMANDS:
        result = orchestrator.handle_turn(
            session_id=session_uuid,
            user_input="exit",
            on_chunk=None,
        )
        content = _format_evaluation(result.evaluation) if result.evaluation else "Session ended."
        return _non_streaming_response(content)

    try:
        result = orchestrator.handle_turn(
            session_id=session_uuid,
            user_input=user_input,
            on_chunk=None,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if result.evaluation is not None:
        content = _format_evaluation(result.evaluation)
    elif result.opponent:
        content = f"**Opponent:** {result.opponent}"
    elif result.coach:
        content = f"**Coach:** {result.coach}"
    else:
        content = "No response generated."
    return _non_streaming_response(content)


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------


@router.post("/v1/chat/completions", response_model=None)
def chat_completions(
    request: ChatCompletionRequest,
) -> ChatCompletionResponse | StreamingResponse:
    session_uuid, user_input, topic, mode = _resolve_session(request.messages)

    # Report mode: one-shot researcher run
    if mode == "report":
        if request.stream:
            return _stream_report(session_uuid, topic)
        positions = generate_positions(topic)
        output = run_researcher(topic, positions=positions)
        orchestrator.persist_research(session_uuid, output)
        return _non_streaming_response(_format_research(output, topic))

    # Conversational mode: interactive setup → debate
    setup_state = _get_setup_state(session_uuid)

    if request.stream:
        return _handle_streaming(session_uuid, user_input, topic, setup_state)
    return _handle_non_streaming(session_uuid, user_input, topic, setup_state)
