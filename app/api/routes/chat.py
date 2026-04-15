"""POST /v1/chat/completions and supporting helpers for the OpenAI-compatible API."""
import hashlib
import logging
import queue
import re
import threading
import time
import uuid
from collections.abc import Iterator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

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

logger = logging.getLogger(__name__)

router = APIRouter()

_TOPIC_MODE_RE = re.compile(
    r"TOPIC:\s*(.+?)\s*\|\s*MODE:\s*(conversational|report)", re.IGNORECASE
)

# <think> blocks are wrapped in a faint, italic span so OpenWebUI renders them
# visually distinct from the actual response text.
_THINK_OPEN_HTML = '<span style="opacity:0.45;font-style:italic;">'
_THINK_CLOSE_HTML = "</span>"


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------


def _derive_session_id(messages: list[ChatMessage]) -> str:
    """Return a stable 32-char hex key for this conversation based on system + first user message."""
    first_user = next((m.content for m in messages if m.role == "user"), "")
    system = next((m.content for m in messages if m.role == "system"), "")
    key = f"{system}:{first_user}"
    return hashlib.sha256(key.encode()).hexdigest()[:32]


def _parse_system_message(content: str) -> tuple[str, str]:
    """Return (topic, mode) parsed from the system prompt, or ("", "conversational")."""
    match = _TOPIC_MODE_RE.search(content)
    if match:
        return match.group(1).strip(), match.group(2).lower()
    return "", "conversational"


def _resolve_session(messages: list[ChatMessage]) -> tuple[uuid.UUID, str]:
    """Parse topic/mode from message list; resolve or create DB session.

    Returns (session_uuid, user_input).
    """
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
    return session_uuid, user_msg.content


# ---------------------------------------------------------------------------
# Non-streaming response formatter
# ---------------------------------------------------------------------------


def _format_response_content(result: orchestrator.TurnResult) -> str:
    if result.evaluation is not None:
        ev = result.evaluation
        return (
            "**Session Evaluation**\n"
            f"Clarity: {ev.clarity}/5\n"
            f"Logical Consistency: {ev.logical_consistency}/5\n"
            f"Evidence Quality: {ev.evidence_quality}/5\n"
            f"Rebuttal Strength: {ev.rebuttal_strength}/5\n\n"
            f"{ev.summary}"
        )
    return f"**Opponent:** {result.opponent}\n\n**Coach:** {result.coach}"


# ---------------------------------------------------------------------------
# Streaming helpers
# ---------------------------------------------------------------------------


class _ThinkTransformer:
    """Rewrites <think>...</think> blocks to faint HTML spans, chunk by chunk.

    Handles the case where a tag boundary is split across two consecutive
    chunks by buffering the potential partial tag until the next call.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""  # partial-tag lookahead buffer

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
                remaining = remaining[idx + len(tag) :]

        return "".join(output)

    def flush(self) -> str:
        """Return buffered partial-tag content and close any open span."""
        result = self._buf
        self._buf = ""
        if self._in_think:
            result += _THINK_CLOSE_HTML
            self._in_think = False
        return result

    @staticmethod
    def _partial_prefix(text: str, tag: str) -> str:
        """Return the longest suffix of *text* that is also a prefix of *tag*."""
        for n in range(min(len(tag) - 1, len(text)), 0, -1):
            if text.endswith(tag[:n]):
                return tag[:n]
        return ""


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


def _stream_turn(session_id: uuid.UUID, user_input: str) -> StreamingResponse:
    """Run the agent pipeline in a background thread and yield SSE chunks."""
    chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    q: queue.Queue[str | None] = queue.Queue()
    transformer = _ThinkTransformer()

    def on_chunk(text: str) -> None:
        transformed = transformer.feed(text)
        if transformed:
            q.put(transformed)

    def run() -> None:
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
            q.put("\n\n**Internal error — check server logs.**")
        finally:
            tail = transformer.flush()
            if tail:
                q.put(tail)
            q.put(None)  # sentinel — tells generate() to stop

    threading.Thread(target=run, daemon=True).start()

    def generate() -> Iterator[str]:
        while True:
            text = q.get()
            if text is None:
                yield _sse_done_chunk(chunk_id, created)
                return
            yield _sse_content_chunk(chunk_id, created, text)

    return StreamingResponse(generate(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Route
# ---------------------------------------------------------------------------


@router.post("/v1/chat/completions", response_model=None)
def chat_completions(
    request: ChatCompletionRequest,
) -> ChatCompletionResponse | StreamingResponse:
    session_uuid, user_input = _resolve_session(request.messages)

    if request.stream:
        return _stream_turn(session_uuid, user_input)

    # Non-streaming path — unchanged behaviour
    try:
        result = orchestrator.handle_turn(
            session_id=session_uuid,
            user_input=user_input,
        )
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    content = _format_response_content(result)

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        object="chat.completion",
        created=int(time.time()),
        model="debate-coach",
        choices=[
            Choice(
                index=0,
                message=ChatMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
    )
