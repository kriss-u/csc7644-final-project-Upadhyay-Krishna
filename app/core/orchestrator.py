import json
import logging
import uuid
from collections.abc import Callable
from datetime import datetime

from pydantic import BaseModel

from app.agents.coach import run_coach
from app.agents.evaluator import EvaluationOutput, run_evaluator
from app.agents.opponent import run_opponent, run_opponent_opening
from app.agents.researcher import ResearchOutput
from app.agents.summarizer import run_summarizer
from app.core import token_counter, validator
from app.db.models import Evaluation, Session, Turn
from app.db.session import SessionLocal

logger = logging.getLogger(__name__)

_EXIT_COMMANDS = {"/exit", "/quit"}
_POSITION_PREFIX = "The user is arguing the following position: "
_OPPONENT_POSITION_PREFIX = "The opponent is arguing the following position: "
_SESSION_META_ROLE = "session_meta"


def persist_debate_meta(
    session_id: uuid.UUID,
    chosen_side: str,
    for_statement: str,
    against_statement: str,
    starter: str,
) -> None:
    """Store the info needed to resume a debate after a page reload."""
    content = json.dumps(
        {
            "chosen_side": chosen_side,
            "for_statement": for_statement,
            "against_statement": against_statement,
            "starter": starter,
        }
    )
    with SessionLocal() as db:
        db.add(
            Turn(
                session_id=session_id,
                role=_SESSION_META_ROLE,
                content=content,
                token_count=0,
                is_archived=False,
                created_at=datetime.utcnow(),
            )
        )
        db.commit()
    logger.info("Persisted debate meta for session %s.", session_id)


def load_debate_meta(session_id: uuid.UUID) -> dict | None:
    """Return the stored debate metadata dict, or None if not present."""
    with SessionLocal() as db:
        row = (
            db.query(Turn)
            .filter(Turn.session_id == session_id, Turn.role == _SESSION_META_ROLE)
            .order_by(Turn.created_at.desc())
            .first()
        )
    return json.loads(row.content) if row else None


def load_conversation_turns(session_id: uuid.UUID) -> list[dict]:
    """Return display-ready turns for resuming or replaying a session.

    Includes non-archived user/coach/opponent turns and summarizer turns
    (which represent archived content), ordered chronologically.
    """
    with SessionLocal() as db:
        turns = (
            db.query(Turn)
            .filter(
                Turn.session_id == session_id,
                Turn.role.in_(["user", "coach", "opponent", "summarizer"]),
                ~Turn.is_archived,
            )
            .order_by(Turn.created_at)
            .all()
        )
        return [{"role": t.role, "content": t.content} for t in turns]


def load_all_display_turns(session_id: uuid.UUID) -> list[dict]:
    """Return ALL display-ready turns including archived ones.

    Used by the Streamlit UI so the full conversation stays visible even
    after compression.  Archived user/coach/opponent turns appear before the
    summarizer entry that replaced them, giving the reader the complete history.
    """
    with SessionLocal() as db:
        turns = (
            db.query(Turn)
            .filter(
                Turn.session_id == session_id,
                Turn.role.in_(["user", "coach", "opponent", "summarizer"]),
            )
            .order_by(Turn.created_at)
            .all()
        )
        return [{"role": t.role, "content": t.content} for t in turns]


def _extract_user_position(turns: list[Turn]) -> str:
    """Return the user's chosen debate position from the session turns, or ''."""
    for t in turns:
        if t.role == "system" and t.content.startswith(_POSITION_PREFIX):
            return t.content[len(_POSITION_PREFIX) :]
    return ""


def _extract_opponent_position(turns: list[Turn]) -> str:
    """Return the opponent's assigned debate position from the session turns, or ''."""
    for t in turns:
        if t.role == "system" and t.content.startswith(_OPPONENT_POSITION_PREFIX):
            return t.content[len(_OPPONENT_POSITION_PREFIX) :]
    return ""


class TurnResult(BaseModel):
    opponent: str = ""
    coach: str = ""
    evaluation: EvaluationOutput | None = None


def _format_history(turns: list[Turn]) -> str:
    """Render a list of Turn rows as a readable string for prompt injection."""
    lines = []
    for t in turns:
        ts = t.created_at.strftime("%Y-%m-%d %H:%M") if t.created_at else ""
        prefix = f"[{t.role.upper()} @ {ts}]" if ts else f"[{t.role.upper()}]"
        lines.append(f"{prefix}: {t.content}")
    return "\n".join(lines)


# Token budget for the history passed to the evaluator.
# The evaluator prompt template itself is ~280 tokens; keep 3600 for history
# so the total stays safely under the 4096-token Ollama context window.
_EVAL_HISTORY_TOKEN_BUDGET = 3600


def _build_evaluator_history(all_turns: list[Turn]) -> str:
    """Return a token-budgeted history string for the evaluator.

    Prefers existing summarizer turns (already compressed by _compress_if_needed)
    plus the most recent non-archived user/opponent turns.  Falls back to the
    full raw history when it fits within the budget.
    """
    full = _format_history(
        [t for t in all_turns if t.role in ("user", "opponent", "summarizer")]
    )
    if token_counter.count_tokens(full) <= _EVAL_HISTORY_TOKEN_BUDGET:
        return full

    # Use summaries of archived turns + whatever is still live.
    summarizer_turns = [t for t in all_turns if t.role == "summarizer"]
    recent_turns = [
        t for t in all_turns if not t.is_archived and t.role in ("user", "opponent")
    ]
    compact = _format_history(summarizer_turns + recent_turns)
    if token_counter.count_tokens(compact) <= _EVAL_HISTORY_TOKEN_BUDGET:
        return compact

    # Last resort: summarize everything in one shot and use that.
    return run_summarizer(
        _format_history([t for t in all_turns if t.role in ("user", "opponent")])
    )


def _is_context_limit_error(exc: Exception) -> bool:
    """Return True if the exception signals an LLM context-window overflow."""
    try:
        import litellm

        if isinstance(exc, litellm.ContextWindowExceededError):
            return True
    except ImportError:
        pass
    msg = str(exc).lower()
    return any(
        k in msg
        for k in (
            "context length",
            "context_length",
            "context window",
            "context_length_exceeded",
            "maximum context",
            "num_ctx",
            "too many tokens",
            "token limit",
        )
    )


def _force_compress(session_id: uuid.UUID) -> None:
    """Summarize all active conversation turns unconditionally (used after context-limit errors)."""
    with SessionLocal() as db:
        turns = (
            db.query(Turn)
            .filter(
                Turn.session_id == session_id,
                Turn.is_archived.is_(False),
                Turn.role.in_(["user", "opponent", "coach"]),
            )
            .order_by(Turn.created_at)
            .all()
        )
    if not turns:
        return
    logger.warning("Force-compressing session %s after context-limit error.", session_id)
    summary = run_summarizer(_format_history(turns))
    with SessionLocal() as db:
        db.add(
            Turn(
                session_id=session_id,
                role="summarizer",
                content=summary,
                token_count=token_counter.count_tokens(summary),
                is_archived=False,
                created_at=datetime.utcnow(),
            )
        )
        for turn in turns:
            turn_in_db = db.get(Turn, turn.id)
            if turn_in_db:
                turn_in_db.is_archived = True
        db.commit()


def _compress_if_needed(
    session_id: uuid.UUID,
    on_chunk: Callable[[str], None] | None = None,
) -> None:
    """Run the Summarizer if active token count exceeds the threshold."""
    if not token_counter.exceeds_threshold(session_id):
        return

    logger.info("Token threshold exceeded for session %s — compressing.", session_id)
    all_active = token_counter.get_oldest_active_turns(session_id)
    # Only compress conversational turns — system/meta/researcher turns must never
    # be archived or position context is permanently lost.
    turns_to_compress = [t for t in all_active if t.role in ("user", "opponent", "coach")]
    if not turns_to_compress:
        return

    turns_text = _format_history(turns_to_compress)
    summary = run_summarizer(turns_text, on_chunk=on_chunk)

    with SessionLocal() as db:
        # Write the summary row
        summary_turn = Turn(
            session_id=session_id,
            role="summarizer",
            content=summary,
            token_count=token_counter.count_tokens(summary),
            is_archived=False,
            created_at=datetime.utcnow(),
        )
        db.add(summary_turn)

        # Archive only the conversational turns that were summarised
        for turn in turns_to_compress:
            turn_in_db = db.get(Turn, turn.id)
            if turn_in_db:
                turn_in_db.is_archived = True

        db.commit()


def rollback_last_user_turn(session_id: uuid.UUID) -> None:
    """Undo a failed turn: delete the last user turn and anything created after it.

    Also unarchives any turns that were compressed during the failed turn (i.e.,
    archived turns whose summarizer was deleted by this rollback).
    """
    with SessionLocal() as db:
        last_user = (
            db.query(Turn)
            .filter(Turn.session_id == session_id, Turn.role == "user")
            .order_by(Turn.created_at.desc())
            .first()
        )
        if last_user is None:
            return

        cutoff = last_user.created_at

        # Delete the failed user turn and anything created during that same turn
        # (summarizer, and any partial coach/opponent that may have been written).
        (
            db.query(Turn)
            .filter(
                Turn.session_id == session_id,
                Turn.created_at >= cutoff,
                Turn.role.in_(["user", "coach", "opponent", "summarizer"]),
            )
            .delete(synchronize_session=False)
        )

        # Unarchive turns that are now "orphaned" — their summarizer was just deleted.
        surviving_summarizer_timestamps = [
            row.created_at
            for row in db.query(Turn.created_at)
            .filter(
                Turn.session_id == session_id,
                Turn.role == "summarizer",
                Turn.created_at < cutoff,
            )
            .all()
        ]

        for archived in (
            db.query(Turn)
            .filter(
                Turn.session_id == session_id,
                Turn.is_archived.is_(True),
            )
            .all()
        ):
            covered = any(ts > archived.created_at for ts in surviving_summarizer_timestamps)
            if not covered:
                archived.is_archived = False

        db.commit()
    logger.info("Rolled back last user turn for session %s.", session_id)


def update_session_mode(session_id: uuid.UUID, mode: str) -> None:
    """Update the session's debate sub-mode ('coach' or 'opponent') after setup."""
    with SessionLocal() as db:
        session = db.get(Session, session_id)
        if session is not None:
            session.mode = mode
            db.commit()
    logger.info("Updated session %s mode to %r", session_id, mode)


def get_or_create_session(
    session_id: str,
    topic: str,
    mode: str,
) -> uuid.UUID:
    """
    Resolve an existing session or create a new one.

    `session_id` is a string key derived by the caller (API layer uses a hash;
    CLI generates a UUID string). Returns the UUID of the session row.
    """
    # Try to interpret session_id as a UUID first
    try:
        sid = uuid.UUID(session_id)
    except ValueError:
        # For hash-derived IDs from the API layer, store as a deterministic UUID
        sid = uuid.uuid5(uuid.NAMESPACE_DNS, session_id)

    with SessionLocal() as db:
        existing = db.get(Session, sid)
        if existing:
            return existing.id

        new_session = Session(
            id=sid,
            topic=topic,
            mode=mode,
            created_at=datetime.utcnow(),
        )
        db.add(new_session)
        db.commit()
        logger.info("Created session %s (topic=%r, mode=%r)", sid, topic, mode)

    return sid


def persist_research(session_id: uuid.UUID, output: ResearchOutput) -> None:
    """Write the researcher's structured output as a Turn row (role='researcher')."""
    content = output.model_dump_json()
    with SessionLocal() as db:
        db.add(
            Turn(
                session_id=session_id,
                role="researcher",
                content=content,
                token_count=token_counter.count_tokens(content),
                is_archived=False,
                created_at=datetime.utcnow(),
            )
        )
        db.commit()
    logger.info("Persisted research output for session %s.", session_id)


def persist_position(session_id: uuid.UUID, chosen_position: str) -> None:
    """Write the user's chosen debate position as a system turn in the history."""
    content = f"The user is arguing the following position: {chosen_position}"
    with SessionLocal() as db:
        db.add(
            Turn(
                session_id=session_id,
                role="system",
                content=content,
                token_count=token_counter.count_tokens(content),
                is_archived=False,
                created_at=datetime.utcnow(),
            )
        )
        db.commit()
    logger.info("Persisted position for session %s.", session_id)


def persist_opponent_position(session_id: uuid.UUID, opponent_position: str) -> None:
    """Write the opponent's assigned debate position as a system turn in the history."""
    content = f"The opponent is arguing the following position: {opponent_position}"
    with SessionLocal() as db:
        db.add(
            Turn(
                session_id=session_id,
                role="system",
                content=content,
                token_count=token_counter.count_tokens(content),
                is_archived=False,
                created_at=datetime.utcnow(),
            )
        )
        db.commit()
    logger.info("Persisted opponent position for session %s.", session_id)


def generate_opponent_opening(
    session_id: uuid.UUID,
    on_chunk: Callable[[str], None] | None = None,
    plain_text: bool = False,
) -> str:
    """
    Generate and persist the opponent's opening argument for debates where the
    LLM goes first (before the user has spoken).
    """
    with SessionLocal() as db:
        session = db.get(Session, session_id)
        if session is None:
            raise ValueError(f"Session {session_id} not found.")
        topic = session.topic
        turns = (
            db.query(Turn)
            .filter(Turn.session_id == session_id)
            .order_by(Turn.created_at)
            .all()
        )
        opponent_position = _extract_opponent_position(turns)

    if on_chunk:
        on_chunk("\nOpponent: ")
    opening = run_opponent_opening(
        topic=topic,
        opponent_position=opponent_position,
        on_chunk=on_chunk,
        plain_text=plain_text,
    )

    with SessionLocal() as db:
        db.add(
            Turn(
                session_id=session_id,
                role="opponent",
                content=opening,
                token_count=token_counter.count_tokens(opening),
                is_archived=False,
                created_at=datetime.utcnow(),
            )
        )
        db.commit()

    return opening


def handle_turn(
    session_id: uuid.UUID,
    user_input: str,
    on_chunk: Callable[[str], None] | None = None,
    status_callback: Callable[[str], None] | None = None,
    plain_text: bool = False,
) -> TurnResult:
    """
    Process one user turn through the full agent pipeline.

    Sequence (conversational mode):
      1. Validate input
      2. If exit command → evaluate and return
      3. Write user turn to DB
      4. Compress history if needed
      5. Run Opponent
      6. Write opponent turn
      7. Run Coach
      8. Write coach turn
      9. Compress again if needed
      10. Return TurnResult
    """
    clean_input = validator.validate(user_input)

    # Retrieve session to get topic and mode
    with SessionLocal() as db:
        session = db.get(Session, session_id)
        if session is None:
            raise ValueError(f"Session {session_id} not found.")
        topic = session.topic
        mode = session.mode

    # Handle exit
    if clean_input.lower() in _EXIT_COMMANDS:
        with SessionLocal() as db:
            all_turns = (
                db.query(Turn)
                .filter(Turn.session_id == session_id)
                .order_by(Turn.created_at)
                .all()
            )
        history_text = _build_evaluator_history(all_turns)
        user_position = _extract_user_position(all_turns)
        try:
            evaluation = run_evaluator(
                history_text, user_position=user_position, on_chunk=on_chunk
            )
        except Exception as exc:
            if not _is_context_limit_error(exc):
                raise
            logger.warning("Context limit during evaluation — retrying with compressed history.")
            _force_compress(session_id)
            with SessionLocal() as db:
                all_turns = (
                    db.query(Turn)
                    .filter(Turn.session_id == session_id)
                    .order_by(Turn.created_at)
                    .all()
                )
            history_text = _build_evaluator_history(all_turns)
            user_position = _extract_user_position(all_turns)
            evaluation = run_evaluator(
                history_text, user_position=user_position, on_chunk=on_chunk
            )

        with SessionLocal() as db:
            eval_row = Evaluation(
                session_id=session_id,
                clarity=evaluation.clarity,
                logical_consistency=evaluation.logical_consistency,
                evidence_quality=evaluation.evidence_quality,
                rebuttal_strength=evaluation.rebuttal_strength,
                summary=evaluation.summary,
                created_at=datetime.utcnow(),
            )
            db.add(eval_row)
            db.commit()

        return TurnResult(opponent="", coach="", evaluation=evaluation)

    # Write user turn
    user_tokens = token_counter.count_tokens(clean_input)
    with SessionLocal() as db:
        db.add(
            Turn(
                session_id=session_id,
                role="user",
                content=clean_input,
                token_count=user_tokens,
                is_archived=False,
                created_at=datetime.utcnow(),
            )
        )
        db.commit()

    # Compress if needed before running agents
    if token_counter.exceeds_threshold(session_id):
        def _sum_chunk(text: str) -> None:
            if on_chunk:
                on_chunk(f"__SUM_CHUNK__:{text}")

        if on_chunk:
            on_chunk("__STATUS__:Summarizing conversation history…")
            on_chunk("__SUM_START__")
        _compress_if_needed(session_id, on_chunk=_sum_chunk)
        if on_chunk:
            on_chunk("__SUM_END__")
            on_chunk("__STATUS__:Thinking…")
    else:
        _compress_if_needed(session_id)

    # Fetch active history for agents
    active_turns = token_counter.get_oldest_active_turns(session_id)
    history_text = _format_history(active_turns)
    user_position = _extract_user_position(active_turns)
    opponent_position = _extract_opponent_position(active_turns)

    opponent_output = ""
    coach_output = ""

    if mode == "opponent":
        if on_chunk:
            on_chunk("\nOpponent: ")
        try:
            opponent_output = run_opponent(
                topic=topic,
                user_input=clean_input,
                history=history_text,
                user_position=user_position,
                opponent_position=opponent_position,
                on_chunk=on_chunk,
                plain_text=plain_text,
            )
        except Exception as exc:
            if not _is_context_limit_error(exc):
                raise
            logger.warning("Context limit during opponent turn — compressing and retrying.")
            _force_compress(session_id)
            active_turns = token_counter.get_oldest_active_turns(session_id)
            history_text = _format_history(active_turns)
            user_position = _extract_user_position(active_turns)
            opponent_position = _extract_opponent_position(active_turns)
            opponent_output = run_opponent(
                topic=topic,
                user_input=clean_input,
                history=history_text,
                user_position=user_position,
                opponent_position=opponent_position,
                on_chunk=on_chunk,
                plain_text=plain_text,
            )
        with SessionLocal() as db:
            db.add(
                Turn(
                    session_id=session_id,
                    role="opponent",
                    content=opponent_output,
                    token_count=token_counter.count_tokens(opponent_output),
                    is_archived=False,
                    created_at=datetime.utcnow(),
                )
            )
            db.commit()
    else:  # "coach" (default for conversational)
        if on_chunk:
            on_chunk("\nCoach: ")
        try:
            coach_output = run_coach(
                topic=topic,
                user_input=clean_input,
                history=history_text,
                user_position=user_position,
                on_chunk=on_chunk,
                plain_text=plain_text,
            )
        except Exception as exc:
            if not _is_context_limit_error(exc):
                raise
            logger.warning("Context limit during coach turn — compressing and retrying.")
            _force_compress(session_id)
            active_turns = token_counter.get_oldest_active_turns(session_id)
            history_text = _format_history(active_turns)
            user_position = _extract_user_position(active_turns)
            coach_output = run_coach(
                topic=topic,
                user_input=clean_input,
                history=history_text,
                user_position=user_position,
                on_chunk=on_chunk,
                plain_text=plain_text,
            )
        with SessionLocal() as db:
            db.add(
                Turn(
                    session_id=session_id,
                    role="coach",
                    content=coach_output,
                    token_count=token_counter.count_tokens(coach_output),
                    is_archived=False,
                    created_at=datetime.utcnow(),
                )
            )
            db.commit()

    return TurnResult(opponent=opponent_output, coach=coach_output, evaluation=None)
