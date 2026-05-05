import logging
import uuid

import tiktoken

from app.db.models import Turn
from app.db.session import SessionLocal

logger = logging.getLogger(__name__)

_THRESHOLD = 1500
_ENCODING = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens in a string using the cl100k_base encoding."""
    return len(_ENCODING.encode(text))


def count_active(session_id: uuid.UUID) -> int:
    """
    Sum the token counts of conversational turns for a session.
    Falls back to counting tokens in content if token_count is not stored.
    """
    with SessionLocal() as db:
        turns = (
            db.query(Turn)
            .filter(
                Turn.session_id == session_id,
                Turn.is_archived.is_(False),
                Turn.role.in_(["user", "opponent", "coach", "summarizer"]),
            )
            .all()
        )

    total = 0
    for turn in turns:
        if turn.token_count is not None:
            total += turn.token_count
        else:
            total += count_tokens(turn.content)

    logger.debug("Active token count for session %s: %d", session_id, total)
    return total


def exceeds_threshold(session_id: uuid.UUID) -> bool:
    """Return True if active token count exceeds the compression threshold."""
    return count_active(session_id) > _THRESHOLD


def get_oldest_active_turns(session_id: uuid.UUID) -> list[Turn]:
    """
    Return all non-archived turns ordered by creation time.
    The orchestrator passes these to the Summarizer when compression is needed.
    """
    with SessionLocal() as db:
        turns = (
            db.query(Turn)
            .filter(Turn.session_id == session_id, Turn.is_archived.is_(False))
            .order_by(Turn.created_at)
            .all()
        )
    return turns
