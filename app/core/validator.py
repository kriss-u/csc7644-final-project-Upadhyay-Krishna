import logging

logger = logging.getLogger(__name__)

_MIN_LENGTH = 3
_MAX_LENGTH = 2000


class ValidationError(Exception):
    """Raised when user input fails validation."""


def validate(user_input: str) -> str:
    """
    Validate and normalise user input before any agent sees it.

    Returns the stripped input on success.
    Raises ValidationError with a descriptive message on failure.
    """
    stripped = user_input.strip()

    if not stripped:
        raise ValidationError("Input must not be empty.")

    if len(stripped) < _MIN_LENGTH:
        raise ValidationError(
            f"Input is too short (minimum {_MIN_LENGTH} characters)."
        )

    if len(stripped) > _MAX_LENGTH:
        raise ValidationError(
            f"Input is too long (maximum {_MAX_LENGTH} characters, got {len(stripped)})."
        )

    logger.debug("Validated user input (%d chars).", len(stripped))
    return stripped
