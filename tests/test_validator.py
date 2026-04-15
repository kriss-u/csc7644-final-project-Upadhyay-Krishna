import pytest

from app.core.validator import ValidationError, validate


def test_valid_input_is_returned_stripped():
    assert validate("  Hello world  ") == "Hello world"


def test_empty_input_raises():
    with pytest.raises(ValidationError, match="empty"):
        validate("")


def test_whitespace_only_raises():
    with pytest.raises(ValidationError, match="empty"):
        validate("   ")


def test_too_short_raises():
    with pytest.raises(ValidationError, match="too short"):
        validate("ab")


def test_exactly_min_length_passes():
    result = validate("abc")
    assert result == "abc"


def test_too_long_raises():
    with pytest.raises(ValidationError, match="too long"):
        validate("x" * 2001)


def test_exactly_max_length_passes():
    result = validate("x" * 2000)
    assert len(result) == 2000


def test_exit_passes_validation():
    assert validate("exit") == "exit"


def test_quit_passes_validation():
    assert validate("quit") == "quit"
