"""
Shared fixtures for the test suite.

All Ollama calls are mocked — no network required.
The database uses an in-memory SQLite instance so tests run without Docker.

IMPORTANT: DATABASE_URL must be set before any app module is imported because
app/config.py instantiates Settings() at module level. We set it here at the
top of conftest so pytest loads this file before collecting test modules.
"""
import os

# Set before any app import so pydantic-settings picks it up at instantiation time.
os.environ.setdefault("DATABASE_URL", "sqlite:///./debate_test.db")

import uuid  # noqa: E402

import pytest  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import sessionmaker  # noqa: E402

from app.db.models import Base, Session  # noqa: E402


@pytest.fixture(scope="session")
def sqlite_engine():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(sqlite_engine):
    """Provide a transactional DB session that rolls back after each test."""
    connection = sqlite_engine.connect()
    transaction = connection.begin()
    Session_ = sessionmaker(bind=connection)
    session = Session_()
    yield session
    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture
def sample_session_id() -> uuid.UUID:
    return uuid.uuid4()


@pytest.fixture
def sample_session(db_session, sample_session_id) -> Session:
    row = Session(
        id=sample_session_id,
        topic="Universal Basic Income",
        mode="conversational",
    )
    db_session.add(row)
    db_session.commit()
    return row
