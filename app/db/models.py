import uuid
from datetime import datetime

from sqlalchemy import ForeignKey
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Session(Base):
    __tablename__ = "sessions"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    topic: Mapped[str]
    mode: Mapped[str]  # "report" or "conversational"
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)


class Turn(Base):
    __tablename__ = "turns"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id"))
    role: Mapped[str]  # "user" | "researcher" | "coach" | "opponent" | "summarizer" | "evaluator"
    content: Mapped[str]
    token_count: Mapped[int | None]
    is_archived: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)


class Evaluation(Base):
    __tablename__ = "evaluations"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("sessions.id"), unique=True)
    clarity: Mapped[int]
    logical_consistency: Mapped[int]
    evidence_quality: Mapped[int]
    rebuttal_strength: Mapped[int]
    summary: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(default=datetime.utcnow)
