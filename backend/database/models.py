"""SQLAlchemy ORM models for analysis history and RAG chat sessions."""

from __future__ import annotations

import datetime as dt
import uuid
from sqlalchemy import Column, DateTime, Float, Integer, JSON, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from backend.config import get_settings


Base = declarative_base()


class AnalysisRecord(Base):
    __tablename__ = "analyses"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    filename = Column(String(255), nullable=False)
    language = Column(String(32), nullable=False, index=True)
    source_code = Column(Text, nullable=False)
    loc = Column(Integer, default=0)
    overall_score = Column(Float, nullable=False, index=True)
    severity_level = Column(String(32), nullable=False, index=True)
    risk_category = Column(String(128), nullable=False)
    model_confidence = Column(Float, nullable=False)
    issues_count = Column(Integer, default=0)
    high_risk_count = Column(Integer, default=0)
    predicted_cwe = Column(String(64), default="Safe")
    payload_json = Column(JSON, nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: dt.datetime.now(dt.timezone.utc), index=True)


class ChatMessageRecord(Base):
    __tablename__ = "chat_messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    analysis_id = Column(String(36), nullable=False, index=True)
    role = Column(String(16), nullable=False)  # user | assistant
    content = Column(Text, nullable=False)
    references_json = Column(JSON, default=list)
    created_at = Column(DateTime(timezone=True), default=lambda: dt.datetime.now(dt.timezone.utc))


def get_engine():
    settings = get_settings()
    connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
    return create_engine(settings.database_url, connect_args=connect_args, future=True)


engine = get_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
