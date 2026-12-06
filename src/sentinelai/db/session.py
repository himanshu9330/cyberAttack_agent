"""SQLAlchemy engine and session factory helpers (Postgres-ready, zero global state)."""

from __future__ import annotations

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from sentinelai.db.models import Base


def create_db_engine(db_url: str) -> Engine:
    """Create a SQLAlchemy engine, enabling check_same_thread=False for SQLite."""
    connect_args: dict[str, object] = {}
    if db_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(db_url, connect_args=connect_args, future=True)


def create_session_factory(db_url: str) -> tuple[Engine, sessionmaker[Session]]:
    """Create tables and return `(engine, sessionmaker)` bound to the app instance."""
    engine = create_db_engine(db_url)
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    return engine, factory
