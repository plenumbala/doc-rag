"""Database session and engine management."""
from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.core.logger import logger
from app.db.models import Base

# SQLite needs check_same_thread=False for FastAPI
_connect_args = {"check_same_thread": False} if settings.use_sqlite_dev else {}

engine = create_engine(
    settings.database_url,
    connect_args=_connect_args,
    pool_pre_ping=True,
    future=True,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)


def init_db() -> None:
    """Create all tables. For Postgres, you should still run the pgvector
    extension SQL (see scripts/init_db.sql) before calling this."""
    logger.info("Initializing database | url={}", _safe_url(settings.database_url))
    Base.metadata.create_all(bind=engine)
    logger.info("Database schema ready ({} tables)", len(Base.metadata.tables))


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency — yields a session and always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _safe_url(url: str) -> str:
    # Hide password in logs
    if "@" in url and "://" in url:
        scheme, rest = url.split("://", 1)
        if "@" in rest:
            creds, host = rest.split("@", 1)
            if ":" in creds:
                user, _ = creds.split(":", 1)
                return f"{scheme}://{user}:***@{host}"
    return url
