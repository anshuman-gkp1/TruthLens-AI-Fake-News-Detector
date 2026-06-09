"""database/session.py — SQLAlchemy database session management"""
import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from typing import Generator

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "sqlite:///./fakenews_db.sqlite"
)

# Connect args specific to SQLite to avoid thread issues
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine_kwargs = {}
if not DATABASE_URL.startswith("sqlite"):
    engine_kwargs["pool_size"] = 10
    engine_kwargs["max_overflow"] = 20

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True, # Test connection health before using
    echo=False,         # Set True to log all SQL queries (dev mode)
    connect_args=connect_args,
    **engine_kwargs
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator:
    """
    FastAPI dependency for database sessions.
    Usage in routes:
        @router.post("/predict")
        async def predict(db: Session = Depends(get_db)):
            ...
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create all tables. Called at startup if tables don't exist."""
    from database.models import Base
    Base.metadata.create_all(bind=engine)
