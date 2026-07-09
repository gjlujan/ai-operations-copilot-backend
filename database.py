import os
from contextlib import contextmanager

from dotenv import load_dotenv
from fastapi import HTTPException
from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

load_dotenv()

SCHEMA_NAME = "ai_operations_copilot"

DATABASE_URL = os.getenv("DATABASE_URL")

if DATABASE_URL:
    engine = create_engine(DATABASE_URL, pool_pre_ping=True)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
else:
    engine = None
    SessionLocal = None

Base = declarative_base()


def get_database_url() -> str:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise HTTPException(
            status_code=500,
            detail="DATABASE_URL is not configured.",
        )
    return database_url


def get_engine():
    database_url = get_database_url()
    return create_engine(database_url, pool_pre_ping=True)


@contextmanager
def session_scope():
    session_factory = SessionLocal
    if session_factory is None:
        session_factory = sessionmaker(
            bind=get_engine(),
            autoflush=False,
            autocommit=False,
        )

    session = session_factory()
    try:
        yield session
    finally:
        session.close()


def ensure_schema_exists(bind_engine=None) -> None:
    bind_engine = bind_engine or engine or get_engine()
    with bind_engine.begin() as connection:
        connection.execute(text(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA_NAME}"))


def get_openai_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not set.")
    return api_key
