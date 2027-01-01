import os
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import certifi
from dotenv import load_dotenv
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy import (
    inspect as sa_inspect,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

load_dotenv()


def get_secret(name: str) -> str | None:
    """優先讀取 st.secrets，找不到時退回環境變數（相容本機 .env）。"""
    value = None
    try:
        import streamlit as st

        if name in st.secrets:
            value = st.secrets[name]
    except Exception:
        value = None
    if not value:
        value = os.environ.get(name)
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def resolve_database_url() -> str:
    url = get_secret("DATABASE_URL") or f"sqlite:///{Path.cwd() / 'prompt_studio.db'}"
    # 統一使用 psycopg 3 驅動，相容常見的 PostgreSQL URL 寫法。
    postgres_prefixes = (
        "postgresql+psycopg2://",
        "postgresql+psycopg://",
        "postgresql://",
        "postgres://",
    )
    matched_prefix = next(
        (prefix for prefix in postgres_prefixes if url.startswith(prefix)), None
    )
    if matched_prefix is None:
        return url
    url = "postgresql+psycopg://" + url[len(matched_prefix) :]

    # libpq 的 verify-full / verify-ca 需要明確指定 CA 根憑證檔案，
    # 否則會出現 root certificate file does not exist 的 OperationalError。
    parts = urlsplit(url)
    query = parse_qsl(parts.query, keep_blank_values=True)
    params = dict(query)
    if params.get("sslmode") in {"verify-full", "verify-ca"} and not params.get(
        "sslrootcert"
    ):
        query.append(("sslrootcert", certifi.where()))
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
    )


DATABASE_URL = resolve_database_url()


class Base(DeclarativeBase):
    pass


class Chat(Base):
    __tablename__ = "chats"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    last_used_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=True,
    )
    turns: Mapped[list["Turn"]] = relationship(
        back_populates="chat",
        cascade="all, delete-orphan",
        order_by="Turn.created_at",
    )
    summaries: Mapped[list["ConversationSummary"]] = relationship(
        back_populates="chat",
        cascade="all, delete-orphan",
        order_by="ConversationSummary.version",
    )


class Turn(Base):
    __tablename__ = "turns"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    chat_id: Mapped[str] = mapped_column(
        ForeignKey("chats.id", ondelete="CASCADE"), nullable=False, index=True
    )
    user: Mapped[str] = mapped_column(Text, nullable=False, default="")
    request_user: Mapped[str | None] = mapped_column(Text, nullable=True)
    assistant: Mapped[str] = mapped_column(Text, nullable=False, default="")
    reasoning: Mapped[str] = mapped_column(Text, nullable=False, default="")
    reasoning_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    thinking: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    model: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    deleted_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    context_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    recalled_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    compacted_by_summary_id: Mapped[str | None] = mapped_column(
        String(32), nullable=True, index=True
    )
    chat: Mapped[Chat] = relationship(back_populates="turns")


class ConversationSummary(Base):
    __tablename__ = "conversation_summaries"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    chat_id: Mapped[str] = mapped_column(
        ForeignKey("chats.id", ondelete="CASCADE"), nullable=False, index=True
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    short_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    long_summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    previous_summary_id: Mapped[str | None] = mapped_column(
        String(32), nullable=True
    )
    source_turn_ids: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    state: Mapped[str] = mapped_column(
        String(20), nullable=False, default="draft", index=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    confirmed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    withdrawn_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    chat: Mapped[Chat] = relationship(back_populates="summaries")


class Note(Base):
    __tablename__ = "notes"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False, default="")
    content: Mapped[str] = mapped_column(Text, nullable=False, default="")
    chat_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    turn_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    tags: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    last_reviewed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    review_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class PromptTemplate(Base):
    __tablename__ = "prompt_templates"

    name: Mapped[str] = mapped_column(String(200), primary_key=True)
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


def as_utc(value: datetime | None) -> datetime | None:
    """把 SQLite 讀回的無時區時間視為 UTC，統一成可比較的時區時間。"""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@cache
def get_engine() -> Engine:
    engine_kwargs: dict[str, Any] = {}
    connect_args: dict[str, Any] = {}
    if DATABASE_URL.startswith("sqlite"):
        # check_same_thread 只適用於 SQLite，傳給 PostgreSQL 會造成 ProgrammingError。
        connect_args["check_same_thread"] = False
    else:
        engine_kwargs["pool_pre_ping"] = True
        if DATABASE_URL.startswith("postgresql+psycopg://"):
            # Neon pooler/交易池模式不支援 prepared statements。
            connect_args["prepare_threshold"] = None
    if connect_args:
        engine_kwargs["connect_args"] = connect_args
    engine = create_engine(DATABASE_URL, **engine_kwargs)
    Base.metadata.create_all(engine)
    timestamp_sql = (
        "TIMESTAMP WITH TIME ZONE"
        if engine.dialect.name == "postgresql"
        else "DATETIME"
    )
    chat_columns = {
        col["name"] for col in sa_inspect(engine).get_columns("chats")
    }
    if "deleted_at" not in chat_columns:
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE chats ADD COLUMN deleted_at {timestamp_sql}"))
    if "last_used_at" not in chat_columns:
        with engine.begin() as conn:
            conn.execute(
                text(f"ALTER TABLE chats ADD COLUMN last_used_at {timestamp_sql}")
            )
    turn_columns = {
        col["name"] for col in sa_inspect(engine).get_columns("turns")
    }
    if "request_user" not in turn_columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE turns ADD COLUMN request_user TEXT"))
    if "deleted_at" not in turn_columns:
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE turns ADD COLUMN deleted_at {timestamp_sql}"))
    if "compacted_by_summary_id" not in turn_columns:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "ALTER TABLE turns ADD COLUMN compacted_by_summary_id VARCHAR(32)"
                )
            )
    if "context_at" not in turn_columns:
        with engine.begin() as conn:
            conn.execute(
                text(f"ALTER TABLE turns ADD COLUMN context_at {timestamp_sql}")
            )
    if "recalled_at" not in turn_columns:
        with engine.begin() as conn:
            conn.execute(
                text(f"ALTER TABLE turns ADD COLUMN recalled_at {timestamp_sql}")
            )
    # 舊資料中仍在上下文內的問答，以原本時間作為上下文次序。
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE turns SET context_at = created_at "
                "WHERE deleted_at IS NULL AND context_at IS NULL"
            )
        )
    # 舊對話沒有最後使用時間時，以建立時間或最後一則問答時間補齊。
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE chats SET last_used_at = COALESCE("
                "(SELECT MAX(created_at) FROM turns WHERE turns.chat_id = chats.id), "
                "created_at) WHERE last_used_at IS NULL"
            )
        )
    return engine


engine = get_engine()
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
