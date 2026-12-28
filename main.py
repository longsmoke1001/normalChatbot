import base64
import hashlib
import hmac
import math
import os
import random
import re
import time
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    delete,
    inspect as sa_inspect,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

load_dotenv()

st.set_page_config(page_title="DeepSeek Prompt Studio", layout="wide")


def get_secret(name: str) -> str | None:
    """優先讀取 st.secrets，找不到時退回環境變數（相容本機 .env）。"""
    value = None
    try:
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


def check_access_gate() -> None:
    app_password = get_secret("APP_PASSWORD")
    if not app_password or st.session_state.get("access_granted") is True:
        return
    with st.form("access_gate_form"):
        entered = st.text_input("存取密碼", type="password")
        submitted = st.form_submit_button("進入")
    if submitted:
        if hmac.compare_digest(
            entered.encode("utf-8"), app_password.encode("utf-8")
        ):
            st.session_state.access_granted = True
            st.rerun()
        st.error("密碼錯誤。")
    st.stop()


check_access_gate()

# 讓文字框高度跟著內容自動伸縮（不支援 field-sizing 的瀏覽器由 Python 端估算高度）
st.markdown(
    """
    <style>
    @supports (field-sizing: content) {
        div[data-testid="stTextArea"] textarea {
            field-sizing: content;
            height: auto !important;
            min-height: 4rem;
        }
    }
    div[data-testid="stPopover"] button {
        padding-left: 0.35rem;
        padding-right: 0.35rem;
        gap: 0.1rem;
        font-size: 0.75rem;
        white-space: nowrap;
    }
    .st-key-new_chat_button button {
        border-style: dashed !important;
        border-color: rgba(128, 128, 128, 0.6) !important;
    }
    [data-testid="stPopoverBody"] [data-testid="InputInstructions"] {
        display: none;
    }
    .stDownloadButton button,
    [data-testid="stPopover"] button {
        white-space: nowrap;
    }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] > div {
        min-width: 0;
    }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] .stButton button {
        overflow: hidden;
    }
    [data-testid="stSidebar"] [data-testid="stHorizontalBlock"] .stButton button p {
        display: block;
        max-width: 100%;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stAppDeployButton"],
    #MainMenu {
        display: none !important;
    }
    [data-testid="stMainBlockContainer"] {
        padding: 0.5rem 1.5rem 5rem 1.5rem;
    }
    [data-testid="stSidebarUserContent"] {
        padding: 0.75rem 0.8rem 1rem 0.8rem;
    }
    [data-testid="stSidebar"] .block-container {
        padding: 0 !important;
    }
    [data-testid="stVerticalBlock"] {
        gap: 0.5rem;
    }
    [data-testid="stHorizontalBlock"] {
        gap: 0.5rem;
    }
    [data-testid="stExpander"] summary {
        padding: 0.35rem 0.6rem;
    }
    [data-testid="stExpanderDetails"] {
        padding: 0.5rem 0.6rem 0.6rem 0.6rem;
    }
    [data-testid="stExpander"] [data-testid="stVerticalBlock"] {
        gap: 0.35rem;
    }
    [data-testid="stChatMessage"] {
        padding: 0.5rem 0.7rem;
    }
    hr {
        margin: 0.4rem 0 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
REQUEST_TIMEOUT = 120.0
MAX_RETRIES = 1
SYSTEM_PROMPT_TEMPLATES: dict[str, str] = {
    "Blank": "",
}

NOTE_TAG_OPTIONS = ["一般", "技術", "工作", "學習", "其他"]

# 各模型能力表：UI 的所有功能開關都以此為準，缺項一律視為不支援。
MODEL_CAPS: dict[str, dict[str, bool]] = {
    "deepseek-flash": {
        "vision": True,
        "thinking": True,
        "native_search": True,
        "files_api": True,
    },
    # deepseek-v4-pro 官方文件標示不支援 Vision，且 Files API / Web Tools
    # 目前只保證 deepseek-flash 可用，先保守關閉。
    "deepseek-v4-pro": {
        "vision": False,
        "thinking": True,
        "native_search": False,
        "files_api": False,
    },
}
MODEL_OPTIONS = list(MODEL_CAPS)

BASE_DIR = Path.cwd()
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 10 * 1024 * 1024
IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "webp", "gif"]

DATABASE_URL = f"sqlite:///{(BASE_DIR / 'prompt_studio.db').as_posix()}"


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
    turns: Mapped[list["Turn"]] = relationship(
        back_populates="chat",
        cascade="all, delete-orphan",
        order_by="Turn.created_at",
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
    chat: Mapped[Chat] = relationship(back_populates="turns")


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


@st.cache_resource(show_spinner=False)
def get_engine() -> Engine:
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    chat_columns = {
        col["name"] for col in sa_inspect(engine).get_columns("chats")
    }
    if "deleted_at" not in chat_columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE chats ADD COLUMN deleted_at DATETIME"))
    turn_columns = {
        col["name"] for col in sa_inspect(engine).get_columns("turns")
    }
    if "request_user" not in turn_columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE turns ADD COLUMN request_user TEXT"))
    if "deleted_at" not in turn_columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE turns ADD COLUMN deleted_at DATETIME"))
    return engine


engine = get_engine()
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def resolve_default_model() -> str:
    return MODEL if MODEL in MODEL_CAPS else MODEL_OPTIONS[0]


@st.cache_resource(show_spinner=False)
def get_client(api_key: str) -> OpenAI:
    return OpenAI(
        api_key=api_key,
        base_url=BASE_URL,
        timeout=REQUEST_TIMEOUT,
        max_retries=MAX_RETRIES,
    )


api_key = get_secret("DEEPSEEK_API_KEY")
if not api_key:
    st.error(
        "找不到 DEEPSEEK_API_KEY，請確認 Streamlit secrets 或專案根目錄的 .env 檔案設定正確。"
    )
    st.stop()

client = get_client(api_key)


def make_turn(
    user: str,
    assistant: str,
    reasoning: str = "",
    reasoning_seconds: float = 0.0,
    thinking: bool = False,
    model: str | None = None,
    images: list[dict[str, Any]] | None = None,
    request_user: str | None = None,
) -> dict:
    return {
        "id": uuid.uuid4().hex[:8],
        "user": user,
        "request_user": user if request_user is None else request_user,
        "assistant": assistant,
        "reasoning": reasoning,
        "reasoning_seconds": reasoning_seconds,
        "thinking": thinking,
        "model": model,
        "images": images or [],
        "created_at": datetime.now(timezone.utc),
        "deleted_at": None,
    }


def turn_to_dict(turn: Turn) -> dict:
    return {
        "id": turn.id,
        "user": turn.user,
        "request_user": (
            turn.request_user if turn.request_user is not None else turn.user
        ),
        "assistant": turn.assistant,
        "reasoning": turn.reasoning,
        "reasoning_seconds": turn.reasoning_seconds,
        "thinking": turn.thinking,
        "model": turn.model,
        "images": [],
        "created_at": turn.created_at,
        "deleted_at": turn.deleted_at,
    }


def chat_to_dict(chat: Chat) -> dict:
    return {
        "id": chat.id,
        "name": chat.name,
        "system_prompt": chat.system_prompt,
        "turns": [
            turn_to_dict(turn) for turn in chat.turns if turn.deleted_at is None
        ],
    }


def load_chats() -> dict[str, dict]:
    with SessionLocal() as session:
        chats = session.scalars(
            select(Chat)
            .where(Chat.deleted_at.is_(None))
            .order_by(Chat.created_at)
        ).all()
        return {chat.id: chat_to_dict(chat) for chat in chats}


def load_trashed_chats() -> dict[str, dict]:
    with SessionLocal() as session:
        chats = session.scalars(
            select(Chat)
            .where(Chat.deleted_at.is_not(None))
            .order_by(Chat.deleted_at.desc())
        ).all()
        trashed: dict[str, dict] = {}
        for chat in chats:
            chat_dict = chat_to_dict(chat)
            chat_dict["deleted_at"] = chat.deleted_at
            trashed[chat.id] = chat_dict
        return trashed


def load_trashed_turns() -> dict[str, dict]:
    with SessionLocal() as session:
        turns = session.scalars(
            select(Turn)
            .where(Turn.deleted_at.is_not(None))
            .order_by(Turn.deleted_at.desc())
        ).all()
        trashed: dict[str, dict] = {}
        for turn in turns:
            turn_dict = turn_to_dict(turn)
            turn_dict["chat_id"] = turn.chat_id
            turn_dict["chat_name"] = (
                turn.chat.name if turn.chat is not None else "（未知對話）"
            )
            trashed[turn.id] = turn_dict
        return trashed


def question_chat_title(question: str, limit: int = 20) -> str:
    normalized = " ".join(question.split())
    if not normalized:
        return ""
    return normalized[:limit] + ("…" if len(normalized) > limit else "")


def is_default_chat_name(name: str) -> bool:
    return re.fullmatch(r"對話\s*\d+", name.strip()) is not None


def auto_name_chats() -> None:
    for chat_id, chat_obj in st.session_state.chats.items():
        if not is_default_chat_name(chat_obj["name"]):
            continue
        first_question = next(
            (
                " ".join(turn["user"].split())
                for turn in chat_obj["turns"]
                if turn["user"].strip()
            ),
            "",
        )
        if not first_question:
            continue
        new_name = question_chat_title(first_question)
        chat_obj["name"] = new_name
        with SessionLocal() as session:
            db_chat = session.get(Chat, chat_id)
            if db_chat is not None:
                db_chat.name = new_name
                session.commit()
        name_key = f"name_{chat_id}"
        if name_key in st.session_state:
            st.session_state[name_key] = new_name


def create_chat(
    name: str | None = None, system_prompt: str | None = None
) -> str:
    chat_id = uuid.uuid4().hex[:8]
    chat_name = name or f"對話 {len(st.session_state.chats) + 1}"
    prompt = "" if system_prompt is None else system_prompt
    with SessionLocal() as session:
        session.add(
            Chat(
                id=chat_id,
                name=chat_name,
                system_prompt=prompt,
            )
        )
        session.commit()
    st.session_state.chats[chat_id] = {
        "id": chat_id,
        "name": chat_name,
        "system_prompt": prompt,
        "turns": [],
    }
    st.session_state.current_chat_id = chat_id
    return chat_id


def rename_chat(chat_id: str) -> None:
    name = st.session_state[f"name_{chat_id}"]
    st.session_state.chats[chat_id]["name"] = name
    with SessionLocal() as session:
        db_chat = session.get(Chat, chat_id)
        if db_chat is not None:
            db_chat.name = name
            session.commit()


def delete_chat(chat_id: str) -> None:
    with SessionLocal() as session:
        db_chat = session.get(Chat, chat_id)
        if db_chat is not None:
            db_chat.deleted_at = datetime.now(timezone.utc)
            session.commit()


def move_chat_to_trash(chat_id: str) -> None:
    chat_obj = st.session_state.chats.pop(chat_id, None)
    delete_chat(chat_id)
    if chat_obj is not None:
        chat_obj["deleted_at"] = datetime.now(timezone.utc)
        st.session_state.trashed_chats[chat_id] = chat_obj
    undo_state = st.session_state.get("undo_truncate")
    if undo_state and undo_state.get("chat_id") == chat_id:
        st.session_state.undo_truncate = None


def restore_chat(chat_id: str) -> None:
    with SessionLocal() as session:
        db_chat = session.get(Chat, chat_id)
        if db_chat is None:
            return
        db_chat.deleted_at = None
        session.commit()
        restored = chat_to_dict(db_chat)
    st.session_state.trashed_chats.pop(chat_id, None)
    st.session_state.chats[chat_id] = restored
    st.session_state.current_chat_id = chat_id


def permanently_delete_chat(chat_id: str) -> None:
    with SessionLocal() as session:
        db_chat = session.get(Chat, chat_id)
        if db_chat is not None:
            session.delete(db_chat)
            session.commit()
    st.session_state.trashed_chats.pop(chat_id, None)
    st.session_state.trashed_turns = {
        turn_id: turn
        for turn_id, turn in st.session_state.trashed_turns.items()
        if turn.get("chat_id") != chat_id
    }


def persist_chat_fields(chat: dict) -> None:
    with SessionLocal() as session:
        db_chat = session.get(Chat, chat["id"])
        if db_chat is not None and (
            db_chat.name != chat["name"] or db_chat.system_prompt != chat["system_prompt"]
        ):
            db_chat.name = chat["name"]
            db_chat.system_prompt = chat["system_prompt"]
            session.commit()


def load_prompt_templates() -> dict[str, str]:
    templates = dict(SYSTEM_PROMPT_TEMPLATES)
    with SessionLocal() as session:
        custom_templates = session.scalars(
            select(PromptTemplate).order_by(PromptTemplate.created_at)
        ).all()
        for template in custom_templates:
            templates[template.name] = template.system_prompt
    return templates


def save_prompt_template(name: str, system_prompt: str) -> None:
    with SessionLocal() as session:
        db_template = session.get(PromptTemplate, name)
        if db_template is None:
            session.add(
                PromptTemplate(name=name, system_prompt=system_prompt)
            )
        else:
            db_template.system_prompt = system_prompt
        session.commit()
    st.session_state.prompt_templates[name] = system_prompt


def delete_prompt_template(name: str) -> int:
    template_prompt = st.session_state.prompt_templates.get(name)
    with SessionLocal() as session:
        db_template = session.get(PromptTemplate, name)
        if db_template is not None:
            session.delete(db_template)
            session.commit()
    st.session_state.prompt_templates.pop(name, None)
    if template_prompt is None:
        return 0
    matching_ids = [
        chat_id
        for chat_id, chat_obj in list(st.session_state.chats.items())
        if chat_obj["system_prompt"] == template_prompt
    ]
    for chat_id in matching_ids:
        move_chat_to_trash(chat_id)
    if st.session_state.current_chat_id not in st.session_state.chats:
        if st.session_state.chats:
            st.session_state.current_chat_id = next(iter(st.session_state.chats))
        else:
            create_chat()
    return len(matching_ids)


def apply_prompt_template(chat_id: str) -> None:
    chat_obj = st.session_state.chats[chat_id]
    if chat_obj["turns"]:
        return
    template_name = st.session_state.get(f"template_{chat_id}")
    if not template_name:
        return
    template = st.session_state.prompt_templates[template_name]
    chat_obj["system_prompt"] = template
    st.session_state[f"sys_{chat_id}"] = template


def persist_turn_edits(chat: dict) -> None:
    with SessionLocal() as session:
        changed = False
        for turn in chat["turns"]:
            db_turn = session.get(Turn, turn["id"])
            if db_turn is None:
                continue
            if db_turn.user != turn["user"] or db_turn.assistant != turn["assistant"]:
                if db_turn.user != turn["user"]:
                    # 使用者手改問題後，舊的 request_user 已不對應，改用新文字重播。
                    turn["request_user"] = turn["user"]
                    db_turn.request_user = turn["user"]
                db_turn.user = turn["user"]
                db_turn.assistant = turn["assistant"]
                changed = True
        if changed:
            session.commit()


def add_turn(chat_id: str, turn: dict) -> None:
    # 圖片 base64 不寫入資料庫。
    with SessionLocal() as session:
        session.add(
            Turn(
                id=turn["id"],
                chat_id=chat_id,
                user=turn["user"],
                request_user=turn.get("request_user", turn["user"]),
                assistant=turn["assistant"],
                reasoning=turn.get("reasoning", ""),
                reasoning_seconds=turn.get("reasoning_seconds", 0.0),
                thinking=turn.get("thinking", False),
                model=turn.get("model"),
                created_at=turn.get("created_at") or datetime.now(timezone.utc),
            )
        )
        session.commit()


def delete_turns(chat: dict, keep_count: int) -> list[dict]:
    removed = chat["turns"][keep_count:]
    chat["turns"] = chat["turns"][:keep_count]
    removed_ids = [turn["id"] for turn in removed]
    snapshots: list[dict] = []
    if removed_ids:
        deleted_at = datetime.now(timezone.utc)
        with SessionLocal() as session:
            db_turns = session.scalars(
                select(Turn).where(Turn.id.in_(removed_ids))
            ).all()
            db_by_id = {turn.id: turn for turn in db_turns}
            for turn in removed:
                db_turn = db_by_id.get(turn["id"])
                snapshots.append(
                    {
                        "id": turn["id"],
                        "user": turn["user"],
                        "request_user": turn.get("request_user", turn["user"]),
                        "assistant": turn["assistant"],
                        "reasoning": turn.get("reasoning", ""),
                        "reasoning_seconds": turn.get("reasoning_seconds", 0.0),
                        "thinking": turn.get("thinking", False),
                        "model": turn.get("model"),
                        "images": turn.get("images") or [],
                        "created_at": (
                            db_turn.created_at
                            if db_turn is not None and db_turn.created_at is not None
                            else turn.get("created_at")
                        ),
                        "deleted_at": deleted_at,
                    }
                )
            for db_turn in db_turns:
                db_turn.deleted_at = deleted_at
            session.commit()
        trashed_turns = st.session_state.setdefault("trashed_turns", {})
        for snapshot in snapshots:
            trashed_turns[snapshot["id"]] = {
                **snapshot,
                "chat_id": chat["id"],
                "chat_name": chat["name"],
            }
    return snapshots


def restore_turns(chat: dict, snapshots: list[dict]) -> None:
    if not snapshots:
        return
    restored_ids = {snapshot["id"] for snapshot in snapshots}
    with SessionLocal() as session:
        for snapshot in snapshots:
            db_turn = session.get(Turn, snapshot["id"])
            if db_turn is not None:
                db_turn.deleted_at = None
                continue
            db_turn = Turn(
                id=snapshot["id"],
                chat_id=chat["id"],
                user=snapshot["user"],
                request_user=snapshot.get("request_user", snapshot["user"]),
                assistant=snapshot["assistant"],
                reasoning=snapshot.get("reasoning", ""),
                reasoning_seconds=snapshot.get("reasoning_seconds", 0.0),
                thinking=snapshot.get("thinking", False),
                model=snapshot.get("model"),
            )
            if snapshot.get("created_at") is not None:
                db_turn.created_at = snapshot["created_at"]
            session.add(db_turn)
        session.commit()
    trashed_turns = st.session_state.get("trashed_turns")
    if trashed_turns is not None:
        for turn_id in restored_ids:
            trashed_turns.pop(turn_id, None)
    existing_ids = {turn["id"] for turn in chat["turns"]}
    for snapshot in snapshots:
        if snapshot["id"] in existing_ids:
            continue
        chat["turns"].append(
            {
                "id": snapshot["id"],
                "user": snapshot["user"],
                "request_user": snapshot.get("request_user", snapshot["user"]),
                "assistant": snapshot["assistant"],
                "reasoning": snapshot.get("reasoning", ""),
                "reasoning_seconds": snapshot.get("reasoning_seconds", 0.0),
                "thinking": snapshot.get("thinking", False),
                "model": snapshot.get("model"),
                "images": snapshot.get("images") or [],
                "created_at": snapshot.get("created_at"),
                "deleted_at": None,
            }
        )
    chat["turns"].sort(key=lambda item: str(item.get("created_at") or ""))


def drop_turn_from_undo(turn_id: str, chat_id: str | None = None) -> None:
    undo_state = st.session_state.get("undo_truncate")
    if not undo_state:
        return
    if chat_id is not None and undo_state.get("chat_id") != chat_id:
        return
    remaining = [
        snap
        for snap in undo_state.get("turns", [])
        if snap.get("id") != turn_id
    ]
    if remaining:
        undo_state["turns"] = remaining
    else:
        st.session_state.undo_truncate = None


def restore_trashed_turn(turn_id: str) -> None:
    snapshot = st.session_state.trashed_turns.get(turn_id)
    with SessionLocal() as session:
        db_turn = session.get(Turn, turn_id)
        if db_turn is None:
            return
        db_turn.deleted_at = None
        session.commit()
        chat_id = db_turn.chat_id
        turn_dict = turn_to_dict(db_turn)
    st.session_state.trashed_turns.pop(turn_id, None)
    drop_turn_from_undo(turn_id, chat_id)
    chat_obj = st.session_state.chats.get(chat_id)
    if chat_obj is None:
        return
    restored = dict(snapshot) if snapshot is not None else turn_dict
    restored.pop("deleted_at", None)
    restored.pop("chat_name", None)
    restored.pop("chat_id", None)
    if all(turn["id"] != turn_id for turn in chat_obj["turns"]):
        chat_obj["turns"].append(restored)
    chat_obj["turns"].sort(key=lambda item: str(item.get("created_at") or ""))


def permanently_delete_turn(turn_id: str) -> None:
    with SessionLocal() as session:
        db_turn = session.get(Turn, turn_id)
        chat_id = db_turn.chat_id if db_turn is not None else None
        if db_turn is not None:
            session.delete(db_turn)
            session.commit()
    st.session_state.trashed_turns.pop(turn_id, None)
    drop_turn_from_undo(turn_id, chat_id)


def note_to_dict(note: Note) -> dict:
    return {
        "id": note.id,
        "title": note.title,
        "content": note.content,
        "chat_id": note.chat_id,
        "turn_id": note.turn_id,
        "tags": note.tags,
        "created_at": note.created_at,
        "last_reviewed_at": note.last_reviewed_at,
        "review_count": note.review_count,
    }


def load_notes() -> dict[str, dict]:
    with SessionLocal() as session:
        notes = session.scalars(select(Note).order_by(Note.created_at.desc())).all()
        return {note.id: note_to_dict(note) for note in notes}


def save_note(
    title: str,
    content: str,
    chat_id: str,
    turn_id: str,
    tags: str,
) -> str:
    note_id = uuid.uuid4().hex[:12]
    clean_title = title.strip() or " ".join(content.split())[:40] or "（無標題）"
    clean_tags = ",".join(
        tag.strip() for tag in tags.split(",") if tag.strip()
    )
    created_at = datetime.now(timezone.utc)
    with SessionLocal() as session:
        session.add(
            Note(
                id=note_id,
                title=clean_title,
                content=content,
                chat_id=chat_id,
                turn_id=turn_id,
                tags=clean_tags,
                created_at=created_at,
                last_reviewed_at=None,
                review_count=0,
            )
        )
        session.commit()
    st.session_state.notes[note_id] = {
        "id": note_id,
        "title": clean_title,
        "content": content,
        "chat_id": chat_id,
        "turn_id": turn_id,
        "tags": clean_tags,
        "created_at": created_at,
        "last_reviewed_at": None,
        "review_count": 0,
    }
    return note_id


def review_note(note_id: str) -> None:
    now = datetime.now(timezone.utc)
    with SessionLocal() as session:
        db_note = session.get(Note, note_id)
        if db_note is None:
            return
        db_note.review_count += 1
        db_note.last_reviewed_at = now
        session.commit()
    note = st.session_state.notes.get(note_id)
    if note is not None:
        note["review_count"] += 1
        note["last_reviewed_at"] = now


def delete_note(note_id: str) -> None:
    with SessionLocal() as session:
        db_note = session.get(Note, note_id)
        if db_note is not None:
            session.delete(db_note)
            session.commit()
    st.session_state.notes.pop(note_id, None)
    if st.session_state.get("random_note_id") == note_id:
        st.session_state.random_note_id = None


def format_note_time(value: datetime | None) -> str:
    if value is None:
        return "尚未重溫"
    return value.strftime("%Y-%m-%d %H:%M")


def note_to_markdown(note: dict) -> str:
    lines = [f"# {note['title'] or '（無標題）'}", ""]
    if note["tags"]:
        lines.append(f"**標籤：** {note['tags']}")
    lines.append(f"**重溫次數：** {note['review_count']}")
    lines.append(f"**上次重溫：** {format_note_time(note['last_reviewed_at'])}")
    lines.extend(["", note["content"]])
    return "\n".join(lines)


def markdown_filename(title: str) -> str:
    stem = re.sub(r'[\\/:*?"<>|]+', "_", title.strip()) or "note"
    return f"{stem}.md"


def build_user_content(
    text: str, images: list[dict[str, Any]] | None = None
) -> str | list[dict[str, Any]]:
    if not images:
        return text
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for image in images:
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{image['mime']};base64,{image['b64']}"
                },
            }
        )
    return content


def build_messages(chat_obj, new_question=None, new_images=None):
    messages = [{"role": "system", "content": chat_obj["system_prompt"]}]
    for turn in chat_obj["turns"]:
        messages.append(
            {
                "role": "user",
                "content": build_user_content(
                    turn.get("request_user", turn["user"]), turn.get("images")
                ),
            }
        )
        messages.append({"role": "assistant", "content": turn["assistant"]})
    if new_question is not None:
        messages.append(
            {
                "role": "user",
                "content": build_user_content(new_question, new_images),
            }
        )
    return messages


def display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def auto_height(text: str, min_lines: int = 2, line_width: int = 80) -> int:
    """依文字長度估一個夠用的高度，避免空白一大塊。"""
    lines = 0
    for raw in text.split("\n") or [""]:
        lines += max(1, math.ceil(display_width(raw) / line_width))
    lines = max(min_lines, lines)
    return max(68, lines * 26 + 16)


def delta_text(delta: Any, field: str) -> str:
    """讀取 delta 上的欄位；DeepSeek 擴展欄位可能落在 model_extra。"""
    value = getattr(delta, field, None)
    if value is None:
        extra = getattr(delta, "model_extra", None) or {}
        value = extra.get(field)
    return value or ""


def usage_int(usage: Any, field: str) -> int | None:
    """讀取 usage 欄位（含 DeepSeek 擴展欄位）。"""
    value = getattr(usage, field, None)
    if value is None:
        extra = getattr(usage, "model_extra", None) or {}
        value = extra.get(field)
    return value if isinstance(value, int) else None


def detect_image_mime(data: bytes) -> str | None:
    """依檔案內容判斷格式，不信任副檔名。"""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def save_upload(data: bytes, original_name: str) -> tuple[str, Path]:
    digest = hashlib.sha256(data).hexdigest()
    safe_name = re.sub(r"[^\w.\-]+", "_", Path(original_name).name).strip("._") or "image"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{digest[:16]}_{safe_name}"
    if not path.exists():
        path.write_bytes(data)
    return digest, path


def add_image_attachments(
    files: list[tuple[str, bytes]],
    pending: list[dict[str, Any]],
    rejected: set[str],
) -> tuple[list[dict[str, Any]], list[str], set[str]]:
    """把新上傳的檔案併進 pending；回傳 (pending, 錯誤訊息, 已拒絕的 sha)。"""
    errors: list[str] = []
    seen = {item["sha"] for item in pending} | rejected

    for name, data in files:
        digest = hashlib.sha256(data).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)

        if len(data) > MAX_IMAGE_BYTES:
            rejected.add(digest)
            errors.append(f"{name}：超過 10 MiB，已忽略。")
            continue

        mime = detect_image_mime(data)
        if mime is None:
            rejected.add(digest)
            errors.append(f"{name}：格式不支援（僅 jpg / png / webp / gif），已忽略。")
            continue

        if len(pending) >= MAX_IMAGES:
            rejected.add(digest)
            errors.append(f"{name}：最多 {MAX_IMAGES} 張，已忽略。")
            continue

        try:
            _, path = save_upload(data, name)
        except OSError as exc:
            rejected.add(digest)
            errors.append(f"{name}：存檔失敗（{exc}），已忽略。")
            continue

        pending.append(
            {
                "sha": digest,
                "name": name,
                "mime": mime,
                "b64": base64.b64encode(data).decode("ascii"),
                "path": str(path),
            }
        )

    return pending, errors, rejected


def image_data_url(image: dict[str, Any]) -> str:
    return f"data:{image['mime']};base64,{image['b64']}"


def dismiss_trashed_turn_dialog() -> None:
    st.session_state.view_trashed_turn_ids = None


@st.dialog("垃圾桶中的問答", width="large", on_dismiss=dismiss_trashed_turn_dialog)
def show_trashed_turns_dialog(turns: list[dict]) -> None:
    for idx, turn in enumerate(turns, 1):
        if idx > 1:
            st.divider()
        st.caption(f"對話：{turn.get('chat_name', '（未知對話）')}")
        st.subheader(f"問題 {idx}" if len(turns) > 1 else "問題")
        st.markdown(turn["user"] or "（空白問題）")
        for image in turn.get("images") or []:
            st.image(image_data_url(image), width=240)
        if turn.get("reasoning"):
            with st.expander("思考過程", expanded=False):
                st.markdown(turn["reasoning"])
        st.subheader(f"回答 {idx}" if len(turns) > 1 else "回答")
        st.markdown(turn["assistant"] or "（空白回答）")
    if st.button("關閉", key="close_trashed_turn_dialog", use_container_width=True):
        st.session_state.view_trashed_turn_ids = None
        st.rerun()


if "chats" not in st.session_state:
    st.session_state.chats = load_chats()

if "trashed_chats" not in st.session_state:
    st.session_state.trashed_chats = load_trashed_chats()

if "trashed_turns" not in st.session_state:
    st.session_state.trashed_turns = load_trashed_turns()

if "notes" not in st.session_state:
    st.session_state.notes = load_notes()

if "prompt_templates" not in st.session_state:
    st.session_state.prompt_templates = load_prompt_templates()

if st.session_state.get("new_chat_template") not in st.session_state.prompt_templates:
    st.session_state.new_chat_template = (
        "Blank"
        if "Blank" in st.session_state.prompt_templates
        else next(iter(st.session_state.prompt_templates))
    )
for _chat_id in st.session_state.chats:
    _template_key = f"template_{_chat_id}"
    if (
        _template_key in st.session_state
        and st.session_state[_template_key] not in st.session_state.prompt_templates
    ):
        del st.session_state[_template_key]

if (
    "current_chat_id" not in st.session_state
    or st.session_state.current_chat_id not in st.session_state.chats
):
    if st.session_state.chats:
        st.session_state.current_chat_id = next(iter(st.session_state.chats))
    else:
        create_chat()

cid = st.session_state.current_chat_id
chat = st.session_state.chats[cid]

auto_name_chats()

if "editing_turns" not in st.session_state:
    st.session_state.editing_turns = set()

truncate_from_idx: int | None = None

# ---------------- 左側控制欄 ----------------
with st.sidebar:
    if "model_choice" not in st.session_state:
        st.session_state.model_choice = resolve_default_model()
    selected_model = st.session_state.model_choice or MODEL_OPTIONS[0]
    if selected_model not in MODEL_CAPS:
        selected_model = MODEL_OPTIONS[0]
        st.session_state.model_choice = selected_model
    caps = MODEL_CAPS[selected_model]

    with st.expander("對話列表", expanded=True):
        if st.button(
            "新增對話",
            key="new_chat_button",
            use_container_width=True,
            type="secondary",
        ):
            st.session_state.show_new_chat_form = True
            st.rerun()

        if st.session_state.get("show_new_chat_form"):
            template_names = list(st.session_state.prompt_templates)
            new_chat_template = st.selectbox(
                "新對話模板",
                template_names,
                index=(
                    template_names.index("Blank")
                    if "Blank" in template_names
                    else 0
                ),
                key="new_chat_template",
            )
            st.caption("模板 System Prompt：")
            st.text_area(
                label="模板內容",
                value=st.session_state.prompt_templates[new_chat_template] or "（空白）",
                height=300,          # 高度可自訂
                disabled=True,       # 只看不編輯（若想能改可設 False）
                label_visibility="collapsed",  # 隱藏標籤，保留 caption
            )
            confirm_col, cancel_col = st.columns(2)
            with confirm_col:
                if st.button(
                    "確認",
                    key="confirm_new_chat",
                    use_container_width=True,
                    type="primary",
                ):
                    create_chat(
                        system_prompt=st.session_state.prompt_templates[
                            new_chat_template
                        ]
                    )
                    st.session_state.show_new_chat_form = False
                    st.rerun()
            with cancel_col:
                if st.button(
                    "取消",
                    key="cancel_new_chat",
                    use_container_width=True,
                ):
                    st.session_state.show_new_chat_form = False
                    st.rerun()

        for _cid, _chat in list(st.session_state.chats.items()):
            active = _cid == cid
            label = f"{'目前：' if active else ''}{_chat['name']}（{len(_chat['turns'])} 則）"
            if active:
                chat_col, action_col = st.columns([10, 2])
            else:
                chat_col, action_col = st.container(), None
            with chat_col:
                if st.button(
                    label,
                    key=f"sel_{_cid}",
                    use_container_width=True,
                    type="primary" if active else "secondary",
                ):
                    st.session_state.current_chat_id = _cid
                    st.rerun()
            if action_col is not None:
                with action_col:
                    with st.popover("⚙️", help="重新命名 / 刪除當前對話"):
                        st.text_input(
                            "對話名稱",
                            value=_chat["name"],
                            key=f"name_{_cid}",
                            on_change=rename_chat,
                            args=(_cid,),
                        )
                        if st.button(
                            "刪除此對話",
                            key=f"delete_chat_{_cid}",
                            use_container_width=True,
                        ):
                            move_chat_to_trash(_cid)
                            if not st.session_state.chats:
                                create_chat()
                            else:
                                st.session_state.current_chat_id = next(
                                    iter(st.session_state.chats)
                                )
                            st.rerun()

    with st.expander("垃圾桶", expanded=False):
        trashed_chats = st.session_state.trashed_chats
        trashed_turns = st.session_state.trashed_turns
        if not trashed_chats and not trashed_turns:
            st.caption("垃圾桶是空的。")
        else:
            if trashed_chats:
                st.caption(f"已刪除對話（{len(trashed_chats)}）")
                for _trash_id, _trash_chat in list(trashed_chats.items()):
                    st.caption(
                        f"{_trash_chat['name']}（{len(_trash_chat['turns'])} 則）"
                    )
                    restore_col, purge_col = st.columns(2)
                    with restore_col:
                        if st.button(
                            "復原",
                            key=f"restore_chat_{_trash_id}",
                            use_container_width=True,
                        ):
                            restore_chat(_trash_id)
                            st.rerun()
                    with purge_col:
                        if st.button(
                            "永久刪除",
                            key=f"purge_chat_{_trash_id}",
                            use_container_width=True,
                        ):
                            permanently_delete_chat(_trash_id)
                            st.rerun()
            if trashed_turns:
                turn_groups: dict[tuple[str, str], list[tuple[str, dict]]] = {}
                for _turn_id, _turn in trashed_turns.items():
                    group_key = (
                        _turn.get("chat_id", ""),
                        str(_turn.get("deleted_at") or _turn_id),
                    )
                    turn_groups.setdefault(group_key, []).append(
                        (_turn_id, _turn)
                    )
                st.caption(
                    f"已刪除問答（{len(turn_groups)} 批，共 {len(trashed_turns)} 則）"
                )
                for _items in turn_groups.values():
                    _group_turn = _items[0][1]
                    _group_ids = [_turn_id for _turn_id, _turn in _items]
                    preview = (
                        " ".join(_group_turn["user"].split())[:30]
                        or "（空白問題）"
                    )
                    _first_id = _group_ids[0]
                    if st.button(
                        f"{_group_turn.get('chat_name', '（未知對話）')}"
                        f"｜{len(_items)} 則｜{preview}",
                        key=f"view_trash_group_{_first_id}",
                        use_container_width=True,
                        help="查看這批已刪除的問答",
                    ):
                        st.session_state.view_trashed_turn_ids = _group_ids
                    restore_col, purge_col = st.columns(2)
                    with restore_col:
                        if _group_turn["chat_id"] in st.session_state.chats:
                            if st.button(
                                "復原",
                                key=f"restore_turn_group_{_first_id}",
                                use_container_width=True,
                            ):
                                for _turn_id in _group_ids:
                                    restore_trashed_turn(_turn_id)
                                st.rerun()
                        else:
                            st.caption("所屬對話在垃圾桶")
                    with purge_col:
                        if st.button(
                            "永久刪除",
                            key=f"purge_turn_group_{_first_id}",
                            use_container_width=True,
                        ):
                            for _turn_id in _group_ids:
                                permanently_delete_turn(_turn_id)
                            st.rerun()

    with st.expander("Prompt 與上下文", expanded=False):
        if st.session_state.get("template_flash"):
            st.success(st.session_state.pop("template_flash"))
        with st.popover("新增模板"):
            with st.form("add_prompt_template_form"):
                new_template_name = st.text_input(
                    "模板名稱",
                    key="new_template_name",
                    placeholder="輸入新模板名稱",
                )
                new_template_prompt = st.text_area(
                    "模板 System Prompt",
                    value=chat["system_prompt"],
                    height=120,
                    key="new_template_prompt",
                )
                add_template_submitted = st.form_submit_button("儲存模板")
            if add_template_submitted:
                clean_name = new_template_name.strip()
                if not clean_name:
                    st.error("請輸入模板名稱。")
                elif clean_name in st.session_state.prompt_templates:
                    st.error("模板名稱已存在。")
                else:
                    save_prompt_template(clean_name, new_template_prompt)
                    st.session_state.template_flash = f"已新增模板：{clean_name}"
                    st.rerun()
        with st.expander("模板管理", expanded=False):
            for template_name, template_prompt in list(
                st.session_state.prompt_templates.items()
            ):
                used_count = sum(
                    1
                    for _chat_obj in st.session_state.chats.values()
                    if _chat_obj["system_prompt"] == template_prompt
                )
                info_col, delete_col = st.columns([4, 2])
                with info_col:
                    with st.popover(
                        f"{template_name}",
                        use_container_width=True,
                    ):
                        st.caption(f"模板：{template_name}")
                        st.text(template_prompt or "（空白）")
                with delete_col:
                    if template_name in SYSTEM_PROMPT_TEMPLATES:
                        st.caption("內建")
                    else:
                        if st.button(
                            "刪除",
                            key=f"delete_template_{template_name}",
                            help="刪除模板會同時把使用此模板的對話移到垃圾桶",
                            use_container_width=True,
                        ):
                            if used_count > 0:
                                st.session_state.pending_delete_template = (
                                    template_name
                                )
                            else:
                                delete_prompt_template(template_name)
                                st.session_state.template_flash = (
                                    f"已刪除模板：{template_name}"
                                )
                                st.rerun()

            pending_delete = st.session_state.get("pending_delete_template")
            if pending_delete in st.session_state.prompt_templates:
                pending_prompt = st.session_state.prompt_templates[pending_delete]
                pending_count = sum(
                    1
                    for _chat_obj in st.session_state.chats.values()
                    if _chat_obj["system_prompt"] == pending_prompt
                )
                st.warning(
                    f"模板「{pending_delete}」目前有 {pending_count} 個對話使用中。"
                    "刪除模板會同時把這些對話移到垃圾桶。"
                )
                confirm_col, cancel_col = st.columns(2)
                with confirm_col:
                    if st.button(
                        "確認刪除",
                        key="confirm_delete_template",
                        type="primary",
                        use_container_width=True,
                    ):
                        removed_count = delete_prompt_template(pending_delete)
                        st.session_state.pending_delete_template = None
                        st.session_state.template_flash = (
                            f"已刪除模板：{pending_delete}，"
                            f"並移除 {removed_count} 個對話"
                        )
                        st.rerun()
                with cancel_col:
                    if st.button(
                        "取消",
                        key="cancel_delete_template",
                        use_container_width=True,
                    ):
                        st.session_state.pending_delete_template = None
                        st.rerun()
            elif pending_delete is not None:
                st.session_state.pending_delete_template = None
        undo_state = st.session_state.get("undo_truncate")
        undo_for_chat = bool(
            undo_state
            and undo_state.get("chat_id") == cid
            and undo_state.get("turns")
        )
        if not chat["turns"] and not undo_for_chat:
            st.selectbox(
                "套用模板",
                list(st.session_state.prompt_templates),
                index=None,
                placeholder="選擇模板…",
                key=f"template_{cid}",
                on_change=apply_prompt_template,
                args=(cid,),
            )
            prompt_key = f"sys_{cid}"
            if prompt_key not in st.session_state:
                st.session_state[prompt_key] = chat["system_prompt"]
            chat["system_prompt"] = st.text_area(
                "System Prompt（第一則問答前可修改）",
                height=160,
                key=prompt_key,
            )
        else:
            st.caption("System Prompt 已鎖定，避免破壞 prefix cache。")
            st.text_area(
                "System Prompt（已鎖定）",
                value=chat["system_prompt"],
                height=160,
                disabled=True,
                key=f"sys_locked_{cid}",
            )
        persist_chat_fields(chat)

        col1, col2 = st.columns(2)

        # ---------- 每則問答的帶入開關（從正面移過來） ----------
        st.divider()
        st.subheader("每則問答帶入設定")

        if not chat["turns"]:
            st.caption("目前沒有問答紀錄。")
        else:
            with st.expander("展開／收起逐則設定", expanded=True):
                for idx, turn in enumerate(chat["turns"], 1):
                    preview = " ".join(turn["user"].split())[:40] or "（空白問題）"
                    st.caption(f"第 {idx} 則：{preview}")
                    if st.button(
                        "刪除此則及之後",
                        key=f"{cid}_{turn['id']}_truncate",
                        use_container_width=True,
                        help="保留此則之前的問答，刪除此則與之後所有問答",
                    ):
                        truncate_from_idx = idx - 1

    with st.expander("token用量估算", expanded=False):
        preview_msgs = build_messages(chat)
        total_chars = sum(len(m["content"]) for m in preview_msgs)
        st.write(f"對話問答總數：**{len(chat['turns'])}** 則")
        st.caption(f"預估送出字元數：約 {total_chars} 字｜模型：`{selected_model}`")
        last_usage = chat.get("last_usage")
        if last_usage:
            hit = last_usage.get("prompt_cache_hit_tokens")
            miss = last_usage.get("prompt_cache_miss_tokens")
            total = last_usage.get("total_tokens")
            prompt_total = (
                (hit or 0) + (miss or 0)
                if hit is not None or miss is not None
                else None
            )
            hit_rate = (
                f"（{(hit or 0) / prompt_total:.0%}）"
                if prompt_total
                else ""
            )
            st.caption(
                "上次回應 usage："
                f"prompt_cache_hit_tokens={hit if hit is not None else '—'}｜"
                f"prompt_cache_miss_tokens={miss if miss is not None else '—'}｜"
                f"total_tokens={total if total is not None else '—'}"
                f"｜cache 命中率={hit_rate or '—'}"
            )
            if hit == 0 and prompt_total is not None and prompt_total < 256:
                st.caption(
                    f"提示：上次 prompt 只有約 {prompt_total} tokens；"
                    "DeepSeek prefix cache 在短 prompt 通常不會命中，"
                    "多聊幾輪或使用較長的 system prompt 後再觀察。"
                )

    with st.expander("筆記重溫", expanded=False):
        if st.session_state.get("note_flash"):
            st.success(st.session_state.pop("note_flash"))

        all_notes = sorted(
            st.session_state.notes.values(),
            key=lambda item: item["created_at"],
            reverse=True,
        )
        note_query = st.text_input(
            "搜尋筆記（標題／內容／標籤）",
            key="note_search",
        ).strip().lower()
        if note_query:
            visible_notes = [
                note
                for note in all_notes
                if note_query in note["title"].lower()
                or note_query in note["content"].lower()
                or note_query in note["tags"].lower()
            ]
        else:
            visible_notes = all_notes

        if st.button(
            "隨機重溫",
            use_container_width=True,
            disabled=not visible_notes,
        ):
            st.session_state.random_note_id = random.choice(
                [note["id"] for note in visible_notes]
            )

        random_note_id = st.session_state.get("random_note_id")
        random_note = st.session_state.notes.get(random_note_id)
        if random_note is not None:
            with st.expander(
                f"{random_note['title'] or '（無標題）'}",
                expanded=True,
            ):
                if random_note["tags"]:
                    st.caption(f"標籤：{random_note['tags']}")
                st.caption(
                    f"重溫 {random_note['review_count']} 次｜"
                    f"上次重溫：{format_note_time(random_note['last_reviewed_at'])}"
                )
                st.markdown(random_note["content"])

        if not visible_notes:
            st.caption("沒有符合的筆記。" if all_notes else "尚無筆記。")

        for note in visible_notes:
            with st.expander(f"{note['title'] or '（無標題）'}", expanded=False):
                if note["tags"]:
                    st.caption(f"標籤：{note['tags']}")
                st.caption(
                    f"重溫 {note['review_count']} 次｜"
                    f"上次重溫：{format_note_time(note['last_reviewed_at'])}"
                )
                st.markdown(note["content"])
                review_col, delete_col = st.columns(2)
                with review_col:
                    if st.button(
                        "已重溫",
                        key=f"review_note_{note['id']}",
                        use_container_width=True,
                    ):
                        review_note(note["id"])
                        st.rerun()
                with delete_col:
                    if st.button(
                        "刪除",
                        key=f"delete_note_{note['id']}",
                        use_container_width=True,
                    ):
                        delete_note(note["id"])
                        st.rerun()

        if all_notes:
            export_ids = [note["id"] for note in all_notes]
            selected_note_id = st.selectbox(
                "選擇筆記匯出",
                options=export_ids,
                format_func=lambda note_id: (
                    st.session_state.notes[note_id]["title"] or "（無標題）"
                ),
            )
            selected_note = st.session_state.notes.get(selected_note_id)
            if selected_note is not None:
                st.download_button(
                    "匯出 Markdown",
                    data=note_to_markdown(selected_note),
                    file_name=markdown_filename(selected_note["title"]),
                    mime="text/markdown",
                    use_container_width=True,
                    key=f"export_note_{selected_note_id}",
                )

    with st.expander("模型與推理", expanded=True):
        st.selectbox(
            "模型",
            MODEL_OPTIONS,
            index=MODEL_OPTIONS.index(selected_model),
            key="model_choice",
            help="切換後只影響之後的新問答。",
        )
        if MODEL not in MODEL_CAPS:
            st.caption(
                f"注意：環境變數 DEEPSEEK_MODEL=`{MODEL}` 不在支援清單，"
                f"已改用 `{MODEL_OPTIONS[0]}`。"
            )
        st.caption(
            "能力："
            f"思考 {'支援' if caps['thinking'] else '不支援'}｜"
            f"圖片 {'支援' if caps['vision'] else '不支援'}｜"
            f"聯網 {'支援' if caps['native_search'] else '不支援'}｜"
            f"PDF {'支援' if caps['files_api'] else '不支援'}"
        )
        if not caps["vision"]:
            st.caption(f"注意：`{selected_model}` 不支援圖片輸入。")

# 刪除請求（由側欄發出）統一在這裡處理
if truncate_from_idx is not None:
    snapshots = delete_turns(chat, truncate_from_idx)
    if snapshots:
        st.session_state.undo_truncate = {
            "chat_id": cid,
            "turns": snapshots,
        }
    chat.pop("last_usage", None)
    st.rerun()

# ---------------- 主畫面 ----------------
st.subheader(f"DeepSeek Prompt Studio — {chat['name']}")
view_trashed_turn_ids = st.session_state.get("view_trashed_turn_ids") or []
if view_trashed_turn_ids:
    viewed_trashed_turns = [
        st.session_state.trashed_turns[turn_id]
        for turn_id in view_trashed_turn_ids
        if turn_id in st.session_state.trashed_turns
    ]
    if viewed_trashed_turns:
        show_trashed_turns_dialog(viewed_trashed_turns)
    else:
        st.session_state.view_trashed_turn_ids = None
current_template_name = next(
    (
        template_name
        for template_name, template_prompt in st.session_state.prompt_templates.items()
        if template_prompt == chat["system_prompt"]
    ),
    "自訂",
)
with st.expander(f"System Prompt — {current_template_name}", expanded=False):
    st.caption(f"模板：{current_template_name}")
    st.markdown(chat["system_prompt"] or "（空白）")

if not chat["turns"]:
    st.caption("尚無問答，直接在下方輸入第一個問題即可。")

for idx, turn in enumerate(chat["turns"], 1):
    tid = turn["id"]
    if idx > 1:
        st.divider()
    editing = tid in st.session_state.editing_turns
    _, delete_col = st.columns([12, 2])
    with delete_col:
        if st.button(
            "刪除",
            key=f"main_{cid}_{tid}_truncate",
            help="刪除此則及之後",
            use_container_width=True,
        ):
            snapshots = delete_turns(chat, idx - 1)
            if snapshots:
                st.session_state.undo_truncate = {
                    "chat_id": cid,
                    "turns": snapshots,
                }
            chat.pop("last_usage", None)
            st.rerun()
    with st.chat_message("user"):
        if editing:
            turn["user"] = st.text_area(
                "問題",
                value=turn["user"],
                key=f"{cid}_{tid}_u_txt",
                placeholder="問題",
                height=auto_height(turn["user"]),
                label_visibility="collapsed",
            )
        else:
            st.markdown(turn["user"] or "（空白問題）")
        turn_images = turn.get("images") or []
        if turn_images:
            image_cols = st.columns(len(turn_images))
            for image_col, image in zip(image_cols, turn_images, strict=False):
                with image_col:
                    st.image(image_data_url(image), width=140)

    assistant_col, note_col = st.columns([12, 2])
    with assistant_col:
        with st.chat_message("assistant"):
            if turn.get("reasoning"):
                with st.expander(
                    f"思考過程（{turn.get('reasoning_seconds', 0.0):.1f} 秒）",
                    expanded=False,
                ):
                    st.markdown(turn["reasoning"])
            if editing:
                turn["assistant"] = st.text_area(
                    "回答",
                    value=turn["assistant"],
                    key=f"{cid}_{tid}_a_txt",
                    placeholder="回答",
                    height=auto_height(turn["assistant"]),
                    label_visibility="collapsed",
                )
            else:
                st.markdown(turn["assistant"] or "（空白回答）")
    with note_col:
        with st.popover("筆記", help="存為筆記"):
            existing_note_tags = [
                tag.strip()
                for _note in st.session_state.notes.values()
                for tag in _note.get("tags", "").split(",")
                if tag.strip()
            ]
            note_tag_options = list(
                dict.fromkeys([*NOTE_TAG_OPTIONS, *existing_note_tags])
            )
            with st.form(f"note_form_{cid}_{tid}"):
                note_title = st.text_input(
                    "標題",
                    key=f"note_title_{cid}_{tid}",
                    placeholder="輸入筆記標題（留空則自動擷取）",
                )
                note_tag = st.selectbox(
                    "標籤",
                    note_tag_options,
                    index=0,
                    key=f"note_tag_{cid}_{tid}",
                )
                note_content = st.text_area(
                    "筆記內容（可手動修改）",
                    value=turn["assistant"],
                    height=200,
                    key=f"note_content_{cid}_{tid}",
                )
                note_submitted = st.form_submit_button("確認儲存")
            if note_submitted:
                if not note_content.strip():
                    st.error("筆記內容不能空白。")
                else:
                    save_note(
                        title=note_title,
                        content=note_content,
                        chat_id=cid,
                        turn_id=tid,
                        tags=note_tag,
                    )
                    st.session_state.note_flash = "筆記已儲存。"
                    st.rerun()

persist_turn_edits(chat)

undo_state = st.session_state.get("undo_truncate")
if undo_state and undo_state.get("chat_id") == cid and undo_state.get("turns"):
    undo_info_col, undo_action_col = st.columns(
        [6, 2], vertical_alignment="center"
    )
    with undo_info_col:
        st.info(
            f"已刪除 {len(undo_state['turns'])} 則問答，"
            "提交新問題前可復原。"
        )
    with undo_action_col:
        if st.button(
            "復原",
            key=f"undo_truncate_{cid}",
            use_container_width=True,
        ):
            restore_turns(chat, undo_state["turns"])
            st.session_state.undo_truncate = None
            st.rerun()

# ---------------- 底部輸入與串流回覆 ----------------
control_cols = st.columns([1.2, 1, 1], vertical_alignment="bottom")
with control_cols[0]:
    use_thinking = st.toggle(
        "深度思考",
        value=False,
        key="use_thinking",
        disabled=not caps["thinking"],
        help=(
            "開啟後會先輸出思考過程，再給正式回答。"
            if caps["thinking"]
            else f"`{selected_model}` 不支援思考模式。"
        ),
    )
with control_cols[1]:
    detailed_reply = st.toggle(
        "詳細回答",
        value=False,
        key="detailed_reply",
        help="關閉為簡潔風格，開啟為詳細風格。",
    )
with control_cols[2]:
    include_emoji = st.toggle(
        "包含 Emoji",
        value=False,
        key="include_emoji",
        help="關閉表示不使用 emoji。",
    )

notice_container = st.container()
with notice_container:
    for message in st.session_state.pop("img_errors", []):
        st.error(message)
chat_container = st.container()

chat_result = st.chat_input(
    "輸入新問題...",
    accept_file="multiple" if caps["vision"] else False,
    file_type=IMAGE_EXTENSIONS,
    max_upload_size=10,
)
new_question = (
    getattr(chat_result, "text", chat_result)
    if chat_result is not None
    else None
)
submitted_files = getattr(chat_result, "files", []) if chat_result is not None else []

if new_question:
    images_for_request: list[dict[str, Any]] = []
    if caps["vision"] and submitted_files:
        uploaded_files = [(f.name, f.getvalue()) for f in submitted_files]
        images_for_request, image_errors, _ = add_image_attachments(
            uploaded_files,
            [],
            set(),
        )
        if image_errors:
            st.session_state.img_errors = image_errors
    elif submitted_files and not caps["vision"]:
        chat_container.warning(
            f"`{selected_model}` 不支援圖片，本次已忽略 {len(submitted_files)} 張圖。"
        )
    reply_style = "詳細" if detailed_reply else "簡潔"
    emoji_text = "使用 emoji" if include_emoji else "不使用 emoji"
    style_suffix = f"\n\n[回覆風格：{reply_style}；{emoji_text}]"
    styled_question = new_question + style_suffix
    messages = build_messages(
        chat, new_question=styled_question, new_images=images_for_request
    )
    thinking_enabled = use_thinking and caps["thinking"]

    with chat_container.chat_message("user"):
        st.write(new_question)
        for image in images_for_request:
            st.image(image_data_url(image), width=180)

    reasoning_text = ""
    answer_text = ""
    reasoning_seconds = 0.0
    error_message: str | None = None
    usage_obj: Any = None

    with chat_container.chat_message("assistant"):
        # 思考區塊先建立，確保它永遠在正式回答上方。
        reasoning_slot = st.empty()
        status = None
        reasoning_ph = None
        if thinking_enabled:
            status = reasoning_slot.status("思考中…", expanded=False)
            reasoning_ph = status.empty()
        answer_ph = st.empty()

        first_reasoning_at: float | None = None
        last_reasoning_at: float | None = None
        started_at = time.perf_counter()

        create_kwargs: dict[str, Any] = {
            "model": selected_model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "extra_body": {
                "thinking": {"type": "enabled" if thinking_enabled else "disabled"}
            },
        }
        if thinking_enabled:
            create_kwargs["reasoning_effort"] = "high"

        try:
            stream = client.chat.completions.create(**create_kwargs)
            for chunk in stream:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is None:
                    chunk_usage = (getattr(chunk, "model_extra", None) or {}).get(
                        "usage"
                    )
                if chunk_usage is not None:
                    usage_obj = chunk_usage
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                reasoning_piece = delta_text(delta, "reasoning_content")
                if reasoning_piece and reasoning_ph is not None:
                    now = time.perf_counter()
                    if first_reasoning_at is None:
                        first_reasoning_at = now
                    last_reasoning_at = now
                    reasoning_text += reasoning_piece
                    reasoning_ph.markdown(reasoning_text)

                content_piece = delta.content or ""
                if content_piece:
                    answer_text += content_piece
                    answer_ph.markdown(answer_text)

            if not answer_text:
                error_message = "模型沒有回傳任何內容。"
        except Exception as exc:  # 顯示錯誤即可，不要讓整頁掛掉
            error_message = str(exc)
        finally:
            if status is not None:
                if reasoning_text:
                    end_at = last_reasoning_at or time.perf_counter()
                    start_reasoning = first_reasoning_at or started_at
                    reasoning_seconds = max(0.0, end_at - start_reasoning)
                    status.update(
                        label=f"已思考（{reasoning_seconds:.1f} 秒）",
                        state="complete",
                    )
                else:
                    reasoning_slot.empty()

        if error_message:
            chat_container.error(f"呼叫模型失敗：{error_message}")

    if error_message is None:
        if usage_obj is not None:
            chat["last_usage"] = {
                "prompt_cache_hit_tokens": usage_int(
                    usage_obj, "prompt_cache_hit_tokens"
                ),
                "prompt_cache_miss_tokens": usage_int(
                    usage_obj, "prompt_cache_miss_tokens"
                ),
                "total_tokens": usage_int(usage_obj, "total_tokens"),
            }
        new_turn = make_turn(
            user=new_question,
            request_user=styled_question,
            assistant=answer_text,
            reasoning=reasoning_text,
            reasoning_seconds=reasoning_seconds,
            thinking=thinking_enabled,
            model=selected_model,
            images=images_for_request,
        )
        add_turn(cid, new_turn)
        chat["turns"].append(new_turn)
        st.session_state.undo_truncate = None
        st.rerun()