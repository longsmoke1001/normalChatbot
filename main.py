import hashlib
import hmac
import html
import math
import random
import time
import unicodedata
from datetime import datetime, timezone
from typing import Any

import streamlit as st

from db import as_utc, get_secret
from services import (
    CHAT_INACTIVE_DAYS,
    IMAGE_EXTENSIONS,
    MODEL,
    MODEL_CAPS,
    MODEL_OPTIONS,
    NOTE_TAG_OPTIONS,
    PROMPT_MEMORY_CATEGORIES,
    SYSTEM_PROMPT_TEMPLATES,
    add_image_attachments,
    build_messages,
    collect_discarded_turns,
    context_turns,
    delete_chat,
    delete_turns,
    delta_text,
    extract_usage,
    format_note_time,
    get_client,
    image_data_url,
    is_default_chat_name,
    load_chats,
    load_note,
    load_notes,
    load_prompt_templates,
    load_trashed_chats,
    make_message_draft,
    make_turn,
    markdown_filename,
    note_to_markdown,
    persist_chat_fields,
    persist_turn_edits,
    question_chat_title,
    resolve_default_model,
    restore_turns,
    usage_cache_summary,
    usage_snapshot,
)
from services import (
    add_turn as _add_turn_service,
)
from services import (
    auto_trash_inactive_chats as _auto_trash_inactive_chats_service,
)
from services import (
    confirm_refresh_draft as _confirm_refresh_draft_service,
)
from services import (
    create_chat as _create_chat_service,
)
from services import (
    create_refresh_draft as _create_refresh_draft_service,
)
from services import (
    delete_note as _delete_note_service,
)
from services import (
    delete_prompt_template as _delete_prompt_template_service,
)
from services import (
    discard_single_turn as _discard_single_turn_service,
)
from services import (
    mark_chat_used as _mark_chat_used_service,
)
from services import (
    permanently_delete_chat as _permanently_delete_chat_service,
)
from services import (
    permanently_delete_turn as _permanently_delete_turn_service,
)
from services import (
    rename_chat as _rename_chat_service,
)
from services import (
    reply_to_discarded_turn as _reply_to_discarded_turn_service,
)
from services import (
    restore_chat as _restore_chat_service,
)
from services import (
    restore_trashed_turns as _restore_trashed_turns_service,
)
from services import (
    review_note as _review_note_service,
)
from services import (
    save_note as _save_note_service,
)
from services import (
    save_prompt_template as _save_prompt_template_service,
)
from services import (
    update_chat_name as _update_chat_name_service,
)
from services import (
    update_note as _update_note_service,
)

st.set_page_config(page_title="DeepSeek Prompt Studio", layout="wide")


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
        height: 100vh;
        max-height: 100vh;
        overflow: hidden;
        box-sizing: border-box;
        padding: 0.25rem 1.5rem 0.25rem 1.5rem;
    }
    [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {
        height: 100%;
        min-height: 0;
        display: flex;
        flex-direction: column;
        overflow: hidden;
    }
    [data-testid="stMainBlockContainer"]
        > [data-testid="stVerticalBlock"]
        > [data-testid="stLayoutWrapper"] {
        flex: 1 1 auto;
        height: 100%;
        min-height: 0;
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
    .st-key-main_flex {
        flex: 1 1 auto;
        height: 100%;
        min-height: 0;
        display: flex;
        flex-direction: column;
        gap: 0.2rem;
        overflow: hidden;
    }
    .st-key-main_header {
        flex: 0 0 auto;
        z-index: 2;
        gap: 0.2rem;
        padding: 0 0 0.25rem 0;
        background-color: #0e1117;
        border-bottom: 1px solid rgba(128, 128, 128, 0.3);
    }
    .st-key-main_header [data-testid="stHeadingWithActionElements"] {
        margin: 0 !important;
        padding: 0 !important;
    }
    .st-key-main_header h3 {
        margin: 0 !important;
        padding: 0 !important;
        font-size: 1.15rem !important;
        line-height: 1.25 !important;
    }
    .st-key-main_header .stButton button {
        min-height: 1.6rem;
        padding: 0.1rem 0.5rem;
    }
    .st-key-main_header .stButton button p {
        font-size: 0.8rem;
        line-height: 1.15;
    }
    .st-key-main_header [data-testid="stCaptionContainer"] p {
        margin: 0;
        font-size: 0.74rem;
        line-height: 1.25;
    }
    .st-key-main_header [data-testid="stExpander"] summary {
        min-height: 1.5rem;
        padding: 0.15rem 0.45rem;
    }
    .st-key-main_header [data-testid="stExpander"] summary p {
        font-size: 0.8rem;
        line-height: 1.2;
    }
    .st-key-main_header [data-testid="stExpanderDetails"] {
        max-height: 20vh;
        overflow-y: auto;
        padding: 0.35rem 0.5rem 0.4rem 0.5rem;
    }
    .st-key-main_scroll {
        flex: 1 1 auto;
        min-height: 0;
        overflow-y: auto;
        overflow-x: hidden;
        padding-right: 0.35rem;
        scrollbar-gutter: stable;
    }
    .st-key-main_bottom {
        flex: 0 0 auto;
        gap: 0.15rem;
        padding-top: 0;
    }
    .st-key-main_bottom [data-testid="stToggle"] label {
        min-height: 1.5rem;
        gap: 0.35rem;
    }
    .st-key-main_bottom [data-testid="stToggle"] label p {
        font-size: 0.8rem;
        line-height: 1.2;
    }
    .st-key-main_bottom [data-testid="stToggle"] [data-baseweb="checkbox"] {
        transform: scale(0.85);
        transform-origin: left center;
    }
    .st-key-main_flex > [data-testid="stLayoutWrapper"] {
        flex: 0 0 auto;
        min-height: 0;
    }
    .st-key-main_flex
        > [data-testid="stLayoutWrapper"]:has(> .st-key-main_scroll) {
        flex: 1 1 auto;
        min-height: 0;
        display: flex;
        flex-direction: column;
    }
    hr {
        margin: 0.4rem 0 !important;
    }
    .trashed-chat-label {
        opacity: 0.5;
        filter: grayscale(1);
        font-size: 0.875rem;
        line-height: 1.4;
        margin: 0.15rem 0 0.25rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

api_key = get_secret("DEEPSEEK_API_KEY")
if not api_key:
    st.error(
        "找不到 DEEPSEEK_API_KEY，請確認 Streamlit secrets 或專案根目錄的 .env 檔案設定正確。"
    )
    st.stop()

client = get_client(api_key)


def display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def auto_height(text: str, min_lines: int = 2, line_width: int = 80) -> int:
    """依文字長度估一個夠用的高度，避免空白一大塊。"""
    lines = 0
    for raw in text.split("\n") or [""]:
        lines += max(1, math.ceil(display_width(raw) / line_width))
    lines = max(min_lines, lines)
    return max(68, lines * 26 + 16)


def create_chat(
    name: str | None = None, system_prompt: str | None = None
) -> str:
    chat_name = name or f"對話 {len(st.session_state.chats) + 1}"
    prompt = "" if system_prompt is None else system_prompt
    chat_obj = _create_chat_service(chat_name, prompt)
    st.session_state.chats[chat_obj["id"]] = chat_obj
    st.session_state.current_chat_id = chat_obj["id"]
    return chat_obj["id"]


def rename_chat(chat_id: str) -> None:
    name = st.session_state[f"name_{chat_id}"]
    used_at = _rename_chat_service(chat_id, name)
    st.session_state.chats[chat_id]["name"] = name
    st.session_state.chats[chat_id]["last_used_at"] = used_at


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
    restored = _restore_chat_service(chat_id)
    if restored is None:
        return
    st.session_state.trashed_chats.pop(chat_id, None)
    st.session_state.chats[chat_id] = restored
    st.session_state.current_chat_id = chat_id


def permanently_delete_chat(chat_id: str) -> None:
    _permanently_delete_chat_service(chat_id)
    st.session_state.trashed_chats.pop(chat_id, None)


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
        _update_chat_name_service(chat_id, new_name)
        name_key = f"name_{chat_id}"
        if name_key in st.session_state:
            st.session_state[name_key] = new_name


def mark_chat_used(chat_id: str, when: datetime | None = None) -> None:
    used_at = _mark_chat_used_service(chat_id, when)
    chats_state = st.session_state.get("chats")
    if isinstance(chats_state, dict):
        chat_obj = chats_state.get(chat_id)
        if chat_obj is not None:
            chat_obj["last_used_at"] = used_at


def auto_trash_inactive_chats(days: int = CHAT_INACTIVE_DAYS) -> list[str]:
    trashed_ids = _auto_trash_inactive_chats_service(days)
    if not trashed_ids:
        return trashed_ids
    now = datetime.now(timezone.utc)
    chats_state = st.session_state.get("chats")
    trashed_state = st.session_state.get("trashed_chats")
    if isinstance(chats_state, dict):
        for chat_id in trashed_ids:
            chat_obj = chats_state.pop(chat_id, None)
            if chat_obj is not None:
                chat_obj["deleted_at"] = now
                if isinstance(trashed_state, dict):
                    trashed_state[chat_id] = chat_obj
    return trashed_ids


def load_all_discarded_turns() -> dict[str, dict]:
    return collect_discarded_turns(
        st.session_state.get("chats", {}),
        st.session_state.get("trashed_chats", {}),
    )


def message_draft_key(chat_id: str, draft_id: str) -> str:
    return f"message_draft_{chat_id}_{draft_id}"


def get_message_draft(chat_id: str) -> dict | None:
    return st.session_state.get("message_drafts", {}).get(chat_id)


def sync_message_draft(chat_id: str, draft_id: str) -> None:
    draft = get_message_draft(chat_id)
    if draft is None or draft["id"] != draft_id:
        return
    draft["text"] = st.session_state.get(
        message_draft_key(chat_id, draft_id), draft["text"]
    )


def start_edit_message(chat_obj: dict, turn: dict) -> None:
    """移除此則及之後的問答，並把原訊息放回輸入區當作可修改的草稿。"""
    snapshots = delete_turns(chat_obj, turn["id"])
    if not snapshots:
        return
    chat_id = chat_obj["id"]
    st.session_state.undo_truncate = {
        "chat_id": chat_id,
        "turns": snapshots,
        "from_edit": True,
    }
    st.session_state.message_drafts[chat_id] = make_message_draft(turn)
    chat_obj.pop("last_usage", None)


def cancel_edit_message(chat_obj: dict) -> None:
    chat_id = chat_obj["id"]
    st.session_state.get("message_drafts", {}).pop(chat_id, None)
    undo_state = st.session_state.get("undo_truncate")
    if (
        undo_state
        and undo_state.get("chat_id") == chat_id
        and undo_state.get("from_edit")
        and undo_state.get("turns")
    ):
        restore_turns(chat_obj, undo_state["turns"])
        st.session_state.undo_truncate = None
    chat_obj.pop("last_usage", None)


def get_refresh_draft(chat_id: str) -> dict | None:
    return st.session_state.get("refresh_drafts", {}).get(chat_id)


def cancel_refresh_draft(chat_id: str, draft_id: str) -> None:
    drafts = st.session_state.get("refresh_drafts", {})
    draft = drafts.get(chat_id)
    if draft is not None and draft["id"] == draft_id:
        drafts.pop(chat_id, None)


def create_refresh_draft(chat_obj: dict, model: str) -> dict:
    return _create_refresh_draft_service(
        chat_obj,
        model,
        client=client,
        drafts=st.session_state.refresh_drafts,
    )


def confirm_refresh_draft(
    chat_obj: dict, draft_id: str, new_prompt_text: str
) -> dict:
    result = _confirm_refresh_draft_service(
        chat_obj,
        draft_id,
        new_prompt_text,
        drafts=st.session_state.refresh_drafts,
    )
    chat_id = chat_obj["id"]
    undo_state = st.session_state.get("undo_truncate")
    if undo_state and undo_state.get("chat_id") == chat_id:
        st.session_state.undo_truncate = None
    return result


def save_prompt_template(name: str, system_prompt: str) -> None:
    _save_prompt_template_service(name, system_prompt)
    st.session_state.prompt_templates[name] = system_prompt


def delete_prompt_template(name: str) -> int:
    template_prompt = st.session_state.prompt_templates.get(name)
    _delete_prompt_template_service(name)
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


def add_turn(chat_id: str, turn: dict) -> None:
    _add_turn_service(chat_id, turn)
    used_at = turn.get("created_at") or datetime.now(timezone.utc)
    chat_obj = st.session_state.get("chats", {}).get(chat_id)
    if chat_obj is not None:
        chat_obj["last_used_at"] = used_at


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


def discard_single_turn(chat: dict, turn_id: str) -> bool:
    removed = _discard_single_turn_service(chat, turn_id)
    if removed:
        drop_turn_from_undo(turn_id, chat["id"])
    return removed


def reply_to_discarded_turn(chat: dict, turn_id: str) -> bool:
    restored = _reply_to_discarded_turn_service(chat, turn_id)
    if restored:
        drop_turn_from_undo(turn_id, chat["id"])
    return restored


def restore_trashed_turns(turn_ids: list[str]) -> set[str]:
    all_requested_ids = _restore_trashed_turns_service(turn_ids)
    for chat_obj in st.session_state.get("chats", {}).values():
        changed = False
        for turn in chat_obj["turns"]:
            if turn["id"] not in all_requested_ids:
                continue
            turn["deleted_at"] = None
            turn["compacted_by_summary_id"] = None
            turn["context_at"] = turn.get("created_at")
            turn["recalled_at"] = None
            drop_turn_from_undo(turn["id"], chat_obj["id"])
            changed = True
        if changed:
            chat_obj["turns"].sort(
                key=lambda item: (str(item.get("created_at") or ""), item["id"])
            )
    return all_requested_ids


def restore_trashed_turn(turn_id: str) -> None:
    restore_trashed_turns([turn_id])


def permanently_delete_turn(turn_id: str) -> None:
    chat_id = _permanently_delete_turn_service(turn_id)
    for chats in (
        st.session_state.get("chats", {}),
        st.session_state.get("trashed_chats", {}),
    ):
        for chat_obj in chats.values():
            chat_obj["turns"] = [
                turn for turn in chat_obj["turns"] if turn["id"] != turn_id
            ]
    drop_turn_from_undo(turn_id, chat_id)


def save_note(
    title: str,
    content: str,
    chat_id: str,
    turn_id: str,
    tags: str,
) -> str:
    note_id = _save_note_service(title, content, chat_id, turn_id, tags)
    note = load_note(note_id)
    if note is not None:
        st.session_state.notes[note_id] = note
    return note_id


def review_note(note_id: str) -> None:
    _review_note_service(note_id)
    note = load_note(note_id)
    if note is not None:
        st.session_state.notes[note_id] = note


def update_note(
    note_id: str,
    title: str,
    content: str,
    tags: str,
) -> bool:
    updated = _update_note_service(note_id, title, content, tags)
    if updated:
        note = load_note(note_id)
        if note is not None:
            st.session_state.notes[note_id] = note
    return updated


def delete_note(note_id: str) -> None:
    _delete_note_service(note_id)
    st.session_state.notes.pop(note_id, None)
    if st.session_state.get("random_note_id") == note_id:
        st.session_state.random_note_id = None
    if st.session_state.get("editing_note_id") == note_id:
        st.session_state.editing_note_id = None
    if st.session_state.get("selected_note_id") == note_id:
        st.session_state.selected_note_id = None


def dismiss_refresh_draft_dialog() -> None:
    st.session_state.refresh_dialog_chat_id = None


@st.dialog(
    "檢視新 System Prompt", width="large", on_dismiss=dismiss_refresh_draft_dialog
)
def show_refresh_draft_dialog(chat_id: str, draft: dict) -> None:
    st.caption(
        f"涵蓋 {len(draft['source_turn_ids'])} 則問答｜參考舊的 System Prompt 改寫成更完整、"
        "已去重的新版本，必須包含："
        + "、".join(PROMPT_MEMORY_CATEGORIES)
        + "。確認後問答留在畫面並變灰。"
    )
    st.text_area(
        "舊的 System Prompt（參考用）",
        value=draft["old_system_prompt"] or "（空白）",
        height=auto_height(draft["old_system_prompt"], min_lines=4, line_width=100),
        disabled=True,
        key=f"refresh_old_{draft['id']}",
    )
    new_prompt_value = st.text_area(
        "新的 System Prompt（完整內容，可修改；確認後取代舊的 System Prompt）",
        value=draft["new_system_prompt"],
        height=auto_height(draft["new_system_prompt"], min_lines=14, line_width=100),
        key=f"refresh_prompt_{draft['id']}",
    )
    confirm_col, cancel_col = st.columns(2)
    with confirm_col:
        if st.button(
            "確認並更新 System Prompt",
            key=f"confirm_refresh_{draft['id']}",
            type="primary",
            use_container_width=True,
        ):
            chat_obj = st.session_state.chats.get(chat_id)
            if chat_obj is None:
                st.error("此對話已不存在。")
            else:
                try:
                    result = confirm_refresh_draft(
                        chat_obj, draft["id"], new_prompt_value
                    )
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    st.session_state.refresh_dialog_chat_id = None
                    st.session_state.refresh_flash = (
                        "已用更完整且去重的新 System Prompt 取代舊版本；"
                        f"{result['covered_count']} 則問答已留在畫面上並標為已棄。"
                    )
                    st.rerun()
    with cancel_col:
        if st.button(
            "取消草稿",
            key=f"cancel_refresh_{draft['id']}",
            use_container_width=True,
        ):
            cancel_refresh_draft(chat_id, draft["id"])
            st.session_state.refresh_dialog_chat_id = None
            st.rerun()


if "chats" not in st.session_state:
    st.session_state.chats = load_chats()

if "trashed_chats" not in st.session_state:
    st.session_state.trashed_chats = load_trashed_chats()

auto_trash_inactive_chats()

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

mark_chat_used(cid)
auto_name_chats()

if "editing_turns" not in st.session_state:
    st.session_state.editing_turns = set()

if "refresh_drafts" not in st.session_state:
    st.session_state.refresh_drafts = {}

if "message_drafts" not in st.session_state:
    st.session_state.message_drafts = {}

pending_draft = get_refresh_draft(cid)

truncate_from_turn_id: str | None = None

# ---------------- 頁面切換 ----------------
with st.sidebar:
    active_page = st.radio(
        "頁面",
        ["💬 對話", "📝 筆記"],
        key="active_page",
        horizontal=True,
        label_visibility="collapsed",
    )

# ---------------- 筆記頁面 ----------------
if active_page == "📝 筆記":
    with st.sidebar:
        st.subheader("📝 筆記")
        all_notes = sorted(
            st.session_state.notes.values(),
            key=lambda item: as_utc(item["created_at"]) or datetime.min.replace(
                tzinfo=timezone.utc
            ),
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
            key="random_note_button",
        ):
            st.session_state.selected_note_id = random.choice(
                [note["id"] for note in visible_notes]
            )
            st.session_state.editing_note_id = None
            st.rerun()

        selected_note_id = st.session_state.get("selected_note_id")
        if selected_note_id not in st.session_state.notes:
            selected_note_id = None
            st.session_state.selected_note_id = None
        if st.session_state.get("note_selector") != selected_note_id:
            st.session_state.note_selector = selected_note_id

        if all_notes:
            selector_note_id = st.selectbox(
                "選擇筆記",
                options=[note["id"] for note in all_notes],
                index=None,
                placeholder="選擇一則筆記…",
                format_func=lambda note_id: (
                    st.session_state.notes[note_id]["title"] or "（無標題）"
                ),
                key="note_selector",
            )
            if selector_note_id != selected_note_id:
                selected_note_id = selector_note_id
                st.session_state.selected_note_id = selector_note_id
                st.session_state.editing_note_id = None
            st.caption(f"符合搜尋：{len(visible_notes)} 則／共 {len(all_notes)} 則")
            for note in visible_notes:
                is_selected = note["id"] == selected_note_id
                label = (
                    f"{'目前：' if is_selected else ''}"
                    f"{note['title'] or '（無標題）'}"
                )
                if st.button(
                    label,
                    key=f"select_note_{note['id']}",
                    use_container_width=True,
                    type="primary" if is_selected else "secondary",
                ):
                    st.session_state.selected_note_id = note["id"]
                    st.session_state.editing_note_id = None
                    st.rerun()
        else:
            selected_note_id = None
            st.caption("尚無筆記。")

    selected_note = (
        st.session_state.notes.get(selected_note_id)
        if selected_note_id
        else None
    )
    if (
        selected_note is not None
        and st.session_state.get("editing_note_id") is not None
        and st.session_state.editing_note_id != selected_note_id
    ):
        st.session_state.editing_note_id = None

    notes_flex = st.container(key="main_flex")
    with notes_flex:
        with st.container(key="main_header"):
            if st.session_state.get("note_flash"):
                st.success(st.session_state.pop("note_flash"))
            if st.session_state.get("note_edit_flash"):
                st.success(st.session_state.pop("note_edit_flash"))
            st.subheader("📝 筆記本")

        with st.container(key="main_scroll", border=False):
            if selected_note is None:
                st.caption("請從左側選擇一則筆記。")
            else:
                editing_note = (
                    st.session_state.get("editing_note_id") == selected_note_id
                )
                with st.container(border=True, key="main_note_panel"):
                    note_head_col, note_action_col = st.columns(
                        [5, 1.3], vertical_alignment="center"
                    )
                    with note_head_col:
                        st.subheader(
                            selected_note["title"] or "（無標題）"
                        )
                    with note_action_col:
                        if not editing_note and st.button(
                            "編輯筆記",
                            key=f"edit_note_{selected_note_id}",
                            use_container_width=True,
                        ):
                            st.session_state.editing_note_id = selected_note_id
                            st.rerun()
                    if selected_note["tags"]:
                        st.caption(f"標籤：{selected_note['tags']}")
                    st.caption(
                        f"重溫 {selected_note['review_count']} 次｜"
                        f"上次重溫：{format_note_time(selected_note['last_reviewed_at'])}"
                    )
                    if editing_note:
                        with st.form(f"edit_note_form_{selected_note_id}"):
                            edit_title = st.text_input(
                                "標題",
                                value=selected_note["title"],
                                key=f"edit_note_title_{selected_note_id}",
                            )
                            edit_tags = st.text_input(
                                "標籤（以逗號分隔）",
                                value=selected_note["tags"],
                                key=f"edit_note_tags_{selected_note_id}",
                            )
                            edit_content = st.text_area(
                                "內容",
                                value=selected_note["content"],
                                height=auto_height(
                                    selected_note["content"],
                                    min_lines=6,
                                    line_width=100,
                                ),
                                key=f"edit_note_content_{selected_note_id}",
                            )
                            save_col, cancel_col = st.columns(2)
                            with save_col:
                                note_saved = st.form_submit_button(
                                    "儲存",
                                    type="primary",
                                    use_container_width=True,
                                )
                            with cancel_col:
                                note_cancelled = st.form_submit_button(
                                    "取消",
                                    use_container_width=True,
                                )
                        if note_saved:
                            if not edit_content.strip():
                                st.error("筆記內容不能空白。")
                            elif update_note(
                                selected_note_id,
                                edit_title,
                                edit_content,
                                edit_tags,
                            ):
                                st.session_state.editing_note_id = None
                                st.session_state.note_edit_flash = "筆記已更新。"
                                st.rerun()
                            else:
                                st.error("此筆記已不存在。")
                        if note_cancelled:
                            st.session_state.editing_note_id = None
                            st.rerun()
                    else:
                        st.markdown(selected_note["content"])

                    if not editing_note:
                        st.divider()
                        review_col, export_col, delete_col = st.columns(3)
                        with review_col:
                            if st.button(
                                "已重溫",
                                key=f"review_note_{selected_note_id}",
                                use_container_width=True,
                            ):
                                review_note(selected_note_id)
                                st.rerun()
                        with export_col:
                            st.download_button(
                                "匯出 Markdown",
                                data=note_to_markdown(selected_note),
                                file_name=markdown_filename(
                                    selected_note["title"]
                                ),
                                mime="text/markdown",
                                use_container_width=True,
                                key=f"export_note_{selected_note_id}",
                            )
                        with delete_col:
                            if st.button(
                                "刪除",
                                key=f"delete_note_{selected_note_id}",
                                use_container_width=True,
                            ):
                                delete_note(selected_note_id)
                                st.rerun()
    st.stop()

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
        discarded_turns = load_all_discarded_turns()
        if not trashed_chats and not discarded_turns:
            st.caption("垃圾桶是空的。")
        else:
            if trashed_chats:
                st.caption(f"已刪除對話（{len(trashed_chats)}）")
                for _trash_id, _trash_chat in list(trashed_chats.items()):
                    st.markdown(
                        '<div class="trashed-chat-label">'
                        f"{html.escape(_trash_chat['name'])}"
                        f"（{len(_trash_chat['turns'])} 則）</div>",
                        unsafe_allow_html=True,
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
            if discarded_turns:
                turn_groups: dict[tuple[str, str], list[dict]] = {}
                for _turn in discarded_turns.values():
                    group_key = (
                        _turn.get("chat_id", ""),
                        str(_turn.get("deleted_at") or _turn["id"]),
                    )
                    turn_groups.setdefault(group_key, []).append(_turn)
                st.caption(
                    f"已移至垃圾桶的問答（{len(turn_groups)} 批，共 "
                    f"{len(discarded_turns)} 則；仍保留在各自主畫面）"
                )
                for _group in turn_groups.values():
                    _group_turn = _group[0]
                    _group_ids = [_turn["id"] for _turn in _group]
                    preview = (
                        " ".join(_group_turn["user"].split())[:30]
                        or "（空白問題）"
                    )
                    _first_id = _group_ids[0]
                    st.caption(
                        f"{_group_turn.get('chat_name', '（未知對話）')}"
                        f"｜{len(_group)} 則｜{preview}"
                    )
                    restore_col, purge_col = st.columns(2)
                    with restore_col:
                        if _group_turn["chat_id"] in st.session_state.chats:
                            if st.button(
                                "復原（原時序）",
                                key=f"restore_turn_group_{_first_id}",
                                use_container_width=True,
                                help="放回原本的 prompt 時序；不會改動已更新的 System Prompt。",
                            ):
                                restore_trashed_turns(_group_ids)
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
            # 尚未有任何問答（包含已棄問答）時才允許修改 System Prompt。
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
            st.caption(
                "System Prompt 已鎖定；按「刷新對話」會參考目前版本與對話，"
                "改寫成更完整且已去重的新版本。"
            )
            prompt_digest = hashlib.md5(
                chat["system_prompt"].encode("utf-8"), usedforsecurity=False
            ).hexdigest()[:8]
            st.text_area(
                "System Prompt（已鎖定）",
                value=chat["system_prompt"],
                height=160,
                disabled=True,
                key=f"sys_locked_{cid}_{prompt_digest}",
            )
        persist_chat_fields(chat)

        col1, col2 = st.columns(2)

        # ---------- 上下文中的問答 ----------
        st.divider()
        st.subheader("上下文中的問答")

        if not context_turns(chat):
            st.caption("目前沒有在上下文中的問答。")
        else:
            with st.expander("展開／收起逐則操作", expanded=True):
                for idx, turn in enumerate(context_turns(chat), 1):
                    preview = " ".join(turn["user"].split())[:40] or "（空白問題）"
                    st.caption(f"第 {idx} 則：{preview}")
                    if st.button(
                        "移出此則及之後",
                        key=f"{cid}_{turn['id']}_truncate",
                        use_container_width=True,
                        disabled=pending_draft is not None,
                        help="把它們移出 prompt；問答仍會留在主畫面並變灰。",
                    ):
                        truncate_from_turn_id = turn["id"]

    with st.expander("token用量估算", expanded=False):
        preview_msgs = build_messages(chat)
        total_chars = sum(len(m["content"]) for m in preview_msgs)
        st.write(
            f"對話問答總數：**{len(chat['turns'])}** 則"
            f"（進入 prompt：**{len(context_turns(chat))}** 則）"
        )
        st.caption(f"預估送出字元數：約 {total_chars} 字｜模型：`{selected_model}`")
        last_usage = chat.get("last_usage")
        if last_usage:
            usage_info = usage_cache_summary(last_usage)
            hit = usage_info["hit"]
            miss = usage_info["miss"]
            total = usage_info["total"]
            hit_rate = (
                f"（{usage_info['hit_rate']:.0%}）"
                if usage_info["hit_rate"] is not None
                else "—"
            )
            st.caption(
                "上次回應 usage："
                f"prompt_cache_hit_tokens={hit if hit is not None else '—'}｜"
                f"prompt_cache_miss_tokens={miss if miss is not None else '—'}｜"
                f"total_tokens={total if total is not None else '—'}"
                f"｜cache 命中率={hit_rate}"
            )
            if usage_info["short_prompt"]:
                st.caption(
                    f"提示：上次 prompt 只有約 {usage_info['prompt_total']} tokens；"
                    "DeepSeek prefix cache 在短 prompt 通常不會命中，"
                    "多聊幾輪或使用較長的 system prompt 後再觀察。"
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
if truncate_from_turn_id is not None:
    snapshots = delete_turns(chat, truncate_from_turn_id)
    if snapshots:
        st.session_state.undo_truncate = {
            "chat_id": cid,
            "turns": snapshots,
        }
    chat.pop("last_usage", None)
    st.rerun()

# ---------------- 主畫面 ----------------
if st.session_state.get("refresh_dialog_chat_id") == cid:
    _open_draft = get_refresh_draft(cid)
    if _open_draft is not None:
        show_refresh_draft_dialog(cid, _open_draft)
    else:
        st.session_state.refresh_dialog_chat_id = None

main_flex = st.container(key="main_flex")
with main_flex:
    with st.container(key="main_header"):
        if st.session_state.get("refresh_flash"):
            st.success(st.session_state.pop("refresh_flash"))
        if st.session_state.get("refresh_error"):
            st.error(st.session_state.pop("refresh_error"))
        title_col, action_col = st.columns(
            [4.7, 1.3], vertical_alignment="center"
        )
        with title_col:
            st.subheader(f"DeepSeek Prompt Studio — {chat['name']}")
        with action_col:
            if pending_draft is not None:
                if st.button(
                    "繼續檢視 System Prompt 草稿",
                    key=f"open_refresh_draft_{cid}",
                    use_container_width=True,
                ):
                    st.session_state.refresh_dialog_chat_id = cid
                    st.rerun()
            elif st.button(
                "刷新對話",
                key=f"refresh_chat_{cid}",
                use_container_width=True,
                disabled=not context_turns(chat),
                help=(
                    "參考目前的 System Prompt 和上下文問答，改寫成更完整、已去重並包含"
                    "「用戶偏好、用戶背景資料、用戶目前工作進度、助理關鍵結論」的新版本；"
                    "確認後問答留在畫面並變灰。"
                ),
            ):
                try:
                    with st.spinner("正在生成新 System Prompt 草稿…"):
                        create_refresh_draft(chat, selected_model)
                except Exception as exc:
                    st.session_state.refresh_error = f"整理失敗：{exc}"
                else:
                    st.session_state.refresh_dialog_chat_id = cid
                st.rerun()


        current_template_name = next(
            (
                template_name
                for template_name, template_prompt in st.session_state.prompt_templates.items()
                if template_prompt == chat["system_prompt"]
            ),
            "自訂",
        )
        with st.expander(f"System Prompt — {current_template_name}", expanded=False):
            st.markdown(chat["system_prompt"] or "（空白）")


    with st.container(key="main_scroll", border=False):
        if not context_turns(chat):
            st.caption("尚無在上下文中的問答，直接在下方輸入問題即可。")

        # 已棄問答仍留在原時間位置，但只把聊天泡泡灰階化，不影響操作按鈕。
        discarded_ids = [
            turn["id"] for turn in chat["turns"] if turn.get("deleted_at") is not None
        ]
        if discarded_ids:
            css_rules = "\n".join(
                f'.st-key-turnwrap_{tid} [data-testid="stChatMessage"] '
                "{ opacity: 0.5; filter: grayscale(1); }"
                for tid in discarded_ids
            )
            st.markdown(f"<style>{css_rules}</style>", unsafe_allow_html=True)

        for idx, turn in enumerate(chat["turns"], 1):
            tid = turn["id"]
            discarded = turn.get("deleted_at") is not None
            recalled = turn.get("recalled_at") is not None
            if idx > 1:
                st.divider()
            with st.container():
                editing = tid in st.session_state.editing_turns and not discarded
                action_col, _ = st.columns([4, 8])
                with action_col:
                    if pending_draft is not None:
                        st.caption("System Prompt 更新草稿待確認，暫時鎖定問答操作。")
                    elif discarded:
                        if st.button(
                            "放回上下文",
                            key=f"main_{cid}_{tid}_reply",
                            help="把這則問答放回 prompt 的最新位置；畫面位置不變。",
                            use_container_width=True,
                        ):
                            if reply_to_discarded_turn(chat, tid):
                                chat.pop("last_usage", None)
                            st.rerun()
                    elif recalled:
                        if st.button(
                            "移出上下文",
                            key=f"main_{cid}_{tid}_discard",
                            help="讓這則回覆不再進入 prompt；問答會留在原位並變灰。",
                            use_container_width=True,
                        ):
                            discard_single_turn(chat, tid)
                            chat.pop("last_usage", None)
                            st.rerun()
                    else:
                        edit_col, truncate_col = st.columns(2)
                        with edit_col:
                            if st.button(
                                "編輯訊息",
                                key=f"main_{cid}_{tid}_edit",
                                help=(
                                    "移除此則及之後仍在上下文中的問答，並把這則訊息"
                                    "放回輸入區，讓你修改後重新送出。"
                                ),
                                use_container_width=True,
                            ):
                                start_edit_message(chat, turn)
                                st.rerun()
                        with truncate_col:
                            if st.button(
                                "刪除此則及以後",
                                key=f"main_{cid}_{tid}_truncate",
                                help="刪除此則及之後仍在上下文中的問答；它們會留在畫面並變灰。",
                                use_container_width=True,
                            ):
                                st.session_state.get("message_drafts", {}).pop(cid, None)
                                snapshots = delete_turns(chat, tid)
                                if snapshots:
                                    st.session_state.undo_truncate = {
                                        "chat_id": cid,
                                        "turns": snapshots,
                                    }
                                chat.pop("last_usage", None)
                                st.rerun()
                if discarded:
                    st.caption("已移至垃圾桶・不會進入後續 prompt")
                elif recalled:
                    st.caption("已放回上下文・已排到 prompt 最新位置（畫面仍保留在原位）")
            with st.container(key=f"turnwrap_{tid}"):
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
                        for image_col, image in zip(
                            image_cols, turn_images, strict=False
                        ):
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
        notice_container = st.container()
        with notice_container:
            for message in st.session_state.pop("img_errors", []):
                st.error(message)
        chat_container = st.container()

    with st.container(key="main_bottom"):
        message_draft = get_message_draft(cid)
        undo_state = st.session_state.get("undo_truncate")
        if (
            undo_state
            and undo_state.get("chat_id") == cid
            and undo_state.get("turns")
        ):
            undo_info_col, undo_action_col = st.columns(
                [6, 2], vertical_alignment="center"
            )
            with undo_info_col:
                if message_draft is not None:
                    draft_preview = (
                        " ".join(message_draft["text"].split())[:20]
                        or "（空白問題）"
                    )
                    st.info(
                        f"已移除「{draft_preview}」及之後共 "
                        f"{len(undo_state['turns'])} 則問答，正在編輯訊息；"
                        "送出修改前可復原。"
                    )
                else:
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
                    st.session_state.get("message_drafts", {}).pop(cid, None)
                    st.rerun()

        # ---------------- 底部輸入與串流回覆 ----------------
        control_cols = st.columns([1.15, 1, 6], vertical_alignment="bottom")
        with control_cols[0]:
            use_thinking = st.toggle(
                "深度思考",
                value=False,
                key="use_thinking",
                disabled=not caps["thinking"] or pending_draft is not None,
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

        new_question: str | None = None
        submitted_files = []
        using_message_draft = False

        if message_draft is not None:
            draft_key = message_draft_key(cid, message_draft["id"])
            if draft_key not in st.session_state:
                st.session_state[draft_key] = message_draft["text"]
            draft_locked = pending_draft is not None
            st.caption(
                "編輯訊息：送出修改後會重新產生回覆；"
                "此則及之後的舊問答維持已移至垃圾桶。"
            )
            st.text_area(
                "編輯訊息",
                key=draft_key,
                height=auto_height(message_draft["text"]),
                placeholder="輸入訊息",
                label_visibility="collapsed",
                disabled=draft_locked,
                on_change=sync_message_draft,
                args=(cid, message_draft["id"]),
            )
            if message_draft["images"]:
                st.caption(f"沿用原訊息圖片（{len(message_draft['images'])} 張）")
                draft_image_cols = st.columns(len(message_draft["images"]))
                for draft_image_col, draft_image in zip(
                    draft_image_cols, message_draft["images"], strict=False
                ):
                    with draft_image_col:
                        st.image(image_data_url(draft_image), width=120)
            draft_submit_col, draft_cancel_col = st.columns(2)
            with draft_submit_col:
                draft_submitted = st.button(
                    "送出修改",
                    key=f"submit_message_draft_{cid}_{message_draft['id']}",
                    type="primary",
                    use_container_width=True,
                    disabled=draft_locked,
                )
            with draft_cancel_col:
                draft_cancelled = st.button(
                    "取消編輯",
                    key=f"cancel_message_draft_{cid}_{message_draft['id']}",
                    use_container_width=True,
                    disabled=draft_locked,
                )
            if draft_cancelled:
                cancel_edit_message(chat)
                st.rerun()
            if draft_submitted:
                draft_text = st.session_state.get(
                    draft_key, message_draft["text"]
                )
                if not draft_text.strip():
                    st.error("訊息不能空白。")
                else:
                    new_question = draft_text
                    using_message_draft = True
        else:
            chat_result = st.chat_input(
                "輸入新問題...",
                accept_file="multiple" if caps["vision"] else False,
                file_type=IMAGE_EXTENSIONS,
                max_upload_size=10,
                disabled=pending_draft is not None,
            )
            new_question = (
                getattr(chat_result, "text", chat_result)
                if chat_result is not None
                else None
            )
            submitted_files = (
                getattr(chat_result, "files", [])
                if chat_result is not None
                else []
            )

if new_question:
    images_for_request: list[dict[str, Any]] = []
    if using_message_draft:
        draft_images = (message_draft or {}).get("images") or []
        if draft_images and not caps["vision"]:
            chat_container.warning(
                f"`{selected_model}` 不支援圖片，本次已忽略 "
                f"{len(draft_images)} 張圖。"
            )
        elif caps["vision"]:
            images_for_request = [dict(image) for image in draft_images]
    elif caps["vision"] and submitted_files:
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
    style_suffix = f"\n\n[回覆風格：{reply_style}]"
    styled_question = new_question + style_suffix
    messages = build_messages(
        chat,
        new_question=styled_question,
        new_images=images_for_request,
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
                "thinking": {
                    "type": "enabled" if thinking_enabled else "disabled"
                }
            },
        }
        if thinking_enabled:
            create_kwargs["reasoning_effort"] = "high"

        try:
            stream = client.chat.completions.create(**create_kwargs)
            for chunk in stream:
                chunk_usage = extract_usage(chunk)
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
                    reasoning_seconds = max(
                        0.0, end_at - start_reasoning
                    )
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
            chat["last_usage"] = usage_snapshot(usage_obj)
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
        if using_message_draft:
            st.session_state.get("message_drafts", {}).pop(cid, None)
        st.rerun()
