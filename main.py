import base64
import hashlib
import math
import os
import re
import time
import unicodedata
import uuid
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="DeepSeek Prompt Studio", layout="wide")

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
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
REQUEST_TIMEOUT = 120.0
MAX_RETRIES = 1
DEFAULT_SYSTEM_PROMPT = "你是一個精準、直接、不廢話的技術協作夥伴。"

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

UPLOAD_DIR = Path("uploads")
MAX_IMAGES = 4
MAX_IMAGE_BYTES = 10 * 1024 * 1024
IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "webp", "gif"]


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


api_key = os.environ.get("DEEPSEEK_API_KEY")
if not api_key:
    st.error("找不到 DEEPSEEK_API_KEY，請確認專案根目錄是否有 .env 檔案且內容正確。")
    st.stop()

client = get_client(api_key)


def make_turn(
    user: str,
    assistant: str,
    include_q: bool,
    include_a: bool,
    reasoning: str = "",
    reasoning_seconds: float = 0.0,
    thinking: bool = False,
    model: str | None = None,
    images: list[dict[str, Any]] | None = None,
) -> dict:
    return {
        "id": uuid.uuid4().hex[:8],
        "user": user,
        "assistant": assistant,
        "include_q": include_q,
        "include_a": include_a,
        "reasoning": reasoning,
        "reasoning_seconds": reasoning_seconds,
        "thinking": thinking,
        "model": model,
        "images": images or [],
    }


def create_chat(name: str | None = None) -> str:
    chat_id = uuid.uuid4().hex[:8]
    st.session_state.chats[chat_id] = {
        "name": name or f"對話 {len(st.session_state.chats) + 1}",
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "turns": [],
        "default_include_q": True,
        "default_include_a": True,
    }
    st.session_state.current_chat_id = chat_id
    return chat_id


def rename_chat(chat_id: str) -> None:
    st.session_state.chats[chat_id]["name"] = st.session_state[f"name_{chat_id}"]


def build_messages(
    chat_obj: dict,
    new_question: str | None = None,
    new_images: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    # 系統提示建立後不再修改，維持穩定前綴以利 Prompt Cache 命中。
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": chat_obj["system_prompt"]}
    ]
    past_only_questions: list[str] = []

    for turn in chat_obj["turns"]:
        # 舊圖片不進入歷史訊息，只保留文字問答。
        if turn["include_q"] and turn["include_a"]:
            messages.append({"role": "user", "content": turn["user"]})
            messages.append({"role": "assistant", "content": turn["assistant"]})
        elif turn["include_q"] and not turn["include_a"]:
            past_only_questions.append(f"- {turn['user']}")

    if past_only_questions:
        messages.insert(
            1,
            {
                "role": "user",
                "content": "[Earlier questions without answers]\n"
                + "\n".join(past_only_questions),
            },
        )

    if new_question is not None:
        if new_images:
            content: list[dict[str, Any]] = [{"type": "text", "text": new_question}]
            for image in new_images:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{image['mime']};base64,{image['b64']}"
                        },
                    }
                )
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": new_question})

    return messages


def turn_flags(turn: dict) -> str:
    return (
        f"問題 {'✅' if turn['include_q'] else '❌'}｜"
        f"答案 {'✅' if turn['include_a'] else '❌'}"
    )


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


if "chats" not in st.session_state:
    st.session_state.chats = {}

if (
    "current_chat_id" not in st.session_state
    or st.session_state.current_chat_id not in st.session_state.chats
):
    create_chat()

cid = st.session_state.current_chat_id
chat = st.session_state.chats[cid]

chat.setdefault("default_include_q", True)
chat.setdefault("default_include_a", True)

if "pending_images" not in st.session_state:
    st.session_state.pending_images = []
if "img_rejected" not in st.session_state:
    st.session_state.img_rejected = set()
if "img_ignored" not in st.session_state:
    st.session_state.img_ignored = set()
if "uploader_seq" not in st.session_state:
    st.session_state.uploader_seq = 0

truncate_from_idx: int | None = None

# ---------------- 左側控制欄 ----------------
with st.sidebar:
    st.header("🤖 模型與推理")

    if "model_choice" not in st.session_state:
        st.session_state.model_choice = resolve_default_model()
    selected_model = (
        st.selectbox(
            "模型",
            MODEL_OPTIONS,
            key="model_choice",
            help="切換後只影響之後的新問答。",
        )
        or MODEL_OPTIONS[0]
    )
    if MODEL not in MODEL_CAPS:
        st.caption(
            f"⚠️ 環境變數 DEEPSEEK_MODEL=`{MODEL}` 不在支援清單，"
            f"已改用 `{MODEL_OPTIONS[0]}`。"
        )

    caps = MODEL_CAPS[selected_model]

    st.caption(
        "能力："
        f"思考 {'✅' if caps['thinking'] else '❌'}｜"
        f"圖片 {'✅' if caps['vision'] else '❌'}｜"
        f"聯網 {'✅' if caps['native_search'] else '❌'}｜"
        f"PDF {'✅' if caps['files_api'] else '❌'}"
    )
    if not caps["vision"]:
        st.caption(f"⚠️ `{selected_model}` 不支援圖片輸入。")

    use_thinking = st.toggle(
        "🧠 深度思考",
        value=False,
        key="use_thinking",
        disabled=not caps["thinking"],
        help=(
            "開啟後會先輸出思考過程，再給正式回答。"
            if caps["thinking"]
            else f"`{selected_model}` 不支援思考模式。"
        ),
    )

    st.divider()
    st.header("💬 對話列表")

    if st.button("➕ 新增對話", use_container_width=True, type="primary"):
        create_chat()
        st.rerun()

    for _cid, _chat in list(st.session_state.chats.items()):
        active = _cid == cid
        label = f"{'🟢' if active else '⚪'} {_chat['name']}（{len(_chat['turns'])} 則）"
        if st.button(
            label,
            key=f"sel_{_cid}",
            use_container_width=True,
            type="primary" if active else "secondary",
        ):
            st.session_state.current_chat_id = _cid
            st.rerun()

    with st.expander("🛠️ 重新命名 / 刪除當前對話"):
        st.text_input(
            "對話名稱",
            value=chat["name"],
            key=f"name_{cid}",
            on_change=rename_chat,
            args=(cid,),
        )
        if st.button("🗑️ 刪除此對話", use_container_width=True):
            st.session_state.chats.pop(cid, None)
            if not st.session_state.chats:
                create_chat()
            else:
                st.session_state.current_chat_id = next(iter(st.session_state.chats))
            st.rerun()

    st.divider()
    st.subheader("⚙️ Prompt 與上下文")

    chat["system_prompt"] = st.text_area(
        "System Prompt（隨時可改）",
        value=chat["system_prompt"],
        height=160,
        key=f"sys_{cid}",
    )
    st.caption(
        "⚠️ 修改 System Prompt 或每則問答的帶入開關會改變訊息前綴，"
        "使 Prompt Cache 失效。"
    )

    col1, col2 = st.columns(2)
    if col1.button("全部只留問題", use_container_width=True):
        chat["default_include_q"] = True
        chat["default_include_a"] = False
        for t in chat["turns"]:
            t["include_q"] = True
            t["include_a"] = False
            st.session_state[f"{cid}_{t['id']}_q"] = True
            st.session_state[f"{cid}_{t['id']}_a"] = False
        st.rerun()

    if col2.button("全部恢復問答", use_container_width=True):
        chat["default_include_q"] = True
        chat["default_include_a"] = True
        for t in chat["turns"]:
            t["include_q"] = True
            t["include_a"] = True
            st.session_state[f"{cid}_{t['id']}_q"] = True
            st.session_state[f"{cid}_{t['id']}_a"] = True
        st.rerun()

    if st.button("全部不保留", use_container_width=True):
        chat["default_include_q"] = False
        chat["default_include_a"] = False
        for t in chat["turns"]:
            t["include_q"] = False
            t["include_a"] = False
            st.session_state[f"{cid}_{t['id']}_q"] = False
            st.session_state[f"{cid}_{t['id']}_a"] = False
        st.rerun()

    st.caption(
        "之後的新問答預設保留：問題 "
        f"**{'✅' if chat['default_include_q'] else '❌'}**｜答案 "
        f"**{'✅' if chat['default_include_a'] else '❌'}**"
    )

    if st.button("🧹 清空當前對話紀錄", use_container_width=True):
        chat["turns"].clear()
        chat.pop("last_usage", None)
        st.rerun()

    # ---------- 每則問答的帶入開關（從正面移過來） ----------
    st.divider()
    st.subheader("🎛️ 每則問答帶入設定")

    if not chat["turns"]:
        st.caption("目前沒有問答紀錄。")
    else:
        with st.expander("展開／收起逐則設定", expanded=True):
            for idx, turn in enumerate(chat["turns"], 1):
                tid = turn["id"]
                preview_lines = turn["user"].strip().splitlines() or ["（空白問題）"]
                preview = preview_lines[0][:28]
                st.caption(f"第 {idx} 則：{preview}")

                cq, ca = st.columns(2)
                turn["include_q"] = cq.checkbox(
                    "問題",
                    value=turn["include_q"],
                    key=f"{cid}_{tid}_q",
                    help="下一輪是否帶入這一則的問題",
                )
                turn["include_a"] = ca.checkbox(
                    "答案",
                    value=turn["include_a"],
                    key=f"{cid}_{tid}_a",
                    help="下一輪是否帶入這一則的回答",
                )
                if st.button(
                    "刪除此則及之後",
                    key=f"{cid}_{tid}_truncate",
                    use_container_width=True,
                    help="保留此則之前的問答，刪除此則與之後所有問答",
                ):
                    truncate_from_idx = idx - 1

    st.divider()
    st.subheader("📊 上下文統計")
    active_q = sum(1 for t in chat["turns"] if t["include_q"])
    active_a = sum(1 for t in chat["turns"] if t["include_a"])
    preview_msgs = build_messages(chat)
    total_chars = sum(len(m["content"]) for m in preview_msgs)
    st.write(f"帶入舊問題：**{active_q}** 則｜帶入舊答案：**{active_a}** 則")
    st.caption(f"預估送出字元數：約 {total_chars} 字｜模型：`{selected_model}`")
    last_usage = chat.get("last_usage")
    if last_usage:
        hit = last_usage.get("prompt_cache_hit_tokens")
        miss = last_usage.get("prompt_cache_miss_tokens")
        total = last_usage.get("total_tokens")
        st.caption(
            "上次回應 usage："
            f"prompt_cache_hit_tokens={hit if hit is not None else '—'}｜"
            f"prompt_cache_miss_tokens={miss if miss is not None else '—'}｜"
            f"total_tokens={total if total is not None else '—'}"
        )

# 刪除請求（由側欄發出）統一在這裡處理
if truncate_from_idx is not None:
    chat["turns"] = chat["turns"][:truncate_from_idx]
    chat.pop("last_usage", None)
    st.rerun()

# ---------------- 主畫面 ----------------
st.title(f"DeepSeek Prompt Studio — {chat['name']}")

if not chat["turns"]:
    st.caption("尚無問答，直接在下方輸入第一個問題即可。")

for idx, turn in enumerate(chat["turns"], 1):
    tid = turn["id"]
    if idx > 1:
        st.divider()
    st.caption(f"第 {idx} 則　·　下輪帶入：{turn_flags(turn)}")
    turn["user"] = st.text_area(
        "問題",
        value=turn["user"],
        key=f"{cid}_{tid}_u_txt",
        placeholder="問題",
        height=auto_height(turn["user"]),
        label_visibility="collapsed",
    )
    turn_images = turn.get("images") or []
    if turn_images:
        image_cols = st.columns(len(turn_images))
        for image_col, image in zip(image_cols, turn_images, strict=False):
            with image_col:
                st.image(image_data_url(image), width=140)
    turn["assistant"] = st.text_area(
        "回答",
        value=turn["assistant"],
        key=f"{cid}_{tid}_a_txt",
        placeholder="回答",
        height=auto_height(turn["assistant"]),
        label_visibility="collapsed",
    )
    if turn.get("reasoning"):
        with st.expander(
            f"🧠 思考過程（{turn.get('reasoning_seconds', 0.0):.1f} 秒）",
            expanded=False,
        ):
            st.markdown(turn["reasoning"])

# ---------------- 圖片附件 ----------------
pending_images: list[dict[str, Any]] = st.session_state.pending_images

uploaded_images = st.file_uploader(
    f"附加圖片（最多 {MAX_IMAGES} 張，每張 ≤ 10 MiB）",
    type=IMAGE_EXTENSIONS,
    accept_multiple_files=True,
    disabled=not caps["vision"],
    key=f"img_uploader_{st.session_state.uploader_seq}",
    help=(
        "支援拖拽或選檔；格式 jpg / png / webp / gif。"
        if caps["vision"]
        else f"`{selected_model}` 不支援圖片輸入。"
    ),
)

if caps["vision"]:
    uploaded_files = [
        (f.name, f.getvalue()) for f in (uploaded_images or [])
    ]
    # 上傳器是目前檔案清單的唯一真相：使用者按上傳區的 X 移除時，這裡同步清掉。
    current_shas = {
        hashlib.sha256(data).hexdigest() for _, data in uploaded_files
    }
    pending_images = [
        item for item in pending_images if item["sha"] in current_shas
    ]
    rejected_now = {
        sha for sha in st.session_state.img_rejected if sha in current_shas
    }
    ignored_now = {
        sha for sha in st.session_state.img_ignored if sha in current_shas
    }

    pending_images, image_errors, rejected_all = add_image_attachments(
        uploaded_files,
        pending_images,
        rejected_now | ignored_now,
    )
    st.session_state.pending_images = pending_images
    st.session_state.img_rejected = rejected_all - ignored_now
    st.session_state.img_ignored = ignored_now

    for message in image_errors:
        st.error(message)

if pending_images:
    if not caps["vision"]:
        st.warning(
            f"`{selected_model}` 不支援圖片，送出時會忽略這 {len(pending_images)} 張圖。"
        )
    else:
        st.caption("要移除圖片，請按縮圖下方的「✕ 移除」。")

    image_cols = st.columns(len(pending_images))
    for image_col, image in zip(image_cols, pending_images, strict=False):
        with image_col:
            st.image(image_data_url(image), width=140)
            st.caption(image["name"])
            if st.button(
                "✕ 移除",
                key=f"rm_img_{image['sha']}",
                use_container_width=True,
            ):
                remaining = [
                    item for item in pending_images if item["sha"] != image["sha"]
                ]
                st.session_state.pending_images = remaining
                st.session_state.img_ignored = set(st.session_state.img_ignored) | {
                    image["sha"]
                }
                if not remaining:
                    st.session_state.img_rejected = set()
                    st.session_state.img_ignored = set()
                    st.session_state.uploader_seq += 1
                st.rerun()

# ---------------- 底部輸入與串流回覆 ----------------
new_question = st.chat_input("輸入新問題...")

if new_question:
    images_for_request = pending_images if caps["vision"] else []
    messages = build_messages(
        chat, new_question=new_question, new_images=images_for_request
    )
    thinking_enabled = use_thinking and caps["thinking"]

    if pending_images and not caps["vision"]:
        st.warning(
            f"`{selected_model}` 不支援圖片，本次已忽略 {len(pending_images)} 張圖。"
        )

    with st.chat_message("user"):
        st.write(new_question)
        for image in images_for_request:
            st.image(image_data_url(image), width=180)

    reasoning_text = ""
    answer_text = ""
    reasoning_seconds = 0.0
    error_message: str | None = None
    usage_obj: Any = None

    with st.chat_message("assistant"):
        # 思考區塊先建立，確保它永遠在正式回答上方。
        reasoning_slot = st.empty()
        status = None
        reasoning_ph = None
        if thinking_enabled:
            status = reasoning_slot.status("🧠 思考中…", expanded=False)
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
                        label=f"🧠 已思考（{reasoning_seconds:.1f} 秒）",
                        state="complete",
                    )
                else:
                    reasoning_slot.empty()

        if error_message:
            st.error(f"呼叫模型失敗：{error_message}")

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
        chat["turns"].append(
            make_turn(
                user=new_question,
                assistant=answer_text,
                include_q=chat["default_include_q"],
                include_a=chat["default_include_a"],
                reasoning=reasoning_text,
                reasoning_seconds=reasoning_seconds,
                thinking=thinking_enabled,
                model=selected_model,
                images=images_for_request,
            )
        )
        # 送出後清空待附加圖片，並換一個上傳器 key 讓元件重置。
        st.session_state.pending_images = []
        st.session_state.img_rejected = set()
        st.session_state.img_ignored = set()
        st.session_state.uploader_seq += 1
        st.rerun()