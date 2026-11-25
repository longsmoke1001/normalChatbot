import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

st.set_page_config(page_title="DeepSeek Prompt Studio", layout="wide")

MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
REQUEST_TIMEOUT = 120.0
MAX_RETRIES = 1
DEFAULT_SYSTEM_PROMPT = "你是一個精準、直接、不廢話的技術協作夥伴。"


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


def make_turn(user: str, assistant: str, include_q: bool, include_a: bool) -> dict:
    return {
        "id": uuid.uuid4().hex[:8],
        "user": user,
        "assistant": assistant,
        "include_q": include_q,
        "include_a": include_a,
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


def build_messages(chat_obj: dict, new_question: str | None = None) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [
        {"role": "system", "content": chat_obj["system_prompt"]}
    ]
    past_only_questions: list[str] = []

    for turn in chat_obj["turns"]:
        if turn["include_q"] and turn["include_a"]:
            messages.append({"role": "user", "content": turn["user"]})
            messages.append({"role": "assistant", "content": turn["assistant"]})
        elif turn["include_q"] and not turn["include_a"]:
            past_only_questions.append(f"- {turn['user']}")

    if past_only_questions:
        messages[0]["content"] += (
            "\n\n[先前已提過的問題背景（略過舊回答）]\n"
            + "\n".join(past_only_questions)
        )

    if new_question is not None:
        messages.append({"role": "user", "content": new_question})

    return messages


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

# ---------------- 左側控制欄 ----------------
with st.sidebar:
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
        st.rerun()

    st.divider()
    st.subheader("📊 上下文統計")
    active_q = sum(1 for t in chat["turns"] if t["include_q"])
    active_a = sum(1 for t in chat["turns"] if t["include_a"])
    preview_msgs = build_messages(chat)
    total_chars = sum(len(m["content"]) for m in preview_msgs)
    st.write(f"帶入舊問題：**{active_q}** 則｜帶入舊答案：**{active_a}** 則")
    st.caption(f"預估送出字元數：約 {total_chars} 字｜模型：`{MODEL}`")

# ---------------- 主畫面 ----------------
st.title(f"DeepSeek Prompt Studio — {chat['name']}")

delete_turn_id = None
for turn in chat["turns"]:
    tid = turn["id"]
    with st.container(border=True):
        c1, c2, c3 = st.columns([3, 3, 1])
        turn["include_q"] = c1.checkbox(
            "下輪帶入此問題",
            value=turn["include_q"],
            key=f"{cid}_{tid}_q",
        )
        turn["include_a"] = c2.checkbox(
            "下輪帶入此答案",
            value=turn["include_a"],
            key=f"{cid}_{tid}_a",
        )
        if c3.button("刪除", key=f"{cid}_{tid}_del"):
            delete_turn_id = tid

        turn["user"] = st.text_area(
            "問題",
            value=turn["user"],
            key=f"{cid}_{tid}_u_txt",
            height=70,
        )
        turn["assistant"] = st.text_area(
            "回答",
            value=turn["assistant"],
            key=f"{cid}_{tid}_a_txt",
            height=110,
        )

if delete_turn_id is not None:
    chat["turns"] = [t for t in chat["turns"] if t["id"] != delete_turn_id]
    st.rerun()

# ---------------- 底部輸入與串流回覆 ----------------
new_question = st.chat_input("輸入新問題...")

if new_question:
    messages = build_messages(chat, new_question=new_question)

    with st.chat_message("user"):
        st.write(new_question)

    with st.chat_message("assistant"):
        stream = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            stream=True,
        )

        def token_generator():
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta

        answer = st.write_stream(token_generator())

    chat["turns"].append(
        make_turn(
            user=new_question,
            assistant=answer or "",
            include_q=chat["default_include_q"],
            include_a=chat["default_include_a"],
        )
    )
    st.rerun()