import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

_TMP_DIR = tempfile.mkdtemp(prefix="prompt_studio_tests_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP_DIR, 'test.db').as_posix()}"
os.environ["DEEPSEEK_API_KEY"] = "test-key"

import services  # noqa: E402
from db import (  # noqa: E402
    Chat,
    ConversationSummary,
    Note,
    PromptTemplate,
    SessionLocal,
    Turn,
)


@pytest.fixture(autouse=True)
def clean_tables():
    with SessionLocal() as session:
        for model in (Turn, ConversationSummary, Note, PromptTemplate, Chat):
            session.query(model).delete()
        session.commit()
    yield


def _make_turn(
    turn_id: str,
    user: str,
    assistant: str,
    *,
    created_at: datetime,
    context_at: datetime | None = None,
    deleted_at: datetime | None = None,
    request_user: str | None = None,
    images: list[dict] | None = None,
) -> dict:
    return {
        "id": turn_id,
        "user": user,
        "request_user": request_user if request_user is not None else user,
        "assistant": assistant,
        "reasoning": "",
        "reasoning_seconds": 0.0,
        "thinking": False,
        "model": None,
        "images": images or [],
        "created_at": created_at,
        "context_at": context_at if context_at is not None else created_at,
        "recalled_at": None,
        "deleted_at": deleted_at,
        "compacted_by_summary_id": None,
    }


def test_context_turns_filters_discarded_and_sorts_by_context_time():
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    chat = {
        "system_prompt": "",
        "turns": [
            _make_turn(
                "b",
                "second question",
                "second answer",
                created_at=base + timedelta(seconds=1),
                context_at=base + timedelta(seconds=2),
            ),
            _make_turn(
                "a",
                "first question",
                "first answer",
                created_at=base + timedelta(seconds=2),
                context_at=base + timedelta(seconds=1),
            ),
            _make_turn(
                "discarded",
                "old question",
                "old answer",
                created_at=base,
                deleted_at=base + timedelta(seconds=3),
            ),
        ],
    }

    ordered = services.context_turns(chat)
    assert [turn["id"] for turn in ordered] == ["a", "b"]


def test_build_messages_uses_system_prompt_context_and_new_question():
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    chat = {
        "system_prompt": "You are helpful.",
        "turns": [
            _make_turn(
                "t1",
                "visible question",
                "visible answer",
                created_at=base,
                request_user="styled request",
            ),
            _make_turn(
                "t2",
                "hidden question",
                "hidden answer",
                created_at=base + timedelta(seconds=1),
                deleted_at=base + timedelta(seconds=2),
            ),
        ],
    }

    messages = services.build_messages(
        chat,
        new_question="new question",
        new_images=[{"mime": "image/png", "b64": "YWJj"}],
    )

    assert messages == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "styled request"},
        {"role": "assistant", "content": "visible answer"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "new question"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,YWJj"},
                },
            ],
        },
    ]
    assert services.build_messages(chat)[-1]["content"] == "visible answer"


def test_build_messages_supports_existing_turn_images():
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    chat = {
        "system_prompt": "",
        "turns": [
            _make_turn(
                "t1",
                "describe",
                "a cat",
                created_at=base,
                images=[{"mime": "image/jpeg", "b64": "ZGF0YQ=="}],
            )
        ],
    }

    messages = services.build_messages(chat)

    assert messages[1]["content"] == [
        {"type": "text", "text": "describe"},
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64,ZGF0YQ=="},
        },
    ]


def test_validate_new_system_prompt():
    with pytest.raises(ValueError, match="不能空白"):
        services.validate_new_system_prompt("   \n ")

    with pytest.raises(ValueError, match="缺少以下分類"):
        services.validate_new_system_prompt("只有 用戶偏好")

    complete = "  " + "\n".join(services.PROMPT_MEMORY_CATEGORIES) + "  "
    assert services.validate_new_system_prompt(complete) == complete.strip()


def test_confirm_refresh_draft_validates_and_applies_prompt():
    created = services.create_chat("整理測試", "舊的 system prompt")
    chat_id = created["id"]
    turn = services.make_turn(user="問題", assistant="回答")
    services.add_turn(chat_id, turn)
    chat_obj = services.load_chats()[chat_id]
    draft = {
        "id": "draft-1",
        "chat_id": chat_id,
        "old_system_prompt": "舊的 system prompt",
        "new_system_prompt": "草稿",
        "source_turn_ids": [turn["id"]],
        "created_at": datetime.now(timezone.utc),
    }

    with pytest.raises(ValueError, match="缺少以下分類"):
        services.confirm_refresh_draft(
            chat_obj, "draft-1", "不完整的 prompt", draft=draft
        )
    assert chat_obj["system_prompt"] == "舊的 system prompt"
    assert len(services.context_turns(chat_obj)) == 1

    valid_prompt = "\n".join(services.PROMPT_MEMORY_CATEGORIES)
    with pytest.raises(ValueError, match="已不存在"):
        services.confirm_refresh_draft(
            chat_obj, "other-draft", valid_prompt, draft=draft
        )

    drafts = {chat_id: draft}
    result = services.confirm_refresh_draft(
        chat_obj, "draft-1", valid_prompt, draft=draft, drafts=drafts
    )

    assert result == {"system_prompt": valid_prompt, "covered_count": 1}
    assert drafts == {}
    assert chat_obj["system_prompt"] == valid_prompt
    assert services.context_turns(chat_obj) == []
    reloaded = services.load_chats()[chat_id]
    assert reloaded["system_prompt"] == valid_prompt
    assert reloaded["turns"][0]["deleted_at"] is not None


def test_usage_and_cache_helpers():
    usage = SimpleNamespace(
        prompt_cache_hit_tokens=20,
        model_extra={
            "prompt_cache_miss_tokens": 80,
            "total_tokens": 130,
        },
    )

    assert services.usage_int(usage, "prompt_cache_hit_tokens") == 20
    assert services.usage_int(usage, "prompt_cache_miss_tokens") == 80
    assert services.usage_int(usage, "missing") is None
    assert services.usage_int(SimpleNamespace(model_extra={"x": "1"}), "x") is None
    assert services.usage_snapshot(usage) == {
        "prompt_cache_hit_tokens": 20,
        "prompt_cache_miss_tokens": 80,
        "total_tokens": 130,
    }

    summary = services.usage_cache_summary(
        {
            "prompt_cache_hit_tokens": 20,
            "prompt_cache_miss_tokens": 80,
            "total_tokens": 130,
        }
    )
    assert summary["prompt_total"] == 100
    assert summary["hit_rate"] == pytest.approx(0.2)
    assert summary["short_prompt"] is False

    short = services.usage_cache_summary(
        {
            "prompt_cache_hit_tokens": 0,
            "prompt_cache_miss_tokens": 100,
            "total_tokens": 120,
        }
    )
    assert short["hit_rate"] == 0
    assert short["short_prompt"] is True

    empty = services.usage_cache_summary(None)
    assert empty["hit_rate"] is None
    assert empty["short_prompt"] is False


def test_delta_text_extract_usage_and_client_cache():
    delta = SimpleNamespace(
        reasoning_content="thinking", model_extra={"answer": "extra"}
    )
    assert services.delta_text(delta, "reasoning_content") == "thinking"
    assert services.delta_text(delta, "answer") == "extra"
    assert services.delta_text(delta, "missing") == ""

    chunk = SimpleNamespace(
        usage=None, model_extra={"usage": {"total_tokens": 12}}
    )
    assert services.extract_usage(chunk) == {"total_tokens": 12}
    assert services.extract_usage(SimpleNamespace(usage="usage")) == "usage"
    assert services.extract_usage(SimpleNamespace()) is None

    first = services.get_client("cache-test-key")
    assert services.get_client("cache-test-key") is first
    assert services.get_client("another-key") is not first


def test_image_attachment_cache_deduplicates_and_saves_once(tmp_path, monkeypatch):
    monkeypatch.setattr(services, "UPLOAD_DIR", tmp_path)
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"fake-png"

    pending, errors, rejected = services.add_image_attachments(
        [("photo.png", png_bytes)], [], set()
    )
    assert errors == []
    assert rejected == set()
    assert len(pending) == 1
    assert pending[0]["mime"] == "image/png"
    assert services.image_data_url(pending[0]).startswith("data:image/png;base64,")

    same_pending, same_errors, same_rejected = services.add_image_attachments(
        [("duplicate.png", png_bytes)], pending, rejected
    )
    assert same_pending is pending
    assert same_errors == []
    assert same_rejected == set()
    assert len(list(tmp_path.glob("*.png"))) == 1
    assert services.detect_image_mime(b"not an image") is None


def test_note_logic_lifecycle_and_markdown():
    note_id = services.save_note(
        title="  ",
        content="first line\nsecond line",
        chat_id="chat-1",
        turn_id="turn-1",
        tags=" 工作, ,技術 ",
    )
    note = services.load_note(note_id)
    assert note is not None
    assert note["title"] == "first line second line"
    assert note["tags"] == "工作,技術"
    assert note["review_count"] == 0
    assert note["last_reviewed_at"] is None

    services.review_note(note_id)
    reviewed = services.load_note(note_id)
    assert reviewed is not None
    assert reviewed["review_count"] == 1
    assert reviewed["last_reviewed_at"] is not None

    assert services.update_note(note_id, " 新標題 ", "新內容", "a, ,b") is True
    updated = services.load_note(note_id)
    assert updated is not None
    assert updated["title"] == "新標題"
    assert updated["content"] == "新內容"
    assert updated["tags"] == "a,b"

    markdown = services.note_to_markdown(updated)
    assert markdown.startswith("# 新標題\n")
    assert "**標籤：** a,b" in markdown
    assert "**重溫次數：** 1" in markdown
    assert "新內容" in markdown
    assert services.format_note_time(None) == "尚未重溫"
    assert services.markdown_filename('a/b:c?') == "a_b_c_.md"
    assert services.markdown_filename("   ") == "note.md"

    services.delete_note(note_id)
    assert services.load_note(note_id) is None
    assert services.update_note(note_id, "x", "y", "z") is False


def test_save_note_uses_fallback_title():
    note_id = services.save_note(
        title="",
        content="   ",
        chat_id="chat-1",
        turn_id="turn-1",
        tags="",
    )
    note = services.load_note(note_id)
    assert note is not None
    assert note["title"] == "（無標題）"


def test_make_message_draft_copies_message_and_images():
    turn = {
        "id": "turn-1",
        "user": "原始問題",
        "request_user": "原始問題\n\n[回覆風格：簡潔]",
        "images": [{"mime": "image/png", "b64": "YWJj"}],
    }

    draft = services.make_message_draft(turn)

    assert draft["turn_id"] == "turn-1"
    assert draft["text"] == "原始問題"
    assert draft["images"] == turn["images"]
    assert draft["images"] is not turn["images"]
    assert draft["images"][0] is not turn["images"][0]
    assert draft["id"]
