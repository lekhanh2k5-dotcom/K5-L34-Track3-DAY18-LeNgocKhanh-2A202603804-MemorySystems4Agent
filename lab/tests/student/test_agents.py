from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from memory_store import CompactMemoryManager, UserProfileStore

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()

def make_config(tmp_path: Path):
    """Config cô lập cho test: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )

def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    store = UserProfileStore(config.state_dir / "profiles")

    # Chưa có file -> chuỗi rỗng, size 0.
    assert store.read_text("khanh") == ""
    assert store.file_size("khanh") == 0

    # Write rồi đọc lại bằng instance mới (đọc từ đĩa, không phải RAM).
    path = store.write_text("khanh", "Cần Thơ và Cần Thơ")
    assert path.exists() and path.name == "User.md"
    assert path.resolve().is_relative_to(store.root_dir.resolve())
    assert UserProfileStore(config.state_dir / "profiles").read_text("khanh") == "Cần Thơ và Cần Thơ"

    # Edit chỉ thay lần xuất hiện đầu tiên; không thấy chuỗi -> False, nội dung giữ nguyên.
    assert store.edit_text("khanh", "Cần Thơ", "Đà Lạt") is True
    assert store.read_text("khanh") == "Đà Lạt và Cần Thơ"
    assert store.edit_text("khanh", "Vũng Tàu", "x") is False
    assert store.read_text("khanh") == "Đà Lạt và Cần Thơ"
    assert store.file_size("khanh") == len("Đà Lạt và Cần Thơ".encode("utf-8"))

    # upsert_fact: correction thay đúng dòng cũ, không để lại giá trị cũ trong file.
    store.write_text("bao", "")
    store.upsert_fact("bao", "location", "Cần Thơ")
    store.upsert_fact("bao", "location", "Đà Lạt")
    assert store.facts("bao") == {"location": "Đà Lạt"}
    assert "Cần Thơ" not in store.read_text("bao")

    # Hai user không dùng chung file; ID thoát thư mục bị chặn.
    assert store.path_for("khanh") != store.path_for("bao")
    with pytest.raises(ValueError):
        store.path_for("../escape")

def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(
        threshold_tokens=config.compact_threshold_tokens,
        keep_messages=config.compact_keep_messages,
    )
    manager.append("t1", "user", "Mình tên là Trần Bảo Ngọc.")
    filler = [("Nhật ký kỹ thuật về pipeline dữ liệu. " * 8) + str(i) for i in range(8)]
    for text in filler:
        manager.append("t1", "user", text)

    ctx = manager.context("t1")
    assert manager.compaction_count("t1") >= 2
    assert ctx["compactions"] == manager.compaction_count("t1")
    # Giữ chính xác 2 message gần nhất.
    assert ctx["messages"] == [{"role": "user", "content": t} for t in filler[-2:]]
    # Summary kế thừa fact từ message đầu dù đã compact nhiều lần, và ngắn hơn phần đã thay thế.
    assert "trần bảo ngọc" in norm(ctx["summary"])
    replaced = "Mình tên là Trần Bảo Ngọc." + "".join(filler[:-2])
    assert len(ctx["summary"]) < len(replaced)
    # Thread khác độc lập.
    manager.append("t2", "user", "ngắn")
    assert manager.compaction_count("t2") == 0
    assert manager.context("t2")["messages"] == [{"role": "user", "content": "ngắn"}]
    assert manager.context("unknown") == {"messages": [], "summary": "", "compactions": 0}

def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    learn = [
        "Mình tên là Trần Bảo Ngọc. Mình đang sống ở Cần Thơ và làm data engineer.",
        "Mình không còn ở Cần Thơ nữa, giờ mình chuyển sang sống ở Đà Lạt.",
        "Vũng Tàu chỉ là nơi đi công tác, mình không sống ở đó.",
    ]
    for text in learn:
        advanced.reply("ngoc", "learn", text)
        baseline.reply("ngoc", "learn", text)

    # Instance mới + thread mới: Advanced vẫn nhớ, và chỉ nêu giá trị mới.
    restarted = AdvancedAgent(config, force_offline=True)
    answer = norm(restarted.reply("ngoc", "fresh", "Mình tên gì, đang ở đâu và làm nghề gì?")["response"])
    assert "trần bảo ngọc" in answer and "đà lạt" in answer and "data engineer" in answer
    assert "cần thơ" not in answer and "vũng tàu" not in answer

    # Baseline: nhớ trong thread cũ, quên ở thread mới và không tạo User.md.
    assert "trần bảo ngọc" in norm(baseline.reply("ngoc", "learn", "Mình tên gì?")["response"])
    assert "trần bảo ngọc" not in norm(baseline.reply("ngoc", "fresh", "Mình tên gì?")["response"])
    assert baseline.memory_file_size("ngoc") == 0

    # User khác không thấy hồ sơ của "ngoc".
    other = norm(restarted.reply("someone", "fresh-2", "Mình tên gì và ở đâu?")["response"])
    assert "trần bảo ngọc" not in other and "đà lạt" not in other

def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    first = "Mình tên là Lê Minh Châu."
    baseline.reply("chau", "long", first)
    advanced.reply("chau", "long", first)
    for idx in range(30):
        text = ("Báo cáo vận hành dài về hệ thống huấn luyện mô hình. " * 8) + str(idx)
        baseline.reply("chau", "long", text)
        advanced.reply("chau", "long", text)

    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    adv_prompt = advanced.prompt_token_usage("long")
    base_prompt = baseline.prompt_token_usage("long")
    assert 0 < adv_prompt < base_prompt
    assert adv_prompt < base_prompt * 0.5  # luồng dài: giảm rõ rệt, không chỉ chênh vài token

    # Giảm prompt nhưng không mất fact cũ: hỏi ngay trong thread dài vẫn nhớ tên nói ở lượt đầu.
    answer = norm(advanced.reply("chau", "long", "Mình tên gì?")["response"])
    assert "lê minh châu" in answer

def test_out_of_dataset_correction_and_noise(tmp_path: Path) -> None:
    """Câu ngoài dataset: correction bằng "chuyển vào", nhiễu đi họp, user khác tên/địa danh khác."""

    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("huy", "a", "Tên mình là Phạm Quốc Huy. Mình sống ở Hà Nội.")
    advanced.reply("huy", "a", "Mình đã chuyển vào Sài Gòn sống rồi, không còn ở Hà Nội nữa.")
    advanced.reply("huy", "a", "Tuần sau mình bay ra Hà Nội họp hai ngày.")
    advanced.reply("huy", "a", "Mình rất mê uống trà sữa.")

    restarted = AdvancedAgent(config, force_offline=True)
    answer = norm(restarted.reply("huy", "b", "Giờ mình sống ở thành phố nào?")["response"])
    assert "sài gòn" in answer and "hà nội" not in answer
    assert "trà sữa" in norm(restarted.reply("huy", "c", "Đồ uống mình thích là gì?")["response"])
    # Câu hỏi chứa địa danh cũ không được ghi đè hồ sơ.
    restarted.reply("huy", "d", "Mình còn ở Hà Nội không?")
    assert restarted.profile_store.facts("huy")["location"] == "Sài Gòn"
