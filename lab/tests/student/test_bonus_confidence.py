from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import extract_profile_updates_scored


def make_config(tmp_path: Path, threshold: float):
    config = load_config(tmp_path)
    return replace(config, state_dir=tmp_path / f"state-{threshold}", confidence_threshold=threshold)


def test_confidence_is_scored_per_sentence() -> None:
    scored = extract_profile_updates_scored("Mình sống ở Huế. Hình như sắp chuyển sang sống ở Hà Nội.")
    # Câu rào đón (0.4) không thay câu khẳng định (0.9) đứng trước nó.
    assert scored["location"] == ("Huế", 0.9)
    assert extract_profile_updates_scored("Tháng sau mình chuyển sang sống ở Hà Nội.")["location"][1] < 0.7


def test_threshold_blocks_low_confidence_fact_before_after(tmp_path: Path) -> None:
    learn = ["Mình đang sống ở Huế.", "Tháng sau mình chuyển sang sống ở Hà Nội."]
    question = "Hiện tại mình đang ở đâu?"

    # Trước (threshold = 0): fact rào đón vẫn ghi đè -> trả lời sai Hà Nội.
    before = AdvancedAgent(make_config(tmp_path, 0.0), force_offline=True)
    for text in learn:
        before.reply("u", "learn", text)
    assert "Hà Nội" in before.reply("u", "ask", question)["response"]

    # Sau (threshold = 0.7, mặc định): fact rào đón bị bỏ qua và được báo lại.
    after = AdvancedAgent(make_config(tmp_path, 0.7), force_offline=True)
    after.reply("u", "learn", learn[0])
    result = after.reply("u", "learn", learn[1])
    assert result["skipped_low_confidence"] == {"location": {"value": "Hà Nội", "confidence": 0.4}}
    answer = after.reply("u", "ask", question)["response"]
    assert "Huế" in answer and "Hà Nội" not in answer
    assert "Hà Nội" not in after.profile_store.read_text("u")
