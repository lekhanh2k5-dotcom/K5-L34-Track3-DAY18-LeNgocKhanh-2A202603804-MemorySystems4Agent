from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config

FILLER = "Hôm nay mình đọc thêm tài liệu kỹ thuật."


def make_agent(tmp_path: Path) -> AdvancedAgent:
    config = replace(load_config(tmp_path), state_dir=tmp_path / "state")
    return AdvancedAgent(config, force_offline=True)


def teach(agent: AdvancedAgent, user: str) -> None:
    agent.reply(user, "learn", "Mình tên là Hoàng Yến. Mình đang sống ở Quy Nhơn.")
    agent.reply(user, "learn", "Mình thích uống trà đá.")


def test_minor_fact_decays_but_core_facts_stay(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    store = agent.profile_store
    teach(agent, "yen")
    assert store.facts("yen")["favorite_drink"] == "trà đá"

    removed = []
    for _ in range(6):
        agent.reply("yen", "chat", FILLER)
        removed += store.decay("yen", after=5, min_hits=2)

    facts = store.facts("yen")
    # 1. Fact phụ chỉ nhắc 1 lần, quá 5 lượt không nhắc -> bị quên.
    assert removed == ["favorite_drink"]
    assert "favorite_drink" not in facts and "trà đá" not in store.read_text("yen")
    # 2. Fact cốt lõi không bao giờ decay.
    assert facts["name"] == "Hoàng Yến" and facts["location"] == "Quy Nhơn"


def test_repeated_fact_does_not_decay(tmp_path: Path) -> None:
    agent = make_agent(tmp_path)
    store = agent.profile_store
    teach(agent, "yen")
    agent.reply("yen", "chat", FILLER)
    agent.reply("yen", "chat", "Đồ uống yêu thích là trà đá.")  # hits = 2, trước khi hết hạn

    for _ in range(12):
        agent.reply("yen", "chat", FILLER)
        assert store.decay("yen", after=5, min_hits=2) == []

    # 3. Đã nhắc lại 2 lần -> coi là ổn định, vẫn còn sau nhiều lượt.
    assert store.facts("yen")["favorite_drink"] == "trà đá"
