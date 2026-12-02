from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON (list conversation) từ đĩa."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} phải chứa một list conversation")
    return data

def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()

def recall_points(answer: str, expected: list[str]) -> float:
    """Đủ tất cả chuỗi kỳ vọng = 1, một phần = 0.5, không có = 0; expected rỗng = 0."""

    if not expected:
        return 0.0
    answer_norm = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in answer_norm)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits else 0.0

def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Heuristic 0–5 (không phải đánh giá ngữ nghĩa của model thật):

    - 3.0 x tỷ lệ chuỗi kỳ vọng xuất hiện (coverage)
    - +1.0 nếu ngắn gọn (<= 80 token ước lượng), +0.5 nếu 81–150 token
    - +0.5 nếu có cấu trúc (bullet "- " hoặc nhiều dòng)
    - +0.5 nếu không có placeholder "chưa có thông tin"/"không biết"
    Câu trả lời rỗng = 0.
    """

    if not (answer or "").strip():
        return 0.0
    answer_norm = _norm(answer)
    coverage = sum(1 for item in expected if _norm(item) in answer_norm) / len(expected) if expected else 0.0
    score = 3.0 * coverage
    tokens = estimate_tokens(answer)
    score += 1.0 if tokens <= 80 else (0.5 if tokens <= 150 else 0.0)
    if "\n" in answer.strip() or answer.lstrip().startswith("- "):
        score += 0.5
    if "chưa có thông tin" not in answer_norm and "không biết" not in answer_norm:
        score += 0.5
    return round(max(0.0, min(5.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """TODO CP4: evaluate one agent over many conversations.

    Pseudocode:
    1. For each conversation: feed its turns, then immediately ask its recall questions.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Give EVERY recall question its own fresh thread. Include those turns in token totals.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """

    users = list(dict.fromkeys(conv["user_id"] for conv in conversations))
    size_before = sum(agent.memory_file_size(user) for user in users)
    threads: list[str] = []
    recalls: list[float] = []
    qualities: list[float] = []

    for index, conv in enumerate(conversations):
        user_id = conv["user_id"]
        train_thread = f"{index:02d}-{conv['id']}-train"
        threads.append(train_thread)
        for turn in conv["turns"]:
            agent.reply(user_id, train_thread, turn)
        # Recall ngay sau conversation; mỗi câu một thread mới. Chỉ đưa câu hỏi vào agent.
        for q_index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{index:02d}-{conv['id']}-recall-{q_index:02d}"
            threads.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = item.get("expected_contains", [])
            recalls.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))

    size_after = sum(agent.memory_file_size(user) for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recalls) / len(recalls), 3) if recalls else 0.0,
        response_quality=round(sum(qualities) / len(qualities), 2) if qualities else 0.0,
        memory_growth_bytes=size_after - size_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )

COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown đủ 6 chỉ số."""

    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join(["---"] + ["---:"] * (len(COLUMNS) - 1)) + "|"]
    for row in rows:
        values = (
            row.agent_name,
            str(row.agent_tokens_only),
            str(row.prompt_tokens_processed),
            f"{row.recall_score:.3f}",
            f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes),
            str(row.compactions),
        )
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)

def run_suite(title: str, dataset: Path, config) -> list[BenchmarkRow]:
    conversations = load_conversations(dataset)
    rows = []
    for name, agent_cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
        # State tạm riêng cho từng agent/suite/lần chạy; tự dọn khi xong.
        with tempfile.TemporaryDirectory(prefix="day18-bench-") as tmp:
            suite_config = replace(config, state_dir=Path(tmp))
            agent = agent_cls(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    turns = sum(len(c["turns"]) for c in conversations)
    questions = sum(len(c.get("recall_questions", [])) for c in conversations)
    print(f"## {title}")
    print(f"{len(conversations)} conversation · {turns} lượt · {questions} câu recall · "
          f"compact threshold={config.compact_threshold_tokens}, keep={config.compact_keep_messages}\n")
    print(format_rows(rows))
    print()
    return rows


def main() -> None:
    """TODO CP4: run both benchmark suites.

    Required benchmark sections:
    - Standard benchmark from `lab/raw-data/conversations.json`
    - Long-context stress benchmark from `lab/raw-data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    config = load_config(Path(__file__).resolve().parents[2])

    data_dir = config.base_dir / "lab" / "raw-data"
    run_suite("Standard benchmark", data_dir / "conversations.json", config)
    run_suite("Long-Context Stress benchmark", data_dir / "advanced_long_context.json", config)


if __name__ == "__main__":
    main()
