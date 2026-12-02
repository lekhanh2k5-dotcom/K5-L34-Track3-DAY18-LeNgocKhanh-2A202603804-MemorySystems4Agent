from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import KNOWN_LOCATIONS, find_known_locations, normalize_text, split_sentences


# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field dạng danh sách: fact mới được gộp thêm thay vì ghi đè.
LIST_FIELDS = {"interests", "response_style"}


def estimate_tokens(text: str) -> int:
    """Ước lượng token ~ 4 ký tự / token. Chuỗi rỗng hoặc chỉ khoảng trắng = 0."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))

def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


_SAFE_USER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,127}$")
_FACT_LINE = re.compile(r"^- \*\*.+?\*\* \(`(?P<key>[a-z_]+)`\): (?P<value>.*)$")
PROFILE_HEADER = "# User Profile\n"


# Bonus B2: memory decay theo số lượt của user (đồng hồ xác định, không dùng giờ hệ thống).
DECAY_AFTER_TURNS = 200          # fact không được nhắc lại sau N lượt của user thì xét decay
DECAY_MIN_HITS = 2               # fact được nhắc >= M lần thì coi là ổn định, không decay
NEVER_DECAY = {"name", "location", "profession"}   # fact cốt lõi: chỉ đổi bằng correction


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    TODO CP1:
    - Map each user id to one markdown file
    - Support read / write / edit operations
    - Optionally expose helpers like `facts()` or `upsert_fact()`
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        user_id = unicodedata.normalize("NFC", str(user_id or "")).strip()
        if not _SAFE_USER_ID.match(user_id) or ".." in user_id:
            raise ValueError(f"user_id không an toàn: {user_id!r}")
        root = Path(self.root_dir).resolve()
        path = (root / user_id / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"user_id thoát khỏi thư mục profile: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        # Đọc bytes để không phụ thuộc chuyển đổi xuống dòng của hệ điều hành.
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        content = self.read_text(user_id)
        if search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    def facts(self, user_id: str) -> dict[str, str]:
        result: dict[str, str] = {}
        for line in self.read_text(user_id).splitlines():
            match = _FACT_LINE.match(line.strip())
            if match:
                result[match.group("key")] = match.group("value").strip()
        return result

    def upsert_fact(self, user_id: str, key: str, value: str) -> bool:
        """Ghi một fact; nếu key đã có thì thay đúng dòng đó (correction). Trả về True nếu đổi."""

        label = PROFILE_FIELDS.get(key, key)
        new_line = f"- **{label}** (`{key}`): {value}"
        content = self.read_text(user_id)
        for line in content.splitlines():
            match = _FACT_LINE.match(line.strip())
            if match and match.group("key") == key:
                if line.strip() == new_line:
                    return False
                return self.edit_text(user_id, line, new_line)
        if not content:
            content = PROFILE_HEADER + "\n"
        elif not content.endswith("\n"):
            content += "\n"
        self.write_text(user_id, content + new_line + "\n")
        return True

    def update_profile(self, user_id: str, updates: dict[str, str]) -> dict[str, str]:
        """Gộp `updates` vào hồ sơ hiện có rồi ghi xuống đĩa; trả về các field đã đổi."""

        current = self.facts(user_id)
        merged = merge_profile(current, updates)
        changed = {}
        for key, value in merged.items():
            if current.get(key) != value:
                self.upsert_fact(user_id, key, value)
                changed[key] = value
        return changed

    # --- Bonus B2: memory decay ---------------------------------------------

    def _meta_path(self, user_id: str) -> Path:
        # Cạnh User.md nên dùng chung bảo vệ đường dẫn của path_for.
        return self.path_for(user_id).with_name("memory_meta.json")

    def _read_meta(self, user_id: str) -> dict:
        path = self._meta_path(user_id)
        if not path.exists():
            return {"turn": 0, "facts": {}}
        return json.loads(path.read_bytes().decode("utf-8"))

    def _write_meta(self, user_id: str, meta: dict) -> None:
        path = self._meta_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8"))

    def touch(self, user_id: str, keys) -> int:
        """Tăng đồng hồ một lượt; ghi nhận các fact vừa được nhắc. Trả về lượt hiện tại."""

        meta = self._read_meta(user_id)
        meta["turn"] += 1
        for key in keys:
            old = meta["facts"].get(key, {})
            meta["facts"][key] = {"last_seen": meta["turn"], "hits": int(old.get("hits", 0)) + 1}
        self._write_meta(user_id, meta)
        return meta["turn"]

    def decay(self, user_id: str, after: int = DECAY_AFTER_TURNS, min_hits: int = DECAY_MIN_HITS) -> list[str]:
        """Xóa fact phụ lâu không được nhắc và chỉ được nhắc ít lần. Trả về các key đã xóa."""

        meta = self._read_meta(user_id)
        removed: list[str] = []
        for key, info in list(meta["facts"].items()):
            if key in NEVER_DECAY:
                continue
            if meta["turn"] - int(info["last_seen"]) > after and int(info["hits"]) < min_hits:
                for line in self.read_text(user_id).splitlines():
                    match = _FACT_LINE.match(line.strip())
                    if match and match.group("key") == key:
                        self.edit_text(user_id, line + "\n", "")
                        break
                del meta["facts"][key]
                removed.append(key)
        self._write_meta(user_id, meta)
        return removed


_SUBJECT = re.compile(r"(?<!\w)(mình|tôi|em|tớ)(?!\w)", re.IGNORECASE)
_QUESTION_END = re.compile(r"(?<!\w)(gì|là ai|ở đâu|đi đâu|thế nào|ra sao|bao nhiêu|nào)\s*[.!…]*$", re.IGNORECASE)
_RECALL_REQUEST = re.compile(
    r"^(nhắc lại|tóm tắt|cho mình biết|kể lại|bạn biết|bạn có biết)|nhắc lại giúp|nhắc giúp|nhắc lại cho mình",
    re.IGNORECASE,
)
_HYPOTHETICAL = re.compile(r"^(nếu|giả sử|giả như|lỡ)\b", re.IGNORECASE)
_CLAUSE_SPLIT = re.compile(r"[,;:]|\s(?:chứ|nhưng)\s", re.IGNORECASE)
_PUNCT = ".,;:!?…\"'()[]"


def is_question(sentence: str) -> bool:
    text = normalize_text(sentence)
    return text.endswith("?") or bool(_QUESTION_END.search(text))


def is_recall_request(message: str) -> bool:
    """Câu hỏi hoặc yêu cầu nhắc lại thông tin (dùng để chọn chế độ trả lời)."""

    for sentence in split_sentences(message):
        if is_question(sentence) or _RECALL_REQUEST.search(sentence):
            return True
    return False


def _clause_before(sentence: str, pos: int) -> str:
    prefix = sentence[:pos]
    cuts = [m.end() for m in _CLAUSE_SPLIT.finditer(prefix)]
    return prefix[cuts[-1]:] if cuts else prefix


def _clause_after(sentence: str, end: int) -> str:
    suffix = sentence[end:]
    match = _CLAUSE_SPLIT.search(suffix)
    return suffix[: match.start()] if match else suffix


def _capitalized_phrase(text: str, max_words: int = 4) -> str:
    words = []
    for raw in text.split():
        token = raw.strip(_PUNCT)
        if not token or not token[0].isupper():
            break
        words.append(token)
        if len(words) >= max_words or raw[-1] in _PUNCT:
            break
    return " ".join(words)


def _phrase_until(text: str, stops: str, max_words: int = 6) -> str:
    cut = re.split(stops, text, maxsplit=1, flags=re.IGNORECASE)[0]
    return " ".join(cut.strip(" " + _PUNCT).split()[:max_words]).strip(_PUNCT + " ")


# --- name ---
_NAME_TRIGGER = re.compile(
    r"(?:^|[,:;]\s*|(?<!\w)(?:mình|tôi|em|tớ)\s+|gọi\s+(?:mình|tôi|em)\s+là\s+)"
    r"tên(?:\s+(?:của\s+)?(?:mình|tôi|em|tớ))?(?:\s+là)?\s+",
    re.IGNORECASE,
)
_NAME_TRIGGER_CALL = re.compile(r"gọi\s+(?:mình|tôi|em)\s+là\s+", re.IGNORECASE)


def _extract_name(sentence: str) -> str | None:
    found = None
    for pattern in (_NAME_TRIGGER, _NAME_TRIGGER_CALL):
        for match in pattern.finditer(sentence):
            phrase = _capitalized_phrase(sentence[match.end():])
            if phrase:
                found = phrase
    return found


# --- location ---
_LOC_CUE = re.compile(
    r"(?:(?<!\w)ở|(?<!\w)tại|(?<!\w)sang|(?<!\w)về|(?<!\w)sống|nơi ở(?: hiện tại)?(?: là)?"
    # Chuyển nơi ở: "chuyển vào Sài Gòn", "dọn nhà ra Hà Nội", "chuyển đến Đà Lạt".
    r"|(?<!\w)(?:chuyển|dọn)(?:\s+nhà)?\s+(?:vào|ra|đến|tới))\s*$",
    re.IGNORECASE,
)
_LOC_NEG_BEFORE = (
    "không còn", "không sống", "không ở", "không phải", "trước đó", "lúc đầu", "trước đây",
    "đi họp", "bay ra", "công tác", "du lịch", "ví dụ", "gợi ý", "quán", "nhắc",
)
_LOC_NEG_AFTER = ("chỉ là", "đi họp", "công tác", "không phải nơi", "như ví dụ")
_LOC_FALLBACK = re.compile(
    r"(?:sống ở|sống tại|đang ở|hiện ở|vẫn ở|(?:mình|tôi|em) ở)\s+", re.IGNORECASE
)


def _location_candidates(sentence: str) -> list[tuple[str, int, int]]:
    found = []
    for name, start in find_known_locations(sentence):
        found.append((name, start, start + len(name)))
    if not found:
        for match in _LOC_FALLBACK.finditer(sentence):
            phrase = _capitalized_phrase(sentence[match.end():], max_words=3)
            if phrase:
                found.append((phrase, match.end(), match.end() + len(phrase)))
    return found


def _extract_location(sentence: str) -> str | None:
    lowered = _norm(sentence)
    if not (_SUBJECT.search(sentence) or "nơi ở" in lowered):
        return None
    current = None
    for name, start, end in _location_candidates(sentence):
        before = _norm(_clause_before(sentence, start))
        after = _norm(_clause_after(sentence, end))
        if before.rstrip().endswith("từ"):
            continue  # "từ Huế sang Đà Nẵng": Huế là giá trị cũ
        if any(neg in before for neg in _LOC_NEG_BEFORE) or any(neg in after for neg in _LOC_NEG_AFTER):
            continue
        if _LOC_CUE.search(before):
            current = name
    return current


# --- profession ---
_ROLE = re.compile(
    r"(?<![\w])((?:[A-Za-z][A-Za-z+#.\-]*\s+){0,3}"
    r"(?:engineer|developer|manager|scientist|analyst|designer|architect|researcher|tester|consultant|intern)"
    r"|kỹ sư(?:\s+[A-Za-zÀ-ỹ]+){0,2}|lập trình viên|giáo viên|giảng viên|bác sĩ|y tá|sinh viên|kế toán|luật sư|nhà báo)"
    r"(?![\w])",
    re.IGNORECASE,
)
_ROLE_CUE = re.compile(r"(?<!\w)(làm|là|sang|nghề)(?:\s+một)?\s*$", re.IGNORECASE)
_ASCII_VI_WORDS = {"sang", "cho", "con", "la", "lam", "nghe", "mot", "team", "hay", "nay"}
_ROLE_NEG_BEFORE = (
    "không còn", "không phải", "đừng", "trước đây", "từng", "lúc trước", "đùa", "hay là",
    "giả sử", "muốn chuyển", "định", "cân nhắc", "cũ",
)
_ROLE_NEG_AFTER = ("chỉ là", "đùa", "cũ", "trước đây")


def _extract_profession(sentence: str) -> str | None:
    if not (_SUBJECT.search(sentence) or "nghề" in _norm(sentence)):
        return None
    current = None
    for match in _ROLE.finditer(sentence):
        words = match.group(1).split()
        start = match.start()
        # Bỏ từ tiếng Việt không dấu bị regex ASCII cuốn vào, ví dụ "sang MLOps engineer".
        while len(words) > 1 and words[0].casefold() in _ASCII_VI_WORDS:
            start = sentence.index(words[1], start + len(words[0]))
            words = words[1:]
        before = _norm(_clause_before(sentence, start))
        after = _norm(_clause_after(sentence, match.end()))
        if any(neg in before for neg in _ROLE_NEG_BEFORE) or any(neg in after for neg in _ROLE_NEG_AFTER):
            continue
        if _ROLE_CUE.search(before):
            current = " ".join(words)
    return current


# --- interests ---
_TECH_TERMS = (
    "python", "ai", "mlops", "rag", "llm", "agent", "machine learning", "deep learning", "data",
    "backend", "frontend", "devops", "cloud", "java", "javascript", "typescript", "golang", "rust",
    "c++", "sql", "kubernetes", "docker", "evaluation", "nlp", "computer vision", "benchmark",
    "memory", "react", "node.js", "web",
)
_INTEREST_TRIGGER = re.compile(
    r"(?<!không\s)(?<!giải\s)(?<!\w)(?:thích|quan tâm(?:\s+nhiều)?(?:\s+(?:đến|tới))?|đam mê|đang học(?:\s+thêm)?(?:\s+về)?)\s+",
    re.IGNORECASE,
)


def _has_tech_term(item: str) -> bool:
    lowered = _norm(item)
    return any(re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lowered) for term in _TECH_TERMS)


def _extract_interests(sentence: str) -> list[str]:
    items: list[str] = []
    for match in _INTEREST_TRIGGER.finditer(sentence):
        tail = sentence[match.end():].rstrip(_PUNCT + " ")
        for part in re.split(r",|\svà\s", tail):
            part = part.strip(_PUNCT + " ")
            if part and len(part.split()) <= 4 and _has_tech_term(part):
                items.append(part)
    return items


# --- response style ---
_STYLE_TRIGGER = re.compile(r"(trả lời|giải thích|style|trình bày|câu trả lời)", re.IGNORECASE)
_STYLE_PREF = re.compile(r"(muốn|thích|hãy|nên|ưu tiên|giữ|mong)", re.IGNORECASE)
_STYLE_ORDER = (
    "ngắn gọn", "bullet", "rõ ý", "có cấu trúc", "có ví dụ thực tế", "có ví dụ thực chiến",
    "so sánh trade-off", "có số liệu minh họa", "chi tiết",
)
_STYLE_CONFLICTS = {"ngắn gọn": "chi tiết", "chi tiết": "ngắn gọn"}


def _extract_style(sentence: str) -> list[str]:
    if not (_STYLE_TRIGGER.search(sentence) and _STYLE_PREF.search(sentence)):
        return []
    lowered = _norm(sentence)
    found: list[str] = []
    if re.search(r"(?<!\w)(ngắn|gọn)(?!\w)", lowered) or "không lan man" in lowered or "lan man" in lowered:
        found.append("ngắn gọn")
    bullets = re.search(r"(\d+)\s*bullet", lowered)
    if bullets:
        found.append(f"{bullets.group(1)} bullet")
    elif "bullet" in lowered:
        found.append("bullet")
    if "rõ ý" in lowered:
        found.append("rõ ý")
    if "cấu trúc" in lowered:
        found.append("có cấu trúc")
    if "ví dụ thực tế" in lowered:
        found.append("có ví dụ thực tế")
    if "ví dụ thực chiến" in lowered:
        found.append("có ví dụ thực chiến")
    if "trade-off" in lowered or "đánh đổi" in lowered:
        found.append("so sánh trade-off")
    if "số liệu" in lowered:
        found.append("có số liệu minh họa")
    if re.search(r"(?<!không\s)chi tiết", lowered):
        found.append("chi tiết")
    return found


# --- favorites / pet ---
_STOP_OBJECT = r"[,.;!?]|\s(?:như|nhưng|mỗi|vì|để|rồi|và|khi|lúc|cho)\s"
_DRINK = re.compile(r"(?:đồ uống yêu thích(?:\s+của\s+(?:mình|tôi|em))?\s*(?:là|:)|(?:thích|mê|ghiền|nghiện) uống|(?:mình|tôi|em)(?:\s+vẫn)?(?:\s+hay)?\s+uống)\s+", re.IGNORECASE)
_FOOD = re.compile(r"(?:món(?:\s+ăn)? yêu thích(?:\s+của\s+(?:mình|tôi|em))?\s*(?:là|:)|thích ăn|món ruột(?:\s+của\s+(?:mình|tôi|em))?\s*(?:là|:))\s+", re.IGNORECASE)
_PET = re.compile(r"nuôi\s+(?:một\s+|hai\s+)?(?:bé|con|chú|cô|em)?\s*", re.IGNORECASE)


def _extract_object(pattern: re.Pattern, sentence: str) -> str | None:
    value = None
    for match in pattern.finditer(sentence):
        phrase = _phrase_until(sentence[match.end():], _STOP_OBJECT)
        if phrase:
            value = phrase
    return value


def _extract_pet(sentence: str) -> str | None:
    match = _PET.search(sentence)
    if not match:
        return None
    tail = sentence[match.end():]
    species_part = re.split(r"\stên\s|" + _STOP_OBJECT, tail, maxsplit=1, flags=re.IGNORECASE)[0]
    species = " ".join(species_part.strip(_PUNCT + " ").split()[:3])
    if not species or _norm(species) in {"gì", "nào", "con gì", "gì không"}:
        return None
    name_match = re.search(r"\stên\s+(\S+)", " " + tail)
    if name_match:
        return f"{species} tên {name_match.group(1).strip(_PUNCT)}"
    return species


def extract_profile_updates(message: str) -> dict[str, str]:
    """TODO CP1: convert raw user text into stable profile facts.

    Field cần nhớ: xem `PROFILE_FIELDS` ở đầu file.

    Không cần viết regex cho mọi cách nói. Hai hướng đều hợp lệ:
    - đơn giản: giữ các câu khẳng định ổn định (bỏ câu hỏi) làm "ghi chú", recall bằng từ khoá
    - có cấu trúc (bonus): tách thành field theo `PROFILE_FIELDS`

    Có thể dùng helper cho sẵn trong `vi_text.py`: `normalize_text()`, `split_sentences()`,
    `find_known_locations()`.

    Pseudocode:
    1. Tách câu, bỏ câu hỏi.
    2. Lấy fact từ câu khẳng định; cẩn thận với đính chính ("không còn...", "giờ chuyển sang...")
       và nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp").
    3. Return only the facts that are confidently present in the message.
    """

    updates: dict[str, str] = {}
    interests: list[str] = []
    styles: list[str] = []
    for sentence in split_sentences(message):
        if is_question(sentence):
            continue
        hypothetical = bool(_HYPOTHETICAL.match(sentence))
        if not hypothetical:
            name = _extract_name(sentence)
            if name:
                updates["name"] = name
            location = _extract_location(sentence)
            if location:
                updates["location"] = location
            profession = _extract_profession(sentence)
            if profession:
                updates["profession"] = profession
            drink = _extract_object(_DRINK, sentence)
            if drink:
                updates["favorite_drink"] = drink
            food = _extract_object(_FOOD, sentence)
            if food:
                updates["favorite_food"] = food
            pet = _extract_pet(sentence)
            if pet:
                updates["pet"] = pet
            interests.extend(_extract_interests(sentence))
        styles.extend(_extract_style(sentence))
    if interests:
        updates["interests"] = ", ".join(_dedupe(interests))
    if styles:
        updates["response_style"] = ", ".join(_dedupe(styles))
    return updates



# ---------------------------------------------------------------------------
# Bonus B1: confidence cho từng fact
# ---------------------------------------------------------------------------

_HEDGE = re.compile(
    r"(?<!\w)(hình như|có lẽ|chắc là|nghe nói|dự định|đang cân nhắc|sắp|tháng sau|năm sau|có thể sẽ)(?!\w)",
    re.IGNORECASE,
)
_KNOWN_LOCATIONS_NORM = {_norm(x) for x in KNOWN_LOCATIONS}


def score_fact_confidence(key: str, value: str, sentence: str) -> float:
    """0.9 cho câu khẳng định; -0.5 nếu câu rào đón/kế hoạch tương lai; -0.2 nếu nơi ở lạ."""

    confidence = 0.9
    if _HEDGE.search(sentence):
        confidence -= 0.5
    if key == "location" and _norm(value) not in _KNOWN_LOCATIONS_NORM:
        confidence -= 0.2
    return round(max(0.0, min(1.0, confidence)), 2)


def extract_profile_updates_scored(message: str) -> dict[str, tuple[str, float]]:
    """Như `extract_profile_updates` nhưng chấm confidence theo từng câu.

    Câu sau chỉ ghi đè câu trước khi confidence mới >= confidence cũ, nên câu rào đón
    không thay mất fact khẳng định đứng cạnh nó. Field danh sách được gộp, lấy confidence thấp hơn.
    """

    result: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        for key, value in extract_profile_updates(sentence).items():
            confidence = score_fact_confidence(key, value, sentence)
            if key not in result:
                result[key] = (value, confidence)
            elif key in LIST_FIELDS:
                old_value, old_conf = result[key]
                merged = merge_profile({key: old_value}, {key: value})[key]
                result[key] = (merged, min(old_conf, confidence))
            elif confidence >= result[key][1]:
                result[key] = (value, confidence)
    return result

def _dedupe(items: list[str]) -> list[str]:
    seen, result = set(), []
    for item in items:
        key = _norm(item)
        if key and key not in seen:
            seen.add(key)
            result.append(item)
    return result


def _split_list(value: str) -> list[str]:
    return [x.strip() for x in (value or "").split(",") if x.strip()]


def merge_profile(current: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Field đơn: giá trị mới thay giá trị cũ. Field danh sách: gộp, xử lý mâu thuẫn style."""

    merged = dict(current)
    for key, value in updates.items():
        if key == "interests":
            merged[key] = ", ".join(_dedupe(_split_list(current.get(key, "")) + _split_list(value))[:8])
        elif key == "response_style":
            new_items = _split_list(value)
            old_items = [
                item for item in _split_list(current.get(key, ""))
                if _STYLE_CONFLICTS.get(item) not in new_items
            ]
            items = _dedupe(old_items + new_items)
            if any(re.match(r"\d+ bullet", item) for item in items):
                items = [item for item in items if item != "bullet"]
            numbered = [item for item in items if re.match(r"\d+ bullet", item)]
            if len(numbered) > 1:  # chỉ giữ số bullet mới nhất
                items = [item for item in items if item not in numbered[:-1]]
            order = {name: idx for idx, name in enumerate(_STYLE_ORDER)}
            items.sort(key=lambda x: order.get("bullet" if "bullet" in x else x, len(order)))
            merged[key] = ", ".join(items)
        else:
            merged[key] = value
    return merged


# ---------------------------------------------------------------------------
# Trả lời offline từ fact (dùng chung cho Baseline và Advanced để so sánh công bằng)
# ---------------------------------------------------------------------------

_FIELD_QUESTION_CUES = {
    "name": ("tên", "là ai"),
    "location": ("ở đâu", "nơi ở", "sống", "đang ở", "còn ở", "thành phố nào"),
    "profession": ("nghề", "làm gì", "công việc"),
    "response_style": ("style", "kiểu trả lời", "phong cách", "cách trả lời", "trả lời như"),
    "interests": ("quan tâm", "sở thích", "là ai"),
    "favorite_drink": ("đồ uống", "uống gì", "thức uống"),
    "favorite_food": ("món ăn", "ăn gì", "món gì"),
    "pet": ("nuôi", "thú cưng", "con gì"),
}


def requested_fields(message: str) -> list[str]:
    lowered = _norm(message)
    fields = [key for key, cues in _FIELD_QUESTION_CUES.items() if any(cue in lowered for cue in cues)]
    if "tóm tắt" in lowered and not fields:
        fields = ["name", "profession", "interests"]
    return fields


def answer_from_facts(facts: dict[str, str], message: str) -> str:
    """Sinh câu trả lời xác định. Chỉ nêu giá trị hiện tại của mỗi field, không nêu giá trị cũ."""

    if not is_recall_request(message):
        return "Đã ghi nhận."
    fields = requested_fields(message) or [key for key in PROFILE_FIELDS if key in facts]
    if not fields:
        return "Mình chưa có thông tin nào về bạn."
    lines = []
    for key in fields:
        value = facts.get(key)
        lines.append(f"- {PROFILE_FIELDS[key]}: {value if value else 'chưa có thông tin'}")
    return "\n".join(lines)


def facts_from_messages(messages: list[dict[str, str]]) -> dict[str, str]:
    facts: dict[str, str] = {}
    for message in messages:
        if message.get("role") == "user":
            facts = merge_profile(facts, extract_profile_updates(message.get("content", "")))
    return facts


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

_SUMMARY_FACT = re.compile(r"^- (?P<key>[a-z_]+): (?P<value>.*)$")
_SUMMARY_NOTE = re.compile(r"^\* (?P<note>.*)$")
NOTE_CHARS = 60


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for line in (summary or "").splitlines():
        fact = _SUMMARY_FACT.match(line)
        note = _SUMMARY_NOTE.match(line)
        if fact:
            facts[fact.group("key")] = fact.group("value")
        elif note:
            notes.append(note.group("note"))
    return facts, notes


def _note(message: dict[str, str]) -> str:
    text = normalize_text(message.get("content", ""))
    if len(text) > NOTE_CHARS:
        text = text[:NOTE_CHARS].rsplit(" ", 1)[0] + "…"
    return f"{message.get('role', 'user')}: {text}"


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6, previous_summary: str = "") -> str:
    """Summary heuristic gồm 2 phần:

    - Facts: fact ổn định trích từ message user, kế thừa và cập nhật từ summary trước.
    - Notes: tối đa `max_items` ghi chú ngắn (cắt ~60 ký tự) của các message user gần nhất bị nén.
    Kích thước bị chặn nên summary không phình theo độ dài lịch sử.
    """

    facts, notes = _parse_summary(previous_summary)
    facts = merge_profile(facts, facts_from_messages(messages))
    source = [m for m in messages if m.get("role") == "user"] or messages
    notes = (notes + [_note(m) for m in source])[-max_items:]
    lines = ["Facts:"] + [f"- {k}: {v}" for k, v in facts.items()]
    lines += ["Notes:"] + [f"* {n}" for n in notes]
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """TODO CP1: implement compact memory for long threads.

    Goal:
    - Keep recent messages in full
    - When the thread grows too large, move older content into a summary
    - Track how many compactions happened for benchmarking
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        return self.state.setdefault(thread_id, {"messages": [], "summary": "", "compactions": 0})

    def context_tokens(self, thread_id: str) -> int:
        ctx = self.context(thread_id)
        return estimate_tokens(ctx["summary"]) + sum(estimate_tokens(m["content"]) for m in ctx["messages"])

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if self.context_tokens(thread_id) > self.threshold_tokens and len(messages) > keep:
            old = messages[:-keep] if keep else list(messages)
            recent = messages[-keep:] if keep else []
            thread["summary"] = summarize_messages(old, previous_summary=str(thread["summary"]))
            thread["messages"] = recent
            thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id, {"messages": [], "summary": "", "compactions": 0})
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        return int(self.state.get(thread_id, {}).get("compactions", 0))
