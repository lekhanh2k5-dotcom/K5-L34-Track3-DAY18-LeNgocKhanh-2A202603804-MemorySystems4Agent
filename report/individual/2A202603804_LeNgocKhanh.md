# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Lê Ngọc Khánh
- MSSV: 2A202603804
- Link repo và commit code đã chạy: https://github.com/lekhanh2k5-dotcom/K5-L34-Track3-DAY18-LeNgocKhanh-2A202603804-MemorySystems4Agent @ `2af6735` (phần bắt buộc chạy lần đầu ở `8a66aaf`, benchmark giống hệt)
- Môi trường: Python 3.12.10, Windows 11, `.venv`, chỉ cài `lab/config/requirements.txt`, chạy offline (không API key).
- Lệnh chạy từ root:
  ```bash
  python -m venv .venv && .venv\Scripts\Activate.ps1
  python -m pip install -r lab/config/requirements.txt
  python lab/tools/check_frozen.py
  python lab/tools/test_lab.py -q
  python lab/src/benchmark.py
  ```

## Thiết kế CP1–CP3

**Ba lớp memory**

| Lớp | Nằm ở đâu | Vai trò |
|---|---|---|
| Short-term (within-session) | `SessionState.messages` (Baseline), phần `messages` recent của `CompactMemoryManager` (Advanced) | Giữ nguyên văn các lượt gần nhất của một thread |
| Persistent | `state/profiles/<user_id>/User.md` qua `UserProfileStore` | Fact ổn định qua instance mới và thread mới |
| Compact | `summary` của `CompactMemoryManager` | Thay phần lịch sử cũ bằng bản tóm tắt có giới hạn kích thước |

- **Estimator** (`estimate_tokens`): `ceil(len(text.strip()) / 4)`, chuỗi rỗng = 0. Hai agent, compact manager và benchmark dùng chung một hàm.
- **Định dạng `User.md`**: mỗi fact một dòng `- **Nhãn** (`key`): giá trị`, theo `PROFILE_FIELDS`. `facts()` parse lại các dòng này; `upsert_fact()` dùng `edit_text()` thay đúng dòng của key đó, nên correction ghi đè chứ không để lại giá trị cũ. Ghi/đọc bằng bytes UTF-8 để không bị đổi `\n` → `\r\n` trên Windows.
- **Bảo vệ đường dẫn** (`path_for`): user_id chỉ nhận `[A-Za-z0-9_.-]`, không chứa `..`, rồi kiểm tra `resolve()` vẫn nằm trong `root_dir`; nếu không thì `ValueError`. Mỗi user một thư mục riêng.
- **Trích fact** (`extract_profile_updates`), xét từng câu (`split_sentences`):
  - Bỏ câu hỏi: kết thúc bằng `?` hoặc bằng từ hỏi (`gì`, `ở đâu`, `là ai`, `thế nào`…), kể cả khi người dùng gõ dấu chấm.
  - Câu giả định (`Nếu…`, `Giả sử…`) không ghi tên/nơi ở/nghề.
  - Mỗi ứng viên (địa danh hoặc nghề) được xét trong **mệnh đề** của nó (cắt tại `, ; :`, `chứ`, `nhưng`): phải có cue hiện tại ngay trước (`ở / sống ở / sang / nơi ở là / chuyển vào / dọn ra / chuyển đến` cho nơi ở; `làm / là / sang / nghề` cho nghề) và bị loại nếu mệnh đề có phủ định hoặc nhiễu (`không còn`, `trước đó`, `từ X (sang Y)`, `chỉ là`, `đi họp`, `bay ra`, `công tác`, `du lịch`, `đùa`, `hay là`).
  - Field đơn (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng): giá trị mới thay giá trị cũ. Field danh sách (`interests`, `response_style`): gộp, bỏ trùng; style có cặp mâu thuẫn (`ngắn gọn` ↔ `chi tiết`) thì bỏ cái cũ, chỉ giữ số bullet mới nhất.
- **Compact** (`CompactMemoryManager.append`): sau mỗi append, nếu `tokens(summary) + tokens(messages) > threshold_tokens` và số message > `keep_messages` thì chuyển phần cũ vào summary, giữ nguyên `keep_messages` message cuối, tăng `compactions` của đúng thread đó. `summarize_messages` tạo summary gồm `Facts:` (kế thừa từ summary trước, cập nhật bằng fact của message vừa bị nén — nén nhiều lần vẫn giữ fact cũ) và `Notes:` (tối đa 6 ghi chú ~60 ký tự của message user gần nhất). Kích thước có trần nên summary không phình theo độ dài lịch sử.
- **Baseline** (`agent_baseline.py`): lịch sử chỉ gắn với `thread_id`; trả lời bằng fact trích từ chính lịch sử thread đó, nên thread mới không biết gì. Prompt mỗi lượt = tổng token toàn bộ lịch sử thread, gồm message hiện tại.
- **Advanced** (`agent_advanced.py`), mỗi lượt: trích fact → `update_profile` ghi `User.md` → append user vào compact → đo prompt (`User.md` + summary + recent; message hiện tại đã nằm trong recent nên chỉ đếm một lần) → trả lời từ `User.md` → append assistant → cộng counter. Khóa compact nội bộ là `user_id::thread_id`, nên hai user dùng chung tên thread cũng không lẫn lịch sử.
- **Sinh câu trả lời** (`answer_from_facts`, dùng chung cho hai agent để so sánh công bằng): nhận diện field được hỏi theo từ khóa chung (`tên`, `ở đâu`, `nghề`, `đồ uống`…, không chứa địa danh của dataset), rồi chỉ in giá trị **hiện tại** của field. Không liệt kê giá trị cũ, nên không "ăn gian" recall bằng cách nêu cả nơi cũ lẫn nơi mới.

## Hai bảng benchmark CP4

Log: `lab/results/benchmark.txt` (commit `2af6735`). Cấu hình mặc định: `compact_threshold_tokens=600`, `compact_keep_messages=4`.

**Standard** — 10 conversation · 101 lượt · 14 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2313 | 9948 | 0.000 | 1.50 | 0 | 0 |
| Advanced | 2423 | 24689 | 1.000 | 5.00 | 653 | 0 |

**Long-Context Stress** — 1 conversation · 16 lượt · 3 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2560 | 20959 | 0.000 | 1.50 | 0 | 0 |
| Advanced | 2577 | 8903 | 1.000 | 5.00 | 398 | 8 |

**Cách đo**

- **Recall**: chuẩn hóa NFC + `casefold()` cho câu trả lời và chuỗi kỳ vọng. Đủ hết = 1, một phần = 0.5, không có = 0, expected rỗng = 0; lấy trung bình trên các câu recall.
- **Quality (0–5)**, heuristic offline, không phải đánh giá ngữ nghĩa của LLM: `3 × coverage` + `1` nếu ≤ 80 token (`0.5` nếu 81–150) + `0.5` nếu có bullet/nhiều dòng + `0.5` nếu không có placeholder "chưa có thông tin"/"không biết". Rỗng = 0.
- **Agent tokens only**: tổng `estimate(user) + estimate(assistant)` của mọi lượt (training + recall).
- **Prompt tokens processed**: tổng context dùng ở mọi lượt (Baseline: toàn bộ lịch sử thread; Advanced: profile + summary + recent).
- **Compactions**: cộng trên mọi thread của suite, gồm thread recall. **Memory growth**: tổng size `User.md` của các user trong suite, sau trừ trước.
- **Giao thức**: mỗi suite và mỗi agent chạy trong `tempfile.TemporaryDirectory()` + `dataclasses.replace(config, state_dir=...)`. Sau mỗi conversation hỏi recall ngay, mỗi câu một thread mới (`<idx>-<id>-recall-<k>`). Agent chỉ nhận chuỗi câu hỏi; `expected_contains` chỉ đi vào hàm chấm.
- **Tính lặp lại**: chạy `benchmark.py` hai lần, output giống hệt từng byte (offline xác định, state tạm tự dọn).

## Phân tích và test CP5

- **Recall qua instance mới**: fact nằm trong `User.md` trên đĩa, nên instance mới đọc lại được (`test_advanced_recalls_after_instance_restart`, `test_cross_session_recall`). Baseline chỉ có lịch sử trong RAM theo thread, nên recall chéo phiên = 0 dù cùng user_id.
- **Vì sao Advanced tốn prompt hơn ở hội thoại ngắn (Standard)**: mỗi thread chỉ ~10 lượt ngắn nên không vượt ngưỡng 600 (0 compaction), nhưng Advanced vẫn nạp `User.md` (~140 token ở cuối suite) vào **mọi** lượt, kể cả câu xã giao. Prompt vì vậy gấp ~2.5 lần Baseline (24689 so với 9948). Đây là chi phí của persistent memory: trả token cố định mỗi lượt để đổi recall 0 → 1.
- **Thread dài (Stress)**: Baseline mang toàn bộ lịch sử ~2.3k token vào từng lượt về cuối. Advanced compact 8 lần, prompt mỗi lượt chỉ còn khoảng profile (86 token) + summary (154 token) + 4 message recent. Tổng prompt giảm ~57.5% (8903 so với 20959) mà recall vẫn 3/3. Agent tokens only gần như bằng nhau vì cột này không tính lịch sử lặp lại.
- **Memory growth**: `User.md` tăng 653 bytes (Standard, 8 field) và 398 bytes (Stress, 5 field). File tăng theo số field chứ không theo số lượt, nhờ correction thay dòng cũ. Riêng `interests`/`response_style` dài dần (style ở Standard đã tới 8 mục) nên cần giới hạn hoặc decay nếu chạy lâu.
- **Giới hạn**:
  - Rule-based extraction chỉ nhận diện địa danh trong `KNOWN_LOCATIONS` (có fallback cho cụm viết hoa sau `sống ở/đang ở`), nghề trong một danh sách role cố định, và cách diễn đạt gần các mẫu đã viết; câu nói khác hẳn có thể bị bỏ sót hoặc trích sai.
  - `Notes` của summary chỉ giữ ~60 ký tự đầu của 6 message gần nhất. Ở Stress, bốn chủ đề tin tức (Artemis III, X-59, WMO, BC) **không còn trong summary**; recall vẫn 1.0 vì câu hỏi chỉ hỏi fact hồ sơ. Prompt giảm vì vậy chưa chứng minh summary giữ đủ ngữ cảnh.
  - Recall so khớp chuỗi không kiểm tra ý nghĩa; quality là heuristic tự đặt, ưu ái câu trả lời ngắn có bullet. Token là ước lượng 4 ký tự/token, không phải hóa đơn API.
- **Năm test cá nhân** (`lab/tests/student/test_agents.py`, dữ liệu ngoài dataset; log `lab/results/pytest-student.txt`: 9 passed gồm 4 test bonus; autograder `pytest-core.txt`: 27 passed; toàn bộ 56 passed):
  1. `test_user_markdown_read_write_edit`: user chưa có file, write/read qua instance mới, edit chỉ thay lần đầu, edit chuỗi không có trả False, `upsert_fact` correction xóa giá trị cũ, chặn `../escape`.
  2. `test_compact_trigger`: compact ≥ 2 lần, giữ đúng 2 message cuối, summary còn tên nói ở lượt đầu và ngắn hơn phần bị thay, thread khác độc lập.
  3. `test_cross_session_recall`: instance mới + thread mới nhớ tên/nơi ở mới/nghề và **không** nhắc Cần Thơ/Vũng Tàu; Baseline nhớ trong thread cũ, quên ở thread mới, không tạo file; user khác không thấy hồ sơ.
  4. `test_compact_reduces_prompt_load_on_long_thread`: 31 lượt dài, Advanced có compaction, prompt < 50% Baseline, vẫn trả lời đúng tên nói ở lượt đầu.
  5. `test_out_of_dataset_correction_and_noise`: correction bằng "chuyển vào Sài Gòn", nhiễu "bay ra Hà Nội họp", "mê uống trà sữa", và câu hỏi chứa địa danh cũ không ghi đè hồ sơ.
  - Kiểm tra test có bắt lỗi thật (mutation trên bản sao repo): bỏ kế thừa summary cũ → test 2 fail; bỏ ghi `User.md` → test 3 và 4 fail.
- **Lỗi đã tìm và sửa**: khi thử agent bằng câu ngoài dataset, *"Mình sống ở Hà Nội. Mình đã chuyển vào Sài Gòn sống rồi, không còn ở Hà Nội nữa."* vẫn để hồ sơ là **Hà Nội**. Nguyên nhân: `_LOC_CUE` chỉ nhận `ở / tại / sang / về / sống` ngay trước địa danh, không nhận động từ chuyển nơi ở. Cách sửa: thêm cue `(chuyển|dọn)( nhà)? (vào|ra|đến|tới)`; nhiễu như "bay ra Hà Nội họp", "đến Đà Nẵng du lịch" vẫn bị loại nhờ danh sách phủ định. Đồng thời bỏ hai cue `"ở huế"`, `"ở đà nẵng"` khỏi `_FIELD_QUESTION_CUES` vì chúng gắn với địa danh của dataset (đã có `"còn ở"`, `"đang ở"` bao phủ). Bằng chứng: test 5 fail trên code trước khi sửa (`assert 'sài gòn' in '- nơi ở hiện tại: hà nội'`) và pass sau khi sửa; benchmark không đổi.

## Bonus và tự đánh giá

**B1 — Confidence threshold (có thực hiện)** · log riêng: `lab/results/bonus-b1.txt`

- `score_fact_confidence`: câu khẳng định 0.9; trừ 0.5 nếu câu có từ rào đón hoặc kế hoạch tương lai (`hình như`, `có lẽ`, `chắc là`, `nghe nói`, `dự định`, `đang cân nhắc`, `sắp`, `tháng sau`, `năm sau`, `có thể sẽ`); trừ 0.2 nếu nơi ở không nằm trong `KNOWN_LOCATIONS`.
- `extract_profile_updates_scored` chấm theo **từng câu**. Câu sau chỉ ghi đè khi confidence mới ≥ confidence cũ, nên trong "Mình sống ở Huế. Hình như sắp chuyển sang sống ở Hà Nội.", Huế (0.9) được giữ, Hà Nội (0.4) không thay. `extract_profile_updates` giữ nguyên interface cũ.
- `AdvancedAgent` chỉ ghi fact có confidence ≥ `config.confidence_threshold` (mặc định 0.7, chỉnh qua `PROFILE_CONFIDENCE_THRESHOLD`). Fact bị bỏ được trả về trong `skipped_low_confidence`.
- Đối chứng (`lab/tests/student/test_bonus_confidence.py`): cùng hai câu "Mình đang sống ở Huế." rồi "Tháng sau mình chuyển sang sống ở Hà Nội.":

  | | threshold = 0.0 (trước) | threshold = 0.7 (sau) |
  |---|---|---|
  | Nơi ở trả lời ở thread mới | Hà Nội (sai, chỉ là kế hoạch) | Huế |
  | `skipped_low_confidence` | — | `location: Hà Nội, 0.4` |

- Kiểm tra test bắt lỗi thật: bỏ bước lọc theo ngưỡng (trên bản sao repo) → `test_threshold_blocks_low_confidence_fact_before_after` fail.
- Benchmark Standard/Stress không đổi sau khi thêm B1: dataset chỉ có một câu rào đón ("Mình cũng đang cân nhắc thêm confidence threshold vào bonus.") và câu này không sinh fact nào, nên không fact nào bị chặn.
- Rủi ro: từ khóa rào đón là danh sách cố định. Câu đính chính thật mà có chữ "sắp" hoặc "tháng sau" sẽ bị bỏ, còn rào đón diễn đạt khác thì lọt. Nơi ở thật nhưng không có trong danh sách chỉ được 0.7, sát ngưỡng.

**B2 — Memory decay có kiểm soát (có thực hiện)** · log riêng: `lab/results/bonus-b2.txt`

- Đồng hồ là **số lượt của user**, không dùng giờ hệ thống, nên chạy lại cho kết quả giống nhau. Mỗi lượt `touch()` tăng `turn` lên 1 và ghi `last_seen`, `hits` cho các fact vừa được nhắc. Dữ liệu lưu ở `memory_meta.json` cạnh `User.md`, dùng chung bảo vệ đường dẫn của `path_for`.
- `decay()` xóa đúng dòng của fact trong `User.md` khi `turn - last_seen > DECAY_AFTER_TURNS` (200) **và** `hits < DECAY_MIN_HITS` (2). `name`, `location`, `profession` không bao giờ decay, chỉ đổi bằng correction. Tham số là hằng số trong `memory_store.py` vì `config.py` thuộc file khóa.
- `file_size` chỉ đo `User.md`, nên `memory_meta.json` **không** được tính vào cột "Memory growth". Chi phí lưu trữ thật cao hơn số trong bảng.
- Test (`lab/tests/student/test_bonus_decay.py`, với `after=5`):
  1. "trà đá" nói 1 lần, sau 6 lượt không nhắc thì bị xóa khỏi `User.md`.
  2. `name` và `location` vẫn còn.
  3. Nếu nhắc lại "trà đá" lần 2 trước khi hết hạn, sau 12 lượt vẫn còn.
  - Kiểm tra test bắt lỗi thật (bản sao repo): bỏ `NEVER_DECAY` → cả 2 test decay fail; bỏ điều kiện `hits` → `test_repeated_fact_does_not_decay` fail.
- Tác động lên recall:

  | `DECAY_AFTER_TURNS` | Recall Standard | Quality | Memory growth (bytes) | Recall Stress |
  |---|---:|---:|---:|---:|
  | 200 (giá trị nộp) | 1.000 | 5.00 | 653 | 1.000 |
  | 20 (chạy thử tạm, không commit) | 0.893 | 4.54 | 554 | 1.000 |

  Với ngưỡng 20, recall Standard tụt 0.107: `favorite_food` (mì Quảng) và `pet` (corgi) bị xóa ở conv-06, làm 3 câu recall ở conv-08 và conv-10 chỉ còn 0.5. `interests` cũng bị xóa từ conv-03 nhưng không câu recall nào hỏi tới nên không ảnh hưởng điểm. Cả hai fact mì Quảng/corgi **vẫn đúng**, người dùng vẫn nhắc lại ("Buổi trưa mình ăn mì Quảng…", "Con corgi Bơ dạo này…"), nhưng các câu đó không khớp mẫu trích xuất nên không được tính là một lần nhắc. Đây đúng là nguy cơ quên fact còn đúng: decay chỉ an toàn khi việc đếm "được nhắc lại" bắt được mọi cách người dùng nhắc tới fact. Ở giá trị nộp (200) benchmark giống hệt bản không có decay.

B3 (live mode) không thực hiện; live mode để nguyên `_maybe_build_langchain_agent` chưa triển khai.

**Tự chấm:** C1 5, C2 10, C3 13 (summary mất ngữ cảnh tin tức), C4 10, C5 15, C6 9 (rule-based, phụ thuộc mẫu câu), C7 9, C8 10, C9 5, C10 9 → **≈ 95/100**. Bonus: B1 3, B2 3, B3 0 → **6/10**.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**:
  - Bản lời giải ban đầu (code CP1–CP5, 4 test cá nhân, nháp báo cáo) và phần bonus B1, B2 do tôi tự viết.
  - Claude Code (Anthropic): áp bản lời giải của tôi vào repo, chạy test và benchmark, đối chiếu số liệu trong báo cáo với output thật (đính chính kích thước profile Standard ~140 token), thử mutation để kiểm tra test bắt lỗi, thử câu ngoài dataset và sửa lỗi correction "chuyển vào", bỏ hai cue gắn dataset, thêm test thứ 5.
  - Tự kiểm chứng: chạy `check_frozen`, toàn bộ test (56 passed) và benchmark hai lần; đọc lại `User.md`, summary và response của các ca correction/nhiễu.
- **Tài liệu**: `docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`, helper `vi_text.py`.
- **Khó khăn**: phân biệt correction/nhiễu bằng rule (một câu chứa cả giá trị cũ lẫn mới) và câu hỏi tiếng Việt không có dấu `?`; xử lý bằng cách xét ứng viên theo từng mệnh đề, cue ngay trước ứng viên và danh sách phủ định/nhiễu. Trade-off còn lại: nạp profile mọi lượt tốn prompt ở hội thoại ngắn để đổi lấy recall chéo phiên.
