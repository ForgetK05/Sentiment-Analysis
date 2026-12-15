# Phân tích Chuyên sâu Theo Phân chia Nhiệm vụ & Ôn Bảo vệ Đồ án

> **Học phần:** Xử lý Ngôn ngữ Tự nhiên (`7080126`) – Nhóm `200` • Trường Đại học Mỏ - Địa chất  
> **Đề tài:** Hệ thống Phân tích Cảm xúc Bình luận TikTok Song ngữ (`vi` / `en`) Kết hợp Ngữ cảnh Đa phương thức và Học máy Lai  
> **Mục đích tài liệu:** Giải phẫu chuyên sâu kiến trúc mã nguồn, luồng dữ liệu, lý do thiết kế (*"tại sao làm vậy"*), hợp đồng bàn giao (*Data Contract*) và bộ **Câu hỏi Vấn đáp Giả định (Q&A)** theo đúng **Bảng phân chia nhiệm vụ** của 3 thành viên trong [Bao_Cao_Du_An_Sentiment_Analysis.docx](Bao_Cao_Du_An_Sentiment_Analysis.docx).
>
> **Tài liệu liên quan:** [README.md](README.md) • [ARCHITECTURE_AND_DATA_GUIDE.md](ARCHITECTURE_AND_DATA_GUIDE.md) • [STAGE3_DEEP_DIVE.md](STAGE3_DEEP_DIVE.md) • [SETUP_LOCAL_AI.md](SETUP_LOCAL_AI.md)

---

## Mục lục

1. [Tổng quan Phân công & Bản đồ Giao tiếp (Data Contract) giữa 3 Thành viên](#1-tổng-quan-phân-công--bản-đồ-giao-tiếp-data-contract-giữa-3-thành-viên)
2. [Thành viên 1: `2321050002` – Dương Trần Nhật Anh (Giai đoạn 0 & Giai đoạn 2 + Hỗ trợ `pipeline.py`)](#2-thành-viên-1-2321050002--dương-trần-nhật-anh-giai-đoạn-0--giai-đoạn-2--hỗ-trợ-pipelinepy)
3. [Thành viên 2: `2321050014` – Đỗ Trung Kiên – Trưởng nhóm (Giai đoạn 1, Giai đoạn 3, Lõi Giai đoạn 4 + Hỗ trợ `pipeline.py`)](#3-thành-viên-2-2321050014--đỗ-trung-kiên--trưởng-nhóm-giai-đoạn-1-giai-đoạn-3-lõi-giai-đoạn-4--hỗ-trợ-pipelinepy)
4. [Thành viên 3: `2321050131` – Ngô Hoàng Dương (Tích hợp Giai đoạn 4, Giai đoạn 5 & Điều phối Pipeline)](#4-thành-viên-3-2321050131--ngô-hoàng-dương-tích-hợp-giai-đoạn-4-giai-đoạn-5--điều-phối-pipeline)
5. [Các Câu hỏi Vấn đáp Liên ngành / Toàn Nhóm (Cross-Cutting Q&A)](#5-các-câu-hỏi-vấn-đáp-liên-ngành--toàn-nhóm-cross-cutting-qa)
6. [Cheat Sheet Ôn nhanh trước giờ Bảo vệ](#6-cheat-sheet-ôn-nhanh-trước-giờ-bảo-vệ)

---

## 1. Tổng quan Phân công & Bản đồ Giao tiếp (Data Contract) giữa 3 Thành viên

Toàn bộ gói mã nguồn `src/` gồm **15 tệp Python (16.551 dòng)** cộng với hạ tầng `AI_Local/gemma4-e2b/`, được chia rành mạch cho **3 thành viên** theo 6 mốc đường ống (`GĐ 0 → GĐ 5`):

### 1.1. Bảng phân công chính thức & ranh giới sở hữu mã nguồn

| MSSV | Thành viên | Vai trò | Giai đoạn phụ trách | Module chính sở hữu | Module hỗ trợ | Tổng quy mô code chính |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| **`2321050002`** | **Dương Trần Nhật Anh** | Thành viên | **Giai đoạn 0**, **Giai đoạn 2** | [`src/ingestion/tiktok_collector.py`](src/ingestion/tiktok_collector.py) (`2.397` dòng)<br>[`src/preprocessing/text_cleaner.py`](src/preprocessing/text_cleaner.py) (`1.164` dòng) | [`src/pipeline.py`](src/pipeline.py) | `3.561` dòng |
| **`2321050014`** | **Đỗ Trung Kiên** | **Trưởng nhóm** | **Giai đoạn 1**, **Giai đoạn 3**, **Lõi Giai đoạn 4** | [`src/models/llm_client.py`](src/models/llm_client.py) (`696` dòng)<br>[`src/models/media_context.py`](src/models/media_context.py) (`1.201` dòng)<br>[`src/runtime_profile.py`](src/runtime_profile.py) (`293` dòng)<br>[`src/models/classical_ml.py`](src/models/classical_ml.py) (`3.019` dòng)<br>[`src/models/sentiment_engine.py`](src/models/sentiment_engine.py) (`1.466` dòng)<br>[`src/models/gemma_auditor.py`](src/models/gemma_auditor.py) (`1.068` dòng)<br>`AI_Local/gemma4-e2b/` | [`src/pipeline.py`](src/pipeline.py) | `7.743` dòng |
| **`2321050131`** | **Ngô Hoàng Dương** | Thành viên | **Tích hợp Giai đoạn 4**, **Giai đoạn 5**, **Điều phối** | [`src/pipeline.py`](src/pipeline.py) (`2.002` dòng)<br>[`src/visualization.py`](src/visualization.py) (`964` dòng)<br>[`src/report_html.py`](src/report_html.py) (`2.043` dòng) | Kiểm thử, Slide & Báo cáo Word | `5.009` dòng |

*(Ghi chú: 4 tệp `__init__.py` gồm `src/__init__.py` 148 dòng, `src/models/__init__.py` 56 dòng, `src/ingestion/__init__.py` 19 dòng, `src/preprocessing/__init__.py` 15 dòng đóng vai trò Lazy Export chung, tổng `238` dòng.)*

### 1.2. Phân định rạch ròi 2 vùng giao nhau

1. **Vùng giao nhau tại Giai đoạn 4 (AI Đối chiếu Độc lập):**
   - **Đỗ Trung Kiên** chịu trách nhiệm **lõi AI đối chiếu** trong [`src/models/gemma_auditor.py`](src/models/gemma_auditor.py) và [`src/models/llm_client.py`](src/models/llm_client.py): thiết kế prompt đánh giá độc lập kèm ngữ cảnh video, ép khuôn `BATCH_AUDIT_SCHEMA` và `VERDICT_SCHEMA`, cơ chế ghép/ghi đệm atomic `audit_cache.json`, chạy lô song song khi dùng Gemini (`ThreadPoolExecutor(max_workers=4)`), và tính bảng `build_model_comparison()`.
   - **Ngô Hoàng Dương** chịu trách nhiệm **tích hợp Giai đoạn 4 vào đường ống điều phối** trong [`src/pipeline.py`](src/pipeline.py) và trình bày đầu ra: chính sách **tắt mặc định** (`run_ai_audit=False`) để không ép người dùng đợi LLM, thuật toán chấm điểm rủi ro chọn mẫu thông minh `_select_smart_audit_indices()`, quy ước **không bao giờ sửa nhãn thực tế của GĐ 3**, chuẩn hóa cột `ai_*` trung lập nhà cung cấp trong CSV, và hiển thị chế độ phần trăm `%` / ma trận đồng thuận trên PNG & `report.html`.
2. **Vùng giao nhau tại [`src/pipeline.py`](src/pipeline.py):**
   - **Ngô Hoàng Dương** chủ trì toàn bộ vòng đời `GĐ 0 → GĐ 5`, theo dõi thời gian `pipeline_stages`, tách 3 vùng thư mục và xuất 8–9 tệp đầu ra.
   - **Dương Trần Nhật Anh** phối hợp đấu nối đầu vào `GĐ 0` (`collect_tiktok_post`, `load_comments_dataframe`) và `GĐ 2` (`TextPreprocessor.process_batch`, `extract_keywords_tfidf`).
   - **Đỗ Trung Kiên** phối hợp đấu nối `RuntimeProfile`, `MediaAnalyzer` (`GĐ 1` + cache `media_context.json`), `CommentAnalyzer` (`GĐ 3`) và `GemmaAuditor` (`GĐ 4`).

### 1.3. Sơ đồ luồng sở hữu & bàn giao dữ liệu End-to-End

```mermaid
flowchart TD
    subgraph NA1["Nhật Anh — GĐ 0 (tiktok_collector.py)"]
        U["Link TikTok / Thư mục cục bộ"] --> COL["collect_tiktok_post() + Multi-Browser Fallback"]
        COL --> RAW["data/&lt;post_id&gt;/: video.mp4 hoặc images/<br/>metadata.json (13) + raw_comments.csv (11 cột)"]
    end

    subgraph KIEN1["Kiên — GĐ 1 & Hạ tầng AI (llm_client.py + media_context.py)"]
        RAW --> MED["MediaAnalyzer.analyze(): Frame lọc đen/trùng<br/>song song PyAV/Whisper -> LLMClient (Ollama/Gemini)"]
        MED --> MCTX["data/&lt;post_id&gt;/media_context.json<br/>MediaAnalysisResult (17 trường)"]
    end

    subgraph NA2["Nhật Anh — GĐ 2 (text_cleaner.py)"]
        RAW --> NLP["TextPreprocessor.process_batch()<br/>23 Emoji + 38 Teencode + 4-tier Lang + 7-layer Noise"]
        MCTX -.->|"Từ khóa thực thể bảo vệ & TF-IDF"| NLP
        NLP --> VALID["PreprocessedComment (13 trường, is_valid=True)"]
        NLP --> NOISE["Nhánh nhiễu -> filtered_noise.csv"]
    end

    subgraph KIEN3["Kiên — GĐ 3 & Runtime (runtime_profile.py + classical_ml.py + sentiment_engine.py)"]
        VALID --> RP["RuntimeProfile: CUDA FP16 seq-offload / MPS / CPU INT8"]
        MCTX -.->|"protected_media_terms"| ENG
        RP --> ENG["CommentAnalyzer.analyze_comments()<br/>Classical ML v4 + Lexicon + 5 Transformer<br/>Confidence-Weighted Ensemble + 4 Luật"]
        ENG --> ANLY["AnalyzedComment + Thống kê + Từ khóa TF-IDF"]
    end

    subgraph DUONG_PIPE["Dương — Điều phối GĐ 4 & Tích hợp (pipeline.py)"]
        ANLY --> GATE{"run_ai_audit=True?"}
        GATE -->|"uncertain (mặc định)"| SMART["_select_smart_audit_indices()<br/>Chấm điểm rủi ro chọn ca khó"]
        GATE -->|"all"| ALLIDX["Toàn bộ câu hợp lệ"]
        GATE -->|"False (mặc định tắt)"| EXP
    end

    subgraph KIEN4["Kiên — Lõi GĐ 4 (gemma_auditor.py)"]
        SMART --> AUD["GemmaAuditor.audit_comments()<br/>Batch 8/20 + audit_cache.json"]
        ALLIDX --> AUD
        MCTX -.->|"Bối cảnh 11 trường"| AUD
        AUD --> COMP["GemmaAuditItem + build_model_comparison()"]
    end

    subgraph DUONG5["Dương — GĐ 5 Xuất & Trực quan (pipeline.py + visualization.py + report_html.py)"]
        COMP --> EXP["_export_outputs(): stt 1-1 cha-con<br/>4 CSV 1 dòng snake_case + report.json (14 khóa)"]
        NOISE --> EXP
        EXP --> VIS["dashboard_overview.png + dashboard_models.png<br/>(+ dashboard.png) + report.html (4 SVG, X-Ray)"]
    end
```

### 1.4. Bảng Hợp đồng Dữ liệu (Data Contract) giữa 3 Thành viên

| Bước bàn giao | Bên giao → Bên nhận | Đối tượng / Tệp bàn giao | Cấu trúc & Ràng buộc bắt buộc |
| :--- | :--- | :--- | :--- |
| **GĐ 0 → GĐ 1 / GĐ 2** | Nhật Anh → Kiên & Dương | `TikTokMediaBundle` + `raw_comments.csv` | `raw_comments.csv` đủ **11 cột**; trên dòng reply, `comment_id` để trống, ID trả lời nằm ở `reply_id` và giữ `parent_comment_id`; `load_comments_dataframe()` tự ép `str` cho ID 19 chữ số chống lỗi tràn/mất số cuối của Excel/Pandas. |
| **GĐ 1 → GĐ 2 / GĐ 3 / GĐ 4** | Kiên → Nhật Anh, Kiên & Dương | `MediaAnalysisResult` (`media_context.json`) | **17 trường** (11 trường Evidence-First + metadata kỹ thuật). Lưu cache tại `data/<post_id>/media_context.json` để các lần chạy lại (`--engine classical`, `--ai-audit`) không tốn tiền/VRAM gọi lại VLM & Whisper. |
| **GĐ 2 → GĐ 3** | Nhật Anh → Kiên | `list[PreprocessedComment]` + `filter_reasons` | Mỗi đối tượng có **13 trường**: phân tách `cleaned_text` (cho ViSoBERT/RoBERTa/Gemma) và `segmented_text` có `_` nối từ ghép từ `underthesea` (cho PhoBERT & Classical ML), kèm `is_on_topic`, `context_relevance`, `matched_video_terms`, `has_sarcasm_signal`. |
| **GĐ 3 → GĐ 4 / GĐ 5** | Kiên → Dương & Kiên | `list[AnalyzedComment]` + `summary` dict | Giữ nguyên cực tính/cảm xúc/điểm `[-1.0, +1.0]` và độ tự tin `polarity_confidence`; gắn cờ `needs_audit` & `needs_review`; thống kê `confidence_distribution`, `on_topic_summary`, `model_timings_sec`, `classical_ml_benchmark` rút gọn. |
| **GĐ 4 → GĐ 5** | Kiên ↔ Dương | `list[GemmaAuditItem]` + `model_comparison` + `ai_audit_verdict` | **Không ghi đè** `polarity_label` / `emotion_label` của GĐ 3; xuất song song nhóm cột `ai_*` trung lập nhà cung cấp (`ai_audited`, `ai_polarity`...) và `gemma_total` để `visualization.py` biết khi nào chỉ chấm tập con (`0 < gemma_total < total_valid`). |

---

## 2. Thành viên 1: `2321050002` – Dương Trần Nhật Anh *(Giai đoạn 0 & Giai đoạn 2 + Hỗ trợ `pipeline.py`)*

### 2.1. Giai đoạn 0 — Thu thập bền vững & Gom luồng hội thoại ([`src/ingestion/tiktok_collector.py`](src/ingestion/tiktok_collector.py), 2.397 dòng)

#### Kiến trúc luồng xử lý bên trong
1. **Giải quyết URL & Định danh (`extract_post_id`, `_resolve_short_url`):** Hỗ trợ cả link đầy đủ (`/video/<id>`, `/photo/<id>`) lẫn link rút gọn (`vt.tiktok.com`, `vm.tiktok.com`). Nếu gặp dạng URL lạ không trích được ID số 19 chữ số, tạo mã băm `post_<hash>` để thư mục `data/<post_id>/` luôn hợp lệ.
2. **Nhánh tải Video (`_build_ytdlp_options`, `download_tiktok_media`):** Kiểm tra `shutil.which("ffmpeg")`. Nếu máy chưa cài FFmpeg (rất phổ biến trên Windows sinh viên), tự động hạ sang định dạng MP4 đã ghép sẵn âm thanh (`b[ext=mp4]/best[ext=mp4]/b`) thay vì ép tải luồng tách rời gây crash.
3. **Nhánh tải Photo Mode 2 tầng (`_try_fetch_photo_post_http`, fallback Edge):** Tầng 1 gửi HTTP phân tích JSON nhúng `__UNIVERSAL_DATA_FOR_REHYDRATION__` / `SIGI_STATE` để tải ảnh nhanh không cần mở trình duyệt. Nếu thất bại, Tầng 2 dùng Playwright bắt `/api/item/detail/` + DOM và **gộp luôn** việc tải ảnh + crawl comment trong **1 lần mở trình duyệt duy nhất** (`collect_tiktok_post`).
4. **Cơ chế đa trình duyệt & tách profile theo kênh (`_resolve_channel_profile_dir`, `_open_persistent_browser_context`, `_windows_proactor_loop_context`):**
   - Tự thử chuỗi trình duyệt theo máy người dùng (`msedge → chrome → chromium` hoặc tùy chọn) thay vì khóa cứng 1 trình duyệt.
   - Lưu cookie/phiên đăng nhập lâu dài vào `.browser_profile/tiktok_edge` (và tự tách thư mục con nếu đổi kênh trình duyệt) để **không dính lỗi khóa lock/token** khi mở Edge rồi lại mở Chrome.
   - Dùng `_windows_proactor_loop_context()` đảm bảo Playwright bất đồng bộ chạy an toàn trên Windows/Jupyter mà không làm hỏng event loop hiện tại của notebook.
5. **Chống chặn & Rate-limit (`_dismiss_tiktok_login_modal`, `_has_loaded_comments_in_dom`, `_try_open_comments_panel`, `_has_blocking_captcha_or_login`, `_scroll_and_collect_comments_on_page`):**
   - Tự động đóng hộp thoại mời đăng nhập, kiểm tra DOM đã hiện bình luận chưa, chủ động bấm mở khung bình luận nếu đang thu gọn.
   - Áp dụng **nhịp chờ tự nhiên `min_dwell = random.uniform(0.85, 1.35)` giây** và `max_wait_sec = 5.0` thay cho cuộn liên hoàn quá nhanh (tránh bị TikTok rate-limit rớt API), chỉ tạm dừng yêu cầu người dùng can thiệp khi `_has_blocking_captcha_or_login()` xác nhận thực sự bị Captcha/login chặn.
6. **Bóc API bình luận & Gom luồng cha–con (`_classify_comment_api_url`, `_process_comment_api_response`, `_parse_comment_items`, `_expand_visible_replies`, `_sort_comment_rows_by_likes`):**
   - Bắt trực tiếp gói JSON từ `/api/comment/list/` (kể cả `reply_comment` xem trước) và `/api/comment/list/reply/` bất kể có dấu `/` trước `?` hay không; giới hạn số lần bấm mở reply mỗi cuộn (`max_clicks_per_scroll = 3` hoặc `4` khi mở rộng sâu) kèm theo dõi stall tránh kẹt vòng lặp vô hạn.
   - Mặc định thu thập `max_comments = 500`, `include_replies = True`, `max_replies_per_comment = 3`.
   - Khi xuất `raw_comments.csv` (**11 cột**): bình luận chính sắp theo `likes` giảm dần; các reply có cùng `parent_comment_id` được gom ngay bên dưới bình luận cha, đồng thời trên dòng reply **`comment_id` được để trống và ID reply đặt vào `reply_id`** (reply mồ côi xếp cuối theo `likes` giảm dần).

#### Vì sao thiết kế như vậy?
- **Tách `comment_id` và `reply_id`:** Nếu gộp chung 1 cột ID, ở Excel/Pandas rất khó phân biệt ngay đâu là ID bình luận gốc và đâu là ID phản hồi con, hoặc dễ làm mất cấu trúc cây cha–con khi sort lại theo `likes`. Khi cần đọc lại file cũ (10 hoặc 12 cột), `load_comments_dataframe()` vẫn tương thích ngược 100% và ép kiểu `str` cho ID 19 chữ số (vì `float64` của Pandas chỉ chính xác 15–16 chữ số có nghĩa, làm tròn mất 3 số cuối của TikTok ID).

---

### 2.2. Giai đoạn 2 — Tiền xử lý NLP & Bộ lọc nhiễu 7 tầng ([`src/preprocessing/text_cleaner.py`](src/preprocessing/text_cleaner.py), 1.164 dòng)

#### Kiến trúc luồng xử lý bên trong
1. **Chuẩn hóa văn bản mạng xã hội (`normalize_tiktok_emojis`, `clean_comment_text`):**
   - Quy đổi **23 mã emoji dạng chữ** đặc trưng của TikTok trong `TIKTOK_TEXT_EMOJI_MAP` (ví dụ `[Cười chảy nước mắt]` → `😂`, `[Khóc]` → `😭`, `[Yêu]` → `❤️`, `[Nổi giận]` → `😡`) về Unicode chuẩn để giữ trọn sắc thái cho cả Lexicon, Char-TF-IDF lẫn Transformer.
   - Chuẩn hóa **38 từ teencode tiếng Việt an toàn** (`ko`/`k`/`kh`/`hok` → `không`, `dc`/`đc` → `được`, `mn` → `mọi người`, `tr` → `trời`...). **Cố ý giữ nguyên** các từ ngắn dễ nhập nhằng ngữ cảnh như `bt` (*bình thường* hay *biết*), `v` (*vậy* hay chữ *v*), `t` (*tao* hay *tôi* hay tên biến).
2. **Nhận diện ngôn ngữ lai 4 tầng (`detect_language`):**
   - *Tầng 1:* Có ký tự ngoài Latin (Nga Cyrillic, Trung, Nhật, Hàn, Thái, Ả Rập...) → gán thẳng `other`.
   - *Tầng 2:* Có ký tự đặc trưng hoặc từ chức năng của Tây Ban Nha / Bồ Đào Nha / Pháp (`ñ`, `¿`, `ã`, `õ`, `não`, `você`, `también`, `muy`...) nhưng không có dấu riêng tiếng Việt → `other` (tránh nhầm sang tiếng Anh vì dùng chung chữ Latin).
   - *Tầng 3:* Có ký tự/thanh điệu đặc thù tiếng Việt (`ă, â, đ, ê, ô, ơ, ư`, thanh hỏi/ngã/nặng...) hoặc tối thiểu 2 từ chức năng tiếng Việt → `vi`.
   - *Tầng 4:* Văn bản ASCII/chữ cái còn lại hoặc có từ chức năng tiếng Anh → `en`.
3. **Bộ lọc nhiễu 7 tầng có bảo vệ thực thể video (`_detect_filter_reason`, `_is_name_only_comment`, `_extract_media_context_profile`):**
   - 7 mã lọc chuẩn: `FILTERED_EMPTY`, `FILTERED_UNSUPPORTED_LANG`, `FILTERED_URL_OR_SYMBOL`, `FILTERED_TAG_FRIEND`, `FILTERED_NAME_ONLY`, `FILTERED_SPAM_AD`, `FILTERED_MEANINGLESS`.
   - **Cơ chế bảo vệ thực thể video:** Trước khi chạy bộ lọc `FILTERED_NAME_ONLY` (dùng `underthesea.pos_tag` `Np` + `underthesea.ner` `PER`) và `FILTERED_MEANINGLESS`, hàm `_extract_media_context_profile()` trích toàn bộ thực thể/từ khóa từ `media_context.json` (tên nhân vật, sản phẩm, bộ phim, địa danh...). Nếu bình luận nhắc tới thực thể của video (hoặc là cụm nhấn mạnh `ALL-CAPS` như `"HOLY TRANSITION"`), bộ lọc **giữ lại** thay vì xóa nhầm như tên người lạ.
4. **Tách từ ghép, Từ khóa TF-IDF & Độ bám sát video (`_safe_word_tokenize`, `extract_keywords_tfidf`, `_score_context_relevance`):**
   - Dùng `underthesea.word_tokenize(..., format="text")` nối từ ghép tiếng Việt bằng `_` (ví dụ `phong_kiến`, `dễ_thương`, `không_thích`) làm đầu vào bắt buộc cho **PhoBERT** và **Classical ML**; đồng thời vẫn giữ `cleaned_text` (chưa nối `_`) cho **ViSoBERT**, **Twitter-RoBERTa**, **DistilRoBERTa** và **AI Audit**.
   - Tính điểm bám sát video trong `PreprocessedComment`:
     $$\text{context\_relevance} = \min\!\Big(1.0,\; \max\!\big(0.0,\; \text{cos\_sim} \times 1.8 + \min(0.60,\; 0.25 \times |\text{matched\_video\_terms}|)\big)\Big)$$
     Và gắn cờ `is_on_topic = bool(matched_video_terms) or (context_relevance >= 0.12)`.

#### Vì sao thiết kế như vậy?
- Trên thực nghiệm TikTok, bình luận nhiễu (tag bạn bè, tiếng nước ngoài, spam, emoji trơ) thường chiếm **15%–40%**. Nếu không lọc trước, TF-IDF từ khóa sẽ toàn rác (`@username`, `fyp`, `para`), và tỷ lệ `NEU` bị thổi phồng giả tạo. Ngược lại, nếu lọc tên riêng một cách mù quáng mà không đối chiếu `media_context.json`, những câu như `"Lan Ngọc"`, `"New York"`, `"Hamster"` bình luận trực tiếp về nhân vật/chủ thể trong video sẽ bị vứt bỏ oan.

---

### 2.3. Vai trò hỗ trợ `pipeline.py` của Nhật Anh
- Phối hợp với Ngô Hoàng Dương nối tham số thu thập (`max_comments`, `include_replies`, `max_replies_per_comment`, `crawl_user_data_dir`, `crawl_use_persistent_profile`) từ CLI/`main.ipynb` vào `collect_tiktok_post()` tại **GĐ 0**, và đảm bảo toàn bộ `PreprocessedComment` + `noise_summary` + `keywords_tfidf` được truyền đồng bộ sang GĐ 3 và GĐ 5.

---

### 2.4. Bộ Câu hỏi Vấn đáp Giả định (Q&A) cho Dương Trần Nhật Anh

1. **Hỏi:** *Tại sao Giai đoạn 0 vừa dùng `yt-dlp`, vừa dùng HTTP JSON, vừa mở trình duyệt Playwright; sao không dùng luôn 1 API cho gọn?*  
   **Đáp:** `yt-dlp` tối ưu để tải video MP4 (và tự chọn luồng ghép sẵn khi máy không có FFmpeg), nhưng không tải được bài đăng dạng trượt ảnh (Photo Mode) hay cây bình luận kèm reply của TikTok. Với Photo Mode, nhánh HTTP (`__UNIVERSAL_DATA_FOR_REHYDRATION__`) chạy rất nhanh; chỉ khi bị chặn mới hạ xuống Playwright Edge và gộp luôn việc tải ảnh + crawl comment trong 1 cửa sổ để tiết kiệm thời gian và tránh mở trình duyệt 2 lần.

2. **Hỏi:** *Khi crawl bằng Playwright, làm sao tránh bị TikTok bắt đăng nhập hoặc khóa vì gửi quá nhiều yêu cầu, và tại sao phải tách thư mục profile theo từng trình duyệt?*  
   **Đáp:** Hệ thống dùng persistent context mặc định tại `.browser_profile/tiktok_edge` để giữ cookie qua các lần chạy, tự đóng modal đăng nhập (`_dismiss_tiktok_login_modal`), kiểm tra CAPTCHA/login chặn (`_has_blocking_captcha_or_login`) và dùng nhịp cuộn tự nhiên `0.85–1.35` giây thay vì cuộn dồn dập. Hàm `_resolve_channel_profile_dir()` tách thư mục profile riêng cho Edge, Chrome và Chromium vì các trình duyệt nhân Chromium dùng chung 1 thư mục sẽ xung đột tệp khóa (lock) và token phiên.

3. **Hỏi:** *Làm sao đảm bảo trong `raw_comments.csv` các ID bình luận 19 chữ số không bị hỏng và giữ được cấu trúc bình luận cha–con?*  
   **Đáp:** TikTok dùng ID nguyên 64-bit dài 19 chữ số; nếu để Pandas tự đoán kiểu số thực `float64`, 3 chữ số cuối sẽ bị làm tròn thành `000`. Hàm `load_comments_dataframe()` ép đọc các cột ID dưới dạng chuỗi `str`. Khi ghi `raw_comments.csv`, bình luận cha xếp theo `likes` giảm dần, reply gom ngay dưới cha dựa vào `parent_comment_id`, với `comment_id` để trống trên dòng reply và ID reply lưu riêng ở cột `reply_id`.

4. **Hỏi:** *Hệ thống chỉ hỗ trợ Việt–Anh, vậy câu tiếng Tây Ban Nha hay Bồ Đào Nha đều dùng chữ cái Latin giống tiếng Anh, làm sao không nhận nhầm?*  
   **Đáp:** Hàm `detect_language()` chạy kiểm tra 4 tầng: tầng 1 loại ngay chữ ngoài Latin (Hàn, Nhật, Trung, Nga, Thái); tầng 2 kiểm tra ký tự và từ chức năng đặc trưng của Tây Ban Nha/Bồ Đào Nha/Pháp (`ñ`, `¿`, `ã`, `não`, `você`, `muy`, `también`...) trước khi xét tiếng Anh; tầng 3 mới xét dấu riêng tiếng Việt (`ă, â, đ, ê, ô, ơ, ư` và thanh điệu); tầng 4 mới gán `en`. Nhờ thứ tự này, bình luận Tây Ban Nha/Bồ Đào Nha bị tách chính xác ra nhánh `other`.

5. **Hỏi:** *Tại sao trong `clean_comment_text()` chỉ thay 38 từ teencode "an toàn" mà không thay hết mọi từ viết tắt phổ biến?*  
   **Đáp:** Thay mù quáng các từ viết tắt đa nghĩa như `bt` (*bình thường* hay *biết*), `v` (*vậy* hay chữ cái) hoặc `t` (*tao* hay *tôi*) sẽ làm sai nghĩa câu hoặc phá hỏng từ tiếng Anh viết tắt lẫn trong câu. Do đó, nhóm chỉ chuẩn hóa 38 teencode đơn nghĩa như `ko/k/hok -> không`, `dc/đc -> được`, `mn -> mọi người`.

6. **Hỏi:** *Tại sao cần giữ hai phiên bản văn bản song song là `cleaned_text` và `segmented_text`?*  
   **Đáp:** PhoBERT và tập dữ liệu huấn luyện Classical ML tiếng Việt được tách từ ghép sẵn bằng dấu gạch dưới (`phong_kiến`, `cầu_hôn`), nên cần `segmented_text` từ `underthesea.word_tokenize`. Ngược lại, ViSoBERT, Twitter-RoBERTa, DistilRoBERTa và mô hình VLM Gemma/Gemini huấn luyện trên văn bản tự nhiên có dấu cách, nên đưa chuỗi có dấu `_` vào sẽ làm vỡ token (OOV/subword).

7. **Hỏi:** *Nếu người dùng bình luận đúng 1–2 từ là tên nhân vật hoặc chủ thể trong video (ví dụ tên diễn viên hay `"Hamster"`), bộ lọc `FILTERED_NAME_ONLY` có xóa nhầm không?*  
   **Đáp:** Không, nhờ cơ chế bảo vệ 3 lớp: (1) nạp hồ sơ thực thể và từ khóa từ `media_context.json` (GĐ 1) qua `_extract_media_context_profile()` để miễn lọc mọi cụm khớp thực thể video; (2) bỏ qua chuỗi `ALL-CAPS` nhấn mạnh kiểu mạng xã hội; (3) chỉ kích hoạt lọc tên riêng với cụm từ 2 từ trở lên không chứa từ cảm xúc.

---

## 3. Thành viên 2: `2321050014` – Đỗ Trung Kiên – Trưởng nhóm *(Giai đoạn 1, Giai đoạn 3, Lõi Giai đoạn 4 + Hỗ trợ `pipeline.py`)*

### 3.1. Lớp kết nối AI dùng chung & Hạ tầng Local AI ([`src/models/llm_client.py`](src/models/llm_client.py), 696 dòng + `AI_Local/gemma4-e2b/`)

#### Kiến trúc & Cơ chế hoạt động
1. **Hạ tầng Local AI tối ưu 4 GB VRAM (`AI_Local/gemma4-e2b/`):**
   - `docker-compose.yml` cấu hình `OLLAMA_FLASH_ATTENTION=1`, lượng tử hóa bộ nhớ đệm ngữ cảnh `OLLAMA_KV_CACHE_TYPE=q8_0` (giảm ~40% VRAM), `OLLAMA_MAX_LOADED_MODELS=1` (cấm nạp chồng mô hình), `OLLAMA_KEEP_ALIVE=10m`.
   - `Modelfile` build `gemma4-e2b-opt` từ `gemma4:e2b` với `num_ctx 16384`, `num_gpu 99`; khi chạy pipeline ở GĐ 1 và GĐ 4, mã Python ghi đè `temperature=0.1`, `think=False`, `repeat_penalty=1.05` và ép `format=<JSON_Schema>`.
2. **Dual-Provider `LLMClient` với chuỗi 6 model dự phòng Google Gemini & `.env` Hot-Reload:**
   - Khi `check_ready()` chạy: ưu tiên kiểm tra Ollama cục bộ (`GET /api/tags` khớp tag `gemma4-e2b-opt`); nếu Ollama chưa chạy hoặc mất kết nối `ConnectionError` giữa chừng, tự động chuyển sang Google Gemini API bằng `GEMINI_API_KEY` trong `.env`.
   - **Chuỗi fallback 6 model mặc định (`DEFAULT_GEMINI_FALLBACK_MODELS`):**
     `gemini-2.5-flash` → `gemini-2.5-flash-lite` → `gemini-3.5-flash-lite` → `gemini-3.5-flash` → `gemini-3.8-flash` → `gemini-flash-latest`.
   - **Xử lý mã lỗi HTTP thông minh:**
     - `400`, `401`, `403`: Dừng ngay lập tức (sai API key/quyền, không thử vô ích).
     - `404`: Nhảy ngay sang model kế tiếp (nếu cả 6 model đều `404`, tự gọi `_list_available_gemini_flash_models()` gợi ý model khả dụng trên key).
     - `{429, 500, 502, 503, 504}` hoặc Timeout/Mạng: Retry tại chỗ với exponential backoff `min(8.0, 2**attempt)` (hoặc tôn trọng header `Retry-After` giới hạn `[1.0, 8.0]s`), sau đó chuyển tiếp model dự phòng.
   - **`.env` Hot-Reload trong Jupyter (`load_project_env`):** Duy trì tập khóa `_DOTENV_MANAGED_KEYS` để cập nhật giá trị mới hoặc xóa khóa vừa gỡ khỏi `.env` ở lần chạy cell tiếp theo **mà không cần Restart Kernel**.

---

### 3.2. Giai đoạn 1 — Hiểu ngữ cảnh đa phương thức ([`src/models/media_context.py`](src/models/media_context.py), 1.201 dòng)

#### Kiến trúc luồng xử lý bên trong
1. **Chạy song song trích khung hình & chép lời (`ThreadPoolExecutor(max_workers=2)`):**
   - Nhánh 1 (`_extract_video_frames_internal`): Rà video bằng OpenCV (bỏ 3% đầu fade-in và 5% cuối outro), đọc mốc thời gian thực `CAP_PROP_POS_MSEC`, đóng dấu nhãn góc ảnh `F1 00:02` sau khi resize để AI đối chiếu diễn biến theo thời gian. Nếu seek thất bại (video VFR), rơi xuống `_read_video_sequential_safe()` đọc tuần tự và resize ngay trong luồng để không tràn RAM.
   - Nhánh 2 (`_decode_audio_16k_mono` + `transcribe_audio`): Dùng **PyAV (`av`)** giải mã âm thanh trực tiếp trong RAM về `16.000 Hz` mono không cần FFmpeg, mồi caption đã lọc sạch `#/@/URL` qua `_clean_whisper_prompt()` cho `Faster-Whisper small`, lọc khoảng lặng `vad_filter=True` và `no_speech_prob < 0.7`, xuất lời thoại kèm mốc thời gian `[MM:SS-MM:SS]`.
2. **Lấy mẫu khung hình động `max_frames="auto"` & lọc khung đen/trùng (`_resolve_video_sampling_plan`, `_filter_video_frames`):**
   - Dựa vào thời lượng video, lời thoại và provider đang chạy (`local` vs `google`):
     - Video `<= 45s` lấy `8` khung; `<= 90s` lấy `10`; `<= 180s` lấy `12` (Local) / `16` (Google); `> 180s` lấy tối đa `16` (Local, tự hạ kích thước từ `512px` về `DEFAULT_LOCAL_HIGH_FRAME_SIZE = 448px` để giữ vừa `num_ctx=16384`) hoặc `24` (Google).
     - Nếu video gần như không có lời thoại (`len(transcript) < SILENT_TRANSCRIPT_CHAR_THRESHOLD = 30` ký tự), tự cộng thêm `+4` khung hình (không vượt trần `16`/`24`) vì nội dung khi đó nằm hoàn toàn ở hình ảnh/chữ trên màn hình.
   - **Lọc khung đen & trùng (`_filter_video_frames`):** Loại khung có độ sáng trung bình `mean < blank_mean_threshold (12.0)`, và loại khung gần giống hệt khung trước đó có sai khác trung bình L1 `< dup_l1_threshold (3.5)` (chỉ kích hoạt nếu sau lọc vẫn còn tối thiểu 3 khung).
   - **Photo Mode 2-pass (`_extract_slideshow_two_pass_notes`):** Khi bài đăng ảnh có `> 8` slide, Pass 1 đọc OCR/nội dung theo lô 4 ảnh, Pass 2 tổng hợp cùng ảnh đại diện để không mất chữ trên slide.
3. **Ép khuôn JSON 11 trường Evidence-First (`MEDIA_RESPONSE_SCHEMA`) & Xả tài nguyên:**
   - Yêu cầu VLM điền **3 trường bằng chứng trước** (`chu_tren_man_hinh`, `dien_bien_hinh_anh`, `chi_tiet_va_luan_diem`) → `tom_tat_ngan` → 7 trường phân loại (`chu_de_chinh`, `muc_dich_chinh`, `quan_diem_noi_dung`, `doi_tuong_chinh`, `sac_thai_noi_dung`, `tu_khoa`, `luu_y_danh_gia_comment`) — tổng **17 trường** trong `MediaAnalysisResult` lưu ra `data/<post_id>/media_context.json`.
   - Ngay khi xong GĐ 1, gọi `unload_ollama_model()` (`keep_alive=0`) và `unload_whisper_model()` (`gc.collect()`) để trả lại 100% VRAM & RAM cho GĐ 3.

#### Vì sao thiết kế như vậy?
- Ép VLM điền **bằng chứng nhìn thấy trước (`chu_tren_man_hinh`, `dien_bien_hinh_anh`) rồi mới kết luận chủ đề/sắc thái** giúp triệt tiêu hiện tượng mô hình 2B "đoán mò" chỉ dựa trên caption ngắn của TikTok. Đồng thời, lưu cứng `media_context.json` biến GĐ 1 thành bước chạy 1 lần tái sử dụng mãi cho GĐ 2, GĐ 3 và GĐ 4.

---

### 3.3. Lớp tự động tương thích đa máy ([`src/runtime_profile.py`](src/runtime_profile.py), 293 dòng)

`detect_runtime_profile()` tự khảo sát HĐH, CPU, RAM và GPU/MPS để chọn cấu hình tối ưu mà không cần sửa tay code:

| Hồ sơ phát hiện | Cấu hình GĐ 3 (Transformer) | Cấu hình GĐ 1 (Whisper) | Cơ chế tự hạ cấp an toàn |
| :--- | :--- | :--- | :--- |
| **CUDA VRAM $\ge 6$ GB** | `CUDA FP16`, `batch_size=64`, không cần offload | `cuda / float16`, `ml_train_workers` tới 4 | Hạ batch hoặc chuyển CPU nếu gặp lỗi OOM |
| **CUDA VRAM `3–5.99` GB** *(RTX 3050 4 GB)* | `CUDA FP16` + **`dl_sequential_offload=True`** (`batch=32`): nạp từng model lên GPU xong đẩy về CPU + `empty_cache()` | `cuda / int8_float16`, `beam_size=2` | Tự thử giảm lô `32 → 16 → 8` hoặc fallback CPU nếu thiếu VRAM/cuDNN |
| **Apple Silicon (`mps`)** | `mps` (`FP32` an toàn), `batch_size=32` | `cpu / int8` | Tự xử lý toán tử MPS chưa hỗ trợ trên CPU |
| **CPU / VRAM `< 2.5` GB** | `cpu` (`batch=32` nếu RAM $\ge 12$ GB, else `16`), tùy chọn `--cpu-quantize` INT8 | `cpu / int8`, giảm `ml_train_workers=1` nếu RAM `< 8` GB | Chạy ổn định trên mọi laptop không có GPU |

---

### 3.4. Giai đoạn 3 — Lõi phân tích 3 tầng song ngữ ([`classical_ml.py`](src/models/classical_ml.py), 3.019 dòng & [`sentiment_engine.py`](src/models/sentiment_engine.py), 1.466 dòng)

*(Phần chứng minh toán học đầy đủ cho 10+1 Polarity, 6+1 Emotion, toàn bộ 15 công thức đặc trưng MXH và 2 ví dụ truy vết số học xem chi tiết tại [STAGE3_DEEP_DIVE.md](STAGE3_DEEP_DIVE.md).)*

1. **Tầng 2 — Classical ML v4 (`classical_ml.py`) & Cache tách lớp:**
   - **Feature Engineering 3 nhánh:** `Word TF-IDF (1–3, max 35k)` + `Char-WB TF-IDF (3–5, max 30k)` + `15 Social Features` phi âm $\in [0, 1]$ (đảm bảo $\ge 0$ để `MultinomialNB`/`ComplementNB` không lỗi). Riêng 3 mô hình phi tuyến/cây dùng chung 1 bộ nén `_SharedSVDSocialTransformer(96, float32)`.
   - **Tách bộ đệm v4 (`schema_version = 4`):** Tách `polarity_core.joblib` (**Core Top-5**: `tfidf_lr`, `tfidf_ridge`, `tfidf_sgd`, `tfidf_svm`, `tfidf_nbsvm` + **Smart OOF Meta-Ensemble `ml_ensemble`**) chỉ nặng **`14,60 MB (VI)` / `15,95 MB (EN)`** (nạp **`0,45–0,47s`**, nhanh **6–11 lần** và nhẹ hơn **~91%** so với tệp đơn ~150–185 MB trước đây). Chỉ khi bật `--full-models` mới nạp thêm `polarity_extended.joblib` (đủ 4 họ **10+1 Polarity**) và `emotion_ml_model.joblib` (**6+1 Emotion**).
   - **Smart OOF Meta-Ensemble (`_fit_oof_ensemble`):** Dùng 3-fold StratifiedKFold so sánh trực tiếp OOF Macro-F1 giữa *Stacking LogisticRegression* và *Top-4 Soft-Vote* để chọn bộ tổng hợp tốt nhất không rò rỉ dữ liệu. Trên tập test độc lập: `ml_ensemble` đạt **`Acc 0,6520 / Macro-F1 0,6519` (VI)** và **`Acc 0,6340 / Macro-F1 0,6334` (EN)**.
2. **Tầng 3 — Từ điển & Luật Song ngữ (`BilingualLexiconScorer`):** Chấm điểm theo cửa sổ phủ định 2 từ trước, từ tăng/giảm cường độ (`1.35x` / `0.70x`), chuẩn hóa kéo dài ký tự và xử lý cấu trúc leo thang tiếng Việt (*"thù luôn chứ không ghét nữa"*).
3. **Tầng 1 — 5 Mô hình Học sâu Transformer & Tối ưu thực thi (`sentiment_engine.py`):**
   - Nhánh VI: `wonrax/phobert-base-vietnamese-sentiment`, `5CD-AI/Vietnamese-Sentiment-visobert`, `visolex/phobert-emotion`. Nhánh EN: `cardiffnlp/twitter-roberta-base-sentiment-latest`, `j-hartmann/emotion-english-distilroberta-base`.
   - **4 tối ưu tốc độ:** (1) `RuntimeProfile` FP16 tuần tự trên GPU 4 GB; (2) khử trùng lặp chuỗi đầu vào trước khi chạy Transformer; (3) sắp theo độ dài câu để giảm padding rác; (4) **Tail skip (`--min-dl-lang-count 5`)** — bỏ qua nạp Transformer cho ngôn ngữ thiểu số `< 5` câu (ví dụ 3 câu EN trong video VI: tiết kiệm từ `6,33s` xuống `0,00s`).
4. **Hợp nhất Confidence-Weighted Ensemble, 4 Luật Hậu xử lý & Thang điểm tách biên:**
   - Trọng số nền: VI (`0.40 PhoBERT + 0.20 ViSoBERT + 0.25 ML-Ens + 0.15 Lexicon`), EN (`0.60 Twitter-RoBERTa + 0.25 ML-Ens + 0.15 Lexicon`), chế độ `classical` (`0.85 ML-Ens + 0.15 Lexicon`). Mỗi nhánh được nhân với hệ số sắc nét theo độ tự tin:
     $$\text{sharpness} = \text{clip}\big(0.55 + (p_{(1)} - p_{(2)}),\; 0.35,\; 1.35\big)$$
   - Sau bước **Norm #1** và cộng tín hiệu từ khóa cảm xúc (`_apply_emotion_cues`), áp dụng **4 luật hậu xử lý**: (1) Bảo vệ câu khen/đồng cảm nhắc tới thực thể video mang sắc thái sợ/buồn; (2) Giảm phạt tiêu cực cho câu cười trêu vui; (3) Hiệu chỉnh câu phản bác/bênh vực; (4) Đồng bộ Emotion tiêu cực mạnh với Lexicon `NEG`.
   - Quy đổi thang điểm `compute_polarity_score()` có khoảng cách biên rõ ràng: **`NEG ∈ [-1.00, -0.16]`**, **`NEU ∈ [-0.14, +0.14]`**, **`POS ∈ [+0.16, +1.00]`**, bảo đảm nhất quán 100% giữa nhãn và điểm số.

---

### 3.5. Lõi Giai đoạn 4 — AI Đối chiếu Độc lập ([`src/models/gemma_auditor.py`](src/models/gemma_auditor.py), 1.068 dòng)

1. **Nguyên tắc độc lập:** AI GĐ 4 chấm độc lập cực tính, 7 cảm xúc và `is_sarcasm` theo **lô 8 câu** (Local Ollama, `max_workers=1`) hoặc **lô 20 câu** (Gemini API, chạy song song `ThreadPoolExecutor(max_workers=4)`), luôn truyền kèm tóm tắt ngữ cảnh 11 trường từ GĐ 1 và ghi lý do tiếng Việt ngắn gọn (`ai_reason`). **Không bao giờ sửa ngược nhãn thực tế GĐ 3.**
2. **Đệm chống trùng lặp (`audit_cache.json`):** Khóa cache dựa trên nội dung chuẩn hóa (`_normalize_audit_text`), ngữ cảnh video và model AI; hàm `_save_audit_cache_atomic()` ghi qua tệp tạm rồi replace nguyên tử để tránh hỏng JSON nếu dừng giữa chừng.
3. **Bảng đối chiếu (`build_model_comparison`):** Tính `POS/NEU/NEG (%)`, thời gian chạy riêng từng mô hình, và nếu có dữ liệu AI Audit sẽ tính **3 chỉ số định lượng** (`agreement_vs_ai_pct`, `macro_f1_vs_ai`, `cohen_kappa_vs_ai`).

---

### 3.6. Bộ Câu hỏi Vấn đáp Giả định (Q&A) cho Đỗ Trung Kiên (Trưởng nhóm)

1. **Hỏi (Kiến trúc tổng thể):** *Tại sao nhóm không dùng Gemma 4 hay Gemini chấm thẳng 100% bình luận ngay từ đầu mà lại xây phức tạp thành 3 tầng + 2 đầu AI?*  
   **Đáp:** Dùng VLM/LLM chấm toàn bộ vừa chậm (219,9 giây cho 152 câu trên RTX 3050), tốn chi phí/quota API khi crawl 500–2.000 câu, vừa thiếu tính lặp lại xác định và khó phân tích lỗi. Đặt VLM ở **Đầu vào** giúp trích ngữ cảnh video một lần (`media_context.json`), đặt lõi **3 tầng minh bạch** ở giữa giúp phân tích tốc độ cao (`4,12–5,81s` trên GPU hoặc `11,35s` trên CPU), còn AI **Đầu ra** chỉ tùy chọn kiểm chứng rủi ro theo phương pháp *LLM-as-a-Judge*.

2. **Hỏi (`media_context.py`):** *Vì sao `max_frames="auto"` và phải lọc khung đen/khung trùng trong Giai đoạn 1?*  
   **Đáp:** Video 12 giây và video 4 phút không nên dùng chung 1 ngân sách 8 khung hình cứng, và video không có lời thoại (`< 30` ký tự transcript) cần thêm khung hình (`+4`) để đọc chữ trên màn hình. Tuy nhiên, nếu lấy nhiều khung mà video có đoạn fade đen (`mean < 12.0`) hoặc cảnh đứng yên giống nhau (`L1 diff < 3.5`), đưa vào VLM vừa lãng phí token vừa có thể vượt `num_ctx=16384`. Do đó khi lên 16 khung trên Local, hệ thống đồng thời hạ cạnh khung từ `512px` về `448px` và lọc đen/trùng trước khi gửi.

3. **Hỏi (`llm_client.py`):** *Cơ chế fallback từ Local Ollama sang Gemini API xử lý thế nào khi hết quota (429) hoặc model ngừng hỗ trợ (404)?*  
   **Đáp:** `LLMClient` ưu tiên Ollama cục bộ. Nếu Ollama tắt hoặc đứt kết nối, chuyển sang chuỗi **6 model Gemini** (`gemini-2.5-flash` đến `gemini-flash-latest`). Gặp `401/403` do sai API key sẽ dừng ngay; gặp `404` nhảy thẳng sang model sau; gặp `429` hoặc `5xx` sẽ retry có giãn cách lũy tiến (tối đa `8s` hoặc theo `Retry-After`) rồi mới sang model kế tiếp, giúp pipeline không bao giờ chết giữa chừng khi đang chấm lô.

4. **Hỏi (`runtime_profile.py`):** *Laptop chỉ có 4 GB VRAM (RTX 3050) mà chạy cả Gemma 4 E2B, Whisper và 5 Transformer thì làm sao không tràn VRAM (OOM)?*  
   **Đáp:** Nhờ 3 cơ chế phối hợp: (1) Ollama cấu hình `Flash Attention` + `KV Cache q8_0` + `num_ctx=16384` và xả sạch bằng `keep_alive=0` ngay cuối GĐ 1; (2) GĐ 3 dùng `dl_sequential_offload=True` với `FP16`: chỉ nạp **từng** Transformer lên GPU khi suy luận rồi đẩy ngay về CPU và gọi `torch.cuda.empty_cache()`; (3) GĐ 4 chỉ nạp lại Gemma khi GĐ 3 đã dọn sạch VRAM. Nếu máy yếu hơn (`< 2.5` GB VRAM hoặc không có GPU), `RuntimeProfile` tự hạ về CPU/INT8 an toàn.

5. **Hỏi (`classical_ml.py`):** *Tại sao phải tách `polarity_core.joblib` và `polarity_extended.joblib`, và hiệu quả thực tế ra sao?*  
   **Đáp:** Trước đây, một tệp `.joblib` chứa cả 3 bản sao nén SVD giống nhau và các mô hình cây nặng, làm tốn `~150–185 MB/ngôn ngữ` và mất `2,9–5,3s` chỉ để nạp file. Khi tách **Core Top-5 + Smart OOF Meta-Ensemble** vào `polarity_core.joblib` và gom chung 1 bộ `_SharedSVDSocialTransformer(96, float32)` vào `polarity_extended.joblib`, dung lượng mặc định giảm **~91%** xuống còn `14,60 MB (VI)` / `15,95 MB (EN)` và thời gian nạp chỉ còn `0,45–0,47s` (nhanh hơn **6–11 lần**) mà vẫn đạt đỉnh Macro-F1 (`0,6519` VI và `0,6334` EN).

6. **Hỏi (`classical_ml.py`):** *15 đặc trưng mạng xã hội bổ sung có làm thuật toán Naive Bayes bị lỗi xác suất âm không?*  
   **Đáp:** Không, vì toàn bộ 15 đặc trưng trong `_SocialLexiconFeatureTransformer` đều thiết kế phi âm và bị kẹp cứng về đoạn $[0, 1]$ (`np.clip(..., 0.0, 1.0)`), nên tương thích hoàn toàn về mặt toán học với cả `MultinomialNB` và `ComplementNB`.

7. **Hỏi (`sentiment_engine.py`):** *Trong `ViSoBERT` và `PhoBERT`, tại sao không dùng cố định trọng số mà phải nhân thêm `_branch_weight` theo độ tự tin?*  
   **Đáp:** Trên thực nghiệm, `ViSoBERT` đôi khi có xu hướng dự đoán thiên lệch quá mức sang `POS` (`72,30%` trên video `7709458511838612744` dù thực tế nhiều câu chê/trung tính). Cơ chế `_branch_weight` đo khoảng cách giữa xác suất cao nhất và cao nhì `(p0 - p1)` để tính độ sắc nét $\in [0.35, 1.35]$: nhánh nào lưỡng lự (`p0 ≈ p1`) bị giảm tiếng nói, nhánh nào chắc chắn kết hợp `PhoBERT + ML-Ensemble + Lexicon` sẽ áp đảo, giúp Hybrid đạt độ khớp AI cao nhất (`57,24%`).

8. **Hỏi (`sentiment_engine.py`):** *Tại sao dải điểm `compute_polarity_score()` chừa khoảng hở `[-0.16, -0.14]` và `[+0.14, +0.16]` giữa các lớp?*  
   **Đáp:** Để đảm bảo tính tách biệt ranh giới tuyệt đối: mọi câu `NEG` luôn có `polarity_score <= -0.16`, mọi câu `NEU` nằm gọn trong `[-0.14, +0.14]`, và mọi câu `POS` luôn `>= +0.16`. Nhờ đó trên Excel hay Comment X-Ray không bao giờ xảy ra nghịch lý một câu nhãn `POS` lại có điểm thấp hơn hoặc trùng ranh giới với câu nhãn `NEU`.

9. **Hỏi (`gemma_auditor.py`):** *Tại sao phải dùng `audit_cache.json` với cơ chế ghi atomic, và tại sao GĐ 4 không sửa lại nhãn GĐ 3?*  
   **Đáp:** Khi chạy lại cùng 1 video (ví dụ tinh chỉnh biểu đồ hoặc đổi `--engine`), `audit_cache.json` giúp tránh gọi lại LLM tốn thời gian và tiền API. Ghi qua tệp tạm rồi replace nguyên tử giúp tệp cache không bao giờ bị cắt ngang thành JSON lỗi nếu người dùng bấm dừng giữa chừng. Còn việc giữ nguyên kết quả GĐ 3 đảm bảo tính khách quan khoa học: GĐ 4 là "trọng tài đối chiếu độc lập" để đo độ tin cậy của hệ thống lõi, không phải bước che khuyết điểm bằng cách sửa đáp án.

---

## 4. Thành viên 3: `2321050131` – Ngô Hoàng Dương *(Tích hợp Giai đoạn 4, Giai đoạn 5 & Điều phối Pipeline)*

### 4.1. Điều phối đường ống `GĐ 0 → GĐ 5` & Tích hợp GĐ 4 ([`src/pipeline.py`](src/pipeline.py), 2.002 dòng)

#### Kiến trúc luồng điều phối
1. **Tách biệt 3 vùng lưu trữ & 6 mốc `pipeline_stages`:**
   - `data/<post_id>/` (GĐ 0 + GĐ 1 + cache GĐ 4: `video.mp4`/`images/`, `metadata.json`, `raw_comments.csv`, `media_context.json`, `audit_cache.json`).
   - `models/classical_ml/{vi,en}/` (bộ đệm ML v4).
   - `outputs/<run_name>/` (kết quả GĐ 5, tách rời để không ghi đè dữ liệu thô).
   - Theo dõi thời gian & trạng thái (`completed` / `cached` / `skipped` / `failed`) cho cả **6 mốc `GĐ 0 → GĐ 5`**, bao gồm cả timer riêng cho chính `GĐ 5` xuất tệp & biểu đồ.
2. **Tích hợp GĐ 4 an toàn & Bộ chọn mẫu rủi ro thông minh (`_select_smart_audit_indices`):**
   - Mặc định `run_ai_audit=False` để pipeline chạy gọn trong vài giây; khi bật `--ai-audit`, mặc định dùng `audit_scope="uncertain"` thay vì chấm mù quáng toàn bộ.
   - **Công thức chấm điểm rủi ro chọn mẫu:** Mỗi bình luận được cộng điểm rủi ro theo 6 tiêu chí:
     - `needs_audit == True`: `+4` (các mô hình con bất đồng / độ tự tin thấp / có tín hiệu mỉa)
     - `has_sarcasm_signal == True`: `+4`
     - `polarity_confidence < 0.68`: `+3`
     - `context_relevance >= 0.35` và `polarity_label != "NEU"`: `+3` (bình luận bám sát video có thể phụ thuộc ngữ cảnh hình/thoại)
     - `emotion_confidence < 0.55`: `+2`
     - `likes >= 20`: `+2` (bình luận nhiều người quan tâm, tác động lớn tới cái nhìn tổng quan)
   - Chỉ chọn các câu `risk > 0`, sắp theo `(-risk, -likes, idx)`, áp dụng `audit_limit` nếu có, rồi giữ đúng thứ tự gốc.
3. **Chuẩn hóa 4 tệp CSV 1 dòng & `report.json` 14 khóa (`_export_outputs`, `format_final_results_df`, `build_detailed_model_outputs_df`):**
   - Chuyển toàn bộ tiêu đề CSV từ kiểu cũ 2 dòng (lẫn ký tự `%`, `—`) sang **tiêu đề 1 dòng chuẩn `snake_case`** với **giá trị số/boolean thuần túy** để Excel, Pandas, Power BI đọc và vẽ biểu đồ trực tiếp không cần cắt chuỗi.
   - Đồng bộ `stt` **1–1** giữa `final_results.csv` (21 cột lõi / 29 cột khi bật AI Audit), `detailed_model_outputs.csv` (tối đa 54+9 cột, tự ẩn cột mô hình không chạy), và bảng **Comment X-Ray** trong `report.html` theo thứ tự cha `likes` giảm dần + reply kề dưới cha (`_sort_rows_by_likes_desc`).
   - Tên cột GĐ 4 dùng tiền tố **`ai_*`** trung lập nhà cung cấp (thay cho `gemma_*`) để đúng với cả Local Ollama lẫn Google Gemini API.
   - Xuất `filtered_noise.csv` (9 cột kèm lý do tiếng Việt), `model_comparison.csv` (13 hoặc 16 cột), và `report.json` (**14 khóa gốc** gọn nhẹ không nhúng mảng hàng trăm comment thô).

---

### 4.2. Trực quan hóa Dashboard PNG ([`src/visualization.py`](src/visualization.py), 964 dòng)

1. **Tách đôi Dashboard 2×2 thay vì nhồi nhét 1 ảnh:**
   - `plot_overview_dashboard()` → `dashboard_overview.png` (`15.5×10` inch — phục vụ báo cáo/khán giả): (1) Phân bố Cực tính (`POS`/`NEU`/`NEG`), (2) 7 cung bậc cảm xúc, (3) Độ bám sát nội dung video (`On-topic`), (4) Top từ khóa TF-IDF.
   - `plot_models_dashboard()` → `dashboard_models.png` (`16.5×10.8` inch — phục vụ kỹ thuật): (1) Phân bố/So sánh với AI theo tầng, (2) Benchmark Offline Core vs Mở rộng, (3) Tốc độ suy luận **trục Log scale**, (4) **Phân bố Độ tin cậy & Đồng thuận trên Video**.
   - Giữ hàm `plot_sentiment_dashboard()` (`dashboard.png`) để tương thích ngược qua cờ `--save-chart`.
2. **Các tinh chỉnh trực quan hóa khắc phục lỗi thực tế:**
   - **Bảng màu cảm xúc cố định theo ngữ nghĩa (`EMOTION_COLOR_MAP`):** `Enjoyment` = Xanh lá (`#16a34a`), `Surprise` = Vàng cam (`#f59e0b`), `Sadness` = Xanh dương (`#2563eb`), `Fear` = Tím (`#7c3aed`), `Disgust` = Cam đậm (`#ea580c`), `Anger` = Đỏ (`#dc2626`), `Other` = Xám trung tính (`#64748b`). Màu gắn chặt với nhãn chứ không gắn theo thứ tự cột nên không bao giờ đổi màu lung tung giữa các video.
   - **Trục tốc độ Log scale (`_format_log_tick_ms`):** Mô hình Classical ML chạy `1–8 ms` còn Transformer chạy `700–1.300 ms`; trục tuyến tính cũ làm các thanh ML biến mất. Trục log giúp đọc được cả thanh `1ms` lẫn `1.3s`.
   - **Chế độ phần trăm `%` thông minh khi AI Audit chấm tập con:** Nếu `0 < gemma_total < total_valid` (chế độ `uncertain`), ô so sánh Hybrid vs AI tự chuyển từ đếm số lượng sang **tỷ lệ `%`** kèm nhãn `"{pct:.1f}% ({cnt})"` để tránh ngộ nhận sai lệch quy mô mẫu.

---

### 4.3. Báo cáo HTML tương tác 1 tệp tự chứa ([`src/report_html.py`](src/report_html.py), 2.043 dòng)

1. **Triết lý thiết kế "Insight khán giả trước – Kỹ thuật sau":**
   - Người đọc báo cáo muốn thấy ngay bức tranh khán giả trước khi đi vào công thức và thông số mô hình. Vì vậy `report.html` sắp xếp 4 khu vực theo thứ tự:
     1. **Tổng quan Khán giả (`#overview`):** KPI cards, ngữ cảnh video 11 trường, 4 biểu đồ SVG nhúng nội tuyến và nhận định tổng thể AI (nếu có).
     2. **Tiêu biểu & Từ khóa:** Top bình luận tiêu biểu theo cực tính & từ khóa TF-IDF.
     3. **Comment X-Ray (`#xray`):** Đọc toàn bộ bình luận đồng bộ `stt` 1–1 với CSV, có ô tìm kiếm, **8 nút lọc nhanh** (`Tất cả`, `Tích cực`, `Trung tính`, `Tiêu cực`, `Ca khó`, `Nghi mỉa mai`, `Mô hình bất đồng`, `Bám sát video`), phân trang, nút **Xuất CSV đúng bộ lọc đang chọn**, và ngăn mở rộng xem chuỗi `gốc → sạch → tách từ` cùng phiếu bầu chi tiết từng mô hình.
     4. **Kiến trúc 3 Tầng & Pipeline (`#models`):** Luồng `GĐ 0 → GĐ 5`, thông số `RuntimeProfile`, công thức `ensemble_formula`, bảng so sánh theo tầng, **Ma trận đồng thuận (%)** (`_compute_agreement_matrix`) và Top Features.
2. **100% Self-contained Offline:** Toàn bộ CSS, JS và 4 biểu đồ SVG được render nội tuyến vào duy nhất 1 tệp `report.html`, không phụ thuộc CDN mạng ngoài, gửi file `.html` đi đâu mở lên cũng chạy ngay.

---

### 4.4. Kiểm thử hệ thống & Bảo vệ số liệu thực nghiệm Chương 5

1. **Hiệu quả gói tối ưu hệ thống (Bảng 5.3 trong Báo cáo):**
   - Cache ML mặc định giảm từ `~150–185 MB` xuống **`14,60 MB (VI)` / `15,95 MB (EN)`** (giảm `~91%`), thời gian nạp giảm từ `2,9–5,3s` xuống **`0,45–0,47s`** (nhanh **6–11×**).
   - Thời gian GĐ 3 Hybrid trên 160 bình luận VI (RTX 3050): từ `28,70s` (CPU cũ) xuống **`4,13–5,81s`** (`CUDA FP16`, nhanh **5–7×**) và **`11,35s`** trên CPU (`length-sorted + dedup`, nhanh **2,5×**).
   - Đuôi ngôn ngữ nhỏ (3 câu EN trong bài VI): từ `6,33s` xuống **`0,00s`**.
2. **Thực nghiệm 1 — Video TikTok tiếng Việt (`7712874877576891669`, 160 câu hợp lệ: 157 VI + 3 EN):**
   - `Hybrid Ensemble` đạt phân bố cân bằng: **`POS 42,50% / NEU 29,38% / NEG 28,12%`** trong tổng **`4,120s`** cho toàn bộ GĐ 3 (`PhoBERT` `0,740s`, `ViSoBERT` `1,322s`, `Classical ML Meta-Ensemble` `0,001s`).
   - Minh họa rõ sự thiên lệch nếu dùng đơn lẻ `ViSoBERT` (`POS 73,25%`, `NEG 14,65%`) hoặc `Lexicon` (`NEU 79,38%`).
3. **Minh họa giá trị AI Audit GĐ 4 (ca tham chiếu `7709458511838612744`, 152 câu):**
   - Khi đối chiếu độc lập với Gemma 4 E2B: **`Hybrid Ensemble` đạt độ khớp cao nhất `57,24%` (`Macro-F1 0,5571`, `Cohen's Kappa 0,3435`)**, vượt `PhoBERT` (`56,58%` / `0,5496` / `0,3362`), `TF-IDF + Linear SVM` (`50,66%` / `0,4826`), `ViSoBERT` (`50,68%` / `0,4351`) và `Lexicon` (`40,79%` / `0,3190`).
   - Bảng 5.7 chỉ rõ giá trị của AI Audit với ca nói mỉa ẩn ý: câu *"Ổng làm clip review cười xỉu 😂 thiệt sự ko hiểu mấy người khen phim hay suy nghĩ gì khi nói như vậy"* được Hybrid chấm `POS (5/5)` do thấy cụm cười khen clip, còn AI Audit kèm ngữ cảnh phim nhận ra thái độ thực với bộ phim là **`NEG (2/5)` – Chán ghét (Có mỉa mai)**.

---

### 4.5. Bộ Câu hỏi Vấn đáp Giả định (Q&A) cho Ngô Hoàng Dương

1. **Hỏi:** *Tại sao Giai đoạn 4 lại tắt mặc định (`run_ai_audit=False`), và khi bật lên với `--audit-scope uncertain`, `_select_smart_audit_indices()` chọn mẫu dựa trên cơ sở nào?*  
   **Đáp:** Chạy AI Audit trên toàn bộ bình luận tốn thời gian gấp hàng chục lần so với GĐ 3 (~4s), không phù hợp cho nhu cầu thống kê nhanh hằng ngày. Khi bật với `uncertain`, `_select_smart_audit_indices()` chấm điểm rủi ro theo 6 tiêu chí (`needs_audit +4`, `has_sarcasm_signal +4`, `polarity_confidence < 0.68 +3`, bình luận bám sát video có cực tính `!= NEU` `+3`, `emotion_confidence < 0.55 +2`, `likes >= 20 +2`) rồi sắp giảm dần theo `risk` và `likes`. Nhờ đó AI chỉ phải kiểm tra các ca thực sự nhạy cảm hoặc có ảnh hưởng lớn.

2. **Hỏi:** *Khi AI Audit chỉ chấm một tập con (`uncertain`), làm sao biểu đồ so sánh trong `dashboard_models.png` và `report.html` không gây hiểu nhầm cho người xem?*  
   **Đáp:** Nếu đặt cột số lượng `POS/NEU/NEG` của 160 câu (Hybrid) cạnh cột số lượng của 40 câu (AI Audit), biểu đồ sẽ lệch hẳn về chiều cao. Do đó, `visualization.py` kiểm tra điều kiện `0 < gemma_total < total_valid`: khi đúng là tập con, hệ thống tự chuyển bảng so sánh sang **tỷ lệ phần trăm (%)** kèm nhãn `"{pct:.1f}% ({cnt})"` và ghi chú rõ kích thước tập đối chiếu.

3. **Hỏi:** *Vì sao nhóm phải bỏ cấu trúc tiêu đề CSV 2 dòng (Anh–Việt) và chuyển toàn bộ sang 1 dòng `snake_case` + đổi `gemma_*` sang `ai_*`?*  
   **Đáp:** Tiêu đề 2 dòng chứa xuống dòng `\n` và các chuỗi `"%"`, `"—"` trong cột số khiến Pandas, Excel Pivot Table hoặc Power BI không nhận đúng kiểu số/cột khi mở tự động. Chuẩn hóa tiêu đề 1 dòng `snake_case` và giá trị số thuần giúp đọc thẳng bằng công cụ phân tích, đồng thời đổi `gemma_*` thành `ai_*` (nhưng vẫn giữ tương thích ngược khi đọc CSV cũ trong `load_comments_dataframe`) giúp schema trung lập khi hệ thống tự fallback sang Google Gemini API.

4. **Hỏi:** *Tại sao nhóm tách thành 2 dashboard (`dashboard_overview.png` và `dashboard_models.png`) và chuyển trục biểu đồ tốc độ sang thang Logarit?*  
   **Đáp:** Trước đây gộp chung 1 ảnh 2×2 làm thiếu chỗ cho Benchmark và Độ tin cậy. Tách 2 ảnh giúp người dùng nghiệp vụ đọc `dashboard_overview.png`, còn người kỹ thuật đọc `dashboard_models.png`. Trên biểu đồ tốc độ, các mô hình Classical ML chạy `1–8 ms` trong khi Transformer chạy `700–1.300 ms` (chênh hơn 1.000 lần); nếu vẽ trục tuyến tính thì thanh ML sẽ xẹp thành 0 pixel. Dùng trục Log scale (`1 ms`, `10 ms`, `100 ms`, `1 s`...) giúp nhìn rõ sự đánh đổi tốc độ của mọi tầng.

5. **Hỏi:** *Tại sao `report.html` đặt bình luận & insight lên đầu thay vì đặt kiến trúc mô hình lên đầu, và dữ liệu trong Comment X-Ray khớp thế nào với file CSV?*  
   **Đáp:** Theo triết lý *"Insight khán giả trước – Kỹ thuật sau"*, người ra quyết định muốn biết video đang được khen hay chê, cảm xúc gì chủ đạo, bình luận nào nổi bật trước khi kiểm toán chi tiết. Toàn bộ dữ liệu JSON nhúng trong `report.html` đều lấy từ danh sách đã qua `_sort_rows_by_likes_desc()`, nên cột `stt` (`1..N`) và thứ tự cha–con trong **Comment X-Ray** khớp **1–1** với `final_results.csv` và `detailed_model_outputs.csv`.

6. **Hỏi:** *Trong Thực nghiệm 1 (`7712874877576891669`), tại sao `ViSoBERT` dự đoán tới `73,25%` tích cực còn `Lexicon` dự đoán `79,38%` trung tính, trong khi `Hybrid` chỉ ra `42,50%` tích cực?*  
   **Đáp:** `ViSoBERT` có độ nhạy thiên lệch về lớp `POS` đối với khẩu ngữ/biểu cảm nhẹ trên TikTok, còn `Lexicon` chỉ dựa vào từ điển cố định nên bỏ sót các câu nhận xét tự nhiên không chứa từ khóa cứng và đẩy về `NEU`. Hệ thống Hybrid kết hợp trọng số động (`Confidence-Weighted Ensemble`) giữa `PhoBERT` (`35,67% POS / 35,03% NEU / 29,30% NEG`), `ViSoBERT`, `ML Meta-Ensemble` và `Lexicon` nên triệt tiêu được cực đoan của từng mô hình đơn lẻ.

7. **Hỏi:** *Tại sao `report.json` không lưu toàn bộ hàng trăm dòng bình luận chi tiết như trước mà rút gọn còn 14 khóa?*  
   **Đáp:** Lưu toàn bộ 40+ thuộc tính của 500 bình luận vào `report.json` làm file phình to tới gần 500 KB và trùng lặp hoàn toàn với `final_results.csv` / `detailed_model_outputs.csv`. Rút `report.json` về 14 khóa tổng hợp (`runtime_profile`, `ai_config`, `pipeline_stages`, `confidence_distribution`, `classical_ml_benchmark` rút gọn...) giữ tệp nhẹ (`~25–33 KB`), nhanh khi tải và tách bạch rõ vai trò dữ liệu dạng bảng (CSV) với hồ sơ tổng hợp (JSON).

---

## 5. Các Câu hỏi Vấn đáp Liên ngành / Toàn Nhóm (Cross-Cutting Q&A)

1. **Hỏi:** *Nếu mang mã nguồn sang một máy tính khác hoàn toàn không có GPU rời (hoặc chạy macOS / Linux) và không bật Docker Ollama, hệ thống có chạy được không?*  
   - **Gợi ý trả lời:** **Kiên** (trình bày `RuntimeProfile` + `LLMClient`) + **Dương** (trình bày CLI/Pipeline).  
   - **Nội dung:** Chạy bình thường. Ở GĐ 0, `tiktok_collector.py` tự thử lần lượt `msedge → chrome → chromium`. Ở GĐ 1 & GĐ 4, nếu không có Ollama nhưng `.env` có `GEMINI_API_KEY`, `LLMClient` tự fallback sang chuỗi 6 model Google Gemini API (hoặc dùng `--skip-media` nếu chạy offline thuần bình luận). Ở GĐ 3, `detect_runtime_profile()` tự nhận diện CPU/MPS và thiết lập batch size an toàn (`32` hoặc `16`), thậm chí hỗ trợ `--cpu-quantize` (INT8) hoặc `--engine classical` (0% PyTorch/Transformer).

2. **Hỏi:** *Tại sao lại dùng song song 4 họ Classical ML ở GĐ 3 khi đã có PhoBERT/ViSoBERT/RoBERTa?*  
   - **Gợi ý trả lời:** **Kiên** (thuật toán) + **Dương** (thực nghiệm đối chiếu).  
   - **Nội dung:** Transformer nắm ngữ cảnh sâu nhưng chậm hơn hàng trăm lần trên CPU (`~0,7–1,3s` GPU / hàng chục giây CPU cho 160 câu) và có thể mang thiên lệch tập huấn luyện (như `ViSoBERT` thiên `POS`). Classical ML v4 chỉ mất `0,001–0,008s` cho cả 160 câu, vừa cung cấp **chế độ `classical` siêu nhẹ** cho máy yếu, vừa đóng vai trò "lá phiếu phản biện ổn định" (`25%` trọng số nền) kéo cân bằng cho `Hybrid Ensemble`.

3. **Hỏi:** *Bình luận TikTok có câu khen người làm video nhưng chê nội dung phim được review (hai đối tượng trái chiều trong cùng 1 câu). Hệ thống hiện tại xử lý tới đâu và hạn chế là gì?*  
   - **Gợi ý trả lời:** **Kiên** (bản chất cực tính cấp câu vs ABSA) + **Nhật Anh** (tín hiệu `has_sarcasm_signal`).  
   - **Nội dung:** Phải thẳng thắn thừa nhận đây là **hạn chế đã chỉ rõ trong Mục 6.2 của Báo cáo**: tầng lõi GĐ 3 chấm cảm xúc ở cấp độ **cả câu (Sentence-level)** nên với câu vừa khen vừa chê (*"lôi cả họ vào like ông 😂 mẹ lỡ xem phim phí tiền vãi"*), mô hình lõi dễ bị nhiễu giữa `POS` và `NEG`. Tầng NLP của Nhật Anh gắn cờ `has_sarcasm_signal`, tầng điều phối của Dương đẩy các ca này vào `_select_smart_audit_indices()`, và AI Audit của Kiên dùng ngữ cảnh video để chỉ rõ đang khen người review nhưng chê phim. Hướng phát triển tương lai là nâng cấp lên **Aspect-Based Sentiment Analysis (ABSA)**.

4. **Hỏi:** *Vì sao trong `Bao_Cao_Du_An_Sentiment_Analysis.docx` có nói về dữ liệu benchmark bị "thổi phồng giả tạo" ở bản cũ và đã sửa như thế nào?*  
   - **Gợi ý trả lời:** **Kiên** (huấn luyện ML v4) + **Dương** (bảng Benchmark Chương 5).  
   - **Nội dung:** Ở bản cũ, một số mẫu bổ sung cho 2 lớp cảm xúc hiếm tiếng Anh vô tình lọt vào **cả tập huấn luyện lẫn tập kiểm thử**, làm chỉ số test tăng ảo. Bản v4 tách rạch ròi tập mẫu bổ sung chỉ nằm ở tập train (giữ tập test độc lập 100%, đồng thời dùng OOF 3-fold trong tập train khi chọn Meta-Ensemble), nên chỉ số EN Emotion Macro-F1 `0,5415` tuy thấp hơn con số ảo cũ nhưng hoàn toàn trung thực.

5. **Hỏi:** *Nếu không có dữ liệu gán nhãn thủ công cho từng video TikTok mới crawl về, làm sao nhóm đo được độ chính xác (`Agreement`, `Macro-F1`, `Kappa`) khi thực nghiệm?*  
   - **Gợi ý trả lời:** **Kiên** (thiết kế 2 tầng đánh giá) + **Dương** (bảng đối chiếu Chương 5).  
   - **Nội dung:** Nhóm đánh giá trên **2 lớp bằng chứng bổ trợ nhau**: (1) **Offline Benchmark chuẩn** trên tập test công khai có nhãn người thật (`vietnamese-SA-dataset`, `UIT-VSMEC`, `TweetEval`, `dair-ai/emotion`) để kiểm chứng khả năng tổng quát hóa của các mô hình ML v4; (2) **Online LLM-as-a-Judge (GĐ 4)** dùng mô hình đa phương thức `Gemma 4 E2B` có nhìn khung hình + nghe lời thoại video để chấm tham chiếu trên bình luận TikTok mới (`7709458511838612744`), từ đó tính `Agreement`, `Macro-F1` và `Cohen's Kappa`.

6. **Hỏi:** *Nếu phải mở rộng dự án sang nền tảng khác (như YouTube Shorts hay Facebook Reels) thì cần sửa những module nào và giữ nguyên được những gì?*  
   - **Gợi ý trả lời:** **Nhật Anh** (GĐ 0) + **Dương** (hợp đồng dữ liệu `pipeline.py`).  
   - **Nội dung:** Nhờ chuẩn hóa hợp đồng dữ liệu tại `raw_comments.csv` (11 cột) và `TikTokMediaBundle` / thư mục `data/<post_id>/`, nhóm **chỉ cần viết thêm 1 collector mới ở GĐ 0** xuất đúng định dạng `video.mp4` + `metadata.json` + `raw_comments.csv`. Toàn bộ **GĐ 1 đến GĐ 5** (`14.154` dòng mã còn lại) tái sử dụng nguyên vẹn 100% không cần viết lại.

---

## 6. Cheat Sheet Ôn nhanh trước giờ Bảo vệ

| Thành viên | Tệp cần mở sẵn khi demo | 5 con số / từ khóa "vàng" phải thuộc lòng | Lệnh CLI kiểm chứng nhanh phần mình |
| :--- | :--- | :--- | :--- |
| **Dương Trần Nhật Anh** (`2321050002`) | [`src/ingestion/tiktok_collector.py`](src/ingestion/tiktok_collector.py)<br>[`src/preprocessing/text_cleaner.py`](src/preprocessing/text_cleaner.py) | • `max_comments=500`, `3 reply/comment`, `11 cột` `raw_comments.csv`<br>• Nhịp cuộn `0.85–1.35s`, đa trình duyệt `Edge→Chrome→Chromium`<br>• `23` Emoji TikTok, `38` Teencode an toàn<br>• `4` tầng nhận diện ngôn ngữ (`vi`/`en`/`other`)<br>• `7` nhóm lọc nhiễu + bảo vệ thực thể `media_context.json` | `python -m src.pipeline --url "<link>" --prepare-only` |
| **Đỗ Trung Kiên** (`2321050014`) | [`src/models/llm_client.py`](src/models/llm_client.py)<br>[`src/models/media_context.py`](src/models/media_context.py)<br>[`src/runtime_profile.py`](src/runtime_profile.py)<br>[`src/models/classical_ml.py`](src/models/classical_ml.py)<br>[`src/models/sentiment_engine.py`](src/models/sentiment_engine.py)<br>[`src/models/gemma_auditor.py`](src/models/gemma_auditor.py) | • `6` model fallback Gemini + `.env` hot-reload<br>• `max_frames="auto"` (`8–16` Local / `8–24` Gemini), lọc đen `<12.0` & trùng `<3.5`, JSON `11` trường<br>• `polarity_core.joblib` `14,60 / 15,95 MB` (nạp `0,45–0,47s`, giảm `~91%`), `ml_ensemble` F1 `0,6519` VI / `0,6334` EN<br>• `FP16 sequential offload` RTX 3050 (`4,13–5,81s` cho 160 câu), tail skip `<5` câu<br>• Biên điểm `[-1.0, -0.16]` / `[-0.14, +0.14]` / `[+0.16, +1.0]` | `python -m src.models.classical_ml --lang vi en`<br>*(hoặc thêm `--retrain`)* |
| **Ngô Hoàng Dương** (`2321050131`) | [`src/pipeline.py`](src/pipeline.py)<br>[`src/visualization.py`](src/visualization.py)<br>[`src/report_html.py`](src/report_html.py) | • `6` mốc `GĐ 0 → GĐ 5`, tách `data/` – `models/` – `outputs/`<br>• `_select_smart_audit_indices()` (6 tiêu chí rủi ro: `+4/+4/+3/+3/+2/+2`)<br>• `8` tệp tự động + `dashboard.png`, CSV `1` dòng `snake_case`, `stt` khớp `1–1`, tiền tố `ai_*`<br>• `report.html` offline 4 SVG + Comment X-Ray (`8` bộ lọc, xuất CSV)<br>• Hybrid khớp AI `57,24%` (`F1 0,5571`, `Kappa 0,3435`) trên ca tham chiếu `7709458511838612744` | `python -m src.pipeline --input-dir data/7712874877576891669 --engine 2` |
