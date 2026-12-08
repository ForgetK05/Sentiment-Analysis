# Tài liệu Giải thích Chi tiết Cấu trúc, Cách hoạt động & Từ điển Dữ liệu Dự án

> **Đối tượng dự án:** Hệ thống Phân tích Cảm xúc Bình luận TikTok Song ngữ (`vi` / `en`) Đa phương thức (`e:\A\Sentiment-Analysis`).
> **Nguyên tắc kiến trúc cốt lõi:** Chỉ dùng mô hình AI tạo sinh (**Gemma 4 E2B** / fallback Gemini API) tại **Đầu vào** (đọc ngữ cảnh video/ảnh) và **Đầu ra** (tùy chọn **đối chiếu & so sánh độc lập**, giữ nguyên kết quả thực tế Giai đoạn 3); toàn bộ phần lõi ở giữa vận hành theo **Kiến trúc 3 tầng** (**Deep Learning chuyên biệt** `PhoBERT`, `ViSoBERT`, `Twitter-RoBERTa`, `DistilRoBERTa` + **Classical ML Meta-Ensemble v4** mặc định Top-5 lõi hoặc `--full-models` cho đủ 10+1 thuộc 4 họ thuật toán chuẩn + **Từ điển & Luật song ngữ**) qua **Confidence-Weighted Ensemble**, tự động tối ưu phần cứng đa nền tảng qua `src/runtime_profile.py` (`--device auto`) và hỗ trợ `--engine hybrid | classical`. Xem phân tích toán học & truy vết số học chi tiết tại [STAGE3_DEEP_DIVE.md](STAGE3_DEEP_DIVE.md).

---

## Mục lục

- [1. Bản đồ cấu trúc toàn bộ dự án](#1-bản-đồ-cấu-trúc-toàn-bộ-dự-án)
- [2. Luồng hoạt động từ đầu đến cuối (End-to-End Flow)](#2-luồng-hoạt-động-từ-đầu-đến-cuối-end-to-end-flow)
- [3. Giải thích chi tiết từng thành phần mã nguồn (`src/`)](#3-giải-thích-chi-tiết-từng-thành-phần-mã-nguồn-src)
- [4. Từ điển dữ liệu đầu vào &amp; mô hình lưu đệm (`data/` và `models/`)](#4-từ-điển-dữ-liệu-đầu-vào--mô-hình-lưu-đệm-data-và-models)
- [5. Từ điển dữ liệu kết quả đầu ra (`outputs/<run_name>/`)](#5-từ-điển-dữ-liệu-kết-quả-đầu-ra-outputsrun_name)
- [6. Bảng tra cứu tham số cấu hình &amp; vận hành (`main.ipynb` &amp; CLI)](#6-bảng-tra-cứu-tham-số-cấu-hình--vận-hành-mainipynb--cli)

---

## 1. Bản đồ cấu trúc toàn bộ dự án

### 1.1. Cây thư mục tổng thể

```text
e:\A\Sentiment-Analysis\
├── AI_Local/gemma4-e2b/                  # Hạ tầng AI cục bộ chạy qua Docker Ollama
│   ├── docker-compose.yml                # Cấu hình container GPU, bộ nhớ KV Cache 4GB VRAM
│   ├── Modelfile                         # Định nghĩa mô hình tùy biến `gemma4-e2b-opt`
│   └── ollama_models/                    # Lưu trữ trọng số GGUF của Gemma 4 E2B trên ổ E:
│
├── data/                                 # KHO DỮ LIỆU CHUẨN BỊ ĐẦU VÀO
│   └── <post_id>/                        # Tự động sinh theo từng link TikTok
│       ├── video.mp4 (hoặc images/)      # Video gốc tải về (hoặc bộ ảnh Photo Mode)
│       ├── metadata.json                 # Siêu dữ liệu bài đăng (caption, likes, duration...)
│       ├── raw_comments.csv              # Toàn bộ bình luận thô thu thập từ trình duyệt (11 cột gồm reply_id & parent_comment_id)
│       ├── media_context.json            # Nội dung video/ảnh do Whisper + Gemma 4 trích xuất (tái sử dụng cho Giai đoạn 2–3)
│       └── audit_cache.json              # Cache kết quả Giai đoạn 4 (AI Đối chiếu) tránh gọi lại LLM trùng lặp
│
├── models/classical_ml/                  # BỘ ĐỆM MÔ HÌNH CLASSICAL ML v4 (Cache tách lớp .joblib)
│   ├── vi/                               # Nhánh Tiếng Việt: Core Top-5 (~14.6 MB), Extended (10+1), Emotion (6+1)
│   │   ├── polarity_core.joblib          # Vectorizer + 5 mô hình lõi (LR, Ridge, SGD, LinearSVC, NBSVM) + ml_ensemble (nạp < 0.5s)
│   │   ├── polarity_extended.joblib      # Shared TruncatedSVD(96, float32) + NB, CNB, RBF-SVM, RF, HistGB (lazy load với --full-models)
│   │   ├── emotion_ml_model.joblib       # Vectorizer + 6+1 mô hình Emotion (lazy load khi classical / --full-models / < 5 câu)
│   │   └── benchmark_metrics.json        # Kết quả benchmark thực nghiệm trên tập test chuẩn (không rò rỉ)
│   └── en/                               # Nhánh Tiếng Anh: cấu trúc 4 tệp tách lớp tương tự vi/
│       ├── polarity_core.joblib          # Core Top-5 (~16.0 MB) + ml_ensemble
│       ├── polarity_extended.joblib      # Shared TruncatedSVD(96, float32) + 5 mô hình mở rộng
│       ├── emotion_ml_model.joblib       # Vectorizer + 6+1 mô hình Emotion
│       └── benchmark_metrics.json
│
├── outputs/                              # KHO KẾT QUẢ CUỐI CÙNG SAU XỬ LÝ (8 tệp tự động + dashboard.png = tối đa 9 tệp)
│   └── <run_name>/                       # Khớp mã bài đăng hoặc tên thư mục nguồn
│       ├── report.html                   # Báo cáo tương tác 1 tệp tự chứa (offline): 1. Tổng quan Khán giả, 2. Tiêu biểu & Từ khóa, 3. Comment X-Ray (STT 1–1), 4. Kiến trúc 3 Tầng & Pipeline
│       ├── final_results.csv             # Bảng kết quả sạch tiêu đề 1 dòng snake_case (21 cột lõi hoặc 29 cột với nhóm ai_* khi bật AI Audit; giá trị số thuần túy; nhóm trả lời dưới cha)
│       ├── detailed_model_outputs.csv    # Tiêu đề 1 dòng snake_case: ID gốc, ngữ cảnh video, xác suất & dự đoán các mô hình đang chạy (tự ẩn cột mở rộng khi full_models=False)
│       ├── filtered_noise.csv            # 9 cột tiêu đề 1 dòng snake_case tách riêng bình luận nhiễu kèm lý do tiếng Việt
│       ├── model_comparison.csv          # Bảng so sánh theo tầng (Classical ML, Từ điển & Luật, Deep Learning, Hệ thống chính) kèm timing riêng từng mô hình (13 cột lõi hoặc 16 cột với *_vs_ai)
│       ├── report.json                   # Báo cáo tổng hợp JSON (14 khóa gốc: gồm runtime_profile, pipeline_stages GĐ 0–GĐ 5, confidence_distribution, benchmark rút gọn, exported_files)
│       ├── dashboard_overview.png        # Biểu đồ 2x2 tổng quan khán giả (Polarity, 7 cảm xúc, Bám sát video, Từ khóa TF-IDF)
│       ├── dashboard_models.png          # Biểu đồ 2x2 kỹ thuật mô hình (Phân bố/So sánh vs AI, Benchmark Offline Core vs Mở rộng, Tốc độ Log scale, Độ tin cậy & Đồng thuận trên Video)
│       └── dashboard.png                 # Biểu đồ 2x2 tổng hợp gộp (tệp thứ 9 tương thích ngược — sinh qua `--save-chart` hoặc `plot_sentiment_dashboard()`)
│
├── src/                                  # MÃ NGUỒN CHÍNH (Package Python — 15 tệp, 16.193 dòng)
│   ├── __init__.py                       # (148 dòng) Xuất biểu tượng (Lazy Export) cho toàn gói src
│   ├── runtime_profile.py                # (293 dòng) Tự động phát hiện CPU/RAM/CUDA/MPS để thiết lập FP16, sequential offload, INT8, batch size & số worker
│   ├── ingestion/
│   │   ├── __init__.py                   # (19 dòng) Export các thành phần thu thập TikTok
│   │   └── tiktok_collector.py           # (2.208 dòng) Chuẩn bị dữ liệu: Tải video/ảnh & crawl bình luận TikTok (persistent Edge profile .browser_profile/tiktok_edge, tự đóng modal đăng nhập, smart scroll early-exit; mặc định 500 comment, 3 reply/comment)
│   ├── preprocessing/
│   │   ├── __init__.py                   # (15 dòng) Export PreprocessedComment, TextPreprocessor & hàm NLP
│   │   └── text_cleaner.py               # (1.164 dòng) Giai đoạn 2: Lọc nhiễu bảo vệ thực thể video, nhận diện VI/EN, underthesea, TF-IDF ngữ cảnh
│   ├── models/
│   │   ├── __init__.py                   # (56 dòng) Export các lớp & hằng số mô hình
│   │   ├── llm_client.py                 # (696 dòng) Dual-provider LLMClient: ưu tiên Local Ollama (gemma4-e2b-opt), tự fallback chuỗi 6 model Google Gemini API & hot-reload .env
│   │   ├── media_context.py              # (1.058 dòng) Giai đoạn 1: OpenCV + PyAV/Whisper + LLMClient (Gemma 4 / Gemini) -> lưu/nạp media_context.json
│   │   ├── classical_ml.py               # (3.019 dòng) Giai đoạn 3A: FeatureUnion (Word+Char TF-IDF + 15 Social Features, SharedSVD(96) float32), 4 họ thuật toán chuẩn (10+1 Polarity & 6+1 Emotion; mặc định Core Top-5) & cache tách lớp v4
│   │   ├── sentiment_engine.py           # (1.466 dòng) Giai đoạn 3B: Kiến trúc 3 tầng Hybrid/Classical, RuntimeProfile (FP16/offload/INT8), min_dl_lang_count, Confidence-Weighted Ensemble, 4 luật hậu xử lý & confidence_distribution
│   │   └── gemma_auditor.py              # (1.068 dòng) Giai đoạn 4 (mặc định tắt): AI đối chiếu độc lập có cache audit_cache.json (không làm thay đổi kết quả GĐ 3)
│   ├── visualization.py                  # (964 dòng) Vẽ dashboard_overview.png, dashboard_models.png (kèm Confidence Distribution) & dashboard.png
│   ├── report_html.py                    # (2.043 dòng) Sinh báo cáo HTML tương tác tự chứa report.html (4 khu vực trực quan + Comment X-Ray)
│   └── pipeline.py                       # (1.976 dòng) Điều phối End-to-End GĐ 0 → GĐ 5 (RuntimeProfile, Stage 5 timer, --device auto, --min-dl-lang-count, --no-audit-cache, --cpu-quantize)
│
├── main.ipynb                            # Notebook 6 ô chạy 1-click từ link TikTok hoặc thư mục cục bộ
├── .env                                  # (Tùy chọn, trong .gitignore) Cấu hình GEMINI_API_KEY / GEMINI_MODEL / GEMINI_FALLBACK_MODELS dự phòng
├── requirements.txt                      # Danh sách 24 thư viện Python yêu cầu (bao gồm python-dotenv>=1.0.0, scipy>=1.11.0, hf_xet>=1.8.0)
├── README.md                             # Hướng dẫn cài đặt và sử dụng nhanh
├── STAGE3_DEEP_DIVE.md                   # Tài liệu chuyên sâu toán học & thực nghiệm Giai đoạn 3 (9 phần, kèm 2 truy vết số học)
├── SETUP_LOCAL_AI.md                     # Hướng dẫn chi tiết thiết lập Local AI (Docker Ollama), Gemini API Fallback & phiên Edge
└── Bao_Cao_Du_An_Sentiment_Analysis.docx # Báo cáo đồ án chuẩn học thuật Word (.docx)
```

### 1.2. Giải thích cấu hình hạ tầng AI cục bộ (`AI_Local/gemma4-e2b/`)

Hai tệp cấu hình trong `AI_Local/gemma4-e2b/` quyết định việc mô hình đa phương thức **Gemma 4 E2B** chạy ổn định trên card đồ họa laptop giới hạn **4 GB VRAM** (NVIDIA RTX 3050):

| Tệp                   | Tham số / Biến                | Giá trị                              | Ý nghĩa kỹ thuật & tác dụng thực tế                                                                                                                                                                    |
| :--------------------- | :------------------------------ | :------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `docker-compose.yml` | `ports`                       | `"11434:11434"`                      | Mở cổng API REST chuẩn của Ollama để mã Python (`requests`) gọi tại `http://localhost:11434`.                                                                                                     |
| `docker-compose.yml` | `volumes`                     | `./ollama_models:/root/.ollama`<br>`./Modelfile:/Modelfile` | Dùng đường dẫn tương đối di động gắn thư mục trọng số `ollama_models/` và `Modelfile` trực tiếp vào container, giữ nguyên mô hình khi khởi động lại. |
| `docker-compose.yml` | `OLLAMA_FLASH_ATTENTION`      | `1`                                  | Bật thuật toán **Flash Attention**, giảm lượng VRAM tiêu thụ của phép tính Attention khi nạp chuỗi nhiều khung hình ảnh.                                                                 |
| `docker-compose.yml` | `OLLAMA_KV_CACHE_TYPE`        | `q8_0`                               | Lượng tử hóa bộ nhớ đệm ngữ cảnh (KV Cache) xuống 8-bit, giúp giảm khoảng 40% VRAM mà gần như không giảm độ chính xác.                                                                  |
| `docker-compose.yml` | `OLLAMA_MAX_LOADED_MODELS`    | `1`                                  | Chỉ cho phép nạp tối đa 1 mô hình vào VRAM tại một thời điểm, ngăn lỗi tràn bộ nhớ GPU.                                                                                                      |
| `docker-compose.yml` | `OLLAMA_KEEP_ALIVE`           | `10m`                                | Tự động giữ mô hình trên VRAM trong 10 phút giữa các batch liên tiếp ở Giai đoạn 4 để tránh nạp lại nhiều lần.                                                                           |
| `Modelfile`          | `FROM gemma4:e2b`             | `gemma4:e2b`                         | Kế thừa ảnh mô hình nền đa phương thức Gemma 4 E2B của Google.                                                                                                                                      |
| `Modelfile`          | `PARAMETER num_ctx`           | `16384`                              | Mở rộng cửa sổ ngữ cảnh từ 4.096 mặc định lên **16.384 tokens** (đủ chứa tối đa 8 khung hình video `768px` + lời thoại Whisper + Prompt), nhưng không quá lớn để làm tràn 4 GB VRAM. |
| `Modelfile`          | `PARAMETER num_gpu`           | `99`                                 | Ép đẩy toàn bộ các lớp mạng của Gemma 4 E2B lên GPU rời để đạt tốc độ suy luận cao nhất.                                                                                                   |
| `Modelfile`          | `temperature / top_p / top_k` | `1.0 / 0.95 / 64`                    | Giá trị mặc định ở cấp Modelfile; khi gọi API ở Giai đoạn 1 và Giai đoạn 4, code Python ghi đè xuống `0.10` để AI trả lời chuẩn xác theo JSON Schema.                    |

---

## 2. Luồng hoạt động từ đầu đến cuối (End-to-End Flow)

### 2.1. Sơ đồ luồng dữ liệu tổng thể

```mermaid
flowchart TD
    U["Người dùng chọn nguồn đầu vào (1. Link TikTok • 2. Thư mục đã chuẩn bị sẵn)<br/>(main.ipynb hoặc CLI python -m src.pipeline)"] --> S0

    subgraph B0 ["Chuẩn bị dữ liệu (src/ingestion/tiktok_collector.py → data/{post_id}/)"]
        S0["collect_tiktok_post() hoặc resolve_local_input_dir()"] --> D1["Lưu/đọc video.mp4 hoặc images/ và metadata.json"]
        S0 --> S0B["crawl_tiktok_comments() (tự động mở reply) hoặc load_comments_dataframe()"]
        S0B --> D2["Lưu/đọc raw_comments.csv (11 cột gồm reply_id & parent_comment_id)"]
    end

    D1 --> G1A
    subgraph S1 ["Giai đoạn 1: Trích xuất và lưu/nạp ngữ cảnh video (GPU 4GB + CPU → data/{post_id}/media_context.json)"]
        G1A["Nếu đã có media_context.json → nạp thẳng; ngược lại trích 8 khung hình 768px (F1 00:02)"] --> G1C["Gemma 4 E2B (gemma4-e2b-opt, GPU)<br/>xuất MediaAnalysisResult (11 trường) và lưu media_context.json"]
        G1B["PyAV tách tiếng 16kHz + Faster-Whisper (small, CPU)<br/>chép lời kèm mốc thời gian (MM:SS-MM:SS)"] --> G1C
        G1C --> G1D["unload_ollama_model() + unload_whisper_model()<br/>Giải phóng 100% VRAM GPU và RAM"]
    end

    D2 --> G2A
    G1D --> G2A

    subgraph S2 ["Giai đoạn 2: Tiền xử lý NLP và Lọc nhiễu có ngữ cảnh video (100% CPU)"]
        G2A["normalize_tiktok_emojis() + clean_comment_text()<br/>Chuẩn hóa Emoji và Teencode"] --> G2B["detect_language(): Phân loại VI, EN, OTHER"]
        G2B --> G2C["_detect_filter_reason() + underthesea POS/NER<br/>Lọc 7 loại nhiễu (bảo vệ thực thể video)"]
        G2C -->|"Không hợp lệ"| NOISE["Nhánh nhiễu: filtered_noise.csv (9 cột)"]
        G2C -->|"Hợp lệ vi, en"| G2D["underthesea word_tokenize + TF-IDF Cosine ngữ cảnh<br/>Gắn cờ is_on_topic, context_relevance, matched_video_terms"]
    end

    G2D --> R1
    subgraph S3 ["Giai đoạn 3: Lõi Phân tích Cảm xúc 3 Tầng (RuntimeProfile: CUDA FP16 offload / MPS / CPU INT8)"]
        R1{"Định tuyến ngôn ngữ<br/>vi hay en?"}
        R1 -->|"vi"| VI_ML["Classical ML v4 VI (polarity_core Top-5 + ml_ensemble; --full-models đủ 10+1) + Lexicon VI"]
        R1 -->|"vi, hybrid & >=5 câu"| VI_DL["Deep Learning VI: PhoBERT + ViSoBERT + PhoBERT-Emotion"]
        R1 -->|"en"| EN_ML["Classical ML v4 EN (polarity_core Top-5 + ml_ensemble; --full-models đủ 10+1) + Lexicon EN"]
        R1 -->|"en, hybrid & >=5 câu"| EN_DL["Deep Learning EN: Twitter-RoBERTa + DistilRoBERTa-Emotion"]
        VI_ML --> HYB["Confidence-Weighted Ensemble (hoặc ML 85% + Lexicon 15% khi classical / tail < 5)<br/>+ 4 Luật hậu xử lý + Context Alignment + confidence_distribution"]
        VI_DL --> HYB
        EN_ML --> HYB
        EN_DL --> HYB
    end

    HYB --> G4A
    G1C -.->|"Đọc từ media_context.json"| G2D
    G1C -.->|"Đọc từ media_context.json"| HYB
    G1C -.->|"Truyền JSON Ngữ cảnh 11 trường"| G4A

    subgraph S4 ["Giai đoạn 4: AI Đầu ra — Đối chiếu & So sánh độc lập (Mặc định TẮT RUN_AI_AUDIT=False, giữ nguyên kết quả GĐ 3)"]
        G4A["GemmaAuditor.audit_comments() + audit_cache.json<br/>_select_smart_audit_indices() mặc định uncertain hoặc all"] --> G4B["build_model_comparison()<br/>Agreement %, Macro-F1, Cohen's Kappa + model_key & tier"]
        G4B --> G4C["generate_overall_verdict()<br/>Nhận định độ chính xác, điểm mạnh và điểm yếu"]
    end

    NOISE --> EXP
    G4C --> EXP["Giai đoạn 5: SentimentPipeline._export_outputs() (đo timer GĐ 5)<br/>+ plot_overview_dashboard() + plot_models_dashboard() + generate_html_report()"]
    EXP --> OUT["outputs/{run_name}/ (8 tệp tự động + dashboard.png = tối đa 9 tệp):<br/>report.html • final_results.csv • detailed_model_outputs.csv<br/>filtered_noise.csv • model_comparison.csv • report.json<br/>dashboard_overview.png • dashboard_models.png • dashboard.png"]
```

### 2.2. Chu kỳ quản lý tài nguyên (CPU ↔ GPU & `RuntimeProfile`)

Để chạy trơn tru đồng thời **Gemma 4 E2B (VLM)**, **Faster-Whisper** và tối đa **5 mô hình Transformer (PhoBERT/RoBERTa)** trên cả máy GPU 4 GB VRAM lẫn máy chỉ có CPU hoặc Apple Silicon, `src/runtime_profile.py` tự động điều phối tài nguyên theo 3 pha:

1. **Pha 1 — Chuẩn bị Ngữ cảnh (`Giai đoạn 1`, nếu có media & bật `run_media_analysis=True`):** Ollama nạp `gemma4-e2b-opt` lên GPU 4 GB để đọc tối đa 8 khung hình 768px (hoặc chạy 2-pass với slideshow dài) + transcript Whisper (`faster-whisper small`, `int8_float16` trên CUDA hoặc `int8` trên CPU) và sinh JSON ngữ cảnh Evidence-First. Kết thúc pha, `unload_ollama_model()` gửi `"keep_alive": 0` xả sạch VRAM và `unload_whisper_model()` giải phóng Whisper khỏi RAM.
2. **Pha 2 — Lõi Phân tích 3 Tầng (`Giai đoạn 2 & 3`):**
   - Toàn bộ `underthesea`, trích `FeatureUnion` TF-IDF và bộ **Classical ML v4** (`polarity_core.joblib` `< 16 MB`, nạp `< 0.5s`) chạy trên CPU.
   - Với các mô hình Transformer (`--engine hybrid` và ngôn ngữ có $\ge \text{min\_dl\_lang\_count} = 5$ bình luận): trên GPU $3.0\text{–}5.99$ GB VRAM (như RTX 3050 4 GB), bật **`FP16` (`torch.amp.autocast`) + `sequential_offload`** (nạp tuần tự từng model lên CUDA rồi đưa về CPU + `empty_cache()`), kết hợp khử trùng lặp & sắp xếp theo độ dài câu để rút thời gian GĐ 3 xuống còn **`~5.8s`** ấm cache; trên máy không có GPU chạy CPU (tùy chọn `--cpu-quantize` INT8).
3. **Pha 3 — Chiếm lại GPU (`Giai đoạn 4`, tùy chọn):** Chỉ chạy khi `run_ai_audit=True` — Ollama nạp lại `gemma4-e2b-opt` lên GPU để chấm độc lập theo từng lô 8 bình luận (có hỗ trợ đĩa đệm `audit_cache.json` trừ khi bật `--no-audit-cache`). Nếu tắt Giai đoạn 4 (`run_ai_audit=False` hoặc `--no-ai-audit`), pipeline bỏ qua hoàn toàn pha này.

### 2.3. Truy vết thực tế một bình luận xuyên suốt 4 giai đoạn (Data Trace)

Lấy đúng 1 bình luận thật từ lần chạy video `7709458511838612744` (`"Phim Việt thoại sảng phết 2026: Chị Chị Em Em 3 - Phần 1"`):

1. **Chuẩn bị dữ liệu (`data/7709458511838612744/raw_comments.csv` & `media_context.json`):**
   - `comment_id = "7710022854226035457"`, `username = "19036388441017tech"`, `nickname = "Babydon'tcry"`, `likes = 153`, `reply_count = 11`, `created_at = "2026-11-20 06:06:49"`.
   - `comment` gốc: `"Thời phong kiến đã có trao nhẫn cầu hôn rồi à mn lại còn trao nhẫn nữa"`.
2. **Giai đoạn 2 (`PreprocessedComment`):**
   - `detect_language` phát hiện ký tự đặc trưng tiếng Việt (`ơ, ê, à, ầ, ô, ữ`) → `language = "vi"`.
   - `clean_comment_text` thay teencode `"mn"` thành `"mọi người"` → `cleaned_text = "Thời phong kiến đã có trao nhẫn cầu hôn rồi à mọi người lại còn trao nhẫn nữa"`.
   - Kiểm tra qua 7 tầng lọc nhiễu → vượt qua hết → `is_valid = True`, `filter_reason = ""`.
   - `underthesea.word_tokenize` nối từ ghép → `segmented_text = "Thời phong_kiến đã có trao nhẫn cầu_hôn rồi à mọi người lại còn trao_nhẫn nữa"`.
   - Không trùng lặp (`is_duplicate = False`), không có emoji/cụm cà khịa (`has_sarcasm_signal = False`).
3. **Giai đoạn 3 (`AnalyzedComment`):**
   - Định tuyến vào nhánh **Tiếng Việt**:
     + `TF-IDF + NB` → `NEG`, `TF-IDF + LR` → `POS`, `TF-IDF + Linear SVM` → `POS`, `Lexicon` → `NEU`, `ViSoBERT` → `NEG`, `PhoBERT` → `POS`, `Emotion ML` → `Disgust`.
     + `PhoBERT Emotion` dự đoán → `emotion_label = "Surprise"` (`emotion_vi = "Ngạc nhiên"`, `emotion_confidence = 0.9666`).
     + Cộng trọng số Hybrid `0.40 PhoBERT + 0.20 ViSoBERT + 0.25 SVM + 0.15 Lexicon` → `score_POS = 0.5683`, `score_NEG = 0.2687`, `score_NEU = 0.1629` → `polarity_label = "POS"`, `polarity_confidence = 0.5683`.
     + `compute_polarity_score` tính `polarity_score = +0.2996`.
     + Vì `PhoBERT (POS) != ViSoBERT (NEG)` và `polarity_confidence = 0.5683 < 0.65` → gắn cờ `needs_audit = True`.
4. **Giai đoạn 4 (`GemmaAuditItem` & dòng số 2 của `outputs/7709458511838612744/final_results.csv`):**
   - Gemma 4 E2B đọc bình luận kèm ngữ cảnh video review phim phong kiến → đánh giá câu này thực chất chỉ đang nhận xét trung lập về chi tiết cốt truyện → `gemma_polarity = "NEU"`, `gemma_emotion = "Other"` (`"Trung tính / Khác"`), `gemma_is_sarcasm = False`, `gemma_agrees_polarity = False`, `gemma_agrees_emotion = False`, `gemma_reason = "Đây là một nhận xét mang tính chất suy ngẫm về cốt truyện/tình tiết."`.

---

## 3. Giải thích chi tiết từng thành phần mã nguồn (`src/`)

### 3.1. `src/__init__.py` (137 dòng) — Cơ chế xuất biểu tượng lười (Lazy Export)

- Khai báo danh sách công khai `__all__` (**36 lớp, hàm và hằng số**, gồm thêm `generate_html_report`, `plot_overview_dashboard`, `plot_models_dashboard`, `plot_sentiment_dashboard`) cùng từ điển ánh xạ `_EXPORT_MAP`.
- Dùng hàm `__getattr__(name)`: khi người dùng gọi `from src import SentimentPipeline`, Python mới tự động nạp đúng mô-đun con (`src.pipeline`), tránh tình trạng vừa `import src` đã phải kéo theo `torch`, `transformers`, `cv2` gây chậm khởi động.

### 3.2. `src/ingestion/tiktok_collector.py` (1.886 dòng) — Chuẩn bị dữ liệu: Thu thập & Đọc dữ liệu (`src/ingestion/__init__.py`: 19 dòng)

| Thành phần                                  | Loại                       | Vai trò & logic hoạt động                                                                                                                                                                                                                                                                                                                                                             |
| :-------------------------------------------- | :-------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TikTokMediaBundle`                         | `dataclass` (13 trường) | Đóng gói kết quả tải về gồm `url`, `resolved_url`, `post_id`, `media_type` (`"video"` hoặc `"image"`), `media_paths`, `caption`, `hashtags`, `uploader`, `title`, `duration`, `like_count`, `comment_count`, `metadata_path`.                                                                                                                     |
| `extract_post_id(url)`                      | Hàm                        | Dùng biểu thức chính quy trích chuỗi số ID cuối URL TikTok (`/video/<id>` hoặc `/photo/<id>`).                                                                                                                                                                                                                                                          |
| `_resolve_short_url(url)`                   | Hàm nội bộ               | Gửi HTTP HEAD/GET cho các link rút gọn như `vt.tiktok.com` / `vm.tiktok.com` để lấy đường dẫn đầy đủ chứa `@username/video/<id>`.                                                                                                                                                                                                                       |
| `_build_ytdlp_options(outtmpl, has_ffmpeg)` | Hàm nội bộ               | Nếu `shutil.which("ffmpeg")` có FFmpeg, cho phép `yt-dlp` tải và ghép luồng tốt nhất (`bv*+ba/b`); nếu máy **không có FFmpeg**, ép chọn luồng MP4 ghép sẵn (`b[ext=mp4]/best[ext=mp4]/b`).                                                                                                                                                            |
| `download_tiktok_media(url, data_dir)`      | Hàm chính                 | Giải quyết short link, tạo thư mục `data/<post_id>/`, chạy `yt-dlp` tải `video.mp4`. Nếu là bài đăng trượt ảnh (Photo Mode), chạy tải 2 tầng: Tầng 1 HTTP JSON, Tầng 2 dự phòng Microsoft Edge (`/api/item/detail/` + DOM), lưu thành `slide_01.jpg`, ... vào `data/<post_id>/images/`.                                                                       |
| `collect_tiktok_post(...)`                  | Hàm chuẩn bị dữ liệu       | Điều phối tải media + thu thập comment (mặc định `max_comments=500`, `include_replies=True`, `max_replies_per_comment=3`, `user_data_dir=DEFAULT_BROWSER_PROFILE_DIR`): nếu Photo Mode cần fallback sang Edge thì gộp tải ảnh + crawl comment trong **cùng 1 cửa sổ Edge**.                                                                                                                                       |
| `_open_persistent_browser_context(...)` & `_windows_proactor_loop_context()` | Hàm nội bộ | Lưu phiên/cookie đăng nhập tại `.browser_profile/tiktok_edge` (được bỏ qua qua `.browser_profile/` trong `.gitignore`; truyền `user_data_dir=None` / `--no-browser-profile` để dùng phiên tạm không lưu cookie). Khởi tạo an toàn ProactorEventLoop trên Windows theo context manager và tự khôi phục policy gốc khi thoát. |
| `_dismiss_tiktok_login_modal(page)` & `_scroll_and_collect_comments_on_page(...)` | Hàm nội bộ | Tự động đóng popup/modal đăng nhập che màn hình nếu gặp và cuộn trang theo cơ chế **early-exit smart scroll** (thoát sớm ngay khi API trả dữ liệu mới, theo dõi stall để dừng đúng lúc). |
| `_expand_visible_replies(...)`              | Hàm nội bộ               | Tự động bấm nút *"Xem X câu trả lời / Xem thêm / View replies"* trên DOM (bỏ qua nút *"Ẩn / Hide / Trả lời / Reply"*), có theo dõi stall theo từng thread để không lặp vô hạn.                                                                                                                                                                         |
| `_parse_comment_items(payload)`             | Hàm nội bộ               | Đọc JSON từ `/api/comment/list/` (gồm cả `reply_comment` preview) và `/api/comment/list/reply/` để bóc `comment_id`, `is_reply`, `parent_comment_id`, `reply_to_comment_id`, `reply_to_username`, `likes`, `reply_count`, `created_at`.                                                                                                              |
| `crawl_tiktok_comments(...)`                | Hàm chính                 | Mở Microsoft Edge thật (`channel="msedge"`, dùng `DEFAULT_BROWSER_PROFILE_DIR` nếu bật persistent profile), tạm dừng xử lý popup/CAPTCHA nếu bật, cuộn + mở rộng reply tới khi đủ `max_comments` (mặc định `500`, `max_replies_per_comment=3`), sắp xếp bình luận gốc theo `likes` giảm dần và gom reply ngay bên dưới bình luận cha (reply mồ côi xếp cuối theo `likes` giảm dần) qua `_sort_comment_rows_by_likes()`, ghi ra `data/<post_id>/raw_comments.csv` (**11 cột**: trên dòng reply, `comment_id` để trống, ID trả lời nằm ở `reply_id` và vẫn giữ `parent_comment_id`). |
| `load_comments_dataframe(source)`           | Hàm tiện ích             | Đọc `.csv` hoặc `.json` (hỗ trợ cả tiêu đề 2 dòng xuất từ pipeline, ép kiểu `str` cho các cột ID 19 chữ số; **tương thích ngược** với cả CSV **11 cột** mới, CSV **12 cột** cũ lẫn CSV **10 cột** chỉ có `reply_id`), chuẩn hóa cột `"comment"` cùng đầy đủ 12 cột metadata chuẩn (`_NORMALIZED_COMMENT_COLUMNS`). |

### 3.3. `src/models/llm_client.py` (650 dòng) — Lớp trừu tượng Dual-Provider AI & Google Gemini Fallback (`src/models/__init__.py`: 56 dòng)

`llm_client.py` cung cấp giao diện thống nhất cho cả **Giai đoạn 1 (`MediaAnalyzer`)** và **Giai đoạn 4 (`GemmaAuditor`)** theo nguyên tắc: **ưu tiên Local Ollama (`gemma4-e2b-opt`), tự động chuyển sang Google Gemini API nếu Ollama tắt hoặc mất kết nối**.

| Thành phần | Loại | Vai trò & logic hoạt động |
| :--- | :--- | :--- |
| `DEFAULT_*` & `DEFAULT_GEMINI_FALLBACK_MODELS` | Hằng số cấu hình | `DEFAULT_OLLAMA_URL = "http://localhost:11434"`, `DEFAULT_OLLAMA_MODEL = "gemma4-e2b-opt"`, `DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"`, `DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"`, và **chuỗi 6 model fallback mặc định**: `("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.8-flash", "gemini-flash-latest")`. |
| `_RETRYABLE_STATUS_CODES` & `_FALLBACKABLE_STATUS_CODES` | Tập mã HTTP | `_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}` (retry có giãn cách trên cùng model); `_FALLBACKABLE_STATUS_CODES = {404, 429, 500, 502, 503, 504}` (chuyển sang model kế tiếp); `{400, 401, 403}` dừng ngay do sai khóa API. |
| `load_project_env(env_path, override=False)` & `resolve_gemini_api_key(...)` | Hàm `.env` Hot-Reload | Tìm `.env` ở `cwd` hoặc gốc dự án, đọc bằng `python-dotenv` (`dotenv_values`) hoặc parser dự phòng `_parse_env_file_dict()`. Theo dõi tập khóa `_DOTENV_MANAGED_KEYS` để **hot-reload trong Jupyter** (cập nhật giá trị mới và xóa khóa bị gỡ mà không cần restart kernel). Bỏ qua các chuỗi placeholder (`_API_KEY_PLACEHOLDERS`), hỗ trợ `GEMINI_API_KEY` và `GOOGLE_API_KEY`. |
| `format_ai_display_name(provider, model_name)` | Hàm tiện ích | Chuẩn hóa tên hiển thị trong log, `report.json` và `report.html`, ví dụ `"Gemma 4 E2B (Local)"` hoặc `"Gemini 3.5 Flash Lite (Google API)"`. |
| `LLMClient.check_ready(timeout=6.0)` | Phương thức | Kiểm tra `_check_ollama_ready()` (`GET /api/tags`, khớp tag model) trước; nếu thất bại, gọi `_check_gemini_ready()` (`GET /v1beta/models/{model_id}` qua chuỗi ứng viên, tự gợi ý model Flash khả dụng bằng `_list_available_gemini_flash_models()` nếu tất cả đều `404`), cập nhật `active_provider`, `fallback_used`, `fallback_reason`. |
| `LLMClient.chat_json_text(messages, schema, think=False)` | Phương thức chính | Gọi `_call_ollama_chat()` (khi `active_provider == "local"`, truyền `num_ctx=16384`, `temperature=0.1`, `repeat_penalty=1.05`, `format=schema`); nếu gặp `ConnectionError` giữa chừng, tự fallback sang `_call_gemini_generate()`. |
| `LLMClient._build_gemini_payload(...)` & `_call_gemini_generate(...)` | Phương thức nội bộ | Chuyển `system` → `systemInstruction`, ảnh base64 → `inlineData` (`image/jpeg`), gắn `responseMimeType="application/json"`, `responseJsonSchema=schema`, và tắt `thinkingConfig: {"thinkingBudget": 0}` cho dòng Gemini `2.5` khi `think=False`. Retry tối đa `min(max_retries, 2)` (model đầu) / `min(max_retries, 1)` (model dự phòng) với exponential backoff `min(8.0, 2**attempt)` hoặc `Retry-After` `[1.0, 8.0]s` trước khi chuyển tiếp trong chuỗi 6 model; trích text bỏ qua part `thought=True`. |
| `LLMClient.unload_local_model()` | Phương thức | Gửi `{"model": self.ollama_model, "keep_alive": 0}` tới `/api/chat` để xả sạch VRAM khi `active_provider == "local"` (bỏ qua nếu đang chạy Google API). |

### 3.4. `src/models/media_context.py` (924 dòng) — Giai đoạn 1: AI Đầu vào (Gemma 4 E2B / Gemini + Whisper)

| Thành phần                                  | Loại                       | Vai trò & logic hoạt động                                                                                                                                                                                                                                                                                                                                                            |
| :-------------------------------------------- | :-------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MEDIA_RESPONSE_SCHEMA`                     | `dict` (JSON Schema)      | Schema Evidence-First **11 trường** bắt buộc: 3 trường trích xuất bằng chứng trước (`chu_tren_man_hinh`, `dien_bien_hinh_anh`, `chi_tiet_va_luan_diem`) → `tom_tat_ngan` (cốt lõi 3–5 câu) → 7 trường phân loại (`chu_de_chinh`, `muc_dich_chinh`, `quan_diem_noi_dung`, `doi_tuong_chinh`, `sac_thai_noi_dung`, `tu_khoa`, `luu_y_danh_gia_comment`).                                  |
| `MediaAnalysisResult`                       | `dataclass` (17 trường) | Lưu toàn bộ 11 trường ngữ cảnh + thông tin kỹ thuật (`media_type`, `source_paths`, `num_frames_used`, `has_audio`, `caption`, `transcript`).                                                                                                                                                                                                      |
| `MediaAnalyzer.extract_video_frames(...)`   | Phương thức              | Bỏ 3% đầu (fade-in) & 5% cuối (outro), lấy `max_frames=8` khung hình `768px` (JPEG 90), đọc timestamp thực (`CAP_PROP_POS_MSEC`), có fallback đọc tuần tự resize ngay để chống OOM trên video VFR, và đóng dấu nhãn `F1 00:02` sau khi resize.                                                                                                               |
| `MediaAnalyzer._decode_audio_16k_mono(...)` | Phương thức              | Dùng `av` (**PyAV**) đọc luồng audio từ `.mp4` và resample sang mảng `float32` đơn kênh `16.000 Hz` trực tiếp trong RAM.                                                                                                                                                                                                                                      |
| `MediaAnalyzer.transcribe_audio(...)`       | Phương thức              | Nạp `WhisperModel("small", device="cpu", compute_type="int8")`, lọc `#hashtag`/`@mention`/URL/emoji trước khi truyền `initial_prompt`, bật `condition_on_previous_text=False`, lọc `no_speech_prob < 0.7`, xuất lời thoại kèm mốc thời gian `[MM:SS-MM:SS]`.                                                                                                  |
| `MediaAnalyzer.analyze(...)`                | Phương thức chính       | Hỗ trợ tự động **2-pass** khi bài slideshow dài hơn `max_frames` (Pass 1 đọc OCR theo lô 4 ảnh, Pass 2 tổng hợp JSON 11 trường), truyền `num_ctx=16384`, `repeat_penalty=1.1`, `temperature=0.1`.                                                                                                                                                              |
| `unload_ollama_model() / unload_whisper_model()` | Phương thức         | Đẩy Gemma 4 E2B khỏi VRAM (`keep_alive=0`) và giải phóng Faster-Whisper khỏi RAM (`gc.collect()`) ngay sau Giai đoạn 1.                                                                                                                                                                                                                                      |

### 3.5. `src/preprocessing/text_cleaner.py` (991 dòng) — Giai đoạn 2: NLP & Lọc nhiễu song ngữ (`src/preprocessing/__init__.py`: 15 dòng)

| Thành phần                                        | Loại                       | Vai trò & logic hoạt động                                                                                                                                                                                                                                                                                                                                                                      |
| :-------------------------------------------------- | :-------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `PreprocessedComment`                             | `dataclass` (13 trường) | Chứa `original_text`, `cleaned_text`, `segmented_text`, `ml_text`, `tokens`, `language` (`vi` \| `en` \| `other`), `is_valid`, `filter_reason`, `is_duplicate`, `has_sarcasm_signal`, `matched_video_terms`, `context_relevance`, `is_on_topic`.                                                                                                                     |
| `normalize_tiktok_emojis(text)`                   | Hàm                        | Chuyển **23 mã emoji chữ** của TikTok (`TIKTOK_TEXT_EMOJI_MAP`, như `[Cười chảy nước mắt]`, `[Khóc]`, `[Yêu]`, `[Nổi giận]`) về đúng ký tự Unicode (`😂`, `😭`, `❤️`, `😡`).                                                                                                                                                                                                              |
| `detect_language(text)`                           | Hàm 4 tầng                | 1) Có chữ ngoài Latin (Nga, Trung, Nhật, Hàn, Ả Rập...) → `other`; 2) Có từ chức năng/ký tự riêng Tây Ban Nha/Bồ Đào Nha/Pháp nhưng thiếu dấu riêng tiếng Việt → `other`; 3) Có dấu riêng Việt (`ă, â, đ, ê, ô, ơ, ư`, thanh hỏi/ngã/nặng...) hoặc ≥ 2 từ chức năng Việt → `vi`; 4) Chữ ASCII / có từ chức năng tiếng Anh → `en`. |
| `clean_comment_text(...)`                         | Hàm                        | Chuẩn hóa Unicode NFKC, xóa khoảng trắng thừa; với tiếng Việt thay thế **38 từ teencode an toàn** (`TEENCODE_MAP`: `ko`/`k` → `không`, `dc`/`đc` → `được`, `mn` → `mọi người`, `cx` → `cũng`...) và chủ động giữ nguyên các từ đa nghĩa dễ gây hiểu nhầm (`bt`, `v`, `t`).                                                                        |
| `_safe_word_tokenize / _safe_pos_tag / _safe_ner` | Hàm bọc `underthesea`   | Gọi thư viện `underthesea` cho tiếng Việt (`word_tokenize(..., format="text")` để nối từ ghép bằng `_`), với tiếng Anh tách từ đơn giản giữ lại nguyên âm và emoji.                                                                                                                                                                                                   |
| `_is_name_only_comment(...)`                      | Hàm                        | Dùng `pos_tag` (`Np`) và `ner` (`PER`) kiểm tra xem toàn bộ câu có phải chỉ là tên người hay không. Có 3 lá chắn chống lọc nhầm: bỏ qua chuỗi viết hoa toàn bộ (`ALL-CAPS` như `"HOLY TRANSITION"`), yêu cầu ít nhất 2 từ chữ cái, và kiểm tra không chứa từ ngữ cảm xúc theo token nguyên vẹn.                                             |
| `_detect_filter_reason(...)`                      | Hàm                        | Quyết định mã lọc: `FILTERED_EMPTY`, `FILTERED_UNSUPPORTED_LANG`, `FILTERED_URL_OR_SYMBOL`, `FILTERED_TAG_FRIEND`, `FILTERED_NAME_ONLY`, `FILTERED_SPAM_AD`, `FILTERED_MEANINGLESS`, hoặc `""` (hợp lệ).                                                                                                                                                                         |
| `_has_sarcasm_signal(...)`                        | Hàm                        | Gắn `True` nếu phát hiện dấu hiệu nói mỉa như `cười muốn bịnh`, `cười xỉu`, `diễn sâu`, `hề hước`, hoặc từ khen đi kèm emoji `😂`/`🤣`/`🙄`/`🤡`.                                                                                                                                                                                                       |
| `TextPreprocessor.process_batch(comments)`        | Phương thức              | Xử lý hàng loạt tất cả bình luận, chuẩn hóa và đánh dấu cờ trùng lặp `is_duplicate` (không phân biệt chữ hoa/thường sau khi đã thấy bản đầu tiên).                                                                                                                                                                                                                 |
| `extract_keywords_tfidf(...)`                     | Hàm                        | Dùng `TfidfVectorizer(ngram_range=(1, 2))` trên tập `ml_text` (đã loại stopword song ngữ Việt–Anh) để lấy Top 10 từ khóa cho 3 nhóm: `overall`, `positive`, `negative`.                                                                                                                                                                                                   |

### 3.6. `src/models/classical_ml.py` (3.019 dòng) — Giai đoạn 3A: Classical ML v4 (4 họ thuật toán chuẩn + Smart OOF Meta-Ensemble) & Từ điển song ngữ

*(Xem chi tiết toán học, lưới siêu tham số và bảng benchmark đầy đủ từng lớp tại [STAGE3_DEEP_DIVE.md](STAGE3_DEEP_DIVE.md).)*

| Thành phần | Loại | Vai trò & logic hoạt động |
| :--- | :--- | :--- |
| `BilingualLexiconScorer` | Lớp luật & từ điển | Chấm điểm cảm xúc dựa trên từ điển dương/âm riêng cho `vi` (`50` dương / `68` âm) và `en` (`47` dương / `40` âm), xử lý tăng/giảm cường độ (`±2` từ: ×`1.35` / ×`0.70`), phủ định (`2` từ trước, hỗ trợ `"chứ không"` / `"no more"`), rút gọn ký tự lặp (`en`) và quy đổi qua hàm mũ `exp(...)` về `{POS, NEG, NEU}`. |
| `CORE_POLARITY_MODEL_KEYS` / `CORE_EMOTION_MODEL_KEYS` & `*_META` | Hằng số cấu hình | Định nghĩa **5 mô hình lõi tuyến tính/SVM + Meta-Ensemble** (`tfidf_lr`, `tfidf_ridge`, `tfidf_sgd`, `tfidf_svm`, `tfidf_nbsvm`, `ml_ensemble`) và **4 lõi Emotion + Ensemble** (`emo_lr`, `emo_ridge`, `emo_sgd`, `emo_svm`, `emo_ensemble`), cùng `POLARITY_MODEL_META` / `EMOTION_MODEL_META` phân vào **4 họ thuật toán chuẩn** (*Generative*, *Linear*, *Margin / SVM*, *Tree-based*). |
| `_SocialLexiconFeatureTransformer` & `_SharedSVDSocialTransformer` | Bộ trích xuất đặc trưng | Tạo **3 nhánh song song**: **Word TF-IDF (`1–3 n-gram`, `max_features=35000`)**, **Char-WB TF-IDF (`3–5 n-gram`, `max_features=30000`)**, và **15 Social/Lexicon Features** chuẩn hóa phi âm trong `[0, 1]` (`pos/neg/neu_lex_score`, `pos/neg_lex_strength`, `lex_margin_pos/neg`, `has_negation`, `has_intensifier`, `excl_ratio`, `quest_ratio`, `upper_ratio`, `char_len_norm`, `word_count_norm`, `emoji_repeat_signal`). Ba mô hình mở rộng (`tfidf_rbf_svm`, `tfidf_rf`, `tfidf_tree`) dùng **1 bộ `_SharedSVDSocialTransformer(n_components=96, dtype=float32)`** dùng chung để nén khối TF-IDF và giữ nguyên **15 Social Features nguyên bản** (tổng `111` chiều). |
| `_load_vi_corpora() / _load_en_corpora()` | Hàm tải dữ liệu | Tải CSV/Parquet trực tiếp không cần `datasets`/`pyarrow`: Polarity VI (`h-i-e-u/vietnamese-SA-dataset` + `ura-hcmut/UIT-VSMEC` quy đổi), Polarity EN (`cardiffnlp/tweeteval`), Emotion VI (`ura-hcmut/UIT-VSMEC`), Emotion EN (`cardiffnlp/tweeteval` + `dair-ai/emotion` + tập bổ sung train/test tách rời chống leakage). |
| `_LanguageMLBundle` (`ML_BUNDLE_SCHEMA_VERSION = 4`) | Lớp per-language | Huấn luyện & tuning cho **10 mô hình Polarity thuộc 4 họ** (`MultinomialNB`, `ComplementNB(norm=False)`, `LogisticRegression`, `RidgeClassifier` + `CalibratedClassifierCV(method="sigmoid")`, `SGDClassifier(log_loss/modified_huber)`, `LinearSVC` + Platt sigmoid, `_NBSVMClassifier`, `Subsampled 3500 Calibrated RBF-SVM`, `_SmallBatchSafeRF(n_estimators=150)`, `HistGradientBoosting`), **Smart OOF Meta-Ensemble** (3-fold `StratifiedKFold` so sánh `oof_stacking_lr`, `top4_weighted_soft_vote` và `top4_uniform_soft_vote`), và **6+1 mô hình ML Emotion**. Lưu **cache tách lớp v4** (`polarity_core.joblib` `< 16 MB` nạp `< 0.5s`, lazy `polarity_extended.joblib` khi `--full-models`, lazy `emotion_ml_model.joblib`). |
| `ClassicalMLSuite` | Lớp tổng hợp | Cung cấp `ensure_loaded(lang)`, `predict_polarity_all(texts, languages, full_models=False)`, `predict_emotion_all(texts, languages, full_models=False)` tự định tuyến `vi`/`en` và tổng hợp `last_polarity_timings` / `last_emotion_timings`; hỗ trợ CLI `python -m src.models.classical_ml --lang vi en --retrain`. |

### 3.7. `src/models/sentiment_engine.py` (1.466 dòng) — Giai đoạn 3B: Kiến trúc 3 Tầng, Học sâu & Context Alignment

| Thành phần | Chi tiết xử lý |
| :--- | :--- |
| `AnalyzedComment` (`dataclass`) | Lưu toàn bộ metadata, tiền xử lý, kết quả chính (`polarity_*`, `emotion_*`), ngữ cảnh video (`is_on_topic`, `context_relevance`, `matched_video_terms`, `context_alignment`), nhãn dự đoán riêng của các mô hình Classical ML v4 + Lexicon, Deep Learning (`pred_phobert`, `pred_visobert`, `pred_roberta`), và Emotion ML. |
| `_HFSequenceClassifier` & `RuntimeProfile` | Nạp lười 5 mô hình HuggingFace, khử trùng lặp chuỗi đầu vào, sắp xếp giảm dần theo độ dài trước khi chia batch (`max_length=256`) để giảm padding; tự bật **CUDA FP16 + `sequential_offload`** trên GPU `3–6 GB` VRAM, hoặc **Dynamic INT8 quantization** (`--cpu-quantize`) trên CPU; tự giảm đôi `batch_size` khi OOM và fallback an toàn về CPU. |
| `CommentAnalyzer(engine_mode="hybrid" \| "classical", ...)` | - **Chế độ `hybrid` (mặc định):** Kết hợp Transformer (`PhoBERT`, `ViSoBERT`, `Twitter-RoBERTa`, `PhoBERT-Emotion`, `DistilRoBERTa-Emotion`) với `ML Meta-Ensemble v4` và `Lexicon`. Tự động bỏ qua Transformer cho ngôn ngữ thiểu số có `< min_dl_lang_count` (`5`) bình luận (dùng `ML + Lexicon` và `emo_ensemble` thay thế để tiết kiệm thời gian nạp model).<br>- **Chế độ `classical`:** Bỏ qua hoàn toàn `torch`/`transformers` (0% Deep Learning), dùng **`0.85 * ML_Ensemble + 0.15 * Lexicon`** cho Polarity và **`ML_Emotion_Ensemble`** cho Emotion; bổ sung bộ giảm nhiễu cảm xúc EN trung tính (`NEU` & `emo_conf < 0.72` không có cue mạnh $\to$ `"Other"`). |
| Trọng số **Confidence-Weighted Ensemble** (`_branch_weight` + `_ensemble_formula_info()`) | Nhân trọng số cơ sở của từng nhánh với hệ số sắc nét `clamp(0.55 + margin, 0.35, 1.35)` rồi **chuẩn hóa tổng xác suất về `1.0` trước khi chạy 4 luật hậu xử lý**:<br>- **Hybrid (`vi`):** `0.40 × PhoBERT + 0.20 × ViSoBERT + 0.25 × ML_Ensemble_VI + 0.15 × Lexicon_VI`<br>- **Hybrid (`en`):** `0.60 × Twitter-RoBERTa + 0.25 × ML_Ensemble_EN + 0.15 × Lexicon_EN`<br>- **Classical / Tail `< min_dl_lang_count`:** `0.85 × ML_Ensemble + 0.15 × Lexicon` |
| 4 luật hậu xử lý ngữ cảnh & cảm xúc (sau chuẩn hóa) | 1) **Bảo vệ thực thể & lời khen xúc động** (`_extract_protected_media_terms` giữ thực thể `>= 3` ký tự và viết hoa toàn bộ `>= 2` ký tự; tăng `POS` khi không mỉa mai/phản bác); 2) **Trêu vui có emoji cười** (`_PLAYFUL_LAUGH_PATTERN`) giảm phạt `NEG` giả (mạnh hơn trên video hài); 3) **Phản bác/mỉa mai có kiểm tra phủ định** (`_has_active_pattern(..., _DISAGREEMENT_CUE_PATTERN)`) kéo các ca mỉa mai nhận nhầm `POS` về `NEG`; 4) **Nhất quán Emotion–Polarity** (`Anger`/`Disgust`/`Fear`, `emo_conf >= 0.60`, `lex_NEG >= 0.55`). |
| `compute_polarity_score(...)` | Quy đổi xác suất cuối thành điểm liên tục `[-1.0, +1.0]` với các dải **không chồng lấn** khớp `polarity_label`: **`NEG` $\le -0.16$** (`[-1.0, -0.16]`), **`NEU` $\in [-0.14, +0.14]$**, **`POS` $\ge +0.16$** (`[+0.16, +1.0]`). |
| `needs_audit`, `_build_confidence_distribution()` & `summarize()` | Đánh dấu `needs_audit = True` khi mô hình bất đồng (`ViSoBERT != PhoBERT` hoặc `SVM != NBSVM` / `LR != SVM`), `polarity_confidence < 0.65`, `has_sarcasm_signal`, hoặc `extra_needs_audit`. `summarize()` tính phân bố 3 mức độ tin cậy (`Cao ≥80%`, `Trung bình 65–80%`, `Cần rà soát <65%` + `branch_agreement_pct`), lưu `runtime_profile` và dùng `_compact_benchmark_metrics()` giữ `report.json` gọn nhẹ. |

### 3.8. `src/models/gemma_auditor.py` (1.068 dòng) — Giai đoạn 4: AI Đầu ra (Đối chiếu & So sánh độc lập)

- **Nguyên tắc độc lập & Disk Cache:** Giai đoạn 4 **không làm thay đổi kết quả thực tế của Giai đoạn 3** (`polarity_*`, `emotion_*`), chỉ đóng vai trò kênh đối chiếu độc lập. Khi chạy `audit_scope="uncertain"` (mặc định), `SentimentPipeline` dùng `_select_smart_audit_indices()` để chọn lọc thông minh các ca có rủi ro cao (`needs_audit`, `has_sarcasm_signal`, độ tự tin thấp, bám sát video và nhiều lượt thích). Hỗ trợ đọc/ghi cache nguyên tử vào `data/<post_id>/audit_cache.json` (`use_audit_cache=True`, tắt bằng `--no-audit-cache`).
- **`GemmaAuditItem` (`dataclass`, 9 trường):** Chứa kết quả đối chiếu độc lập của AI cho từng bình luận (`comment_index`, `gemma_audited`, `gemma_polarity`, `gemma_emotion`, `gemma_emotion_vi`, `gemma_is_sarcasm`, `gemma_agrees_polarity`, `gemma_agrees_emotion`, `gemma_reason`).
- **`_format_video_context(media_result)`:** Đóng gói ngữ cảnh video từ Giai đoạn 1 thành văn bản ngắn gọn đưa vào đầu mỗi batch gửi AI chấm bình luận.
- **`GemmaAuditor.audit_comments(...)`:** Tích hợp `LLMClient` (`src/models/llm_client.py`), chia bình luận được chọn thành từng lô **`batch_size = 8`** (Local Ollama) hoặc **`20`** (Google Gemini API fallback), gọi với `temperature=0.1`, ép `BATCH_AUDIT_SCHEMA`, chuẩn hóa mỉa mai qua `_normalize_gemma_polarity()`.
- **`build_model_comparison(analyzed, audits, timings, full_models=False)`:** Gắn `model_key` và `tier` (`base` | `ensemble` | `system` | `reference`), lấy `inference_time_sec` đo riêng từng mô hình. Khi `full_models=False` (mặc định): xuất **Core Top-5 ML (`LR`, `Ridge`, `SGD`, `LinearSVC`, `NBSVM`) + `ml_ensemble` + `Bilingual Lexicon + Rules` + (DL nếu Hybrid) + `Hệ thống chính`**, và nhánh Emotion gồm DL Emotion (ở `hybrid`) hoặc 4 lõi + `emo_ensemble` + Hệ thống chính (ở `classical`). Khi `full_models=True`: xuất đủ **10+1 Polarity** và **6+1 Emotion**. Nếu có AI Audit, tính thêm `agreement_vs_ai_pct`, `macro_f1_vs_ai` và `cohen_kappa_vs_ai`.
- **`GemmaAuditor.generate_overall_verdict(...)`:** Gửi bảng tổng hợp đối chiếu để AI sinh JSON theo `VERDICT_SCHEMA` gồm `accuracy_verdict`, `best_model`, `strengths`, `weaknesses`, và `summary_vi`.

### 3.9. `src/visualization.py` (964 dòng), `src/report_html.py` (2.043 dòng) & `src/pipeline.py` (1.976 dòng)

- **`src/visualization.py` (964 dòng):** Xuất **2 tệp PNG tự động** (`dashboard_overview.png`, `dashboard_models.png`) và duy trì **`dashboard.png`** (`plot_sentiment_dashboard()`, `16.5×10.8` inch) qua `--save-chart`:
  + **`plot_overview_dashboard(report, save_path)` (`dashboard_overview.png`, `16.5×10.6` inch):** Sắc thái Polarity (`_draw_polarity_panel`: tự động chuyển sang cột đôi tỷ lệ `%` khi AI Audit chấm tập con), 7 cung bậc cảm xúc (bảng màu chuẩn thống nhất toàn hệ thống), Bám sát nội dung video (`On-topic` vs `Off-topic`), và Top từ khóa TF-IDF (`POS` xanh ↔ `NEG` đỏ).
  + **`plot_models_dashboard(report, save_path)` (`dashboard_models.png`, `17.0×11.2` inch):** Góc trên–trái: Phân bố dự đoán / So sánh vs AI theo tầng (`Classical ML`, `Từ điển & Luật`, `Deep Learning`, `Hệ thống chính`, `AI Đối chiếu`); Góc trên–phải: Benchmark Offline (`Macro-F1 %` trên tập test chuẩn, tách rõ **Core đang bật**, **ML Meta-Ensemble**, và **Mở rộng (tắt)** màu xám nhạt); Góc dưới–trái: Tốc độ suy luận thang Log (`ms` / `s`); Góc dưới–phải: **Độ tin cậy & Đồng thuận trên Video hiện tại** (`_draw_confidence_distribution_panel`: cột chồng `Cao ≥80%`, `Trung bình 65–80%`, `Cần rà soát <65%` kèm `branch_agreement_pct`).
- **`src/report_html.py` (2.043 dòng — `generate_html_report()`):** Sinh báo cáo HTML tương tác 1 tệp tự chứa (**100% offline**, CSS + Vanilla JS inline, hỗ trợ xuất CSV trực tiếp trên trình duyệt) gồm **4 khu vực chính**:
  1. **1. Tổng quan Khán giả (`#overview`):** KPI cards, ngữ cảnh video, biểu đồ cột/ngang inline SVG & kết luận AI.
  2. **2. Tiêu biểu & Từ khóa:** Top bình luận `POS`/`NEU`/`NEG` và từ khóa nổi bật TF-IDF.
  3. **3. Khám phá Bình luận (`#xray` — Comment X-Ray):** Dữ liệu JSON bình luận nhúng sắp theo cha–con khớp `stt` 1–1 với CSV, phân trang, tìm kiếm & lọc nhanh (`Ca khó`, `Mỉa mai`, `Mô hình bất đồng`, `Bám sát video`...), ngăn chi tiết hiển thị phiếu bầu từng mô hình.
  4. **4. Kiến trúc 3 Tầng & Pipeline (`#models`):** Sơ đồ luồng `GĐ 0` → `GĐ 5`, `RuntimeProfile`, công thức `ensemble_formula`, bảng so sánh theo tầng và ma trận đồng thuận.
- **`SentimentPipeline` (`src/pipeline.py`, 1.976 dòng):** Điều phối khép kín `GĐ 0` → `GĐ 5` (đo riêng timer `GĐ 5` và ghi `exported_files` + `runtime_profile` vào `report.json`), tích hợp `--engine hybrid | classical`, `--full-models`, `--retrain-ml`, `--device auto`, `--cpu-quantize`, `--min-dl-lang-count 5`, `--no-audit-cache`, `--deduplicate-stats` (mặc định). Xuất **8 tệp tự động** ra `outputs/<run_name>/` (và tệp thứ 9 `dashboard.png` qua `--save-chart`).

### 3.10. `src/runtime_profile.py` (293 dòng) — Tự động thích ứng phần cứng đa nền tảng

- **`detect_runtime_profile(requested_device="auto", cpu_quantize=False)`:** Tự động phát hiện hệ điều hành (`win32`/`linux`/`darwin`), số nhân CPU, dung lượng RAM (`psutil` / Win32 API / `/proc/meminfo` / `sysctl`), GPU NVIDIA CUDA (tên GPU & VRAM thực tế) và Apple Silicon MPS.
- **Quyết định tham số an toàn (`RuntimeProfile`):**
  - Tự bật `dl_use_fp16 = True` khi `CUDA VRAM >= 3.0 GB` và **`dl_sequential_offload = True`** khi `3.0 <= VRAM < 6.0 GB` (đẩy từng model lên CUDA rồi giải phóng về CPU sau mỗi model).
  - Chọn `dl_batch_size` (`64` với VRAM $\ge 6$ GB; `32` với VRAM $3\text{–}6$ GB / MPS / CPU $\ge 12$ GB RAM; `16` với VRAM $< 3$ GB hoặc CPU $< 12$ GB RAM).
  - Thiết lập `whisper_device` / `whisper_compute_type` (`cuda/int8_float16` hoặc `float16` trên GPU $\ge 3$ GB; `cpu/int8` khi không có GPU), `ml_train_workers` (`1` nếu RAM $< 8$ GB, ngược lại `min(4, cpu-1)`), và gọi `apply_cpu_thread_settings()` để giới hạn `torch.set_num_threads()`.

---

## 4. Từ điển dữ liệu đầu vào & mô hình lưu đệm (`data/` và `models/`)

### 4.1. `data/<post_id>/metadata.json` — Giải thích đủ 13 thuộc tính

| STT | Tên thuộc tính | Kiểu                 | Ý nghĩa & Nguồn tạo                                                                                                                                |
| :-- | :---------------- | :-------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | `url`           | `str`               | Đường dẫn TikTok gốc người dùng truyền vào.                                                                                                  |
| 2   | `resolved_url`  | `str`               | Đường dẫn đầy đủ sau khi giải mã short link (`vt.tiktok.com` → `www.tiktok.com/@user/video/...`).                                       |
| 3   | `post_id`       | `str`               | Mã định danh duy nhất của bài đăng TikTok (ví dụ `"7709458511838612744"`), dùng làm tên thư mục trong cả `data/` và `outputs/`. |
| 4   | `media_type`    | `str`               | Loại nội dung: `"video"` (bài đăng video) hoặc `"images"` (bài đăng trượt ảnh Photo Mode).                                             |
| 5   | `media_paths`   | `list[str]`         | Danh sách đường dẫn tới tệp video (`video.mp4`) hoặc các ảnh đã tải về.                                                                |
| 6   | `caption`       | `str`               | Nội dung mô tả bài đăng lấy từ trường `description` của `yt-dlp` (hoặc DOM trang web ở Photo Mode).                                   |
| 7   | `hashtags`      | `list[str]`         | Danh sách các hashtag `#...` trích xuất từ `caption` qua `extract_hashtags()`.                                                              |
| 8   | `uploader`      | `str`               | Tên định danh (`handle` / `uploader_id`) của chủ kênh đăng video (ví dụ `"ducreaction"`).                                              |
| 9   | `title`         | `str`               | Tiêu đề bài đăng trên TikTok (do `yt-dlp` trích xuất).                                                                                      |
| 10  | `duration`      | `float` \| `null` | Thời lượng video tính bằng giây (`245.0` giây; `null` nếu là bài đăng ảnh).                                                           |
| 11  | `like_count`    | `int`               | Tổng số lượt tim (likes) của bài đăng tại thời điểm thu thập.                                                                             |
| 12  | `comment_count` | `int`               | Tổng số lượng bình luận hiển thị công khai của bài đăng.                                                                                  |
| 13  | `metadata_path` | `str`               | Đường dẫn lưu chính tệp `metadata.json` này.                                                                                                 |

### 4.2. `data/<post_id>/raw_comments.csv` — Giải thích đủ 11 cột (nhóm trả lời theo bình luận gốc)

- **Thứ tự dòng (`_sort_comment_rows_by_likes()`):** Các bình luận gốc (`is_reply == False`) được sắp xếp theo `likes` giảm dần, với các bình luận trả lời (`reply`) được gom trực tiếp ngay bên dưới bình luận cha tương ứng; mọi reply mồ côi (không có bình luận cha trong tệp) được xếp ở cuối và sắp theo `likes` giảm dần.
- **Quy ước ID trên dòng trả lời & tương thích ngược:** Trên dòng reply, `comment_id` được để trống (`""`), ID của câu trả lời được ghi vào `reply_id`, còn `parent_comment_id` vẫn được giữ nguyên để đảm bảo liên kết cha–con không mất dữ liệu. Khi đọc lại bằng `load_comments_dataframe()`, hệ thống **tương thích ngược** với cả tệp 11 cột mới, tệp 12 cột cũ (có `reply_to_comment_id`, `reply_to_username`) và tệp 10 cột chỉ có `reply_id` (tự khôi phục `comment_id` từ `reply_id` và suy luận `parent_comment_id` nếu thiếu).

| STT | Tên cột               | Kiểu   | Ví dụ thực tế                                  | Ý nghĩa                                                                                                              |
| :-- | :---------------------- | :------ | :------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------- |
| 1   | `comment`             | `str` | `"ê làm sao mà D có được cái giọng..."` | Nội dung nguyên văn của bình luận thu thập từ TikTok (chưa qua lọc hay chuẩn hóa).                         |
| 2   | `comment_id`          | `str` | `"7709509346682979093"`                          | Mã định danh duy nhất của bình luận chính trên hệ thống TikTok (`cid`), lưu dạng chuỗi tránh sai số float (**để trống trên dòng reply**). |
| 3   | `is_reply`            | `bool` | `False` / `True`                                | Đánh dấu `True` nếu đây là bình luận trả lời (reply) dưới một bình luận khác.                               |
| 4   | `reply_id`            | `str` | `"7709510000000000001"`                          | Mã định danh của bình luận trả lời (`cid`) khi `is_reply == True` (rỗng nếu là bình luận chính).            |
| 5   | `parent_comment_id`   | `str` | `"7709509346682979093"`                          | Mã `comment_id` của bình luận gốc (rỗng nếu là bình luận chính), giữ nguyên để bảo toàn liên kết cha–con.   |
| 6   | `username`            | `str` | `"flaycnn"`                                      | Tên tài khoản (`unique_id`) của người bình luận.                                                             |
| 7   | `nickname`            | `str` | `"mây trời lơ ngơ ☁️"`                     | Tên hiển thị của người bình luận.                                                                              |
| 8   | `likes`               | `int` | `3230`                                           | Số lượt thích (tim) của bình luận; dùng để sắp xếp bình luận gốc (và reply mồ côi) giảm dần cũng như `top_examples`. |
| 9   | `reply_count`         | `int` | `16`                                             | Số lượng phản hồi con dưới bình luận này.                                                                    |
| 10  | `created_at`          | `str` | `"2026-11-18 20:54:06"`                          | Thời điểm đăng bình luận đã quy đổi từ Unix timestamp sang định dạng `YYYY-MM-DD HH:MM:SS`.           |
| 11  | `post_url`            | `str` | `"https://www.tiktok.com/@ducreaction/..."`      | Đường dẫn bài đăng TikTok nơi thu thập bình luận.                                                           |

### 4.3. Kho đệm mô hình Học máy cổ điển (`models/classical_ml/{vi,en}/`)

Mỗi thư mục ngôn ngữ (`vi/` và `en/`) chứa **4 tệp chuẩn schema v4** (`ML_BUNDLE_SCHEMA_VERSION = 4`) được sinh tự động ở lần chạy đầu tiên (hoặc huấn luyện lại bằng `--retrain-ml` / `python -m src.models.classical_ml --retrain`), tối ưu cơ chế **nạp lười tách lớp**:

- **`polarity_core.joblib`** *(VI: `14.60 MB`, EN: `15.95 MB` — giảm > 90% dung lượng so với v3; nạp `< 0.5s`)*: Lưu `schema_version = 4`, `polarity_vectorizer` (`word 1–3`, `char_wb 3–5`, `15 Social Features`) cùng **5 mô hình Polarity lõi + Smart OOF Meta-Ensemble** (`tfidf_lr`, `tfidf_ridge`, `tfidf_sgd`, `tfidf_svm`, `tfidf_nbsvm`, `ml_ensemble`).
- **`polarity_extended.joblib`** *(VI: `71.11 MB`, EN: `86.61 MB`)*: Lưu `_SharedSVDSocialTransformer(96, float32)` dùng chung và 5 mô hình mở rộng (`tfidf_nb`, `tfidf_cnb`, `tfidf_rbf_svm`, `tfidf_rf`, `tfidf_tree`). Chỉ nạp khi truyền `--full-models`.
- **`emotion_ml_model.joblib`** *(VI: `15.89 MB`, EN: `31.73 MB`)*: Lưu `emotion_vectorizer` cùng **6+1 mô hình phân loại 7 cung bậc cảm xúc** (`emo_cnb`, `emo_lr`, `emo_ridge`, `emo_svm`, `emo_nbsvm`, `emo_sgd`, `emo_ensemble`). Chỉ nạp khi chạy `--engine classical`, `--full-models`, hoặc có ngôn ngữ thiểu số `< min_dl_lang_count` ở `hybrid`.
- **`benchmark_metrics.json`** *(0.04 MB)*: Ghi lại `schema_version = 4`, `feature_pipeline`, `polarity_ensemble_selection`, metrics chi tiết (`accuracy`, `macro_f1`, `weighted_f1`, `per_class`, `confusion_matrix`, `best_params`) cho đủ 10+1 Polarity & 6+1 Emotion, cùng `top_features`.

**Tổng hợp Benchmark thực nghiệm của Classical ML v4 (`benchmark_metrics.json`):**

| Ngôn ngữ & Nhiệm vụ | Tập Train / Test | Chiến lược Ensemble OOF | OOF Macro-F1 | Test Accuracy | Test Macro-F1 | Test Weighted-F1 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Tiếng Việt (`vi`) — Polarity (10+1)** | `36.971` / `4.773` | `oof_stacking_lr` (`top5`: Ridge, SGD, LR, SVM, NBSVM) | `0.7663` | **`0.6520`** | **`0.6519`** | **`0.6528`** |
| **Tiếng Việt (`vi`) — Emotion (6+1)** | `6.234` / `693` | `top4_weighted_soft_vote` (`LR, SGD, Ridge, SVM`) | `0.5458` | `0.5960` | `0.5771` *(LR: `0.5867`)* | `0.5943` |
| **Tiếng Anh (`en`) — Polarity (10+1)** | `45.671` / `12.284` | `oof_stacking_lr` (`top5`: LR, SGD, NBSVM, Ridge, SVM) | `0.6655` | **`0.6340`** | **`0.6334`** | **`0.6331`** |
| **Tiếng Anh (`en`) — Emotion (6+1)** | `9.617` / `2.933` | `oof_stacking_lr` (`top5`: NBSVM, Ridge, LR, SVM, SGD) | `0.8664` | **`0.8063`** | **`0.5415`** *(đã fix leakage)* | **`0.8052`** |

---

## 5. Từ điển dữ liệu kết quả đầu ra (`outputs/<run_name>/`)

Để các công cụ phân tích (Pandas, Excel, Power BI) đọc thẳng không cần cắt chuỗi và người đọc vẫn dễ theo dõi, toàn bộ **4 tệp CSV** đầu ra đều dùng **tiêu đề 1 dòng chuẩn `snake_case`** cùng **giá trị số/boolean thuần túy** (không chứa ký tự `"%"` hay `"—"` trong các cột số), tương thích ngược 100% với `load_comments_dataframe()`, đồng bộ thứ tự dòng 1–1 qua `stt` (và khớp với bảng **Comment X-Ray** trong `report.html`) theo thứ tự bình luận gốc sắp xếp theo `likes` giảm dần và các bình luận trả lời được gom trực tiếp ngay bên dưới bình luận cha (reply mồ côi xếp ở cuối theo `likes` giảm dần):

- **`final_results.csv`**: Bảng kết quả sạch cho người xem/báo cáo (**21 cột lõi** hoặc **29 cột** khi bật AI Audit với nhóm `ai_*`) — gồm `comment_type`, `comment_id`/`reply_id`/`parent_comment_id`, sắc thái/cảm xúc song ngữ, `polarity_score`, `is_on_topic`, `context_relevance` và `needs_review`.
- **`detailed_model_outputs.csv`**: Toàn bộ **ID gốc (`comment_id` / `reply_id`), thuộc tính tiền xử lý, ngữ cảnh video, xác suất và dự đoán từng mô hình** (tối đa **54 cột lõi** khi bật `--full-models` và đủ cả `vi`/`en`, +9 cột `ai_*` khi bật AI Audit; ở chế độ mặc định `full_models=False`, tự động ẩn các cột mở rộng như `pred_nb`, `pred_cnb`, `pred_rbf_svm`, `pred_rf`, `pred_tree`, các cột `pred_emo_*` / `emotion_ml_label` ở `hybrid`, cũng như ẩn cột DL của ngôn ngữ không chạy).
- **`filtered_noise.csv`**: Tách riêng bình luận nhiễu/ngôn ngữ không hỗ trợ (**9 cột**), sắp theo `likes` giảm dần.
- **`model_comparison.csv`**: Bảng so sánh toàn diện các mô hình/nhánh theo tầng (**13 cột lõi** hoặc **16 cột** với `*_vs_ai` khi bật AI Audit). Ở chế độ mặc định (`full_models=False`): hiển thị **Core Top-5 ML (`tfidf_lr`, `tfidf_ridge`, `tfidf_sgd`, `tfidf_svm`, `tfidf_nbsvm`) + `ml_ensemble` + `lexicon` + DL + `system_main`** (`11–12` dòng ở `hybrid`; `13` dòng ở `classical`); khi bật `--full-models`: hiển thị đủ **10+1 Polarity** và **6+1 Emotion**.
- **`report.json`**: Tệp tổng hợp gọn nhẹ (**14 khóa gốc**, bổ sung `runtime_profile`, `exported_files`, `pipeline_stages` 6 bước `GĐ 0`–`GĐ 5`, `confidence_distribution` và `classical_ml_benchmark` rút gọn).
- **`dashboard_overview.png`, `dashboard_models.png` & `dashboard.png`**: 2 bảng biểu đồ 2×2 tự động cho **Tổng quan Khán giả** và **Phân tích & Đánh giá Mô hình** (kèm biểu đồ **Độ tin cậy & Đồng thuận**), cùng biểu đồ tổng hợp gộp thứ 9 (`dashboard.png` từ `plot_sentiment_dashboard()` hoặc `--save-chart`).
- **`report.html`**: Báo cáo tương tác 1 tệp tự chứa (offline) với 4 khu vực trực quan: **1. Tổng quan Khán giả**, **2. Tiêu biểu & Từ khóa**, **3. Khám phá Bình luận (Comment X-Ray)** (đồng bộ `stt` 1–1 và hỗ trợ xuất CSV), **4. Kiến trúc 3 Tầng & Pipeline**.

---

### 5.1. `final_results.csv` — Bảng kết quả sạch (21 cột lõi + 8 cột `ai_*`)

Tệp `final_results.csv` chỉ chứa các **bình luận sạch hợp lệ thuộc Tiếng Việt (`vi`) hoặc Tiếng Anh (`en`)**, được `_sort_rows_by_likes_desc()` sắp xếp theo lượt thích (`likes`) giảm dần ở cấp bình luận gốc và gom các bình luận trả lời ngay bên dưới bình luận cha. Nếu tắt Giai đoạn 4 (`run_ai_audit=False`), 8 cột `ai_*` được tự động ẩn đi.

| STT | Tên cột trong CSV (1 dòng `snake_case`) | Kiểu | Nguồn / Mô hình | Ý nghĩa & Tóm tắt cách tạo |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `stt` | `int` | `pipeline.py` | Số thứ tự `1..N` sau khi sắp bình luận gốc theo `likes` giảm dần và gom reply dưới bình luận cha, **khớp 1–1** với `detailed_model_outputs.csv` và **Comment X-Ray**. |
| 2 | `comment_type` | `str` | `raw_comments.csv` | `"Trả lời"` nếu `is_reply == True` hoặc có `parent_comment_id`, ngược lại `"Bình luận chính"`. |
| 3 | `comment_id` | `str` | `raw_comments.csv` | Mã định danh 19 chữ số của bình luận chính trên TikTok (để trống trên dòng reply). |
| 4 | `reply_id` | `str` | `raw_comments.csv` | Mã định danh của bình luận trả lời khi `is_reply == True` (để trống trên bình luận chính). |
| 5 | `parent_comment_id` | `str` | `raw_comments.csv` | Mã `comment_id` của bình luận cha khi `is_reply == True`. |
| 6 | `username` | `str` | `raw_comments.csv` | Tên tài khoản (`@handle`) của người viết bình luận. |
| 7 | `likes` | `int` | `raw_comments.csv` | Số lượt tim nguyên (`_safe_int`), dùng làm khóa sắp xếp giảm dần ở cấp bình luận chính. |
| 8 | `reply_count` | `int` | `raw_comments.csv` | Số lượng phản hồi con dưới bình luận gốc. |
| 9 | `language` | `str` | `detect_language()` | Mã ngôn ngữ chuẩn hóa (`"vi"` hoặc `"en"`). |
| 10 | `created_at` | `str` | `raw_comments.csv` | Thời gian đăng bình luận định dạng `YYYY-MM-DD HH:MM:SS`. |
| 11 | `comment` | `str` | `raw_comments.csv` | Nội dung bình luận nguyên văn ban đầu trước khi chuẩn hóa/tách từ. |
| 12 | `polarity` | `str` | **Ensemble GĐ 3** | Mã sắc thái chuẩn tiếng Anh (`POS` / `NEU` / `NEG`). |
| 13 | `polarity_vi` | `str` | **Ensemble GĐ 3** | Nhãn sắc thái tiếng Việt (`Tích cực` / `Trung tính` / `Tiêu cực`), ánh xạ qua `LABEL_VI_MAP`. |
| 14 | `polarity_score` | `float` | `compute_polarity_score()` | Điểm cực tính liên tục trong `[-1.0, +1.0]` với 3 dải không chồng lấn khớp `polarity`. |
| 15 | `polarity_confidence_pct` | `float` | **Ensemble GĐ 3** | Độ tự tin sắc thái (giá trị số thuần `0.00–100.00`, vd `93.91`), bằng `round(P_final(polarity) * 100, 2)`. |
| 16 | `emotion` | `str` | **DL Emotion / ML Emotion** + `_apply_emotion_cues()` | Mã tiếng Anh 1 trong 7 cung bậc cảm xúc (`Anger`, `Sadness`, `Fear`, `Enjoyment`, `Disgust`, `Surprise`, `Other`). |
| 17 | `emotion_vi` | `str` | `EMOTION_VI_MAP` | Tên tiếng Việt của 1 trong 7 cung bậc cảm xúc. |
| 18 | `emotion_confidence_pct` | `float` | **DL/ML Emotion** + `_apply_emotion_cues()` | Độ tự tin cảm xúc (giá trị số thuần `0.00–100.00`, vd `99.49`). |
| 19 | `is_on_topic` | `bool` | GĐ 2 (`text_cleaner.py`) | `True` nếu bình luận khớp thực thể video hoặc có `context_relevance >= 0.12`. |
| 20 | `context_relevance` | `float` | GĐ 2 (`text_cleaner.py`) | Điểm độ liên quan ngữ cảnh video thuần số trong `[0.0, 1.0]`. |
| 21 | `needs_review` | `bool` | GĐ 3 (`needs_audit`) | `True` nếu thuộc ca bất đồng mô hình, độ tự tin `< 65%`, nghi mỉa mai hoặc cần kiểm tra ẩn ý. |
| *22* | `ai_polarity` | `str` | **AI Audit GĐ 4** | Mã `POS`/`NEU`/`NEG` do AI GĐ 4 chấm độc lập *(ẩn nếu tắt Audit)*. |
| *23* | `ai_polarity_vi` | `str` | **AI Audit GĐ 4** | Nhãn sắc thái tiếng Việt do AI GĐ 4 chấm *(ẩn nếu tắt Audit)*. |
| *24* | `ai_emotion` | `str` | **AI Audit GĐ 4** | Mã 1 trong 7 cảm xúc tiếng Anh do AI GĐ 4 chấm *(ẩn nếu tắt Audit)*. |
| *25* | `ai_emotion_vi` | `str` | **AI Audit GĐ 4** | Tên 1 trong 7 cảm xúc tiếng Việt do AI GĐ 4 chấm *(ẩn nếu tắt Audit)*. |
| *26* | `ai_is_sarcasm` | `bool` | **AI Audit GĐ 4** | `True` hoặc `False` cho biết AI GĐ 4 có phát hiện nói mỉa hay không *(ẩn nếu tắt Audit)*. |
| *27* | `ai_agrees_polarity` | `bool` | **AI Audit GĐ 4** | Kết quả so sánh `ai_polarity == polarity` *(ẩn nếu tắt Audit)*. |
| *28* | `ai_agrees_emotion` | `bool` | **AI Audit GĐ 4** | Kết quả so sánh `ai_emotion == emotion` *(ẩn nếu tắt Audit)*. |
| *29* | `ai_reason` | `str` | **AI Audit GĐ 4** | Giải thích ngắn gọn 1 câu bằng tiếng Việt của AI GĐ 4 *(ẩn nếu tắt Audit)*. |

#### Chi tiết công thức tính các cột chính trong `final_results.csv`

1. **Cách tính `polarity` / `polarity_vi` và `polarity_confidence_pct`:**
   - **Bước 1 — Tổ hợp Confidence-Weighted Ensemble (`_branch_weight`) & chuẩn hóa tiền hậu xử lý:**
     Mỗi nhánh mô hình $b$ được nhân trọng số hiệu dụng $w_b = w_{b,0} \cdot \text{clamp}(0.55 + \text{margin}_b,\; 0.35,\; 1.35)$ (với $\text{margin}_b = p_{(1)} - p_{(2)}$) cho từng lớp $c \in \{\text{POS}, \text{NEG}, \text{NEU}\}$:
     - **Chế độ `hybrid` — Nhánh Tiếng Việt (`vi`, đủ ngưỡng DL):** trọng số cơ sở `(0.40 PhoBERT, 0.20 ViSoBERT, 0.25 ML_Ensemble_VI, 0.15 Lexicon_VI)`.
     - **Chế độ `hybrid` — Nhánh Tiếng Anh (`en`, đủ ngưỡng DL):** trọng số cơ sở `(0.60 Twitter-RoBERTa, 0.25 ML_Ensemble_EN, 0.15 Lexicon_EN)`.
     - **Chế độ `classical` (hoặc nhánh thiểu số `< min_dl_lang_count`):** trọng số cơ sở `(0.85 ML_Ensemble, 0.15 Lexicon)`.
     - Sau khi cộng theo $w_b$, phân phối `hybrid_probs` **được chuẩn hóa về tổng $1.0$ trước khi chạy Bước 2** (4 luật hậu xử lý) để mọi hệ số cộng/nhân tác động đồng đều giữa các nhánh.
   - **Bước 2 — 4 luật hậu xử lý ngữ cảnh & cảm xúc (theo thứ tự):**
     1. **Bảo vệ thực thể video & lời khen xúc động:** Nếu khớp `_EMPATHY_OR_PRAISE_PATTERN` và không có phản bác/xúc phạm nặng/mỉa mai → nhân `POS` với `1.30` (nếu trúng thực thể từ `_extract_protected_media_terms`, giữ từ $\ge 3$ ký tự và từ viết hoa toàn bộ $\ge 2$ ký tự) hoặc `1.25`, cộng `+0.10` vào `POS`, nhân `NEG` với `0.65`.
     2. **Giảm phạt `NEG` giả cho bình luận trêu vui:** Nếu có emoji/cụm cười (`_PLAYFUL_LAUGH_PATTERN`) và không mỉa mai/phản bác/xúc phạm → giảm `NEG` (`×0.70`, `POS×1.15 + 0.04` trên video hài; `×0.80`, `POS×1.10 + 0.03` nếu `NEG < 0.72` ở video thường).
     3. **Nắn ca phản bác/mỉa mai có kiểm tra phủ định:** Nếu `_has_active_pattern(cleaned_text, _DISAGREEMENT_CUE_PATTERN)` kích hoạt và `POS > NEG` → nhân `POS × 0.60`, `NEG × 1.25 + 0.12`.
     4. **Nhất quán `Emotion–Polarity`:** Nếu không phải lời khen xúc động, `emotion_label ∈ {Anger, Disgust, Fear}` với `emotion_confidence >= 0.60` và $P_{\text{Lexicon}}(\text{NEG}) \ge 0.55$ → nhân `NEG × 1.25 + 0.08`, nhân `POS × 0.70`.
   - **Bước 3 — Chuẩn hóa tổng xác suất về $1.0$ và chọn nhãn cuối:**

     $$
     P_{\text{final}}(c) = \text{round}\left(\frac{P_{\text{raw}}(c)}{P_{\text{raw}}(\text{POS}) + P_{\text{raw}}(\text{NEG}) + P_{\text{raw}}(\text{NEU})},\; 4\right)
     $$

     - `polarity = argmax_c P_final(c)`, ánh xạ qua `LABEL_VI_MAP` (`POS → "Tích cực"`, `NEG → "Tiêu cực"`, `NEU → "Trung tính"`) thành `polarity_vi`.
     - `polarity_confidence_pct = round(P_final(polarity) * 100, 2)`.

2. **Cách tính `emotion` / `emotion_vi` và `emotion_confidence_pct`:**
   - **Bước 1 — Phân phối xác suất gốc:**
     - **Chế độ `hybrid` (đủ ngưỡng DL):** Chạy `visolex/phobert-emotion` (`vi` trên `segmented_text`) hoặc `j-hartmann/emotion-english-distilroberta-base` (`en` trên `cleaned_text`).
     - **Chế độ `classical` (hoặc ngôn ngữ thiểu số `< min_dl_lang_count`):** Dùng **Emotion OOF Meta-Ensemble** (`emo_ensemble`: `top4_weighted_soft_vote` cho `vi` và `oof_stacking_lr` cho `en`).
   - **Bước 2 — Khuếch đại tỷ lệ theo từ khóa chỉ báo có kiểm tra phủ định (`_apply_emotion_cues()`):**
     Kiểm tra từng nhóm từ khóa qua `_has_active_cue()` (khớp ranh giới từ và **không** bị tiền tố phủ định đứng trong 18 ký tự ngay trước đó):
     - `_ANGER_CUES`: `Anger = Anger * 1.30 + 0.08`
     - `_DISGUST_CUES`: `Disgust = Disgust * 1.30 + 0.08`
     - `_FEAR_CUES`: `Fear = Fear * 1.35 + 0.08`
     - `_SADNESS_CUES` (khi không khen xúc động và không cười đùa): `Sadness = Sadness * 1.25 + 0.06`
     - `_JOY_CUES` hoặc khen xúc động (khi không xúc phạm thô): `Enjoyment = Enjoyment * 1.25 + 0.08`; ngược lại nếu có cười đùa (không xúc phạm thô): `Enjoyment = Enjoyment * 1.15 + 0.05`
   - **Bước 3 — Chuẩn hóa & xuất kết quả:**

     $$
     P_{\text{emo}}(e) = \text{round}\left(\frac{P_{\text{boosted}}(e)}{\sum_{k \in \text{7 nhãn}} P_{\text{boosted}}(k)},\; 4\right)
     $$

     - `emotion = argmax_e P_emo(e)` → ánh xạ `EMOTION_VI_MAP` thành `emotion_vi`; riêng với chế độ Classical trên bình luận `en` có `polarity == "NEU"` và `emo_conf < 0.72` (không có cue cảm xúc mạnh), hạ về `"Other"` với độ tự tin `max(0.50, 1 - emo_conf)`. `emotion_confidence_pct = round(P_emo(emotion) * 100, 2)`.

3. **Cách tính nhóm 8 cột `ai_*` (khi bật `RUN_AI_AUDIT = True`):**
   - **Ngữ cảnh đầu vào:** `_format_video_context(media_result)` ghép 6 trường ngữ cảnh (`chu_de_chinh`, `muc_dich_chinh`, `quan_diem_noi_dung`, `doi_tuong_chinh`, `sac_thai_noi_dung`, `tom_tat_ngan`) + tối đa 5 ý `chi_tiet_va_luan_diem` + `luu_y_danh_gia_comment`.
   - **Chấm theo lô & Cache:** `GemmaAuditor.audit_comments()` đọc/ghi `audit_cache.json` (trừ khi truyền `--no-audit-cache`), chia các bình luận chưa có cache thành từng lô **`batch_size = 8`** (Local Ollama) hoặc **`20`** (Google Gemini API fallback) với `temperature=0.1`, ép `BATCH_AUDIT_SCHEMA`, tự chia đôi lô đệ quy nếu lỗi/thiếu `id`.
   - **Quy tắc chuẩn hóa mỉa mai (`_normalize_gemma_polarity`):** Nếu AI gắn `ai_is_sarcasm = True` mà nhãn thô vẫn là `"POS"`, hệ thống tự động ép `ai_polarity` về `"NEG"` trước khi dịch sang `ai_polarity_vi`.

4. **Cách xác định `language` (`detect_language()`, 5 bước):**
   - Bước 1: Bỏ `@mention`, URL, `#hashtag`; nếu tỷ lệ chữ cái phi-Latin (Trung, Nhật, Hàn, Nga, Thái, Ả Rập...) `>= 0.35` → `"other"`.
   - Bước 2: Nếu có ký tự thuần Việt (`ă, đ, ơ, ư`, thanh hỏi/ngã/nặng, dấu kép) → `"vi"`.
   - Bước 3: Nếu có ký tự Latin ngoại ngữ hoặc Pinyin (`ñ, ¿, ¡, ç, ß, ä, ö, ü, ā, ē, ī, ō, ū, ǎ, ě, ǐ, ǒ, ǔ...`) hoặc mẫu Bồ Đào Nha (`-ão/-ões/-ães`, `kkkk+`) → `"other"`.
   - Bước 4: Đếm từ khóa ngoại ngữ Latin (`_OTHER_LATIN_STOPWORDS`); nếu áp đảo tiếng Anh và từ không dấu tiếng Việt (`_VI_UNACCENTED_WORDS`) → `"other"`.
   - Bước 5: Khi còn dấu Latin dùng chung (`á, é, ó, ê, ô, à...`), chỉ nhận `"vi"` nếu `_has_vietnamese_diacritic_word()` xác nhận đúng hình thái âm tiết Tiếng Việt (`<= 7` ký tự, không chứa `f, j, w, z` hay tổ hợp phụ âm ngoại lai); phần còn lại so sánh `_VI_UNACCENTED_WORDS` vs `_EN_SIGNAL_WORDS` (chuỗi thuần ASCII mặc định `"en"`).

---

### 5.2. `detailed_model_outputs.csv` — Toàn bộ thông số kỹ thuật, ngữ cảnh video, xác suất & dự đoán từng mô hình

Tệp `detailed_model_outputs.csv` dùng **tiêu đề 1 dòng `snake_case`** (`_DETAILED_CORE_COLUMNS`, tối đa **54 cột lõi** khi bật `--full-models` trên tập song ngữ, +9 cột `_DETAILED_AI_COLUMNS` khi bật AI Audit), đồng bộ `stt` 1–1 với `final_results.csv`. Ở chế độ mặc định (`full_models=False`), `build_detailed_model_outputs_df()` tự động ẩn các cột mở rộng không chạy (`pred_nb`, `pred_cnb`, `pred_rbf_svm`, `pred_rf`, `pred_tree`, các cột `pred_emo_*` / `emotion_ml_label` ở `hybrid`, cũng như ẩn `pred_phobert`/`pred_visobert` khi chỉ có `en` hoặc `pred_roberta` khi chỉ có `vi`).

#### Bảng chi tiết các cột (theo đúng thứ tự cột trong `_DETAILED_CORE_COLUMNS` & `_DETAILED_AI_COLUMNS`)

| STT | Tên cột (1 dòng `snake_case`) | Kiểu | Giai đoạn | Định nghĩa & Công thức / Nguồn tạo |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `stt` | `int` | Xuất CSV | Thứ tự `1..N` sau khi sắp bình luận gốc giảm dần theo `likes` và gom reply dưới cha, khớp 1–1 với `final_results.csv`. |
| 2 | `comment_type` | `str` | Thu thập | `"Bình luận chính"` hoặc `"Trả lời"`. |
| 3–5 | `comment_id`, `reply_id`, `parent_comment_id` | `str` | Thu thập | ID 19 chữ số trên TikTok (bình luận chính điền `comment_id`; reply điền `reply_id` và `parent_comment_id`). |
| 6–7 | `username`, `nickname` | `str` | Thu thập | Tên tài khoản (`@handle`) và tên hiển thị trên TikTok. |
| 8–9 | `likes`, `reply_count` | `int` | Thu thập | Số lượt tim và số phản hồi con. |
| 10 | `language` | `str` | GĐ 2 | Mã ngôn ngữ (`"vi"` hoặc `"en"`). |
| 11 | `created_at` | `str` | Thu thập | Thời điểm đăng `YYYY-MM-DD HH:MM:SS`. |
| 12 | `comment` | `str` | Thu thập | Nguyên văn bình luận thu thập từ TikTok. |
| 13 | `cleaned_text` | `str` | GĐ 2 | Chuỗi sau chuẩn hóa emoji TikTok, xóa URL, rút gọn ký tự lặp, thay `TEENCODE_MAP` (`vi`), và xóa `@mention`. |
| 14 | `segmented_text` | `str` | GĐ 2 | Chuỗi token nối bằng khoảng trắng (`underthesea` nối `_` cho `vi`; tách token cho `en`). |
| 15 | `is_duplicate` | `bool` | GĐ 2 | `True` nếu `cleaned_text.lower()` đã xuất hiện trước đó. |
| 16 | `has_sarcasm_signal` | `bool` | GĐ 2 | `True` nếu `(có emoji/cụm cười ∧ có từ tiêu cực)` **hoặc** `(có cụm đặt trong ngoặc kép ≥ 4 ký tự ∧ có emoji cười)`. |
| 17 | `needs_review` | `bool` | GĐ 3 | Cờ đánh dấu ca khó/bất đồng mô hình cần ưu tiên kiểm tra (tương ứng `needs_audit`). |
| 18–21 | `is_on_topic`, `context_relevance`, `matched_video_terms`, `context_alignment` | `bool/float/str` | GĐ 2–3 | Nhóm ngữ cảnh video (`[0.0, 1.0]`, danh sách thực thể khớp, 1 trong 9 nhánh liên hệ thái độ). |
| 22–25 | `polarity`, `polarity_vi`, `polarity_score`, `polarity_confidence_pct` | `str/float` | GĐ 3 | Nhãn `POS`/`NEU`/`NEG`, nhãn tiếng Việt, điểm liên tục `[-1.0, +1.0]`, độ tự tin `0.00–100.00`. |
| 26–28 | `score_pos`, `score_neg`, `score_neu` | `float` | GĐ 3 | Phân bố xác suất cuối $P_{\text{final}}(c)$ (làm tròn 4 chữ số thập phân). |
| 29–31 | `emotion`, `emotion_vi`, `emotion_confidence_pct` | `str/float` | GĐ 3 | Nhãn 7 cảm xúc chuẩn, tên tiếng Việt, và độ tự tin `0.00–100.00`. |
| *32–33* | `pred_nb`, `pred_cnb` | `str` | GĐ 3A | *(Chỉ xuất khi `--full-models`)* Dự đoán của **Multinomial NB** và **Complement NB (`norm=False`)**. |
| 34–38 | `pred_lr`, `pred_ridge`, `pred_sgd`, `pred_svm`, `pred_nbsvm` | `str` | GĐ 3A | Dự đoán của **5 mô hình lõi (Core Top-5)**: **Logistic Regression**, **Calibrated Ridge (`sigmoid`)**, **SGD**, **Calibrated LinearSVC**, **NBSVM**. |
| *39–41* | `pred_rbf_svm`, `pred_rf`, `pred_tree` | `str` | GĐ 3A | *(Chỉ xuất khi `--full-models`)* Dự đoán của **SVD+Social RBF-SVM**, **Random Forest**, **HistGradientBoosting**. |
| 42 | `pred_ml_ensemble` | `str` | GĐ 3A | Nhãn tổng hợp của **Classical ML Meta-Ensemble v4** (`oof_stacking_lr` / soft-vote). |
| 43 | `pred_lexicon` | `str` | GĐ 3A | Nhãn riêng của **BilingualLexiconScorer** (từ điển song ngữ + luật phủ định/cường độ). |
| 44–47 | `dl_primary_model`, `pred_phobert`, `pred_visobert`, `pred_roberta` | `str` | GĐ 3B | Tên DL chính (`PhoBERT` / `Twitter-RoBERTa`) và nhãn dự đoán DL theo từng ngôn ngữ chạy DL *(tự ẩn nếu `--engine classical` hoặc thiếu ngôn ngữ đó)*. |
| *48–54* | `emotion_ml_label`, `pred_emo_cnb` .. `pred_emo_sgd` | `str` | GĐ 3A | *(Xuất ở `--engine classical` hoặc `--full-models`)* Dự đoán của **Emotion OOF Meta-Ensemble** và các mô hình Emotion ML cơ sở (`pred_emo_cnb`, `pred_emo_nbsvm` chỉ xuất khi `--full-models`). |
| *55–63* | `ai_audited`, `ai_polarity`, `ai_polarity_vi`, `ai_emotion`, `ai_emotion_vi`, `ai_is_sarcasm`, `ai_agrees_polarity`, `ai_agrees_emotion`, `ai_reason` | `bool/str` | GĐ 4 | *(Ẩn nếu tắt Audit)* Toàn bộ thông tin đối chiếu độc lập của AI GĐ 4. |

#### Chi tiết công thức tính từng nhóm cột trong `detailed_model_outputs.csv`

1. **Nhóm Tiền xử lý & Cờ phát hiện (`cleaned_text`, `has_sarcasm_signal`, `needs_audit`):**
   - **Quy trình tạo `cleaned_text` (`clean_comment_text()` + `process_one()`):**
     1. `normalize_tiktok_emojis()`: thay 23 mã chữ dạng `[Cười chảy nước mắt]` → `😂`, `[Khóc]` → `😭`...
     2. Xóa URL (`https://...`, `www....`, `vt.tiktok.com/...`).
     3. Rút gọn ký tự lặp liên tiếp $\ge 4$ lần về 2 ký tự (regex `(.)\1{3,}` → `\1\1`, ví dụ `"đỉnhhhhh"` → `"đỉnhhh"` — giữ nét biểu cảm nhưng tránh vỡ từ điển).
     4. Nếu `language == "vi"`: thay thế 38 từ teencode an toàn trong `TEENCODE_MAP` (`ko/k/hk/khum → không`, `dc/đc → được`, `mn → mọi người`, ...; giữ nguyên `"bt"`, `"v"`, `"t"` để tránh thay nhầm từ đa nghĩa).
     5. Cuối cùng ở `process_one()`, xóa `@mention` và gom khoảng trắng thành chuỗi `analysis_clean` (dùng để tạo `cleaned_text`, `segmented_text`, `is_duplicate`, và đối chiếu ngữ cảnh).
   - **Công thức `has_sarcasm_signal`:**

     $$
     \text{has\_sarcasm\_signal} = (\text{has\_laugh} \land \text{has\_neg\_word}) \lor (\text{has\_quote} \land \text{has\_laugh})
     $$

     Trong đó `has_laugh` khớp `[😂🤣😆🤡]|:\)\)+|=+\)+`; `has_neg_word` kiểm 32 từ khóa tiêu cực/cà khịa (`ghét`, `vô duyên`, `cảm lạnh`, `cringe`, `mid`...); `has_quote` khớp cụm từ dài $\ge 4$ ký tự đặt trong `"..."` hoặc `“...”`.
   - **Công thức `needs_audit` (4 điều kiện OR):**

     $$
     \text{needs\_audit} = (\text{pred\_visobert} \ne \text{rỗng} \land \text{pred\_phobert} \ne \text{pred\_visobert}) \lor (\text{polarity\_confidence} < 0.65) \lor \text{has\_sarcasm\_signal} \lor \text{extra\_needs\_audit}
     $$

2. **Nhóm Ngữ cảnh Video (`matched_video_terms`, `context_relevance`, `is_on_topic`, `context_alignment`):**
   - **Bước 1 — Trích xuất hồ sơ ngữ cảnh (`_extract_media_context_profile()` từ `media_context.json`):**
     - Lấy `doi_tuong_chinh` và `tu_khoa`, tách cả cụm ngoài ngoặc và trong ngoặc đơn (ví dụ `"Các cường quốc (Mỹ, Châu Âu)"` → `"Các cường quốc"`, `"Mỹ"`, `"Châu Âu"`), bỏ stopword → tạo danh sách `terms` (và tập viết thường `protected_terms`).
     - Xây dựng **2 văn bản tham chiếu** đã loại bỏ URL, hashtag `#`, nhãn `[MM:SS-MM:SS]` và stopword (`_build_context_bow_doc()`):
       + `reference_doc`: ghép `chu_de_chinh` + `tom_tat_ngan` + `quan_diem_noi_dung` + `caption` + `doi_tuong_chinh` + `tu_khoa` + `chi_tiet_va_luan_diem` + `chu_tren_man_hinh` + tối đa `1.500` ký tự đầu của `transcript`.
       + `media_text_doc`: ghép riêng `caption` + tối đa `1.500` ký tự đầu của `transcript` gốc *(giúp bắt chính xác bình luận tiếng Anh trên video tiếng Anh ngay cả khi phần tóm tắt của Gemma viết bằng tiếng Việt)*.
   - **Bước 2 — Tính `matched_video_terms`:** tìm các phần tử trong `terms` xuất hiện nguyên vẹn trong `cleaned_text` theo ranh giới từ `(?<!\w)term(?!\w)` (không phân biệt hoa/thường).
   - **Bước 3 — Tính `context_relevance` và `is_on_topic` (`_score_context_relevance()`):**
     - Dùng `TfidfVectorizer(token_pattern=r"(?u)\b[\w']{2,}\b", ngram_range=(1, 2), sublinear_tf=True, min_df=1)` biến đổi cùng lúc `[reference_doc, media_text_doc, *valid_docs]`.
     - Tính độ tương đồng Cosine giữa từng bình luận $d_i$ với cả 2 văn bản tham chiếu và lấy giá trị lớn nhất:

       $$
       \text{cos\_sim}_i = \max\Big(\cos(d_i, \text{reference\_doc}),\; \cos(d_i, \text{media\_text\_doc})\Big)
       $$

     - Cộng điểm thưởng khớp thực thể/từ khóa video:

       $$
       \text{term\_bonus}_i = \min\Big(0.60,\; 0.25 \times |\text{matched\_video\_terms}_i|\Big)
       $$

     - Tính điểm liên quan cuối cùng trong `[0.0, 1.0]`:

       $$
       \text{context\_relevance}_i = \text{round}\Big(\text{clip}(1.8 \times \text{cos\_sim}_i + \text{term\_bonus}_i,\; 0.0,\; 1.0),\; 4\Big)
       $$

     - Gắn cờ chủ đề:

       $$
       \text{is\_on\_topic}_i = (|\text{matched\_video\_terms}_i| > 0) \lor (\text{context\_relevance}_i \ge 0.12)
       $$

   - **Bước 4 — Phân 9 nhánh `context_alignment` & cờ `extra_needs_audit` (`_compute_context_alignment()`):**
     *(Nếu không có `media_context.json`, trả về `""`, `extra_needs_audit=False`; hệ thống dùng regex `_AGREEMENT_CUE_PATTERN` cho từ đồng tình như `"đúng rồi"`, `"chuẩn"`, `"facts"`, `"agree"` và `_DISAGREEMENT_CUE_PATTERN` cho từ phản bác như `"vô lý"`, `"lấp liếm"`, `"disagree"`, `"nonsense"`, `"fake"`; kiểm tra video có chủ đề tranh luận qua `_CONTROVERSY_MARKERS`.)*

     | Điều kiện nhánh | Giá trị `context_alignment` | Kích hoạt `extra_needs_audit` |
     | :--- | :--- | :---: |
     | `has_sarcasm_signal == True` | `"Nghi ngờ mỉa mai / Cần AI kiểm tra ngữ cảnh"` | `True` |
     | `not is_on_topic` và `POS` và có từ đồng tình | `"Ủng hộ / Tích cực với video"` | `False` |
     | `not is_on_topic` và `NEG` và có từ phản bác | `"Phản bác / Tiêu cực với video"` | `False` |
     | `not is_on_topic` (các trường hợp còn lại) | `"Ít liên quan / Bình luận ngoài lề"` | `False` |
     | `is_on_topic` và `POS` và có từ phản bác | `"Nghi ngờ mỉa mai / Phản bác (cần AI kiểm tra)"` | `True` |
     | `is_on_topic` và `POS` (không có từ phản bác) | `"Ủng hộ / Tích cực với nội dung video"` | `False` |
     | `is_on_topic` và `NEG` và có từ phản bác | `"Phản bác / Chỉ trích nội dung video"` | `False` |
     | `is_on_topic` và `NEG` và (có từ đồng tình **hoặc** video thuộc chủ đề tranh luận) | `"Bức xúc / Tiêu cực về chủ đề video (cần xét đồng tình hay công kích)"` | `True` |
     | `is_on_topic` và `NEG` (còn lại) | `"Tiêu cực đối với nội dung video"` | `False` |
     | `is_on_topic` và `NEU` và `polarity_confidence < 0.70` | `"Thảo luận trung lập về chủ đề video (cần kiểm tra ẩn ý)"` | `True` |
     | `is_on_topic` và `NEU` và `polarity_confidence >= 0.70` | `"Thảo luận trung lập về chủ đề video"` | `False` |

3. **Công thức `polarity_score` (`Điểm cực tính liên tục [-1.0, +1.0]` — `compute_polarity_score()`):**
   - **Bước 1 — Tính độ hích cảm xúc (`nudge`) & biên độ tự tin (`margin = p_(1) - p_(2)`):**

     $$
     \text{nudge} = \begin{cases} -0.06 \cdot \text{emo\_conf} & \text{nếu } \text{emotion\_label} \in \{\text{Anger}, \text{Disgust}\} \land \text{emo\_conf} \ge 0.55 \\ -0.03 \cdot \text{emo\_conf} & \text{nếu } \text{emotion\_label} \in \{\text{Sadness}, \text{Fear}\} \land \text{emo\_conf} \ge 0.60 \\ +0.05 \cdot \text{emo\_conf} & \text{nếu } \text{emotion\_label} = \text{Enjoyment} \land \text{emo\_conf} \ge 0.55 \\ 0.0 & \text{trường hợp còn lại} \end{cases}
     $$

   - **Bước 2 — Tính giá trị thô & khóa dải không chồng lấn khớp tuyệt đối với `polarity_label`:**

     $$
     \text{raw} = (\text{score\_POS} - \text{score\_NEG}) \cdot (0.65 + 0.35 \cdot \text{margin}) + \text{nudge}
     $$

     $$
     \text{polarity\_score} = \text{round}\!\left(\begin{cases} \text{clip}(\min(\text{raw},\; -0.16),\; -1.0,\; -0.16) & \text{nếu } \text{polarity\_label} = \text{NEG} \\ \text{clip}(\max(\text{raw},\; +0.16),\; +0.16,\; +1.0) & \text{nếu } \text{polarity\_label} = \text{POS} \\ \text{clip}(\text{raw} \cdot (1.0 - 0.6 \cdot \text{score\_NEU}),\; -0.14,\; +0.14) & \text{nếu } \text{polarity\_label} = \text{NEU} \end{cases},\; 4\right)
     $$

     *(Đảm bảo 3 dải điểm tách biệt hoàn toàn: `NEG <= -0.16`, `NEU in [-0.14, +0.14]`, và `POS >= +0.16`.)*

4. **Cách tính của các mô hình đơn lẻ (`pred_nb` .. `pred_emo_sgd`):**
   - **10 mô hình Polarity & 6 mô hình Emotion Classical ML v4:**
     - Dùng bộ trích xuất **Word TF-IDF (`1–3`)** + **Char-WB TF-IDF (`3–5`)** + **15 Social/Lexicon Features** (`_SocialLexiconFeatureTransformer`). Ba mô hình mở rộng (`tfidf_rbf_svm`, `tfidf_rf`, `tfidf_tree`) dùng chung **1 bộ `_SharedSVDSocialTransformer(n_components=96, dtype=np.float32)`** nén khối TF-IDF và giữ nguyên **15 Social Features nguyên bản** (tổng `111` chiều).
     - 10 mô hình Polarity được chọn siêu tham số qua validation split (`MultinomialNB`, `ComplementNB(norm=False)`, `LogisticRegression`, `RidgeClassifier` + `CalibratedClassifierCV(method="sigmoid")`, `SGDClassifier`, `LinearSVC` + Platt sigmoid, `_NBSVMClassifier`, `Subsampled Calibrated RBF-SVM`, `_SmallBatchSafeRF`, `HistGradientBoosting`) và kết hợp thành **Smart OOF Meta-Ensemble** (`oof_stacking_lr` trên Top-5 tuyến tính/SVM). 6 mô hình Emotion (`ComplementNB`, `LogisticRegression`, `RidgeClassifier`, `LinearSVC`, `NBSVM`, `SGDClassifier`) được tổ hợp qua `_fit_oof_ensemble()` thành **Emotion OOF Meta-Ensemble** (`emotion_ml_label`: `top4_weighted_soft_vote` trên `vi`, `oof_stacking_lr` trên `en`).
   - **Mô hình `BilingualLexiconScorer` (`pred_lexicon`):**
     - Quét từng token trong từ điển `_VI_*_LEXICON` (50 dương / 68 âm) hoặc `_EN_*_LEXICON` (47 dương / 40 âm, kèm chuẩn hóa kéo dài chữ cái như `peakkkk → peakk / peak`).
     - Nhân hệ số cường độ trong cửa sổ $\pm 2$ từ lân cận: từ tăng mạnh (`quá`, `rất`, `freaking`...) nhân `1.35`; từ giảm nhẹ (`hơi`, `slightly`...) nhân `0.70`.
     - Kiểm tra từ phủ định trong cửa sổ `2` từ đứng trước (bỏ qua đảo dấu từ âm nếu câu Việt có cụm leo thang `"chứ không"`, `"chứ ko"`, `"không chỉ"`, `"hơn cả"`):
       + Với `vi`: từ dương bị phủ định $\rightarrow \text{neg\_sum} += 0.9 \cdot \text{val}$; từ âm bị phủ định $\rightarrow \text{pos\_sum} += 0.4 \cdot \text{val}$.
       + Với `en`: từ dương bị phủ định (hoặc `"love"` khi có `"no more"`) $\rightarrow \text{neg\_sum} += 0.85 \cdot \text{val}$; từ âm bị phủ định $\rightarrow \text{pos\_sum} += 0.45 \cdot \text{val}$.
     - Quy đổi thành phân bố xác suất `{POS, NEG, NEU}` rồi lấy `argmax`:
       + Nếu $\text{pos\_sum} + \text{neg\_sum} < 0.15$: trả mặc định `{"POS": 0.15, "NEG": 0.15, "NEU": 0.70}`.
       + Ngược lại:

         $$
         r_{\text{POS}} = e^{\min(6.0,\; 1.15 \cdot \text{pos\_sum})},\quad r_{\text{NEG}} = e^{\min(6.0,\; 1.15 \cdot \text{neg\_sum})},\quad r_{\text{NEU}} = e^{\max(0.0,\; 1.2 - 0.35|\text{pos\_sum}-\text{neg\_sum}|)}
         $$

         $$
         P_{\text{lex}}(c) = \text{round}\left(\frac{r_c}{r_{\text{POS}} + r_{\text{NEG}} + r_{\text{NEU}}},\; 4\right)
         $$
   - **Các mô hình Deep Learning Polarity (`pred_phobert`, `pred_visobert`, `pred_roberta`):**
     - Chạy qua `_HFSequenceClassifier` tự thích ứng theo `RuntimeProfile` (CUDA FP16 + sequential offload / MPS / CPU + tùy chọn INT8, `max_length=256`, khử trùng lặp & sắp theo độ dài giảm dần, `torch.inference_mode()`), tính `Softmax(logits)` rồi chọn `argmax`:
     - `pred_phobert`: `wonrax/phobert-base-vietnamese-sentiment` (input `segmented_text`), chỉ suy luận khi `language == "vi"` và `len(vi) >= min_dl_lang_count`.
     - `pred_visobert`: `5CD-AI/Vietnamese-Sentiment-visobert` (input `cleaned_text`), chỉ suy luận khi `language == "vi"` và `len(vi) >= min_dl_lang_count`.
     - `pred_roberta`: `cardiffnlp/twitter-roberta-base-sentiment-latest` (input `cleaned_text`), chỉ suy luận khi `language == "en"` và `len(en) >= min_dl_lang_count`.

---

### 5.3. `filtered_noise.csv` — Bình luận nhiễu bị lọc bỏ (9 cột, tiêu đề 1 dòng `snake_case`)

Tệp này tách riêng toàn bộ bình luận không đưa vào phân tích cảm xúc (sắp theo `likes` giảm dần) để người dùng kiểm chứng lý do lọc:

| STT | Tên cột (1 dòng `snake_case`) | Kiểu | Ý nghĩa & Nguồn tạo |
| :-: | :--- | :--- | :--- |
| 1 | `stt` | `int` | Thứ tự `1..M` sau khi sắp giảm dần theo `likes`. |
| 2 | `comment` | `str` | Nguyên văn bình luận bị loại khỏi phân tích. |
| 3 | `filter_reason_vi` | `str` | Giải thích thân thiện bằng tiếng Việt ánh xạ từ `FILTER_REASON_VI_MAP`. |
| 4 | `filter_reason` | `str` | Mã chuẩn kỹ thuật (`FILTERED_*`) sinh bởi `_detect_filter_reason()`. |
| 5 | `language` | `str` | Mã ngôn ngữ `"vi"`, `"en"`, hoặc `"other"`. |
| 6 | `likes` | `int` | Số lượt thích của bình luận bị lọc. |
| 7 | `username` | `str` | Tài khoản `@handle` của người viết. |
| 8 | `nickname` | `str` | Tên hiển thị của người viết. |
| 9 | `comment_id` | `str` | Mã định danh bình luận gốc trên TikTok. |

**Thứ tự ưu tiên kiểm tra 7 tầng lọc trong `_detect_filter_reason()`** *(kèm cơ chế bảo vệ thực thể video `protected_terms` lấy từ `doi_tuong_chinh` & `tu_khoa` của `media_context.json`)*:

1. `FILTERED_EMPTY`: Chuỗi gốc rỗng hoặc chỉ toàn khoảng trắng.
2. `FILTERED_URL_OR_SYMBOL`: Sau khi xóa URL & `#hashtag`, phần còn lại rỗng, chỉ có chữ số/dấu câu/emoji (`_PURE_PUNCT_OR_EMOJI_PATTERN`), hoặc `cleaned_text` không chứa chữ cái nào.
3. `FILTERED_TAG_FRIEND`: Bình luận có `@mention` mà sau khi bỏ `@...` và từ gọi bạn bè (`_FRIEND_CALL_WORDS`: `ơi, nè, xem, bro, look...`) không còn từ chữ cái nào; hoặc bắt đầu bằng `@` và phần còn lại $\le 2$ từ không thuộc `_OPINION_OR_EMOTION_MARKERS`.
4. `FILTERED_SPAM_AD`: Khớp một trong 10 biểu thức quảng cáo/seeding (`_SPAM_AD_PATTERNS`: `"vào shop em"`, `"inbox tư vấn"`, `"nhắn zalo"`, `"tuyển ctv/sỉ"`, `"giỏ hàng góc trái"`, `"săn sale"`, số điện thoại `03/05/07/08/09xxxxxxxx`).
5. `FILTERED_UNSUPPORTED_LANG`: `detect_language()` trả về `"other"` (ngoài Tiếng Việt và Tiếng Anh).
6. `FILTERED_MEANINGLESS`: Câu $\le 2$ từ đều nằm trong `_MEANINGLESS_TOKENS` (`fyp`, `xuhuong`, `tem`, `first`, `hóng`, `chấm`, `up`, `ib`...). **Lá chắn thực thể:** Bỏ qua tầng lọc này nếu bình luận nhắc đúng thực thể trọng tâm trong `protected_terms`.
7. `FILTERED_NAME_ONLY`: Kiểm tra bởi `_is_name_only_comment()`: bình luận $\le 4$ từ, không viết IN HOA toàn bộ (`ALL-CAPS`), không thuộc `protected_terms`, không chứa từ cảm xúc (`_OPINION_OR_EMOTION_MARKERS`), và khi `language == "vi"` có ít nhất 2 từ đều được `underthesea.ner`/`pos_tag` gắn nhãn tên riêng (`PER` hoặc `Np`) với ít nhất 1 từ viết hoa chữ cái đầu.

---

### 5.4. `model_comparison.csv` — Bảng so sánh các mô hình (13 cột lõi + 3 cột `*_vs_ai`)

Tệp này tổng hợp kết quả đối chiếu giữa các tầng **Classical ML v4**, **Từ điển & Luật**, **Deep Learning** (nếu bật `hybrid`), **Hệ thống chính** và **AI Đối chiếu** (nếu bật Audit), sinh bởi `build_model_comparison()` trong `src/models/gemma_auditor.py` với **tiêu đề 1 dòng `snake_case`** và **giá trị số thuần túy** (cột không áp dụng ở dòng `emotion` để trống `""` thay vì `"—"`):
- **Chế độ mặc định (`full_models=False`):** Hiển thị **Core Top-5 ML** (`tfidf_lr`, `tfidf_ridge`, `tfidf_sgd`, `tfidf_svm`, `tfidf_nbsvm`) + `ml_ensemble` + `lexicon` + (DL nếu `hybrid`) + `system_main`, cùng nhánh Emotion (`dl_emotion` ở `hybrid`, hoặc 4 lõi + `emo_ensemble` + `emo_system_main` ở `classical`).
- **Chế độ đầy đủ (`--full-models` / `full_models=True`):** Hiển thị toàn bộ **10+1 Polarity** và **6+1 Emotion**.

| STT | Tên cột (1 dòng `snake_case`) | Kiểu | Nguồn & Công thức tính chi tiết |
| :-: | :--- | :--- | :--- |
| 1 | `task` | `str` | `"polarity"` hoặc `"emotion"`. |
| 2 | `model_key` | `str` | Mã định danh kỹ thuật (`tfidf_lr`, `ml_ensemble`, `lexicon`, `phobert`, `visobert`, `roberta`, `system_main`, `dl_emotion`...). |
| 3 | `tier` | `str` | Tầng của mô hình: `"base"`, `"ensemble"`, `"system"`, hoặc `"reference"`. |
| 4 | `model` | `str` | Tên hiển thị của mô hình hoặc tổ hợp (vd `TF-IDF + Linear SVM`, `Hybrid Ensemble (Hệ thống chính)`). |
| 5 | `family` | `str` | Phân rõ **4 họ ML chuẩn** (`Classical ML (Generative)`, `Classical ML (Linear)`, `Classical ML (Margin / SVM)`, `Classical ML (Tree-based)`), `Classical ML Ensemble`, `Rule-based NLP`, `Deep Learning`, `Hybrid ML + DL`, hoặc `Multimodal LLM Reference`. |
| 6 | `total_comments` | `Int64` | Tổng số bình luận mô hình này đánh giá *(trống ở dòng `emotion`)*. |
| 7–9 | `pos_count`, `neu_count`, `neg_count` | `Int64` | Số lượng dự đoán cho từng lớp `"POS"`, `"NEU"`, `"NEG"`. |
| 10–12 | `pos_pct`, `neu_pct`, `neg_pct` | `float` | Tỷ lệ `%` thuần số (`0.00–100.00`): `round(count * 100 / total_comments, 2)`. |
| *13* | `agreement_vs_ai_pct` | `float` | *(Ẩn nếu tắt Audit)* Tỷ lệ `%` thuần số trùng nhãn với AI GĐ 4 trên tập giao đã đối chiếu. |
| *14* | `macro_f1_vs_ai` | `float` | *(Ẩn nếu tắt Audit)* `f1_score(y_ai, y_model, average="macro", zero_division=0)`. |
| *15* | `cohen_kappa_vs_ai` | `float` | *(Ẩn nếu tắt Audit)* `cohen_kappa_score(y_ai, y_model, labels=["POS", "NEG", "NEU"])`. |
| 13 *(16)* | `inference_time_sec` | `float` | Thời gian suy luận đo riêng từng mô hình (giây, làm tròn 3–4 chữ số thập phân). |

---

### 5.5. `report.json` — Giải thích cấu trúc 14 khóa gốc tổng hợp gọn

| STT | Khóa gốc (`report.json`) | Kiểu | Nội dung & Công thức các chỉ số tổng hợp |
| :-: | :--- | :--- | :--- |
| 1 | `run_name` | `str` | Mã định danh lượt chạy (`<post_id>` hoặc tên thư mục nguồn). |
| 2 | `total_duration_sec` | `float` | Tổng thời gian thực thi toàn bộ pipeline (tính bằng giây, làm tròn 3 chữ số thập phân). |
| 3 | `runtime_profile` | `dict` | Hồ sơ phần cứng từ `detect_runtime_profile()` (`platform`, `cpu_count`, `ram_gb`, `accelerator`, `gpu_name`, `gpu_vram_gb`, `dl_device`, `dl_use_fp16`, `dl_sequential_offload`, `dl_batch_size`, `dl_cpu_quantize`, `whisper_device`, `whisper_compute_type`, `ml_train_workers`, `torch_num_threads`, `fallback_notes`). |
| 4 | `ai_config` | `dict` | Trạng thái provider AI thực tế cho GĐ 1 & GĐ 4 (`active_provider`, `fallback_used`, `media_active_provider`, `media_model`, `media_display_name`, `audit_active_provider`, `audit_model`, `audit_display_name`). |
| 5 | `pipeline_stages` | `list[dict]` | Danh sách **6 bước thực thi** (`GĐ 0` → `GĐ 5`, gồm cả thời gian xuất báo cáo/biểu đồ của `GĐ 5`), mỗi mục gồm `id`, `title`, `status` (`completed` \| `cached` \| `skipped` \| `failed`), `duration_sec`, `summary` và `metrics`. |
| 6 | `tiktok_metadata` | `dict` \| `null` | Toàn bộ 13 trường của `metadata.json` (`null` nếu chạy từ thư mục `input_dir`). |
| 7 | `media_analysis` | `dict` \| `null` | Toàn bộ 17 trường ngữ cảnh từ `media_context.json`. |
| 8 | `noise_filter_summary` | `dict` | Gồm 5 khóa: `total_raw_comments`, `valid_comments`, `filtered_noise_count`, `duplicate_valid_count`, và `filter_reasons`. |
| 9 | `keywords_tfidf` | `dict` | Top 10 từ khóa TF-IDF (`ngram_range=(1,2)`) cho 3 tập: `overall`, `positive`, `negative`. |
| 10 | `sentiment_summary` | `dict` | Thống kê từ `CommentAnalyzer.summarize()` (mặc định `deduplicate_stats=True`):<br>• `engine_mode` & `full_models`, `ensemble_formula`, `avg_polarity_score`, `avg_confidence`, `overall_tendency`.<br>• `confidence_distribution`: 3 nhóm (`Cao (≥80%)`, `Trung bình (65–80%)`, `Cần rà soát (<65%)` tách `pos`/`neu`/`neg`/`total`) cùng `branch_agreement_pct`.<br>• `runtime_profile`: bản chụp cấu hình runtime đã dùng ở GĐ 3.<br>• `on_topic_summary`, `top_examples`, `classical_ml_benchmark` rút gọn (schema v4, Top-8 `top_features`), và `model_timings_sec` (kèm `dl_skipped_minority_langs` nếu có ngôn ngữ `< min_dl_lang_count`). |
| 11 | `model_comparison` | `dict` | Dữ liệu JSON nguồn của `model_comparison.csv` (`polarity_models` và `emotion_models`). |
| 12 | `ai_audit_verdict` | `dict` \| `null` | Tổng kết từ AI ở cuối Giai đoạn 4 (`null` nếu tắt Audit). |
| 13 | `ai_audit_status` | `dict` | Trạng thái thực thi Giai đoạn 4 (`requested`, `scope`, `active_provider`, `audited_count`, `message`...). |
| 14 | `exported_files` | `dict` | Bản đồ đường dẫn các tệp đã xuất (`final_results_csv`, `detailed_model_outputs_csv`, `filtered_noise_csv`, `model_comparison_csv`, `dashboard_overview_png`, `dashboard_models_png`, `report_html`, `report_json`...). |

*(Chi tiết từng bình luận và bình luận nhiễu được lưu tách biệt trong `final_results.csv`, `detailed_model_outputs.csv` và `filtered_noise.csv` để giữ `report.json` gọn nhẹ.)*

---

### 5.6. `dashboard_overview.png`, `dashboard_models.png` & `dashboard.png` — Hướng dẫn đọc biểu đồ (lưới 2×2)

Hệ thống tách phần trực quan tĩnh thành **2 tệp PNG tự động** (`dashboard_overview.png`, `dashboard_models.png`) cùng tệp thứ 9 **`dashboard.png`** (`plot_sentiment_dashboard()`, `16.5×10.8` inch) qua `--save-chart`:

1. **`dashboard_overview.png` (`plot_overview_dashboard()`, `16.5×10.6` inch — Tổng quan Khán giả):**
   - **Góc trên – trái (`Sắc thái Polarity`):** Cột đơn `POS / NEU / NEG` kèm số lượng & `%` (nếu chưa bật Audit), cột đôi số lượng tuyệt đối khi AI Audit chấm đủ 100%, hoặc **tự động chuyển sang cột đôi theo tỷ lệ `%` kèm nhãn `pct%\n(cnt)` và `(n=...)`** khi AI Audit chỉ chạy trên tập con.
   - **Góc trên – phải (`Phân bố 7 cung bậc cảm xúc`):** Thanh ngang xếp giảm dần theo bảng màu ngữ nghĩa chuẩn (`Enjoyment` xanh lá, `Other` xám đá, `Disgust` cam đậm, `Sadness` xanh dương, `Fear` tím, `Surprise` hổ phách, `Anger` đỏ).
   - **Góc dưới – trái (`Bám sát nội dung video`):** Cột đôi so sánh `POS / NEU / NEG` giữa nhóm **Bám sát video (`On-topic`)** và **Ngoài lề (`Off-topic`)** (tự chuyển sang phân bố ngôn ngữ `VI / EN` nếu không có ngữ cảnh video).
   - **Góc dưới – phải (`Từ khóa nổi bật theo sắc thái`):** Thanh đối xứng TF-IDF tách nhóm **Tích cực** (`+` xanh) và **Tiêu cực** (`-` đỏ).

2. **`dashboard_models.png` (`plot_models_dashboard()`, `17.0×11.2` inch — Phân tích & Đánh giá Mô hình):**
   - **Góc trên – trái (`Phân bố dự đoán / So sánh vs AI`):** Gắn màu theo tầng (`Classical ML`, `Từ điển & Luật`, `Deep Learning`, `Hệ thống chính`, `AI Đối chiếu`) và kẻ đường gạch ngang phân tách tầng Cơ sở với tầng Tổ hợp.
   - **Góc trên – phải (`Benchmark Offline Classical ML`):** Thanh ngang `Macro-F1 (%)` trên tập test chuẩn (`vi` hoặc `en`), phân tách trực quan **Core đang bật** (xanh dương), **ML Meta-Ensemble** (xanh đậm viền đen) và **Mở rộng (tắt)** (xám nhạt khi `full_models=False`).
   - **Góc dưới – trái (`Tốc độ thực thi từng mô hình`):** Biểu đồ thang **Log scale (`ms` / `s`)** hiển thị chính xác cả mô hình ML (`~1–11 ms`) lẫn Transformer/Hệ thống (`s`).
   - **Góc dưới – phải (`Độ tin cậy & Đồng thuận trên Video hiện tại`):** Biểu đồ cột chồng `POS / NEU / NEG` cho 3 mức độ tin cậy (**`Cao (≥80%)`**, **`Trung bình (65–80%)`**, **`Cần rà soát (<65%)`**) kèm chỉ số **Đồng thuận nhánh chính (`branch_agreement_pct`)** trên video hiện tại.

3. **`dashboard.png` (`plot_sentiment_dashboard()`, `16.5×10.8` inch — Biểu đồ tổng hợp gộp 2×2):**
   - Gộp 4 góc cơ bản (`Sắc thái Polarity`, `7 cảm xúc`, `Bám sát nội dung video`, `So sánh mô hình`) để tương thích ngược hoặc xuất theo đường dẫn `--save-chart`.

---

### 5.7. `report.html` — Báo cáo tương tác 1 tệp tự chứa (Offline)

Tệp `report.html` do `generate_html_report()` (`src/report_html.py`) sinh ra chạy hoàn toàn cục bộ trên trình duyệt (không cần server, không gọi CDN, có nút xuất CSV trực tiếp), gồm **4 khu vực chính**:
1. **1. Tổng quan Khán giả (`#overview`):** KPI cards, ngữ cảnh video, biểu đồ inline SVG phân bố sắc thái/cảm xúc/độ tin cậy & kết luận AI (nếu bật Audit).
2. **2. Tiêu biểu & Từ khóa:** Top bình luận tiêu biểu theo sắc thái và từ khóa nổi bật TF-IDF.
3. **3. Khám phá Bình luận (`#xray` — Comment X-Ray):** Dữ liệu JSON nhúng sắp theo bình luận cha–con đồng bộ `stt` 1–1 với `final_results.csv` và `detailed_model_outputs.csv`. Hỗ trợ tìm kiếm, lọc nhanh (`Tất cả`, `Tích cực`, `Trung tính`, `Tiêu cực`, `Ca khó`, `Nghi mỉa mai`, `Mô hình bất đồng`, `Bám sát video`), phân trang, mở ngăn **X-Ray** xem chuỗi `gốc → sạch → tách từ` và phiếu bầu chi tiết từng mô hình.
4. **4. Kiến trúc 3 Tầng & Pipeline (`#models`):** Luồng `GĐ 0` → `GĐ 5`, thông số `RuntimeProfile`, công thức `ensemble_formula`, bảng so sánh theo tầng, ma trận đồng thuận (%) và Top Features.

---

## 6. Bảng tra cứu tham số cấu hình & vận hành (`main.ipynb` & CLI)

| Tham số (`SentimentPipeline.run`) | Cờ CLI (`python -m src.pipeline`) | Mặc định   | Tác dụng & Khuyến nghị chỉnh                                                                                                                                                    |
| :----------------------------------- | :----------------------------------- | :------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tiktok_url`                       | `--url`                            | `None`      | Dán link video/ảnh TikTok (hỗ trợ cả `vt.tiktok.com` lẫn `www.tiktok.com`).                                                                                                |
| `input_dir`                        | `--input-dir`                      | `None`      | Trỏ thẳng vào thư mục cục bộ đã chuẩn bị sẵn (`data/<post_id>`).                                                                                                               |
| `run_media_analysis`               | `--skip-media`                     | `True`      | Bật/tắt nạp/trích xuất ngữ cảnh video/ảnh (`media_context.json`).                                                                                                                |
| `force_reanalyze_media`            | `--reanalyze-media`                | `False`     | Đặt `True` nếu muốn buộc Gemma 4 + Whisper chạy lại ngay cả khi đã có `data/<post_id>/media_context.json`.                                                                     |
| `prepare_only`                     | `--prepare-only`                   | `False`     | Đặt `True` nếu chỉ muốn chuẩn bị đủ dữ liệu vào `data/<post_id>/` rồi dừng trước Giai đoạn 2–3.                                                                                  |
| `enable_audio`                     | `--no-audio`                       | `True`      | Bật/tắt bước giải mã âm thanh bằng PyAV + Whisper ở Giai đoạn 1.                                                                                                                 |
| `run_ai_audit` | `--ai-audit` / `--no-ai-audit` / `--skip-audit` | `None` (notebook hỏi) / `False` (CLI) | Bật/tắt Giai đoạn 4 (đối chiếu & so sánh độc lập, không làm thay đổi kết quả thực tế GĐ 3; kiểm tra sẵn sàng Ollama/Gemini API trước khi chạy). |
| `audit_scope` | `--audit-scope` (`uncertain` / `all`) | `"uncertain"` | Chọn lọc thông minh theo bất đồng/mỉa mai/top like qua `_select_smart_audit_indices()` (`uncertain`, mặc định) hay chấm toàn bộ bình luận hợp lệ (`all`). |
| `audit_limit` | `--audit-limit` | `None` | Giới hạn số lượng tối đa câu gửi AI sau khi đã lọc theo `audit_scope` (`None` = chấm 100%). |
| `use_audit_cache` | `--no-audit-cache` | `True` | Mặc định đọc/ghi cache thẩm định AI tại `data/<post_id>/audit_cache.json`; truyền `--no-audit-cache` để ép chấm lại từ đầu. |
| `max_comments` | `--max-comments` | `500` | Số lượng bình luận thô tối đa (bao gồm cả reply nếu bật) khi crawl trên trình duyệt Edge (có thể tăng lên `2000` để crawl sâu). |
| `include_replies` | `--no-replies` | `True` | Bật/tắt tự động bấm mở rộng và thu thập các bình luận trả lời (reply). |
| `max_replies_per_comment` | `--max-replies-per-comment` | `3` | Giới hạn số reply tối đa cho mỗi bình luận chính (`None` = không giới hạn cho tới khi chạm `max_comments`). |
| `crawl_use_persistent_profile` & `crawl_user_data_dir` | `--browser-profile` / `--no-browser-profile` | `True` (`.browser_profile/tiktok_edge`) | Lưu cookie/phiên đăng nhập Edge tại `.browser_profile/tiktok_edge` (bỏ qua trong `.gitignore`); dùng `--no-browser-profile` hoặc `False` để chạy phiên tạm không lưu cookie. |
| `crawl_headless` & `crawl_interactive_pause` | `--headless-crawl` / `--no-crawl-pause` | `False` / `True` *(`--no-crawl-pause`: `False`)* | Ẩn trình duyệt khi crawl hoặc bỏ qua bước tạm dừng nhấn Enter (không khuyến nghị nếu TikTok hiện CAPTCHA). |
| `deduplicate_stats` | `--deduplicate-stats` / `--include-duplicates` | `True` | Mặc định `True`: loại bỏ các bình luận copy-paste lặp lại (`is_duplicate=True`) khỏi bảng tỷ lệ `%` tổng hợp; truyền `--include-duplicates` (hoặc `False`) để tính cả bình luận lặp. |
| `engine_mode` | `--engine` (`1`/`classical` hoặc `2`/`hybrid`) | `"hybrid"` *(notebook hỏi `1/2`)* | Chọn `1` / `classical` (ML truyền thống v4, 0% Deep Learning) hoặc `2` / `hybrid` (Kiến trúc 3 tầng: Deep Learning + ML Ensemble v4 + Từ điển & Luật). |
| `full_models` | `--full-models` | `False` | `False`: chạy Core Top-5 ML + `ml_ensemble` (nạp `polarity_core.joblib` `< 0.5s`, bỏ qua ML Emotion ở `hybrid`). `True`: chạy và xuất đủ 10+1 Polarity và 6+1 Emotion. |
| *(CLI only / `RETRAIN_ML`)* | `--retrain-ml` | `False` | Huấn luyện lại cụm mô hình Classical ML v4 (VI & EN) trước khi chạy pipeline. |
| `device` *(CommentAnalyzer / RuntimeProfile)* | `--device` (`auto` / `cuda` / `mps` / `cpu` / `cpu_int8`) | `"auto"` | Tự động phát hiện CUDA (bật FP16 + sequential offload khi VRAM `3–6 GB`), Apple MPS hoặc CPU đa luồng. |
| `cpu_quantize` *(CommentAnalyzer)* | `--cpu-quantize` | `False` | Bật lượng tử hóa động INT8 cho Transformer khi chạy trên CPU (`--device cpu --cpu-quantize` hoặc `--device cpu_int8`). |
| `min_dl_lang_count` *(CommentAnalyzer)* | `--min-dl-lang-count` | `5` | Ngưỡng số bình luận tối thiểu cho mỗi ngôn ngữ (`vi` / `en`) để kích hoạt Transformer; ngôn ngữ `< 5` câu dùng ML + Lexicon để tránh tốn thời gian nạp model. |
| `ollama_url` & `ollama_model` | `--ollama-url` / `--ollama-model` | `http://localhost:11434` / `gemma4-e2b-opt` | Địa chỉ Ollama và tên model cục bộ dùng cho GĐ 1 & GĐ 4. |
| `gemini_model` & `env_path` | `--gemini-model` / `--env-file` | `None` (`gemini-2.5-flash` / `.env`) | Model Google Gemini ưu tiên và đường dẫn tệp `.env` khi kích hoạt cơ chế fallback từ Local Ollama. |
| `whisper_model` *(MediaAnalyzer)* | `--whisper-model` | `"small"` | Kích thước mô hình Faster-Whisper (`tiny`, `base`, `small`, `medium`) cho tách lời thoại GĐ 1. |
| *(CommentAnalyzer models)* | `--visobert-model`, `--phobert-model`, `--emotion-model`, `--en-sentiment-model`, `--en-emotion-model` | *(Các mã HuggingFace mặc định)* | Tùy biến đường dẫn hoặc repo HuggingFace cho 5 mô hình Transformer Giai đoạn 3. |
| `unload_ollama_after_stage1` | *(mặc định bật)* | `True` | Tự động xả VRAM Gemma (`keep_alive=0`) và RAM Whisper (`unload_whisper_model()`) ngay sau Giai đoạn 1. |
| `data_dir` | `--data-dir` | `"data"` | Thư mục gốc lưu toàn bộ dữ liệu thu thập thô (`data/<post_id>/`). |
| `output_dir` | `--output` | `"outputs"` | Thư mục gốc xuất toàn bộ kết quả xử lý cuối cùng (`outputs/<run_name>/`). |
| *(CLI only)* | `--save-chart` | `None` | Đường dẫn lưu riêng thêm tệp `dashboard.png` (biểu đồ tổng hợp 2×2 tương thích ngược). |
