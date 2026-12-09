# Tài liệu Giải thích Chi tiết Cấu trúc, Cách hoạt động & Từ điển Dữ liệu Dự án

> **Đối tượng dự án:** Hệ thống Phân tích Cảm xúc Bình luận TikTok Song ngữ (`vi` / `en`) Đa phương thức (`e:\A\Sentiment-Analysis`).
> **Nguyên tắc kiến trúc cốt lõi:** Chỉ dùng mô hình AI tạo sinh (**Gemma 4 E2B** / fallback Gemini API) tại **Đầu vào** (đọc ngữ cảnh video/ảnh) và **Đầu ra** (tùy chọn **đối chiếu & so sánh độc lập**, giữ nguyên kết quả thực tế Giai đoạn 3); toàn bộ phần lõi ở giữa vận hành theo **Kiến trúc 3 tầng** (**Deep Learning chuyên biệt** `PhoBERT`, `ViSoBERT`, `Twitter-RoBERTa`, `DistilRoBERTa` + **Classical ML Meta-Ensemble v4** mặc định Top-5 lõi hoặc `--full-models` cho đủ 10+1 thuộc 4 họ thuật toán chuẩn + **Từ điển & Luật song ngữ**) qua **Confidence-Weighted Ensemble**, tự động tối ưu phần cứng đa nền tảng qua `src/runtime_profile.py` (`--device auto`) và hỗ trợ `--engine hybrid | classical`. Xem phân tích toán học & truy vết số học chi tiết tại [STAGE3_DEEP_DIVE.md](STAGE3_DEEP_DIVE.md).

---

## Mục lục

- [1. Bản đồ cấu trúc toàn bộ dự án](#1-bản-đồ-cấu-trúc-toàn-bộ-dự-án)
- [2. Luồng hoạt động từ đầu đến cuối (End-to-End Flow)](#2-luồng-hoạt-động-từ-đầu-đến-cuối-end-to-end-flow)
  - [2.1. Sơ đồ luồng dữ liệu tổng thể](#21-sơ-đồ-luồng-dữ-liệu-tổng-thể)
  - [2.2. Giải phẫu chi tiết 6 giai đoạn hoạt động & Luồng dữ liệu vào–ra (`GĐ 0 → GĐ 5`)](#22-giải-phẫu-chi-tiết-6-giai-đoạn-hoạt-động--luồng-dữ-liệu-vàora-gđ-0--gđ-5)
  - [2.3. Chu kỳ quản lý tài nguyên (CPU ↔ GPU & `RuntimeProfile`)](#23-chu-kỳ-quản-lý-tài-nguyên-cpu--gpu--runtimeprofile)
  - [2.4. Truy vết thực tế một bình luận xuyên suốt đường ống (Giai đoạn 0 → Giai đoạn 5)](#24-truy-vết-thực-tế-một-bình-luận-xuyên-suốt-đường-ống-giai-đoạn-0--giai-đoạn-5)
- [3. Giải thích chi tiết từng thành phần mã nguồn (`src/`)](#3-giải-thích-chi-tiết-từng-thành-phần-mã-nguồn-src)
- [4. Từ điển dữ liệu đầu vào & mô hình lưu đệm (`data/` và `models/`)](#4-từ-điển-dữ-liệu-đầu-vào--mô-hình-lưu-đệm-data-và-models)
- [5. Từ điển dữ liệu & Ý nghĩa kết quả đầu ra (`outputs/<run_name>/`)](#5-từ-điển-dữ-liệu--ý-nghĩa-kết-quả-đầu-ra-outputsrun_name)
- [6. Bảng tra cứu tham số cấu hình & vận hành (`main.ipynb` & CLI)](#6-bảng-tra-cứu-tham-số-cấu-hình--vận-hành-mainipynb--cli)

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
├── src/                                  # MÃ NGUỒN CHÍNH (Package Python — 15 tệp, 16.382 dòng)
│   ├── __init__.py                       # (148 dòng) Xuất biểu tượng (Lazy Export) cho toàn gói src
│   ├── runtime_profile.py                # (293 dòng) Tự động phát hiện CPU/RAM/CUDA/MPS để thiết lập FP16, sequential offload, INT8, batch size & số worker
│   ├── ingestion/
│   │   ├── __init__.py                   # (19 dòng) Export các thành phần thu thập TikTok
│   │   └── tiktok_collector.py           # (2.397 dòng) Giai đoạn 0 (Chuẩn bị dữ liệu): Tải video/ảnh & crawl bình luận TikTok (profile tách theo kênh .browser_profile/tiktok_edge, tự mở khung bình luận & đóng modal đăng nhập, chờ tự nhiên chống rate-limit; mặc định 500 comment, 3 reply/comment)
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
| `Modelfile`          | `PARAMETER num_ctx`           | `16384`                              | Mở rộng cửa sổ ngữ cảnh từ 4.096 mặc định lên **16.384 tokens** (đủ chứa chuỗi khung hình thích ứng `8–16` khung video `512px`, tự hạ `448px` ở `16` khung trên Local + lời thoại Whisper + Prompt), nhưng không quá lớn để làm tràn 4 GB VRAM. |
| `Modelfile`          | `PARAMETER num_gpu`           | `99`                                 | Ép đẩy toàn bộ các lớp mạng của Gemma 4 E2B lên GPU rời để đạt tốc độ suy luận cao nhất.                                                                                                   |
| `Modelfile`          | `temperature / top_p / top_k` | `1.0 / 0.95 / 64`                    | Giá trị mặc định ở cấp Modelfile; khi gọi API ở Giai đoạn 1 và Giai đoạn 4, code Python ghi đè xuống `0.10` để AI trả lời chuẩn xác theo JSON Schema.                    |

---

## 2. Luồng hoạt động từ đầu đến cuối (End-to-End Flow)

### 2.1. Sơ đồ luồng dữ liệu tổng thể

```mermaid
flowchart TD
    U["Người dùng chọn nguồn đầu vào (1. Link TikTok • 2. Thư mục đã chuẩn bị sẵn)<br/>(main.ipynb hoặc CLI python -m src.pipeline)"] --> S0

    subgraph B0["Giai đoạn 0: Chuẩn bị dữ liệu (src/ingestion/tiktok_collector.py → data/post_id/)"]
        S0["collect_tiktok_post() hoặc resolve_local_input_dir()"] --> D1["Lưu/đọc video.mp4 hoặc images/ và metadata.json"]
        S0 --> S0B["crawl_tiktok_comments() (tự động mở reply) hoặc load_comments_dataframe()"]
        S0B --> D2["Lưu/đọc raw_comments.csv (11 cột gồm reply_id & parent_comment_id)"]
    end

    D1 --> G1A
    subgraph S1["Giai đoạn 1: Trích xuất và lưu/nạp ngữ cảnh video (GPU 4GB + CPU → data/post_id/media_context.json)"]
        G1A["Nếu đã có media_context.json → nạp thẳng; ngược lại trích khung hình thích ứng<br/>8–16 Local / 8–24 Gemini (512px/448px, F1 00:02) hoặc ảnh 768px"] --> G1C["Gemma 4 E2B (gemma4-e2b-opt, GPU) hoặc Gemini API<br/>xuất MediaAnalysisResult (11 trường) và lưu media_context.json"]
        G1B["PyAV tách tiếng 16kHz + Faster-Whisper (small, CPU/CUDA)<br/>chép lời kèm mốc thời gian (MM:SS-MM:SS)"] --> G1C
        G1C --> G1D["unload_ollama_model() + unload_whisper_model()<br/>Giải phóng 100% VRAM GPU và RAM"]
    end

    D2 --> G2A
    G1D --> G2A

    subgraph S2["Giai đoạn 2: Tiền xử lý NLP và Lọc nhiễu có ngữ cảnh video (100% CPU)"]
        G2A["normalize_tiktok_emojis() + clean_comment_text()<br/>Chuẩn hóa Emoji và Teencode"] --> G2B["detect_language(): Phân loại VI, EN, OTHER"]
        G2B --> G2C["_detect_filter_reason() + underthesea POS/NER<br/>Lọc 7 loại nhiễu (bảo vệ thực thể video)"]
        G2C -->|"Không hợp lệ"| NOISE["Nhánh nhiễu: filtered_noise.csv (9 cột)"]
        G2C -->|"Hợp lệ vi, en"| G2D["underthesea word_tokenize + TF-IDF Cosine ngữ cảnh<br/>Gắn cờ is_on_topic, context_relevance, matched_video_terms"]
    end

    G2D --> R1
    subgraph S3["Giai đoạn 3: Lõi Phân tích Cảm xúc 3 Tầng (RuntimeProfile: CUDA FP16 offload / MPS / CPU INT8)"]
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

    subgraph S4["Giai đoạn 4: AI Đầu ra — Đối chiếu & So sánh độc lập (Mặc định TẮT RUN_AI_AUDIT=False, giữ nguyên kết quả GĐ 3)"]
        G4A["GemmaAuditor.audit_comments() + audit_cache.json<br/>_select_smart_audit_indices() mặc định uncertain hoặc all"] --> G4B["build_model_comparison()<br/>Agreement %, Macro-F1, Cohen's Kappa + model_key & tier"]
        G4B --> G4C["generate_overall_verdict()<br/>Nhận định độ chính xác, điểm mạnh và điểm yếu"]
    end

    NOISE --> EXP
    G4C --> EXP["Giai đoạn 5: SentimentPipeline._export_outputs() (đo timer GĐ 5)<br/>+ plot_overview_dashboard() + plot_models_dashboard() + generate_html_report()"]
    EXP --> OUT["outputs/run_name/ (8 tệp tự động + dashboard.png = tối đa 9 tệp):<br/>report.html • final_results.csv • detailed_model_outputs.csv<br/>filtered_noise.csv • model_comparison.csv • report.json<br/>dashboard_overview.png • dashboard_models.png • dashboard.png"]
```

### 2.2. Giải phẫu chi tiết 6 giai đoạn hoạt động & Luồng dữ liệu vào–ra (`GĐ 0 → GĐ 5`)

Đường ống `SentimentPipeline` (`src/pipeline.py`) tổ chức toàn bộ hệ thống thành **1 giai đoạn chuẩn bị (`GĐ 0`) và 5 giai đoạn xử lý tuần tự (`GĐ 1` → `GĐ 5`)**. Mỗi giai đoạn đều ghi lại `id`, `title`, `status` (`completed` | `cached` | `skipped` | `failed`), `duration_sec`, `summary` và `metrics` vào trường `pipeline_stages` trong `report.json`:

| Giai đoạn | Tên hiển thị & Thành phần chính | Dữ liệu đi vào (Input) | Cơ chế hoạt động bên trong | Dữ liệu đi ra (Output) | Trạng thái có thể gặp |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`GĐ 0`** | **Chuẩn bị dữ liệu đầu vào**<br/>(`src/ingestion/tiktok_collector.py`) | • **Chế độ Link:** URL TikTok (`--url`), tùy chọn `max_comments=500`, `include_replies=True`, `max_replies_per_comment=3`.<br/>• **Chế độ Thư mục:** Đường dẫn cục bộ `--input-dir data/<post_id>/`. | **1) Chế độ Link:** Giải mã short link (`vt.tiktok.com`), tải `video.mp4` qua `yt-dlp` (hoặc bộ ảnh `images/slide_XX.jpg` 2 tầng HTTP/Edge cho Photo Mode); mở Edge (`.browser_profile/tiktok_edge`), tự đóng popup đăng nhập, bấm mở khung bình luận, cuộn theo nhịp tự nhiên và bấm mở reply; bóc JSON API `/api/comment/list/` & `/reply/` rồi sắp gốc theo `likes` giảm dần, gom reply ngay dưới cha.<br/>**2) Chế độ Thư mục:** Bỏ qua crawl, gọi `load_comments_dataframe()` đọc lại dữ liệu đã lưu sẵn trên đĩa. | • Thư mục `data/<post_id>/`: `video.mp4` (hoặc `images/`), `metadata.json` (13 trường), `raw_comments.csv` (11 cột).<br/>• Trong RAM: `TikTokMediaBundle` + `raw_df` (DataFrame thô).<br/>• Nếu bật `--prepare-only`: lưu thêm `media_context.json` rồi **dừng** tại đây. | • `completed`: vừa tải & crawl mới từ TikTok.<br/>• `cached`: nạp từ thư mục cục bộ đã có sẵn (`--input-dir`). |
| **`GĐ 1`** | **Ngữ cảnh Media (`VLM + Whisper`)**<br/>(`src/models/media_context.py` + `llm_client.py`) | • `video.mp4` hoặc `images/` + `caption` từ `GĐ 0`.<br/>• Hoặc tệp `data/<post_id>/media_context.json` có sẵn. | **1) Kiểm tra cache:** Nếu đã tồn tại `media_context.json` và không truyền `--reanalyze-media` → nạp thẳng trong `< 0.01s`.<br/>**2) Khi trích xuất mới:** PyAV tách audio `16 kHz` cho Faster-Whisper (`small`) chép lời kèm mốc giờ `[MM:SS-MM:SS]`, chạy song song với tách khung hình thích ứng (`max_frames="auto"`, bỏ 3% đầu & 5% cuối, lọc tối/trùng, đóng nhãn `F1 00:02`): theo thời lượng video (`≤45s`: `8`, `≤90s`: `10`, `≤180s`: `12` Local / `16` Gemini, `>180s`: `16` Local / `20` Gemini), cộng `+4` khung nếu video không có lời thoại (trần `16` Local ở cạnh `448px`, `24` Gemini API ở `512px`). Với Photo Mode, dùng ảnh `768px` và giữ riêng ngưỡng bật đọc 2-pass `slideshow_two_pass_threshold = 8`. Sau đó `LLMClient` ưu tiên **Gemma 4 E2B** (`gemma4-e2b-opt` tại `localhost:11434`), tự động dự phòng chuỗi 6 model **Google Gemini API** nếu Ollama tắt, ép JSON Schema **Evidence-First 11 trường**. Kết thúc pha tự động gọi `unload_ollama_model(keep_alive=0)` + `unload_whisper_model()` xả sạch VRAM/RAM. | • Tệp `data/<post_id>/media_context.json` (17 trường).<br/>• Trong RAM: `MediaAnalysisResult` truyền sang `GĐ 2`, `GĐ 3`, `GĐ 4`, `GĐ 5`. | • `cached`: đọc lại `media_context.json` có sẵn.<br/>• `completed`: mới trích khung hình + Whisper + VLM.<br/>• `skipped`: truyền `--skip-media` hoặc không có tệp media. |
| **`GĐ 2`** | **Tiền xử lý NLP & Lọc nhiễu**<br/>(`src/preprocessing/text_cleaner.py`) | • `raw_df` (`raw_comments.csv`) từ `GĐ 0`.<br/>• `MediaAnalysisResult` (`doi_tuong_chinh`, `tu_khoa`, `tom_tat_ngan`, `transcript`...) từ `GĐ 1`. | **1) Chuẩn hóa:** Đổi 23 mã chữ TikTok (`[Cười]`) về Unicode Emoji (`😂`), xóa URL, rút gọn lặp chữ `>= 4` về 2, đổi 38 từ teencode VI an toàn (`ko` → `không`, `mn` → `mọi người`).<br/>**2) Phân tầng ngôn ngữ:** `detect_language()` phân `vi`, `en`, `other` (loại phi-Latin và ngoại ngữ Latin như Tây Ban Nha/Bồ Đào Nha/Pháp).<br/>**3) Lọc 7 tầng bảo vệ thực thể:** `_detect_filter_reason()` tách bỏ rỗng, toàn link/ký tự, chỉ `@tag` bạn bè, spam/SĐT, ngôn ngữ ngoài phạm vi, từ vô nghĩa (`fyp`, `tem`), chỉ tên riêng (`underthesea` NER/POS) — nhưng **bảo vệ thực thể** xuất hiện trong video.<br/>**4) Tách từ & Ngữ cảnh:** `underthesea.word_tokenize()` nối từ ghép cho `vi`; TF-IDF Cosine với 2 văn bản tham chiếu video + thưởng khớp thực thể tính `context_relevance` và `is_on_topic` (`>= 0.12` hoặc khớp thực thể); đánh dấu `is_duplicate` & `has_sarcasm_signal`. | • Danh sách `PreprocessedComment` tách thành **2 luồng**:<br/>  – **Nhánh hợp lệ (`is_valid=True`, `vi`/`en`):** đi tiếp sang `GĐ 3`.<br/>  – **Nhánh nhiễu (`is_valid=False`):** giữ riêng để xuất `filtered_noise.csv` ở `GĐ 5`.<br/>• `noise_filter_summary` (số thô, hợp lệ, nhiễu, trùng, phân bố 7 mã lọc). | • `completed`: luôn chạy 100% trên CPU cho mọi lượt phân tích. |
| **`GĐ 3`** | **Lõi Phân tích Cảm xúc 3 Tầng**<br/>(`src/models/classical_ml.py` + `sentiment_engine.py`) | • Các `PreprocessedComment` hợp lệ từ `GĐ 2`.<br/>• `MediaAnalysisResult` từ `GĐ 1`.<br/>• Cache `models/classical_ml/{vi,en}/*.joblib`.<br/>• `RuntimeProfile` từ `runtime_profile.py`. | **1) Định tuyến ngôn ngữ (`vi` / `en`):**<br/>**2) Tầng Classical ML v4 & Luật Từ điển (luôn chạy trên CPU):** Nạp `polarity_core.joblib` (`< 16 MB`, `< 0.5s`) chạy Top-5 tuyến tính/SVM + `ml_ensemble` (hoặc thêm `polarity_extended.joblib` & `emotion_ml_model.joblib` nếu `--full-models` / `classical`), song song `BilingualLexiconScorer` (50/68 từ VI, 47/40 từ EN, phủ định, cường độ ±2).<br/>**3) Tầng Deep Learning (`--engine hybrid`, khi `len(lang) >= 5`):** Khử trùng lặp chuỗi, sắp giảm theo độ dài, chạy `PhoBERT` + `ViSoBERT` + `PhoBERT-Emotion` (`vi`) và `Twitter-RoBERTa` + `DistilRoBERTa-Emotion` (`en`) theo `RuntimeProfile` (CUDA FP16 + `sequential_offload` / MPS / CPU INT8).<br/>**4) Hợp nhất & Hậu xử lý:** Confidence-Weighted Ensemble (`_branch_weight`) → Chuẩn hóa #1 → `_apply_emotion_cues()` → **4 luật hậu xử lý** (bảo vệ lời khen thực thể, giảm phạt trêu vui emoji cười, nắn phản bác/mỉa mai, nhất quán Emotion–Polarity) → Chuẩn hóa #2 → `compute_polarity_score()` (`NEG <= -0.16`, `NEU [-0.14,+0.14]`, `POS >= +0.16`) → `_compute_context_alignment()` (9 nhánh) → gắn cờ `needs_audit` → `summarize()` (mặc định loại trùng khỏi `%`, giữ nguyên số dòng). | • Danh sách `AnalyzedComment` (đủ nhãn chính, 7 cảm xúc, xác suất, điểm liên tục, phiếu bầu từng mô hình con, cờ `needs_audit`).<br/>• `sentiment_summary` (phân bố cực tính/cảm xúc, `confidence_distribution`, `branch_agreement_pct`, `on_topic_summary`, `top_examples`, `model_timings_sec`).<br/>• Top 10 từ khóa TF-IDF (`overall`, `positive`, `negative`). | • `completed`: chạy cho mọi bình luận hợp lệ; nếu chỉ có `0` bình luận hợp lệ sẽ báo `skipped` và xuất báo cáo rỗng an toàn. |
| **`GĐ 4`** | **AI Đối chiếu & So sánh độc lập (Tùy chọn)**<br/>(`src/models/gemma_auditor.py`) | • `AnalyzedComment` từ `GĐ 3`.<br/>• `MediaAnalysisResult` từ `GĐ 1`.<br/>• Tệp `data/<post_id>/audit_cache.json` (nếu có). | **Nguyên tắc bất biến:** **Không ghi đè** `polarity`/`emotion` của `GĐ 3`.<br/>**1) Khi bật `--ai-audit`:** Nếu `audit_scope="uncertain"` (mặc định), `_select_smart_audit_indices()` chọn lọc các ca rủi ro (`needs_audit`, `has_sarcasm_signal`, độ tự tin thấp, on-topic, top likes); nếu `all`, chọn toàn bộ. Tra `audit_cache.json` bằng khóa SHA-256; các câu chưa có cache được gom lô (`8` câu/lô Ollama hoặc `20` câu/lô Gemini API, `temperature=0.1`) để AI chấm độc lập (`ai_polarity`, `ai_emotion`, `ai_is_sarcasm`, `ai_reason`), rồi ghi bổ sung vào `audit_cache.json`.<br/>**2) Dù bật hay tắt:** `build_model_comparison()` luôn tổng hợp bảng đối chiếu các mô hình (`GĐ 3` + `GĐ 4` nếu có, tính `agreement_vs_ai_pct`, `macro_f1_vs_ai`, `cohen_kappa_vs_ai`); nếu có AI Audit, `generate_overall_verdict()` sinh nhận định tổng quan. | • Danh sách `GemmaAuditItem` (rỗng nếu tắt GĐ 4).<br/>• Cập nhật `data/<post_id>/audit_cache.json`.<br/>• Bảng `model_comparison` (`polarity_models`, `emotion_models`) & `ai_audit_verdict`. | • `skipped`: mặc định tắt (`RUN_AI_AUDIT=False` / `--no-ai-audit`).<br/>• `completed`: đã đối chiếu xong qua Ollama hoặc Gemini API.<br/>• `failed`: LLM không sẵn sàng (hệ thống vẫn tiếp tục sang `GĐ 5`). |
| **`GĐ 5`** | **Xuất kết quả & Trực quan hóa**<br/>(`src/pipeline.py`, `visualization.py`, `report_html.py`) | • Toàn bộ kết quả từ `GĐ 0 → GĐ 4` (`raw_df`, `PreprocessedComment`, `AnalyzedComment`, `GemmaAuditItem`, `model_comparison`, `RuntimeProfile`, timers). | Sắp xếp bình luận gốc theo `likes` giảm dần và gom reply trực tiếp dưới bình luận cha (`stt = 1..N`), rồi tuần tự gọi:<br/>1) Xuất **4 tệp CSV** 1 dòng header `snake_case` (tự động ẩn cột mở rộng/AI khi chưa bật).<br/>2) `plot_overview_dashboard()` & `plot_models_dashboard()` vẽ 2 bảng biểu đồ 2×2 PNG (và `plot_sentiment_dashboard()` nếu truyền `--save-chart`).<br/>3) `generate_html_report()` biên dịch báo cáo HTML tự chứa 4 khu vực + SVG nhúng + JSON Comment X-Ray.<br/>4) Ghi `report.json` kèm `pipeline_stages` (cả thời gian `GĐ 5`) & `exported_files`. | • Thư mục `outputs/<run_name>/` gồm **8 tệp tự động**: `final_results.csv`, `detailed_model_outputs.csv`, `filtered_noise.csv`, `model_comparison.csv`, `report.json`, `dashboard_overview.png`, `dashboard_models.png`, `report.html` (**+ tệp thứ 9** `dashboard.png` nếu bật `--save-chart`). | • `completed`: xuất xong toàn bộ 8–9 tệp đầu ra. |

### 2.3. Chu kỳ quản lý tài nguyên (CPU ↔ GPU & `RuntimeProfile`)

Để chạy trơn tru đồng thời **Gemma 4 E2B (VLM)**, **Faster-Whisper** và tối đa **5 mô hình Transformer (PhoBERT/RoBERTa)** trên cả máy GPU 4 GB VRAM lẫn máy chỉ có CPU hoặc Apple Silicon, `src/runtime_profile.py` tự động điều phối tài nguyên theo 3 pha:

1. **Pha 1 — Chuẩn bị Ngữ cảnh (`Giai đoạn 1`, nếu có media & bật `run_media_analysis=True`):** Ollama nạp `gemma4-e2b-opt` lên GPU 4 GB để đọc chuỗi khung hình thích ứng (`8–16` khung `512px`/`448px` trên Local; tối đa `24` khung `512px` nếu dùng Gemini API; Photo Mode dùng ảnh `768px` và chạy 2-pass khi `> 8` ảnh) + transcript Whisper (`faster-whisper small`, `int8_float16` trên CUDA hoặc `int8` trên CPU) và sinh JSON ngữ cảnh Evidence-First. Kết thúc pha, `unload_ollama_model()` gửi `"keep_alive": 0` xả sạch VRAM và `unload_whisper_model()` giải phóng Whisper khỏi RAM.
2. **Pha 2 — Lõi Phân tích 3 Tầng (`Giai đoạn 2 & 3`):**
   - Toàn bộ `underthesea`, trích `FeatureUnion` TF-IDF và bộ **Classical ML v4** (`polarity_core.joblib` `< 16 MB`, nạp `< 0.5s`) chạy trên CPU.
   - Với các mô hình Transformer (`--engine hybrid` và ngôn ngữ có ≥ `min_dl_lang_count = 5` bình luận): trên GPU `3.0–5.99` GB VRAM (như RTX 3050 4 GB), bật **`FP16` (`torch.amp.autocast`) + `sequential_offload`** (nạp tuần tự từng model lên CUDA rồi đưa về CPU + `empty_cache()`), kết hợp khử trùng lặp & sắp xếp theo độ dài câu để rút thời gian GĐ 3 xuống còn **`~4.1–5.8s`** ấm cache; trên máy không có GPU chạy CPU (tùy chọn `--cpu-quantize` INT8).
3. **Pha 3 — Chiếm lại GPU (`Giai đoạn 4`, tùy chọn):** Chỉ chạy khi `run_ai_audit=True` — Ollama nạp lại `gemma4-e2b-opt` lên GPU (hoặc gọi Google Gemini API dự phòng) để chấm độc lập theo từng lô 8–20 bình luận (có hỗ trợ đĩa đệm `audit_cache.json` trừ khi bật `--no-audit-cache`). Nếu tắt Giai đoạn 4 (`run_ai_audit=False` hoặc `--no-ai-audit`), pipeline bỏ qua hoàn toàn pha này.

### 2.4. Truy vết thực tế một bình luận xuyên suốt đường ống (Giai đoạn 0 → Giai đoạn 5)

Lấy đúng 1 bình luận thật từ lượt chạy video tiếng Việt **`7712874877576891669`** (*"Thú cưng (Hamster ăn hoa quả)"*, dòng `stt = 2` trong `outputs/7712874877576891669/final_results.csv` & `detailed_model_outputs.csv`):

1. **Giai đoạn 0 — Chuẩn bị dữ liệu (`data/7712874877576891669/raw_comments.csv`):**
   - Đây là bình luận trả lời (`comment_type = "Trả lời"`, `is_reply = True`), nằm ngay dưới bình luận gốc `stt = 1` (`comment_id = "7713163557840306962"`):
     `comment_id = ""`, `reply_id = "7713187942735725333"`, `parent_comment_id = "7713163557840306962"`, `username = "sang18nd"`, `nickname = "Nguyễn Trường Sang"`, `likes = 160`, `reply_count = 0`, `created_at = "2026-11-28 18:49:00"`.
   - `comment` gốc: `"bro có thể đã quá ám ảnh về cái đó à😂"`.
2. **Giai đoạn 1 — Ngữ cảnh Media (`data/7712874877576891669/media_context.json`):**
   - Tái sử dụng cache `media_context.json` (`0.0s`): xác định `chu_de_chinh = "Thú cưng (Hamster ăn hoa quả)"`, `muc_dich_chinh = "Giải trí / Hài hước"` (kích hoạt cờ `is_humor_media = True`), `doi_tuong_chinh = ["Hamster"]`.
3. **Giai đoạn 2 — Tiền xử lý & Ngữ cảnh (`PreprocessedComment`):**
   - `detect_language` phát hiện ký tự đặc trưng tiếng Việt (`ể, á, ả, à`) → `language = "vi"`.
   - `clean_comment_text` giữ nguyên câu sạch `cleaned_text = "bro có thể đã quá ám ảnh về cái đó à😂"`; không dính bộ lọc 7 tầng (`is_valid = True`).
   - `underthesea.word_tokenize` nối từ ghép → `segmented_text = "bro có_thể đã quá ám_ảnh về cái đó à 😂"`.
   - Không khớp thực thể `"Hamster"` và TF-IDF Cosine thấp → `context_relevance = 0.0867` (`< 0.12`) → `is_on_topic = False`. Không trùng lặp (`is_duplicate = False`), không chứa từ tiêu cực trong danh sách mỉa mai (`has_sarcasm_signal = False`).
4. **Giai đoạn 3 — Lõi 3 Tầng (`AnalyzedComment`):**
   - Định tuyến vào nhánh **Tiếng Việt** (`157` câu `vi >= 5`, chạy cả DL + ML Core Top-5 + Lexicon):
     + 5 mô hình Classical ML Core (`LR`, `Ridge`, `SGD`, `LinearSVC`, `NBSVM`) và `ml_ensemble` đều dự đoán **`NEG`**; `BilingualLexiconScorer` → **`NEU`**; `PhoBERT` → **`NEU`**; `ViSoBERT` → **`POS`**.
     + `PhoBERT-Emotion` + `_apply_emotion_cues()` xuất `emotion = "Sadness"` (`emotion_vi = "Buồn bã"`, `emotion_confidence_pct = 88.64`).
     + Tổ hợp Confidence-Weighted Ensemble (`0.40 PhoBERT + 0.20 ViSoBERT + 0.25 ML_Ensemble + 0.15 Lexicon`) ban đầu cho `NEG` dẫn đầu (`0.4000`), nhưng nhờ **Luật 2 (Playful Laugh trên video hài `is_humor_media=True` gặp emoji `😂`)**, hệ thống giảm phạt `NEG` xuống `0.2909` và nâng `POS` lên **`0.3815`** (`NEU = 0.3276`) → `polarity = "POS"`, `polarity_vi = "Tích cực"`, `polarity_confidence_pct = 38.15`.
     + `compute_polarity_score` khóa vào dải dương (`>= +0.16`) → `polarity_score = +0.16`.
     + Do `PhoBERT (NEU) != ViSoBERT (POS)` và `polarity_confidence = 38.15% < 65%` → `needs_review = True` (`context_alignment = "Ít liên quan / Bình luận ngoài lề"`).
5. **Giai đoạn 4 & 5 — Xuất kết quả (và minh họa nhánh AI Audit):**
   - Trên lượt chạy `7712874877576891669` (tắt GĐ 4): `GĐ 5` ghi 21 cột vào `outputs/7712874877576891669/final_results.csv` và đánh dấu `Cần rà soát (<65%)` trên `dashboard_models.png`.
   - Khi bật **GĐ 4 (`--ai-audit`)** (ví dụ ở lượt chạy `outputs/7697221865542241557/`, `Gemini 3.5 Flash` chấm toàn phần `174/174` câu), hệ thống giữ nguyên kết quả GĐ 3 và ghi thêm 8 cột `ai_*` — chẳng hạn ở dòng `stt = 3` (`"gore quality"`): GĐ 3 chấm `NEU` (`0.0022`, `needs_review = True`), còn GĐ 4 bổ sung `ai_polarity = "NEG"`, `ai_polarity_vi = "Tiêu cực"`, `ai_emotion = "Disgust"`, `ai_is_sarcasm = False`, `ai_agrees_polarity = False`, `ai_agrees_emotion = True`, `ai_reason = "Chê bai chất lượng video kém."`.

---

## 3. Giải thích chi tiết từng thành phần mã nguồn (`src/`)

### 3.1. `src/__init__.py` (148 dòng) — Cơ chế xuất biểu tượng lười (Lazy Export)

- Khai báo danh sách công khai `__all__` (**36 lớp, hàm và hằng số**, gồm thêm `generate_html_report`, `plot_overview_dashboard`, `plot_models_dashboard`, `plot_sentiment_dashboard`) cùng từ điển ánh xạ `_EXPORT_MAP`.
- Dùng hàm `__getattr__(name)`: khi người dùng gọi `from src import SentimentPipeline`, Python mới tự động nạp đúng mô-đun con (`src.pipeline`), tránh tình trạng vừa `import src` đã phải kéo theo `torch`, `transformers`, `cv2` gây chậm khởi động.

### 3.2. `src/ingestion/tiktok_collector.py` (2.397 dòng) — Giai đoạn 0 (Chuẩn bị dữ liệu): Thu thập & Đọc dữ liệu (`src/ingestion/__init__.py`: 19 dòng)

| Thành phần                                  | Loại                       | Vai trò & logic hoạt động                                                                                                                                                                                                                                                                                                                                                             |
| :-------------------------------------------- | :-------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `TikTokMediaBundle`                         | `dataclass` (13 trường) | Đóng gói kết quả tải về gồm `url`, `resolved_url`, `post_id`, `media_type` (`"video"` hoặc `"image"`), `media_paths`, `caption`, `hashtags`, `uploader`, `title`, `duration`, `like_count`, `comment_count`, `metadata_path`.                                                                                                                     |
| `extract_post_id(url)`                      | Hàm                        | Dùng biểu thức chính quy trích chuỗi số ID cuối URL TikTok (`/video/<id>` hoặc `/photo/<id>`).                                                                                                                                                                                                                                                          |
| `_resolve_short_url(url)`                   | Hàm nội bộ               | Gửi HTTP HEAD/GET cho các link rút gọn như `vt.tiktok.com` / `vm.tiktok.com` để lấy đường dẫn đầy đủ chứa `@username/video/<id>`.                                                                                                                                                                                                                       |
| `_build_ytdlp_options(outtmpl, has_ffmpeg)` | Hàm nội bộ               | Nếu `shutil.which("ffmpeg")` có FFmpeg, cho phép `yt-dlp` tải và ghép luồng tốt nhất (`bv*+ba/b`); nếu máy **không có FFmpeg**, ép chọn luồng MP4 ghép sẵn (`b[ext=mp4]/best[ext=mp4]/b`).                                                                                                                                                            |
| `download_tiktok_media(url, data_dir)`      | Hàm chính                 | Giải quyết short link, tạo thư mục `data/<post_id>/`, chạy `yt-dlp` tải `video.mp4`. Nếu là bài đăng trượt ảnh (Photo Mode), chạy tải 2 tầng: Tầng 1 HTTP JSON, Tầng 2 dự phòng Microsoft Edge (`/api/item/detail/` + DOM), lưu thành `slide_01.jpg`, ... vào `data/<post_id>/images/`.                                                                       |
| `collect_tiktok_post(...)`                  | Hàm Giai đoạn 0 (Chuẩn bị dữ liệu) | Điều phối tải media + thu thập comment (mặc định `max_comments=500`, `include_replies=True`, `max_replies_per_comment=3`, `user_data_dir=DEFAULT_BROWSER_PROFILE_DIR`): nếu Photo Mode cần fallback sang Edge thì gộp tải ảnh + crawl comment trong **cùng 1 cửa sổ Edge**. |
| `_resolve_channel_profile_dir(...)`, `_open_persistent_browser_context(...)` & `_windows_proactor_loop_context()` | Hàm nội bộ | Tách thư mục profile riêng cho từng kênh trình duyệt (`msedge`/`chrome`/`chromium`, lưu tại `.browser_profile/tiktok_edge` và bỏ qua trong `.gitignore`) để tránh xung đột khóa/token; truyền `user_data_dir=None` / `--no-browser-profile` để chạy phiên tạm. Khởi tạo an toàn ProactorEventLoop trên Windows theo context manager và tự khôi phục policy gốc khi thoát. |
| `_dismiss_tiktok_login_modal(page)`, `_has_loaded_comments_in_dom(page)`, `_try_open_comments_panel(page)` & `_has_blocking_captcha_or_login(page)` | Hàm nội bộ | Tự động đóng modal đăng nhập che màn hình, kiểm tra DOM đã nạp bình luận hay chưa, chủ động bấm mở khung bình luận bằng thao tác Playwright thật nếu cần, và nhận diện trang đang bị Captcha/login/lỗi tải trang chặn. |
| `_scroll_and_collect_comments_on_page(...)` & `_expand_visible_replies(...)` | Hàm nội bộ | Cuộn trang theo nhịp chờ tự nhiên có giới hạn (`min_dwell = random.uniform(0.85, 1.35)` giây, `max_wait_sec = 5.0`) để tôn trọng rate-limit của TikTok; tự động bấm *"Xem X câu trả lời / View replies"* (giới hạn `max_clicks_per_scroll = 3` hoặc `4` khi mở rộng sâu) kèm theo dõi stall để không lặp vô hạn. |
| `_classify_comment_api_url(resp_url)`, `_process_comment_api_response(...)` & `_parse_comment_items(payload)` | Hàm nội bộ | Nhận diện URL API bình luận bất kể có dấu `/` cuối trước `?` hay không; đọc JSON từ `/api/comment/list/` (gồm cả `reply_comment` preview) và `/api/comment/list/reply/` để bóc `comment_id`, `is_reply`, `parent_comment_id`, `reply_to_comment_id`, `reply_to_username`, `likes`, `reply_count`, `created_at`. |
| `crawl_tiktok_comments(...)`                | Hàm chính                 | Mở Microsoft Edge thật (`channel="msedge"`, dùng profile tách theo kênh nếu bật persistent profile), chỉ tạm dừng tương tác nếu bị dính Captcha/login chặn, cuộn + mở rộng reply tới khi đủ `max_comments` (mặc định `500`, `max_replies_per_comment=3`), sắp xếp bình luận gốc theo `likes` giảm dần và gom reply ngay bên dưới bình luận cha (reply mồ côi xếp cuối theo `likes` giảm dần) qua `_sort_comment_rows_by_likes()`, ghi ra `data/<post_id>/raw_comments.csv` (**11 cột**: trên dòng reply, `comment_id` để trống, ID trả lời nằm ở `reply_id` và vẫn giữ `parent_comment_id`). |
| `load_comments_dataframe(source)`           | Hàm tiện ích             | Đọc `.csv` hoặc `.json` (hỗ trợ cả tiêu đề 2 dòng xuất từ pipeline, ép kiểu `str` cho các cột ID 19 chữ số; **tương thích ngược** với cả CSV **11 cột** mới, CSV **12 cột** cũ lẫn CSV **10 cột** chỉ có `reply_id`), chuẩn hóa cột `"comment"` cùng đầy đủ 12 cột metadata chuẩn (`_NORMALIZED_COMMENT_COLUMNS`). |

### 3.3. `src/models/llm_client.py` (696 dòng) — Lớp trừu tượng Dual-Provider AI & Google Gemini Fallback (`src/models/__init__.py`: 56 dòng)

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

### 3.4. `src/models/media_context.py` (1.058 dòng) — Giai đoạn 1: AI Đầu vào (Gemma 4 E2B / Gemini + Whisper)

| Thành phần                                  | Loại                       | Vai trò & logic hoạt động                                                                                                                                                                                                                                                                                                                                                            |
| :-------------------------------------------- | :-------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `MEDIA_RESPONSE_SCHEMA`                     | `dict` (JSON Schema)      | Schema Evidence-First **11 trường** bắt buộc: 3 trường trích xuất bằng chứng trước (`chu_tren_man_hinh`, `dien_bien_hinh_anh`, `chi_tiet_va_luan_diem`) → `tom_tat_ngan` (cốt lõi 3–5 câu) → 7 trường phân loại (`chu_de_chinh`, `muc_dich_chinh`, `quan_diem_noi_dung`, `doi_tuong_chinh`, `sac_thai_noi_dung`, `tu_khoa`, `luu_y_danh_gia_comment`).                                  |
| `MediaAnalysisResult`                       | `dataclass` (17 trường) | Lưu toàn bộ 11 trường ngữ cảnh + thông tin kỹ thuật (`media_type`, `source_paths`, `num_frames_used`, `has_audio`, `caption`, `transcript`).                                                                                                                                                                                                      |
| `MediaAnalyzer._resolve_video_sampling_plan(...)` | Phương thức nội bộ | Tính `(target_frames, video_side)` cho chế độ `max_frames="auto"` theo thời lượng (`≤45s`: `8`, `≤90s`: `10`, `≤180s`: `12`/`16`, `>180s`: `16`/`20`), cộng `+4` nếu video câm/không có lời thoại (trần `16` Local ở `448px`, `24` Gemini API ở `512px`), hoặc dùng đúng số khung cố định khi người dùng chỉ định. |
| `MediaAnalyzer.extract_video_frames(...)`   | Phương thức              | Bỏ 3% đầu (fade-in) & 5% cuối (outro), lấy theo kế hoạch từ `_resolve_video_sampling_plan(...)` (`video_frame_size=512px` hoặc `448px`, JPEG 80), đọc timestamp thực (`CAP_PROP_POS_MSEC`), có fallback đọc tuần tự resize ngay để chống OOM trên video VFR, lọc khung tối/trùng qua `_filter_video_frames(...)`, và đóng dấu nhãn `F1 00:02` sau khi resize. |
| `MediaAnalyzer._decode_audio_16k_mono(...)` | Phương thức              | Dùng `av` (**PyAV**) đọc luồng audio từ `.mp4` và resample sang mảng `float32` đơn kênh `16.000 Hz` trực tiếp trong RAM.                                                                                                                                                                                                                                      |
| `MediaAnalyzer.transcribe_audio(...)`       | Phương thức              | Nạp `WhisperModel("small", device="cpu", compute_type="int8")`, lọc `#hashtag`/`@mention`/URL/emoji trước khi truyền `initial_prompt`, bật `condition_on_previous_text=False`, lọc `no_speech_prob < 0.7`, xuất lời thoại kèm mốc thời gian `[MM:SS-MM:SS]`.                                                                                                  |
| `MediaAnalyzer.analyze(...)`                | Phương thức chính       | Ở video, nếu `max_frames="auto"` và transcript sau Whisper `< 30` ký tự sẽ tự mở rộng thêm `+4` khung hình (trong trần provider); ở Photo Mode (`768px`), giữ riêng ngưỡng `slideshow_two_pass_threshold=8` để bật **2-pass** (Pass 1 đọc OCR theo lô 4 ảnh, Pass 2 tổng hợp JSON 11 trường), truyền `num_ctx=16384`, `repeat_penalty=1.1`, `temperature=0.1`. |
| `unload_ollama_model() / unload_whisper_model()` | Phương thức         | Đẩy Gemma 4 E2B khỏi VRAM (`keep_alive=0`) và giải phóng Faster-Whisper khỏi RAM (`gc.collect()`) ngay sau Giai đoạn 1.                                                                                                                                                                                                                                      |

### 3.5. `src/preprocessing/text_cleaner.py` (1.164 dòng) — Giai đoạn 2: NLP & Lọc nhiễu song ngữ (`src/preprocessing/__init__.py`: 15 dòng)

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
| `CommentAnalyzer(engine_mode="hybrid" \| "classical", ...)` | - **Chế độ `hybrid` (mặc định):** Kết hợp Transformer (`PhoBERT`, `ViSoBERT`, `Twitter-RoBERTa`, `PhoBERT-Emotion`, `DistilRoBERTa-Emotion`) với `ML Meta-Ensemble v4` và `Lexicon`. Tự động bỏ qua Transformer cho ngôn ngữ thiểu số có `< min_dl_lang_count` (`5`) bình luận (dùng `ML + Lexicon` và `emo_ensemble` thay thế để tiết kiệm thời gian nạp model).<br>- **Chế độ `classical`:** Bỏ qua hoàn toàn `torch`/`transformers` (0% Deep Learning), dùng **`0.85 * ML_Ensemble + 0.15 * Lexicon`** cho Polarity và **`ML_Emotion_Ensemble`** cho Emotion; bổ sung bộ giảm nhiễu cảm xúc EN trung tính (`NEU` & `emo_conf < 0.72` không có cue mạnh → `"Other"`). |
| Trọng số **Confidence-Weighted Ensemble** (`_branch_weight` + `_ensemble_formula_info()`) | Nhân trọng số cơ sở của từng nhánh với hệ số sắc nét `clamp(0.55 + margin, 0.35, 1.35)` rồi **chuẩn hóa tổng xác suất về `1.0` trước khi chạy 4 luật hậu xử lý**:<br>- **Hybrid (`vi`):** `0.40 × PhoBERT + 0.20 × ViSoBERT + 0.25 × ML_Ensemble_VI + 0.15 × Lexicon_VI`<br>- **Hybrid (`en`):** `0.60 × Twitter-RoBERTa + 0.25 × ML_Ensemble_EN + 0.15 × Lexicon_EN`<br>- **Classical / Tail `< min_dl_lang_count`:** `0.85 × ML_Ensemble + 0.15 × Lexicon` |
| 4 luật hậu xử lý ngữ cảnh & cảm xúc (sau chuẩn hóa) | 1) **Bảo vệ thực thể & lời khen xúc động** (`_extract_protected_media_terms` giữ thực thể `>= 3` ký tự và viết hoa toàn bộ `>= 2` ký tự; tăng `POS` khi không mỉa mai/phản bác); 2) **Trêu vui có emoji cười** (`_PLAYFUL_LAUGH_PATTERN`) giảm phạt `NEG` giả (mạnh hơn trên video hài); 3) **Phản bác/mỉa mai có kiểm tra phủ định** (`_has_active_pattern(..., _DISAGREEMENT_CUE_PATTERN)`) kéo các ca mỉa mai nhận nhầm `POS` về `NEG`; 4) **Nhất quán Emotion–Polarity** (`Anger`/`Disgust`/`Fear`, `emo_conf >= 0.60`, `lex_NEG >= 0.55`). |
| `compute_polarity_score(...)` | Quy đổi xác suất cuối thành điểm liên tục `[-1.0, +1.0]` với các dải **không chồng lấn** khớp `polarity_label`: **`NEG ≤ -0.16`** (`[-1.0, -0.16]`), **`NEU ∈ [-0.14, +0.14]`**, **`POS ≥ +0.16`** (`[+0.16, +1.0]`). |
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
  - Chọn `dl_batch_size` (`64` với VRAM `≥ 6` GB; `32` với VRAM `3–6` GB / MPS / CPU `≥ 12` GB RAM; `16` với VRAM `< 3` GB hoặc CPU `< 12` GB RAM).
  - Thiết lập `whisper_device` / `whisper_compute_type` (`cuda/int8_float16` hoặc `float16` trên GPU `≥ 3` GB; `cpu/int8` khi không có GPU), `ml_train_workers` (`1` nếu RAM `< 8` GB, ngược lại `min(4, cpu-1)`), và gọi `apply_cpu_thread_settings()` để giới hạn `torch.set_num_threads()`.

---

## 4. Từ điển dữ liệu đầu vào & mô hình lưu đệm (`data/` và `models/`)

### 4.1. `data/<post_id>/metadata.json` — Giải thích đủ 13 thuộc tính

Tệp `metadata.json` do `download_tiktok_media()` (Giai đoạn 0) sinh ra để lưu toàn bộ hồ sơ siêu dữ liệu của bài đăng TikTok. Đây là nguồn cung cấp `caption`, `hashtags`, `duration`, `like_count` cho **Giai đoạn 1 (`MediaAnalyzer`)**, **Giai đoạn 2** (nhận diện chủ đề qua caption) và **Giai đoạn 5** (`report.json` & phần đầu `report.html`).

| STT | Tên thuộc tính | Kiểu | Miền giá trị & Ví dụ thực tế (`7712874877576891669`) | Ý nghĩa & Nguồn tạo |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `url` | `str` | URL TikTok hợp lệ — `"https://www.tiktok.com/@chichbong_chichchoe/video/7712874877576891669?..."` | Đường dẫn TikTok gốc người dùng truyền vào qua `--url` hoặc Notebook. |
| 2 | `resolved_url` | `str` | URL đầy đủ sau giải mã — `"https://www.tiktok.com/@chichbong_chichchoe/video/7712874877576891669?..."` | Đường dẫn đích sau khi `_resolve_short_url()` mở rộng link rút gọn (`vt.tiktok.com`). |
| 3 | `post_id` | `str` | Chuỗi số 19 chữ số — `"7712874877576891669"` | Mã định danh duy nhất của bài đăng TikTok, dùng làm tên thư mục trong cả `data/` và `outputs/`. |
| 4 | `media_type` | `str` | `"video"` \| `"images"` — `"video"` | Phân loại bài đăng video đơn hay bộ trượt ảnh (Photo Mode). |
| 5 | `media_paths` | `list[str]` | Danh sách đường dẫn — `["data\\7712874877576891669\\video.mp4"]` | Đường dẫn tới tệp `video.mp4` hoặc các tệp `images/slide_XX.jpg` đã tải về. |
| 6 | `caption` | `str` | Chuỗi mô tả — `"TikTok video #7712874877576891669"` | Nội dung mô tả bài đăng lấy từ trường `description` của `yt-dlp` (hoặc DOM ở Photo Mode). |
| 7 | `hashtags` | `list[str]` | Mảng chuỗi `#...` — `["#7712874877576891669"]` | Danh sách hashtag trích xuất từ `caption` qua `extract_hashtags()`. |
| 8 | `uploader` | `str` | Tên định danh kênh — `"chichbong_chichchoe"` | Handle (`uploader_id`) của chủ kênh đăng bài trên TikTok. |
| 9 | `title` | `str` | Chuỗi tiêu đề — `"TikTok video #7712874877576891669"` | Tiêu đề bài đăng do `yt-dlp` trích xuất. |
| 10 | `duration` | `float` \| `null` | Số dương (giây) hoặc `null` — `34.0` | Thời lượng video tính bằng giây (`null` nếu là bài đăng ảnh Photo Mode). |
| 11 | `like_count` | `int` | Số nguyên `≥ 0` — `96700` | Tổng số lượt tim (likes) của bài đăng tại thời điểm thu thập. |
| 12 | `comment_count` | `int` | Số nguyên `≥ 0` — `469` | Tổng số bình luận công khai hiển thị trên TikTok (dùng để đối chiếu tỷ lệ crawl được). |
| 13 | `metadata_path` | `str` | Đường dẫn tệp — `"data\\7712874877576891669\\metadata.json"` | Đường dẫn lưu chính tệp `metadata.json` này. |

### 4.2. `data/<post_id>/raw_comments.csv` — Dữ liệu bình luận thô đầu vào

Tệp `raw_comments.csv` do `crawl_tiktok_comments()` (Giai đoạn 0) ghi ra và `load_comments_dataframe()` đọc lại. Đây là nguồn dữ liệu thô duy nhất chứa toàn bộ bình luận trước khi lọc nhiễu.

- **Thứ tự dòng (`_sort_comment_rows_by_likes()`):** Các bình luận gốc (`is_reply == False`) được sắp xếp theo `likes` giảm dần, các bình luận trả lời (`reply`) được gom trực tiếp ngay bên dưới bình luận cha tương ứng; mọi reply mồ côi (không có bình luận cha trong tệp) được xếp ở cuối và sắp theo `likes` giảm dần.
- **Quy ước cột & tương thích ngược:** Khi crawl mới theo chuẩn **11 cột** (`_RAW_COMMENT_COLUMNS`), trên dòng reply `comment_id` để trống (`""`), ID trả lời ghi vào `reply_id`, còn `parent_comment_id` vẫn giữ nguyên. Một số bộ dữ liệu thu thập từ phiên bản trước (như `data/7712874877576891669/raw_comments.csv`) có **12 cột** (chứa `reply_to_comment_id`, `reply_to_username` thay cho `reply_id`) — `load_comments_dataframe()` tự động chuẩn hóa và **tương thích ngược** cả 3 định dạng (`11 cột` chuẩn mới, `12 cột` cũ, và `10 cột` chỉ có `reply_id`).

| STT | Tên cột | Kiểu | Miền giá trị & Ví dụ thực tế (`7712874877576891669`) | Ý nghĩa & Vai trò |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `comment` | `str` | Chuỗi bất kỳ — `"mấy con xhamter này xinh sỉu 😍"` | Nội dung nguyên văn của bình luận thu thập từ TikTok (chưa qua lọc hay chuẩn hóa). |
| 2 | `comment_id` | `str` | Chuỗi số 19 chữ số hoặc `""` — `"7713163557840306962"` | Mã định danh bình luận chính trên TikTok (`cid`), lưu dạng chuỗi tránh mất độ chính xác float (`""` trên dòng reply theo chuẩn 11 cột). |
| 3 | `is_reply` | `bool` | `True` \| `False` — `False` | Đánh dấu `True` nếu đây là bình luận trả lời dưới một bình luận khác. |
| 4 | `reply_id` | `str` | Chuỗi số 19 chữ số hoặc `""` — `"7713187942735725333"` | Mã định danh của bình luận trả lời khi `is_reply == True` (`""` nếu là bình luận chính). |
| 5 | `parent_comment_id` | `str` | Chuỗi số 19 chữ số hoặc `""` — `"7713163557840306962"` | Mã `comment_id` của bình luận cha khi `is_reply == True` (bảo toàn cấu trúc cây hội thoại). |
| 6 | `username` | `str` | Handle TikTok — `"chimsonto18cmti"` | Tên tài khoản (`unique_id`) của người viết bình luận. |
| 7 | `nickname` | `str` | Chuỗi hiển thị — `"đc mẹ cho 10 k"` | Tên hiển thị trên trang cá nhân người bình luận. |
| 8 | `likes` | `int` | Số nguyên `≥ 0` — `1603` | Số lượt thích của bình luận; là khóa sắp xếp ưu tiên từ trên xuống ở `GĐ 0`, `GĐ 5` và là tín hiệu chọn ca ưu tiên ở `GĐ 4`. |
| 9 | `reply_count` | `int` | Số nguyên `≥ 0` — `47` | Số lượng phản hồi con hiển thị dưới bình luận gốc. |
| 10 | `created_at` | `str` | `YYYY-MM-DD HH:MM:SS` — `"2026-11-28 17:14:12"` | Thời điểm đăng bình luận đã quy đổi từ Unix timestamp sang giờ địa phương. |
| 11 | `post_url` | `str` | URL bài đăng TikTok — `"https://www.tiktok.com/@chichbong_chichchoe/..."` | Đường dẫn bài đăng nơi thu thập bình luận. |

### 4.3. `data/<post_id>/media_context.json` — Hồ sơ ngữ cảnh đa phương thức (17 trường)

Tệp `media_context.json` là **cầu nối ngữ cảnh cốt lõi** do **Giai đoạn 1 (`MediaAnalyzer`)** sinh ra và lưu lại tại `data/<post_id>/media_context.json` để các lần chạy sau (tắt/bật GĐ 4, đổi `--engine classical`/`hybrid`) tái sử dụng ngay trong `< 0.01s`. Tệp gồm **6 trường kỹ thuật** + **11 trường ngữ cảnh Evidence-First** do Gemma 4 E2B / Gemini trả về:

| STT | Tên trường | Kiểu | Ví dụ thực tế (`7712874877576891669`) | Giai đoạn tiêu thụ & Ý nghĩa |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `media_type` | `str` | `"video"` (hoặc `"images"`) | **GĐ 1, GĐ 5:** Xác định nguồn ngữ cảnh là video động hay bộ ảnh. |
| 2 | `source_paths` | `list[str]` | `["data\\7712874877576891669\\video.mp4"]` | **GĐ 1, GĐ 5:** Đường dẫn các tệp media đã phân tích. |
| 3 | `num_frames_used` | `int` | `8` (video thích ứng `8–16` Local / `8–24` Gemini hoặc cố định; nhiều hơn khi 2-pass slideshow) | **GĐ 5 (`report.html`):** Số khung hình đã trích cho VLM quan sát. |
| 4 | `has_audio` | `bool` | `true` | **GĐ 1, GĐ 5:** Cho biết video có luồng âm thanh hay không. |
| 5 | `caption` | `str` | `"TikTok video #7712874877576891669"` | **GĐ 2:** Ghép vào `reference_doc` & `media_text_doc` để tính `context_relevance`. |
| 6 | `transcript` | `str` | `"[00:00-00:02] Mẹ mấy tròi đang ăn táo..."` | **GĐ 1, GĐ 2:** Lời thoại Whisper có mốc giờ; 1.500 ký tự đầu ghép vào TF-IDF ngữ cảnh để nhận diện comment bám sát lời nói. |
| 7 | `chu_de_chinh` | `str` | `"Thú cưng (Hamster ăn hoa quả)"` | **GĐ 2, GĐ 4, GĐ 5:** Chủ đề tổng quát hiển thị trên tiêu đề các Dashboard & `report.html`, và đưa vào prompt GĐ 4. |
| 8 | `muc_dich_chinh` | `str` | `"Giải trí / Hài hước"` | **GĐ 3, GĐ 4:** Nếu khớp nhóm hài/giải trí (`_HUMOR_MEDIA_MARKERS`), **Luật 2** giảm mạnh `NEG` giả cho bình luận trêu vui có `😂`; nếu thuộc chủ đề tranh cãi (`_CONTROVERSY_MARKERS`), `_compute_context_alignment()` bật cờ kiểm tra ẩn ý. |
| 9 | `quan_diem_noi_dung` | `str` | `"Thể hiện sự yêu mến, cưng chiều đối với chú hamster nhỏ..."` | **GĐ 2, GĐ 4:** Giúp GĐ 4 hiểu thái độ của tác giả video khi xét bình luận đồng tình hay phản bác. |
| 10 | `doi_tuong_chinh` | `list[str]` | `["Hamster"]` | **GĐ 2, GĐ 3:** Tạo danh sách **`protected_terms`** — bảo vệ tên thực thể khỏi tầng lọc `FILTERED_MEANINGLESS`/`NAME_ONLY`, tăng điểm `context_relevance` và kích hoạt hệ số `1.30` ở **Luật 1**. |
| 11 | `sac_thai_noi_dung` | `str` | `"Tích cực"` (hoặc `"Trung tính"` / `"Tiêu cực"` / `"Tranh luận"`) | **GĐ 4, GĐ 5:** Sắc thái chủ đạo của bản thân nội dung video. |
| 12 | `tom_tat_ngan` | `str` | `"Một chú hamster màu vàng trắng đang ngồi trên đùi chủ nhân..."` | **GĐ 2, GĐ 4, GĐ 5:** Tóm tắt 3–5 câu, là nguồn chính của `reference_doc` (GĐ 2) và khung Ngữ cảnh ở đầu `report.html`. |
| 13 | `tu_khoa` | `list[str]` | `["Hamster", "Thú cưng", "Chuột hamster ăn táo", "Cute pets", "Nuôi hamster"]` | **GĐ 2, GĐ 3:** Kết hợp cùng `doi_tuong_chinh` tạo bộ từ khóa khớp `matched_video_terms` và `protected_terms`. |
| 14 | `luu_y_danh_gia_comment` | `str` | `"Người xem chủ yếu sẽ để lại các bình luận khen ngợi độ đáng yêu..."` | **GĐ 4:** Hướng dẫn trực tiếp cho AI Đối chiếu nhận biết bình luận nào là trêu vui tự nhiên hay mỉa mai thực sự. |
| 15 | `chu_tren_man_hinh` | `list[str]` | `["F1 00:01", "F2 00:06", ...]` | **GĐ 1, GĐ 2:** Các dòng chữ OCR trên video (bằng chứng Evidence-First), ghép vào `reference_doc`. |
| 16 | `dien_bien_hinh_anh` | `list[str]` | `["F1 00:01: Một chú hamster màu vàng trắng đang ngồi trên đùi...", ...]` | **GĐ 1, GĐ 5:** Diễn biến thị giác theo từng mốc khung hình `F1..F8`. |
| 17 | `chi_tiet_va_luan_diem` | `list[str]` | `["Chú hamster đang được cho ăn táo...", "Giọng thoại trong video..."]` | **GĐ 2, GĐ 4:** Các luận điểm cụ thể trong video (tối đa 5 ý đưa vào prompt GĐ 4). |

### 4.4. `data/<post_id>/audit_cache.json` — Bộ đệm đối chiếu AI (Giai đoạn 4)

Khi chạy **Giai đoạn 4 (`--ai-audit`)**, hệ thống duy trì tệp `data/<post_id>/audit_cache.json` (JSON dictionary) để **tránh chấm lặp lại qua LLM** những bình luận đã từng được đối chiếu trong các lần chạy trước:

- **Khóa (Key):** Mã băm SHA-256 tính từ bộ **(ngữ cảnh video + ngôn ngữ + văn bản sạch bình luận)** — đảm bảo nếu ngữ cảnh video hoặc nội dung bình luận thay đổi, cache cũ tự động không khớp và AI sẽ chấm lại.
- **Giá trị (Value):** Đối tượng gồm 4 trường cốt lõi:
  ```json
  {
    "1cbc3464f22e9545...": {
      "gemma_polarity": "POS",
      "gemma_emotion": "Enjoyment",
      "gemma_is_sarcasm": false,
      "gemma_reason": "Bình luận khen ngợi chú hamster rất xinh và đáng yêu."
    }
  }
  ```
- **Kiểm soát vận hành:** Mặc định bật (`use_audit_cache=True`); truyền `--no-audit-cache` khi muốn ép AI chấm lại toàn bộ từ đầu (ví dụ sau khi đổi từ Local Gemma sang Gemini API hoặc thay prompt).

### 4.5. Kho đệm mô hình Học máy cổ điển (`models/classical_ml/{vi,en}/`)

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

## 5. Từ điển dữ liệu & Ý nghĩa kết quả đầu ra (`outputs/<run_name>/`)

Mỗi lượt chạy hoàn tất (`GĐ 5`) xuất mặc định **8 tệp tự động** (cùng tệp thứ 9 `dashboard.png` nếu truyền `--save-chart` hoặc gọi `plot_sentiment_dashboard()`) vào `outputs/<run_name>/`:

| STT | Tệp xuất ra | Nguồn tạo (`src/`) | Đại diện cho điều gì? | Dùng để làm gì & Nên mở khi nào? |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `report.html` | `report_html.py` (`generate_html_report()`) | **Báo cáo tương tác tự chứa (1 tệp offline)** gom toàn bộ KPI, biểu đồ SVG, bình luận tiêu biểu, **Comment X-Ray** từng câu và ma trận đồng thuận. | **Mở đầu tiên** bằng trình duyệt để xem insight tổng quan, soi từng câu ca khó và tải nhanh CSV đã lọc. |
| 2 | `dashboard_overview.png` | `visualization.py` (`plot_overview_dashboard()`) | **Ảnh 2×2 Tổng quan Khán giả:** phân bố POS/NEU/NEG, 7 cung bậc cảm xúc, mức độ bám sát nội dung video và từ khóa TF-IDF. | Chèn trực tiếp vào slide/báo cáo đồ án để trình bày **phản ứng của người xem** trước. |
| 3 | `dashboard_models.png` | `visualization.py` (`plot_models_dashboard()`) | **Ảnh 2×2 Kỹ thuật Mô hình:** phân bố dự đoán các tầng/so sánh AI, Benchmark offline test chuẩn, tốc độ suy luận Log scale và độ tin cậy & đồng thuận trên video. | Chèn vào phần đánh giá kỹ thuật để chứng minh **độ tin cậy, tốc độ và sự đóng góp của từng tầng mô hình**. |
| 4 | `dashboard.png` | `visualization.py` (`plot_sentiment_dashboard()`) | *(Tệp thứ 9, bật qua `--save-chart`)* **Ảnh 2×2 Gộp** tổng hợp nhanh Polarity, 7 cảm xúc, On-topic và So sánh mô hình. | Dùng khi chỉ cần 1 ảnh duy nhất tóm tắt cả khán giả lẫn mô hình. |
| 5 | `final_results.csv` | `pipeline.py` (`_build_final_results_df()`) | **Bảng kết quả sạch cuối cùng** (**21 cột lõi** hoặc **29 cột** khi bật AI Audit), chỉ gồm bình luận hợp lệ `vi`/`en`, giữ cấu trúc cha–con theo `likes`. | Mở bằng Excel / Pandas / Power BI để **thống kê kinh doanh, lọc bình luận tiêu cực/bám sát video hoặc làm nhãn chuẩn**. |
| 6 | `detailed_model_outputs.csv` | `pipeline.py` (`_build_detailed_model_outputs_df()`) | **Bảng kiểm toán kỹ thuật toàn phần** (tối đa **54 cột lõi** + **9 cột `ai_*`**): văn bản gốc → sạch → tách từ, 4 cờ NLP/ngữ cảnh, xác suất `score_*` và dự đoán của từng mô hình con. | Dùng để **debug lỗi phân loại**, giải thích vì sao `Hybrid` chọn nhãn này và đối chiếu từng phiếu bầu mô hình. |
| 7 | `filtered_noise.csv` | `pipeline.py` (`_build_filtered_noise_df()`) | **Nhật ký các bình luận bị loại** (**9 cột**) kèm lý do tiếng Việt & mã lọc 7 tầng (`FILTERED_*`). | Kiểm chứng xem bộ lọc nhiễu GĐ 2 có bỏ nhầm bình luận thực thể hay chỉ loại đúng spam/@tag/rác. |
| 8 | `model_comparison.csv` | `gemma_auditor.py` (`build_model_comparison()`) | **Bảng tổng hợp so sánh các tầng mô hình** (**13 cột lõi** hoặc **16 cột** với `*_vs_ai`): tỷ lệ dự đoán `POS`/`NEU`/`NEG`, `inference_time_sec` và chỉ số khớp AI. | Đưa vào bảng số liệu báo cáo để so sánh trực diện Classical ML, Lexicon, Deep Learning, Hybrid và AI Audit. |
| 9 | `report.json` | `pipeline.py` (`_export_outputs()`) | **Hồ sơ tổng hợp máy đọc (14 khóa gốc):** `runtime_profile`, thời gian từng giai đoạn `GĐ 0–GĐ 5`, tóm tắt lọc nhiễu, phân bố độ tin cậy, benchmark và đường dẫn tệp. | Dùng cho ứng dụng web/API, tự động hóa tái kiểm thử hoặc đối chiếu tham số cấu hình từng lần chạy. |

> **Quy ước chung của cả 4 tệp CSV:** Tiêu đề **1 dòng duy nhất** theo chuẩn `snake_case`, giá trị số/boolean thuần túy (không chứa ký tự `"%"` hay `"—"`), đồng bộ thứ tự `stt` **1–1** giữa `final_results.csv`, `detailed_model_outputs.csv` và bảng **Comment X-Ray** trong `report.html` (bình luận gốc xếp theo `likes` giảm dần, trả lời gom trực tiếp ngay dưới bình luận cha; reply mồ côi xếp cuối theo `likes` giảm dần).

---

### 5.1. `final_results.csv` — Bảng kết quả sạch (21 cột lõi + 8 cột `ai_*`)

Tệp `final_results.csv` chỉ chứa các **bình luận sạch hợp lệ thuộc Tiếng Việt (`vi`) hoặc Tiếng Anh (`en`)**. Nếu tắt Giai đoạn 4 (`run_ai_audit=False`), 8 cột `ai_*` được tự động ẩn đi (chỉ còn 21 cột).

| STT | Tên cột (`snake_case`) | Kiểu | Miền giá trị & Ví dụ thật (`7712874877576891669` / `7697221865542241557`) | Nguồn tạo | Ý nghĩa & Cách đọc hiểu |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `stt` | `int` | `1..N` — `1` | `pipeline.py` | Thứ tự đồng bộ **1–1** với `detailed_model_outputs.csv` và **Comment X-Ray** trong `report.html`. |
| 2 | `comment_type` | `str` | `"Bình luận chính"` \| `"Trả lời"` — `"Bình luận chính"` | `raw_comments.csv` | Phân biệt bình luận gốc ngoài bài đăng với phản hồi nằm trong nhánh reply. |
| 3 | `comment_id` | `str` | Chuỗi 19 chữ số hoặc `""` — `"7713163557840306962"` | `raw_comments.csv` | ID của bình luận chính (để trống `""` trên dòng `"Trả lời"` để không nhầm với reply). |
| 4 | `reply_id` | `str` | Chuỗi 19 chữ số hoặc `""` — `"7713187942735725333"` | `raw_comments.csv` | ID của câu trả lời khi `comment_type == "Trả lời"` (`""` ở bình luận chính). |
| 5 | `parent_comment_id` | `str` | Chuỗi 19 chữ số hoặc `""` — `"7713163557840306962"` | `raw_comments.csv` | ID bình luận cha giúp nhóm mọi phản hồi thuộc cùng 1 luồng thảo luận. |
| 6 | `username` | `str` | Handle TikTok — `"chimsonto18cmti"` | `raw_comments.csv` | Tên tài khoản người viết bình luận. |
| 7 | `likes` | `int` | `≥ 0` — `1603` | `raw_comments.csv` | Lượt thích bình luận; bình luận càng nhiều tim càng phản ánh quan điểm được đám đông đồng tình. |
| 8 | `reply_count` | `int` | `≥ 0` — `47` | `raw_comments.csv` | Số lượng phản hồi dưới bình luận gốc (thước đo mức độ kích thích tranh luận). |
| 9 | `language` | `str` | `"vi"` \| `"en"` — `"vi"` | GĐ 2 (`detect_language()`) | Ngôn ngữ đích đã dùng để định tuyến sang nhánh mô hình Việt hoặc Anh. |
| 10 | `created_at` | `str` | `YYYY-MM-DD HH:MM:SS` — `"2026-11-28 17:14:12"` | `raw_comments.csv` | Thời điểm đăng bình luận để phân tích diễn biến phản ứng theo thời gian. |
| 11 | `comment` | `str` | Chuỗi nguyên văn — `"mấy con xhamter này xinh sỉu 😍"` | `raw_comments.csv` | Nguyên văn bình luận gốc chưa bị chỉnh sửa để người đọc đối chiếu trực tiếp. |
| 12 | `polarity` | `str` | `"POS"` \| `"NEU"` \| `"NEG"` — `"POS"` | **Ensemble GĐ 3** | Nhãn cực tính tổng quát cuối cùng của hệ thống. |
| 13 | `polarity_vi` | `str` | `"Tích cực"` \| `"Trung tính"` \| `"Tiêu cực"` — `"Tích cực"` | `LABEL_VI_MAP` | Tên tiếng Việt tương ứng của `polarity` để đưa thẳng vào báo cáo. |
| 14 | `polarity_score` | `float` | `[-1.0, +1.0]` chia 3 dải tách biệt — `0.9354` | `compute_polarity_score()` | **Cường độ thái độ liên tục:** `[-1.0, -0.16]` (Tiêu cực), `[-0.14, +0.14]` (Trung tính), `[+0.16, +1.0]` (Tích cực). Càng xa `0` thái độ càng rõ và dứt khoát. |
| 15 | `polarity_confidence_pct` | `float` | `0.00..100.00` — `93.91` | **Ensemble GĐ 3** | Độ tự tin của nhãn `polarity` (bằng $P_{\text{final}}(\text{polarity}) \times 100$). `< 65.0` nghĩa là các mô hình còn lưỡng lự và bật `needs_review`. |
| 16 | `emotion` | `str` | `Enjoyment`, `Other`, `Disgust`, `Sadness`, `Fear`, `Surprise`, `Anger` — `"Enjoyment"` | **DL/ML Emotion** + cues | Sắc thái tâm lý chi tiết theo chuẩn 7 lớp UIT-VSMEC. |
| 17 | `emotion_vi` | `str` | `"Vui vẻ / Hài lòng"`, `"Trung tính / Khác"`, `"Chán ghét / Khó chịu"`, `"Buồn bã"`, `"Lo lắng / Sợ hãi"`, `"Ngạc nhiên"`, `"Tức giận"` | `EMOTION_VI_MAP` | Tên tiếng Việt thống nhất của 7 cung bậc cảm xúc. |
| 18 | `emotion_confidence_pct` | `float` | `0.00..100.00` — `99.49` | **DL/ML Emotion** + cues | Độ tự tin của nhãn cảm xúc 7 lớp sau khi qua `_apply_emotion_cues()`. |
| 19 | `is_on_topic` | `bool` | `True` \| `False` — `False` | GĐ 2 (`text_cleaner.py`) | `True` nếu nhắc trực tiếp thực thể video hoặc có `context_relevance >= 0.12`. Cho biết bình luận nói về **chính nội dung video** hay chỉ bình luận ngoài lề. |
| 20 | `context_relevance` | `float` | `[0.0, 1.0]` — `0.0719` | GĐ 2 (`text_cleaner.py`) | Mức độ bám sát nội dung video (TF-IDF Cosine + thưởng khớp thực thể). Giá trị càng gần `1.0` càng liên quan chặt tới chủ đề/lời thoại video. |
| 21 | `needs_review` | `bool` | `True` \| `False` — `False` | GĐ 3 (`needs_audit`) | `True` là **cảnh báo kiểm tra lại**: câu thuộc diện mô hình con bất đồng, tự tin `< 65%`, nghi mỉa mai hoặc ngữ cảnh nhạy cảm. |
| *22* | `ai_polarity` | `str` | `"POS"` \| `"NEU"` \| `"NEG"` — `"NEG"` *(ca `stt=3` của `7697221865542241557`)* | **AI Audit GĐ 4** | Nhãn sắc thái độc lập do LLM GĐ 4 chấm *(ẩn khi tắt Audit)*. |
| *23* | `ai_polarity_vi` | `str` | `"Tích cực"` \| `"Trung tính"` \| `"Tiêu cực"` — `"Tiêu cực"` | **AI Audit GĐ 4** | Nhãn tiếng Việt của AI GĐ 4 *(ẩn khi tắt Audit)*. |
| *24* | `ai_emotion` | `str` | 1 trong 7 nhãn cảm xúc — `"Disgust"` | **AI Audit GĐ 4** | Cảm xúc do AI GĐ 4 đánh giá kèm ngữ cảnh video *(ẩn khi tắt Audit)*. |
| *25* | `ai_emotion_vi` | `str` | Tên tiếng Việt 7 cảm xúc — `"Chán ghét / Khó chịu"` | **AI Audit GĐ 4** | Tên tiếng Việt cảm xúc của AI GĐ 4 *(ẩn khi tắt Audit)*. |
| *26* | `ai_is_sarcasm` | `bool` | `True` \| `False` — `False` | **AI Audit GĐ 4** | Cho biết AI có phát hiện nói mỉa/trào phúng ẩn ý hay không *(ẩn khi tắt Audit)*. |
| *27* | `ai_agrees_polarity` | `bool` | `True` \| `False` — `False` | **AI Audit GĐ 4** | `True` nếu `ai_polarity == polarity` (đo độ đồng thuận thực tế giữa Hệ thống và AI) *(ẩn khi tắt Audit)*. |
| *28* | `ai_agrees_emotion` | `bool` | `True` \| `False` — `True` | **AI Audit GĐ 4** | `True` nếu `ai_emotion == emotion` *(ẩn khi tắt Audit)*. |
| *29* | `ai_reason` | `str` | 1 câu giải thích tiếng Việt — `"Chê bai chất lượng video kém."` | **AI Audit GĐ 4** | Lý giải ngắn gọn dựa trên ngữ cảnh video vì sao AI chọn nhãn đó *(ẩn khi tắt Audit)*. |

> **Hướng dẫn đọc nhanh `final_results.csv`:**
> - **Lọc người dùng chất lượng:** Lọc `is_on_topic == True` để xem phản hồi thực sự nói về nội dung/sản phẩm trong video; lọc `needs_review == True` để rà nhanh những câu dễ gây hiểu nhầm (ví dụ ở `stt=2` của `7712874877576891669`, `polarity_score = +0.16` sát biên `0.16` kèm `polarity_confidence_pct = 38.15` cho thấy câu trêu đùa rất sát ranh giới).
> - **Không cần tự đối chiếu khi tắt Audit:** Khi `GĐ 4` tắt, chỉ cần nhìn `polarity_confidence_pct` và `needs_review` là đủ nhận diện ngay ca chắc chắn (`>= 80%`) vs ca cần người kiểm tra (`< 65%`).

#### Chi tiết công thức tính các cột chính trong `final_results.csv`

1. **Cách tính `polarity` / `polarity_vi` và `polarity_confidence_pct`:**
   - **Bước 1 — Tổ hợp Confidence-Weighted Ensemble (`_branch_weight`) & chuẩn hóa tiền hậu xử lý:**
     Mỗi nhánh mô hình `b` được nhân trọng số hiệu dụng (với biên `m_b = p_(1) - p_(2)`) cho từng lớp `c ∈ {POS, NEG, NEU}`:

```math
w_b = w_{b,0} \cdot \text{clamp}(0.55 + m_b,\; 0.35,\; 1.35)
```
     - **Chế độ `hybrid` — Nhánh Tiếng Việt (`vi`, đủ ngưỡng DL):** trọng số cơ sở `(0.40 PhoBERT, 0.20 ViSoBERT, 0.25 ML_Ensemble_VI, 0.15 Lexicon_VI)`.
     - **Chế độ `hybrid` — Nhánh Tiếng Anh (`en`, đủ ngưỡng DL):** trọng số cơ sở `(0.60 Twitter-RoBERTa, 0.25 ML_Ensemble_EN, 0.15 Lexicon_EN)`.
     - **Chế độ `classical` (hoặc nhánh thiểu số `< min_dl_lang_count`):** trọng số cơ sở `(0.85 ML_Ensemble, 0.15 Lexicon)`.
     - Sau khi cộng theo $w_b$, phân phối `hybrid_probs` **được chuẩn hóa về tổng `1.0` trước khi chạy Bước 2** (4 luật hậu xử lý) để mọi hệ số cộng/nhân tác động đồng đều giữa các nhánh.
   - **Bước 2 — 4 luật hậu xử lý ngữ cảnh & cảm xúc (theo thứ tự):**
     1. **Bảo vệ thực thể video & lời khen xúc động:** Nếu khớp `_EMPATHY_OR_PRAISE_PATTERN` và không có phản bác/xúc phạm nặng/mỉa mai → nhân `POS` với `1.30` (nếu trúng thực thể từ `_extract_protected_media_terms`, giữ từ `≥ 3` ký tự và từ viết hoa toàn bộ `≥ 2` ký tự) hoặc `1.25`, cộng `+0.10` vào `POS`, nhân `NEG` với `0.65`.
     2. **Giảm phạt `NEG` giả cho bình luận trêu vui:** Nếu có emoji/cụm cười (`_PLAYFUL_LAUGH_PATTERN`) và không mỉa mai/phản bác/xúc phạm → giảm `NEG` (`×0.70`, `POS×1.15 + 0.04` trên video hài; `×0.80`, `POS×1.10 + 0.03` nếu `NEG < 0.72` ở video thường).
     3. **Nắn ca phản bác/mỉa mai có kiểm tra phủ định:** Nếu `_has_active_pattern(cleaned_text, _DISAGREEMENT_CUE_PATTERN)` kích hoạt và `POS > NEG` → nhân `POS × 0.60`, `NEG × 1.25 + 0.12`.
     4. **Nhất quán `Emotion–Polarity`:** Nếu không phải lời khen xúc động, `emotion_label` thuộc `{Anger, Disgust, Fear}` với `emotion_confidence >= 0.60` và $P_{\text{Lexicon}}(\text{NEG}) \ge 0.55$ → nhân `NEG × 1.25 + 0.08`, nhân `POS × 0.70`.
   - **Bước 3 — Chuẩn hóa tổng xác suất về `1.0` và chọn nhãn cuối:**

```math
P_{\text{final}}(c) = \text{round}\left(\frac{P_{\text{raw}}(c)}{P_{\text{raw}}(\text{POS}) + P_{\text{raw}}(\text{NEG}) + P_{\text{raw}}(\text{NEU})},\; 4\right)
```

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

```math
P_{\text{emo}}(e) = \text{round}\left(\frac{P_{\text{boosted}}(e)}{\sum_{k \in \text{7 nhãn}} P_{\text{boosted}}(k)},\; 4\right)
```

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

Tệp `detailed_model_outputs.csv` dùng **tiêu đề 1 dòng `snake_case`** (`_DETAILED_CORE_COLUMNS`, tối đa **54 cột lõi** khi bật `--full-models` trên tập song ngữ, +9 cột `_DETAILED_AI_COLUMNS` khi bật AI Audit), đồng bộ `stt` 1–1 với `final_results.csv`. Ở chế độ mặc định (`full_models=False` trên `7712874877576891669` thuần `hybrid`), tệp gọn còn **41 cột** do tự động ẩn các cột mở rộng không chạy (`pred_nb`, `pred_cnb`, `pred_rbf_svm`, `pred_rf`, `pred_tree`, `pred_emo_*`, `emotion_ml_label`, và `pred_roberta` khi nhánh `en` có `< 5` câu).

#### Bảng chi tiết các cột (theo đúng thứ tự cột trong `_DETAILED_CORE_COLUMNS` & `_DETAILED_AI_COLUMNS`)

| STT | Tên cột (`snake_case`) | Kiểu | Miền giá trị & Ví dụ thật (`7712874877576891669`, `stt=2`) | Giai đoạn | Định nghĩa, Nguồn tạo & Ý nghĩa phân tích |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `stt` | `int` | `1..N` — `2` | GĐ 5 | Khớp 1–1 với `final_results.csv` & **Comment X-Ray**. |
| 2 | `comment_type` | `str` | `"Bình luận chính"` \| `"Trả lời"` — `"Trả lời"` | GĐ 0 | Phân loại bình luận gốc hay phản hồi. |
| 3–5 | `comment_id`, `reply_id`, `parent_comment_id` | `str` | Chuỗi 19 chữ số / `""` — `""`, `"7713187942735725333"`, `"7713163557840306962"` | GĐ 0 | Bộ khóa định danh cây hội thoại TikTok. |
| 6–7 | `username`, `nickname` | `str` | Chuỗi — `"sang18nd"`, `"Nguyễn Trường Sang"` | GĐ 0 | Handle và tên hiển thị trên TikTok. |
| 8–9 | `likes`, `reply_count` | `int` | `≥ 0` — `160`, `0` | GĐ 0 | Số lượt tim và phản hồi con. |
| 10 | `language` | `str` | `"vi"` \| `"en"` — `"vi"` | GĐ 2 | Mã ngôn ngữ đã nhận diện. |
| 11 | `created_at` | `str` | `YYYY-MM-DD HH:MM:SS` — `"2026-11-28 18:49:00"` | GĐ 0 | Thời điểm đăng bình luận. |
| 12 | `comment` | `str` | Nguyên văn — `"bro có thể đã quá ám ảnh về cái đó à😂"` | GĐ 0 | Chuỗi thô ban đầu từ TikTok. |
| 13 | `cleaned_text` | `str` | Chuỗi sạch — `"bro có thể đã quá ám ảnh về cái đó à😂"` | GĐ 2 | Sau đổi 23 mã emoji TikTok, xóa URL, rút gọn lặp chữ, đổi teencode VI và bỏ `@mention`; đầu vào của `ViSoBERT` & `Twitter-RoBERTa`. |
| 14 | `segmented_text` | `str` | Token nối `_` — `"bro có_thể đã quá ám_ảnh về cái đó à 😂"` | GĐ 2 | Đầu vào của `PhoBERT`, `PhoBERT-Emotion` và trích Word TF-IDF trong Classical ML `vi`. |
| 15 | `is_duplicate` | `bool` | `True` \| `False` — `False` | GĐ 2 | `True` nếu `cleaned_text.lower()` đã gặp trước đó; khi `deduplicate_stats=True`, vẫn giữ dòng trong CSV nhưng loại khỏi mẫu đếm `%` ở tổng kết. |
| 16 | `has_sarcasm_signal` | `bool` | `True` \| `False` — `False` | GĐ 2 | Cờ phát hiện sớm dấu hiệu mỉa mai bề mặt (`emoji cười + từ tiêu cực` hoặc `cụm ngoặc kép + emoji cười`), tự động bật `needs_review`. |
| 17 | `needs_review` | `bool` | `True` \| `False` — `True` | GĐ 3 | Cờ ca khó/bất đồng cần rà soát lại (tương ứng `needs_audit`). |
| 18 | `is_on_topic` | `bool` | `True` \| `False` — `False` | GĐ 2 | Cờ bình luận nói đúng nội dung/thực thể video. |
| 19 | `context_relevance` | `float` | `[0.0, 1.0]` — `0.0867` | GĐ 2 | Độ bám sát ngữ cảnh video (TF-IDF Cosine + thưởng khớp thực thể). |
| 20 | `matched_video_terms` | `str` | Danh sách phân cách `, ` hoặc `""` — `""` | GĐ 2 | Các thực thể/từ khóa rút từ `media_context.json` xuất hiện trực tiếp trong bình luận. |
| 21 | `context_alignment` | `str` | 1 trong 9 nhánh diễn giải — `"Ít liên quan / Bình luận ngoài lề"` | GĐ 3 | Kết hợp `is_on_topic` + `polarity` + từ khóa đồng tình/phản bác để diễn giải thái độ người xem đối với video. |
| 22–25 | `polarity`, `polarity_vi`, `polarity_score`, `polarity_confidence_pct` | `str/float` | `"POS"`, `"Tích cực"`, `0.16`, `38.15` | GĐ 3 | Kết quả sắc thái hợp nhất cuối cùng của hệ thống. |
| 26–28 | `score_pos`, `score_neg`, `score_neu` | `float` | `[0.0, 1.0]` (tổng `= 1.0`) — `0.3815`, `0.2909`, `0.3276` | GĐ 3 | **Phân bố xác suất 3 lớp cuối cùng $P_{\text{final}}$** sau 4 luật hậu xử lý; giúp biết mô hình nghiêng sát biên hay áp đảo. |
| 29–31 | `emotion`, `emotion_vi`, `emotion_confidence_pct` | `str/float` | `"Sadness"`, `"Buồn bã"`, `88.64` | GĐ 3 | Nhãn và độ tự tin 7 cung bậc cảm xúc. |
| *32–33* | `pred_nb`, `pred_cnb` | `str` | `"POS"` \| `"NEU"` \| `"NEG"` | GĐ 3A | *(Ẩn khi `full_models=False`)* Phiếu bầu của **Multinomial NB** và **Complement NB**. |
| 34–38 | `pred_lr`, `pred_ridge`, `pred_sgd`, `pred_svm`, `pred_nbsvm` | `str` | `"POS"` \| `"NEU"` \| `"NEG"` — tất cả `"NEG"` ở `stt=2` | GĐ 3A | Phiếu bầu của **5 mô hình lõi Core Top-5** (Logistic Regression, Ridge, SGD, LinearSVC, NBSVM). |
| *39–41* | `pred_rbf_svm`, `pred_rf`, `pred_tree` | `str` | `"POS"` \| `"NEU"` \| `"NEG"` | GĐ 3A | *(Ẩn khi `full_models=False`)* Phiếu bầu của **RBF-SVM**, **Random Forest**, **HistGradientBoosting** trên `SharedSVD(96) + 15 Social`. |
| 42 | `pred_ml_ensemble` | `str` | `"POS"` \| `"NEU"` \| `"NEG"` — `"NEG"` | GĐ 3A | Nhãn tổng hợp của **Classical ML Meta-Ensemble v4** (`oof_stacking_lr`), đóng góp `0.25` trọng số nền ở `hybrid`. |
| 43 | `pred_lexicon` | `str` | `"POS"` \| `"NEU"` \| `"NEG"` — `"NEU"` | GĐ 3A | Nhãn của **BilingualLexiconScorer** (đóng góp `0.15` trọng số nền). |
| 44–47 | `dl_primary_model`, `pred_phobert`, `pred_visobert`, `pred_roberta` | `str` | `"PhoBERT"`, `"NEU"`, `"POS"` *(ẩn `pred_roberta` nếu không chạy DL EN)* | GĐ 3B | Tên DL chính (`PhoBERT` / `Twitter-RoBERTa`) và phiếu bầu từng Transformer *(ẩn khi `--engine classical`)*. |
| *48–54* | `emotion_ml_label`, `pred_emo_cnb` .. `pred_emo_sgd` | `str` | 1 trong 7 cảm xúc | GĐ 3A | *(Chỉ xuất ở `--engine classical`, `--full-models` hoặc khi ngôn ngữ `< 5` câu)* Phiếu bầu 7 cảm xúc từ nhánh ML cổ điển. |
| *55–63* | `ai_audited`, `ai_polarity`, `ai_polarity_vi`, `ai_emotion`, `ai_emotion_vi`, `ai_is_sarcasm`, `ai_agrees_polarity`, `ai_agrees_emotion`, `ai_reason` | `bool/str` | `ai_audited`: `True`/`False`; các cột còn lại tương tự `final_results.csv` | GĐ 4 | *(Ẩn nếu tắt Audit)* Toàn bộ kết quả chấm độc lập của AI GĐ 4 (dùng `ai_audited` để phân biệt câu được chọn chấm khi `audit_scope="uncertain"`). |

#### Chi tiết công thức tính từng nhóm cột trong `detailed_model_outputs.csv`

1. **Nhóm Tiền xử lý & Cờ phát hiện (`cleaned_text`, `has_sarcasm_signal`, `needs_audit`):**
   - **Quy trình tạo `cleaned_text` (`clean_comment_text()` + `process_one()`):**
     1. `normalize_tiktok_emojis()`: thay 23 mã chữ dạng `[Cười chảy nước mắt]` → `😂`, `[Khóc]` → `😭`...
     2. Xóa URL (`https://...`, `www....`, `vt.tiktok.com/...`).
     3. Rút gọn ký tự lặp liên tiếp `≥ 4` lần về 2 ký tự (regex `(.)\1{3,}` → `\1\1`, ví dụ `"đỉnhhhhh"` → `"đỉnhhh"` — giữ nét biểu cảm nhưng tránh vỡ từ điển).
     4. Nếu `language == "vi"`: thay thế 38 từ teencode an toàn trong `TEENCODE_MAP` (`ko/k/hk/khum → không`, `dc/đc → được`, `mn → mọi người`, ...; giữ nguyên `"bt"`, `"v"`, `"t"` để tránh thay nhầm từ đa nghĩa).
     5. Cuối cùng ở `process_one()`, xóa `@mention` và gom khoảng trắng thành chuỗi `analysis_clean` (dùng để tạo `cleaned_text`, `segmented_text`, `is_duplicate`, và đối chiếu ngữ cảnh).
   - **Công thức `has_sarcasm_signal`:**

```math
\text{has\_sarcasm\_signal} = (\text{has\_laugh} \land \text{has\_neg\_word}) \lor (\text{has\_quote} \land \text{has\_laugh})
```

     Trong đó `has_laugh` khớp `[😂🤣😆🤡]|:\)\)+|=+\)+`; `has_neg_word` kiểm 32 từ khóa tiêu cực/cà khịa (`ghét`, `vô duyên`, `cảm lạnh`, `cringe`, `mid`...); `has_quote` khớp cụm từ dài `≥ 4` ký tự đặt trong `"..."` hoặc `“...”`.
   - **Công thức `needs_audit` (4 điều kiện OR):**

```math
\text{needs\_audit} = (\text{pred\_visobert} \ne \text{rỗng} \land \text{pred\_phobert} \ne \text{pred\_visobert}) \lor (\text{polarity\_confidence} < 0.65) \lor \text{has\_sarcasm\_signal} \lor \text{extra\_needs\_audit}
```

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

```math
\text{cos\_sim}_i = \max\Big(\cos(d_i, \text{reference\_doc}),\; \cos(d_i, \text{media\_text\_doc})\Big)
```

     - Cộng điểm thưởng khớp thực thể/từ khóa video:

```math
\text{term\_bonus}_i = \min\Big(0.60,\; 0.25 \times \lvert \text{matched\_video\_terms}_i \rvert\Big)
```

     - Tính điểm liên quan cuối cùng trong `[0.0, 1.0]`:

```math
\text{context\_relevance}_i = \text{round}\Big(\text{clip}(1.8 \times \text{cos\_sim}_i + \text{term\_bonus}_i,\; 0.0,\; 1.0),\; 4\Big)
```

     - Gắn cờ chủ đề:

```math
\text{is\_on\_topic}_i = (\lvert \text{matched\_video\_terms}_i \rvert > 0) \lor (\text{context\_relevance}_i \ge 0.12)
```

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

```math
\text{nudge} = \begin{cases} -0.06 \cdot \text{emo\_conf} & \text{nếu } \text{emotion\_label} \in \{\text{Anger}, \text{Disgust}\} \land \text{emo\_conf} \ge 0.55 \\ -0.03 \cdot \text{emo\_conf} & \text{nếu } \text{emotion\_label} \in \{\text{Sadness}, \text{Fear}\} \land \text{emo\_conf} \ge 0.60 \\ +0.05 \cdot \text{emo\_conf} & \text{nếu } \text{emotion\_label} = \text{Enjoyment} \land \text{emo\_conf} \ge 0.55 \\ 0.0 & \text{trường hợp còn lại} \end{cases}
```

   - **Bước 2 — Tính giá trị thô & khóa dải không chồng lấn khớp tuyệt đối với `polarity_label`:**

```math
\text{raw} = (\text{score\_POS} - \text{score\_NEG}) \cdot (0.65 + 0.35 \cdot \text{margin}) + \text{nudge}
```

```math
\text{polarity\_score} = \text{round}\!\left(\begin{cases} \text{clip}(\min(\text{raw},\; -0.16),\; -1.0,\; -0.16) & \text{nếu } \text{polarity\_label} = \text{NEG} \\ \text{clip}(\max(\text{raw},\; +0.16),\; +0.16,\; +1.0) & \text{nếu } \text{polarity\_label} = \text{POS} \\ \text{clip}(\text{raw} \cdot (1.0 - 0.6 \cdot \text{score\_NEU}),\; -0.14,\; +0.14) & \text{nếu } \text{polarity\_label} = \text{NEU} \end{cases},\; 4\right)
```

   *(Đảm bảo 3 dải điểm tách biệt hoàn toàn: `NEG <= -0.16`, `NEU in [-0.14, +0.14]`, và `POS >= +0.16`.)*

4. **Cách tính của các mô hình đơn lẻ (`pred_nb` .. `pred_emo_sgd`):**
   - **10 mô hình Polarity & 6 mô hình Emotion Classical ML v4:**
     - Dùng bộ trích xuất **Word TF-IDF (`1–3`)** + **Char-WB TF-IDF (`3–5`)** + **15 Social/Lexicon Features** (`_SocialLexiconFeatureTransformer`). Ba mô hình mở rộng (`tfidf_rbf_svm`, `tfidf_rf`, `tfidf_tree`) dùng chung **1 bộ `_SharedSVDSocialTransformer(n_components=96, dtype=np.float32)`** nén khối TF-IDF và giữ nguyên **15 Social Features nguyên bản** (tổng `111` chiều).
     - 10 mô hình Polarity được chọn siêu tham số qua validation split (`MultinomialNB`, `ComplementNB(norm=False)`, `LogisticRegression`, `RidgeClassifier` + `CalibratedClassifierCV(method="sigmoid")`, `SGDClassifier`, `LinearSVC` + Platt sigmoid, `_NBSVMClassifier`, `Subsampled Calibrated RBF-SVM`, `_SmallBatchSafeRF`, `HistGradientBoosting`) và kết hợp thành **Smart OOF Meta-Ensemble** (`oof_stacking_lr` trên Top-5 tuyến tính/SVM). 6 mô hình Emotion (`ComplementNB`, `LogisticRegression`, `RidgeClassifier`, `LinearSVC`, `NBSVM`, `SGDClassifier`) được tổ hợp qua `_fit_oof_ensemble()` thành **Emotion OOF Meta-Ensemble** (`emotion_ml_label`: `top4_weighted_soft_vote` trên `vi`, `oof_stacking_lr` trên `en`).
   - **Mô hình `BilingualLexiconScorer` (`pred_lexicon`):**
     - Quét từng token trong từ điển `_VI_*_LEXICON` (50 dương / 68 âm) hoặc `_EN_*_LEXICON` (47 dương / 40 âm, kèm chuẩn hóa kéo dài chữ cái như `peakkkk → peakk / peak`).
     - Nhân hệ số cường độ trong cửa sổ `±2` từ lân cận: từ tăng mạnh (`quá`, `rất`, `freaking`...) nhân `1.35`; từ giảm nhẹ (`hơi`, `slightly`...) nhân `0.70`.
     - Kiểm tra từ phủ định trong cửa sổ `2` từ đứng trước (bỏ qua đảo dấu từ âm nếu câu Việt có cụm leo thang `"chứ không"`, `"chứ ko"`, `"không chỉ"`, `"hơn cả"`):
       + Với `vi`: từ dương bị phủ định → $S_{\text{neg}} \leftarrow S_{\text{neg}} + 0.9 \cdot w$; từ âm bị phủ định → $S_{\text{pos}} \leftarrow S_{\text{pos}} + 0.4 \cdot w$.
       + Với `en`: từ dương bị phủ định (hoặc `"love"` khi có `"no more"`) → $S_{\text{neg}} \leftarrow S_{\text{neg}} + 0.85 \cdot w$; từ âm bị phủ định → $S_{\text{pos}} \leftarrow S_{\text{pos}} + 0.45 \cdot w$.
     - Quy đổi thành phân bố xác suất `{POS, NEG, NEU}` rồi lấy `argmax`:
       + Nếu $S_{\text{pos}} + S_{\text{neg}} < 0.15$: trả mặc định `{"POS": 0.15, "NEG": 0.15, "NEU": 0.70}`.
       + Ngược lại:

```math
r_{\text{POS}} = e^{\min(6.0,\; 1.15 \cdot \text{pos\_sum})},\quad r_{\text{NEG}} = e^{\min(6.0,\; 1.15 \cdot \text{neg\_sum})},\quad r_{\text{NEU}} = e^{\max(0.0,\; 1.2 - 0.35\lvert\text{pos\_sum}-\text{neg\_sum}\rvert)}
```

```math
P_{\text{lex}}(c) = \text{round}\left(\frac{r_c}{r_{\text{POS}} + r_{\text{NEG}} + r_{\text{NEU}}},\; 4\right)
```

   - **Các mô hình Deep Learning Polarity (`pred_phobert`, `pred_visobert`, `pred_roberta`):**
     - Chạy qua `_HFSequenceClassifier` tự thích ứng theo `RuntimeProfile` (CUDA FP16 + sequential offload / MPS / CPU + tùy chọn INT8, `max_length=256`, khử trùng lặp & sắp theo độ dài giảm dần, `torch.inference_mode()`), tính `Softmax(logits)` rồi chọn `argmax`:
     - `pred_phobert`: `wonrax/phobert-base-vietnamese-sentiment` (input `segmented_text`), chỉ suy luận khi `language == "vi"` và `len(vi) >= min_dl_lang_count`.
     - `pred_visobert`: `5CD-AI/Vietnamese-Sentiment-visobert` (input `cleaned_text`), chỉ suy luận khi `language == "vi"` và `len(vi) >= min_dl_lang_count`.
     - `pred_roberta`: `cardiffnlp/twitter-roberta-base-sentiment-latest` (input `cleaned_text`), chỉ suy luận khi `language == "en"` và `len(en) >= min_dl_lang_count`.

---

### 5.3. `filtered_noise.csv` — Bình luận nhiễu bị lọc bỏ (9 cột, tiêu đề 1 dòng `snake_case`)

Tệp này tách riêng toàn bộ bình luận không đưa vào phân tích cảm xúc (sắp theo `likes` giảm dần) để người dùng kiểm chứng lý do lọc và đảm bảo không bỏ sót phản hồi quan trọng:

| STT | Tên cột (`snake_case`) | Kiểu | Miền giá trị & Ví dụ thật (`7712874877576891669`) | Ý nghĩa & Nguồn tạo |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `stt` | `int` | `1..M` — `1` | Thứ tự xếp theo `likes` giảm dần trong tập nhiễu (`51` dòng ở `7712874877576891669`). |
| 2 | `comment` | `str` | Chuỗi nguyên văn — `"@joustluv〆 @nhã vy ???"` | Nguyên văn bình luận bị loại khỏi mẫu phân tích. |
| 3 | `filter_reason_vi` | `str` | Giải thích tiếng Việt — `"Chỉ gắn thẻ (@tag) bạn bè"` | Lý do thân thiện ánh xạ từ `FILTER_REASON_VI_MAP` (GĐ 2). |
| 4 | `filter_reason` | `str` | 1 trong 7 mã `FILTERED_*` — `"FILTERED_TAG_FRIEND"` | Mã chuẩn kỹ thuật sinh bởi `_detect_filter_reason()`. |
| 5 | `language` | `str` | `"vi"` \| `"en"` \| `"other"` — `"en"` | Ngôn ngữ nhận diện trước khi lọc (lưu ý: `@tag` thuần ASCII chưa có dấu Việt tạm nhận `"en"` rồi bị loại bởi tầng `TAG_FRIEND`). |
| 6 | `likes` | `int` | `≥ 0` — `3` | Số lượt thích của bình luận bị lọc (giúp rà các bình luận nhiễu có tương tác cao nếu có). |
| 7 | `username` | `str` | Handle TikTok — `"hwngz_2403"` | Tài khoản người viết. |
| 8 | `nickname` | `str` | Chuỗi hiển thị — `"Nước F Trái K"` | Tên hiển thị người viết. |
| 9 | `comment_id` | `str` | Chuỗi 19 chữ số — `"7713166801065657108"` | Mã định danh bình luận gốc trên TikTok. |

**Thứ tự ưu tiên kiểm tra 7 tầng lọc trong `_detect_filter_reason()`** *(kèm cơ chế bảo vệ thực thể video `protected_terms` lấy từ `doi_tuong_chinh` & `tu_khoa` của `media_context.json`)*:

1. `FILTERED_EMPTY`: Chuỗi gốc rỗng hoặc chỉ toàn khoảng trắng.
2. `FILTERED_URL_OR_SYMBOL`: Sau khi xóa URL & `#hashtag`, phần còn lại rỗng, chỉ có chữ số/dấu câu/emoji (`_PURE_PUNCT_OR_EMOJI_PATTERN`), hoặc `cleaned_text` không chứa chữ cái nào.
3. `FILTERED_TAG_FRIEND`: Bình luận có `@mention` mà sau khi bỏ `@...` và từ gọi bạn bè (`_FRIEND_CALL_WORDS`: `ơi, nè, xem, bro, look...`) không còn từ chữ cái nào; hoặc bắt đầu bằng `@` và phần còn lại `≤ 2` từ không thuộc `_OPINION_OR_EMOTION_MARKERS`.
4. `FILTERED_SPAM_AD`: Khớp một trong 10 biểu thức quảng cáo/seeding (`_SPAM_AD_PATTERNS`: `"vào shop em"`, `"inbox tư vấn"`, `"nhắn zalo"`, `"tuyển ctv/sỉ"`, `"giỏ hàng góc trái"`, `"săn sale"`, số điện thoại `03/05/07/08/09xxxxxxxx`).
5. `FILTERED_UNSUPPORTED_LANG`: `detect_language()` trả về `"other"` (ngoài Tiếng Việt và Tiếng Anh).
6. `FILTERED_MEANINGLESS`: Câu `≤ 2` từ đều nằm trong `_MEANINGLESS_TOKENS` (`fyp`, `xuhuong`, `tem`, `first`, `hóng`, `chấm`, `up`, `ib`...). **Lá chắn thực thể:** Bỏ qua tầng lọc này nếu bình luận nhắc đúng thực thể trọng tâm trong `protected_terms`.
7. `FILTERED_NAME_ONLY`: Kiểm tra bởi `_is_name_only_comment()`: bình luận `≤ 4` từ, không viết IN HOA toàn bộ (`ALL-CAPS`), không thuộc `protected_terms`, không chứa từ cảm xúc (`_OPINION_OR_EMOTION_MARKERS`), và khi `language == "vi"` có ít nhất 2 từ đều được `underthesea.ner`/`pos_tag` gắn nhãn tên riêng (`PER` hoặc `Np`) với ít nhất 1 từ viết hoa chữ cái đầu.

---

### 5.4. `model_comparison.csv` — Bảng so sánh các mô hình (13 cột lõi + 3 cột `*_vs_ai`)

Tệp này tổng hợp kết quả đối chiếu giữa các tầng **Classical ML v4**, **Từ điển & Luật**, **Deep Learning** (nếu bật `hybrid`), **Hệ thống chính** và **AI Đối chiếu** (nếu bật Audit), sinh bởi `build_model_comparison()` (`src/models/gemma_auditor.py`):
- **Chế độ mặc định (`full_models=False`):** Hiển thị **Core Top-5 ML** (`tfidf_lr`, `tfidf_ridge`, `tfidf_sgd`, `tfidf_svm`, `tfidf_nbsvm`) + `ml_ensemble` + `lexicon` + (DL nếu `hybrid`) + `system_main`, cùng nhánh Emotion (`dl_emotion` ở `hybrid`, hoặc 4 lõi + `emo_ensemble` + `emo_system_main` ở `classical`). Nếu bật AI Audit, có thêm dòng `gemma4` (`tier = "reference"`).
- **Chế độ đầy đủ (`--full-models` / `full_models=True`):** Hiển thị toàn bộ **10+1 Polarity** và **6+1 Emotion**.

| STT | Tên cột (`snake_case`) | Kiểu | Miền giá trị & Ví dụ thật (`7697221865542241557` dòng `system_main`) | Nguồn & Ý nghĩa đọc hiểu |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `task` | `str` | `"polarity"` \| `"emotion"` — `"polarity"` | Phân biệt bài toán cực tính 3 lớp với bài toán cảm xúc 7 lớp. |
| 2 | `model_key` | `str` | `tfidf_lr` .. `system_main`, `gemma4`, `dl_emotion` — `"system_main"` | Mã định danh kỹ thuật duy nhất dùng để lọc/vẽ trên Dashboard & HTML. |
| 3 | `tier` | `str` | `"base"` \| `"ensemble"` \| `"system"` \| `"reference"` — `"system"` | Phân cấp kiến trúc: mô hình cơ sở (`base`), tổ hợp ML (`ensemble`), hệ thống chính (`system`), hoặc AI đối chiếu (`reference`). |
| 4 | `model` | `str` | Tên hiển thị — `"Hybrid Ensemble (Hệ thống chính)"` | Tên mô hình dễ đọc đưa lên trục Y biểu đồ. |
| 5 | `family` | `str` | `Classical ML (Generative/Linear/Margin / SVM/Tree-based)`, `Classical ML Ensemble`, `Rule-based NLP`, `Deep Learning`, `Hybrid ML + DL`, `Multimodal LLM Reference` | Nhóm thuật toán để so sánh cân bằng giữa các trường phái mô hình. |
| 6 | `total_comments` | `Int64` | Số nguyên hoặc rỗng `""` (ở dòng `emotion`) — `174` | Số bình luận mô hình đó thực sự đánh giá (vd `PhoBERT`/`ViSoBERT` chỉ chấm `157/160` câu `vi`). |
| 7–9 | `pos_count`, `neu_count`, `neg_count` | `Int64` | Số nguyên hoặc rỗng `""` — `29`, `135`, `10` | Số lượng bình luận được mô hình dự đoán vào từng lớp `POS`, `NEU`, `NEG`. |
| 10–12 | `pos_pct`, `neu_pct`, `neg_pct` | `float` | `0.00..100.00` — `16.67`, `77.59`, `5.75` | Tỷ lệ `%` của mỗi lớp trên `total_comments` (`round(count * 100 / total_comments, 2)`). |
| *13* | `agreement_vs_ai_pct` | `float` | `0.00..100.00` — `57.47` *(ẩn nếu tắt Audit)* | Phần trăm trùng nhãn với AI GĐ 4 trên tập đã đối chiếu (dòng `gemma4` tự đối chiếu luôn `100.0`). |
| *14* | `macro_f1_vs_ai` | `float` | `[0.0, 1.0]` — `0.3774` *(ẩn nếu tắt Audit)* | Trung bình F1 giữa 3 lớp (lấy nhãn AI GĐ 4 làm tham chiếu) — không bị ảo khi dữ liệu lệch về `NEU`. |
| *15* | `cohen_kappa_vs_ai` | `float` | `[-1.0, 1.0]` — `0.2126` *(ẩn nếu tắt Audit)* | Độ đồng thuận loại trừ yếu tố ngẫu nhiên (theo thang Landis–Koch: `< 0.20` kém/nhẹ, `0.21–0.40` trung bình khá, `0.41–0.60` vừa, `0.61–0.80` tốt, `> 0.80` rất cao). |
| 13 *(16)* | `inference_time_sec` | `float` | `≥ 0` (giây) — `6.61` | Thời gian thực thi đo riêng của mô hình/tầng đó (ml cổ điển `~0.001–0.012s`, Transformer `~0.7–3.7s`, AI Audit `~56.3s`). |

> **Lưu ý khi đọc dòng `emotion` trong `model_comparison.csv`:** Dòng `dl_emotion` (hoặc `emo_*` khi bật `--full-models`/`classical`) để trống `""` ở các cột `total_comments`, `pos_*`, `neu_*`, `neg_*` vì đây là bài toán **7 cảm xúc**, không có 3 lớp `POS/NEU/NEG`; khi bật Audit, dòng này vẫn có đủ `agreement_vs_ai_pct`, `macro_f1_vs_ai`, `cohen_kappa_vs_ai` (so trên 7 lớp cảm xúc) và `inference_time_sec`.

---

### 5.5. `report.json` — Hồ sơ tổng hợp máy đọc (14 khóa gốc)

`report.json` đóng vai trò **nguồn sự thật duy nhất (Single Source of Truth)** cho cả 3 PNG Dashboard (`visualization.py`) và báo cáo `report.html` (`report_html.py`). Chi tiết từng bình luận được tách sang 3 file CSV (`final_results.csv`, `detailed_model_outputs.csv`, `filtered_noise.csv`) để giữ `report.json` gọn nhẹ (`~26–37 KB`).

| STT | Khóa gốc (`report.json`) | Kiểu | Ví dụ thực tế (`7712874877576891669`) & Ý nghĩa các khóa con |
| :-: | :--- | :--- | :--- |
| 1 | `run_name` | `str` | `"7712874877576891669"` — Mã định danh lượt chạy (`<post_id>` hoặc tên thư mục nguồn). |
| 2 | `total_duration_sec` | `float` | `9.594` — Tổng thời gian toàn pipeline từ lúc khởi động đến hết `GĐ 5` (giây). |
| 3 | `runtime_profile` | `dict` | Hồ sơ phần cứng tự nhận diện từ `detect_runtime_profile()`: `platform` (`"win32"`), `cpu_count` (`12`), `ram_gb` (`15.71`), `accelerator` (`"cuda"`), `gpu_name` (`"NVIDIA GeForce RTX 3050 Laptop GPU"`), `gpu_vram_gb` (`4.0`), `dl_device`, `dl_use_fp16` (`true`), `dl_sequential_offload` (`true`), `dl_batch_size` (`32`), `dl_cpu_quantize` (`false`), `whisper_device`, `whisper_compute_type`, `ml_train_workers` (`4`), `torch_num_threads` (`6`), `fallback_notes` (`[]`). |
| 4 | `ai_config` | `dict` | Trạng thái backend AI cho GĐ 1 & GĐ 4: `active_provider`, `fallback_used`, `media_active_provider` (`"local"` hoặc `"google"`), `media_model`, `media_display_name`, `audit_active_provider`, `audit_model`, `audit_display_name`. |
| 5 | `pipeline_stages` | `list[dict]` | Mảng **6 mốc thực thi** (`GĐ 0` đến `GĐ 5`), mỗi phần tử gồm `id` (`"GĐ 0"`..`"GĐ 5"`), `title`, `status` (`completed` \| `cached` \| `skipped` \| `failed`), `duration_sec`, `summary` và `metrics`. Ví dụ ở `7712874877576891669`: `GĐ 0` (`cached`, `0.0s`), `GĐ 1` (`cached`, `0.0s`), `GĐ 2` (`completed`, `3.533s`), `GĐ 3` (`completed`, `4.13s`), `GĐ 4` (`skipped`, `0.0s`), `GĐ 5` (`completed`, `1.91s`). |
| 6 | `tiktok_metadata` | `dict` \| `null` | Toàn bộ 13 trường của `metadata.json` (`null` nếu chạy thư mục cục bộ không có `metadata.json`). |
| 7 | `media_analysis` | `dict` \| `null` | Toàn bộ 17 trường ngữ cảnh từ `media_context.json` (`null` nếu truyền `--skip-media`). |
| 8 | `noise_filter_summary` | `dict` | Gồm 5 khóa: `total_raw_comments` (`211`), `valid_comments` (`160`), `filtered_noise_count` (`51`), `duplicate_valid_count` (`0`), và `filter_reasons` (`{"FILTERED_TAG_FRIEND": 35, "FILTERED_URL_OR_SYMBOL": 15, "FILTERED_UNSUPPORTED_LANG": 1}`). |
| 9 | `keywords_tfidf` | `dict` | Top 10 từ khóa TF-IDF (`ngram_range=(1,2)`) kèm `tfidf_score` cho 3 tập: `overall` (vd `"ăn": 0.0554`), `positive` (vd `"yêu": 0.0583`), `negative` (vd `"nó": 0.0454`). |
| 10 | `sentiment_summary` | `dict` | Khối thống kê lõi từ `CommentAnalyzer.summarize()`:<br>• `engine_mode` (`"hybrid"`), `full_models` (`false`), `ensemble_formula`, `avg_polarity_score`, `avg_confidence`, `overall_tendency` (`"Tích cực"`).<br>• `polarity_counts` / `polarity_percentages` & `emotion_counts` / `emotion_percentages` & `language_distribution`.<br>• `confidence_distribution`: 3 nhóm `buckets` (`Cao (≥80%)`: `47`, `Trung bình (65–80%)`: `35`, `Cần rà soát (<65%)`: `78`, mỗi nhóm tách `pos`/`neu`/`neg`/`total`) + `branch_agreement_pct` (`86.88`).<br>• `on_topic_summary`: `on_topic_count` (`19`), `on_topic_pct` (`11.88`), `off_topic_count` (`141`), `avg_context_relevance` (`0.0612`), `on_topic_polarity_counts/percentages`, `alignment_counts`.<br>• `top_examples`, `classical_ml_benchmark` rút gọn (schema v4, Top-8 `top_features`), `model_timings_sec`, `runtime_profile`. |
| 11 | `model_comparison` | `dict` | Dữ liệu JSON nguồn của `model_comparison.csv` (`polarity_models` và `emotion_models`). |
| 12 | `ai_audit_verdict` | `dict` \| `null` | Nhận định tổng kết ở cuối GĐ 4 (`accuracy_verdict`, `best_model`, `strengths`, `weaknesses`, `summary_vi`, `audited_count`, `sarcasm_detected_count`, `sarcasm_rate_pct`); là `null` nếu tắt Audit. |
| 13 | `ai_audit_status` | `dict` | Trạng thái chi tiết GĐ 4 (`requested`, `scope`, `active_provider`, `selected_count`, `audited_count`, `total_comments`, `message`). |
| 14 | `exported_files` | `dict` | Bản đồ đường dẫn tuyệt đối của toàn bộ 8–9 tệp đã xuất (`final_results_csv`, `detailed_model_outputs_csv`, `filtered_noise_csv`, `model_comparison_csv`, `dashboard_overview_png`, `dashboard_models_png`, `report_html`, `report_json`, và `dashboard_png` nếu có). |

---

### 5.6. Giải mã chi tiết 3 Dashboard PNG (`dashboard_overview.png`, `dashboard_models.png`, `dashboard.png`)

Hệ thống tách phần trực quan tĩnh thành **2 bảng biểu đồ 2×2 xuất tự động** (`dashboard_overview.png` đặt **Insight khán giả** lên trước, `dashboard_models.png` dành cho **Phân tích kỹ thuật & Độ tin cậy mô hình**) cùng tệp thứ 9 **`dashboard.png`** (khi truyền `--save-chart`).

#### A. `dashboard_overview.png` (`plot_overview_dashboard()`, `16.5×10.6` inch) — Tổng quan Phản ứng Khán giả

```text
+------------------------------------------+------------------------------------------+
| [Ô 1: Trên – Trái]                       | [Ô 2: Trên – Phải]                       |
| Phân bố Sắc thái Polarity                | Phân bố 7 cung bậc cảm xúc               |
| (_draw_polarity_panel)                   | (_draw_emotion_panel)                    |
+------------------------------------------+------------------------------------------+
| [Ô 3: Dưới – Trái]                       | [Ô 4: Dưới – Phải]                       |
| Bám sát nội dung video (On-topic)        | Từ khóa nổi bật theo sắc thái (TF-IDF)   |
| (_draw_context_panel)                    | (_draw_keywords_panel)                   |
+------------------------------------------+------------------------------------------+
```

*(Phần tiêu đề chung trên cùng dùng `_build_suptitle()` lấy từ `media_analysis.chu_de_chinh`, `engine_mode`, tổng bình luận hợp lệ tách `VI | EN` và tổng bình luận nhiễu đã lọc ở GĐ 2.)*

1. **Ô 1 — Phân bố Sắc thái Polarity (`_draw_polarity_panel`):**
   - **Nguồn gốc dữ liệu:** Lấy từ `sentiment_summary.polarity_counts` / `polarity_percentages` & `overall_tendency` (và `model_comparison.polarity_models` dòng `tier == "reference"` nếu bật AI Audit).
   - **Trục & 3 chế độ tự thích ứng:** Trục X là 3 nhóm `Tích cực (POS)` (xanh lá `#22c55e`), `Trung tính (NEU)` (xám `#94a3b8`), `Tiêu cực (NEG)` (đỏ `#ef4444`).
     + *Khi tắt GĐ 4:* Vẽ **cột đơn** kèm `số câu (tỷ lệ %)` — ví dụ ở `7712874877576891669`: `68 (42.5%)`, `47 (29.4%)`, `45 (28.1%)` → tiêu đề ghi `Phân bố Sắc thái (Tích cực)`.
     + *Khi bật GĐ 4 toàn phần (`audited_count == total`):* Vẽ **cột đôi số lượng** `Hệ thống` (xanh dương) vs `AI Đối chiếu` (cam).
     + *Khi bật GĐ 4 tập con (`audit_scope="uncertain"`):* Tự động chuyển sang **cột đôi tỷ lệ `%`** kèm nhãn `pct% (cnt)` và `(n=...)` ở chú giải để so sánh công bằng hai tập kích thước khác nhau.
   - **Biểu đồ nói lên điều gì & Cách đọc:** Cho câu trả lời ngay lập tức: *Khán giả nói chung thích, thờ ơ hay phản đối video?* Khi bật Audit, độ chênh cột xanh vs cam chỉ ra hệ thống đang nghiêng về lớp nào so với đánh giá ngữ cảnh của LLM.

2. **Ô 2 — Phân bố 7 cung bậc cảm xúc (`_draw_emotion_panel`):**
   - **Nguồn gốc dữ liệu:** Lấy từ `sentiment_summary.emotion_counts` & `emotion_percentages` (tính từ GĐ 3 `PhoBERT-Emotion`/`DistilRoBERTa-Emotion` hoặc `emo_ensemble` + `_apply_emotion_cues()`).
   - **Trục & Màu sắc:** Thanh ngang xếp giảm dần theo số lượng bình luận (trục X = số bình luận, trục Y = tên tiếng Việt của 7 lớp), bảng màu ngữ nghĩa cố định toàn hệ thống: `Vui vẻ / Hài lòng` (xanh lá), `Trung tính / Khác` (xám đá), `Chán ghét / Khó chịu` (cam đậm), `Buồn bã` (xanh dương), `Lo lắng / Sợ hãi` (tím), `Ngạc nhiên` (hổ phách), `Tức giận` (đỏ).
   - **Biểu đồ nói lên điều gì & Cách đọc:** Vượt lên trên 3 nhãn `POS/NEU/NEG`, ô này giải thích **sắc thái tâm lý cụ thể** (ví dụ cùng là `NEG` nhưng khán giả đang *Tức giận* công kích hay chỉ *Buồn bã* đồng cảm, hoặc *Chán ghét*). Trên `7712874877576891669`, `Vui vẻ / Hài lòng` dẫn đầu (`58 = 36.2%`), tiếp theo là `Trung tính / Khác` (`39 = 24.4%`).

3. **Ô 3 — Bám sát nội dung video (`_draw_context_panel`):**
   - **Nguồn gốc dữ liệu:** Lấy từ `sentiment_summary.on_topic_summary` (`on_topic_count`, `on_topic_pct`, `off_topic_count`, `on_topic_polarity_counts`), sinh ở GĐ 2 (`is_on_topic`) và GĐ 3. *(Nếu chạy `--skip-media` không có `media_context.json`, ô này tự động chuyển sang biểu đồ phân bố ngôn ngữ `VI / EN`.)*
   - **Trục & Màu sắc:** Cột đôi trên trục X (`POS / NEU / NEG`), màu xanh đậm là **Bám sát video (`On-topic`)**, màu xám nhạt là **Ngoài lề (`Off-topic`)**.
   - **Biểu đồ nói lên điều gì & Cách đọc:** Phân tách phản hồi **thực sự nói về nhân vật/sản phẩm/nội dung video** khỏi bình luận nói chuyện phiếm ngoài lề. Ví dụ trên `7712874877576891669`, dù bình luận nói thẳng về video chỉ chiếm `11.88% (19/160)`, nhưng trong nhóm `On-topic` này có tới `11 POS / 7 NEU / 1 NEG` (`57.89%` tích cực và gần như không có tiêu cực) — cho thấy người xem nói về chú hamster đều rất yêu thích, còn phần lớn bình luận `NEG` (`44/45`) thực chất là tán gẫu/trêu đùa ngoài lề.

4. **Ô 4 — Từ khóa nổi bật theo sắc thái TF-IDF (`_draw_keywords_panel`):**
   - **Nguồn gốc dữ liệu:** Lấy từ `keywords_tfidf.positive` và `keywords_tfidf.negative` (tính từ `extract_keywords_tfidf()` ở GĐ 2–3 sau khi tách stopword). *(Nếu một phía thiếu từ khóa, tự động chuyển sang thanh đơn `Top từ khóa nổi bật (TF-IDF)` từ `keywords_tfidf.overall`.)*
   - **Trục & Màu sắc:** Biểu đồ bướm đối xứng quanh trục `0.00`: bên phải (xanh lá, tiền tố `+ `) là Top 6 từ khóa đặc trưng nhất trong nhóm bình luận `POS`; bên trái (đỏ, tiền tố `- `) là Top 6 từ khóa đặc trưng trong nhóm `NEG`; độ dài thanh là điểm trung bình TF-IDF.
   - **Biểu đồ nói lên điều gì & Cách đọc:** Cho thấy **lý do bằng ngôn từ** khiến bình luận bị/được xếp vào `POS` hoặc `NEG`. Trên `7712874877576891669`, phía `+` nổi bật `yêu (0.058)`, `ngon (0.039)`, `dễ thương (0.029)`; phía `-` xuất hiện `nó (0.045)`, `nuôi (0.038)`, `cống`, `chuột` (những từ dễ mang sắc thái trêu chọc hoặc phản ứng với loài chuột).

---

#### B. `dashboard_models.png` (`plot_models_dashboard()`, `17.0×11.2` inch) — Phân tích & Đánh giá Kỹ thuật Mô hình

```text
+------------------------------------------+------------------------------------------+
| [Ô 1: Trên – Trái]                       | [Ô 2: Trên – Phải]                       |
| Phân bố dự đoán các tầng / So sánh vs AI | Benchmark Offline Classical ML (VI / EN) |
| (_draw_model_comparison_panel)           | (_draw_benchmark_panel)                  |
+------------------------------------------+------------------------------------------+
| [Ô 3: Dưới – Trái]                       | [Ô 4: Dưới – Phải]                       |
| Tốc độ thực thi từng mô hình (Log scale) | Độ tin cậy & Đồng thuận trên Video       |
| (_draw_speed_panel)                      | (_draw_confidence_distribution_panel)    |
+------------------------------------------+------------------------------------------+
```

1. **Ô 1 — Phân bố dự đoán các tầng / So sánh vs AI (`_draw_model_comparison_panel`):**
   - **Nguồn gốc dữ liệu:** Lấy từ `model_comparison.polarity_models` (cùng nguồn với `model_comparison.csv`), sắp thứ tự từ mô hình cơ sở → đường gạch ngang phân cách → tầng Tổ hợp (`ML Meta-Ensemble`, `Hybrid Ensemble (Chính)`, và `AI Đối chiếu` nếu bật).
   - **Hai chế độ tự thích ứng:**
     + *Khi tắt GĐ 4 (mặc định):* Vẽ **thanh chồng ngang 100%** hiển thị tỷ lệ `POS %` (xanh) / `NEU %` (xám) / `NEG %` (đỏ) của từng mô hình.
     + *Khi bật GĐ 4 (`--ai-audit`):* Vẽ thanh ngang **Độ đồng thuận `%` so với AI** + hình thoi đen `◆ Macro-F1 (%)` theo màu tầng (`Classical ML` xanh dương, `Từ điển & Luật` xám, `Deep Learning` hồng, `Hệ thống chính` xanh lá).
   - **Biểu đồ nói lên điều gì & Cách đọc:** Giúp nhận diện ngay **độ lệch thiên kiến (bias)** của từng mô hình đơn lẻ và vai trò cân bằng của `Hybrid Ensemble`. Ví dụ trên `7712874877576891669`: `Bilingual Lexicon` quá thận trọng (`79% NEU`), `ViSoBERT` quá lạc quan (`73% POS`), `NBSVM` hơi khắt khe (`51% NEG`), còn `Hybrid Ensemble (Chính)` dung hòa về `42% POS / 29% NEU / 28% NEG`.

2. **Ô 2 — Benchmark Offline Classical ML (`_draw_benchmark_panel`):**
   - **Nguồn gốc dữ liệu:** Lấy từ `sentiment_summary.classical_ml_benchmark` (trích từ `models/classical_ml/{vi,en}/benchmark_metrics.json`) cho ngôn ngữ chiếm đa số (`_dominant_language()`).
   - **Trục & Màu sắc:** Thanh ngang xếp giảm dần theo **Macro-F1 (%) trên tập test chuẩn độc lập** *(lưu ý trên tiêu đề: không phải video hiện tại)*. Phân biệt 3 màu: **Xanh đậm viền đen** (`ML Meta-Ensemble`), **Xanh dương đậm** (`Core đang bật`: Top-5 tuyến tính/SVM), và **Xám nhạt** (`Mở rộng (tắt)` khi `full_models=False`: `Random Forest`, `HistGB`, `CNB`, `RBF-SVM`, `Multinomial NB`).
   - **Biểu đồ nói lên điều gì & Cách đọc:** Chứng minh cơ sở khoa học cho việc mặc định chỉ chạy nhóm Core Top-5: trên tập test Việt, `ML Meta-Ensemble` (`65.2%`) và Top-5 (`62.5–65.0%`) vượt xa 5 mô hình mở rộng (`52.1–56.8%`).

3. **Ô 3 — Tốc độ thực thi từng mô hình (`_draw_speed_panel`):**
   - **Nguồn gốc dữ liệu:** Lấy cột `inference_time_sec` từ `model_comparison.polarity_models` và `sentiment_summary.model_timings_sec`.
   - **Trục & Màu sắc:** Trục X dùng **thang Log (`0.1 ms`, `1 ms`, `10 ms`, `100 ms`, `1.0 s`, `10 s`)** để hiển thị rõ đồng thời cả mô hình siêu nhanh (`1–8 ms`) lẫn Transformer (`0.74–1.32 s`) và toàn bộ `Hybrid Ensemble (Chính)` (`4.12 s`). Tô màu theo 4 tầng (`Classical ML`, `Từ điển & Luật`, `Deep Learning`, `Hệ thống chính`).
   - **Biểu đồ nói lên điều gì & Cách đọc:** Cho thấy chi phí thời gian thực của từng tầng: Classical ML + Lexicon gần như tức thì (`~1–8 ms`), phần lớn thời gian GĐ 3 nằm ở Deep Learning Transformer (`~740 ms` PhoBERT, `1.32 s` ViSoBERT) và tách từ/nạp model.

4. **Ô 4 — Độ tin cậy & Đồng thuận trên Video hiện tại (`_draw_confidence_distribution_panel`):**
   - **Nguồn gốc dữ liệu:** Lấy từ `sentiment_summary.confidence_distribution` (`buckets` và `branch_agreement_pct`).
   - **Trục & Màu sắc:** 3 cột chồng theo mức tự tin `polarity_confidence_pct`: **`Cao (≥80%)`**, **`Trung bình (65–80%)`**, **`Cần rà soát (<65%)`**, bên trong mỗi cột chia 3 màu `POS / NEU / NEG`, kèm tiêu đề phụ `Đồng thuận nhánh chính (DL/ML vs Kết quả): XX.X%`.
   - **Biểu đồ nói lên điều gì & Cách đọc:** Đây là **thước đo sức khỏe quyết định của GĐ 3 trên chính video đang chạy** (không cần AI Audit vẫn đánh giá được độ chắc chắn). Trên `7712874877576891669`: `86.9%` bình luận đồng thuận giữa nhánh DL/ML và kết quả cuối; `47` câu (`29.4%`) đạt tin cậy `>= 80%` (chủ yếu `POS`), còn `78` câu (`48.8%`) rơi vào nhóm `< 65%` (phần lớn là `NEU`/`NEG` trêu đùa ngoài lề) nên được tự động gắn `needs_review = True`.

---

#### C. `dashboard.png` (`plot_sentiment_dashboard()`, `16.5×10.8` inch — Tệp thứ 9 qua `--save-chart`)

Gộp 4 góc cơ bản trong 1 ảnh duy nhất cho nhu cầu trình bày ngắn gọn:
- **Trên–Trái:** `_draw_polarity_panel` *(giống Ô 1 của `dashboard_overview.png`)*.
- **Trên–Phải:** `_draw_emotion_panel` *(giống Ô 2 của `dashboard_overview.png`)*.
- **Dưới–Trái:** `_draw_context_panel` *(giống Ô 3 của `dashboard_overview.png`)*.
- **Dưới–Phải:** `_draw_model_comparison_panel` *(giống Ô 1 của `dashboard_models.png`)*.

---

### 5.7. `report.html` — Báo cáo tương tác 1 tệp tự chứa (Offline)

Tệp `report.html` do `generate_html_report()` (`src/report_html.py`) biên dịch thành **1 tệp HTML độc lập** (CSS + Vanilla JS + SVG + dữ liệu JSON nhúng nội bộ, mở trực tiếp bằng trình duyệt không cần Internet hay server), chia thành **4 khu vực theo nguyên tắc "Insight khán giả trước – Kỹ thuật sau"**:

1. **Khu vực 1 — `1. Tổng quan Khán giả` (`#overview`):**
   - **Thanh điều hướng & Thẻ KPI tổng hợp:** Hiển thị `Tổng bình luận hợp lệ` (kèm số bình luận nhiễu & trùng lặp), `Xu hướng chung` (`avg_polarity_score`, `avg_confidence`), `Tỷ lệ Bám sát video (%)`, và `Đồng thuận nhánh chính / AI Audit` (nếu bật).
   - **Khối Ngữ cảnh Video (`media_analysis`):** Tóm tắt nội dung video, chủ đề, đối tượng chính, sắc thái video và từ khóa rút từ `media_context.json`.
   - **4 biểu đồ SVG nhúng sắc nét (`_svg_horizontal_bars`, `_svg_confidence_stacked_bars`):** Phân bố Polarity, 7 cung bậc cảm xúc, Độ tin cậy (`Cao / Trung bình / Cần rà soát`) và Phân bố Bám sát video (`On-topic` vs `Off-topic`); kèm thẻ **Nhận định AI (`ai_audit_verdict`)** nếu bật GĐ 4.
2. **Khu vực 2 — `2. Tiêu biểu & Từ khóa`:**
   - **Top bình luận tiêu biểu (`_render_top_examples_html`):** Trích bình luận `POS`, `NEU`, `NEG` có lượt thích & độ tự tin cao nhất để đọc nhanh tiếng nói khán giả.
   - **Thanh từ khóa TF-IDF (`_feat_bars`):** Tách 2 cột từ khóa tích cực và tiêu cực (`keywords_tfidf`).
3. **Khu vực 3 — `3. Khám phá Bình luận` (`#xray` — Comment X-Ray):**
   - Nhúng mảng JSON bình luận (`_build_xray_items`) sắp theo bình luận cha–con đồng bộ `stt` **1–1** với `final_results.csv` & `detailed_model_outputs.csv`.
   - **Thanh tìm kiếm & 8+ nút lọc nhanh:** `Tất cả`, `Tích cực`, `Trung tính`, `Tiêu cực`, `Ca khó (needs_review)`, `Nghi mỉa mai`, `Mô hình bất đồng`, `Bám sát video` (và `AI bất đồng` nếu bật GĐ 4).
   - **Nút tải CSV ngay trên trình duyệt:** Cho phép xuất nhanh danh sách bình luận đúng theo bộ lọc đang chọn thành tệp `.csv`.
   - **Ngăn soi chi tiết X-Ray (khi bấm vào 1 dòng):** Hiển thị đầy đủ chuỗi biến đổi `Nguyên văn → Làm sạch → Tách từ`, ngữ cảnh khớp video, `score_pos/neg/neu`, **phiếu bầu từng mô hình con** (`LR`, `Ridge`, `SGD`, `SVM`, `NBSVM`, `ML Ensemble`, `Lexicon`, `PhoBERT`, `ViSoBERT`, `Twitter-RoBERTa`) và giải thích `ai_reason` (nếu có).
4. **Khu vực 4 — `4. Kiến trúc 3 Tầng & Pipeline` (`#models`):**
   - **Thanh Pipeline `GĐ 0 → GĐ 5`:** Hiển thị trạng thái (`completed` / `cached` / `skipped`) và thời gian thực tế từng giai đoạn từ `pipeline_stages`.
   - **Hồ sơ phần cứng (`runtime_profile`) & Công thức tổ hợp (`ensemble_formula`):** Cho biết lượt chạy dùng GPU FP16 offload, MPS hay CPU INT8.
   - **Khung thu gọn (`<details>`) kỹ thuật chuyên sâu:** Bảng `model_comparison` phân tầng có màu, Ma trận đồng thuận cặp đôi (`_compute_agreement_matrix` `%` trùng nhãn giữa các nhánh), Bảng Benchmark offline Classical ML (`_render_benchmark_details_html`), và Top Features đặc trưng của mô hình ML.

---

## 6. Bảng tra cứu tham số cấu hình & vận hành (`main.ipynb` & CLI)

| Tham số (`SentimentPipeline.run`) | Cờ CLI (`python -m src.pipeline`) | Mặc định   | Tác dụng & Khuyến nghị chỉnh                                                                                                                                                    |
| :----------------------------------- | :----------------------------------- | :------------ | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tiktok_url`                       | `--url`                            | `None`      | Dán link video/ảnh TikTok (hỗ trợ cả `vt.tiktok.com` lẫn `www.tiktok.com`).                                                                                                |
| `input_dir`                        | `--input-dir`                      | `None`      | Trỏ thẳng vào thư mục cục bộ đã chuẩn bị sẵn (`data/<post_id>`).                                                                                                               |
| `run_media_analysis`               | `--skip-media`                     | `True`      | Bật/tắt nạp/trích xuất ngữ cảnh video/ảnh (`media_context.json`).                                                                                                                |
| `force_reanalyze_media`            | `--reanalyze-media`                | `False`     | Đặt `True` nếu muốn buộc Gemma 4 + Whisper chạy lại ngay cả khi đã có `data/<post_id>/media_context.json`.                                                                     |
| `prepare_only`                     | `--prepare-only`                   | `False`     | Đặt `True` nếu chỉ muốn chạy **Giai đoạn 0 — Chuẩn bị dữ liệu** vào `data/<post_id>/` rồi dừng trước Giai đoạn 2–3.                                                                                  |
| `enable_audio`                     | `--no-audio`                       | `True`      | Bật/tắt bước giải mã âm thanh bằng PyAV + Whisper ở Giai đoạn 1.                                                                                                                 |
| `max_frames` *(MediaAnalyzer)*     | `--max-frames`                     | `"auto"`    | `"auto"`: tự thích ứng `8–16` khung (Local Ollama) hoặc `8–24` khung (Gemini API) theo thời lượng video và có/không lời thoại; có thể truyền số nguyên dương cố định (vd `12`, `16`). |
| `video_frame_size` *(MediaAnalyzer)* | `--video-frame-size`             | `512`       | Kích thước cạnh tối đa (px) của khung hình video (Local tự hạ xuống `448` khi lấy `>= 16` khung; ảnh Photo Mode giữ riêng `image_size=768`). |
| `slideshow_two_pass_threshold` *(MediaAnalyzer)* | `--slideshow-two-pass-threshold` | `8` | Ngưỡng số ảnh Photo Mode để tự động bật chế độ đọc OCR 2-pass theo từng lô `4` ảnh (`two_pass_batch_size=4`). |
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
