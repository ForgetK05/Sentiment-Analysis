# Hệ thống Phân tích Cảm xúc TikTok Song ngữ (Tiếng Việt & Tiếng Anh)

Hệ thống **Sentiment Analysis** kết hợp AI **Gemma 4 E2B** (ưu tiên Ollama cục bộ, tự động dự phòng Google Gemini API qua `.env`) giúp đọc ngữ cảnh video/ảnh ở **Đầu vào** (tùy chọn) và **đối chiếu & so sánh độc lập** kết quả **Đầu ra** (tùy chọn — giữ nguyên kết quả thực tế Giai đoạn 3); toàn bộ lõi phân tích ở giữa vận hành theo **Kiến trúc 3 tầng** (**Deep Learning chuyên biệt** + **Classical ML Meta-Ensemble v4** + **Từ điển & Luật song ngữ**) tự động thích ứng phần cứng đa nền tảng qua `src/runtime_profile.py` (`CUDA FP16 + sequential offload` / `MPS` / `CPU` lượng tử hóa INT8), hỗ trợ chạy linh hoạt qua `--engine hybrid` (mặc định) hoặc `--engine classical` (thuần Classical ML, 0% PyTorch/Transformers).

- **Mặc định gọn & nhanh (`full_models=False`):** Sử dụng nhóm **Core Top-5 tuyến tính/biên cực đại** (`tfidf_lr`, `tfidf_ridge`, `tfidf_sgd`, `tfidf_svm`, `tfidf_nbsvm`) + **Smart OOF Meta-Ensemble** (`ml_ensemble`) từ `polarity_core.joblib` (~15 MB/ngôn ngữ, nạp `< 0.5s`) và tự bỏ qua Transformer cho ngôn ngữ thiểu số `< 5` bình luận (`--min-dl-lang-count 5`).
- **Chế độ mở rộng (`--full-models`):** Nạp lười thêm `polarity_extended.joblib` và `emotion_ml_model.joblib` để chạy đủ **10+1 mô hình Polarity** (thuộc 4 họ thuật toán chuẩn: *Xác suất / Probabilistic*, *Tuyến tính / Linear*, *Biên & Kernel / Margin SVM*, *Cây quyết định / Tree-based*) và **6+1 mô hình Emotion**.

## Cấu trúc thư mục

```text
Sentiment-Analysis/
├── AI_Local/gemma4-e2b/             # Docker Compose + Modelfile Ollama (gemma4-e2b-opt)
├── data/                            # Gói dữ liệu chuẩn bị đầu vào theo từng bài đăng
│   └── <post_id>/                   # Tự tạo theo từng link TikTok: video.mp4 (hoặc images/slide_XX.jpg), metadata.json, raw_comments.csv (11 cột gồm reply_id & parent_comment_id), media_context.json, audit_cache.json
├── outputs/                         # Kết quả cuối cùng sau xử lý theo từng lượt chạy (8 tệp tự động + dashboard.png = tối đa 9 tệp)
│   └── <run_name>/
│       ├── report.html              # Báo cáo tương tác 1 tệp tự chứa (4 khu vực: Tổng quan Khán giả, Tiêu biểu & Từ khóa, Comment X-Ray khớp STT 1–1, Kiến trúc 3 Tầng & Pipeline)
│       ├── final_results.csv        # Bảng kết quả sạch (21 cột lõi hoặc 29 cột với nhóm ai_* khi bật AI Audit; tiêu đề 1 dòng snake_case, giá trị số thuần túy, nhóm reply dưới bình luận cha)
│       ├── detailed_model_outputs.csv # Chi tiết kỹ thuật, ID gốc, ngữ cảnh video, xác suất & dự đoán từng mô hình đang chạy (tiêu đề 1 dòng snake_case, khớp STT 1–1 với final_results.csv)
│       ├── filtered_noise.csv       # Tách riêng bình luận nhiễu kèm giải thích tiếng Việt (9 cột; tiêu đề 1 dòng snake_case)
│       ├── model_comparison.csv     # Bảng so sánh theo tầng (Classical ML, Từ điển & Luật, Deep Learning, Hệ thống chính) kèm timing riêng từng mô hình
│       ├── report.json              # Báo cáo tổng hợp JSON (runtime_profile, ai_config, pipeline_stages GĐ 0–GĐ 5, confidence_distribution, benchmark rút gọn, exported_files)
│       ├── dashboard_overview.png   # Biểu đồ 2x2 tổng quan khán giả (Polarity, 7 cảm xúc, bám sát video, từ khóa TF-IDF)
│       ├── dashboard_models.png     # Biểu đồ 2x2 kỹ thuật mô hình (Phân bố/So sánh vs AI, Benchmark Offline Core vs Mở rộng, Tốc độ Log scale, Độ tin cậy & Đồng thuận trên Video)
│       └── dashboard.png            # Biểu đồ 2x2 tổng hợp gộp (tệp thứ 9 — sinh khi truyền `--save-chart` hoặc gọi `plot_sentiment_dashboard()`)
├── models/classical_ml/             # Cache mô hình Classical ML v4 tách lớp theo ngôn ngữ vi/ và en/
│   ├── vi/                          # polarity_core.joblib (~14.6 MB), polarity_extended.joblib, emotion_ml_model.joblib, benchmark_metrics.json
│   └── en/                          # polarity_core.joblib (~16.0 MB), polarity_extended.joblib, emotion_ml_model.joblib, benchmark_metrics.json
├── src/
│   ├── __init__.py
│   ├── runtime_profile.py           # Tự động phát hiện CPU/RAM/CUDA/MPS để thiết lập batch size, FP16, sequential offload, INT8 & số worker an toàn
│   ├── ingestion/                   # Chuẩn bị dữ liệu: Tải video/ảnh Photo Mode (HTTP + Edge), crawl comment + reply (profile lưu phiên .browser_profile/tiktok_edge; mặc định 500 comment, 3 reply/comment)
│   │   └── tiktok_collector.py
│   ├── preprocessing/               # Giai đoạn 2: Lọc nhiễu bảo vệ thực thể video, nhận diện VI/EN, underthesea & TF-IDF ngữ cảnh
│   │   └── text_cleaner.py
│   ├── models/                      # Các mô hình AI, Classical ML v4 & Deep Learning
│   │   ├── llm_client.py            # Dual-provider AI Client: ưu tiên Local Ollama (gemma4-e2b-opt), tự động fallback chuỗi 6 model Google Gemini API & hot-reload .env
│   │   ├── media_context.py         # Chuẩn bị ngữ cảnh (Giai đoạn 1): Gemma 4 E2B / Gemini + Whisper -> lưu/nạp data/<post_id>/media_context.json
│   │   ├── classical_ml.py          # Classical ML v4 (Word+Char TF-IDF + 15 Social Features, Shared TruncatedSVD(96) float32, cache tách lớp, Smart OOF Meta-Ensemble) + Bilingual Lexicon + CLI benchmark
│   │   ├── sentiment_engine.py      # Dual-mode Hybrid/Classical: Confidence-Weighted Ensemble (_branch_weight), chuẩn hóa trước 4 luật ngữ cảnh/cảm xúc, compute_polarity_score(), phân bố độ tin cậy
│   │   └── gemma_auditor.py         # Giai đoạn 4 (mặc định tắt): AI đối chiếu & so sánh độc lập có cache audit_cache.json (không thay đổi kết quả GĐ 3)
│   ├── visualization.py             # Vẽ dashboard_overview.png, dashboard_models.png (kèm Confidence Distribution) & dashboard.png
│   ├── report_html.py               # Sinh báo cáo HTML tương tác tự chứa report.html (4 khu vực trực quan + Comment X-Ray)
│   └── pipeline.py                  # Điều phối End-to-End (GĐ 0 → GĐ 5, RuntimeProfile, deduplicate_stats=True, xuất 8 tệp tự động + dashboard.png qua --save-chart)
├── main.ipynb                       # Notebook chạy trọn gói (Link TikTok hoặc Thư mục đã chuẩn bị sẵn; Giai đoạn 4 mặc định tắt)
├── .env                             # (Tùy chọn, bỏ qua trong .gitignore) Cấu hình GEMINI_API_KEY / GEMINI_MODEL / GEMINI_FALLBACK_MODELS dự phòng
└── requirements.txt                 # Thư viện Python (24 gói, gồm python-dotenv>=1.0.0, scipy>=1.11.0, hf_xet>=1.8.0; .browser_profile/ được bỏ qua trong .gitignore)
```

## Tài liệu chi tiết

- **[STAGE3_DEEP_DIVE.md](STAGE3_DEEP_DIVE.md):** Tài liệu chuyên sâu cấp độ học thuật giải phẫu toàn bộ **Giai đoạn 3** — Kiến trúc 3 tầng & `RuntimeProfile`, Feature Engineering v4 (`15` đặc trưng MXH + `SharedSVD`), toán học của cả 10+1 Polarity & 6+1 Emotion (4 họ thuật toán), Smart OOF Meta-Ensemble & cache tách lớp v4, bảng Benchmark thực nghiệm VI/EN, `BilingualLexiconScorer`, 5 mô hình Transformer, công thức tổ hợp/hậu xử lý và **2 ví dụ truy vết số học thực tế** (`VI` + `EN`).
- **[ARCHITECTURE_AND_DATA_GUIDE.md](ARCHITECTURE_AND_DATA_GUIDE.md):** Giải thích toàn bộ cấu trúc mã nguồn (bao gồm `src/runtime_profile.py`, `src/models/llm_client.py`), luồng hoạt động End-to-End 6 giai đoạn (`GĐ 0` → `GĐ 5`) và từ điển đầy đủ các cột CSV/JSON/HTML/Dashboard (9 tệp đầu ra).
- **[SETUP_LOCAL_AI.md](SETUP_LOCAL_AI.md):** Hướng dẫn cài đặt chi tiết **Local AI (`Gemma 4 E2B` qua Docker Ollama)** tối ưu 4 GB VRAM, cấu hình **Google Gemini API Fallback & `.env`**, phiên trình duyệt `.browser_profile/tiktok_edge`, và môi trường `hand_env`.

## Dự phòng tự động Google Gemini API & `.env` Hot-Reload

Khi chạy Giai đoạn 1 (trích xuất mới `media_context.json`) hoặc Giai đoạn 4 (`--ai-audit`), `LLMClient` (`src/models/llm_client.py`) tự động chọn backend theo thứ tự:
1. **Ưu tiên Local Ollama (`gemma4-e2b-opt` tại `http://localhost:11434`):** 100% cục bộ, không gửi dữ liệu ra ngoài.
2. **Tự động chuyển sang Google Gemini API nếu Ollama tắt/chưa cài model (hoặc mất kết nối giữa chừng):** Chỉ cần khai báo `GEMINI_API_KEY` (hoặc `GOOGLE_API_KEY`) trong tệp `.env` ở thư mục gốc dự án.
   - **Chuỗi fallback 6 model mặc định:** `gemini-2.5-flash` → `gemini-2.5-flash-lite` → `gemini-3.5-flash-lite` → `gemini-3.5-flash` → `gemini-3.8-flash` → `gemini-flash-latest` (tùy chỉnh qua `GEMINI_MODEL`, `GEMINI_FALLBACK_MODELS` trong `.env` hoặc cờ `--gemini-model`, `--env-file`).
   - **Retry & chuyển model tự động:** tự thử lại có giãn cách (`429`, `500`, `502`, `503`, `504`, timeout/lỗi mạng) và tự chuyển sang model kế tiếp nếu gặp `404` hoặc quá tải sau retry.
   - **Hot-reload `.env` trong Jupyter:** `load_project_env()` theo dõi các khóa đã nạp (`_DOTENV_MANAGED_KEYS`), nên mọi chỉnh sửa hoặc xóa khóa trong `.env` có hiệu lực ngay ở lần chạy cell kế tiếp mà không cần khởi động lại kernel.

## Cách sử dụng

1. *(Chỉ cần khi chạy Local AI cho `media_context.json` ở Giai đoạn 1 hoặc khi bật Giai đoạn 4 `--ai-audit`; nếu bỏ qua bước này và `.env` có `GEMINI_API_KEY`, hệ thống tự chuyển sang Google Gemini API)* Khởi động Ollama Docker (`gemma4-e2b-opt`):
   ```powershell
   cd E:\A\Sentiment-Analysis\AI_Local\gemma4-e2b
   docker compose up -d
   ```
2. Mở [main.ipynb](main.ipynb), chọn nguồn đầu vào (**`1. Link TikTok`** để chuẩn bị dữ liệu vào `data/<post_id>/`, hoặc **`2. Thư mục đã chuẩn bị sẵn`** `data/<post_id>/` — tự nạp lại `media_context.json`), thiết lập `DEVICE = "auto"`, `FULL_MODELS = False` (nhóm **Core Ensemble**; đặt `True` để chạy đủ 10+1 mô hình), `MIN_DL_LANG_COUNT = 5`, `CPU_QUANTIZE = False`, `USE_AUDIT_CACHE = True`, cùng các tùy chọn thu thập/thống kê (`MAX_COMMENTS = 500`, `INCLUDE_REPLIES = True`, `MAX_REPLIES_PER_COMMENT = 3`, `DEDUPLICATE_STATS = True`, `CRAWL_USE_PERSISTENT_PROFILE = True`) rồi chọn ngay trong hộp thoại tương tác:
   - **Giai đoạn 3:** `1` (**ML truyền thống** — Classical ML v4 + Từ điển & Luật, 0% Deep Learning) hoặc `2` (**Kiến trúc 3 tầng** — Deep Learning + Classical ML Ensemble + Từ điển & Luật, mặc định).
   - **Giai đoạn 4:** `y/N` (mặc định `N` — chọn có chạy **AI đối chiếu & so sánh độc lập** giữ nguyên kết quả GĐ 3 hay không, và phạm vi `1. Lọc thông minh (uncertain, mặc định)` / `2. Toàn bộ (all)`).
   - Sau khi chạy xong, hệ thống xuất **8 tệp tự động** ra `outputs/<run_name>/` (`report.html`, `final_results.csv`, `detailed_model_outputs.csv`, `filtered_noise.csv`, `model_comparison.csv`, `report.json`, `dashboard_overview.png`, `dashboard_models.png`) và hỗ trợ tệp thứ 9 `dashboard.png` (qua `--save-chart` hoặc `plot_sentiment_dashboard()`). Mở trực tiếp `outputs/<run_name>/report.html` bằng trình duyệt (hoặc bấm link ngay dưới Cell 2).
3. Hoặc chạy bằng CLI (`python -m src.pipeline`):
   - **Từ Link TikTok (mặc định lưu phiên Edge tại `.browser_profile/tiktok_edge`, crawl tối đa 500 comment, 3 reply/comment, `--device auto`, loại trùng lặp khi thống kê; Giai đoạn 4 mặc định tắt):**
     ```powershell
     python -m src.pipeline --url "https://www.tiktok.com/@username/video/1234567890"
     ```
   - **Tùy chỉnh profile Edge hoặc chạy ẩn danh tạm khi crawl (`--browser-profile` / `--no-browser-profile`, `--no-replies`, `--headless-crawl`, `--no-crawl-pause`):**
     ```powershell
     python -m src.pipeline --url "https://www.tiktok.com/@username/video/1234567890" --no-browser-profile
     python -m src.pipeline --url "https://www.tiktok.com/@username/video/1234567890" --browser-profile ".browser_profile/custom_edge"
     ```
   - **Chỉ chuẩn bị dữ liệu vào `data/<post_id>/` (tải media, crawl comments & lưu `media_context.json` rồi dừng):**
     ```powershell
     python -m src.pipeline --url "https://www.tiktok.com/@username/video/1234567890" --prepare-only
     ```
   - **Từ thư mục đã chuẩn bị sẵn ở Giai đoạn 3 chế độ 2 — Kiến trúc 3 tầng (`--engine 2` hoặc `--engine hybrid`; thêm `--include-duplicates` nếu muốn tính cả comment lặp vào tỷ lệ `%`, hoặc `--save-chart` để xuất thêm `dashboard.png`):**
     ```powershell
     python -m src.pipeline --input-dir "data/7707163951179549973" --engine 2 --save-chart "outputs/7707163951179549973/dashboard.png"
     ```
   - **Chạy trên CPU với lượng tử hóa INT8 hoặc tùy chỉnh ngưỡng bỏ qua Deep Learning cho ngôn ngữ thiểu số:**
     ```powershell
     python -m src.pipeline --input-dir "data/7707163951179549973" --device cpu --cpu-quantize --min-dl-lang-count 5
     ```
   - **Chạy Giai đoạn 3 chế độ 1 — Thuần Classical ML (`--engine 1` hoặc `--engine classical` — 0% Deep Learning; thêm `--full-models` nếu muốn chạy đủ 10+1 mô hình thay vì Core Top-5 + Ensemble):**
     ```powershell
     python -m src.pipeline --input-dir "data/7707163951179549973" --engine 1
     ```
   - **Huấn luyện lại cache Classical ML v4 (4 họ thuật toán + Smart OOF Meta-Ensemble + 6+1 ML Emotion) cho VI/EN (hoặc truyền `--retrain-ml` ngay khi chạy pipeline):**
     ```powershell
     python -m src.models.classical_ml --lang vi en --retrain
     ```
   - **Chạy kèm đối chiếu AI Giai đoạn 4 (`--ai-audit`; mặc định `--audit-scope uncertain` lọc thông minh và đọc/ghi `audit_cache.json`; thêm `--no-audit-cache` nếu muốn chấm lại từ đầu):**
     ```powershell
     python -m src.pipeline --input-dir "data/7707163951179549973" --ai-audit --audit-scope uncertain
     ```
   - **Tất cả cờ CLI bổ sung khác:** `--no-audio`, `--skip-media`, `--reanalyze-media`, `--no-ai-audit` / `--skip-audit`, `--audit-limit`, `--no-audit-cache`, `--max-comments` (`500`), `--max-replies-per-comment` (`3`), `--deduplicate-stats` (mặc định), `--device` (`auto` | `cuda` | `mps` | `cpu` | `cpu_int8`), `--cpu-quantize`, `--min-dl-lang-count` (`5`), `--ollama-url`, `--ollama-model` (`gemma4-e2b-opt`), `--whisper-model` (`small`), `--visobert-model`, `--phobert-model`, `--emotion-model`, `--en-sentiment-model`, `--en-emotion-model`, `--data-dir` (`data`), `--output` (`outputs`). Xem bảng đầy đủ trong [ARCHITECTURE_AND_DATA_GUIDE.md](ARCHITECTURE_AND_DATA_GUIDE.md#6-bảng-tra-cứu-tham-số-cấu-hình--vận-hành-mainipynb--cli).
