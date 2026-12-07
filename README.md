# Hệ thống Phân tích Cảm xúc TikTok Song ngữ (Tiếng Việt & Tiếng Anh)

Hệ thống **Sentiment Analysis** kết hợp AI **Gemma 4 E2B** (ưu tiên Ollama cục bộ, tự động dự phòng Google Gemini API qua `.env`) giúp đọc ngữ cảnh video/ảnh ở **Đầu vào** (tùy chọn) và **đối chiếu & so sánh độc lập** kết quả **Đầu ra** (tùy chọn — giữ nguyên kết quả thực tế Giai đoạn 3); toàn bộ lõi phân tích ở giữa dùng **NLP (`underthesea`) + 5 họ Classical Machine Learning v3** (mặc định chạy **5 đại diện cho 5 họ + Smart Meta-Ensemble** để gọn và nhanh, hoặc bật `--full-models` để chạy đủ 10+1 mô hình: `LinearSVC`/`NBSVM`/`RBF-SVM`, `NB`/`CNB`, `LR`/`Ridge`/`SGD`, `RF`/`HistGB`) + **Deep Learning chuyên biệt (`PhoBERT`, `ViSoBERT`, `Twitter-RoBERTa`)** với tổ hợp **Confidence-Weighted Ensemble** (`_branch_weight`, chuẩn hóa xác suất trước 4 luật ngữ cảnh/cảm xúc) cho cả **Tiếng Việt** và **Tiếng Anh**, hỗ trợ chạy linh hoạt qua `--engine hybrid` (mặc định) hoặc `--engine classical` (thuần Classical ML, không nạp PyTorch/Transformers).

## Cấu trúc thư mục

```text
Sentiment-Analysis/
├── AI_Local/gemma4-e2b/             # Docker Compose + Modelfile Ollama (gemma4-e2b-opt)
├── data/                            # Gói dữ liệu chuẩn bị đầu vào theo từng bài đăng
│   └── <post_id>/                   # Tự tạo theo từng link TikTok: video.mp4 (hoặc images/slide_XX.jpg), metadata.json, raw_comments.csv (11 cột gồm reply_id & parent_comment_id), media_context.json
├── outputs/                         # Kết quả cuối cùng sau xử lý theo từng lượt chạy (tối đa 9 tệp)
│   └── <run_name>/
│       ├── report.html              # Báo cáo tương tác tự chứa (Luồng 4 giai đoạn, 5 họ ML, Ma trận đồng thuận, Comment X-Ray khớp STT 1–1)
│       ├── final_results.csv        # Bảng kết quả dễ đọc cho người xem (12 cột lõi hoặc 16 cột khi bật AI Audit; tiêu đề song ngữ 2 dòng Anh–Việt, sắp bình luận gốc theo lượt thích giảm dần & nhóm trả lời dưới cha)
│       ├── detailed_model_outputs.csv # Chi tiết kỹ thuật, comment_id/reply_id, ngữ cảnh video, xác suất & dự đoán từng mô hình đang chạy (khớp STT 1–1 với final_results.csv)
│       ├── filtered_noise.csv       # Tách riêng bình luận nhiễu kèm giải thích tiếng Việt (9 cột; tiêu đề song ngữ 2 dòng Anh–Việt)
│       ├── model_comparison.csv     # Bảng so sánh 5 họ Classical ML, Lexicon, Deep Learning & Ensemble kèm timing riêng từng mô hình
│       ├── report.json              # Báo cáo tổng hợp JSON gọn (ai_config, pipeline_stages, ngữ cảnh media, thống kê & so sánh mô hình)
│       ├── dashboard_overview.png   # Biểu đồ 2x2 tổng quan khán giả (Polarity, 7 cảm xúc, bám sát video, từ khóa TF-IDF)
│       ├── dashboard_models.png     # Biểu đồ 2x2 phân tích & giải thích 5 họ mô hình (Dự đoán, Benchmark F1, Tốc độ, Top Features)
│       └── dashboard.png            # Biểu đồ 2x2 tổng hợp gộp (tệp thứ 9 — sinh khi truyền `--save-chart` hoặc gọi `plot_sentiment_dashboard()`)
├── models/classical_ml/             # Cache mô hình Classical ML (v3) tách riêng vi/ và en/
├── src/
│   ├── __init__.py
│   ├── ingestion/                   # Chuẩn bị dữ liệu: Tải video/ảnh Photo Mode (HTTP + Edge), crawl comment + reply (profile lưu phiên .browser_profile/tiktok_edge, tự đóng modal đăng nhập, cuộn early-exit; mặc định 500 comment, 3 reply/comment)
│   │   └── tiktok_collector.py
│   ├── preprocessing/               # Giai đoạn 2: Lọc nhiễu bảo vệ thực thể video, nhận diện VI/EN, underthesea & TF-IDF ngữ cảnh
│   │   └── text_cleaner.py
│   ├── models/                      # Các mô hình AI, Classical ML v3 & Deep Learning
│   │   ├── llm_client.py            # Dual-provider AI Client: ưu tiên Local Ollama (gemma4-e2b-opt), tự động fallback chuỗi 6 model Google Gemini API & hot-reload .env
│   │   ├── media_context.py         # Chuẩn bị ngữ cảnh (Giai đoạn 1): Gemma 4 E2B / Gemini + Whisper -> lưu/nạp data/<post_id>/media_context.json
│   │   ├── classical_ml.py          # Classical ML v3 (Word+Char TF-IDF + 15 Social Features; 3 biến thể SVM, NB/CNB, LR/Ridge/SGD, RF/HistGB + Smart Meta-Ensemble) + Bilingual Lexicon + CLI benchmark
│   │   ├── sentiment_engine.py      # Dual-mode Hybrid/Classical: Confidence-Weighted Ensemble (_branch_weight), chuẩn hóa xác suất trước 4 luật ngữ cảnh/cảm xúc, compute_polarity_score() tách dải NEG<=-0.16 | NEU in [-0.14,0.14] | POS>=0.16
│   │   └── gemma_auditor.py         # Giai đoạn 4 (mặc định tắt): AI đối chiếu & so sánh độc lập (không thay đổi kết quả GĐ 3)
│   ├── visualization.py             # Vẽ dashboard_overview.png, dashboard_models.png & dashboard.png: tự động chuyển sang biểu đồ tỷ lệ (%) khi AI Audit chấm tập con (0 < gemma_total < total_valid)
│   ├── report_html.py               # Sinh báo cáo HTML tương tác tự chứa report.html (Live Pipeline Funnel, 5 họ ML, Ma trận đồng thuận, Comment X-Ray sắp theo cha–con khớp STT 1–1)
│   └── pipeline.py                  # Điều phối End-to-End: chọn mẫu đối chiếu thông minh (_select_smart_audit_indices, mặc định audit_scope="uncertain"), deduplicate_stats=True, xuất 8 tệp tự động (+ dashboard.png qua --save-chart)
├── main.ipynb                       # Notebook chạy trọn gói (Link TikTok hoặc Thư mục đã chuẩn bị sẵn; Giai đoạn 4 mặc định tắt)
├── .env                             # (Tùy chọn, bỏ qua trong .gitignore) Cấu hình GEMINI_API_KEY / GEMINI_MODEL / GEMINI_FALLBACK_MODELS dự phòng
└── requirements.txt                 # Thư viện Python (24 gói, gồm python-dotenv>=1.0.0, scipy>=1.11.0, hf_xet>=1.8.0; .browser_profile/ được bỏ qua trong .gitignore)
```

## Tài liệu chi tiết

- [SETUP_LOCAL_AI.md](SETUP_LOCAL_AI.md): Hướng dẫn cài đặt chi tiết **Local AI (`Gemma 4 E2B` qua Docker Ollama)** tối ưu 4 GB VRAM, cấu hình **Google Gemini API Fallback & `.env`**, phiên trình duyệt `.browser_profile/tiktok_edge`, và môi trường `hand_env`.
- [ARCHITECTURE_AND_DATA_GUIDE.md](ARCHITECTURE_AND_DATA_GUIDE.md): Giải thích toàn bộ cấu trúc mã nguồn (bao gồm `src/models/llm_client.py`), luồng hoạt động End-to-End và từ điển đầy đủ các cột CSV/JSON/HTML/Dashboard (9 tệp đầu ra).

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
2. Mở [main.ipynb](main.ipynb), chọn nguồn đầu vào (**`1. Link TikTok`** để chuẩn bị dữ liệu vào `data/<post_id>/`, hoặc **`2. Thư mục đã chuẩn bị sẵn`** `data/<post_id>/` — tự nạp lại `media_context.json`), thiết lập `FULL_MODELS` (`False` mặc định: 5 đại diện + Ensemble; `True`: đủ 10+1 mô hình) cùng các mặc định thu thập/thống kê (`INPUT_MODE = None`, `RUN_MEDIA_ANALYSIS = True`, `FORCE_REANALYZE_MEDIA = False`, `PREPARE_ONLY = False`, `ENGINE_MODE = None`, `RETRAIN_ML = False`, `RUN_AI_AUDIT = None`, `AUDIT_SCOPE = None`, `ENABLE_AUDIO = True`, `AUDIT_LIMIT = None`, `MAX_COMMENTS = 500`, `INCLUDE_REPLIES = True`, `MAX_REPLIES_PER_COMMENT = 3`, `DEDUPLICATE_STATS = True`, `CRAWL_USE_PERSISTENT_PROFILE = True`) rồi chọn ngay trong hộp thoại tương tác:
   - **Giai đoạn 3:** `1` (**ML truyền thống** — Classical ML v3 + Lexicon, 0% Deep Learning) hoặc `2` (**Hybrid hiện tại** — ML v3 + Deep Learning, mặc định).
   - **Giai đoạn 4:** `y/N` (mặc định `N` — chọn có chạy **AI đối chiếu & so sánh độc lập** giữ nguyên kết quả GĐ 3 hay không, và phạm vi `1. Lọc thông minh (uncertain, mặc định)` / `2. Toàn bộ (all)` — notebook hỏi cho cả Nguồn 1 và Nguồn 2).
   - Sau khi chạy xong, hệ thống xuất **8 tệp tự động** ra `outputs/<run_name>/` (`report.html`, `final_results.csv`, `detailed_model_outputs.csv`, `filtered_noise.csv`, `model_comparison.csv`, `report.json`, `dashboard_overview.png`, `dashboard_models.png`) và hỗ trợ tệp thứ 9 `dashboard.png` (qua `--save-chart` hoặc `plot_sentiment_dashboard()`). Mở trực tiếp `outputs/<run_name>/report.html` bằng trình duyệt (hoặc bấm link ngay dưới Cell 2) để xem luồng pipeline, bảng so sánh 5 họ mô hình và Comment X-Ray.
3. Hoặc chạy bằng CLI (`python -m src.pipeline`):
   - **Từ Link TikTok (mặc định lưu phiên Edge tại `.browser_profile/tiktok_edge`, crawl tối đa 500 comment, 3 reply/comment, loại trùng lặp khi thống kê; Giai đoạn 4 mặc định tắt):**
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
   - **Từ thư mục đã chuẩn bị sẵn ở Giai đoạn 3 chế độ 2 — Hybrid mặc định (`--engine 2` hoặc `--engine hybrid`; thêm `--include-duplicates` nếu muốn tính cả comment lặp vào tỷ lệ `%`, hoặc `--save-chart` để xuất thêm `dashboard.png`):**
     ```powershell
     python -m src.pipeline --input-dir "data/7707163951179549973" --engine 2 --save-chart "outputs/7707163951179549973/dashboard.png"
     ```
   - **Chạy Giai đoạn 3 chế độ 1 — Thuần ML truyền thống (`--engine 1` hoặc `--engine classical` — 0% Deep Learning; thêm `--full-models` nếu muốn chạy đủ 10+1 mô hình thay vì 5 đại diện + Ensemble):**
     ```powershell
     python -m src.pipeline --input-dir "data/7707163951179549973" --engine 1
     ```
   - **Huấn luyện lại cache Classical ML v3 (5 họ ML cổ điển + OOF Meta-Ensemble + 6 ML Emotion) cho VI/EN (hoặc truyền `--retrain-ml` ngay khi chạy pipeline):**
     ```powershell
     python -m src.models.classical_ml --lang vi en --retrain
     ```
   - **Chạy kèm đối chiếu AI Giai đoạn 4 (`--ai-audit`; mặc định `--audit-scope uncertain` lọc thông minh các ca bất đồng/mỉa mai/top like, hoặc đổi sang `--audit-scope all` để chấm toàn bộ; có thể chỉ định `--gemini-model` / `--env-file` khi dùng Gemini API fallback):**
     ```powershell
     python -m src.pipeline --input-dir "data/7707163951179549973" --ai-audit --audit-scope uncertain
     ```
   - **Tất cả cờ CLI bổ sung khác:** `--no-audio`, `--skip-media`, `--reanalyze-media`, `--no-ai-audit` / `--skip-audit`, `--audit-limit`, `--max-comments` (`500`), `--max-replies-per-comment` (`3`), `--deduplicate-stats` (mặc định), `--device` (`cpu` | `cuda` | `auto`), `--ollama-url`, `--ollama-model` (`gemma4-e2b-opt`), `--whisper-model` (`small`), `--visobert-model`, `--phobert-model`, `--emotion-model`, `--en-sentiment-model`, `--en-emotion-model`, `--data-dir` (`data`), `--output` (`outputs`). Xem bảng đầy đủ trong [ARCHITECTURE_AND_DATA_GUIDE.md](ARCHITECTURE_AND_DATA_GUIDE.md#6-bảng-tra-cứu-tham-số-cấu-hình--vận-hành-mainipynb--cli).
