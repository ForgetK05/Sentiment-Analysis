# Hướng dẫn Cài đặt & Vận hành Local AI Chi tiết (`Gemma 4 E2B` + `hand_env`)

Tài liệu này hướng dẫn từng bước từ máy trắng để thiết lập, kiểm thử và vận hành toàn bộ hệ thống **AI cục bộ (Local AI)** của dự án **Sentiment Analysis TikTok Song ngữ (`vi` / `en`)** trên Windows 10/11:
- **Mô hình VLM/LLM đa phương thức (`Gemma 4 E2B` — `gemma4-e2b-opt`):** Chạy qua **Docker Ollama** (hoặc Ollama Native), tối ưu cho GPU giới hạn **4 GB VRAM** (như NVIDIA GeForce RTX 3050 Laptop); hỗ trợ tự động dự phòng sang Google Gemini API qua tệp `.env`.
- **Môi trường Python (`hand_env`, Python 3.12):** Chạy **Faster-Whisper**, **PyAV**, **Underthesea**, **Scikit-learn (Classical ML v4)** và tối đa **5 mô hình Transformer (`PhoBERT` / `ViSoBERT` / `RoBERTa`)**, tự động thích ứng phần cứng đa nền tảng qua `src/runtime_profile.py` (`CUDA FP16 + sequential offload` trên GPU 3–5.99 GB VRAM, `MPS`, hoặc `CPU` với tùy chọn lượng tử hóa INT8 `--cpu-quantize`).

> **Lợi ích khi chạy 100% Local AI:** Không tốn chi phí API đám mây, không gửi video hay dữ liệu bình luận ra bên ngoài, và tận dụng mô hình đa phương thức đọc hiểu đồng thời **khung hình video/ảnh, chữ trên màn hình, lời thoại và văn bản bình luận song ngữ**.

---

## Mục lục

- [Tổng quan hệ sinh thái mô hình AI/ML cục bộ & Chu kỳ tài nguyên](#tổng-quan-hệ-sinh-thái-mô-hình-aiml-cục-bộ--chu-kỳ-tài-nguyên)
- [1. Yêu cầu phần cứng & Cài đặt phần mềm tiên quyết](#1-yêu-cầu-phần-cứng--cài-đặt-phần-mềm-tiên-quyết)
- [2. Cài đặt Local AI `Gemma 4 E2B` qua Docker Ollama (Khuyến nghị)](#2-cài-đặt-local-ai-gemma-4-e2b-qua-docker-ollama-khuyến-nghị)
  - [2.5. Cấu hình Google Gemini API Fallback & Tệp `.env` (Tự động dự phòng)](#25-cấu-hình-google-gemini-api-fallback--tệp-env-tự-động-dự-phòng)
- [3. Thiết lập môi trường Python (`hand_env`), Jupyter Kernel & Cache cục bộ](#3-thiết-lập-môi-trường-python-hand_env-jupyter-kernel--cache-cục-bộ)
- [4. Quy trình kiểm thử 5 tầng (Verification Checklist)](#4-quy-trình-kiểm-thử-5-tầng-verification-checklist)
- [5. Tùy chỉnh theo cấu hình phần cứng & Tham số vận hành Pipeline](#5-tùy-chỉnh-theo-cấu-hình-phần-cứng--tham-số-vận-hành-pipeline)
- [6. Vận hành hằng ngày, Bảo trì & Khắc phục lỗi thường gặp (Troubleshooting)](#6-vận-hành-hằng-ngày-bảo-trì--khắc-phục-lỗi-thường-gặp-troubleshooting)

---

## Tổng quan hệ sinh thái mô hình AI/ML cục bộ & Chu kỳ tài nguyên

### Toàn bộ các mô hình chạy cục bộ trong dự án

| Giai đoạn | Thành phần / Mã mô hình | Luồng dữ liệu (`Đầu vào → Đầu ra`) | Thiết bị chạy | Vị trí lưu trữ cục bộ |
| :--- | :--- | :--- | :--- | :--- |
| **Giai đoạn 0** (Chuẩn bị dữ liệu) | `yt-dlp` + `Playwright` (`msedge` / `chrome`) | Link TikTok (hoặc thư mục cục bộ) → `video.mp4` / `images/`, `metadata.json`, `raw_comments.csv` | **CPU + Trình duyệt** | `data/<post_id>/` & `.browser_profile/tiktok_edge` |
| **Giai đoạn 1** (AI Đầu vào) | `gemma4-e2b-opt` (từ `gemma4:e2b`, fallback Google Gemini API) | `8–16` khung hình video thích ứng (`512px`/`448px`; tối đa `24` khung với Gemini API) hoặc ảnh Photo Mode `768px` + `caption` + transcript Whisper → `media_context.json` (17 trường) | **GPU (4 GB VRAM)** *(hoặc Google API)* | `AI_Local/gemma4-e2b/ollama_models/` (~4.27 GB) & `data/<post_id>/media_context.json` |
| **Giai đoạn 1** (ASR) | `Faster-Whisper` (`small`) + `PyAV` | Luồng audio từ `video.mp4` (`16 kHz mono`) → lời thoại kèm mốc thời gian `[MM:SS-MM:SS]` | **CUDA (`int8_float16`)** hoặc **CPU (`int8`)** theo `RuntimeProfile` | Cache HuggingFace (`%USERPROFILE%\.cache\huggingface` hoặc `HF_HOME`) |
| **Giai đoạn 2** (NLP & Lọc nhiễu) | `underthesea` + Bộ lọc 7 tầng + `TF-IDF` ngữ cảnh | `raw_comments.csv` + `media_context.json` → tập hợp lệ (`vi`/`en` có `is_on_topic`) + nhánh nhiễu | **CPU + RAM** | Chạy trực tiếp trong bộ nhớ |
| **Giai đoạn 3A** (ML cổ điển v4) | **Classical ML v4** (**4 họ thuật toán**; Core Top-5 `LR`/`Ridge`/`SGD`/`LinearSVC`/`NBSVM` + `ml_ensemble`; `--full-models` đủ 10+1 & 6+1) | Tập hợp lệ `vi`/`en` → xác suất `POS/NEU/NEG` & nhãn mô hình ML + Từ điển song ngữ (xem [STAGE3_DEEP_DIVE.md](STAGE3_DEEP_DIVE.md)) | **CPU + RAM** | `models/classical_ml/vi/` (~101.6 MB) & `models/classical_ml/en/` (~134.3 MB) |
| **Giai đoạn 3B** (DL Tiếng Việt) | `5CD-AI/Vietnamese-Sentiment-visobert`, `wonrax/phobert-base-vietnamese-sentiment`, `visolex/phobert-emotion` | Tập `vi` (`≥ 5` câu) → xác suất cực tính & 7 cung bậc cảm xúc (`max_length=256`) | **CUDA FP16 + sequential offload** / **MPS** / **CPU (INT8)** theo `RuntimeProfile` | Cache HuggingFace |
| **Giai đoạn 3B** (DL Tiếng Anh) | `cardiffnlp/twitter-roberta-base-sentiment-latest`, `j-hartmann/emotion-english-distilroberta-base` | Tập `en` (`≥ 5` câu) → xác suất cực tính & 7 cung bậc cảm xúc | **CUDA FP16 + sequential offload** / **MPS** / **CPU (INT8)** theo `RuntimeProfile` | Cache HuggingFace |
| **Giai đoạn 4** (AI Đầu ra — Tắt mặc định) | `gemma4-e2b-opt` *(tự fallback Google Gemini API nếu Ollama tắt)* | Kết quả GĐ 3 + `media_context.json` → `ai_*` (giữ nguyên GĐ 3), `model_comparison`, `ai_audit_verdict` | **GPU (4 GB VRAM)** *(hoặc Google API)* | `AI_Local/gemma4-e2b/ollama_models/` & `data/<post_id>/audit_cache.json` |
| **Giai đoạn 5** (Xuất & Trực quan hóa) | `_export_outputs()` + `visualization.py` + `report_html.py` | Toàn bộ dữ liệu `GĐ 0 → GĐ 4` → `report.html`, 4 CSV, `report.json`, 2–3 PNG Dashboard | **CPU + RAM** | `outputs/<run_name>/` |

*(Xem giải phẫu chi tiết từng giai đoạn & từ điển toàn bộ tệp đầu vào/đầu ra tại [ARCHITECTURE_AND_DATA_GUIDE.md](ARCHITECTURE_AND_DATA_GUIDE.md).)*

### Chu kỳ luân chuyển tài nguyên GPU 4 GB ↔ CPU/RAM (`RuntimeProfile`)

```mermaid
flowchart LR
    S0["Giai đoạn 0 - Chuẩn bị dữ liệu<br/>yt-dlp + Playwright Edge (.browser_profile)"] --> S1["Pha 1 - Giai đoạn 1<br/>Nạp gemma4-e2b-opt lên GPU 4 GB (hoặc Gemini API)<br/>Faster-Whisper int8_float16/int8"]
    S1 --> UNLOAD["Xả VRAM & RAM tự động<br/>unload_ollama_model(keep_alive=0) + unload_whisper_model()"]
    UNLOAD --> S23["Pha 2 - Giai đoạn 2 & 3<br/>CPU: underthesea + Classical ML v4 (.joblib)<br/>GPU (FP16 sequential offload) hoặc CPU/INT8: Transformer"]
    S23 --> S4["Pha 3 - Giai đoạn 4 (Tùy chọn --ai-audit)<br/>Nạp lại gemma4-e2b-opt (hoặc đọc audit_cache.json)<br/>Đối chiếu lô 8–20 câu"]
    S4 --> S5["Giai đoạn 5<br/>Xuất 8 tệp tự động (+ dashboard.png)"]
```

---

## 1. Yêu cầu phần cứng & Cài đặt phần mềm tiên quyết

### 1.1. Cấu hình phần cứng theo mức

| Thành phần | Cấu hình tối thiểu (4 GB VRAM) | Cấu hình khuyến nghị | Chế độ chỉ CPU (Không GPU NVIDIA) |
| :--- | :--- | :--- | :--- |
| **Hệ điều hành** | Windows 10/11 (64-bit) | Windows 11 (64-bit) | Windows 10/11 (64-bit) |
| **GPU** | NVIDIA hỗ trợ CUDA, **4 GB VRAM** (đã kiểm chứng trên RTX 3050 Laptop 4 GB) | NVIDIA **6–8 GB+ VRAM** | Không bắt buộc |
| **RAM hệ thống** | **16 GB RAM** | **24–32 GB RAM** | **16–32 GB RAM** |
| **CPU** | 6–8 nhân (x86_64) | 8+ nhân | 8+ nhân |
| **Dung lượng ổ đĩa trống** | **15–20 GB** | **25+ GB** (SSD) | **15–20 GB** |

**Phân bổ dung lượng ổ đĩa ước tính:**
- Image Docker `ollama/ollama:latest` + tầng WSL2 Docker: **~4–6 GB**.
- Trọng số `gemma4:e2b` trong `AI_Local/gemma4-e2b/ollama_models/`: **~4.27 GB** (gồm 3 blob chính ~3.34 GB + ~941 MB + ~93 MB; tạo `gemma4-e2b-opt` dùng chung blob nên hầu như không tăng dung lượng).
- Bộ thư viện `hand_env` (`torch`, `transformers`, `opencv-python`, `playwright`, `faster-whisper`...): **~3–4 GB**.
- Cache `Faster-Whisper small`, 5 mô hình HuggingFace và bộ cache tách lớp v4 `models/classical_ml/` (`vi/` gồm `polarity_core.joblib` ~14.6 MB + `polarity_extended.joblib` ~71.1 MB + `emotion_ml_model.joblib` ~15.9 MB; `en/` gồm `polarity_core.joblib` ~16.0 MB + `polarity_extended.joblib` ~86.6 MB + `emotion_ml_model.joblib` ~31.7 MB — tổng ~236 MB): **~3.5–4.5 GB**.
- Báo cáo tương tác `report.html` do `src/report_html.py` sinh ra hoạt động **100% offline** (không cần tải thư viện ngoài từ CDN).

---

### 1.2. Cài đặt và kiểm chứng từng phần mềm tiên quyết

#### Bước A — Kiểm tra NVIDIA GPU Driver
1. Cài driver NVIDIA bản mới nhất (Game Ready hoặc Studio Driver) từ trang chủ NVIDIA.
2. Mở **PowerShell** và kiểm tra:
   ```powershell
   nvidia-smi
   ```
   Phải hiển thị bảng thông tin card đồ họa, dung lượng VRAM (ví dụ `4096MiB`) và phiên bản CUDA hỗ trợ.

#### Bước B — Bật WSL 2 (Windows Subsystem for Linux 2)
Docker Desktop dùng WSL 2 để cấp quyền GPU NVIDIA vào container mà không cần cấu hình phức tạp.
1. Mở **PowerShell (Run as Administrator)** và kiểm tra trạng thái WSL:
   ```powershell
   wsl --status
   ```
   Nếu chưa bật WSL 2, chạy lệnh cài đặt rồi khởi động lại máy:
   ```powershell
   wsl --install
   ```
2. *(Khuyến nghị cho máy 16 GB RAM)* Tạo tệp `%USERPROFILE%\.wslconfig` để giới hạn RAM mà WSL2/Docker được phép giữ, tránh việc Docker ăn hết RAM của môi trường `hand_env` khi chạy Giai đoạn 2–3:
   ```ini
   [wsl2]
   memory=6GB
   swap=4GB
   ```
   Sau khi lưu tệp `.wslconfig`, chạy `wsl --shutdown` rồi mở lại Docker Desktop để áp dụng.

#### Bước C — Cài đặt Docker Desktop for Windows
1. Tải và cài đặt **Docker Desktop for Windows**.
2. Mở Docker Desktop → **Settings → General** → tích chọn **Use the WSL 2 based engine**.
3. Kiểm tra trong PowerShell:
   ```powershell
   docker --version
   docker compose version
   ```
4. **Lưu ý tránh xung đột cổng `11434`:** Nếu máy bạn đã cài **Ollama phiên bản Windows trực tiếp (Native)** và biểu tượng Ollama đang chạy ở khay hệ thống (System Tray), hãy bấm **Quit Ollama** trước khi bật container Docker để không bị lỗi trùng cổng `11434`.

#### Bước D — Cài đặt Miniconda / Anaconda
1. Cài **Miniconda3** (hoặc **Anaconda3**) cho Windows 64-bit.
2. Mở **Anaconda Prompt** (hoặc chạy `conda init powershell` một lần trong Anaconda Prompt để dùng trực tiếp được lệnh `conda` trong PowerShell/VS Code Terminal).
3. Kiểm tra:
   ```powershell
   conda --version
   ```

#### Bước E — Microsoft Edge & Git
- **Microsoft Edge:** Đã có sẵn trên Windows 10/11 (được `src/ingestion/tiktok_collector.py` gọi qua `channel="msedge"` khi thu thập bình luận TikTok và tải bài đăng Photo Mode).
- **Git (tùy chọn):** Cài sẵn nếu bạn cần clone/cập nhật mã nguồn dự án.

---

## 2. Cài đặt Local AI `Gemma 4 E2B` qua Docker Ollama (Khuyến nghị)

> **Lưu ý quan trọng khi clone từ Git:** Thư mục `AI_Local/` (gồm cấu hình và trọng số `ollama_models/`) không được đẩy lên Git do kích thước lớn. Nếu trên máy bạn **chưa có** thư mục `AI_Local/gemma4-e2b/`, hãy tạo mới theo đúng hướng dẫn mục **2.1** dưới đây. Nếu bạn đã copy sẵn thư mục `AI_Local/gemma4-e2b/` (kèm `ollama_models/`), hãy kiểm tra lại đường dẫn `volumes` trong `docker-compose.yml`.

### 2.1. Tạo thư mục và các tệp cấu hình (`AI_Local/gemma4-e2b/`)

Tạo thư mục lưu cấu hình và trọng số tại gốc dự án:

```powershell
cd E:\A\Sentiment-Analysis
New-Item -ItemType Directory -Force -Path "AI_Local\gemma4-e2b\ollama_models" | Out-Null
```

#### Tệp 1: `AI_Local/gemma4-e2b/docker-compose.yml`

Nội dung chuẩn đang dùng trong dự án:

```yaml
services:
  ollama:
    image: ollama/ollama:latest
    container_name: gemma4-e2b
    restart: unless-stopped
    ports:
      - "11434:11434"
    volumes:
      # Lưu toàn bộ trọng số model (~4.27GB) trực tiếp tại thư mục dự án (đường dẫn tương đối di động)
      - ./ollama_models:/root/.ollama
      # Gắn file cấu hình tối ưu vào container
      - ./Modelfile:/Modelfile
    environment:
      # Tối ưu bộ nhớ cho card 4GB VRAM (giảm ~40% dung lượng KV Cache khi nạp ảnh/video)
      - OLLAMA_FLASH_ATTENTION=1
      - OLLAMA_KV_CACHE_TYPE=q8_0
      # Chỉ nạp tối đa 1 model vào VRAM cùng lúc để tránh tràn bộ nhớ
      - OLLAMA_MAX_LOADED_MODELS=1
      # Giữ model trên VRAM trong 10 phút sau mỗi lần gọi API
      - OLLAMA_KEEP_ALIVE=10m
      # Mở quyền truy cập API cho các ứng dụng hoặc script Python bên ngoài
      - OLLAMA_HOST=0.0.0.0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

> **Khi chuyển dự án sang thư mục hoặc ổ đĩa khác:** Cấu hình mặc định trong `docker-compose.yml` đã dùng đường dẫn tương đối (`./ollama_models` và `./Modelfile`) nên chỉ cần giữ nguyên cấu trúc thư mục `AI_Local/gemma4-e2b/` và chạy `docker compose up -d` tại đó. (Nếu muốn lưu trọng số ở ổ đĩa riêng, bạn vẫn có thể thay bằng đường dẫn tuyệt đối dạng `D:/Projects/.../ollama_models:/root/.ollama`).

**Ý nghĩa 5 biến môi trường tối ưu 4 GB VRAM:**

| Biến môi trường | Giá trị | Tác dụng kỹ thuật |
| :--- | :--- | :--- |
| `OLLAMA_FLASH_ATTENTION` | `1` | Bật Flash Attention giúp giảm tiêu thụ VRAM khi nạp chuỗi nhiều khung hình ảnh từ video. |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Lượng tử hóa bộ nhớ đệm ngữ cảnh (KV Cache) xuống 8-bit, giảm ~40% dung lượng VRAM ở `num_ctx 16384` mà hầu như không giảm chất lượng. |
| `OLLAMA_MAX_LOADED_MODELS` | `1` | Chỉ cho phép giữ tối đa 1 model trên GPU cùng lúc, ngăn lỗi tràn VRAM. |
| `OLLAMA_KEEP_ALIVE` | `10m` | Giữ model trong VRAM tối đa 10 phút giữa các lô gọi liên tiếp ở Giai đoạn 4. Khi kết thúc Giai đoạn 1, `MediaAnalyzer.unload_ollama_model()` chủ động gửi `keep_alive=0` tới `/api/chat` để xả sạch VRAM ngay lập tức. |
| `OLLAMA_HOST` | `0.0.0.0` | Lắng nghe trên mọi giao diện mạng trong container để Python ở host gọi qua `http://localhost:11434`. |

#### Tệp 2: `AI_Local/gemma4-e2b/Modelfile`

Nội dung chuẩn đang dùng trong dự án:

```dockerfile
FROM gemma4:e2b

# Mở rộng ngữ cảnh từ 4K mặc định lên 16K tokens (đủ sức chứa chuỗi khung hình video + prompt mà không tràn 4GB VRAM)
PARAMETER num_ctx 16384

# Ép nạp 100% các lớp mạng lên GPU rời
PARAMETER num_gpu 99

# Tham số sinh văn bản chuẩn được Google khuyến nghị cho Gemma 4
PARAMETER temperature 1.0
PARAMETER top_p 0.95
PARAMETER top_k 64
```

**Giải thích tham số `Modelfile` & cách mã Python ghi đè:**
- `num_ctx 16384`: Mở rộng cửa sổ ngữ cảnh từ 4.096 mặc định lên **16.384 tokens** (đủ chứa chuỗi khung hình video thích ứng `8–16` khung `512px` — tự hạ `448px` ở `16` khung trên Local — hoặc lô `4` ảnh `768px` + transcript Whisper + caption + system prompt).
- `num_gpu 99`: Yêu cầu Ollama đẩy tối đa số lớp mạng lên GPU rời.
- `temperature 1.0`, `top_p 0.95`, `top_k 64`: Cấu hình nền khi chat tự do. Khi chạy Pipeline chính, `MediaAnalyzer` (`src/models/media_context.py`) chủ động truyền `temperature=0.1`, `top_p=0.9`, `think=False`, `format=MEDIA_RESPONSE_SCHEMA`, còn `GemmaAuditor` (`src/models/gemma_auditor.py`) truyền `temperature=0.1`, `top_p=0.9`, `think=False`, `format=BATCH_AUDIT_SCHEMA` / `VERDICT_SCHEMA` để ép đầu ra JSON chính xác.

---

### 2.2. Khởi chạy container & Xác nhận GPU Passthrough

Đảm bảo **Docker Desktop** đang mở và chạy ổn định, sau đó mở PowerShell tại `AI_Local\gemma4-e2b`:

```powershell
cd E:\A\Sentiment-Analysis\AI_Local\gemma4-e2b
docker compose up -d
```

Kiểm tra container đã chạy, không báo lỗi khởi động và đã nhìn thấy GPU NVIDIA:

```powershell
docker ps
docker logs --tail 30 gemma4-e2b
docker exec -it gemma4-e2b nvidia-smi
```

**Kết quả đạt yêu cầu:**
- `docker ps` hiển thị container `gemma4-e2b` với trạng thái `Up` và cổng `0.0.0.0:11434->11434/tcp`.
- `docker exec -it gemma4-e2b nvidia-smi` in ra bảng thông tin card GPU NVIDIA của bạn (ví dụ RTX 3050 Laptop 4096MiB).

---

### 2.3. Tải trọng số `gemma4:e2b` và tạo bản tối ưu `gemma4-e2b-opt`

Chạy tuần tự 3 lệnh sau trong PowerShell:

```powershell
# 1. Tải trọng số gốc gemma4:e2b (~4.27 GB, lưu vào thư mục ollama_models/)
docker exec -it gemma4-e2b ollama pull gemma4:e2b

# 2. Tạo bản tùy biến tối ưu 16K context mang tên gemma4-e2b-opt từ /Modelfile
docker exec -it gemma4-e2b ollama create gemma4-e2b-opt -f /Modelfile

# 3. Xác nhận danh sách mô hình đã sẵn sàng
docker exec -it gemma4-e2b ollama list
```

> **Lưu ý:**
> - Nếu trong `AI_Local/gemma4-e2b/ollama_models/` đã có sẵn trọng số copy từ trước, lệnh `ollama pull gemma4:e2b` sẽ kiểm tra checksum rất nhanh mà không tải lại từ đầu; lệnh `ollama list` phải hiển thị cả `gemma4:e2b` và `gemma4-e2b-opt:latest`.
> - Nếu bạn có chỉnh sửa bất kỳ tham số nào trong `Modelfile` về sau, chỉ cần chạy lại bước 2 (`docker exec -it gemma4-e2b ollama create gemma4-e2b-opt -f /Modelfile`).

---

### 2.4. Phương án thay thế — Chạy Ollama Native trên Windows (Không dùng Docker)

Nếu máy bạn không cài được Docker Desktop/WSL2, bạn có thể cài **Ollama for Windows** trực tiếp và giữ nguyên cấu hình tối ưu cho dự án:

1. Tải và cài đặt **Ollama for Windows**.
2. Thoát hẳn Ollama ở System Tray (nếu đang chạy), mở PowerShell và thiết lập các biến môi trường giống `docker-compose.yml` (có thể đặt vĩnh viễn cho tài khoản Windows):
   ```powershell
   [Environment]::SetEnvironmentVariable("OLLAMA_MODELS", "E:\A\Sentiment-Analysis\AI_Local\gemma4-e2b\ollama_models\models", "User")
   [Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
   [Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
   [Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "1", "User")
   [Environment]::SetEnvironmentVariable("OLLAMA_KEEP_ALIVE", "10m", "User")
   ```
3. Mở **terminal PowerShell mới** (để nhận biến môi trường mới), khởi chạy dịch vụ Ollama:
   ```powershell
   ollama serve
   ```
4. Ở một cửa sổ PowerShell khác, tải và tạo mô hình tối ưu:
   ```powershell
   ollama pull gemma4:e2b
   ollama create gemma4-e2b-opt -f E:\A\Sentiment-Analysis\AI_Local\gemma4-e2b\Modelfile
   ollama list
   ```
5. Mã nguồn Python kết nối mặc định qua `http://localhost:11434` và model `gemma4-e2b-opt`, nên hoạt động hoàn toàn tương thích với cả 2 chế độ Docker lẫn Native. *(Không bật song song cả Docker lẫn Ollama Native cùng lúc vì sẽ đụng cổng `11434`).*

---

### 2.5. Cấu hình Google Gemini API Fallback & Tệp `.env` (Tự động dự phòng)

Hệ thống tích hợp lớp điều phối `LLMClient` (`src/models/llm_client.py`) cho phép dùng **Local Ollama (`gemma4-e2b-opt`) làm ưu tiên số 1**, nhưng **tự động chuyển sang Google Gemini API** khi Ollama chưa bật, chưa tải model hoặc mất kết nối giữa chừng (chỉ cần cấu hình `.env`).

#### Biến môi trường trong tệp `.env` (tại gốc dự án `e:\A\Sentiment-Analysis\.env`)

```dotenv
# Tùy chọn ghi đè Local Ollama (nếu đổi cổng hoặc model)
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=gemma4-e2b-opt

# Cấu hình Google Gemini API dự phòng khi Local Ollama không chạy
GEMINI_API_KEY=AIzaSy...your_real_key...
GEMINI_MODEL=gemini-2.5-flash
# Tùy chọn ghi đè chuỗi fallback (mặc định dùng chuỗi 6 model bên dưới nếu bỏ trống)
# GEMINI_FALLBACK_MODELS=gemini-2.5-flash,gemini-2.5-flash-lite,gemini-3.5-flash-lite,gemini-3.5-flash,gemini-3.8-flash,gemini-flash-latest
```

- **`GEMINI_API_KEY`** *(hoặc biến dự phòng `GOOGLE_API_KEY`)*: API key lấy từ Google AI Studio. Hệ thống tự bỏ qua các chuỗi giữ chỗ (`your_google_ai_studio_api_key_here`, `your_gemini_api_key_here`, `your_api_key_here`). Tệp `.env` và `.env.local` đã được đưa vào `.gitignore` để tránh lộ khóa lên Git.
- **`GEMINI_MODEL`**: Model ưu tiên đầu tiên khi chạy chế độ Google API (mặc định `gemini-2.5-flash`; có thể ghi đè qua cờ CLI `--gemini-model` hoặc chỉ định file `.env` khác qua `--env-file`).
- **`GEMINI_FALLBACK_MODELS`** *(chuỗi 6 model mặc định — `DEFAULT_GEMINI_FALLBACK_MODELS`)*: Nếu không khai báo trong `.env`, `LLMClient` tự động thử lần lượt theo thứ tự ưu tiên:
  1. `gemini-2.5-flash`
  2. `gemini-2.5-flash-lite`
  3. `gemini-3.5-flash-lite`
  4. `gemini-3.5-flash`
  5. `gemini-3.8-flash`
  6. `gemini-flash-latest`

#### Cơ chế Retry, Fallback theo mã trạng thái HTTP & Batch Size

| Tình huống / Mã HTTP | Hành vi của `LLMClient` (`src/models/llm_client.py`) |
| :--- | :--- |
| **`HTTP 200`** (khi `check_ready`) | Kết nối thành công; nếu phải chuyển sang model dự phòng do `404`, `LLMClient` tự cập nhật `self.gemini_model` sang model khả dụng. |
| **`HTTP 400`, `401`, `403`** | Lỗi xác thực / khóa `GEMINI_API_KEY` không hợp lệ → dừng ngay và báo rõ lỗi kiểm tra khóa trong `.env`. |
| **`HTTP 404`** | Model không tồn tại trên endpoint `/v1beta/models/...` → tự động nhảy sang model kế tiếp trong chuỗi 6 model. Nếu tất cả đều `404`, gọi `/v1beta/models` (`_list_available_gemini_flash_models`) để liệt kê các model Flash đang khả dụng trên API key. |
| **`HTTP 429`, `500`, `502`, `503`, `504`** hoặc `Timeout` / `ConnectionError` | **Retry trên cùng model** với độ trễ lũy tiến `min(8.0, 2**attempt)` giây (hoặc tôn trọng header `Retry-After` giới hạn `[1.0, 8.0]` giây; tối đa `min(max_retries, 2)` lần cho model đầu tiên và `min(max_retries, 1)` lần cho các model dự phòng, với `max_retries=4`). Nếu vẫn lỗi, chuyển sang model kế tiếp trong `_FALLBACKABLE_STATUS_CODES = {404, 429, 500, 502, 503, 504}`. |
| **Chuyển đổi giữa chừng ở runtime** | Nếu đang dùng Local Ollama mà `_call_ollama_chat()` gặp `ConnectionError`, `chat_json_text()` tự kiểm tra Gemini và chuyển sang Google API ngay mà không làm gián đoạn pipeline. |
| **Tối ưu sinh JSON & Batch size** | Đặt `responseMimeType="application/json"`, `responseJsonSchema=schema`, `temperature=0.1`, `topP=0.9`; với dòng `2.5` khi `think=False`, tự gắn `thinkingConfig: {"thinkingBudget": 0}`. Khi chạy Google API ở Giai đoạn 4, `GemmaAuditor.batch_size` tự nâng từ `8` (Local) lên **`20` bình luận/lô**. |

#### Cơ chế `.env` Hot-Reload trong Jupyter (`main.ipynb`)

Hàm `load_project_env()` duy trì tập khóa `_DOTENV_MANAGED_KEYS`: mỗi khi `LLMClient` hoặc `resolve_gemini_api_key()` được gọi lại, hệ thống đọc lại tệp `.env` (qua `python-dotenv` hoặc parser nội bộ), tự động **cập nhật giá trị mới** cho các khóa do `.env` quản lý và **xóa khỏi `os.environ`** những khóa đã bị gỡ khỏi `.env` (nhưng vẫn giữ nguyên biến môi trường hệ thống bên ngoài khi `override=False`). Nhờ vậy, bạn có thể sửa `GEMINI_API_KEY` hoặc `GEMINI_MODEL` trong `.env` và chạy lại cell trong `main.ipynb` **mà không cần khởi động lại Jupyter Kernel**.

---

## 3. Thiết lập môi trường Python (`hand_env`), Jupyter Kernel & Cache cục bộ

### 3.1. Tạo môi trường Conda Python 3.12 và cài `requirements.txt`

Mở **Anaconda Prompt** (hoặc **PowerShell** đã chạy `conda init powershell`) tại thư mục gốc dự án:

```powershell
cd E:\A\Sentiment-Analysis
conda create -n hand_env python=3.12 -y
conda activate hand_env
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Lưu ý về các gói thư viện trong `requirements.txt` (24 gói):**
- `python-dotenv>=1.0.0`: Đọc và hot-reload tệp `.env` phục vụ Google Gemini API Fallback trong Jupyter/CLI (`llm_client.py` cũng có parser nội bộ dự phòng nếu thiếu gói này).
- `scipy>=1.11.0`: Cung cấp cấu trúc ma trận thưa (`scipy.sparse`) để ghép nối Word TF-IDF, Char-WB TF-IDF và 15 Social Features trong Classical ML v4 (chi tiết toán học xem tại [STAGE3_DEEP_DIVE.md](STAGE3_DEEP_DIVE.md)).
- `hf_xet>=1.8.0`: Tăng tốc tải trọng số mô hình HuggingFace qua giao thức Xet Storage (giảm thời gian tải lần đầu cho `PhoBERT`, `ViSoBERT`, `Twitter-RoBERTa`, `Faster-Whisper`).
- `transformers>=4.41.0,<5.0.0` và `huggingface-hub>=0.34.0,<1.0.0` đã được ghim tương thích cho `PhoBERT`, `ViSoBERT` và `Twitter-RoBERTa`.
- Dự án cố tình **không** sử dụng `datasets` / `pyarrow` trong `src/models/classical_ml.py` để tránh lỗi Windows Application Control chặn file DLL `pyarrow._fs`. Không cần cài thêm `pyarrow`.

### 3.2. Đăng ký Jupyter Kernel `hand_env` cho VS Code (`main.ipynb`)

Tệp `requirements.txt` chỉ chứa thư viện chạy pipeline (không kèm `ipykernel`). Để mở và chạy `main.ipynb` bằng kernel `hand_env` trong VS Code / Jupyter:

```powershell
conda activate hand_env
pip install ipykernel
python -m ipykernel install --user --name hand_env --display-name "hand_env"
```

Dự án cũng đã cấu hình sẵn `.vscode/settings.json` trỏ trình quản lý môi trường mặc định sang Conda (`"python-envs.defaultEnvManager": "ms-python.python:conda"`). Khi mở `main.ipynb` trong VS Code, bấm **Select Kernel → Python Environments / Jupyter Kernel → `hand_env` (Python 3.12)**.

### 3.3. Khởi tạo trình duyệt Microsoft Edge & Quản lý phiên đăng nhập (`.browser_profile/tiktok_edge`)

Bước thu thập bình luận TikTok và tải bài đăng Photo Mode (`src/ingestion/tiktok_collector.py`) mở trình duyệt Microsoft Edge qua Playwright (`channel="msedge"`). Chạy lệnh sau trong `hand_env` để đảm bảo driver Playwright đã sẵn sàng:

```powershell
conda activate hand_env
playwright install msedge
```

**Lưu ý về phiên đăng nhập lâu dài tại `.browser_profile/tiktok_edge` & cơ chế crawl bền vững:**
- **Lưu phiên tự động & tách theo kênh (`DEFAULT_BROWSER_PROFILE_DIR` / `_resolve_channel_profile_dir()`):** Mặc định cả CLI lẫn `main.ipynb` (`CRAWL_USE_PERSISTENT_PROFILE = True`) đều chạy Edge với persistent context tại `.browser_profile/tiktok_edge` (tự tách thư mục profile riêng theo từng kênh trình duyệt Edge/Chrome/Chromium để tránh xung đột khóa/token). Khi bạn đăng nhập TikTok hoặc vượt CAPTCHA một lần, cookie và phiên đăng nhập được giữ lại cho các lần crawl sau, hạn chế popup bắt đăng nhập.
- **Tương tác DOM & chống rate-limit:** Trình thu thập tự động đóng modal đăng nhập (`_dismiss_tiktok_login_modal()`), tự bấm mở khung bình luận nếu DOM chưa hiển thị (`_try_open_comments_panel()`), phát hiện CAPTCHA/login chặn (`_has_blocking_captcha_or_login()`), và áp dụng nhịp chờ cuộn tự nhiên `0.85–1.35s` để tôn trọng rate-limit của TikTok.
- **Bảo mật Git:** Thư mục `.browser_profile/` đã được khai báo trong `.gitignore` nên cookie và dữ liệu phiên trình duyệt không bị đẩy lên repository.
- **Tắt lưu phiên hoặc đổi profile:** Nếu muốn chạy phiên ẩn danh tạm thời không dùng cookie đã lưu, truyền `--no-browser-profile` trên CLI (hoặc đặt `CRAWL_USE_PERSISTENT_PROFILE = False` trong `main.ipynb`). Nếu muốn tách riêng nhiều tài khoản/hồ sơ, truyền `--browser-profile ".browser_profile/ten_khac"`.
- **Xử lý khóa profile / đăng xuất:** Không mở đồng thời hai phiên Playwright dùng chung một thư mục `.browser_profile/tiktok_edge`. Nếu muốn xóa phiên đăng nhập cũ để đăng nhập lại từ đầu, đóng hết cửa sổ Edge do Playwright mở rồi xóa thư mục `.browser_profile/tiktok_edge`.

### 3.4. Chuyển cache HuggingFace & Faster-Whisper sang ổ khác *(Tùy chọn nếu ổ `C:` ít trống)*

Mặc định, `transformers`, `huggingface_hub` và `faster-whisper` lưu cache mô hình vào `C:\Users\<TenUser>\.cache\huggingface` (~3–4 GB). Nếu muốn chuyển sang ổ `E:` giống `ollama_models`:

- Đặt biến môi trường vĩnh viễn (áp dụng cho mọi terminal/VS Code mở mới sau đó):
  ```powershell
  New-Item -ItemType Directory -Force -Path "E:\A\Sentiment-Analysis\.hf_cache" | Out-Null
  [Environment]::SetEnvironmentVariable("HF_HOME", "E:\A\Sentiment-Analysis\.hf_cache", "User")
  ```
- Hoặc chỉ đặt tạm trong phiên PowerShell hiện tại:
  ```powershell
  $env:HF_HOME = "E:\A\Sentiment-Analysis\.hf_cache"
  ```

### 3.5. Các thành phần tự động tải & lưu cache ở lần chạy đầu tiên

Ở lần chạy `main.ipynb` hoặc `python -m src.pipeline` đầu tiên (khi có mạng Internet), hệ thống tự động tải và cache cục bộ các thành phần sau (những lần sau tái sử dụng trực tiếp):
1. **Faster-Whisper (`small`, CPU `int8`):** Bóc tách lời thoại đa ngôn ngữ từ video (`enable_audio=True`).
2. **Bộ mô hình Classical ML v4 (`models/classical_ml/vi/` & `en/`):** Tải dữ liệu công khai qua `huggingface_hub` (`h-i-e-u/vietnamese-SA-dataset`, `ura-hcmut/UIT-VSMEC`, `dair-ai/emotion`) và GitHub raw (`cardiffnlp/tweeteval`), huấn luyện **4 họ thuật toán chuẩn** (**10+1 Polarity** & **6+1 Emotion**) và lưu cache tách lớp v4 gồm `polarity_core.joblib` (~14.6–16.0 MB, nạp `< 0.5s`), `polarity_extended.joblib` (chứa `Shared TruncatedSVD(96)`), `emotion_ml_model.joblib` và `benchmark_metrics.json`. Khi chạy mặc định (`full_models=False`), hệ thống chỉ nạp `polarity_core.joblib` để suy luận **Core Top-5 (`LR`, `Ridge`, `SGD`, `LinearSVC`, `NBSVM`) + `ml_ensemble`** (bật `--full-models` để nạp thêm phần mở rộng). Bạn có thể huấn luyện hoặc đồng bộ lại cache độc lập bất kỳ lúc nào bằng:
   ```powershell
   python -m src.models.classical_ml --lang vi en --retrain
   # Hoặc thêm --no-tune để huấn luyện nhanh bằng siêu tham số mặc định
   ```
3. **Bộ mô hình Transformer (`RuntimeProfile` tự thích ứng CUDA/MPS/CPU, tải lười theo ngôn ngữ có ≥ `min_dl_lang_count` = 5 bình luận):**
   - Nhánh `vi`: `5CD-AI/Vietnamese-Sentiment-visobert`, `wonrax/phobert-base-vietnamese-sentiment`, `visolex/phobert-emotion`.
   - Nhánh `en`: `cardiffnlp/twitter-roberta-base-sentiment-latest`, `j-hartmann/emotion-english-distilroberta-base`.

---

## 4. Quy trình kiểm thử 5 tầng (Verification Checklist)

Thực hiện lần lượt 5 tầng dưới đây để chắc chắn toàn hệ thống hoạt động trơn tru trước khi phân tích link TikTok thật.

### Tầng 1 — Kiểm tra REST API của Ollama
```powershell
Invoke-RestMethod http://localhost:11434/api/tags | ConvertTo-Json -Depth 4
```
*Đạt yêu cầu:* JSON trả về có tên model `"gemma4-e2b-opt:latest"` và `"gemma4:e2b"`.

### Tầng 2 — Kiểm tra sinh văn bản & Tỷ lệ nạp GPU
```powershell
docker exec -it gemma4-e2b ollama run gemma4-e2b-opt "Trả lời ngắn gọn 1 câu bằng tiếng Việt: Sentiment Analysis là gì?"
docker exec -it gemma4-e2b ollama ps
```
*Đạt yêu cầu:* Model trả lời nhanh bằng tiếng Việt; trong `ollama ps`, cột `PROCESSOR` hiển thị `100% GPU` (hoặc phần lớn `% GPU`), cột `CONTEXT` hiển thị `16384`.

### Tầng 3 — Kiểm thử API `/api/chat` của `gemma4-e2b-opt`
Chạy nhanh trong PowerShell để kiểm tra `http://localhost:11434/api/chat` phản hồi đúng JSON với `think=false`:
```powershell
$body = '{"model":"gemma4-e2b-opt","stream":false,"think":false,"messages":[{"role":"user","content":"Trả lời 1 câu tiếng Việt: Xin chào!"}]}'
(Invoke-RestMethod -Method Post -Uri http://localhost:11434/api/chat -ContentType "application/json" -Body $body).message.content
```
*Đạt yêu cầu:* Trả về câu chào tiếng Việt mạch lạc trong vài giây.

### Tầng 4 — Kiểm thử thư viện `hand_env` & Kiểm thử đa phương thức Video (`MediaAnalyzer`)
1. Kiểm tra các gói cốt lõi trong `hand_env`:
   ```powershell
   conda activate hand_env
   cd E:\A\Sentiment-Analysis
   python -c "import torch, transformers, faster_whisper, av, cv2, underthesea, sklearn, scipy, dotenv, playwright, yt_dlp; print('OK:', torch.__version__, transformers.__version__)"
   ```
2. Kiểm thử đọc khung hình video + lời thoại Whisper + `gemma4-e2b-opt` (nếu đã có sẵn video `.mp4` bất kỳ trong `data/<post_id>/video.mp4`, thay `<post_id>` tương ứng):
   ```powershell
   python -c "from src.models.media_context import MediaAnalyzer; m = MediaAnalyzer(); res = m.analyze('data/<post_id>/video.mp4'); print(res.chu_de_chinh, '|', res.sac_thai_noi_dung, '| frames:', res.num_frames_used); m.unload_ollama_model()"
   ```

### Tầng 5 — Chạy Smoke Test End-to-End không cần mở trình duyệt TikTok
Chạy thử pipeline bằng một thư mục dữ liệu đã chuẩn bị sẵn `data/<post_id>` (bỏ qua Giai đoạn 1 bằng `--skip-media` và dùng chế độ `--engine classical`, xuất kết quả ra `outputs/smoke_test/`):

```powershell
conda activate hand_env
cd E:\A\Sentiment-Analysis
python -m src.pipeline --input-dir data/<post_id> --engine classical --skip-media --output outputs/smoke_test
```

*Đạt yêu cầu:* Lệnh chạy xong không lỗi, CLI in bảng `TIẾN TRÌNH PIPELINE` gồm **6 mốc (`GĐ 0 — Chuẩn bị dữ liệu` → `GĐ 5`)** và xuất đủ **8 tệp tự động** trong `outputs/smoke_test/`:
`report.html` (mở trực tiếp bằng trình duyệt để xem 4 khu vực: Tổng quan Khán giả, Tiêu biểu & Từ khóa, Comment X-Ray và Kiến trúc 3 Tầng & Pipeline), `final_results.csv`, `detailed_model_outputs.csv`, `filtered_noise.csv`, `model_comparison.csv`, `report.json`, `dashboard_overview.png`, `dashboard_models.png` (và tệp thứ 9 `dashboard.png` nếu truyền thêm `--save-chart outputs/smoke_test/dashboard.png` hoặc gọi `plot_sentiment_dashboard()`).

### Lệnh xả sạch VRAM thủ công (khi cần nhường GPU ngay lập tức)
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:11434/api/chat -ContentType "application/json" -Body '{"model":"gemma4-e2b-opt","keep_alive":0}'
```
Sau khi chạy lệnh trên, kiểm tra lại `docker exec -it gemma4-e2b ollama ps` sẽ thấy danh sách trống (VRAM đã được giải phóng hoàn toàn).

---

## 5. Tùy chỉnh theo cấu hình phần cứng & Tham số vận hành Pipeline

### 5.1. Tinh chỉnh cấu hình theo 3 nhóm máy

| Nhóm phần cứng | Cấu hình Docker / `Modelfile` | Tham số chạy Pipeline (`src.pipeline`) |
| :--- | :--- | :--- |
| **GPU NVIDIA 4 GB VRAM** *(Mặc định dự án)* | Giữ nguyên `docker-compose.yml` (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`) và `Modelfile` (`num_ctx 16384`, `num_gpu 99`). | Dùng **`--device auto`** (mặc định): sau khi `unload_ollama_after_stage1=True` xả Ollama, `RuntimeProfile` tự bật **`CUDA FP16 + sequential offload`** (`batch_size=32`) cho các Transformer GĐ 3 và dùng `int8_float16` cho Whisper. |
| **GPU NVIDIA 6–8 GB+ VRAM** | Có thể tăng `num_ctx` trong `Modelfile` lên `24576` hoặc `32768` nếu video dài, hoặc giữ `16384` để phản hồi nhanh. | Giữ **`--device auto`**: `RuntimeProfile` giữ thẳng các Transformer trên CUDA FP16 (`batch_size=64`, không cần sequential offload) và Whisper chạy `cuda / float16`. |
| **Chỉ CPU (Không có GPU NVIDIA)** | Xóa toàn bộ khối `deploy:` trong `docker-compose.yml`; trong `Modelfile` đổi thành `PARAMETER num_gpu 0` và giảm `PARAMETER num_ctx 8192` để tiết kiệm RAM. | `RuntimeProfile` tự chạy CPU (`--device auto`); có thể bật `--cpu-quantize` (hoặc `--device cpu_int8`) để lượng tử hóa INT8 cho Transformer, và truyền `--audit-limit 20` hoặc giữ GĐ 4 tắt. |

### 5.2. Chạy bằng `main.ipynb` & Bảng tham số CLI (`python -m src.pipeline`)

- **Chạy giao diện Notebook:** Mở `main.ipynb`, chọn kernel `hand_env`, chạy Cell 1 để chọn tương tác (hoặc gán cứng): nguồn đầu vào (`1. Link TikTok` — Giai đoạn 0 Chuẩn bị dữ liệu / `2. Thư mục đã chuẩn bị sẵn`), chế độ Giai đoạn 3 (`ENGINE_MODE`: `1. classical` / `2. hybrid`), phạm vi mô hình (`FULL_MODELS = False` mặc định Core Top-5 + `ml_ensemble`, hoặc `True` đủ 10+1), cấu hình phần cứng & cache (`DEVICE = "auto"`, `MIN_DL_LANG_COUNT = 5`, `CPU_QUANTIZE = False`, `USE_AUDIT_CACHE = True`), và tùy chọn đối chiếu Giai đoạn 4 (`RUN_AI_AUDIT` mặc định hỏi `N`, `AUDIT_SCOPE` mặc định `"uncertain"`), cùng `MAX_COMMENTS = 500`, `MAX_REPLIES_PER_COMMENT = 3`, `DEDUPLICATE_STATS = True`, `CRAWL_USE_PERSISTENT_PROFILE = True`; sau đó chạy tiếp để xem bảng tiến trình, link mở `report.html` và 2 biểu đồ `dashboard_overview.png`, `dashboard_models.png`.
- **Chạy bằng dòng lệnh CLI:**
  ```powershell
  conda activate hand_env
  cd E:\A\Sentiment-Analysis
  python -m src.pipeline --url "https://www.tiktok.com/@username/video/1234567890"
  ```

**Bảng tham số CLI thường dùng liên quan tới Local AI & tài nguyên:**

| Cờ CLI | Mặc định | Ý nghĩa |
| :--- | :--- | :--- |
| `--url` | `None` | Link video hoặc Photo Mode TikTok cần tải & thu thập bình luận. |
| `--input-dir` | `None` | Thư mục cục bộ chứa sẵn file comment/media/`media_context.json` (vd: `data/<post_id>`). |
| `--prepare-only` | `False` | Chỉ chạy **Giai đoạn 0 — Chuẩn bị dữ liệu** (lưu media, comments, `media_context.json` vào `data/<post_id>/`) rồi dừng. |
| `--skip-media` | `False` | Bỏ qua Giai đoạn 1 (không chạy Gemma 4 đọc video/ảnh). |
| `--reanalyze-media` | `False` | Buộc chạy lại Gemma 4 + Whisper ngay cả khi đã có sẵn `media_context.json`. |
| `--engine` | `hybrid` | Chế độ Giai đoạn 3: `1`/`classical` (Classical ML v4 + Từ điển & Luật, 0% DL) hoặc `2`/`hybrid` (Kiến trúc 3 tầng: DL + Classical ML Ensemble v4 + Từ điển & Luật). |
| `--full-models` | `False` | Nạp thêm `polarity_extended.joblib` & `emotion_ml_model.joblib` để chạy đủ **10+1 Polarity & 6+1 Emotion** (mặc định tắt: chỉ chạy Core Top-5 + `ml_ensemble` từ `polarity_core.joblib`). |
| `--retrain-ml` | `False` | Huấn luyện lại cụm mô hình Classical ML v4 (`vi` & `en`) trước khi chạy. |
| `--ollama-url` | `http://localhost:11434` | Địa chỉ API Ollama (hoặc đọc `OLLAMA_URL` từ `.env`; đổi nếu chạy Ollama trên máy khác trong LAN). |
| `--ollama-model` | `gemma4-e2b-opt` | Tên model Ollama dùng ở Giai đoạn 1 và Giai đoạn 4 (hoặc đọc `OLLAMA_MODEL` từ `.env`). |
| `--gemini-model` | `None` (`gemini-2.5-flash`) | Tên model Google Gemini dự phòng khi Ollama tắt (ưu tiên đọc `GEMINI_MODEL` từ `.env` nếu không truyền cờ). |
| `--env-file` | `None` (tự tìm `.env`) | Đường dẫn tới tệp `.env` chứa `GEMINI_API_KEY` và cấu hình fallback (mặc định tìm `.env` ở thư mục hiện tại hoặc gốc dự án). |
| `--whisper-model` | `small` | Kích thước Faster-Whisper (`tiny`, `base`, `small`, `medium`). Dùng `tiny` hoặc `base` nếu RAM hạn chế. |
| `--no-audio` | `False` | Bỏ qua tách âm thanh & Whisper ở Giai đoạn 1. |
| `--device` | `auto` | Thiết bị chạy Transformer ở Giai đoạn 3 (`auto`, `cuda`, `mps`, `cpu`, `cpu_int8`) — mặc định `auto` để `RuntimeProfile` tự tối ưu theo phần cứng. |
| `--cpu-quantize` | `False` | Bật lượng tử hóa động INT8 cho mô hình Transformer khi chạy trên CPU. |
| `--min-dl-lang-count` | `5` | Ngưỡng số bình luận tối thiểu cho mỗi ngôn ngữ (`vi`/`en`) để kích hoạt Deep Learning (nhánh ít hơn tự lùi về Classical ML + `emo_ensemble`). |
| `--ai-audit` / `--no-ai-audit` | `False` (tắt) | Bật hoặc tắt Giai đoạn 4 (dùng Gemma 4 E2B hoặc Gemini API fallback đối chiếu độc lập; `--skip-audit` là bí danh của `--no-ai-audit`). |
| `--audit-scope` | `uncertain` | Phạm vi Giai đoạn 4: `uncertain` (mặc định — lọc thông minh các ca bất đồng/mỉa mai/top like qua `_select_smart_audit_indices()`) hoặc `all` (toàn bộ bình luận hợp lệ). |
| `--audit-limit` | `None` | Giới hạn số bình luận gửi AI thẩm định ở Giai đoạn 4 (`None` = chấm 100% tập đã chọn). |
| `--no-audit-cache` | `False` | Tắt đọc/ghi cache thẩm định AI (`data/<post_id>/audit_cache.json`), buộc gọi lại AI từ đầu. |
| `--max-comments` | `500` | Số bình luận tối đa thu thập qua Playwright Edge (gồm cả reply nếu bật). |
| `--no-replies` / `--max-replies-per-comment` | `False` / `3` | Tắt thu thập bình luận trả lời (reply), hoặc giới hạn số reply tối đa dưới mỗi bình luận chính (mặc định `3`). |
| `--browser-profile` / `--no-browser-profile` | `.browser_profile/tiktok_edge` | Tùy chỉnh thư mục lưu cookie/phiên trình duyệt Edge khi crawl, hoặc dùng `--no-browser-profile` để chạy phiên tạm không lưu cookie. |
| `--deduplicate-stats` / `--include-duplicates` | `True` (bật) | Mặc định loại bình luận copy-paste trùng lặp (`is_duplicate=True`) khỏi bảng thống kê tỷ lệ `%`; truyền `--include-duplicates` để tính cả bình luận lặp. |
| `--headless-crawl` / `--no-crawl-pause` | `False` / `False` | Ẩn trình duyệt hoặc bỏ qua bước dừng nhấn Enter (chú ý TikTok dễ hiện CAPTCHA nếu chạy headless). |
| `--data-dir` / `--output` | `data` / `outputs` | Thư mục lưu dữ liệu thô thu thập và thư mục xuất kết quả. |
| `--save-chart` | `None` | Đường dẫn lưu riêng thêm tệp `dashboard.png` / bản sao biểu đồ tổng hợp (tùy chọn). |

---

## 6. Vận hành hằng ngày, Bảo trì & Khắc phục lỗi thường gặp (Troubleshooting)

### 6.1. Lệnh vận hành & bảo trì hằng ngày

```powershell
# 1. Bật Local AI trước khi mở main.ipynb hoặc chạy pipeline
cd E:\A\Sentiment-Analysis\AI_Local\gemma4-e2b
docker compose up -d

# 2. Xem trạng thái VRAM / model đang nạp
docker exec -it gemma4-e2b ollama ps

# 3. Tắt hẳn container khi làm việc xong (trả lại RAM/VRAM cho Windows)
docker compose down

# 4. Cập nhật phiên bản Ollama image mới nhất (không mất dữ liệu trong ollama_models/)
docker compose pull
docker compose up -d

# 5. Rebuild model gemma4-e2b-opt sau khi sửa Modelfile
docker exec -it gemma4-e2b ollama create gemma4-e2b-opt -f /Modelfile
```

### 6.2. Bảng xử lý 13 lỗi thường gặp

| STT | Hiện tượng / Thông báo lỗi | Nguyên nhân | Cách khắc phục |
| :--- | :--- | :--- | :--- |
| 1 | `ConnectionRefusedError` / `[WinError 10061]` tới `localhost:11434` | Docker Desktop chưa bật hoặc container `gemma4-e2b` chưa khởi chạy. | Mở Docker Desktop, chờ biểu tượng xanh rồi chạy `docker compose up -d` trong `AI_Local\gemma4-e2b`. |
| 2 | `Bind for 0.0.0.0:11434 failed: port is already allocated` | Ứng dụng **Ollama Native trên Windows** đang chạy ngầm và chiếm cổng `11434`. | Bấm chuột phải biểu tượng Ollama ở khay hệ thống (System Tray) chọn **Quit Ollama**, hoặc chạy `Stop-Process -Name "ollama*" -Force`, rồi `docker compose up -d`. |
| 3 | `docker exec -it gemma4-e2b nvidia-smi` báo lỗi không tìm thấy GPU / `could not select device driver "nvidia"` | Docker Desktop chưa bật WSL 2 engine hoặc Driver NVIDIA trên Windows quá cũ. | Cập nhật NVIDIA Driver mới nhất; bật **Use the WSL 2 based engine** trong Docker Desktop → Settings → General; chạy `wsl --update` rồi khởi động lại Docker Desktop. |
| 4 | `404 Client Error: model 'gemma4-e2b-opt' not found` | Đã bật container nhưng chưa tạo model từ `/Modelfile` hoặc trỏ sai thư mục `ollama_models` trong `docker-compose.yml`. | Kiểm tra lại đường dẫn `volumes:` trong `docker-compose.yml`, sau đó chạy `docker exec -it gemma4-e2b ollama pull gemma4:e2b` và `docker exec -it gemma4-e2b ollama create gemma4-e2b-opt -f /Modelfile`. |
| 5 | Chạy Gemma rất chậm, cột `PROCESSOR` trong `ollama ps` hiện tỷ lệ `% CPU` cao | Đang mở game/Chrome nhiều tab ngốn VRAM, hoặc `num_ctx 16384` vượt lượng VRAM trống của GPU 4 GB. | Đóng bớt phần mềm dùng GPU (Chrome/Edge, game, app đồ họa), kiểm tra VRAM trống bằng `nvidia-smi`. Nếu vẫn tràn sang CPU, giảm `PARAMETER num_ctx` trong `Modelfile` xuống `12288` hoặc `8192` rồi chạy lại `ollama create`. |
| 6 | Lỗi `ReadTimeout` quá `180s` ở Giai đoạn 1 hoặc Giai đoạn 4 | Model chạy trên CPU/tràn VRAM hoặc lần nạp đầu tiên từ ổ HDD chậm vượt `timeout=180` giây. | Xác nhận `ollama ps` chạy `100% GPU`; hoặc chạy warm-up bằng `docker exec -it gemma4-e2b ollama run gemma4-e2b-opt "hi"` trước khi chạy pipeline; hoặc truyền `MediaAnalyzer(timeout=300)` / `GemmaAuditor(timeout=300, batch_size=4)`. |
| 7 | Không thấy kernel `hand_env` khi mở `main.ipynb` trong VS Code | Chưa cài `ipykernel` hoặc chưa đăng ký kernel trong `hand_env`. | Chạy `conda activate hand_env`, `pip install ipykernel`, `python -m ipykernel install --user --name hand_env --display-name "hand_env"`, sau đó reload lại cửa sổ VS Code (`Ctrl+Shift+P` → *Developer: Reload Window*). |
| 8 | Playwright báo lỗi thiếu trình duyệt hoặc không mở được Microsoft Edge | Chưa chạy `playwright install msedge` hoặc Edge chưa được cài trên máy. | Chạy `playwright install msedge` trong `hand_env`; kiểm tra Microsoft Edge mở được bình thường trên Windows. |
| 9 | TikTok chặn / hiện CAPTCHA hoặc thu được 0 bình luận khi crawl | Chạy ở chế độ `--headless-crawl` hoặc chưa đóng popup đăng nhập/vượt CAPTCHA lúc tạm dừng. | Giữ `crawl_headless=False`, khi trình duyệt Edge mở lên hãy tự tay đóng popup đăng nhập / giải CAPTCHA (nếu có) và cuộn thử thấy khung bình luận rồi mới quay lại terminal/VS Code nhấn Enter. |
| 10 | Lỗi liên quan tới thiếu `ffmpeg` khi tải video TikTok | Máy Windows chưa cài FFmpeg toàn cục. | Không cần cài thủ công: `src/ingestion/tiktok_collector.py` tự kiểm tra `shutil.which("ffmpeg")` và chuyển sang tải MP4 ghép sẵn (`b[ext=mp4]/best[ext=mp4]/b`), đồng thời `MediaAnalyzer` dùng **PyAV** (`av`) để tách âm thanh trực tiếp. |
| 11 | Chính sách bảo mật Windows chặn DLL `pyarrow._fs` | Windows Application Control chặn file nhị phân của `pyarrow`. | Dự án đã loại bỏ hoàn toàn phụ thuộc `datasets` / `pyarrow` khỏi `src/models/classical_ml.py` và tải trực tiếp CSV/TXT qua `huggingface_hub` và `requests`. Không cài lại `pyarrow`. |
| 12 | Ổ đĩa `C:` bị đầy sau khi chạy Pipeline lần đầu | Thư mục cache mặc định của HuggingFace (`%USERPROFILE%\.cache\huggingface`) và Docker/WSL2 nằm ở ổ `C:`. | Thiết lập biến môi trường `HF_HOME=E:\A\Sentiment-Analysis\.hf_cache` (Mục 3.4) và cấu hình `Docker Desktop → Settings → Resources → Disk image location` chuyển sang ổ đĩa còn nhiều dung lượng trống. |
| 13 | Đang chạy offline nhưng hệ thống tự tải lại dataset `huggingface.co` (lỗi mạng `NameResolutionError`) | Tệp `.joblib` trong `models/classical_ml/{vi,en}/` đang ở phiên bản cũ hoặc thiếu `schema_version = 4` (hoặc thiếu tệp tách lớp `polarity_core.joblib`, `polarity_extended.joblib`, `benchmark_metrics.json`), khiến `load_or_train()` tự chuyển sang retrain lại từ đầu. | Khi có mạng Internet, chạy `python -m src.models.classical_ml --lang vi en --retrain` (hoặc `--lang en --retrain` nếu chỉ lệch nhánh `en`) để đồng bộ trọn bộ `.joblib` v4 + `benchmark_metrics.json` lên đúng `schema_version = 4`. |
