# Phân tích Chuyên sâu Giai đoạn 3: Kiến trúc 3 Tầng, Thuật toán & Cơ sở Toán học

> **Phạm vi tài liệu:** Giải phẫu chi tiết **Giai đoạn 3 — Lõi Phân tích Cảm xúc Song ngữ (`vi` / `en`)**, bao gồm `src/runtime_profile.py`, `src/models/classical_ml.py` (schema **v4**), `src/models/sentiment_engine.py`, cơ chế tổ hợp **Confidence-Weighted Ensemble**, hậu xử lý ngữ cảnh, bảng benchmark v4 thực nghiệm và truy vết số học trên bình luận thực tế.
>
> **Tài liệu liên quan:** [README.md](README.md) • [ARCHITECTURE_AND_DATA_GUIDE.md](ARCHITECTURE_AND_DATA_GUIDE.md) • [SETUP_LOCAL_AI.md](SETUP_LOCAL_AI.md)

---

## Mục lục

1. [Tổng quan Kiến trúc 3 Tầng Giai đoạn 3](#1-tổng-quan-kiến-trúc-3-tầng-giai-đoạn-3)
2. [Feature Engineering cho Classical ML v4 (`FeatureUnion`)](#2-feature-engineering-cho-classical-ml-v4-featureunion)
3. [Giải phẫu Chi tiết Từng Mô hình Classical ML (10+1 Polarity & 6+1 Emotion)](#3-giải-phẫu-chi-tiết-từng-mô-hình-classical-ml-101-polarity--61-emotion)
4. [Cơ chế Smart OOF Meta-Ensemble (`_fit_oof_ensemble`) & Cache v4](#4-cơ-chế-smart-oof-meta-ensemble-_fit_oof_ensemble--cache-v4)
5. [Tập Dữ liệu Huấn luyện & Bảng Benchmark v4 Thực tế (VI & EN)](#5-tập-dữ-liệu-huấn-luyện--bảng-benchmark-v4-thực-tế-vi--en)
6. [Tầng Luật & Từ điển Song ngữ (`BilingualLexiconScorer`)](#6-tầng-luật--từ-điển-song-ngữ-bilinguallexiconscorer)
7. [Tầng Deep Learning (5 Mô hình Transformer Chuyên biệt)](#7-tầng-deep-learning-5-mô-hình-transformer-chuyên-biệt)
8. [Công thức Tổ hợp, Hậu xử lý & Thang điểm](#8-công-thức-tổ-hợp-hậu-xử-lý--thang-điểm)
9. [2 Ví dụ Truy vết Số học Thực tế (1 VI + 1 EN) & Ma trận Hướng dẫn Sử dụng](#9-2-ví-dụ-truy-vết-số-học-thực-tế-1-vi--1-en--ma-trận-hướng-dẫn-sử-dụng)

---

## 1. Tổng quan Kiến trúc 3 Tầng Giai đoạn 3

Giai đoạn 3 (`CommentAnalyzer` trong [`src/models/sentiment_engine.py`](src/models/sentiment_engine.py)) nhận đầu vào là danh sách các `PreprocessedComment` hợp lệ (`is_valid == True`) từ Giai đoạn 2 cùng `media_result` (ngữ cảnh video/ảnh từ Giai đoạn 1). Hệ thống vận hành theo **Kiến trúc 3 Tầng** kết hợp **Dual-Mode** (`hybrid` vs `classical`) và tự động thích ứng phần cứng qua `RuntimeProfile` ([`src/runtime_profile.py`](src/runtime_profile.py)):

1. **Tầng 1 — Deep Learning Chuyên biệt (`--engine hybrid`, mặc định):** Sử dụng tối đa 5 mô hình Transformer (`ViSoBERT`, `PhoBERT-Sentiment`, `PhoBERT-Emotion` cho `vi`; `Twitter-RoBERTa`, `DistilRoBERTa-Emotion` cho `en`).
2. **Tầng 2 — Classical ML Meta-Ensemble v4 (`ClassicalMLSuite`):** Sử dụng tổ hợp **Top-5 tuyến tính/biên cực đại lõi + Smart OOF Meta-Ensemble** mặc định (`full_models=False`), hoặc mở rộng đủ **10+1 Polarity & 6+1 Emotion** khi bật `--full-models`.
3. **Tầng 3 — Từ điển & Luật Song ngữ (`BilingualLexiconScorer` + 4 Luật hậu xử lý):** Xử lý phủ định, cường độ, leo thang ngữ nghĩa, bảo vệ thực thể video và đồng bộ Emotion–Polarity.

### 1.1. Sơ đồ luồng thực thi Giai đoạn 3

```mermaid
flowchart TD
    IN["Đầu vào: valid PreprocessedComment (vi / en) + media_context.json"] --> RP["RuntimeProfile (detect_runtime_profile)<br/>CUDA FP16 + seq_offload / MPS / CPU (INT8 tùy chọn)"]
    RP --> ROUTE{"Định tuyến theo ngôn ngữ<br/>vi_positions vs en_positions"}

    ROUTE -->|"Tất cả vi / en"| ML_CORE["Tầng Classical ML v4 (src/models/classical_ml.py)<br/>Mặc định: polarity_core.joblib (Top-5 + ml_ensemble)<br/>--full-models: nạp thêm polarity_extended.joblib (10+1) & emotion_ml_model.joblib (6+1)"]
    ROUTE -->|"Tất cả vi / en"| LEX["Tầng Từ điển & Luật (BilingualLexiconScorer)<br/>Cửa sổ cường độ ±2, phủ định 2 từ trước, chuẩn hóa lặp ký tự"]

    ROUTE -->|"engine=hybrid"| DL_GATE{"Kiểm tra ngưỡng ngôn ngữ thiểu số<br/>len(lang_positions) >= min_dl_lang_count (mặc định 5)?"}
    DL_GATE -->|"vi >= 5"| VI_DL["Tầng DL Tiếng Việt<br/>ViSoBERT (cleaned) + PhoBERT (segmented) + PhoBERT-Emotion (segmented)"]
    DL_GATE -->|"en >= 5"| EN_DL["Tầng DL Tiếng Anh<br/>Twitter-RoBERTa (cleaned) + DistilRoBERTa-Emotion (cleaned)"]
    DL_GATE -->|"0 < N < 5 (Tail skip)"| TAIL["Bỏ qua Transformer cho nhánh thiểu số<br/>(tiết kiệm 5–10s tải model) & dùng ML + emo_ensemble"]
    ROUTE -->|"engine=classical"| CL_EMO["Chạy emotion_ml_model.joblib (6+1)<br/>0% PyTorch / Transformers"]

    VI_DL --> ENS
    EN_DL --> ENS
    TAIL --> ENS
    CL_EMO --> ENS
    ML_CORE --> ENS
    LEX --> ENS

    ENS["Tổ hợp Confidence-Weighted Ensemble (_branch_weight)<br/>→ Norm #1 → _apply_emotion_cues() → 4 Luật hậu xử lý → Norm #2"]
    ENS --> SCORE["compute_polarity_score() (dải tách biệt)<br/>+ _compute_context_alignment() + needs_audit"]
```

### 1.2. Cơ chế tự động thích ứng phần cứng (`RuntimeProfile`)

Hàm `detect_runtime_profile(requested_device="auto", cpu_quantize=False)` trong [`src/runtime_profile.py`](src/runtime_profile.py) khảo sát CPU, RAM hệ thống (`psutil` / `GlobalMemoryStatusEx` / `/proc/meminfo` / `sysctl`), CUDA VRAM và Apple MPS để thiết lập ngân sách chạy an toàn trên mọi máy tính:

| Thiết bị phát hiện (`accelerator`) | Điều kiện kích hoạt | `dl_use_fp16` | `dl_sequential_offload` | `dl_batch_size` | `whisper_device` / `compute_type` | Ghi chú kỹ thuật |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **CUDA GPU ($\ge 6.0$ GB VRAM)** | `vram >= 6.0` | `True` | `False` | `64` | `cuda` / `float16` | Giữ thẳng mô hình trên VRAM suốt batch. |
| **CUDA GPU ($3.0\text{–}5.99$ GB VRAM)** *(vd: RTX 3050 4 GB)* | `3.0 <= vram < 6.0` | `True` | **`True`** | `32` | `cuda` / `int8_float16` | Nạp tuần tự từng Transformer lên GPU khi suy luận rồi đẩy ngay về CPU + `empty_cache()`, tránh tràn VRAM khi chạy song song 3–5 model. |
| **CUDA GPU ($2.5\text{–}2.99$ GB VRAM)** | `2.5 <= vram < 3.0` | `False` | `False` | `16` | `cpu` / `int8` | VRAM thấp (< 3 GB): không bật FP16, hạ batch xuống 16; nếu `< 2.5` GB tự fallback về CPU. |
| **Apple Silicon (`mps`)** | `torch.backends.mps.is_available()` | `False` | `False` | `32` | `cpu` / `int8` | Tự dọn `torch.mps.empty_cache()` khi gặp lỗi bộ nhớ. |
| **CPU (`cpu` / `cpu_int8`)** | Mặc định khi không có GPU hoặc `--device cpu` | `False` | `False` | `32` (`RAM >= 12 GB`) / `16` | `cpu` / `int8` | Hỗ trợ lượng tử hóa động INT8 (`--cpu-quantize` hoặc `--device cpu_int8`), giới hạn `torch_num_threads = min(cpu, cpu//2)` khi `cpu >= 8`. |

Ngoài ra, thông số `ml_train_workers` được tính tự động: `1` nếu `RAM < 8.0 GB`, ngược lại `min(4, max(1, cpu_count - 1))` để tăng tốc tách từ `underthesea` và Grid Search song song mà không gây OOM.

---

## 2. Feature Engineering cho Classical ML v4 (`FeatureUnion`)

Thay vì chỉ dùng Bag-of-Words thuần túy, toàn bộ các mô hình Classical ML v4 (cho cả Polarity và Emotion, cả `vi` và `en`) dùng chung kiến trúc trích xuất đặc trưng lai ghép 3 nhánh song song trong `_build_feature_union()` ([`src/models/classical_ml.py`](src/models/classical_ml.py)):

$$
\mathbf{x} = \big[\;\mathbf{x}_{\text{word}} \;\|\; \mathbf{x}_{\text{char}} \;\|\; \mathbf{x}_{\text{social}}\;\big] \in \mathbb{R}^{D_{\text{word}} + D_{\text{char}} + 15}_{\ge 0}
$$

### 2.1. Hai nhánh TF-IDF thưa (`word_tfidf` & `char_tfidf`)

| Nhánh (`FeatureUnion`) | Bộ trích xuất | `ngram_range` | `token_pattern` / `analyzer` | `min_df` | `max_df` | `max_features` | `sublinear_tf` | Vai trò ngôn ngữ học |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **`word_tfidf`** | `TfidfVectorizer` | `(1, 3)` | `r"(?u)\b[\w_]{1,}\b"` | `2` *(nếu $N \ge 200$, ngược lại `1`)* | `0.95` | `35,000` | `True` | Giữ nguyên từ ghép có dấu gạch dưới (`dễ_thương`, `vô_duyên`) từ `underthesea`, cụm phủ định 2–3 từ (`không đẹp`, `can t wait`) và ký tự đơn giàu nghĩa (`w`, `k`). |
| **`char_tfidf`** | `TfidfVectorizer` | `(3, 5)` | `analyzer="char_wb"` | `3` *(nếu $N \ge 200$, ngược lại `1`)* | `0.95` | `30,000` | `True` | Bắt teencode biến thể, lỗi chính tả, chuỗi kéo dài (`peakkk`, `xinhhh`) và chuỗi emoticon/emoji có khoảng đệm biên từ (` :) `, ` :( `, ` ! `). |

Với `sublinear_tf=True`, trọng số TF-IDF của mỗi $n$-gram $t$ trong bình luận $d$ tuân theo chuẩn hóa logarit để tránh một từ lặp lại quá nhiều lấn át toàn câu:

$$
\text{tf-idf}(t, d) = \big(1 + \ln \text{tf}(t, d)\big) \cdot \left(\ln \frac{1 + N}{1 + \text{df}(t)} + 1\right), \quad \text{sau đó chuẩn hóa } L_2: \; \hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}
$$

### 2.2. Toàn bộ 15 Đặc trưng Tín hiệu Mạng Xã hội (`_SocialLexiconFeatureTransformer`)

Nhánh thứ ba (`social_lex`) trích xuất **15 đặc trưng liên tục/nhị phân phi âm chuẩn hóa về đoạn $[0, 1]$** bằng `np.clip(..., 0.0, 1.0)`. Việc giữ toàn bộ giá trị $\ge 0$ là điều kiện bắt buộc về mặt toán học để nhóm xác suất sinh (`MultinomialNB`, `ComplementNB`) hoạt động hợp lệ mà không gặp lỗi xác suất âm.

| STT | Tên đặc trưng (`FEATURE_NAMES`) | Công thức toán học chính xác | Nguồn / Ngưỡng | Ý nghĩa hành vi MXH |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `pos_lex_score` | $P_{\text{lex}}(\text{POS})$ | `BilingualLexiconScorer` | Xác suất dương tính từ từ điển & luật |
| 2 | `neg_lex_score` | $P_{\text{lex}}(\text{NEG})$ | `BilingualLexiconScorer` | Xác suất âm tính từ từ điển & luật |
| 3 | `neu_lex_score` | $P_{\text{lex}}(\text{NEU})$ | `BilingualLexiconScorer` | Xác suất trung tính từ từ điển & luật |
| 4 | `pos_lex_strength` | $\min\!\left(1.0,\; \frac{S_{\text{pos}}}{6.0}\right)$ | `pos_lex_strength / 6.0` | Cường độ tích lũy từ dương (bão hòa ở 6.0) |
| 5 | `neg_lex_strength` | $\min\!\left(1.0,\; \frac{S_{\text{neg}}}{6.0}\right)$ | `neg_lex_strength / 6.0` | Cường độ tích lũy từ âm (bão hòa ở 6.0) |
| 6 | `lex_margin_pos` | $\max\!\big(0.0,\; P_{\text{lex}}(\text{POS}) - P_{\text{lex}}(\text{NEG})\big)$ | Độ lấn át dương | Độ chênh lệch nghiêng về `POS` |
| 7 | `lex_margin_neg` | $\max\!\big(0.0,\; P_{\text{lex}}(\text{NEG}) - P_{\text{lex}}(\text{POS})\big)$ | Độ lấn át âm | Độ chênh lệch nghiêng về `NEG` |
| 8 | `has_negation` | $\mathbb{I}\!\left[\exists t \in \text{tokens} : t \in V_{\text{neg}}\right]$ | `10` từ VI / `19` từ EN | Cờ xuất hiện từ phủ định (`không`, `not`...) |
| 9 | `has_intensifier` | $\mathbb{I}\!\left[\exists t \in \text{tokens} : t \in V_{\text{int\_high}}\right]$ | `14` từ VI / `12` từ EN | Cờ xuất hiện phó từ nhấn mạnh (`quá`, `fucking`...) |
| 10 | `excl_ratio` | $\min\!\left(1.0,\; \frac{\text{count}(\text{"!"})}{3.0}\right)$ | Chuẩn hóa $\ge 3$ dấu `!` | Mức độ cảm thán/bức xúc/hào hứng |
| 11 | `quest_ratio` | $\min\!\left(1.0,\; \frac{\text{count}(\text{"?"})}{3.0}\right)$ | Chuẩn hóa $\ge 3$ dấu `?` | Tín hiệu câu hỏi (`NEU`) hoặc chất vấn |
| 12 | `upper_ratio` | $\frac{\text{count}_{\text{upper}}(\mathcal{A})}{\max(1,\, \lvert\mathcal{A}\rvert)}$ *(bằng $0.0$ khi $\lvert\mathcal{A}\rvert = 0$)* | Tập chữ cái $\mathcal{A}$ | Tỷ lệ chữ viết hoa (`ALL-CAPS` nhấn mạnh) |
| 13 | `char_len_norm` | $\min\!\left(1.0,\; \frac{\lvert\text{txt}\rvert}{160.0}\right)$ | Chuẩn hóa $160$ ký tự | Độ dài ký tự (comment dài thường nhiều sắc thái) |
| 14 | `word_count_norm` | $\min\!\left(1.0,\; \frac{\lvert\text{tokens}\rvert}{30.0}\right)$ | Chuẩn hóa $30$ token | Độ dài số từ |
| 15 | `emoji_repeat_signal` | $\mathbb{I}\!\left[\text{regex}_{\text{emoji}}(\text{txt}) \lor \text{regex}_{\text{repeat}}(\text{low})\right]$ | `U+1F300..1FAFF`, `(.)\1{2,}` | Tín hiệu có emoji hoặc kéo dài ký tự $\ge 3$ lần |

### 2.3. Nén chiều dùng chung `_SharedSVDSocialTransformer(n_components=96)`

Ba mô hình phi tuyến/cây quyết định (`tfidf_rbf_svm`, `tfidf_rf`, `tfidf_tree`) không thể chạy trực tiếp hiệu quả trên ma trận thưa ~65.000 chiều. Trong **Classical ML v4**, thay vì mỗi mô hình tự nén riêng như trước đây (gây phình kích thước `.joblib` gấp 3 lần), hệ thống huấn luyện **duy nhất 1 bộ `_SharedSVDSocialTransformer(n_components=96, n_social_features=15, dtype=np.float32)`**:

1. **Tách cột:** Chia ma trận $\mathbf{X} \in \mathbb{R}^{N \times (T + 15)}$ thành phần TF-IDF thưa $\mathbf{X}_{\text{tfidf}} = \mathbf{X}_{:, :T}$ và 15 cột MXH $\mathbf{X}_{\text{social}} = \mathbf{X}_{:, T:}$.
2. **Nén riêng TF-IDF:** Áp dụng `TruncatedSVD(n_components=min(96, T-1, N-1), random_state=42)` lên $\mathbf{X}_{\text{tfidf}}$ để thu được không gian ngữ nghĩa tiềm ẩn (LSA) $\mathbf{Z}_{\text{svd}} \in \mathbb{R}^{N \times 96}$ lưu dưới dạng `float32` (giảm một nửa RAM so với `float64`).
3. **Bảo toàn 15 tín hiệu MXH:** Ghép nối ngang $\mathbf{X}_{\text{dense}} = [\mathbf{Z}_{\text{svd}} \;\|\; \mathbf{X}_{\text{social}}] \in \mathbb{R}^{N \times 111}$ (`111` chiều dày đặc). Việc tách riêng `X[:, :text_cols]` trước khi chạy SVD đảm bảo 15 tín hiệu quan trọng (như `has_negation`, `pos_lex_score`) không bị trộn nhiễu hay làm mờ bởi phép chiếu trực giao của SVD.

---

## 3. Giải phẫu Chi tiết Từng Mô hình Classical ML (10+1 Polarity & 6+1 Emotion)

Trong code (`POLARITY_MODEL_META`, `EMOTION_MODEL_META` ở [`src/models/classical_ml.py`](src/models/classical_ml.py)), toàn bộ mô hình cơ sở được tổ chức khoa học thành **4 họ thuật toán chuẩn** (*Xác suất sinh / Generative Naive Bayes*, *Tuyến tính / Linear*, *Biên cực đại & Kernel / Margin SVM*, *Cây quyết định / Tree-based*) cộng thêm tầng **Meta-Ensemble**:

### 3.1. Nhóm 1 — Xác suất sinh (`Classical ML (Generative)` / Naive Bayes)

#### (1) `tfidf_nb` — `MultinomialNB` *(Polarity — Extended)*
- **Trực giác toán học:** Giả định các đặc trưng $x_j$ độc lập có điều kiện theo từng lớp $c \in \{\text{POS}, \text{NEU}, \text{NEG}\}$, tính xác suất hậu nghiệm theo định lý Bayes với làm mượt Laplace/Lidstone $\alpha$:

$$
\hat{\theta}_{cj} = \frac{\sum_{i: y_i = c} x_{ij} + \alpha}{\sum_{i: y_i = c} \sum_{k} x_{ik} + \alpha d}, \quad \hat{y} = \arg\max_{c} \left(\ln P(c) + \sum_{j=1}^d x_j \ln \hat{\theta}_{cj}\right)
$$

- **Lớp sklearn & Lưới tuning:** `sklearn.naive_bayes.MultinomialNB`, tìm kiếm $\alpha \in \{0.2, 0.5, 1.0\}$ (mặc định `0.5`).
- **Tối ưu thực tế (v4):** VI chọn `alpha=0.2`, EN chọn `alpha=0.2`. Điểm mạnh là tốc độ cực nhanh ($< 2\text{ ms}$), nhưng yếu hơn ở dữ liệu mất cân bằng lớp.

#### (2) `tfidf_cnb` & `emo_cnb` — `ComplementNB` *(Polarity Extended & Emotion Base)*
- **Trực giác toán học:** Khắc phục nhược điểm thiên lệch lớp đa số của `MultinomialNB` bằng cách ước lượng xác suất dựa trên **tất cả các mẫu KHÔNG thuộc lớp $c$** (tập phần bù $\bar{c}$):

$$
\hat{\theta}_{cj}^{(\text{comp})} = \frac{\sum_{i: y_i \ne c} x_{ij} + \alpha}{\sum_{i: y_i \ne c} \sum_{k} x_{ik} + \alpha d}, \quad w_{cj} = -\ln \hat{\theta}_{cj}^{(\text{comp})}
$$

  Hệ thống cố định `norm=False` (không chuẩn hóa $L_1$ trên vector trọng số $w_c$) vì giữ nguyên tỷ lệ log-likelihood phần bù cho xác suất hiệu chỉnh tốt hơn khi trộn Soft-Vote.
- **Lớp sklearn & Lưới tuning:** `sklearn.naive_bayes.ComplementNB(norm=False, alpha=...)`, lưới $\alpha \in \{0.2, 0.5, 1.0\}$.
- **Tối ưu thực tế (v4):** `tfidf_cnb` VI (`alpha=0.2`), EN (`alpha=0.5`); `emo_cnb` VI (`alpha=0.5`), EN (`alpha=0.5`). Đáng chú ý trên EN Emotion, `emo_cnb` là mô hình duy nhất nhận diện được phần nào lớp siêu hiếm `Disgust` (F1 `0.2667` trên 6 mẫu test).

---

### 3.2. Nhóm 2 — Tuyến tính (`Classical ML (Linear)`)

#### (3) `tfidf_lr` & `emo_lr` — `LogisticRegression` *(Polarity Core & Emotion Core)*
- **Trực giác toán học:** Học trực tiếp siêu phẳng phân biệt đa lớp bằng hàm Softmax (Multinomial Cross-Entropy Loss) với chuẩn hóa $L_2$:

$$
\min_{\mathbf{W}, \mathbf{b}} \;\frac{1}{2}\|\mathbf{W}\|_F^2 + C \sum_{i=1}^N \omega_{y_i} \left(-\ln \frac{\exp(\mathbf{w}_{y_i}^\top \mathbf{x}_i + b_{y_i})}{\sum_{k} \exp(\mathbf{w}_k^\top \mathbf{x}_i + b_k)}\right)
$$

  trong đó $\omega_{y_i} = 1$ nếu `class_weight=None` hoặc $\omega_{y_i} = \frac{N}{K \cdot N_{y_i}}$ nếu `class_weight="balanced"`.
- **Lớp sklearn & Lưới tuning:** `sklearn.linear_model.LogisticRegression(max_iter=1500, random_state=42)`, lưới `C` $\in \{0.5, 1.0, 2.0\} \times$ `class_weight` $\in \{\text{None}, \text{"balanced"}\}$ (6 cấu hình).
- **Tối ưu thực tế (v4):** `tfidf_lr` VI chọn `{C: 2.0, class_weight: "balanced"}`, EN `{C: 1.0, class_weight: "balanced"}`; `emo_lr` cả VI và EN chọn `{C: 2.0, class_weight: "balanced"}`. Trọng số `coef_` của `tfidf_lr` còn được trích xuất làm **Top Features** giải thích mô hình trong `report.html` và `benchmark_metrics.json`.

#### (4) `tfidf_ridge` & `emo_ridge` — `RidgeClassifier` + Platt Calibration *(Polarity Core & Emotion Core)*
- **Trực giác toán học:** Quy bài toán phân loại $K$ lớp về hồi quy bình phương tối thiểu chuẩn hóa $L_2$ (Tikhonov regularization) lên mục tiêu mã hóa $\{-1, +1\}$:

$$
\min_{\mathbf{W}, \mathbf{b}} \sum_{i=1}^N \omega_{y_i} \left\|\mathbf{W}\mathbf{x}_i + \mathbf{b} - \tilde{\mathbf{y}}_i\right\|_2^2 + \alpha \|\mathbf{W}\|_F^2
$$

  Vì `RidgeClassifier` chỉ có `decision_function` (không có `predict_proba` gốc), pipeline bọc bằng **`CalibratedClassifierCV(..., cv=3, method="sigmoid")`** (hiệu chỉnh Platt Scaling 3-fold) để biến đổi biên khoảng cách thành xác suất $[0, 1]$ khớp chuẩn với meta-learner.
- **Lớp sklearn & Lưới tuning:** `CalibratedClassifierCV(RidgeClassifier(random_state=42), cv=3, method="sigmoid")`, lưới `alpha` $\in \{0.5, 1.0, 2.0\} \times$ `class_weight` $\in \{\text{None}, \text{"balanced"}\}$.
- **Tối ưu thực tế (v4):** Trên VI Polarity, `tfidf_ridge` (`alpha=2.0, balanced`) đạt hiệu năng đơn lẻ cao nhất (`Acc=0.6499`, `Macro-F1=0.6500`); trên VI Emotion đạt `Acc=0.6032`.

#### (5) `tfidf_sgd` & `emo_sgd` — `SGDClassifier` *(Polarity Core & Emotion Core)*
- **Trực giác toán học:** Tối ưu hàm mất mát tuyến tính bằng hạ gradient ngẫu nhiên (Stochastic Gradient Descent) với chuẩn hóa $L_2$ ($\alpha \|\mathbf{W}\|_F^2$), tự động chọn giữa 2 hàm mất mát có xác suất:
  - `log_loss` (tương đương Logistic Regression tối ưu bằng SGD): $\ell(y, f) = \ln(1 + e^{-y f})$.
  - `modified_huber` (loss trơn bậc 2 biên $f \in [-1, 1]$, kháng ngoại lai tốt hơn hinge thuần và xuất trực tiếp xác suất):

$$
\ell(y, f) = \begin{cases} \max(0, 1 - yf)^2 & yf \ge -1 \\ -4yf & yf < -1 \end{cases}
$$

- **Lớp sklearn & Lưới tuning:** `sklearn.linear_model.SGDClassifier(max_iter=1500, tol=1e-4, random_state=42)`, lưới `loss` $\in \{\text{"log\_loss"}, \text{"modified\_huber"}\} \times$ `class_weight` $\in \{\text{None}, \text{"balanced"}\} \times$ `alpha` $\in \{10^{-5}, 5\cdot 10^{-5}\}$ (8 cấu hình).
- **Tối ưu thực tế (v4):** VI Polarity chọn `modified_huber, alpha=5e-5, balanced` (`Acc=0.6466`); EN Polarity chọn `log_loss, alpha=5e-5, balanced` (`Acc=0.6316`, cao nhất trong các base models EN).

---

### 3.3. Nhóm 3 — Biên cực đại & Kernel (`Classical ML (Margin / SVM)`)

#### (6) `tfidf_svm` & `emo_svm` — `LinearSVC` + Platt Calibration *(Polarity Core & Emotion Core)*
- **Trực giác toán học:** Tối ưu siêu phẳng cực đại biên (Maximum-Margin) theo Squared Hinge Loss trên không gian TF-IDF ~65.000 chiều:

$$
\min_{\mathbf{w}_c, b_c} \;\frac{1}{2}\|\mathbf{w}_c\|_2^2 + C \sum_{i=1}^N \omega_{y_i} \max\!\big(0,\; 1 - y_{ic}(\mathbf{w}_c^\top \mathbf{x}_i + b_c)\big)^2
$$

  Tương tự Ridge, được bọc qua **`CalibratedClassifierCV(LinearSVC(...), cv=3, method="sigmoid")`** để quy đổi khoảng cách hình học tới siêu phẳng thành xác suất tin cậy.
- **Lớp sklearn & Lưới tuning:** `CalibratedClassifierCV(LinearSVC(max_iter=3000, random_state=42), cv=3, method="sigmoid")`, lưới `C` $\in \{0.25, 0.5, 1.0\} \times$ `class_weight` $\in \{\text{None}, \text{"balanced"}\}$.
- **Tối ưu thực tế (v4):** Cả VI và EN Polarity đều chọn `{C: 0.25, class_weight: "balanced"}`.

#### (7) `tfidf_nbsvm` & `emo_nbsvm` — `_NBSVMClassifier` *(Polarity Core & Emotion Core)*
- **Trực giác toán học (Wang & Manning, 2012):** Kết hợp ưu thế đếm tỷ lệ xác suất của Naive Bayes với năng lực tìm biên của Linear SVM theo lược đồ **One-vs-Rest (OvR)** cho từng lớp $c$:
  1. Tính vector đếm làm mượt lớp dương $\mathbf{p} = \sum_{i: y_i = c} \mathbf{x}_i + \alpha$ và phần bù $\mathbf{q} = \sum_{i: y_i \ne c} \mathbf{x}_i + \alpha$, chuẩn hóa $\tilde{\mathbf{p}} = \mathbf{p}/\|\mathbf{p}\|_1$, $\tilde{\mathbf{q}} = \mathbf{q}/\|\mathbf{q}\|_1$.
  2. Tính **log-count ratio**:

$$
\mathbf{r}_c = \ln \frac{\max(\tilde{\mathbf{p}}, 10^{-12})}{\max(\tilde{\mathbf{q}}, 10^{-12})}
$$

  3. Nhân trọng số từng đặc trưng $\mathbf{X}_{\text{NB}} = \mathbf{X} \odot \mathbf{r}_c$ rồi huấn luyện bộ phân loại nhị phân `CalibratedClassifierCV(LinearSVC(C=C, ...), cv=eff_cv, method="sigmoid")` (với `eff_cv = min(2, pos_cnt, neg_cnt)`; tự fallback sang `LogisticRegression` nếu lớp quá hiếm có `eff_cv < 2`).
  4. Chuẩn hóa tổng xác suất OvR trên $K$ lớp về `1.0`.
- **Lớp cài đặt & Lưới tuning:** Custom `_NBSVMClassifier(cv=2, alpha=1.0, random_state=42)`, lưới `{C: 0.25, class_weight: None}` và `{C: 0.5, class_weight: None}`.
- **Tối ưu thực tế (v4):** Trên EN Emotion, `emo_nbsvm` đạt `Acc=0.8026 / Weighted-F1=0.8019` — cao nhất toàn bộ các mô hình Emotion cơ sở.

#### (8) `tfidf_rbf_svm` — `StandardScaler + Calibrated SVC(kernel="rbf")` *(Polarity — Extended)*
- **Trực giác toán học:** Chiếu dữ liệu nén `SVD(96) + 15 Social` (111 chiều) sang không gian Hilbert vô hạn chiều bằng nhân hàm cơ sở xuyên tâm Gaussian (RBF) để nắm bắt ranh giới phi tuyến (`gamma="scale"`):

$$
K(\mathbf{x}_i, \mathbf{x}_j) = \exp\!\left(-\gamma \|\tilde{\mathbf{x}}_i - \tilde{\mathbf{x}}_j\|_2^2\right), \quad \gamma = \frac{1}{d \cdot \text{Var}(\tilde{\mathbf{X}})}
$$

  với $\tilde{\mathbf{x}}$ đã chuẩn hóa Z-score qua `StandardScaler()`.
- **Lớp sklearn & Tham số:** Bọc trong `_SubsampledClassifier(max_samples=3500, random_state=42)` (lấy mẫu phân tầng tối đa 3.500 dòng để tránh độ phức tạp $O(N^2\text{–}N^3)$ của Kernel SVM trên CPU) $\rightarrow$ `Pipeline([("scaler", StandardScaler()), ("svc", CalibratedClassifierCV(SVC(kernel="rbf", C=1.5, gamma="scale", class_weight="balanced"), cv=3, ensemble=False))])`.

---

### 3.4. Nhóm 4 — Cây quyết định (`Classical ML (Tree-based)`)

#### (9) `tfidf_rf` — `_SmallBatchSafeRF` *(Polarity — Extended)*
- **Trực giác toán học:** Rừng ngẫu nhiên (Bagging) gồm $B = 150$ cây quyết định huấn luyện song song trên tập bootstrap của đặc trưng dày 111 chiều (`SVD(96) + 15 Social`), cực tiểu hóa độ bất thuần Gini và lấy trung bình phân bố lá:

$$
\hat{P}_{\text{RF}}(y = c \mid \mathbf{x}) = \frac{1}{B}\sum_{b=1}^B \hat{P}_{T_b}(y = c \mid \mathbf{x})
$$

- **Lớp cài đặt & Tối ưu thực tế:** `_SmallBatchSafeRF(n_estimators=150, max_depth=18, min_samples_leaf=3, class_weight="balanced_subsample", small_batch_threshold=500, n_jobs=-1)`. Khi suy luận batch $< 500$ dòng (tình huống phổ biến trên 1 video TikTok ~160–500 comment), wrapper tự chuyển tạm `n_jobs=1` để triệt tiêu chi phí khởi tạo thread pool của `joblib` (giảm thời gian suy luận từ vài trăm mili-giây xuống vài mili-giây).

#### (10) `tfidf_tree` — `HistGradientBoostingClassifier` *(Polarity — Extended)*
- **Trực giác toán học:** Tăng cường độ dốc dựa trên histogram (tương tự LightGBM), rời rạc hóa 111 đặc trưng liên tục vào tối đa 255 thùng (bins) rồi cộng dồn tuần tự $M = 200$ cây nhỏ sửa phần dư gradient âm của hàm Cross-Entropy đa lớp với chuẩn hóa $L_2$ trên giá trị lá ($\lambda = 0.2$):

$$
F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \, h_m(\mathbf{x}), \quad \eta = 0.07
$$
- **Lớp sklearn & Tham số:** `HistGradientBoostingClassifier(max_iter=200, learning_rate=0.07, max_depth=6, min_samples_leaf=20, l2_regularization=0.2, random_state=42)`.

---

### 3.5. Tầng Tổ hợp — `ml_ensemble` & `emo_ensemble`

Xem chi tiết cơ chế lựa chọn chiến lược động bằng 3-fold OOF trong [Mục 4](#4-cơ-chế-smart-oof-meta-ensemble-_fit_oof_ensemble--cache-v4).

---

## 4. Cơ chế Smart OOF Meta-Ensemble (`_fit_oof_ensemble`) & Cache v4

### 4.1. Quy trình 3-fold Out-of-Fold (OOF) & Chọn chiến lược Meta-Learner

Hàm `_fit_oof_ensemble()` ([`src/models/classical_ml.py`](src/models/classical_ml.py)) không gán cứng một công thức ensemble cố định mà **tự động thi đấu 3 chiến lược trên dữ liệu Out-of-Fold (OOF)** để tránh hoàn toàn rò rỉ dữ liệu (data leakage):

1. **Sinh xác suất OOF (`StratifiedKFold(n_splits=3, shuffle=True, random_state=42)`):**
   - Đối với Polarity, ứng viên meta-pool cố định là **5 mô hình thưa mạnh nhất**: `pol_meta_pool = ("tfidf_lr", "tfidf_ridge", "tfidf_sgd", "tfidf_svm", "tfidf_nbsvm")` *(loại bỏ `NB/CNB` và 3 mô hình `SVD` yếu hơn khỏi đầu vào meta-learner)*.
   - Đối với Emotion, meta-pool gồm cả 6 mô hình (`emo_cnb`, `emo_lr`, `emo_ridge`, `emo_svm`, `emo_nbsvm`, `emo_sgd`).
   - Mỗi mô hình trong pool được train trên 2 fold và dự đoán xác suất trên 1 fold còn lại để ghép thành ma trận OOF $\mathbf{P}_m \in \mathbb{R}^{N \times K}$, từ đó tính điểm `oof_base_macro_f1` và xếp hạng giảm dần `ranked_models`. Lấy `top5_names` cho Stacking và `top4_names` cho Soft-Vote.

2. **So sánh 3 chiến lược ứng viên trên OOF Macro-F1:**
   - **Chiến lược A (`oof_stacking_lr`):** Ghép ngang xác suất OOF của Top-5 thành ma trận meta $\mathbf{M} \in \mathbb{R}^{N \times 5K}$, chạy vòng lặp CV lồng (`inner_skf = StratifiedKFold(3, random_state=123)`) tìm $(C, \text{class\_weight}) \in \{0.05, 0.1, 0.5, 1.0\} \times \{\text{None}, \text{"balanced"}\}$ cho `LogisticRegression` meta-learner sao cho Macro-F1 cao nhất.
   - **Chiến lược B (`top4_weighted_soft_vote`):** Tính trung bình có trọng số phi tuyến trên Top-4:

$$
w_m = \max\!\big(0.05,\; \text{OOF\_MacroF1}_m - 0.30\big)^2, \quad \hat{P}(\mathbf{x}) = \frac{\sum_{m \in \text{Top4}} w_m \hat{P}_m(\mathbf{x})}{\sum_{m \in \text{Top4}} w_m}
$$
   - **Chiến lược C (`top4_uniform_soft_vote`):** Trung bình đều trên Top-4 ($\frac{1}{4}\sum_{m \in \text{Top4}} \hat{P}_m(\mathbf{x})$).

3. **Lựa chọn & Tối ưu suy luận (`predict_proba_from_base_probs`):**
   - Chọn chiến lược có `oof_strategy_macro_f1` cao nhất (`oof_stacking_lr` thắng trên VI Polarity, EN Polarity, EN Emotion; `top4_weighted_soft_vote` thắng trên VI Emotion).
   - Khi suy luận (`predict_polarity_all` / `predict_emotion_all`), vì tất cả mô hình thành phần trong `CORE_*` đã được tính xác suất trước, `ml_ensemble` gọi trực tiếp **`predict_proba_from_base_probs(outputs)`** (chỉ nhân trọng số hoặc chạy 1 lần `LogisticRegression` trên $5K$ chiều), tránh chạy lại 5 mô hình con thêm một lần!

### 4.2. Vì sao nhóm Tuyến tính/SVM trên TF-IDF thưa vượt trội Tree/RBF-SVM trên SVD?

Số liệu benchmark thực nghiệm v4 chỉ ra khoảng cách rất rõ giữa **Top-5 tuyến tính/SVM** (`~64.2%–65.2%` VI, `~61.6%–63.4%` EN) với **3 mô hình trên SVD** (`52.6%–56.8%` VI, `55.9%–56.6%` EN):
- **Mất thông tin từ vựng hiếm khi nén xuống 96 chiều:** Bình luận TikTok ngắn, chứa nhiều từ lóng/cụm phủ định (`không đẹp`, `vô_duyên`, `peak`, `cringe`). Phép chiếu `TruncatedSVD(96)` giữ phương sai tổng thể của các chủ đề phổ biến nhưng làm nhòa các $n$-gram đơn lẻ có tính phân biệt sắc thái cực cao.
- **Ưu thế không gian thưa (High-Dimensional Sparse Linear Separability):** Văn bản ngắn trong không gian ~65.000 chiều TF-IDF gần như khả tách tuyến tính (linearly separable). Các mô hình tuyến tính chuẩn hóa $L_2$ (`Ridge`, `LR`, `SGD`) và biên cực đại (`LinearSVC`, `NBSVM`) học trực tiếp trọng số cho từng $n$-gram đặc hiệu mà không bị suy giảm bởi "lời nguyền số chiều" như cây chia trục hay khoảng cách Euclid trong RBF-SVM.

### 4.3. Kiến trúc Cache Tách lớp v4 (`ML_BUNDLE_SCHEMA_VERSION = 4`)

Trong phiên bản **v4**, toàn bộ cache cũ đơn khối đã được tách thành **4 tệp chuyên biệt** theo mỗi ngôn ngữ trong `models/classical_ml/{vi,en}/` (ghi nguyên tử qua `.tmp` + `os.replace` bằng `_atomic_joblib_dump`):

| Tệp Cache v4 | Dung lượng VI | Dung lượng EN | Nội dung lưu trữ | Thời điểm nạp |
| :--- | :---: | :---: | :--- | :--- |
| **`polarity_core.joblib`** | **14.60 MB** *(giảm **90.6%** so với v3 155.02 MB)* | **15.95 MB** *(giảm **91.3%** so với v3 182.85 MB)* | `polarity_vectorizer` + 6 mô hình lõi (`tfidf_lr`, `tfidf_ridge`, `tfidf_sgd`, `tfidf_svm`, `tfidf_nbsvm`, `ml_ensemble`). | Nạp mặc định ngay lúc khởi chạy (**`< 0.5s`**: VI cold `0.4555s` / warm `0.4719s`; EN cold `0.4966s` / warm `0.4520s`). |
| **`polarity_extended.joblib`** | **71.11 MB** | **86.61 MB** | `_SharedSVDSocialTransformer(96, float32)` + 5 mô hình mở rộng (`tfidf_nb`, `tfidf_cnb`, `tfidf_rbf_svm`, `tfidf_rf`, `tfidf_tree`). | **Lazy load** chỉ khi người dùng truyền `--full-models`. |
| **`emotion_ml_model.joblib`** | **15.89 MB** | **31.73 MB** | `emotion_vectorizer` + 7 mô hình Emotion (`emo_cnb`..`emo_sgd`, `emo_ensemble`). | **Lazy load** khi `--engine classical`, `--full-models`, hoặc có ngôn ngữ thiểu số `< min_dl_lang_count` cần suy luận Emotion bằng ML. |
| **`benchmark_metrics.json`** | **0.04 MB** | **0.04 MB** | Toàn bộ metric test (`Accuracy`, `Macro-F1`, `Weighted-F1`, `per_class`, `confusion_matrix`, `best_params`, `top_features`). | Đọc cùng lúc với `polarity_core.joblib`. |

---

## 5. Tập Dữ liệu Huấn luyện & Bảng Benchmark v4 Thực tế (VI & EN)

### 5.1. Dữ liệu huấn luyện & kiểm thử chuẩn (`_load_vi_corpora`, `_load_en_corpora`)

Toàn bộ văn bản train và test đều đi qua cùng một hàm chuẩn hóa `_normalize_corpus_texts(..., normalize_teencode=True)` (với `vi` chạy thêm `_fast_segment_batch` bằng `underthesea` đa tiến trình) để đảm bảo **0% sai lệch tiền xử lý** giữa train và inference:

| Ngôn ngữ & Nhiệm vụ | Nguồn dữ liệu chính (HuggingFace / GitHub) | Quy mô Train / Test (sau làm sạch) | Quy ước ánh xạ nhãn & Xử lý rò rỉ dữ liệu |
| :--- | :--- | :---: | :--- |
| **VI Polarity** | `h-i-e-u/vietnamese-SA-dataset` (`train_phobert.csv`, `test_phobert.csv`, thay `_` $\to$ khoảng trắng trước khi tái tách từ) **+** `ura-hcmut/UIT-VSMEC` (`train`+`validation` $\to$ train; `test` $\to$ test) | **36,971** / **4,773** | `Enjoyment` $\to$ `POS`; `Anger`, `Disgust`, `Sadness`, `Fear` $\to$ `NEG`; `Surprise`, `Other` $\to$ `NEU`. |
| **VI Emotion** | `ura-hcmut/UIT-VSMEC` (`train.csv` + `validation.csv` $\to$ train; `test.csv` $\to$ test) | **6,234** / **693** | Giữ nguyên 7 nhãn chuẩn: `Anger`, `Sadness`, `Fear`, `Enjoyment`, `Disgust`, `Surprise`, `Other`. |
| **EN Polarity** | `cardiffnlp/tweeteval` (`datasets/sentiment`) + $4\times$ `_FALLBACK_EN_POLARITY_DATA` (14 câu lóng TikTok đưa vào train) | **45,671** / **12,284** | `0 -> NEG`, `1 -> NEU`, `2 -> POS`. |
| **EN Emotion** | `cardiffnlp/tweeteval` (`datasets/emotion`) **+** `dair-ai/emotion` (tối đa 6.000 train / 1.500 test) **+** $10\times$ `_SUPPLEMENT_EN_EMOTION_TRAIN` (36 câu) | **9,617** / **2,933** | TweetEval (`0->Anger`, `1/2->Enjoyment`, `3->Sadness`), DAIR (`sadness->Sadness`, `joy/love->Enjoyment`, `anger->Anger`, `fear->Fear`, `surprise->Surprise`). |

> [!IMPORTANT]
> **Khắc phục triệt để rò rỉ dữ liệu (Leakage Fix) ở EN Emotion v4:** Trong phiên bản v4, tập bổ sung từ điển lóng (`_SUPPLEMENT_EN_EMOTION_TRAIN`, 36 mẫu) và tập đánh giá (`_SUPPLEMENT_EN_EMOTION_TEST`, chỉ thêm các mẫu `Disgust` (6) & `Other` (6) khi đã có TweetEval/DAIR test) được **tách rời hoàn toàn 0% trùng lặp**. Kết quả kiểm chứng trên `models/classical_ml/en/benchmark_metrics.json` phản ánh đúng thực tế phân bố mất cân bằng: lớp `Disgust` (support = `6`) có `emo_cnb` đạt `F1 = 0.2667` (`P=0.2222, R=0.3333`) còn các mô hình khác `F1 = 0.0000`; lớp `Other` (support = `6`) tất cả đều `0.0000`, đưa `Macro-F1` về mức trung thực `0.5415` thay vì ảo `1.0000` do rò rỉ.

### 5.2. Bảng Benchmark v4 — Polarity (3 lớp: POS / NEU / NEG)

Số liệu đọc trực tiếp từ [`models/classical_ml/vi/benchmark_metrics.json`](models/classical_ml/vi/benchmark_metrics.json) và [`models/classical_ml/en/benchmark_metrics.json`](models/classical_ml/en/benchmark_metrics.json):

| Mô hình | Họ thuật toán | Tầng | VI `best_params` | VI Acc | VI Macro-F1 | VI W-F1 | EN `best_params` | EN Acc | EN Macro-F1 | EN W-F1 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `tfidf_nb` | Generative | Ext | `alpha=0.2` | 0.5324 | 0.5207 | 0.5215 | `alpha=0.2` | 0.6268 | 0.6233 | 0.6269 |
| `tfidf_cnb` | Generative | Ext | `alpha=0.2, norm=False` | 0.5671 | 0.5597 | 0.5617 | `alpha=0.5, norm=False` | 0.6141 | 0.6143 | 0.6140 |
| `tfidf_lr` | Linear | **Core** | `C=2.0, balanced` | 0.6225 | 0.6249 | 0.6251 | `C=1.0, balanced` | 0.6254 | 0.6226 | 0.6254 |
| `tfidf_ridge` | Linear | **Core** | `alpha=2.0, balanced` | 0.6499 | 0.6500 | 0.6509 | `alpha=2.0, balanced` | 0.6215 | 0.6028 | 0.6162 |
| `tfidf_sgd` | Linear | **Core** | `modified_huber, 5e-5, balanced` | 0.6466 | 0.6479 | 0.6486 | `log_loss, 5e-5, balanced` | 0.6316 | 0.6198 | 0.6305 |
| `tfidf_svm` | Margin/SVM | **Core** | `C=0.25, balanced` | 0.6447 | 0.6418 | 0.6431 | `C=0.25, balanced` | 0.6161 | 0.5923 | 0.6060 |
| `tfidf_nbsvm` | Margin/SVM | **Core** | `C=0.25, None` | 0.6445 | 0.6409 | 0.6423 | `C=0.5, None` | 0.6247 | 0.5950 | 0.6084 |
| `tfidf_rbf_svm` | Margin/SVM | Ext | `SVD96+Soc, max=3500` | 0.5261 | 0.5283 | 0.5289 | `SVD96+Soc, max=3500` | 0.5593 | 0.5219 | 0.5455 |
| `tfidf_rf` | Tree-based | Ext | `SVD96+Soc, 150 trees` | 0.5682 | 0.5683 | 0.5687 | `SVD96+Soc, 150 trees` | 0.5659 | 0.5216 | 0.5485 |
| `tfidf_tree` | Tree-based | Ext | `SVD96+Soc, HistGB 200` | 0.5674 | 0.5652 | 0.5663 | `SVD96+Soc, HistGB 200` | 0.5626 | 0.5027 | 0.5273 |
| **`ml_ensemble`** | **Meta-Ensemble** | **Core** | **`oof_stacking_lr` (`C=1.0, None`)** | **0.6520** | **0.6519** | **0.6528** | **`oof_stacking_lr` (`C=0.1, balanced`)** | **0.6340** | **0.6334** | **0.6331** |

- **Chi tiết lựa chọn OOF Polarity:**
  - **VI:** `oof_stacking_lr` (OOF Macro-F1 `0.7663` trên Top-5 `[tfidf_ridge, tfidf_sgd, tfidf_lr, tfidf_svm, tfidf_nbsvm]`) thắng sát nút `top4_weighted_soft_vote` (`0.7657`) và `top4_uniform_soft_vote` (`0.7657`).
  - **EN:** `oof_stacking_lr` (OOF Macro-F1 `0.6655` trên Top-5 `[tfidf_lr, tfidf_sgd, tfidf_nbsvm, tfidf_ridge, tfidf_svm]`) vượt trội `top4_weighted_soft_vote` (`0.6597`) và `top4_uniform_soft_vote` (`0.6596`).

### 5.3. Bảng Benchmark v4 — Emotion (7 lớp: Anger, Sadness, Fear, Enjoyment, Disgust, Surprise, Other)

| Mô hình | Họ | VI `best_params` | VI Acc | VI Macro-F1 | VI W-F1 | EN `best_params` | EN Acc | EN Macro-F1 | EN W-F1 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `emo_cnb` | Generative | `alpha=0.5, norm=False` | 0.5498 | 0.4879 | 0.5410 | `alpha=0.5, norm=False` | 0.7726 | 0.5394 | 0.7721 |
| `emo_lr` | Linear | `C=2.0, balanced` | 0.5931 | **0.5867** | 0.5941 | `C=2.0, balanced` | 0.7876 | 0.5386 | 0.7867 |
| `emo_ridge` | Linear | `alpha=2.0, balanced` | **0.6032** | 0.5740 | 0.5994 | `alpha=1.0, balanced` | 0.7808 | 0.5288 | 0.7804 |
| `emo_svm` | Margin/SVM | `C=0.25, balanced` | 0.5931 | 0.5494 | 0.5866 | `C=0.5, balanced` | 0.7770 | 0.5271 | 0.7758 |
| `emo_nbsvm` | Margin/SVM | `C=0.25, None` | 0.5758 | 0.5177 | 0.5685 | `C=0.5, None` | 0.8026 | 0.5394 | 0.8019 |
| `emo_sgd` | Linear | `log_loss, 5e-5, balanced` | 0.6017 | 0.5855 | **0.6005** | `log_loss, 5e-5, balanced` | 0.7872 | 0.5333 | 0.7859 |
| **`emo_ensemble`** | **Meta-Ensemble** | **`top4_weighted_soft_vote`** | **0.5960** | **0.5771** | **0.5943** | **`oof_stacking_lr` (`C=1.0, None`)** | **0.8063** | **0.5415** | **0.8052** |

- **Chi tiết lựa chọn OOF Emotion:**
  - **VI:** `top4_weighted_soft_vote` (`0.5458` trên `[emo_lr, emo_sgd, emo_ridge, emo_svm]`) thắng `oof_stacking_lr` (`0.5453`) và `top4_uniform_soft_vote` (`0.5451`).
  - **EN:** `oof_stacking_lr` (`0.8664` trên `[emo_nbsvm, emo_ridge, emo_lr, emo_svm, emo_sgd]`) vượt `top4_weighted_soft_vote` (`0.8573`) và `top4_uniform_soft_vote` (`0.8568`).

---

## 6. Tầng Luật & Từ điển Song ngữ (`BilingualLexiconScorer`)

Lớp `BilingualLexiconScorer` ([`src/models/classical_ml.py`](src/models/classical_ml.py)) đóng vai trò nhánh đối trọng giải thích được (`0.15` trọng số ở `hybrid` và `classical`), chạy dưới 10 ms toàn batch với kích thước từ vựng chính xác như sau:

| Thành phần từ điển | Tiếng Việt (`vi`) | Tiếng Anh (`en`) | Ghi chú kỹ thuật |
| :--- | :---: | :---: | :--- |
| Từ điển Dương (`*_POSITIVE_LEXICON`) | **50** mục (trọng số $0.6\text{–}1.8$) | **47** mục (trọng số $0.6\text{–}1.8$) | Gồm cả từ ghép gạch dưới (`tử_tế: 1.6`), tiếng lóng MXH (`peak`, `goated`, `w`) & emoji (`❤️`, `🔥`). |
| Từ điển Âm (`*_NEGATIVE_LEXICON`) | **68** mục (trọng số $0.3\text{–}2.0$) | **40** mục (trọng số $1.1\text{–}1.9$) | Gồm các từ nhạy cảm ngữ cảnh (`drama: 0.9`, `mắc_cười: 0.3`) & emoji (`🤮`, `🤬`). |
| Từ phủ định (`*_NEGATION_WORDS`) | **10** từ (`không`, `chẳng`, `chả`, `đéo`, `chưa`, `hổng`, `đừng`, `chớ`, `hông`, `hem`) | **19** từ (`not`, `no`, `never`, `don't`/`dont`, `can't`/`cant`...) | Kiểm tra cửa sổ 2 token đứng ngay trước từ sắc thái. |
| Phó từ tăng cường (`*_INTENSIFIERS_HIGH`) | **14** từ (`quá`, `rất`, `cực`, `cực_kỳ`, `vãi`, `vcl`, `lắm`...) | **12** từ (`so`, `very`, `really`, `super`, `freaking`, `fucking`...) | Hệ số nhân $\times 1.35$ (`max(multiplier, 1.35)`). |
| Phó từ giảm nhẹ (`*_INTENSIFIERS_LOW`) | **5** từ (`hơi`, `tạm`, `khá`, `chút`, `tí`) | **5** từ (`slightly`, `kinda`, `kind`, `bit`, `little`) | Hệ số nhân $\times 0.70$ (`min(multiplier, 0.70)`). |
| Cụm đánh dấu đặc biệt | **4** cụm leo thang (`"chứ không"`, `"chứ ko"`, `"không chỉ"`, `"hơn cả"`) | `"no more"` trước `"love"` | Ngăn đảo dấu sai trong câu leo thang VI; ép đảo dấu cho `"no more love"` trong EN. |

### Cơ chế tính điểm từng token & Quy đổi xác suất (`_to_probs`)

1. **Cửa sổ cường độ $\pm 2$ token:** Với mỗi token $t_i$ mang trọng số gốc $w_0 > 0$, xét tối đa 2 token trước và 2 token sau (`tokens[max(0, i-2):i] + tokens[i+1:min(L, i+3)]`). Nếu có từ tăng cường mạnh $\to m = 1.35$; nếu có từ giảm nhẹ $\to m = 0.70$.
2. **Rút gọn ký tự lặp (riêng EN):** Với tiếng Anh, trước khi tra từ điển, token $t_i$ được thử lần lượt: dạng gốc $t_i$ $\to$ rút gọn $\ge 3$ ký tự lặp về 2 (`re.sub(r"(.)\1{2,}", r"\1\1", tok)`) $\to$ (với từ dương) rút gọn $\ge 2$ ký tự lặp về 1 (`re.sub(r"(.)\1+", r"\1", tok)`), giúp bắt chuẩn các dạng như `"wowwwww"`, `"peaaak"`.
3. **Cửa sổ phủ định $2$ token trước:**
   - **Với `vi`:** Nếu gặp từ phủ định trong `tokens[max(0, i-2):i]`:
     - Nếu là từ âm (`neg_w > 0`) và cả câu chứa cụm leo thang (`_VI_ESCALATION_MARKERS`, vd *"nói xấu chứ không phải khen"*) $\to$ **không đảo dấu** (`is_negated = False`).
     - Nếu bị phủ định: từ dương chuyển sang âm với hệ số `0.90` ($\text{neg\_sum} \leftarrow \text{neg\_sum} + 0.90 \cdot w_0 m$); từ âm chuyển nhẹ sang dương với hệ số `0.40` ($\text{pos\_sum} \leftarrow \text{pos\_sum} + 0.40 \cdot w_0 m$).
   - **Với `en`:** Tương tự, có thêm điều kiện `if tok == "love" and "no more" in lower_full: is_negated = True`. Hệ số đảo chiều là `0.85` (dương bị phủ định) và `0.45` (âm bị phủ định).
4. **Ánh xạ mũ `_to_probs(pos_sum, neg_sum)`:**
   - Nếu $\text{strength} = S_{\text{pos}} + S_{\text{neg}} < 0.15$ (câu không có tín hiệu từ điển rõ ràng): trả mặc định `{"POS": 0.15, "NEG": 0.15, "NEU": 0.70}`.
   - Ngược lại, tính giá trị mũ bị chặn trần để tránh tràn số:

$$
\begin{aligned}
r_{\text{POS}} &= \exp\!\big(\min(6.0,\; 1.15 \cdot S_{\text{pos}})\big), \quad r_{\text{NEG}} = \exp\!\big(\min(6.0,\; 1.15 \cdot S_{\text{neg}})\big) \\
r_{\text{NEU}} &= \exp\!\big(\max(0.0,\; 1.20 - 0.35 \cdot \lvert S_{\text{pos}} - S_{\text{neg}} \rvert)\big) \\
P_{\text{lex}}(c) &= \text{round}\!\left(\frac{r_c}{r_{\text{POS}} + r_{\text{NEG}} + r_{\text{NEU}}},\; 4\right), \quad c \in \{\text{POS}, \text{NEG}, \text{NEU}\}
\end{aligned}
$$

---

## 7. Tầng Deep Learning (5 Mô hình Transformer Chuyên biệt)

Ở chế độ `--engine hybrid` (mặc định), ngôn ngữ nào đạt đủ ngưỡng `len(positions) >= min_dl_lang_count` (mặc định `5`) sẽ được nạp lười (lazy load) qua `_HFSequenceClassifier` ([`src/models/sentiment_engine.py`](src/models/sentiment_engine.py)):

### 7.1. Danh mục 5 mô hình HuggingFace & Lý do chọn đầu vào (`cleaned_text` vs `segmented_text`)

| Ngôn ngữ | Vai trò | Mã mô hình HuggingFace mặc định | Văn bản đầu vào | Ánh xạ nhãn gốc $\to$ Hệ thống |
| :---: | :--- | :--- | :--- | :--- |
| `vi` | Polarity phụ (MXH) | `5CD-AI/Vietnamese-Sentiment-visobert` (**ViSoBERT**) | `cleaned_text` | `_norm_vi_polarity_label`: `LABEL_0/NEG -> NEG`, `LABEL_1/POS -> POS`, `LABEL_2/NEU -> NEU`. |
| `vi` | Polarity chính | `wonrax/phobert-base-vietnamese-sentiment` (**PhoBERT-Sentiment**) | `segmented_text` | `_norm_vi_polarity_label`: `NEG -> NEG`, `POS -> POS`, `NEU -> NEU`. |
| `vi` | Emotion 7 lớp | `visolex/phobert-emotion` (**PhoBERT-Emotion**) | `segmented_text` | `_norm_emotion_label`: khớp chuỗi con 7 cảm xúc (`enjoyment/joy/happy -> Enjoyment`, `neutral/other -> Other`...). |
| `en` | Polarity chính | `cardiffnlp/twitter-roberta-base-sentiment-latest` (**Twitter-RoBERTa**) | `cleaned_text` | `_norm_en_polarity_label`: `{0: NEG, 1: NEU, 2: POS}` (ưu tiên khớp chuỗi `POS`/`NEG`/`NEU`). |
| `en` | Emotion 7 lớp | `j-hartmann/emotion-english-distilroberta-base` (**DistilRoBERTa-Emotion**) | `cleaned_text` | `_norm_emotion_label`: ánh xạ `joy -> Enjoyment`, `neutral -> Other`, giữ nguyên 5 nhãn còn lại. |

**Tại sao PhoBERT dùng `segmented_text` trong khi ViSoBERT & RoBERTa dùng `cleaned_text`?**
- **PhoBERT** (`wonrax/phobert-base-vietnamese-sentiment`, `visolex/phobert-emotion`) dùng bộ từ vựng BPE 64k được huấn luyện tiền kỳ trên văn bản tiếng Việt **đã tách từ ghép bằng dấu gạch dưới** (ví dụ `dễ_thương`, `hài_lòng`). Nếu đưa câu thô không nối `_`, từ ghép sẽ bị xé lẻ thành đơn âm tiết rời rạc làm giảm mạnh độ chính xác.
- **ViSoBERT** (`5CD-AI/Vietnamese-Sentiment-visobert`, pre-trained bằng XLM-R/SentencePiece trên dữ liệu mạng xã hội Việt) và **Twitter-RoBERTa / DistilRoBERTa** (byte-level BPE) được huấn luyện trực tiếp trên văn bản thô không gạch dưới; truyền `cleaned_text` giúp bảo toàn emoji, teencode và phân phối subword gốc.

### 7.2. Tối ưu suy luận trong `_HFSequenceClassifier`

1. **Khử trùng lặp trước suy luận:** Gom các chuỗi giống nhau tuyệt đối (`unique_map`) để chỉ chạy forward pass 1 lần cho mỗi chuỗi duy nhất, sau đó ánh xạ ngược lại vị trí gốc.
2. **Sắp xếp giảm dần theo độ dài (`sorted_order`):** Các câu duy nhất được sắp theo `len(text)` giảm dần trước khi cắt batch (`max_length=256`), giúp padding của mỗi batch sát với độ dài thực của câu trong batch đó, giảm tính toán vô ích trên token `<pad>`.
3. **Tăng tốc phần cứng & Chống tràn VRAM/RAM:**
   - Khi `device == "cuda"` và `use_fp16 == True`, bọc suy luận trong `torch.amp.autocast("cuda", dtype=torch.float16)` và `torch.inference_mode()`.
   - Nếu `sequential_offload == True` (GPU `3.0–5.99` GB VRAM), mô hình bình thường nằm trên RAM (`cpu`), chỉ `.to("cuda")` đúng lúc thực thi `predict_proba` rồi `.to("cpu")` + `torch.cuda.empty_cache()` trong khối `finally`.
   - Khi chạy CPU với `--cpu-quantize` / `--device cpu_int8`, gọi `torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)`.
   - **OOM Recovery tự động:** Nếu gặp `OutOfMemoryError`/`RuntimeError` trên CUDA/MPS, tự động giảm đôi `batch_size` (`32 -> 16 -> 8`); nếu tại `batch_size = 8` vẫn lỗi, tự động chuyển mô hình về CPU an toàn và ghi chú vào `runtime_profile.fallback_notes`.

---

## 8. Công thức Tổ hợp, Hậu xử lý & Thang điểm

Toàn bộ phần tính toán xác suất cuối, quy tắc hậu xử lý và chấm điểm liên tục nằm trong `CommentAnalyzer.analyze_comments()` và `compute_polarity_score()` ([`src/models/sentiment_engine.py`](src/models/sentiment_engine.py)).

### 8.1. Trọng số động `_branch_weight` & Chuẩn hóa tiền hậu xử lý (Norm #1)

Mỗi nhánh mô hình $b$ xuất ra phân phối xác suất $P_b = \{p_c\}_{c \in \{\text{POS}, \text{NEG}, \text{NEU}\}}$. Gọi $p_{(1)} \ge p_{(2)}$ là 2 xác suất cao nhất của nhánh $b$, biên độ sắc nét (sharpness margin) là $\Delta_b = p_{(1)} - p_{(2)}$. Trọng số hiệu dụng của nhánh $b$ được điều tiết bởi:

$$
w_b = w_{b,0} \cdot \text{clamp}\big(0.55 + (p_{(1)} - p_{(2)}),\; 0.35,\; 1.35\big)
$$

Trong đó trọng số cơ sở $w_{b,0}$ phụ thuộc chế độ và ngôn ngữ:
- **Hybrid `vi` (khi `run_dl_vi = True`):** $w_{\text{PhoBERT},0} = 0.40$, $w_{\text{ViSoBERT},0} = 0.20$, $w_{\text{ML},0} = 0.25$, $w_{\text{Lex},0} = 0.15$.
- **Hybrid `en` (khi `run_dl_en = True`):** $w_{\text{RoBERTa},0} = 0.60$, $w_{\text{ML},0} = 0.25$, $w_{\text{Lex},0} = 0.15$.
- **Classical hoặc nhánh thiểu số `< min_dl_lang_count`:** $w_{\text{ML},0} = 0.85$, $w_{\text{Lex},0} = 0.15$.

**Chuẩn hóa #1 (Trước 4 luật hậu xử lý):**

$$
P^{(1)}(c) = \frac{\sum_b w_b \, P_b(c)}{\sum_{k \in \{\text{POS}, \text{NEG}, \text{NEU}\}} \sum_b w_b \, P_b(k)}
$$

Chuẩn hóa ngay sau tổ hợp đảm bảo các hệ số cộng (`+0.10`, `+0.12`, `+0.08`) ở bước 4 luật hậu xử lý có cường độ đồng nhất bất kể tổng trọng số $\sum_b w_b$ lớn hay nhỏ.

### 8.2. Tinh chỉnh xác suất 7 cảm xúc (`_apply_emotion_cues()`)

Trước khi chạy 4 luật Polarity, phân phối cảm xúc thô `raw_emo_probs` (từ DL Emotion hoặc `emo_ensemble`) đi qua `_apply_emotion_cues()` trên `cleaned_text` và `original_text`. Mọi từ khóa cảm xúc đều được kiểm tra qua `_has_active_cue()` (khớp ranh giới từ `(?<!\w)cue(?!\w)` và **KHÔNG** bị tiền tố phủ định `_NEGATION_PREFIX_PATTERN` như `không`, `chẳng`, `not`, `never`... đứng trong 18 ký tự ngay trước đó):

| Điều kiện kích hoạt | Nhãn cảm xúc tác động | Công thức khuếch đại tỷ lệ (Multiplicative + Additive) |
| :--- | :--- | :--- |
| `_has_active_cue(cleaned, _ANGER_CUES)` | `Anger` | $P(\text{Anger}) \leftarrow P(\text{Anger}) \times 1.30 + 0.08$ |
| `_has_active_cue(cleaned, _DISGUST_CUES)` | `Disgust` | $P(\text{Disgust}) \leftarrow P(\text{Disgust}) \times 1.30 + 0.08$ |
| `_has_active_cue(cleaned, _FEAR_CUES)` | `Fear` | $P(\text{Fear}) \leftarrow P(\text{Fear}) \times 1.35 + 0.08$ |
| `_has_active_cue(cleaned, _SADNESS_CUES) and not has_empathy_praise and not has_laugh` | `Sadness` | $P(\text{Sadness}) \leftarrow P(\text{Sadness}) \times 1.25 + 0.06$ |
| `(active(_JOY_CUES) or has_empathy_praise) and not has_harsh_insult` | `Enjoyment` | $P(\text{Enjoyment}) \leftarrow P(\text{Enjoyment}) \times 1.25 + 0.08$ |
| `elif has_laugh and not has_harsh_insult` | `Enjoyment` | $P(\text{Enjoyment}) \leftarrow P(\text{Enjoyment}) \times 1.15 + 0.05$ |

Cuối cùng chuẩn hóa tổng 7 lớp về `1.0` (làm tròn 4 chữ số thập phân) để chọn `emotion_label = argmax` và `emotion_confidence`.

### 8.3. Bốn luật hậu xử lý Polarity tuần tự & Chuẩn hóa #2

Trên phân phối đã chuẩn hóa $P^{(1)}$, hệ thống áp dụng tuần tự **4 luật ngữ cảnh & cảm xúc**:

1. **Luật 1 — Bảo vệ thực thể video & Lời khen xúc động:**
   - Điều kiện: `has_empathy_praise and not has_disagree_cue and not has_harsh_insult and not has_sarcasm`.
   - Trong đó thực thể bảo vệ (`protected_media_terms`) lấy từ `doi_tuong_chinh` & `tu_khoa` của `media_context.json` (giữ token $\ge 3$ ký tự hoặc từ viết hoa $\ge 2$ ký tự).
   - Tác động: `pos_mult = 1.30 if hits_protected_media_term else 1.25`;
     $P(\text{POS}) \leftarrow P(\text{POS}) \cdot \text{pos\_mult} + 0.10$, $\quad P(\text{NEG}) \leftarrow P(\text{NEG}) \times 0.65$.
2. **Luật 2 — Giảm phạt `NEG` giả cho bình luận trêu vui có tiếng cười:**
   - Điều kiện: `has_laugh and not has_sarcasm and not has_disagree_cue and not has_harsh_insult`.
   - Nếu video thuộc nhóm hài/giải trí (`is_humor_media` khớp `_HUMOR_MEDIA_MARKERS`):
     $P(\text{NEG}) \leftarrow P(\text{NEG}) \times 0.70$, $\quad P(\text{POS}) \leftarrow P(\text{POS}) \times 1.15 + 0.04$.
   - Ngược lại, nếu $P(\text{NEG}) < 0.72$:
     $P(\text{NEG}) \leftarrow P(\text{NEG}) \times 0.80$, $\quad P(\text{POS}) \leftarrow P(\text{POS}) \times 1.10 + 0.03$.
3. **Luật 3 — Nắn các ca phản bác / mỉa mai bị nhận nhầm thành `POS`:**
   - Điều kiện: `has_disagree_cue and P(POS) > P(NEG)`.
   - Tác động: $P(\text{POS}) \leftarrow P(\text{POS}) \times 0.60$, $\quad P(\text{NEG}) \leftarrow P(\text{NEG}) \times 1.25 + 0.12$.
4. **Luật 4 — Nhất quán Emotion–Polarity:**
   - Điều kiện: `not has_empathy_praise and emo_label in {"Anger", "Disgust", "Fear"} and emo_conf >= 0.60 and P_lex(NEG) >= 0.55`.
   - Tác động: $P(\text{NEG}) \leftarrow P(\text{NEG}) \times 1.25 + 0.08$, $\quad P(\text{POS}) \leftarrow P(\text{POS}) \times 0.70$.

**Chuẩn hóa #2:**

$$
P_{\text{final}}(c) = \text{round}\!\left(\frac{P_{\text{post}}(c)}{\sum_{k \in \{\text{POS}, \text{NEG}, \text{NEU}\}} P_{\text{post}}(k)},\; 4\right), \quad \text{pol\_label} = \arg\max_c P_{\text{final}}(c)
$$

**Bộ giảm nhiễu cảm xúc EN trung tính ở chế độ Classical (Classical EN Neutral Emotion Dampener):**
Khi chạy không dùng Deep Learning cho tiếng Anh (`not used_dl_for_item and lang == "en"`), nếu `pol_label == "NEU"` và `emo_label != "Other"` với `emo_conf < 0.72` và câu không chứa từ khóa cảm xúc mạnh (`_has_strong_emotion_cue`), hệ thống chuyển nhãn về `"Other"` và gán `emo_conf = round(max(0.50, 1.0 - emo_conf), 4)` nhằm ngăn mô hình ML cổ điển gắn nhầm các câu hỏi/mô tả trung tính EN thành `Anger`.

### 8.4. Thang điểm cực tính liên tục (`compute_polarity_score()`)

Từ `P_final`, tính khoảng biên tự tin $\text{margin} = p_{(1)} - p_{(2)}$ và hệ số hích cảm xúc `nudge`:

$$
\text{nudge} = \begin{cases}
-0.06 \cdot \text{emo\_conf} & \text{nếu } \text{emo\_label} \in \{\text{Anger}, \text{Disgust}\} \land \text{emo\_conf} \ge 0.55 \\
-0.03 \cdot \text{emo\_conf} & \text{nếu } \text{emo\_label} \in \{\text{Sadness}, \text{Fear}\} \land \text{emo\_conf} \ge 0.60 \\
+0.05 \cdot \text{emo\_conf} & \text{nếu } \text{emo\_label} = \text{Enjoyment} \land \text{emo\_conf} \ge 0.55 \\
0.0 & \text{trường hợp khác}
\end{cases}
$$

$$
\text{raw} = \big(P_{\text{final}}(\text{POS}) - P_{\text{final}}(\text{NEG})\big) \cdot (0.65 + 0.35 \cdot \text{margin}) + \text{nudge}
$$

Điểm cuối cùng bị khóa vào **3 dải không chồng lấn** khớp tuyệt đối với `polarity_label`:

$$
\text{polarity\_score} = \text{round}\!\left(\begin{cases}
\text{clip}\big(\min(\text{raw},\; -0.16),\; -1.0,\; -0.16\big) & \text{nếu } \text{pol\_label} = \text{NEG} \\
\text{clip}\big(\text{raw} \cdot (1.0 - 0.6 \cdot P_{\text{final}}(\text{NEU})),\; -0.14,\; +0.14\big) & \text{nếu } \text{pol\_label} = \text{NEU} \\
\text{clip}\big(\max(\text{raw},\; +0.16),\; +0.16,\; +1.0\big) & \text{nếu } \text{pol\_label} = \text{POS}
\end{cases},\; 4\right)
$$

### 8.5. Liên hệ ngữ cảnh video (`_compute_context_alignment()`) & Cờ rà soát (`needs_audit`)

- **`_compute_context_alignment()`** đối chiếu `is_on_topic`, `polarity_label`, `polarity_confidence`, `has_sarcasm_signal`, `_AGREEMENT_CUE_PATTERN`, `_DISAGREEMENT_CUE_PATTERN`, và `_CONTROVERSY_MARKERS` để sinh nhãn `context_alignment` và cờ phụ `extra_needs_audit` (bật `True` khi: có mỉa mai; `is_on_topic` + `POS` nhưng có từ phản bác; `is_on_topic` + `NEG` nhưng có từ đồng tình hoặc video chủ đề tranh cãi; `is_on_topic` + `NEU` với `pol_conf < 0.70`).
- **Cờ `needs_audit`** (xuất ra `needs_review` trong CSV) bật `True` nếu thỏa mãn **bất kỳ** điều kiện nào sau đây:
  - *Khi dùng DL (`used_dl_for_item = True`):* `(pred_visobert != "" and pred_dl_primary != pred_visobert)` $\lor$ `(pred_nbsvm != "" and pred_svm != pred_nbsvm)` $\lor$ `(pol_conf < 0.65)` $\lor$ `has_sarcasm_signal` $\lor$ `extra_needs_audit`.
  - *Khi không dùng DL (`used_dl_for_item = False`):* `(pred_nbsvm != "" and pred_svm != pred_nbsvm)` $\lor$ `(pred_lr != "" and pred_svm != "" and pred_lr != pred_svm)` $\lor$ `(pred_ml_ensemble != "" and pol_label != pred_ml_ensemble)` $\lor$ `(pol_conf < 0.65)` $\lor$ `has_sarcasm_signal` $\lor$ `extra_needs_audit`.

### 8.6. Ánh xạ đầu ra Giai đoạn 3 sang các tệp kết quả (`outputs/<run_name>/`)

Mọi kết quả tính được ở Giai đoạn 3 được `GĐ 5` ghi trực tiếp ra bộ tệp đầu ra như sau *(xem chi tiết toàn bộ schema & cách đọc tại [ARCHITECTURE_AND_DATA_GUIDE.md](ARCHITECTURE_AND_DATA_GUIDE.md#5-từ-điển-dữ-liệu--ý-nghĩa-kết-quả-đầu-ra-outputsrun_name))*:

| Đại lượng tạo ra ở Giai đoạn 3 | Xuất vào tệp đầu ra nào? | Ý nghĩa đối với người đọc |
| :--- | :--- | :--- |
| `polarity`, `polarity_vi`, `polarity_score`, `polarity_confidence_pct`, `emotion`, `emotion_vi`, `emotion_confidence_pct`, `needs_audit` | `final_results.csv`, `detailed_model_outputs.csv`, `report.html` | Kết quả chính thức về thái độ, cường độ và cảm xúc của từng bình luận sạch. |
| `score_pos`, `score_neg`, `score_neu`, `pred_lr..pred_nbsvm`, `pred_ml_ensemble`, `pred_lexicon`, `pred_phobert`, `pred_visobert`, `pred_roberta`, `context_alignment` | `detailed_model_outputs.csv`, `report.html` (**Comment X-Ray**) | Xác suất sau Norm #2 và phiếu bầu từng nhánh mô hình để kiểm toán ca khó. |
| Thống kê tổng hợp mô hình, `inference_time_sec` | `model_comparison.csv`, `report.json`, `dashboard_models.png` | Bảng & biểu đồ đối chiếu tỷ lệ `POS/NEU/NEG` và tốc độ thực thi theo tầng. |
| `confidence_distribution` (`Cao >=80%`, `Trung bình 65–80%`, `Cần rà soát <65%`), `branch_agreement_pct`, `classical_ml_benchmark` | `report.json`, `dashboard_models.png`, `report.html` | Thước đo độ tự tin và mức độ đồng thuận của các mô hình trên chính video đang chạy. |

---

## 9. 2 Ví dụ Truy vết Số học Thực tế (1 VI + 1 EN) & Ma trận Hướng dẫn Sử dụng

### 9.1. Ví dụ 1 — Bình luận Tiếng Việt thật từ `outputs/7712874877576891669/` (`stt = 2`)

- **Ngữ cảnh video (`data/7712874877576891669/media_context.json`):** Video hamster ăn táo, `muc_dich_chinh = "Giải trí / Hài hước"` $\implies$ **`is_humor_media = True`** (khớp từ khóa `"hài"`, `"giải trí"` trong `_HUMOR_MEDIA_MARKERS`).
- **Dữ liệu bình luận (`reply_id = 7713187942735725333`):**
  - Nguyên văn: `"bro có thể đã quá ám ảnh về cái đó à😂"`
  - `cleaned_text`: `"bro có thể đã quá ám ảnh về cái đó à😂"`
  - `segmented_text`: `"bro có_thể đã quá ám_ảnh về cái đó à 😂"`
  - Cờ GĐ 2: `is_on_topic = False`, `context_relevance = 0.0867`, `has_sarcasm_signal = False`.
- **Bước 1 — Đầu ra xác suất 4 nhánh Polarity & PhoBERT Emotion:**
  - `PhoBERT`: `POS=0.0730, NEG=0.2952, NEU=0.6318` $\to$ `NEU`, $\text{margin} = 0.6318 - 0.2952 = 0.3366$, $\text{sharpness} = \text{clamp}(0.55 + 0.3366) = 0.8866 \implies w_{\text{Pho}} = 0.40 \times 0.8866 = \mathbf{0.35464}$
  - `ViSoBERT`: `POS=0.9779, NEG=0.0184, NEU=0.0037` $\to$ `POS`, $\text{margin} = 0.9595$, $\text{sharpness} = 1.35$ (kịch trần) $\implies w_{\text{Viso}} = 0.20 \times 1.35 = \mathbf{0.27000}$
  - `ML Meta-Ensemble (VI)`: `POS=0.0182, NEU=0.0443, NEG=0.9376` $\to$ `NEG`, $\text{margin} = 0.8933$, $\text{sharpness} = 1.35 \implies w_{\text{ML}} = 0.25 \times 1.35 = \mathbf{0.33750}$
  - `Lexicon (VI)`: `POS=0.1500, NEG=0.1500, NEU=0.7000` $\to$ `NEU` (không có từ điển VI khớp, `strength=0`), $\text{margin} = 0.55$, $\text{sharpness} = 1.10 \implies w_{\text{Lex}} = 0.15 \times 1.10 = \mathbf{0.16500}$
  - `PhoBERT-Emotion` (thô): `Sadness=0.9316, Fear=0.0488, Enjoyment=0.0073, Surprise=0.0066, Other=0.0029, Anger=0.0019, Disgust=0.0008`.
- **Bước 2 — Tổ hợp có trọng số & Chuẩn hóa #1:**

$$
\begin{aligned}
\text{raw}(\text{POS}) &= 0.35464(0.0730) + 0.27(0.9779) + 0.3375(0.0182) + 0.165(0.15) = 0.320814 \\
\text{raw}(\text{NEG}) &= 0.35464(0.2952) + 0.27(0.0184) + 0.3375(0.9376) + 0.165(0.15) = 0.450848 \\
\text{raw}(\text{NEU}) &= 0.35464(0.6318) + 0.27(0.0037) + 0.3375(0.0443) + 0.165(0.70) = 0.355512
\end{aligned}
$$

  Tổng $= 1.127174 \implies$ **Norm #1:** $P^{(1)} = \{\text{POS}: 0.284618,\; \text{NEG}: 0.399981,\; \text{NEU}: 0.315401\}$. *(Chú ý: Lúc này `NEG` đang dẫn đầu!)*
- **Bước 3 — Hậu xử lý Cảm xúc (`_apply_emotion_cues()`):**
  - Câu chứa emoji `😂` $\implies$ `has_laugh = True`, không có từ chửi thô (`has_harsh_insult = False`) $\implies$ `Enjoyment` được cộng: $0.0073 \times 1.15 + 0.05 = 0.058395$.
  - Chuẩn hóa tổng 7 lớp $= 1.0510$ $\implies$ `Sadness` $= 0.9316 / 1.0510 = \mathbf{0.8864}$ (`88.64%`), `Enjoyment` $= 0.0556$. Nhãn cuối: **`Sadness` (`Buồn bã`, `88.64%`)**.
- **Bước 4 — 4 Luật Hậu xử lý Polarity & Chuẩn hóa #2:**
  - Luật 1 (Empathy): không kích hoạt.
  - **Luật 2 (Playful Laugh trên video hài `is_humor_media=True`):**

$$
\begin{aligned}
P(\text{NEG}) &\leftarrow 0.399981 \times 0.70 = 0.279987 \\
P(\text{POS}) &\leftarrow 0.284618 \times 1.15 + 0.04 = 0.367311 \\
P(\text{NEU}) &= 0.315401
\end{aligned}
$$

  - Luật 3 & Luật 4: không kích hoạt (`emo_label = Sadness`).
  - Tổng $= 0.962699 \implies$ **Norm #2:** **`POS: 0.3815`**, **`NEG: 0.2909`**, **`NEU: 0.3276`** $\implies$ **`polarity_label = POS` (`38.15%`)**! *(Khớp 100% 4 chữ số thập phân với `outputs/7712874877576891669/detailed_model_outputs.csv` dòng `stt=2`.)*
- **Bước 5 — Điểm số & Cờ rà soát:**
  - $\text{margin} = 0.3815 - 0.3276 = 0.0539$; `Sadness` $\ge 0.60 \implies \text{nudge} = -0.03 \times 0.8864 = -0.026592$.
  - $\text{raw} = (0.3815 - 0.2909)(0.65 + 0.35 \times 0.0539) - 0.026592 = 0.034007 < 0.16$.
  - Vì `pol_label == POS`, khóa chặn dưới vào dải `[+0.16, +1.0]` $\implies$ **`polarity_score = +0.16`**.
  - `context_alignment = "Ít liên quan / Bình luận ngoài lề"`, **`needs_review = True`** (vì `PhoBERT (NEU) != ViSoBERT (POS)` và `pol_conf = 0.3815 < 0.65`).

### 9.2. Ví dụ 2 — Bình luận Tiếng Anh thật từ video `data/7696041184199806222/` (`comment_id = 7698657422457635597`)

- **Dữ liệu bình luận (`comment_id = 7698657422457635597`):**
  - Nguyên văn / `cleaned_text` / `segmented_text`: `"I fucking love my city man"`
  - Cờ GĐ 2: `is_on_topic = False`, `context_relevance = 0.0581`, `has_sarcasm_signal = False`.
- **Bước 1 — Đầu ra xác suất 3 nhánh Polarity & DistilRoBERTa Emotion:**
  - `Twitter-RoBERTa`: `POS=0.9708, NEG=0.0125, NEU=0.0167` $\to$ `POS`, $\text{margin} = 0.9541$, $\text{sharpness} = 1.35 \implies w_{\text{Rob}} = 0.60 \times 1.35 = \mathbf{0.810000}$
  - `ML Meta-Ensemble (EN)`: `POS=0.2892, NEU=0.1338, NEG=0.5770` $\to$ `NEG` *(ML cổ điển bị từ `"fucking"` kéo sang `NEG`)*, $\text{margin} = 0.2878$, $\text{sharpness} = 0.55 + 0.2878 = 0.8378 \implies w_{\text{ML}} = 0.25 \times 0.8378 = \mathbf{0.209450}$
  - `Lexicon (EN)`: Từ `"fucking"` thuộc `_EN_INTENSIFIERS_HIGH` ($\times 1.35$) đứng ngay trước `"love"` ($w_0 = 1.6$) $\implies S_{\text{pos}} = 1.6 \times 1.35 = 2.16, \; S_{\text{neg}} = 0.0$. Qua `_to_probs()`: `POS=0.8241, NEG=0.0687, NEU=0.1072` $\to$ `POS`, $\text{margin} = 0.7169$, $\text{sharpness} = 1.2669 \implies w_{\text{Lex}} = 0.15 \times 1.2669 = \mathbf{0.190035}$
  - `DistilRoBERTa-Emotion`: `Anger=0.8240` (từ batch inference), `Enjoyment=0.0832`, ... $\implies$ `_apply_emotion_cues()` không có cue nào $\implies$ **`Anger` (`Tức giận`, `82.40%`)**.
- **Bước 2 — Tổ hợp có trọng số & Chuẩn hóa #1:**

$$
\begin{aligned}
\text{raw}(\text{POS}) &= 0.81(0.9708) + 0.20945(0.2892) + 0.190035(0.8241) = 1.003529 \\
\text{raw}(\text{NEG}) &= 0.81(0.0125) + 0.20945(0.5770) + 0.190035(0.0687) = 0.144033 \\
\text{raw}(\text{NEU}) &= 0.81(0.0167) + 0.20945(0.1338) + 0.190035(0.1072) = 0.061923
\end{aligned}
$$

  Tổng $= 1.209485 \implies$ **Norm #1:** **`POS: 0.8297`**, **`NEG: 0.1191`**, **`NEU: 0.0512`**.
- **Bước 3 — Kiểm tra 4 Luật Hậu xử lý & Norm #2:**
  - Luật 1, 2, 3: không kích hoạt.
  - **Luật 4 (Emotion–Polarity):** Dù `emo_label = Anger` (`0.8240 >= 0.60`), **nhưng `lex_res["scores"]["NEG"] = 0.0687 < 0.55`**! Nhờ chốt chặn kép từ `Lexicon` (hiểu rằng `"fucking love"` là nhấn mạnh tích cực chứ không phải chửi bới), Luật 4 **không phạt oan `POS` thành `NEG`**!
  - **Norm #2:** giữ nguyên **`POS: 0.8297` (`82.97%`), `NEG: 0.1191`, `NEU: 0.0512`**.
- **Bước 4 — Điểm số & Cờ rà soát:**
  - $\text{margin} = 0.8297 - 0.1191 = 0.7106$; `Anger >= 0.55` $\implies \text{nudge} = -0.06 \times 0.8240 = -0.04944$.
  - $\text{raw} = (0.8297 - 0.1191)(0.65 + 0.35 \times 0.7106) - 0.04944 = 0.63862 - 0.04944 = 0.58918 \approx \mathbf{+0.5892}$.
  - **`needs_review = False`** (`pol_conf = 0.8297 >= 0.65`, không có `ViSoBERT`, `svm == nbsvm == POS`).

### 9.3. Ma trận Hướng dẫn Sử dụng & Thời gian Thực nghiệm

Số liệu thời gian thực tế trích từ báo cáo kiểm chứng trên máy `NVIDIA GeForce RTX 3050 Laptop (4 GB VRAM)` + 12 luồng CPU (`160` comment hợp lệ ở tập VI `7712874877576891669`; `174` comment hợp lệ ở tập EN `7696041184199806222`):

| Kịch bản chạy | Lệnh CLI | Thời gian GĐ 3 | Tổng thời gian | Khi nào nên dùng |
| :--- | :--- | :---: | :---: | :--- |
| **Hybrid GPU mặc định** *(Core Top-5 + DL)* | `--engine hybrid` | **`4.130s`** *(7712874877576891669)* / `5.814s–10.259s` *(tổng quát)* | **`9.594s`** *(7712874877576891669)* | **Khuyến nghị mặc định** cho cả VI và EN (tập EN `7696041184199806222`: GĐ 3 ~`6.97s–13.58s`). |
| **Hybrid CPU** | `--engine hybrid --device cpu` | `11.346s` | `19.665s` | Máy không có GPU hoặc muốn nhường 100% VRAM; thêm `--cpu-quantize` để nén INT8. |
| **Thuần Classical ML** *(0% Deep Learning)* | `--engine classical` | **`2.003s`** | **`9.529s`** | Xử lý lô lớn hàng chục nghìn bình luận, môi trường thiếu PyTorch/VRAM hoặc cần tốc độ tối đa. |
| **Hybrid Full Models** *(10+1 & 6+1)* | `--engine hybrid --full-models` | `9.105s` | `17.545s` | Cần so sánh/nghiên cứu học thuật đủ cả 10 mô hình Polarity (`NB`, `CNB`, `RBF-SVM`, `RF`, `HistGB`) và 6 mô hình ML Emotion. |
| **Chặn nhánh thiểu số DL** | `--min-dl-lang-count 5` *(mặc định)* | — | — | Tự động bỏ qua nạp model Transformer 500 MB nếu 1 video VI chỉ lẫn `< 5` comment EN (như `en: 3` trong tập VI). |

### 9.4. Giới hạn Đã biết (Known Limitations)

1. **Lớp siêu hiếm trong EN Emotion (`Disgust` & `Other`):** Do `TweetEval` + `dair-ai/emotion` gần như thiếu mẫu `Disgust` và `Other` (chỉ có 6 mẫu kiểm thử mỗi lớp ở bộ test sau khi fix leakage), các mô hình Classical ML đơn lẻ cho EN Emotion đạt `F1` thấp trên 2 lớp này (`0.00–0.27`); ở chế độ `hybrid`, vấn đề này được bù đắp bởi `j-hartmann/emotion-english-distilroberta-base`.
2. **Mỉa mai ẩn ý phụ thuộc hoàn toàn ngữ cảnh video (không có emoji/từ phản bác):** Khi bình luận viết theo kiểu nghiêm túc bề mặt (không có `😂`, `🤣`, dấu ngoặc kép hay từ khóa `_DISAGREEMENT_CUE_PATTERN`), các mô hình GĐ 3 dễ gắn nhầm `POS`/`NEU` và dựa vào cờ `needs_audit` để chuyển qua AI Giai đoạn 4 (`--ai-audit`) thẩm định.
3. **Chi phí nạp `underthesea` lần đầu ở GĐ 2:** Dù xử lý thuần `process_batch` tiếng Việt chỉ mất ~`0.32s` (`0.099s` khi warm), việc import lười `underthesea` trên câu tiếng Việt đầu tiên trong tiến trình CLI mới mất `~4.5–5.5s` (tổng GĐ 2 `4.75s–5.68s`, trong khi tập thuần EN chỉ mất `0.083s`).
