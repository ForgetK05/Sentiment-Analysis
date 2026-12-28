"""Sinh báo cáo HTML tương tác tự chứa (offline) cho kết quả phân tích cảm xúc TikTok.

Luồng xử lý chính:
- Chuẩn hóa, thoát ký tự chống XSS và nhúng JSON an toàn vào thẻ `<script>`.
- Dựng biểu đồ cột ngang và cột chồng SVG cho sắc thái, cảm xúc, mức độ bám sát video và độ tin cậy.
- Tổng hợp thẻ kiến trúc 3 tầng, bảng so sánh mô hình, ma trận đồng thuận và benchmark offline.
- Đóng gói dữ liệu Comment X-Ray (theo chuỗi bình luận gốc–trả lời) và ghi ra `report.html`.
"""

from __future__ import annotations

# Thư viện chuẩn: thoát HTML chống XSS, tuần tự hóa JSON, thao tác đường dẫn và chú thích kiểu.
import html
import json
from pathlib import Path
from typing import Any, Sequence

# Hằng số nhãn cảm xúc và siêu dữ liệu mô hình từ tầng Classical ML.
from src.models.classical_ml import (
    EMOTION_LABELS,
    EMOTION_MODEL_META,
    EMOTION_VI_MAP,
    POLARITY_MODEL_META,
)

# Hằng số nhãn chuẩn và nhãn ngắn gọn cho bảng Classification Report & Confusion Matrix.
_POLARITY_LABELS: tuple[str, ...] = ("POS", "NEU", "NEG")
_POLARITY_DISPLAY_MAP: dict[str, str] = {
    "POS": "Tích cực (POS)",
    "NEU": "Trung tính (NEU)",
    "NEG": "Tiêu cực (NEG)",
}
_POLARITY_SHORT_MAP: dict[str, str] = {
    "POS": "POS",
    "NEU": "NEU",
    "NEG": "NEG",
}
_EMOTION_SHORT_MAP: dict[str, str] = {
    "Anger": "Tức giận",
    "Sadness": "Buồn bã",
    "Fear": "Sợ hãi",
    "Enjoyment": "Vui vẻ",
    "Disgust": "Chán ghét",
    "Surprise": "Ngạc nhiên",
    "Other": "Khác",
}
# Bảng ánh xạ từ model_key sang (nhãn ngắn, thuộc tính dự đoán trên AnalyzedComment).
_POLARITY_ATTR_BY_KEY: dict[str, tuple[str, str]] = {
    "system_main": ("Hệ thống", "polarity_label"),
    "phobert": ("PhoBERT", "pred_phobert"),
    "visobert": ("ViSoBERT", "pred_visobert"),
    "roberta": ("RoBERTa", "pred_roberta"),
    "ml_ensemble": ("ML-Ens", "pred_ml_ensemble"),
    "lexicon": ("Lexicon", "pred_lexicon"),
    "tfidf_lr": ("LR", "pred_lr"),
    "tfidf_ridge": ("Ridge", "pred_ridge"),
    "tfidf_sgd": ("SGD", "pred_sgd"),
    "tfidf_svm": ("LinearSVM", "pred_svm"),
    "tfidf_nbsvm": ("NBSVM", "pred_nbsvm"),
    "tfidf_cnb": ("CNB", "pred_cnb"),
    "tfidf_nb": ("NB", "pred_nb"),
    "tfidf_rbf_svm": ("RBF-SVM", "pred_rbf_svm"),
    "tfidf_rf": ("RF", "pred_rf"),
    "tfidf_tree": ("HistGB", "pred_tree"),
}
_EMOTION_ATTR_BY_KEY: dict[str, str] = {
    "dl_emotion": "emotion_label",
    "emo_system_main": "emotion_label",
    "emo_ensemble": "emotion_ml_label",
    "emo_lr": "pred_emo_lr",
    "emo_ridge": "pred_emo_ridge",
    "emo_svm": "pred_emo_svm",
    "emo_nbsvm": "pred_emo_nbsvm",
    "emo_cnb": "pred_emo_cnb",
    "emo_sgd": "pred_emo_sgd",
}

# Bảng màu ngữ nghĩa cho 7 nhãn cảm xúc dùng chung giữa biểu đồ SVG, thẻ mẫu và Comment X-Ray.
EMOTION_COLOR_MAP: dict[str, str] = {
    "Enjoyment": "#22c55e",
    "Other": "#94a3b8",
    "Surprise": "#f59e0b",
    "Sadness": "#3b82f6",
    "Fear": "#8b5cf6",
    "Disgust": "#ea580c",
    "Anger": "#ef4444",
}

# Ánh xạ ngược từ nhãn cảm xúc tiếng Việt sang khóa tiếng Anh chuẩn để tra màu khi dữ liệu chỉ có nhãn VI.
_EMOTION_VI_TO_KEY: dict[str, str] = {v: k for k, v in EMOTION_VI_MAP.items()}

# Danh sách (tên hiển thị, tên thuộc tính trên đối tượng kết quả, tầng kiến trúc) cho phiếu bầu mô hình.
# Thứ tự được giữ cố định từ nhánh Deep Learning, Classical ML đến Luật/Từ điển để hiển thị nhất quán trong X-Ray.
_MODEL_VOTE_SPECS: tuple[tuple[str, str, str], ...] = (
    # Tầng 1: Deep Learning (Transformer)
    ("PhoBERT (VI)", "pred_phobert", "dl"),
    ("ViSoBERT (Social VI)", "pred_visobert", "dl"),
    ("Twitter-RoBERTa (EN)", "pred_roberta", "dl"),
    # Tầng 2: Classical ML (Meta-Ensemble và các mô hình cơ sở)
    ("ML Meta-Ensemble", "pred_ml_ensemble", "ml"),
    ("Logistic Regression", "pred_lr", "ml"),
    ("Ridge Classifier", "pred_ridge", "ml"),
    ("SGD Classifier", "pred_sgd", "ml"),
    ("Linear SVM", "pred_svm", "ml"),
    ("NBSVM", "pred_nbsvm", "ml"),
    ("Complement NB", "pred_cnb", "ml"),
    ("Multinomial NB", "pred_nb", "ml"),
    ("RBF Kernel SVM", "pred_rbf_svm", "ml"),
    ("Random Forest", "pred_rf", "ml"),
    ("HistGradientBoosting", "pred_tree", "ml"),
    # Tầng 3: Từ điển sắc thái song ngữ & luật
    ("Bilingual Lexicon + Rules", "pred_lexicon", "rule"),
)


def _esc(val: Any) -> str:
    """Thoát ký tự HTML đặc biệt (kể cả dấu nháy) để chống XSS khi chèn dữ liệu động.

    Args:
        val: Giá trị bất kỳ cần đưa vào HTML hoặc thuộc tính thẻ.

    Returns:
        Chuỗi đã được escape an toàn; trả về chuỗi rỗng nếu `val` là None.
    """
    # Chuyển None thành chuỗi rỗng và bật quote=True để an toàn cả trong thuộc tính HTML.
    return html.escape(str(val if val is not None else ""), quote=True)


def _safe_json_for_script(obj: Any) -> str:
    """Tuần tự hóa đối tượng Python thành JSON an toàn khi nhúng trong thẻ `<script>`.

    Args:
        obj: Cấu trúc dữ liệu có thể tuần tự hóa bằng JSON.

    Returns:
        Chuỗi JSON gọn đã vô hiệu hóa `</script>` và ký tự phân tách dòng Unicode.
    """
    # Dùng ensure_ascii=False để giữ tiếng Việt gọn nhẹ, loại bỏ khoảng trắng thừa để giảm dung lượng HTML.
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    # Thoát `</` để ngăn đóng sớm thẻ <script>, đồng thời thoát U+2028/U+2029 gây lỗi parser JS cũ.
    return raw.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _clean_feature_label(raw_feat: str) -> str:
    """Đổi tiền tố kỹ thuật của đặc trưng TF-IDF/lexicon thành nhãn tiếng Việt dễ đọc.

    Args:
        raw_feat: Tên đặc trưng thô từ pipeline trích xuất (ví dụ `word_tfidf__hay`).

    Returns:
        Nhãn đã bỏ tiền tố nội bộ và thêm mô tả loại đặc trưng.
    """
    # Chuẩn hóa None/rỗng thành chuỗi trước khi kiểm tra tiền tố.
    s = str(raw_feat or "")
    # Phân loại theo 3 nhóm đặc trưng: n-gram từ, n-gram ký tự và tín hiệu từ điển mạng xã hội.
    if s.startswith("word_tfidf__"):
        return f"Từ: {s[len('word_tfidf__'):]}"
    if s.startswith("char_tfidf__"):
        return f"Ký tự: {s[len('char_tfidf__'):]}"
    if s.startswith("social_lex__"):
        return f"Tín hiệu: {s[len('social_lex__'):]}"
    # Giữ nguyên nếu đặc trưng không thuộc các tiền tố chuẩn.
    return s


def _fmt_time(sec: Any) -> str:
    """Định dạng thời gian thực thi (giây) sang `ms` hoặc `s` cho giao diện báo cáo.

    Args:
        sec: Số giây (int, float hoặc chuỗi số).

    Returns:
        Chuỗi định dạng (ví dụ `142.3 ms`, `3.45 s`) hoặc dấu `—` nếu thiếu/lỗi.
    """
    # Bỏ qua sớm giá trị trống để không làm nhiễu bảng so sánh.
    if sec is None or sec == "":
        return "—"
    try:
        # Ép kiểu sang float để xử lý cả dữ liệu JSON dạng chuỗi số.
        val = float(sec)
    except (TypeError, ValueError):
        return "—"
    # Dưới 1 giây thì quy đổi sang mili-giây để nhìn rõ chênh lệch giữa các mô hình nhanh.
    if val < 1.0:
        return f"{val * 1000.0:.1f} ms"
    return f"{val:.2f} s"


def _row_ai_agreement(row: dict[str, Any]) -> float | None:
    """Lấy tỷ lệ % đồng thuận với AI đối chiếu, hỗ trợ cả khóa mới và khóa cũ `gemma`.

    Args:
        row: Một dòng dữ liệu trong `model_comparison.polarity_models`.

    Returns:
        Giá trị phần trăm dạng float hoặc None nếu không có dữ liệu đối chiếu.
    """
    # Ưu tiên khóa tổng quát `*_vs_ai_pct`, sau đó fallback về tên khóa cũ `*_vs_gemma_pct`.
    val = row.get("agreement_vs_ai_pct")
    if val is None:
        val = row.get("agreement_vs_gemma_pct")
    return float(val) if val is not None else None


def _row_ai_macro_f1(row: dict[str, Any]) -> float | None:
    """Lấy chỉ số Macro-F1 so với AI đối chiếu, tương thích khóa cũ `gemma`.

    Args:
        row: Một dòng dữ liệu trong bảng so sánh mô hình.

    Returns:
        Điểm Macro-F1 dạng float hoặc None nếu thiếu.
    """
    # Đọc khóa mới trước, fallback về khóa cũ để vẫn mở được artifact các lượt chạy trước.
    val = row.get("macro_f1_vs_ai")
    if val is None:
        val = row.get("macro_f1_vs_gemma")
    return float(val) if val is not None else None


def _row_ai_kappa(row: dict[str, Any]) -> float | None:
    """Lấy hệ số Cohen's Kappa so với AI đối chiếu, tương thích khóa cũ `gemma`.

    Args:
        row: Một dòng dữ liệu trong bảng so sánh mô hình.

    Returns:
        Hệ số Kappa dạng float hoặc None nếu thiếu.
    """
    # Ưu tiên tên khóa mới, fallback sang khóa cũ khi báo cáo cũ dùng tên `gemma`.
    val = row.get("cohen_kappa_vs_ai")
    if val is None:
        val = row.get("cohen_kappa_vs_gemma")
    return float(val) if val is not None else None


def _is_reference_row(row: dict[str, Any]) -> bool:
    """Kiểm tra dòng trong bảng so sánh có phải mốc tham chiếu LLM bên ngoài hay không.

    Args:
        row: Một dòng trong danh sách `polarity_models`.

    Returns:
        True nếu là dòng AI đối chiếu (reference), ngược lại là False.
    """
    # Nhận diện theo cả nhãn `tier` và danh sách `model_key` cố định của Gemma đối chiếu.
    return str(row.get("tier", "")) == "reference" or str(row.get("model_key", "")) in {
        "gemma4",
        "gemma4_emo",
    }


def _resolve_emotion_color(emotion_key_or_vi: str) -> str:
    """Tra mã màu hex cho nhãn cảm xúc, chấp nhận cả khóa tiếng Anh và tên tiếng Việt.

    Args:
        emotion_key_or_vi: Tên cảm xúc (ví dụ `Enjoyment` hoặc `Vui vẻ / Hào hứng`).

    Returns:
        Mã màu hex tương ứng; mặc định `#94a3b8` nếu không khớp.
    """
    # Loại khoảng trắng thừa rồi thử tra trực tiếp theo khóa tiếng Anh trước.
    raw = str(emotion_key_or_vi or "").strip()
    if raw in EMOTION_COLOR_MAP:
        return EMOTION_COLOR_MAP[raw]
    # Nếu đầu vào là nhãn tiếng Việt, ánh xạ ngược sang khóa chuẩn rồi lấy màu.
    mapped = _EMOTION_VI_TO_KEY.get(raw)
    if mapped and mapped in EMOTION_COLOR_MAP:
        return EMOTION_COLOR_MAP[mapped]
    # Dùng màu xám trung tính làm fallback cho nhãn lạ.
    return "#94a3b8"


def _tier_display_label(row: dict[str, Any]) -> str:
    """Quy đổi `model_key`/`tier`/`family` thành tên tầng kiến trúc hiển thị trong bảng.

    Args:
        row: Dòng thông tin một mô hình.

    Returns:
        Nhãn tầng tiếng Việt (`Hệ thống chính`, `Deep Learning`, `Classical ML...`, `Từ điển & Luật`).
    """
    # Lấy khóa mô hình và tầng kiến trúc để phân nhánh thứ tự ưu tiên từ trên xuống dưới.
    m_key = str(row.get("model_key", ""))
    tier = str(row.get("tier", "base"))
    if tier == "system" or m_key == "system_main":
        return "Hệ thống chính"
    if m_key in {"phobert", "visobert", "roberta", "dl_emotion"} or "Deep Learning" in str(
        row.get("family", "")
    ):
        return "Deep Learning"
    if m_key == "ml_ensemble" or tier == "ensemble":
        return "Classical ML (Tổ hợp)"
    if m_key == "lexicon":
        return "Từ điển & Luật"
    # Các mô hình Classical ML đơn lẻ mặc định vào nhóm cơ sở.
    return "Classical ML (Cơ sở)"


def _svg_horizontal_bars(
    items: Sequence[dict[str, Any]],
    width: int = 520,
    bar_height: int = 20,
    row_gap: int = 12,
    label_width: int = 148,
    value_width: int = 104,
) -> str:
    """Dựng biểu đồ cột ngang bằng SVG nội tuyến để hiển thị hoàn toàn offline.

    Args:
        items: Danh sách phần tử chứa `label`, `value`, tùy chọn `max_value`, `color`, `value_text`, `tooltip`.
        width: Chiều rộng viewBox của SVG.
        bar_height: Chiều cao mỗi thanh cột.
        row_gap: Khoảng cách dọc giữa hai dòng liên tiếp.
        label_width: Vùng dành cho nhãn bên trái.
        value_width: Vùng dành cho số liệu bên phải.

    Returns:
        Chuỗi HTML `<svg>...</svg>` hoặc đoạn văn báo trống nếu `items` rỗng.
    """
    # Trả về thông báo ngắn nếu không có mục dữ liệu nào để vẽ.
    if not items:
        return "<p class='muted'>Không có dữ liệu biểu đồ.</p>"

    # Tính toán tọa độ khung vẽ (trục thanh nền, khoảng đệm trên/dưới và tổng chiều cao SVG).
    row_step = bar_height + row_gap
    pad_top = 8
    pad_bottom = 6
    track_x = label_width + 8
    # Giữ bề rộng tối thiểu 80px để thanh biểu đồ không bị bẹp khi nhãn quá dài.
    track_w = max(80, width - track_x - value_width - 8)
    height = pad_top + len(items) * row_step - row_gap + pad_bottom
    # Xác định mẫu số lớn nhất làm thang chung; chặn dưới ở 1.0 để tránh chia cho 0.
    max_val = max((float(it.get("max_value") or it.get("value") or 0.0) for it in items), default=1.0)
    if max_val <= 0:
        max_val = 1.0

    rows_svg: list[str] = []
    # Tạo một nhóm `<g>` cho mỗi dòng gồm tooltip, nhãn trái, thanh nền, thanh giá trị và số liệu phải.
    for idx, it in enumerate(items):
        y = pad_top + idx * row_step
        val = max(0.0, float(it.get("value") or 0.0))
        local_max = float(it.get("max_value") or max_val) or 1.0
        # Giới hạn tỷ lệ trong [0, 1] để thanh màu không tràn khỏi rãnh nền.
        ratio = max(0.0, min(1.0, val / local_max))
        fill_w = round(track_w * ratio, 1)
        # Giữ độ rộng tối thiểu 3px cho giá trị dương rất nhỏ để người đọc vẫn nhìn thấy thanh.
        if val > 0 and fill_w < 3.0:
            fill_w = 3.0
        # Thoát HTML cho toàn bộ text và màu để tránh chèn mã qua nhãn dữ liệu.
        color = _esc(it.get("color") or "#3b82f6")
        label = _esc(it.get("label") or "")
        val_txt = _esc(it.get("value_text") or f"{val:.1f}")
        tooltip = _esc(it.get("tooltip") or f"{it.get('label', '')}: {it.get('value_text', '')}")
        # Canh dọc chữ theo đường cơ sở xấp xỉ giữa thanh.
        text_y = y + bar_height * 0.68
        rows_svg.append(
            f'<g>'
            f'<title>{tooltip}</title>'
            f'<text x="0" y="{text_y:.1f}" font-size="12.5" font-weight="600" fill="#1e293b">{label}</text>'
            f'<rect x="{track_x}" y="{y}" width="{track_w}" height="{bar_height}" rx="6" fill="#f1f5f9" />'
            f'<rect x="{track_x}" y="{y}" width="{fill_w}" height="{bar_height}" rx="6" fill="{color}" />'
            f'<text x="{track_x + track_w + 10}" y="{text_y:.1f}" font-size="12" font-weight="600" '
            f'fill="#475569" font-variant-numeric="tabular-nums">{val_txt}</text>'
            f'</g>'
        )

    # Gói toàn bộ nhóm dòng trong thẻ SVG co giãn theo chiều rộng container.
    return (
        f'<svg class="svg-chart" viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="Biểu đồ cột ngang">'
        f'{"".join(rows_svg)}'
        f'</svg>'
    )


def _svg_confidence_stacked_bars(conf_dist: dict[str, Any] | None) -> str:
    """Dựng biểu đồ cột chồng SVG cho các mức độ tin cậy, tách màu theo POS/NEU/NEG.

    Args:
        conf_dist: Từ điển chứa danh sách `buckets` (mỗi bucket có `label`, `pos`, `neu`, `neg`, `total`).

    Returns:
        Chuỗi HTML `<svg>...</svg>` hoặc đoạn văn thông báo nếu chưa có dữ liệu.
    """
    # Đọc danh sách nhóm độ tin cậy và thoát sớm khi trống.
    buckets = list((conf_dist or {}).get("buckets") or [])
    if not buckets:
        return "<p class='muted'>Chưa có dữ liệu phân bố độ tin cậy.</p>"

    # Khởi tạo kích thước bố cục cố định để khớp tỷ lệ với 3 biểu đồ còn lại ở Mục 1.
    width = 520
    bar_height = 22
    row_gap = 14
    label_width = 152
    value_width = 96
    track_x = label_width + 8
    track_w = max(80, width - track_x - value_width - 8)
    pad_top = 8
    pad_bottom = 6
    row_step = bar_height + row_gap
    height = pad_top + len(buckets) * row_step - row_gap + pad_bottom

    # Tính tổng mẫu (mẫu số %) và kích thước bucket lớn nhất (chuẩn hóa chiều dài thanh).
    grand_total = sum(int(b.get("total", 0) or 0) for b in buckets) or 1
    max_bucket = max((int(b.get("total", 0) or 0) for b in buckets), default=1) or 1

    rows_svg: list[str] = []
    # Lặp từng nhóm độ tin cậy để chia bề rộng thanh theo tỷ lệ POS -> NEU -> NEG.
    for idx, b in enumerate(buckets):
        y = pad_top + idx * row_step
        pos_c = int(b.get("pos", 0) or 0)
        neu_c = int(b.get("neu", 0) or 0)
        neg_c = int(b.get("neg", 0) or 0)
        # Ưu tiên trường `total` có sẵn, nếu thiếu thì cộng từ 3 sắc thái.
        tot = int(b.get("total", 0) or (pos_c + neu_c + neg_c))
        pct_all = round(tot * 100.0 / grand_total, 1)
        scale_w = track_w * (tot / max_bucket)

        # Quy đổi số lượng từng sắc thái thành bề rộng đoạn màu bên trong thanh đã scale.
        w_pos = (scale_w * pos_c / tot) if tot > 0 else 0.0
        w_neu = (scale_w * neu_c / tot) if tot > 0 else 0.0
        w_neg = (scale_w * neg_c / tot) if tot > 0 else 0.0

        # Xếp nối tiếp 3 đoạn trên cùng trục hoành.
        x_pos = track_x
        x_neu = x_pos + w_pos
        x_neg = x_neu + w_neu
        lbl = _esc(b.get("label") or b.get("key") or "")
        tooltip = _esc(f"{b.get('label', '')}: {tot} ({pct_all}%) — POS {pos_c} | NEU {neu_c} | NEG {neg_c}")
        text_y = y + bar_height * 0.68

        # Khởi tạo thanh nền xám rồi chỉ vẽ các đoạn có số lượng > 0.
        segs = [
            f'<rect x="{track_x}" y="{y}" width="{track_w}" height="{bar_height}" rx="6" fill="#f1f5f9" />'
        ]
        if w_pos > 0:
            segs.append(f'<rect x="{x_pos:.1f}" y="{y}" width="{w_pos:.1f}" height="{bar_height}" fill="#22c55e" />')
        if w_neu > 0:
            segs.append(f'<rect x="{x_neu:.1f}" y="{y}" width="{w_neu:.1f}" height="{bar_height}" fill="#94a3b8" />')
        if w_neg > 0:
            segs.append(f'<rect x="{x_neg:.1f}" y="{y}" width="{w_neg:.1f}" height="{bar_height}" fill="#ef4444" />')

        rows_svg.append(
            f'<g>'
            f'<title>{tooltip}</title>'
            f'<text x="0" y="{text_y:.1f}" font-size="12.5" font-weight="600" fill="#1e293b">{lbl}</text>'
            f'{"".join(segs)}'
            f'<text x="{track_x + track_w + 10}" y="{text_y:.1f}" font-size="12" font-weight="600" '
            f'fill="#475569" font-variant-numeric="tabular-nums">{tot} ({pct_all:.1f}%)</text>'
            f'</g>'
        )

    # Trả về khối SVG đầy đủ kèm aria-label mô tả.
    return (
        f'<svg class="svg-chart" viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="Phân bố độ tin cậy theo sắc thái">'
        f'{"".join(rows_svg)}'
        f'</svg>'
    )


def _fallback_confidence_distribution(analyzed: Sequence[Any]) -> dict[str, Any]:
    """Tự tính phân bố độ tin cậy và tỷ lệ đồng thuận nhánh khi summary không có sẵn.

    Args:
        analyzed: Danh sách đối tượng bình luận đã phân tích.

    Returns:
        Từ điển gồm `buckets` (3 ngưỡng tin cậy) và `branch_agreement_pct`.
    """
    # Định nghĩa 3 nhóm ngưỡng độ tin cậy chuẩn khớp với giao diện cảnh báo rà soát.
    buckets = [
        {"key": "high", "label": "Cao (≥80%)", "pos": 0, "neu": 0, "neg": 0, "total": 0},
        {"key": "medium", "label": "Trung bình (65–80%)", "pos": 0, "neu": 0, "neg": 0, "total": 0},
        {"key": "review", "label": "Cần rà soát (<65%)", "pos": 0, "neu": 0, "neg": 0, "total": 0},
    ]
    agree_cnt = 0
    comparable_cnt = 0
    # Duyệt từng bình luận để cộng dồn vào bucket và so nhãn nhánh chính với nhãn cuối.
    for a in analyzed:
        conf = float(getattr(a, "polarity_confidence", 0.0) or 0.0)
        if conf >= 0.80:
            bucket = buckets[0]
        elif conf >= 0.65:
            bucket = buckets[1]
        else:
            bucket = buckets[2]
        pol = str(getattr(a, "polarity_label", "NEU") or "NEU")
        if pol == "POS":
            bucket["pos"] += 1
        elif pol == "NEG":
            bucket["neg"] += 1
        else:
            bucket["neu"] += 1
        bucket["total"] += 1

        # So sánh nhánh ưu tiên (Deep Learning trước, fallback Classical ML Ensemble) với nhãn hệ thống cuối.
        branch_pred = str(
            getattr(a, "pred_dl_primary", "") or getattr(a, "pred_ml_ensemble", "") or ""
        )
        if branch_pred:
            comparable_cnt += 1
            if branch_pred == pol:
                agree_cnt += 1

    # Chặn chia cho 0 khi không có nhánh nào để đối chiếu.
    branch_pct = round(agree_cnt * 100.0 / comparable_cnt, 2) if comparable_cnt > 0 else 0.0
    return {"buckets": buckets, "branch_agreement_pct": branch_pct}


def _compute_agreement_matrix(
    analyzed: Sequence[Any],
    pol_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Tính ma trận % trùng nhãn giữa các mô hình đã thực sự chạy trên video.

    Args:
        analyzed: Danh sách bình luận đã có thuộc tính `pred_*`.
        pol_rows: Các dòng mô hình trong bảng so sánh (dùng xác định mô hình hoạt động).

    Returns:
        Từ điển `{"labels": [...], "matrix": [[float | None, ...], ...]}`.
    """
    # Ánh xạ từ `model_key` sang (nhãn ngắn trên trục heatmap, thuộc tính dự đoán trên bình luận).
    attr_by_key = {
        "tfidf_nb": ("NB", "pred_nb"),
        "tfidf_cnb": ("CNB", "pred_cnb"),
        "tfidf_lr": ("LR", "pred_lr"),
        "tfidf_ridge": ("Ridge", "pred_ridge"),
        "tfidf_sgd": ("SGD", "pred_sgd"),
        "tfidf_svm": ("LinearSVM", "pred_svm"),
        "tfidf_nbsvm": ("NBSVM", "pred_nbsvm"),
        "tfidf_rbf_svm": ("RBF-SVM", "pred_rbf_svm"),
        "tfidf_rf": ("RF", "pred_rf"),
        "tfidf_tree": ("HistGB", "pred_tree"),
        "ml_ensemble": ("ML-Ens", "pred_ml_ensemble"),
        "lexicon": ("Lexicon", "pred_lexicon"),
        "phobert": ("PhoBERT", "pred_phobert"),
        "visobert": ("ViSoBERT", "pred_visobert"),
        "roberta": ("RoBERTa", "pred_roberta"),
        "system_main": ("Hệ thống", "polarity_label"),
    }
    active_cols: list[tuple[str, list[str]]] = []
    seen_keys: set[str] = set()
    # Thu thập cột dự đoán của từng mô hình có dữ liệu, loại bỏ khóa trùng hoặc ngoài bảng ánh xạ.
    for row in pol_rows:
        key = str(row.get("model_key", ""))
        if key in seen_keys or key not in attr_by_key:
            continue
        short_lbl, attr = attr_by_key[key]
        vals = [str(getattr(a, attr, "") or "") for a in analyzed]
        # Với báo cáo cũ chưa ghi riêng pred_phobert/pred_roberta, lấy lại từ pred_dl_primary theo đúng ngôn ngữ.
        if not any(vals) and key in {"phobert", "roberta"}:
            target_lang = "vi" if key == "phobert" else "en"
            vals = [
                str(getattr(a, "pred_dl_primary", "") or "")
                if str(getattr(a, "language", "") or "") == target_lang
                else ""
                for a in analyzed
            ]
        # Chỉ đưa mô hình vào ma trận nếu có ít nhất một dự đoán khác rỗng.
        if any(vals):
            seen_keys.add(key)
            active_cols.append((short_lbl, vals))

    # Cần tối thiểu 2 mô hình mới tạo được ma trận so sánh cặp.
    if len(active_cols) < 2:
        return {"labels": [], "matrix": []}

    labels = [lbl for lbl, _ in active_cols]
    matrix: list[list[float | None]] = []
    # Tính tỷ lệ % trùng nhãn trên giao các bình luận mà cả hai mô hình cùng có dự đoán.
    for _, vals_a in active_cols:
        row_out: list[float | None] = []
        for _, vals_b in active_cols:
            pairs = [(a, b) for a, b in zip(vals_a, vals_b) if a and b]
            if not pairs:
                # Trả về None cho cặp khác ngôn ngữ không giao nhau (ví dụ PhoBERT và RoBERTa).
                row_out.append(None)
            else:
                same = sum(1 for a, b in pairs if a == b)
                row_out.append(round(same * 100.0 / len(pairs), 1))
        matrix.append(row_out)
    return {"labels": labels, "matrix": matrix}


def _build_branch_summary_cards(
    report: dict[str, Any],
    analyzed: Sequence[Any],
) -> list[dict[str, Any]]:
    """Tạo tối đa 4 thẻ tóm tắt theo từng tầng kiến trúc để hiển thị ở đầu Mục 4.

    Args:
        report: Toàn bộ dictionary báo cáo đầu ra từ pipeline.
        analyzed: Danh sách bình luận đã phân tích (dùng tính phân bố nhánh DL khi cần).

    Returns:
        Danh sách dictionary dữ liệu thẻ cho Hệ thống chính, Tầng 1 DL, Tầng 2 ML Ensemble và Tầng 3 Lexicon.
    """
    # Loại bỏ dòng AI tham chiếu để các thẻ chỉ phản ánh nhánh thực thi của hệ thống.
    comp = report.get("model_comparison") or {}
    pol_rows = [r for r in (comp.get("polarity_models") or []) if not _is_reference_row(r)]
    by_key = {str(r.get("model_key", "")): r for r in pol_rows}

    cards: list[dict[str, Any]] = []

    # Thẻ 1: Hệ thống chính (tổ hợp cuối cùng).
    sys_row = by_key.get("system_main")
    if sys_row:
        cards.append(
            {
                "tier_label": "Hệ thống chính",
                "badge_cls": "badge-green",
                "color": "#16a34a",
                "title": str(sys_row.get("model") or "Hệ thống chính"),
                "desc": "Tổ hợp có trọng số theo độ tin cậy từ các nhánh mạnh nhất kèm đồng bộ cảm xúc & ngữ cảnh video.",
                "pos_pct": float(sys_row.get("pos_pct", 0.0)),
                "neu_pct": float(sys_row.get("neu_pct", 0.0)),
                "neg_pct": float(sys_row.get("neg_pct", 0.0)),
                "time_str": _fmt_time(sys_row.get("inference_time_sec")),
                "agreement": _row_ai_agreement(sys_row),
                "n_samples": int(sys_row.get("total_comments", 0) or 0),
            }
        )

    # Thẻ 2: Tầng 1 — gộp các mô hình Deep Learning chạy trên VI/EN thành một thẻ tổng quan.
    dl_rows = [
        r for r in pol_rows if str(r.get("model_key", "")) in {"phobert", "visobert", "roberta"}
    ]
    if dl_rows:
        dl_names = " + ".join(str(r.get("model", "")) for r in dl_rows)
        dl_time = sum(float(r.get("inference_time_sec") or 0.0) for r in dl_rows)
        # Ưu tiên nhãn nhánh DL chính theo từng bình luận để không đếm trùng một câu chạy cả PhoBERT lẫn ViSoBERT.
        primary_preds = [
            str(
                getattr(a, "pred_dl_primary", "")
                or getattr(a, "pred_phobert", "")
                or getattr(a, "pred_roberta", "")
                or ""
            )
            for a in analyzed
        ]
        valid_dl = [p for p in primary_preds if p]
        if valid_dl:
            n_dl = len(valid_dl)
            pos_pct = round(sum(1 for p in valid_dl if p == "POS") * 100.0 / n_dl, 2)
            neu_pct = round(sum(1 for p in valid_dl if p == "NEU") * 100.0 / n_dl, 2)
            neg_pct = round(sum(1 for p in valid_dl if p == "NEG") * 100.0 / n_dl, 2)
        else:
            # Fallback sang số liệu dòng DL đầu tiên nếu đối tượng analyzed không chứa dự đoán DL chi tiết.
            ref_dl = dl_rows[0]
            n_dl = int(ref_dl.get("total_comments", 0) or 0)
            pos_pct = float(ref_dl.get("pos_pct", 0.0))
            neu_pct = float(ref_dl.get("neu_pct", 0.0))
            neg_pct = float(ref_dl.get("neg_pct", 0.0))
        # Tính trung bình % khớp AI trên các mô hình DL có số liệu đối chiếu.
        ag_vals = [ag for ag in (_row_ai_agreement(r) for r in dl_rows) if ag is not None]
        cards.append(
            {
                "tier_label": "Tầng 1 · Deep Learning",
                "badge_cls": "badge-pink",
                "color": "#ec4899",
                "title": dl_names,
                "desc": "Các mô hình Transformer chuyên sâu ngữ cảnh cho Tiếng Việt (PhoBERT/ViSoBERT) và Tiếng Anh (Twitter-RoBERTa).",
                "pos_pct": pos_pct,
                "neu_pct": neu_pct,
                "neg_pct": neg_pct,
                "time_str": _fmt_time(dl_time) if dl_time > 0 else "—",
                "agreement": round(sum(ag_vals) / len(ag_vals), 1) if ag_vals else None,
                "n_samples": n_dl,
            }
        )

    # Thẻ 3: Tầng 2 — Classical ML Meta-Ensemble (out-of-fold stacking).
    ens_row = by_key.get("ml_ensemble")
    if ens_row:
        cards.append(
            {
                "tier_label": "Tầng 2 · Classical ML Meta-Ensemble",
                "badge_cls": "badge-blue",
                "color": "#2563eb",
                "title": str(ens_row.get("model") or "Classical ML Meta-Ensemble"),
                "desc": "Tổ hợp OOF Stacking từ các mô hình tuyến tính, SVM và Naive Bayes trên đặc trưng TF-IDF + tín hiệu MXH.",
                "pos_pct": float(ens_row.get("pos_pct", 0.0)),
                "neu_pct": float(ens_row.get("neu_pct", 0.0)),
                "neg_pct": float(ens_row.get("neg_pct", 0.0)),
                "time_str": _fmt_time(ens_row.get("inference_time_sec")),
                "agreement": _row_ai_agreement(ens_row),
                "n_samples": int(ens_row.get("total_comments", 0) or 0),
            }
        )

    # Thẻ 4: Tầng 3 — bộ từ điển sắc thái song ngữ kết hợp luật phủ định/tăng cường.
    lex_row = by_key.get("lexicon")
    if lex_row:
        cards.append(
            {
                "tier_label": "Tầng 3 · Từ điển & Luật",
                "badge_cls": "badge-gray",
                "color": "#64748b",
                "title": str(lex_row.get("model") or "Bilingual Lexicon + Rules"),
                "desc": "Bộ từ điển sắc thái song ngữ Việt–Anh kết hợp luật đảo chiều phủ định (±2 từ) và từ tăng cường.",
                "pos_pct": float(lex_row.get("pos_pct", 0.0)),
                "neu_pct": float(lex_row.get("neu_pct", 0.0)),
                "neg_pct": float(lex_row.get("neg_pct", 0.0)),
                "time_str": _fmt_time(lex_row.get("inference_time_sec")),
                "agreement": _row_ai_agreement(lex_row),
                "n_samples": int(lex_row.get("total_comments", 0) or 0),
            }
        )

    return cards


def _build_submodel_cards_data(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Chuẩn bị dữ liệu thẻ cho các mô hình Classical ML cơ sở trong vùng thu gọn Mục 4.

    Args:
        report: Dictionary báo cáo tổng thể chứa benchmark offline và bảng so sánh.

    Returns:
        Danh sách dictionary mô tả từng mô hình ML con kèm điểm Macro-F1 trên tập test chuẩn.
    """
    summary = report.get("sentiment_summary") or {}
    benchmark = summary.get("classical_ml_benchmark") or {}
    lang_counts = summary.get("language_counts") or {}
    # Chọn ngôn ngữ chiếm đa số trong video để lấy đúng điểm benchmark offline hiển thị trên thẻ.
    dom_lang = "vi" if int(lang_counts.get("vi", 0) or 0) >= int(lang_counts.get("en", 0) or 0) else "en"
    if dom_lang not in benchmark and benchmark:
        # Nếu benchmark không có ngôn ngữ đa số thì fallback sang khóa ngôn ngữ đầu tiên sẵn có.
        dom_lang = next(iter(benchmark.keys()))
    pol_bench = (benchmark.get(dom_lang) or {}).get("polarity_models") or {}

    comp = report.get("model_comparison") or {}
    pol_rows = comp.get("polarity_models") or []

    cards: list[dict[str, Any]] = []
    # Lọc chỉ giữ các mô hình Classical ML đơn lẻ (bỏ hệ thống chính, DL, ensemble, lexicon và AI tham chiếu).
    for row in pol_rows:
        m_key = str(row.get("model_key", ""))
        if _is_reference_row(row) or m_key in {"system_main", "ml_ensemble", "lexicon", "phobert", "visobert", "roberta"}:
            continue
        meta = POLARITY_MODEL_META.get(m_key) or {}
        bench_item = pol_bench.get(m_key) or {}
        macro_f1 = bench_item.get("macro_f1")
        cards.append(
            {
                "model_key": m_key,
                "model": row.get("model", m_key),
                "family_vi": meta.get("family_vi", "Classical ML"),
                "color": meta.get("family_color", "#2563eb"),
                "desc_vi": meta.get("desc_vi", "Mô hình phân loại sắc thái Classical ML."),
                "dom_lang": dom_lang.upper(),
                "bench_macro_f1": round(float(macro_f1) * 100.0, 1) if macro_f1 is not None else None,
                "pos_pct": float(row.get("pos_pct", 0.0)),
                "neu_pct": float(row.get("neu_pct", 0.0)),
                "neg_pct": float(row.get("neg_pct", 0.0)),
                "time_str": _fmt_time(row.get("inference_time_sec")),
                "agreement_ai": _row_ai_agreement(row),
            }
        )
    return cards


def _has_meaningful_disagreement(a: Any) -> bool:
    """Xác định bình luận có bất đồng đáng chú ý giữa các nhánh chính hay không.

    Chỉ gắn cờ khi các nhánh lớn (Deep Learning, Classical ML Meta-Ensemble, Hệ thống chính)
    hoặc cặp ViSoBERT vs PhoBERT lệch nhãn, nhằm tránh nhiễu từ các mô hình cơ sở yếu.

    Args:
        a: Đối tượng bình luận đã phân tích.

    Returns:
        True nếu có ít nhất hai nhãn khác nhau giữa các nhánh chính/cặp Transformer tiếng Việt.
    """
    # Đọc nhãn của Hệ thống chính, nhánh DL chính, ML Meta-Ensemble và hai mô hình Transformer VI.
    sys_lbl = str(getattr(a, "polarity_label", "") or "").strip()
    dl_primary = str(
        getattr(a, "pred_dl_primary", "")
        or getattr(a, "pred_phobert", "")
        or getattr(a, "pred_roberta", "")
        or ""
    ).strip()
    ml_ens = str(getattr(a, "pred_ml_ensemble", "") or "").strip()
    visobert = str(getattr(a, "pred_visobert", "") or "").strip()
    phobert = str(getattr(a, "pred_phobert", "") or "").strip()

    # Loại bỏ chuỗi rỗng; nếu tập nhãn giữa 3 nhánh có >1 phần tử thì coi là bất đồng.
    branch_labels = {lbl for lbl in (dl_primary, ml_ens, sys_lbl) if lbl}
    if len(branch_labels) > 1:
        return True
    # Bổ sung kiểm tra chênh lệch trực tiếp giữa ViSoBERT và PhoBERT khi cả hai cùng chạy.
    if visobert and phobert and visobert != phobert:
        return True
    return False


def _build_xray_items(
    analyzed: Sequence[Any],
    audits: Sequence[Any],
) -> list[dict[str, Any]]:
    """Đóng gói danh sách bình luận cho bảng Comment X-Ray theo chuỗi gốc–trả lời.

    Sắp xếp bình luận gốc giảm dần theo lượt thích, đặt reply ngay sau bình luận cha tương ứng
    và dồn reply mồ côi xuống cuối. Đồng thời gộp phiếu bầu mô hình theo 3 tầng và kết quả AI đối chiếu.

    Args:
        analyzed: Danh sách bình luận đã phân tích.
        audits: Danh sách bản ghi đối chiếu AI (ánh xạ qua `comment_index`).

    Returns:
        Danh sách dictionary phẳng sẵn sàng tuần tự hóa JSON cho JavaScript.
    """
    # Lập chỉ mục đối chiếu AI theo vị trí gốc của bình luận trước khi sắp xếp lại thứ tự hiển thị.
    audit_map = {int(getattr(g, "comment_index", -1)): g for g in (audits or [])}
    roots: list[tuple[int, Any]] = []
    replies_by_parent: dict[str, list[tuple[int, Any]]] = {}
    orphan_replies: list[tuple[int, Any]] = []
    # Tách bình luận thành 3 nhóm: gốc, trả lời có parent_id, và trả lời không xác định được cha.
    for index, comment in enumerate(analyzed):
        parent_id = str(getattr(comment, "parent_comment_id", "") or "").strip()
        is_reply = bool(getattr(comment, "is_reply", False)) or bool(parent_id)
        if not is_reply:
            roots.append((index, comment))
        elif parent_id:
            replies_by_parent.setdefault(parent_id, []).append((index, comment))
        else:
            orphan_replies.append((index, comment))

    # Ưu tiên các bình luận gốc có nhiều lượt thích lên đầu bảng X-Ray.
    roots.sort(
        key=lambda pair: int(getattr(pair[1], "likes", 0) or 0),
        reverse=True,
    )
    indexed_pairs: list[tuple[int, Any, bool]] = []
    # Ghép từng bình luận gốc với các reply trực tiếp thuộc về `comment_id` của nó.
    for index, comment in roots:
        indexed_pairs.append((index, comment, False))
        comment_id = str(getattr(comment, "comment_id", "") or "").strip()
        if comment_id and comment_id in replies_by_parent:
            for r_idx, r_comment in replies_by_parent.pop(comment_id, []):
                indexed_pairs.append((r_idx, r_comment, True))

    # Các reply còn sót lại (parent_id không có trong tập bình luận gốc) được gom vào nhóm mồ côi.
    for replies in replies_by_parent.values():
        orphan_replies.extend(replies)
    orphan_replies.sort(
        key=lambda pair: int(getattr(pair[1], "likes", 0) or 0),
        reverse=True,
    )
    for r_idx, r_comment in orphan_replies:
        indexed_pairs.append((r_idx, r_comment, True))

    items: list[dict[str, Any]] = []
    # Dựng payload JSON từng dòng kèm STT hiển thị 1-based sau khi đã gom chuỗi hội thoại.
    for stt, (orig_idx, a, is_reply_flag) in enumerate(indexed_pairs, start=1):
        votes_dl: list[dict[str, str]] = []
        votes_ml: list[dict[str, str]] = []
        votes_rule: list[dict[str, str]] = []
        seen_attrs: set[str] = set()

        # Phân loại phiếu bầu của từng mô hình vào đúng 3 tầng kiến trúc, tránh lặp thuộc tính.
        for label_name, attr, tier in _MODEL_VOTE_SPECS:
            if attr in seen_attrs:
                continue
            val = str(getattr(a, attr, "") or "").strip()
            # Tương thích dữ liệu cũ khi nhãn DL chỉ được lưu ở `pred_dl_primary`.
            if not val and attr == "pred_phobert" and str(getattr(a, "language", "") or "") == "vi":
                val = str(getattr(a, "pred_dl_primary", "") or "").strip()
            if not val and attr == "pred_roberta" and str(getattr(a, "language", "") or "") == "en":
                val = str(getattr(a, "pred_dl_primary", "") or "").strip()
            if not val:
                continue
            seen_attrs.add(attr)
            entry = {"name": label_name, "pred": val}
            if tier == "dl":
                votes_dl.append(entry)
            elif tier == "ml":
                votes_ml.append(entry)
            else:
                votes_rule.append(entry)

        # Tra bản ghi đối chiếu AI theo `orig_idx` để không lệch sau khi sắp xếp lại.
        g = audit_map.get(orig_idx)
        g_audited = bool(g and getattr(g, "gemma_audited", False))
        probs = getattr(a, "polarity_probs", None) or {}
        emo_lbl = str(getattr(a, "emotion_label", "Other") or "Other")
        # Quy đổi xác suất sang thang 0–100% và làm tròn gọn để giảm dung lượng JSON nhúng.
        items.append(
            {
                "stt": stt,
                "is_reply": bool(is_reply_flag),
                "username": str(getattr(a, "username", "") or ""),
                "likes": int(getattr(a, "likes", 0) or 0),
                "reply_count": int(getattr(a, "reply_count", 0) or 0),
                "language": str(getattr(a, "language", "vi") or "vi").upper(),
                "original_text": str(getattr(a, "original_text", "") or ""),
                "cleaned_text": str(getattr(a, "cleaned_text", "") or ""),
                "segmented_text": str(getattr(a, "segmented_text", "") or ""),
                "polarity_label": str(getattr(a, "polarity_label", "NEU") or "NEU"),
                "polarity_vi": str(getattr(a, "polarity_vi", "") or ""),
                "polarity_confidence": round(float(getattr(a, "polarity_confidence", 0.0) or 0.0) * 100.0, 1),
                "polarity_score": round(float(getattr(a, "polarity_score", 0.0) or 0.0), 4),
                "score_POS": round(float(probs.get("POS", 0.0) or 0.0) * 100.0, 1),
                "score_NEU": round(float(probs.get("NEU", 0.0) or 0.0) * 100.0, 1),
                "score_NEG": round(float(probs.get("NEG", 0.0) or 0.0) * 100.0, 1),
                "emotion_label": emo_lbl,
                "emotion_vi": str(getattr(a, "emotion_vi", "") or ""),
                "emotion_color": _resolve_emotion_color(emo_lbl),
                "emotion_confidence": round(float(getattr(a, "emotion_confidence", 0.0) or 0.0) * 100.0, 1),
                "is_on_topic": bool(getattr(a, "is_on_topic", False)),
                "context_relevance": round(float(getattr(a, "context_relevance", 0.0) or 0.0), 3),
                "matched_video_terms": list(getattr(a, "matched_video_terms", []) or []),
                "context_alignment": str(getattr(a, "context_alignment", "") or ""),
                "needs_audit": bool(getattr(a, "needs_audit", False)),
                "has_sarcasm_signal": bool(getattr(a, "has_sarcasm_signal", False)),
                "has_disagreement": _has_meaningful_disagreement(a),
                "votes_dl": votes_dl,
                "votes_ml": votes_ml,
                "votes_rule": votes_rule,
                "gemma_audited": g_audited,
                "gemma_polarity": str(getattr(g, "gemma_polarity", "") or "") if g_audited else "",
                "gemma_emotion_vi": str(getattr(g, "gemma_emotion_vi", "") or "") if g_audited else "",
                "gemma_is_sarcasm": bool(getattr(g, "gemma_is_sarcasm", False)) if g_audited else False,
                "gemma_reason": str(getattr(g, "gemma_reason", "") or "") if g_audited else "",
            }
        )
    return items


def _is_reference_best_model(
    best_model: str,
    pol_rows: Sequence[dict[str, Any]],
    ai_label: str,
) -> bool:
    """Kiểm tra tên `best_model` trong nhận định AI có trỏ nhầm vào chính LLM tham chiếu không.

    Tránh hiển thị badge "Mô hình tốt nhất: Gemma / AI đối chiếu" khi LLM chỉ đóng vai trò mốc so sánh.

    Args:
        best_model: Chuỗi tên mô hình tốt nhất do phần verdict trả về.
        pol_rows: Danh sách dòng trong `model_comparison.polarity_models`.
        ai_label: Tên hiển thị của AI đối chiếu (ví dụ `Gemma 4`).

    Returns:
        True nếu chuỗi trống hoặc khớp với các tên mốc tham chiếu.
    """
    # Chuỗi rỗng thì ẩn luôn badge.
    cleaned = str(best_model or "").strip()
    if not cleaned:
        return True
    low = cleaned.lower()
    # Gom mọi tên định danh có thể đại diện cho LLM tham chiếu.
    ref_names = {"gemma4", "gemma4_emo"}
    if ai_label.strip():
        ref_names.add(ai_label.strip().lower())
    for row in pol_rows:
        if _is_reference_row(row):
            name = str(row.get("model", "")).strip().lower()
            if name:
                ref_names.add(name)
    # Kiểm tra khớp chính xác, cụm mô tả tham chiếu cố định hoặc chứa tên AI hiển thị.
    if low in ref_names:
        return True
    if "thẩm định ngữ cảnh" in low or "multimodal llm reference" in low:
        return True
    if ai_label.strip() and ai_label.strip().lower() in low:
        return True
    return False


def _render_top_examples_html(top_examples: dict[str, Any]) -> str:
    """Dựng 3 cột HTML chứa các bình luận tiêu biểu cho POS, NEU và NEG.

    Args:
        top_examples: Dictionary ánh xạ `POS`/`NEU`/`NEG` sang danh sách bình luận mẫu.

    Returns:
        Chuỗi HTML gồm 3 cột thẻ bình luận đã thoát ký tự an toàn.
    """
    # Cấu hình tiêu đề, lớp viền cột và lớp badge tương ứng với từng nhóm sắc thái.
    cols = (
        ("POS", "Tích cực tiêu biểu", "col-pos", "badge-green"),
        ("NEU", "Trung tính tiêu biểu", "col-neu", "badge-gray"),
        ("NEG", "Tiêu cực tiêu biểu", "col-neg", "badge-red"),
    )
    out: list[str] = []
    # Lần lượt dựng từng cột và sắp xếp bình luận mẫu giảm dần theo lượt thích.
    for key, title, col_cls, badge_cls in cols:
        raw_items = list(top_examples.get(key) or [])
        sorted_items = sorted(
            raw_items,
            key=lambda x: int(x.get("likes", 0) or 0),
            reverse=True,
        )
        if not sorted_items:
            cards_html = "<p class='muted'>Chưa có bình luận tiêu biểu trong nhóm này.</p>"
        else:
            card_parts: list[str] = []
            for ex in sorted_items:
                likes = int(ex.get("likes", 0) or 0)
                emo_txt = str(ex.get("emotion") or "Trung tính / Khác")
                emo_color = _resolve_emotion_color(emo_txt)
                lang = str(ex.get("language") or "vi").upper()
                conf = float(ex.get("confidence", 0.0) or 0.0)
                # Chuẩn hóa độ tin cậy về phần trăm nếu dữ liệu nguồn đang ở thang [0, 1].
                conf_pct = round(conf * 100.0 if conf <= 1.0 else conf, 1)
                comment_txt = str(ex.get("comment") or "")
                card_parts.append(
                    f"""
                    <div class="ex-card">
                      <div class="ex-meta">
                        <span class="ex-likes">👍 {likes:,}</span>
                        <span class="emo-pill" style="border-color:{_esc(emo_color)};color:{_esc(emo_color)}">
                          <span class="dot" style="background:{_esc(emo_color)}"></span>{_esc(emo_txt)}
                        </span>
                        <span class="ex-sub">{_esc(lang)} · {conf_pct}%</span>
                      </div>
                      <div class="ex-text">{_esc(comment_txt)}</div>
                    </div>
                    """
                )
            cards_html = "".join(card_parts)
        out.append(
            f"""
            <div class="card ex-col {col_cls}">
              <div class="ex-col-head">
                <h3>{_esc(title)}</h3>
                <span class="badge {badge_cls}">{len(sorted_items)} mẫu</span>
              </div>
              {cards_html}
            </div>
            """
        )
    return "".join(out)


def _compute_metrics_from_confusion_matrix(
    labels: Sequence[str],
    matrix: Sequence[Sequence[int]],
    display_map: dict[str, str] | None = None,
    short_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Tính Precision, Recall, F1-score, Support, Accuracy, Macro/Weighted Avg và Cohen's Kappa từ ma trận nhầm lẫn."""
    lbl_list = [str(l) for l in labels]
    k = len(lbl_list)
    disp_map = display_map or {}
    sh_map = short_map or {}
    mat = [
        [int(matrix[i][j]) if i < len(matrix) and j < len(matrix[i]) else 0 for j in range(k)]
        for i in range(k)
    ]

    row_sums = [sum(mat[i]) for i in range(k)]
    col_sums = [sum(mat[r][i] for r in range(k)) for i in range(k)]
    total_support = sum(row_sums)
    diag_correct = sum(mat[i][i] for i in range(k))
    accuracy = (diag_correct / total_support) if total_support > 0 else 0.0

    per_class: list[dict[str, Any]] = []
    precs: list[float] = []
    recs: list[float] = []
    f1s: list[float] = []
    for i, lbl in enumerate(lbl_list):
        tp = mat[i][i]
        sup = row_sums[i]
        pred_cnt = col_sums[i]
        prec = (tp / pred_cnt) if pred_cnt > 0 else 0.0
        rec = (tp / sup) if sup > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        per_class.append(
            {
                "label": lbl,
                "display": disp_map.get(lbl, lbl),
                "short": sh_map.get(lbl, lbl),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "support": int(sup),
                "pred_count": int(pred_cnt),
            }
        )

    macro_p = (sum(precs) / k) if k > 0 else 0.0
    macro_r = (sum(recs) / k) if k > 0 else 0.0
    macro_f1 = (sum(f1s) / k) if k > 0 else 0.0
    if total_support > 0:
        w_p = sum(p * s for p, s in zip(precs, row_sums)) / total_support
        w_r = sum(r * s for r, s in zip(recs, row_sums)) / total_support
        w_f1 = sum(f * s for f, s in zip(f1s, row_sums)) / total_support
        p_o = diag_correct / total_support
        p_e = sum(r * c for r, c in zip(row_sums, col_sums)) / float(total_support * total_support)
        kappa = 0.0 if abs(1.0 - p_e) < 1e-12 else (p_o - p_e) / (1.0 - p_e)
    else:
        w_p = 0.0
        w_r = 0.0
        w_f1 = 0.0
        kappa = 0.0

    # Tìm cặp nhầm lẫn lớn nhất ngoài đường chéo chính.
    top_conf: dict[str, Any] | None = None
    max_off = 0
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            val = mat[i][j]
            if val > max_off:
                max_off = val
                row_pct = round(val * 100.0 / row_sums[i], 1) if row_sums[i] > 0 else 0.0
                top_conf = {
                    "actual": lbl_list[i],
                    "actual_short": sh_map.get(lbl_list[i], lbl_list[i]),
                    "predicted": lbl_list[j],
                    "predicted_short": sh_map.get(lbl_list[j], lbl_list[j]),
                    "count": int(val),
                    "row_pct": row_pct,
                }

    return {
        "labels": lbl_list,
        "display_labels": [disp_map.get(l, l) for l in lbl_list],
        "short_labels": [sh_map.get(l, l) for l in lbl_list],
        "matrix": mat,
        "per_class": per_class,
        "support": int(total_support),
        "diagonal_correct": int(diag_correct),
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_precision": round(w_p, 4),
        "weighted_recall": round(w_r, 4),
        "weighted_f1": round(w_f1, 4),
        "cohen_kappa": round(kappa, 4),
        "top_confusion": top_conf,
    }


def _compute_classification_eval(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    display_map: dict[str, str] | None = None,
    short_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Lọc cặp nhãn hợp lệ theo `labels`, dựng ma trận nhầm lẫn và tính bộ chỉ số đánh giá chuẩn."""
    lbl_list = [str(l) for l in labels]
    idx_map = {lbl: idx for idx, lbl in enumerate(lbl_list)}
    k = len(lbl_list)
    mat = [[0 for _ in range(k)] for _ in range(k)]
    for yt, yp in zip(y_true, y_pred):
        i = idx_map.get(str(yt))
        j = idx_map.get(str(yp))
        if i is not None and j is not None:
            mat[i][j] += 1
    return _compute_metrics_from_confusion_matrix(
        lbl_list,
        mat,
        display_map=display_map,
        short_map=short_map,
    )


def _normalize_eval_emotion(raw_val: Any) -> str:
    """Chuẩn hóa nhãn cảm xúc (EN hoặc VI) về khóa chuẩn trong `EMOTION_LABELS`."""
    s = str(raw_val or "").strip()
    if not s:
        return ""
    if s in EMOTION_LABELS:
        return s
    mapped = _EMOTION_VI_TO_KEY.get(s)
    if mapped and mapped in EMOTION_LABELS:
        return mapped
    low = s.lower()
    for lbl in EMOTION_LABELS:
        if lbl.lower() == low:
            return lbl
    for vi_lbl, key in _EMOTION_VI_TO_KEY.items():
        if vi_lbl.lower() == low:
            return key
    return ""


def _read_offline_benchmark_json(
    lang: str,
    summary_block: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Đọc tệp `benchmark_metrics.json` đầy đủ (chứa `per_class` và `confusion_matrix`) cho ngôn ngữ `lang`."""
    block = summary_block if isinstance(summary_block, dict) else {}
    pol_raw = block.get("polarity_models") or {}
    if any(isinstance(v, dict) and v.get("confusion_matrix") for v in pol_raw.values()):
        return block

    repo_root = Path(__file__).resolve().parent.parent
    candidates: list[Path] = []
    bench_file = block.get("benchmark_file")
    if bench_file:
        bf_path = Path(str(bench_file))
        candidates.append(bf_path)
        if not bf_path.is_absolute():
            candidates.append(repo_root / bf_path)
    candidates.append(Path("models/classical_ml") / lang / "benchmark_metrics.json")
    candidates.append(repo_root / "models" / "classical_ml" / lang / "benchmark_metrics.json")

    for cand in candidates:
        try:
            if cand.is_file():
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("polarity_models"):
                    return data
        except (OSError, json.JSONDecodeError, ValueError):
            continue
    return None


def _convert_benchmark_task(
    models_map: dict[str, Any],
    meta_map: dict[str, Any],
    target_labels: Sequence[str],
    display_map: dict[str, str],
    short_map: dict[str, str],
    preferred_first: str,
    train_size: Any,
    test_size: Any,
) -> list[dict[str, Any]]:
    """Chuẩn hóa danh sách mô hình từ `benchmark_metrics.json` sang định dạng chung của thẻ đánh giá."""
    keys = [k for k, v in (models_map or {}).items() if isinstance(v, dict)]
    ordered_keys = ([preferred_first] if preferred_first in keys else []) + [
        k for k in keys if k != preferred_first
    ]
    out: list[dict[str, Any]] = []
    for m_key in ordered_keys:
        m = models_map[m_key]
        cm_raw = m.get("confusion_matrix") or {}
        cm_labels = [str(x) for x in (cm_raw.get("labels") or target_labels)]
        cm_matrix = cm_raw.get("matrix")
        if not cm_matrix:
            continue
        ev = _compute_metrics_from_confusion_matrix(
            cm_labels,
            cm_matrix,
            display_map=display_map,
            short_map=short_map,
        )
        # Giữ nguyên accuracy / macro_f1 / weighted_f1 gốc trong JSON nếu có để đồng bộ 100% bảng benchmark.
        if m.get("accuracy") is not None:
            ev["accuracy"] = round(float(m["accuracy"]), 4)
        if m.get("macro_f1") is not None:
            ev["macro_f1"] = round(float(m["macro_f1"]), 4)
        if m.get("weighted_f1") is not None:
            ev["weighted_f1"] = round(float(m["weighted_f1"]), 4)
        meta = meta_map.get(m_key) or {}
        display_name = str(meta.get("display_name") or m_key)
        is_ens = m_key == preferred_first
        tier_lbl = "Classical ML (Tổ hợp)" if is_ens else str(meta.get("family_vi") or "Classical ML (Cơ sở)")
        out.append(
            {
                "model_key": m_key,
                "name": display_name,
                "tier_label": tier_lbl,
                "is_primary": is_ens,
                "train_size": train_size,
                "test_size": test_size,
                **ev,
            }
        )
    return out


def _load_full_offline_benchmark(benchmark_summary: dict[str, Any]) -> dict[str, Any]:
    """Nạp đầy đủ dữ liệu P/R/F1 & Confusion Matrix cho cả VI và EN từ `benchmark_metrics.json`."""
    langs: list[str] = []
    for k in list((benchmark_summary or {}).keys()) + ["vi", "en"]:
        lk = str(k).lower().strip()
        if lk and lk not in langs:
            langs.append(lk)

    result: dict[str, Any] = {}
    for lang in langs:
        raw = _read_offline_benchmark_json(lang, (benchmark_summary or {}).get(lang))
        if not raw:
            continue
        pol_entries = _convert_benchmark_task(
            raw.get("polarity_models") or {},
            POLARITY_MODEL_META,
            _POLARITY_LABELS,
            _POLARITY_DISPLAY_MAP,
            _POLARITY_SHORT_MAP,
            preferred_first="ml_ensemble",
            train_size=raw.get("polarity_train_size"),
            test_size=raw.get("polarity_test_size"),
        )
        emo_entries = _convert_benchmark_task(
            raw.get("emotion_models") or {},
            EMOTION_MODEL_META,
            EMOTION_LABELS,
            EMOTION_VI_MAP,
            _EMOTION_SHORT_MAP,
            preferred_first="emo_ensemble",
            train_size=raw.get("emotion_train_size"),
            test_size=raw.get("emotion_test_size"),
        )
        if pol_entries or emo_entries:
            result[lang] = {
                "lang": lang,
                "label": "Tiếng Việt (VI)" if lang == "vi" else ("Tiếng Anh (EN)" if lang == "en" else lang.upper()),
                "polarity_train_size": raw.get("polarity_train_size"),
                "polarity_test_size": raw.get("polarity_test_size"),
                "emotion_train_size": raw.get("emotion_train_size"),
                "emotion_test_size": raw.get("emotion_test_size"),
                "polarity": pol_entries,
                "emotion": emo_entries,
            }
    return result


def _build_online_evaluation_payload(
    analyzed: Sequence[Any],
    audits: Sequence[Any],
    pol_rows: Sequence[dict[str, Any]],
    emo_rows: Sequence[dict[str, Any]],
    ai_label: str,
) -> dict[str, Any]:
    """Tính trực tiếp Classification Report & Confusion Matrix trên tập bình luận đã đối chiếu AI (GĐ 4)."""
    audit_map = {int(getattr(g, "comment_index", -1)): g for g in (audits or [])}
    audited_indices: list[int] = []
    for idx in range(len(analyzed)):
        g = audit_map.get(idx)
        if g is not None and bool(getattr(g, "gemma_audited", False)):
            audited_indices.append(idx)

    if not audited_indices:
        return {
            "available": False,
            "audited_count": 0,
            "ai_label": ai_label,
            "polarity": [],
            "emotion": [],
        }

    # --- Nhánh Sắc thái (3x3: POS / NEU / NEG) ---
    pol_priority = [
        "system_main",
        "phobert",
        "visobert",
        "roberta",
        "ml_ensemble",
        "lexicon",
    ]
    row_by_key = {str(r.get("model_key", "")): r for r in pol_rows if not _is_reference_row(r)}
    ordered_pol_keys = [k for k in pol_priority if k in row_by_key] + [
        k for k in row_by_key if k not in pol_priority
    ]
    if "system_main" not in ordered_pol_keys and analyzed:
        ordered_pol_keys.insert(0, "system_main")

    pol_entries: list[dict[str, Any]] = []
    for m_key in ordered_pol_keys:
        spec = _POLARITY_ATTR_BY_KEY.get(m_key)
        if not spec:
            continue
        _short_lbl, attr = spec
        y_true: list[str] = []
        y_pred: list[str] = []
        for idx in audited_indices:
            g = audit_map[idx]
            yt = str(getattr(g, "gemma_polarity", "") or "").strip().upper()
            if yt not in _POLARITY_LABELS:
                continue
            a = analyzed[idx]
            yp = str(getattr(a, attr, "") or "").strip().upper()
            if not yp and m_key == "phobert" and str(getattr(a, "language", "") or "") == "vi":
                yp = str(getattr(a, "pred_dl_primary", "") or "").strip().upper()
            if not yp and m_key == "roberta" and str(getattr(a, "language", "") or "") == "en":
                yp = str(getattr(a, "pred_dl_primary", "") or "").strip().upper()
            if yp not in _POLARITY_LABELS:
                continue
            y_true.append(yt)
            y_pred.append(yp)

        if not y_true:
            continue
        row = row_by_key.get(m_key) or {}
        display_name = str(row.get("model") or ("Hệ thống chính" if m_key == "system_main" else m_key))
        tier_lbl = _tier_display_label(row) if row else ("Hệ thống chính" if m_key == "system_main" else "Mô hình")
        ev = _compute_classification_eval(
            y_true,
            y_pred,
            _POLARITY_LABELS,
            display_map=_POLARITY_DISPLAY_MAP,
            short_map=_POLARITY_SHORT_MAP,
        )
        pol_entries.append(
            {
                "model_key": m_key,
                "name": display_name,
                "tier_label": tier_lbl,
                "is_primary": m_key == "system_main",
                **ev,
            }
        )

    # --- Nhánh Cảm xúc (7x7: EMOTION_LABELS) ---
    emo_row_by_key = {str(r.get("model_key", "")): r for r in emo_rows if not _is_reference_row(r)}
    emo_candidates: list[tuple[str, str, str]] = []
    seen_emo_attrs: set[str] = set()

    # Đưa hệ thống cảm xúc chính lên đầu.
    for sys_k in ("dl_emotion", "emo_system_main"):
        if sys_k in emo_row_by_key:
            r = emo_row_by_key[sys_k]
            emo_candidates.append((sys_k, str(r.get("model") or "Hệ thống cảm xúc chính"), _EMOTION_ATTR_BY_KEY[sys_k]))
            seen_emo_attrs.add(_EMOTION_ATTR_BY_KEY[sys_k])
    if "emotion_label" not in seen_emo_attrs:
        emo_candidates.append(("emo_system_main", "Hệ thống cảm xúc chính", "emotion_label"))
        seen_emo_attrs.add("emotion_label")

    for e_key in ("emo_ensemble", "emo_lr", "emo_ridge", "emo_svm", "emo_nbsvm", "emo_cnb", "emo_sgd"):
        attr = _EMOTION_ATTR_BY_KEY[e_key]
        if attr in seen_emo_attrs:
            continue
        r = emo_row_by_key.get(e_key) or {}
        meta = EMOTION_MODEL_META.get(e_key) or {}
        name = str(r.get("model") or meta.get("display_name") or e_key)
        emo_candidates.append((e_key, name, attr))
        seen_emo_attrs.add(attr)

    emo_entries: list[dict[str, Any]] = []
    for e_key, display_name, attr in emo_candidates:
        y_true_e: list[str] = []
        y_pred_e: list[str] = []
        for idx in audited_indices:
            g = audit_map[idx]
            yt = _normalize_eval_emotion(
                getattr(g, "gemma_emotion", "") or getattr(g, "gemma_emotion_vi", "")
            )
            yp = _normalize_eval_emotion(getattr(analyzed[idx], attr, ""))
            if not yt or not yp:
                continue
            y_true_e.append(yt)
            y_pred_e.append(yp)
        if not y_true_e:
            continue
        ev_e = _compute_classification_eval(
            y_true_e,
            y_pred_e,
            EMOTION_LABELS,
            display_map=EMOTION_VI_MAP,
            short_map=_EMOTION_SHORT_MAP,
        )
        r = emo_row_by_key.get(e_key) or {}
        is_primary = e_key in {"dl_emotion", "emo_system_main"}
        tier_lbl = (
            _tier_display_label(r)
            if r
            else ("Hệ thống chính" if is_primary else "Classical ML (Emotion)")
        )
        emo_entries.append(
            {
                "model_key": e_key,
                "name": display_name,
                "tier_label": tier_lbl,
                "is_primary": is_primary,
                **ev_e,
            }
        )

    return {
        "available": bool(pol_entries or emo_entries),
        "audited_count": len(audited_indices),
        "ai_label": ai_label,
        "polarity": pol_entries,
        "emotion": emo_entries,
    }


def _render_benchmark_details_html(
    benchmark: dict[str, Any],
    dom_lang: str,
    full_models: bool,
    pol_feats_pos: Sequence[dict[str, Any]],
    pol_feats_neg: Sequence[dict[str, Any]],
    full_offline_bench: dict[str, Any] | None = None,
) -> str:
    """Dựng khối HTML benchmark offline (Accuracy, Macro Precision, Macro Recall, Macro-F1, Weighted-F1) cho tập test chuẩn."""
    lang_block = benchmark.get(dom_lang) or {}
    pol_bench = lang_block.get("polarity_models") or {}
    emo_bench = lang_block.get("emotion_models") or {}

    full_lang = (full_offline_bench or {}).get(dom_lang) or {}
    full_pol_map = {str(x.get("model_key", "")): x for x in (full_lang.get("polarity") or [])}
    full_emo_map = {str(x.get("model_key", "")): x for x in (full_lang.get("emotion") or [])}

    def _bench_rows(
        bench_map: dict[str, Any],
        meta_map: dict[str, Any],
        full_map: dict[str, dict[str, Any]],
    ) -> str:
        if not bench_map:
            return "<tr><td colspan='6' class='muted'>Chưa có dữ liệu benchmark offline.</td></tr>"
        rows: list[str] = []
        for m_key, metrics in bench_map.items():
            meta = meta_map.get(m_key, {})
            name = str(meta.get("display_name") or m_key)
            acc = float(metrics.get("accuracy", 0.0) or 0.0) * 100.0
            mf1 = float(metrics.get("macro_f1", 0.0) or 0.0) * 100.0
            wf1 = float(metrics.get("weighted_f1", 0.0) or 0.0) * 100.0
            full_item = full_map.get(m_key) or {}
            mp = full_item.get("macro_precision")
            mr = full_item.get("macro_recall")
            mp_txt = f"{float(mp) * 100.0:.2f}%" if mp is not None else "—"
            mr_txt = f"{float(mr) * 100.0:.2f}%" if mr is not None else "—"
            is_ens = m_key in {"ml_ensemble", "emo_ensemble"}
            row_cls = "row-ensemble" if is_ens else ""
            rows.append(
                f"<tr class='{row_cls}'>"
                f"<td><strong>{_esc(name)}</strong></td>"
                f"<td>{acc:.2f}%</td>"
                f"<td>{mp_txt}</td>"
                f"<td>{mr_txt}</td>"
                f"<td><strong>{mf1:.2f}%</strong></td>"
                f"<td>{wf1:.2f}%</td>"
                f"</tr>"
            )
        return "".join(rows)

    pol_train = lang_block.get("polarity_train_size", full_lang.get("polarity_train_size", "—"))
    pol_test = lang_block.get("polarity_test_size", full_lang.get("polarity_test_size", "—"))
    emo_train = lang_block.get("emotion_train_size", full_lang.get("emotion_train_size", "—"))
    emo_test = lang_block.get("emotion_test_size", full_lang.get("emotion_test_size", "—"))
    scope_note = "Đang chạy đầy đủ 10+1 mô hình" if full_models else "Chế độ tinh gọn (5 đại diện + Ensemble)"

    return f"""
    <div class="warn-banner">
      <strong>Lưu ý phạm vi:</strong> Số liệu đo trên tập kiểm thử có nhãn chuẩn ({_esc(dom_lang.upper())}), không phải bình luận của video hiện tại • {_esc(scope_note)}.
    </div>
    <div class="grid-2" style="margin-top:12px">
      <div>
        <h4 style="margin:0 0 8px">Sắc thái (Polarity) — Train {pol_train} / Test {pol_test}</h4>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Mô hình</th><th>Accuracy</th><th>Macro P</th><th>Macro R</th><th>Macro-F1</th><th>Weighted-F1</th></tr></thead>
            <tbody>{_bench_rows(pol_bench, POLARITY_MODEL_META, full_pol_map)}</tbody>
          </table>
        </div>
      </div>
      <div>
        <h4 style="margin:0 0 8px">Cảm xúc (Emotion) — Train {emo_train} / Test {emo_test}</h4>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Mô hình</th><th>Accuracy</th><th>Macro P</th><th>Macro R</th><th>Macro-F1</th><th>Weighted-F1</th></tr></thead>
            <tbody>{_bench_rows(emo_bench, EMOTION_MODEL_META, full_emo_map)}</tbody>
          </table>
        </div>
      </div>
    </div>
    """


# Khối CSS nội tuyến cho toàn bộ giao diện báo cáo offline (giữ nguyên chuỗi CSS gốc).
# Các nhóm định kiểu chính:
# - Biến màu `:root` (nền sáng, xanh/đỏ/xám/vàng), reset `box-sizing`, cuộn mượt và `.topbar` cố định khi cuộn.
# - Bố cục lưới responsive (`auto-fit` / `minmax`): `.container`, `.kpi-grid`, `.grid-2`, `.grid-3`, `.model-cards`, `.rt-strip`.
# - Thẻ nội dung & biểu đồ: `.card`, `.svg-chart`, `.legend-inline`, `.media-*`, `.verdict-*`, hệ thống `.badge-*` và `.pill-*`.
# - Mục 2 & 3 (Ví dụ tiêu biểu & Comment X-Ray): `.ex-*`, thanh lọc/tìm kiếm `.xray-controls`/`.f-btn`,
#   dòng trả lời `.xray-reply`, ngăn chi tiết `.xray-drawer`, chip phiếu bầu 3 tầng `.tier-votes`/`.vote-chip`,
#   thước cực tính `.pol-meter` căn giữa ở mốc 0 và thanh phân trang `.pager`.
# - Mục 4 (Kiến trúc & Pipeline): `.dist-bar`, bảng so sánh `.table-wrap`/`.row-system`/`.row-ensemble`,
#   khối mở rộng `details.collapse-box`, heatmap `.heatmap-table`, thanh đặc trưng `.feat-row`,
#   luồng giai đoạn `.pipeline-flow`/`.stage-card` và khung công thức `.formula-box`.
_HTML_CSS = r"""
:root {
  --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #64748b;
  --border: #e2e8f0; --blue: #2563eb; --green: #16a34a; --red: #dc2626;
  --gray: #64748b; --amber: #d97706;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
  background: var(--bg); color: var(--ink); line-height: 1.5; }
.topbar { position: sticky; top: 0; z-index: 30; background: #0f172a; color: #fff;
  padding: 12px 24px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
.topbar .title { font-weight: 700; font-size: 15.5px; display: flex; align-items: center; gap: 8px; }
.topbar .title code { background: #1e293b; color: #93c5fd; padding: 2px 7px; border-radius: 6px; font-size: 13px; }
.topbar nav { display: flex; flex-wrap: wrap; gap: 14px; }
.topbar nav a { color: #cbd5e1; text-decoration: none; font-size: 13.5px; font-weight: 500; }
.topbar nav a:hover { color: #fff; }
.container { max-width: 1300px; margin: 24px auto; padding: 0 20px 56px; }
.section { margin-bottom: 32px; scroll-margin-top: 64px; }
.section-title { font-size: 18.5px; font-weight: 700; margin: 0 0 14px; display: flex; align-items: center; gap: 8px; }
.card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04); }
.card-title { margin: 0 0 10px; font-size: 15px; font-weight: 700; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-bottom: 12px; }
.kpi { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
.kpi .k-lbl { font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: .03em; font-weight: 700; }
.kpi .k-val { font-size: 21px; font-weight: 700; margin-top: 4px; display: flex; align-items: center; gap: 7px; }
.kpi .k-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
.rt-strip { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 16px; }
.rt-badge { display: inline-flex; align-items: center; gap: 6px; background: #fff; border: 1px solid var(--border);
  border-radius: 999px; padding: 4px 11px; font-size: 12px; color: #334155; }
.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 16px; }
.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 16px; }
.svg-chart { display: block; width: 100%; height: auto; overflow: visible; }
.legend-inline { display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; color: var(--muted); margin-bottom: 8px; }
.legend-item { display: inline-flex; align-items: center; gap: 5px; }
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
.media-summary-box { background: #f8fafc; border-left: 3px solid var(--blue); border-radius: 6px; padding: 10px 12px; font-size: 13.5px; margin-bottom: 10px; }
.media-kv { display: grid; grid-template-columns: 1fr; gap: 8px; font-size: 13.5px; }
.media-note { margin-top: 10px; padding: 9px 12px; background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 8px; font-size: 13px; color: #1e3a8a; }
.verdict-box { display: flex; flex-direction: column; gap: 10px; }
.verdict-meta { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.verdict-lists { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
.verdict-lists ul { margin: 6px 0 0; padding-left: 18px; font-size: 13px; color: #334155; }
.verdict-lists li { margin-bottom: 4px; }
.lbl { color: var(--muted); font-weight: 600; }
.muted { color: var(--muted); font-size: 13px; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; }
.badge-green { background: #dcfce7; color: #166534; }
.badge-blue { background: #dbeafe; color: #1e40af; }
.badge-red { background: #fee2e2; color: #991b1b; }
.badge-amber { background: #fef3c7; color: #92400e; }
.badge-pink { background: #fce7f3; color: #9d174d; }
.badge-gray { background: #f1f5f9; color: #475569; }
.pill { display: inline-block; background: #f1f5f9; border: 1px solid var(--border); border-radius: 999px;
  padding: 3px 10px; font-size: 12px; margin: 3px 4px 3px 0; }
.pill-pos { background: #dcfce7; border-color: #bbf7d0; color: #166534; }
.pill-neg { background: #fee2e2; border-color: #fecaca; color: #991b1b; }
.ex-col { display: flex; flex-direction: column; gap: 10px; }
.ex-col-head { display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid var(--border); padding-bottom: 8px; }
.ex-col-head h3 { margin: 0; font-size: 15px; }
.col-pos { border-top: 4px solid #22c55e; }
.col-neu { border-top: 4px solid #94a3b8; }
.col-neg { border-top: 4px solid #ef4444; }
.ex-card { background: #f8fafc; border: 1px solid var(--border); border-radius: 9px; padding: 10px 12px; }
.ex-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 6px; font-size: 12px; }
.ex-likes { font-weight: 700; color: #0f172a; }
.ex-sub { color: var(--muted); margin-left: auto; }
.emo-pill { display: inline-flex; align-items: center; gap: 5px; background: #fff; border: 1px solid var(--border);
  border-radius: 999px; padding: 1px 8px; font-size: 11.5px; font-weight: 600; }
.ex-text { font-size: 13.5px; color: #1e293b; word-break: break-word; }
.xray-controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 10px; }
.xray-controls input { flex: 1 1 240px; padding: 8px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13.5px; }
.xray-controls select { padding: 8px 10px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13px; background: #fff; }
.btn-export { padding: 8px 13px; border: 1px solid #2563eb; background: #2563eb; color: #fff; border-radius: 8px;
  font-size: 13px; font-weight: 600; cursor: pointer; white-space: nowrap; }
.btn-export:hover { background: #1d4ed8; }
.filter-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
.f-btn { border: 1px solid #cbd5e1; background: #fff; padding: 5px 11px; border-radius: 999px; cursor: pointer; font-size: 12.5px; }
.f-btn.active { background: var(--blue); color: #fff; border-color: var(--blue); }
.xray-row { cursor: pointer; transition: background .12s; }
.xray-row:hover { background: #f8fafc; }
.xray-row td.txt-cell { white-space: normal; min-width: 260px; max-width: 480px; }
.xray-reply td.txt-cell { padding-left: 24px; border-left: 3px solid #94a3b8; background: #fcfdff; }
.reply-badge { display: inline-block; background: #e2e8f0; color: #334155; font-size: 11px; font-weight: 700;
  padding: 1px 6px; border-radius: 5px; margin-right: 6px; }
.xray-drawer td { white-space: normal; background: #f8fafc; padding: 14px 16px; }
.xray-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 14px; }
.tier-votes { margin-top: 10px; display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }
.tier-box { background: #fff; border: 1px solid var(--border); border-radius: 8px; padding: 10px; }
.tier-box-title { font-size: 12px; font-weight: 700; color: #334155; margin-bottom: 6px; text-transform: uppercase; letter-spacing: .02em; }
.vote-grid { display: flex; flex-wrap: wrap; gap: 6px; }
.vote-chip { border: 1px solid var(--border); background: #f8fafc; border-radius: 7px; padding: 3px 8px; font-size: 12px; }
.lbl-POS { color: #166534; background: #dcfce7; padding: 1px 6px; border-radius: 5px; font-weight: 700; }
.lbl-NEU { color: #475569; background: #e2e8f0; padding: 1px 6px; border-radius: 5px; font-weight: 700; }
.lbl-NEG { color: #991b1b; background: #fee2e2; padding: 1px 6px; border-radius: 5px; font-weight: 700; }
.pol-meter { display: inline-flex; align-items: center; gap: 6px; vertical-align: middle; }
.pol-track { position: relative; width: 76px; height: 8px; background: #e2e8f0; border-radius: 999px; overflow: hidden; display: inline-block; }
.pol-center { position: absolute; left: 50%; top: 0; bottom: 0; width: 1.5px; background: #475569; z-index: 2; }
.pol-fill-pos { position: absolute; left: 50%; top: 0; bottom: 0; background: #22c55e; }
.pol-fill-neg { position: absolute; top: 0; bottom: 0; background: #ef4444; }
.pol-val { font-size: 11.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
.pager { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-top: 12px; font-size: 13px; }
.pager-btns { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.pager button, .pager select { padding: 5px 12px; border: 1px solid #cbd5e1; background: #fff; border-radius: 6px; cursor: pointer; font-size: 13px; }
.pager button:disabled { opacity: 0.45; cursor: not-allowed; }
.model-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-bottom: 16px; }
.model-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
.model-card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 8px; }
.model-fam { font-size: 11.5px; font-weight: 700; color: var(--muted); text-transform: uppercase; }
.model-name { font-size: 14.5px; font-weight: 700; margin-top: 2px; }
.model-desc { font-size: 12.5px; color: #475569; margin: 8px 0 10px; min-height: 36px; }
.dist-bar { display: flex; height: 10px; border-radius: 999px; overflow: hidden; background: #e2e8f0; }
.seg-pos { background: #22c55e; } .seg-neu { background: #94a3b8; } .seg-neg { background: #ef4444; }
.dist-legend { display: flex; justify-content: space-between; font-size: 11.5px; font-weight: 600; margin: 5px 0 8px; }
.c-pos { color: var(--green); font-weight: 600; } .c-neu { color: var(--gray); font-weight: 600; } .c-neg { color: var(--red); font-weight: 600; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }
th { background: #f8fafc; font-weight: 700; color: #334155; }
.th-tip { cursor: help; text-decoration: underline dotted #94a3b8; text-underline-offset: 3px; }
.row-ensemble { background: #eff6ff; }
.row-system { background: #f0fdf4; font-weight: 600; }
.ref-badge { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 8px; background: #eff6ff; border: 1px solid #bfdbfe;
  color: #1e3a8a; border-radius: 8px; padding: 7px 12px; font-size: 12.5px; margin-bottom: 10px; }
details.collapse-box { background: var(--card); border: 1px solid var(--border); border-radius: 12px; margin-top: 12px; overflow: hidden; }
details.collapse-box > summary { padding: 13px 18px; font-weight: 700; font-size: 14.5px; cursor: pointer; list-style: none;
  display: flex; align-items: center; justify-content: space-between; background: #f8fafc; }
details.collapse-box > summary::-webkit-details-marker { display: none; }
details.collapse-box > summary::after { content: "▾ Mở rộng"; font-size: 12px; color: var(--muted); font-weight: 600; }
details.collapse-box[open] > summary::after { content: "▴ Thu gọn"; }
.collapse-body { padding: 16px 18px; border-top: 1px solid var(--border); }
.warn-banner { background: #fffbeb; border: 1px solid #fcd34d; color: #92400e; border-radius: 8px; padding: 10px 14px; font-size: 13px; }
.heatmap-table th, .heatmap-table td { text-align: center; font-size: 12px; padding: 6px 8px; }
.heatmap-table tbody th { text-align: left; background: #f8fafc; }
.hm-na { color: #94a3b8; background: #f8fafc; }
.feat-row { display: grid; grid-template-columns: 150px 1fr 78px; align-items: center; gap: 8px; margin-bottom: 7px; font-size: 12.5px; }
.feat-name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.feat-track { background: #f1f5f9; height: 10px; border-radius: 999px; overflow: hidden; }
.feat-fill { height: 100%; border-radius: 999px; }
.fill-pos { background: #22c55e; } .fill-neg { background: #ef4444; }
.feat-val { text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }
.pipeline-flow { display: flex; align-items: stretch; gap: 10px; overflow-x: auto; padding-bottom: 6px; }
.stage-card { flex: 1 1 210px; min-width: 210px; background: #f8fafc; border: 1px solid var(--border);
  border-radius: 10px; padding: 14px; display: flex; flex-direction: column; }
.stage-top { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
.stage-id { font-size: 12px; font-weight: 700; color: var(--blue); }
.stage-card h4 { margin: 0 0 4px; font-size: 14px; }
.stage-time { font-size: 12px; color: var(--muted); margin-bottom: 6px; }
.stage-summary { font-size: 12.5px; margin: 0 0 8px; color: #334155; }
.stage-metrics { margin: auto 0 0; padding-left: 16px; font-size: 12px; color: #475569; }
.stage-arrow { display: flex; align-items: center; font-size: 22px; font-weight: 700; color: #94a3b8; }
.formula-box { margin-top: 12px; background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 10px; padding: 12px 14px; }
.formula-row { margin-top: 6px; font-size: 13px; }
.formula-row code { background: #e2e8f0; padding: 2px 6px; border-radius: 6px; font-size: 12px; }
/* Khối Classification Report & Confusion Matrix (Mục 4) */
.eval-card { scroll-margin-top: 88px; }
.eval-card button:focus-visible, .eval-card select:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }
.eval-source-tabs { display: flex; flex-wrap: wrap; gap: 6px; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 12px; }
.eval-tab { border: 1px solid #cbd5e1; background: #fff; color: #334155; padding: 7px 13px; border-radius: 8px;
  font-size: 13px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px; transition: background .12s, border-color .12s; }
.eval-tab:hover { background: #f1f5f9; }
.eval-tab[aria-selected="true"] { background: #0f172a; color: #fff; border-color: #0f172a; }
.eval-tab .tab-count { background: #e2e8f0; color: #334155; font-size: 11px; padding: 1px 6px; border-radius: 999px; font-variant-numeric: tabular-nums; }
.eval-tab[aria-selected="true"] .tab-count { background: #334155; color: #f8fafc; }
.eval-toolbar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; margin-bottom: 12px; }
.eval-toolbar-left, .eval-toolbar-right { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.eval-seg { display: inline-flex; border: 1px solid #cbd5e1; border-radius: 8px; overflow: hidden; background: #fff; }
.eval-seg button { border: 0; background: transparent; color: #334155; padding: 6px 12px; font-size: 12.5px; font-weight: 600; cursor: pointer; }
.eval-seg button + button { border-left: 1px solid #cbd5e1; }
.eval-seg button[aria-selected="true"], .eval-seg button[aria-pressed="true"] { background: var(--blue); color: #fff; }
.eval-select { padding: 6px 10px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 13px; background: #fff; color: #0f172a; min-width: 240px; max-width: 100%; }
.eval-scope-banner { background: #f8fafc; border: 1px solid var(--border); border-left: 3px solid var(--blue);
  border-radius: 8px; padding: 8px 12px; font-size: 12.5px; color: #334155; margin-bottom: 12px; }
.eval-scope-banner.is-offline { background: #fffbeb; border-color: #fde68a; border-left-color: #d97706; color: #78350f; }
.eval-kpi-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(128px, 1fr)); gap: 8px; margin-bottom: 14px; }
.eval-kpi { background: #f8fafc; border: 1px solid var(--border); border-radius: 9px; padding: 9px 11px; }
.eval-kpi .ek-lbl { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .03em; color: var(--muted); }
.eval-kpi .ek-val { font-size: 17px; font-weight: 700; color: #0f172a; margin-top: 2px; font-variant-numeric: tabular-nums; }
.eval-split { display: grid; grid-template-columns: minmax(320px, 1fr) minmax(360px, 1.12fr); gap: 18px; align-items: start; }
@media (max-width: 980px) { .eval-split { grid-template-columns: 1fr; } }
.eval-pane-title { margin: 0 0 8px; font-size: 14px; font-weight: 700; color: #1e293b; display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.eval-table th, .eval-table td { font-variant-numeric: tabular-nums; }
.eval-table td.num, .eval-table th.num { text-align: right; }
.eval-table tfoot td { background: #f8fafc; font-weight: 700; border-top: 2px solid #cbd5e1; border-bottom: 0; }
.f1-mini { display: inline-flex; align-items: center; justify-content: flex-end; gap: 6px; width: 100%; }
.f1-mini-track { width: 48px; height: 6px; background: #e2e8f0; border-radius: 999px; overflow: hidden; flex-shrink: 0; display: inline-block; }
.f1-mini-fill { height: 100%; border-radius: 999px; background: var(--blue); display: block; }
.cm-axis-top { font-size: 11.5px; font-weight: 700; color: #475569; text-align: center; margin-bottom: 4px; letter-spacing: .02em; }
.cm-table { width: 100%; border-collapse: separate; border-spacing: 3px; font-size: 12.5px; }
.cm-table th { background: #f1f5f9; color: #1e293b; font-weight: 700; padding: 6px 8px; border: 0; border-radius: 6px; text-align: center; white-space: nowrap; }
.cm-table th.cm-corner { background: #e2e8f0; font-size: 11px; color: #334155; text-align: left; }
.cm-table tbody th { text-align: left; }
.cm-cell { text-align: center; border-radius: 6px; padding: 9px 6px; min-width: 68px; font-variant-numeric: tabular-nums; line-height: 1.2; border: 1px solid rgba(15, 23, 42, 0.06); }
.cm-cell .cm-main { display: block; font-size: 13.5px; font-weight: 700; }
.cm-cell .cm-sub { display: block; font-size: 10.5px; opacity: 0.88; margin-top: 2px; }
.cm-diag { box-shadow: inset 0 0 0 2px rgba(22, 163, 74, 0.58); }
.cm-zero { background: #f8fafc; color: #64748b; border-color: #e2e8f0; }
.cm-table.cm-compact th { padding: 5px 4px; font-size: 11px; }
.cm-table.cm-compact .cm-cell { min-width: 56px; padding: 6px 3px; }
.cm-table.cm-compact .cm-cell .cm-main { font-size: 12px; }
.cm-table.cm-compact .cm-cell .cm-sub { font-size: 10px; }
.cm-legend { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; font-size: 11.5px; color: #475569; margin-top: 8px; }
.cm-swatch { width: 12px; height: 12px; border-radius: 3px; display: inline-block; vertical-align: middle; margin-right: 4px; border: 1px solid rgba(15,23,42,0.12); }
.cm-insight { margin-top: 8px; padding: 8px 11px; background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; font-size: 12.5px; color: #334155; }
.eval-empty { padding: 18px; background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 10px; font-size: 13.5px; color: #334155; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; }
.btn-secondary { padding: 6px 12px; border: 1px solid #2563eb; background: #fff; color: #1d4ed8; border-radius: 7px; font-size: 12.5px; font-weight: 600; cursor: pointer; }
.btn-secondary:hover { background: #eff6ff; }
"""


# Khối JavaScript tương tác tự chứa cho bảng Comment X-Ray (giữ nguyên chuỗi JS gốc).
# Luồng hoạt động chính:
# - Đọc cấu hình `#xray-config` và mảng dữ liệu `#xray-data` đã thoát an toàn từ Python.
# - Quản lý trạng thái DOM: `pageSize`, `extraVisible` (xem thêm +25), `currentFilter`, `currentSort`,
#   `currentQuery` (debounce 180 ms), `currentPage` và `openStt` (dòng ngăn chi tiết đang mở).
# - `esc()` chống XSS khi dựng HTML động; `polarityBarHtml()` vẽ thước cực tính [-1.0 .. +1.0].
# - `getFilteredAndSorted()` lọc theo pill (POS/NEU/NEG, needs_audit, sarcasm, disagree, on_topic, ai_diff)
#   và từ khóa trên văn bản gốc/username/văn bản sạch, sau đó sắp xếp theo STT/độ tin cậy/điểm cực tính.
# - `renderTierVotes()` và `renderDrawer()` mở ngăn chi tiết hiển thị tiền xử lý, bám sát video,
#   thanh phân bố xác suất cuối, nhận định AI đối chiếu và phiếu bầu theo 3 tầng kiến trúc.
# - `render()` cập nhật bộ đếm, phân trang, huy hiệu cảnh báo và gắn lại toàn bộ `tbody`.
# - `exportFilteredCsv()` xuất tập bình luận đang khớp bộ lọc ra file CSV UTF-8 có BOM để mở đúng tiếng Việt trên Excel.
# - Đăng ký listener click/input/change trên bảng, ô tìm kiếm, dropdown sắp xếp, bộ lọc pill, nút xuất CSV và phân trang.
_HTML_SCRIPT = r"""
(function () {
  const cfg = JSON.parse(document.getElementById('xray-config').textContent || '{}');
  const aiLabel = cfg.aiLabel || 'AI';
  const rawData = JSON.parse(document.getElementById('xray-data').textContent || '[]');
  let pageSize = 25;
  let extraVisible = 0;
  let currentFilter = 'all';
  let currentSort = 'likes_desc';
  let currentQuery = '';
  let currentPage = 1;
  let openStt = null;
  let searchTimer = null;

  function esc(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function polarityBarHtml(score) {
    const s = Math.max(-1, Math.min(1, Number(score || 0)));
    const pct = Math.abs(s) * 50;
    let fill = '';
    if (s >= 0) {
      fill = `<span class="pol-fill-pos" style="width:${pct.toFixed(1)}%"></span>`;
    } else {
      fill = `<span class="pol-fill-neg" style="left:${(50 - pct).toFixed(1)}%;width:${pct.toFixed(1)}%"></span>`;
    }
    const sign = s > 0 ? '+' : '';
    return `<span class="pol-meter" title="Điểm cực tính [-1.0 .. +1.0]: âm là tiêu cực, 0 là trung tính, dương là tích cực">` +
      `<span class="pol-track"><span class="pol-center"></span>${fill}</span>` +
      `<span class="pol-val">${sign}${s.toFixed(2)}</span></span>`;
  }

  function getFilteredAndSorted() {
    const q = currentQuery.trim().toLowerCase();
    const filtered = rawData.filter(item => {
      if (currentFilter === 'POS' && item.polarity_label !== 'POS') return false;
      if (currentFilter === 'NEU' && item.polarity_label !== 'NEU') return false;
      if (currentFilter === 'NEG' && item.polarity_label !== 'NEG') return false;
      if (currentFilter === 'needs_audit' && !item.needs_audit) return false;
      if (currentFilter === 'sarcasm' && !item.has_sarcasm_signal && !item.gemma_is_sarcasm) return false;
      if (currentFilter === 'disagree' && !item.has_disagreement) return false;
      if (currentFilter === 'on_topic' && !item.is_on_topic) return false;
      if (currentFilter === 'ai_diff' && !(item.gemma_audited && item.gemma_polarity && item.gemma_polarity !== item.polarity_label)) return false;
      if (!q) return true;
      return (
        item.original_text.toLowerCase().includes(q) ||
        item.username.toLowerCase().includes(q) ||
        item.cleaned_text.toLowerCase().includes(q)
      );
    });

    if (currentSort === 'likes_desc') {
      filtered.sort((a, b) => a.stt - b.stt);
    } else if (currentSort === 'conf_asc') {
      filtered.sort((a, b) => (a.polarity_confidence - b.polarity_confidence) || (a.stt - b.stt));
    } else if (currentSort === 'score_desc') {
      filtered.sort((a, b) => (b.polarity_score - a.polarity_score) || (b.likes - a.likes));
    } else if (currentSort === 'score_asc') {
      filtered.sort((a, b) => (a.polarity_score - b.polarity_score) || (b.likes - a.likes));
    }
    return filtered;
  }

  function renderTierVotes(title, votes) {
    if (!votes || !votes.length) {
      return `<div class="tier-box"><div class="tier-box-title">${esc(title)}</div><span class="muted">Không chạy nhánh này</span></div>`;
    }
    const chips = votes.map(v =>
      `<div class="vote-chip"><span>${esc(v.name)}:</span> <span class="lbl-${esc(v.pred)}">${esc(v.pred)}</span></div>`
    ).join('');
    return `<div class="tier-box"><div class="tier-box-title">${esc(title)}</div><div class="vote-grid">${chips}</div></div>`;
  }

  function renderDrawer(item) {
    const terms = item.matched_video_terms.length ? item.matched_video_terms.join(', ') : '—';
    const gemmaBlock = item.gemma_audited
      ? `<div style="margin-top:8px;padding:7px 10px;background:#fff;border:1px solid #bfdbfe;border-radius:7px">` +
        `<strong>${esc(aiLabel)} đối chiếu:</strong> <span class="lbl-${esc(item.gemma_polarity)}">${esc(item.gemma_polarity)}</span> ` +
        `(${esc(item.gemma_emotion_vi)})${item.gemma_is_sarcasm ? ' · <span class="badge badge-red">Mỉa mai</span>' : ''} — ${esc(item.gemma_reason)}</div>`
      : '';
    return `
      <tr class="xray-drawer"><td colspan="7">
        <div class="xray-grid">
          <div>
            <div><strong>1. Tiền xử lý &amp; Mức độ bám sát video</strong></div>
            <div style="margin-top:5px;font-size:12.5px">
              <div><span class="lbl">Làm sạch:</span> ${esc(item.cleaned_text)}</div>
              <div><span class="lbl">Tách từ:</span> ${esc(item.segmented_text)}</div>
              <div><span class="lbl">Bám sát video:</span> ${item.is_on_topic ? 'Có' : 'Không'} (điểm liên quan ${item.context_relevance}) | <span class="lbl">Từ khóa khớp:</span> ${esc(terms)}</div>
              <div><span class="lbl" title="Đánh giá mối liên hệ giữa thái độ bình luận và nội dung video">Mức độ bám sát video:</span> ${esc(item.context_alignment || '—')}</div>
            </div>
          </div>
          <div>
            <div><strong>2. Kết quả tổ hợp cuối</strong></div>
            <div style="margin-top:6px">
              <div class="dist-bar" style="height:12px">
                <span class="seg-pos" style="width:${item.score_POS}%"></span>
                <span class="seg-neu" style="width:${item.score_NEU}%"></span>
                <span class="seg-neg" style="width:${item.score_NEG}%"></span>
              </div>
              <div class="dist-legend">
                <span class="c-pos">POS ${item.score_POS}%</span>
                <span class="c-neu">NEU ${item.score_NEU}%</span>
                <span class="c-neg">NEG ${item.score_NEG}%</span>
              </div>
              <div style="font-size:12.5px;display:flex;flex-wrap:wrap;gap:10px;align-items:center">
                <span><span class="lbl" title="Điểm cực tính liên tục từ -1.0 (tiêu cực) đến +1.0 (tích cực)">Điểm cực tính:</span> ${polarityBarHtml(item.polarity_score)}</span>
                <span><span class="lbl">Cảm xúc cuối:</span> <span class="dot" style="background:${esc(item.emotion_color)}"></span> <strong>${esc(item.emotion_vi)}</strong> (${item.emotion_confidence}%)</span>
              </div>
              ${gemmaBlock}
            </div>
          </div>
        </div>
        <div style="margin-top:10px">
          <strong>3. Phiếu bầu mô hình theo 3 tầng kiến trúc:</strong>
          <div class="tier-votes">
            ${renderTierVotes('Tầng 1 · Deep Learning', item.votes_dl)}
            ${renderTierVotes('Tầng 2 · Classical ML', item.votes_ml)}
            ${renderTierVotes('Tầng 3 · Từ điển & Luật', item.votes_rule)}
          </div>
        </div>
      </td></tr>
    `;
  }

  function render() {
    const filtered = getFilteredAndSorted();
    const effectiveLimit = pageSize + extraVisible;
    const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
    if (currentPage > totalPages) currentPage = totalPages;
    const start = (currentPage - 1) * pageSize;
    const end = Math.min(filtered.length, start + effectiveLimit);
    const pageItems = filtered.slice(start, end);

    document.getElementById('xrayCount').textContent =
      `Hiển thị ${pageItems.length} / ${filtered.length} bình luận khớp điều kiện (Tổng ${rawData.length}). Bấm vào dòng bất kỳ để mở chi tiết.`;
    document.getElementById('pageInfo').textContent = `Trang ${currentPage} / ${totalPages}`;
    document.getElementById('prevPage').disabled = currentPage <= 1;
    document.getElementById('nextPage').disabled = end >= filtered.length;
    const loadMoreBtn = document.getElementById('loadMoreBtn');
    if (loadMoreBtn) {
      loadMoreBtn.style.display = end < filtered.length ? 'inline-block' : 'none';
    }

    const tbody = document.getElementById('xrayBody');
    if (!pageItems.length) {
      tbody.innerHTML = '<tr><td colspan="7" class="muted" style="text-align:center;padding:18px">Không có bình luận nào khớp bộ lọc hiện tại.</td></tr>';
      return;
    }

    tbody.innerHTML = pageItems.map(item => {
      const flags = [];
      if (item.needs_audit) {
        flags.push('<span class="badge badge-amber" title="Hệ thống chưa thật sự tự tin hoặc có tín hiệu cần kiểm tra lại">Cần rà soát</span>');
      }
      if (item.has_sarcasm_signal || item.gemma_is_sarcasm) {
        flags.push('<span class="badge badge-red">Mỉa mai</span>');
      }
      if (item.has_disagreement) {
        flags.push('<span class="badge badge-gray" title="Các nhánh Deep Learning, Classical ML và Hệ thống chính có nhãn khác nhau">Nhánh bất đồng</span>');
      }
      if (item.is_on_topic) {
        flags.push('<span class="badge badge-green">Bám video</span>');
      }
      if (item.gemma_audited && item.gemma_polarity && item.gemma_polarity !== item.polarity_label) {
        flags.push(`<span class="badge badge-blue" title="${esc(aiLabel)} dự đoán ${esc(item.gemma_polarity)} khác Hệ thống chính">AI: ${esc(item.gemma_polarity)}</span>`);
      }
      const replyBadge = item.is_reply ? '<span class="reply-badge">↳ Trả lời</span>' : '';
      const rowCls = item.is_reply ? 'xray-row xray-reply' : 'xray-row';
      const rowHtml = `
        <tr class="${rowCls}" data-stt="${item.stt}">
          <td>${item.stt}</td>
          <td class="txt-cell">${replyBadge}<strong>@${esc(item.username || 'user')}</strong>: ${esc(item.original_text)}</td>
          <td>
            <span class="lbl-${esc(item.polarity_label)}">${esc(item.polarity_vi)}</span>
            <small>(${item.polarity_confidence}%)</small>
            <div style="margin-top:3px">${polarityBarHtml(item.polarity_score)}</div>
          </td>
          <td><span class="dot" style="background:${esc(item.emotion_color)}"></span> ${esc(item.emotion_vi)} <small>(${item.emotion_confidence}%)</small></td>
          <td>${item.likes.toLocaleString('en-US')}</td>
          <td>${esc(item.language)}</td>
          <td>${flags.join(' ') || '—'}</td>
        </tr>
      `;
      return openStt === item.stt ? rowHtml + renderDrawer(item) : rowHtml;
    }).join('');
  }

  function csvCell(val) {
    const s = String(val == null ? '' : val);
    if (/[",\r\n]/.test(s)) {
      return '"' + s.replace(/"/g, '""') + '"';
    }
    return s;
  }

  function exportFilteredCsv() {
    const rows = getFilteredAndSorted();
    const header = [
      'STT', 'Username', 'La_Tra_Loi', 'Binh_Luan', 'Ngon_Ngu', 'Likes',
      'Sac_Thai', 'Do_Tin_Cay_Pct', 'Diem_Cuc_Tinh', 'Cam_Xuc', 'Do_Tin_Cay_Cam_Xuc_Pct',
      'Bam_Sat_Video', 'Muc_Do_Bam_Sat_Video', 'Can_Ra_Soat', 'Nghi_Mia_Mai',
      'Nhanh_Bat_Dong', 'AI_Sac_Thai', 'AI_Cam_Xuc', 'AI_Ly_Do'
    ];
    const lines = [header.map(csvCell).join(',')];
    for (const r of rows) {
      lines.push([
        r.stt,
        r.username,
        r.is_reply ? 'Co' : 'Khong',
        r.original_text,
        r.language,
        r.likes,
        r.polarity_label,
        r.polarity_confidence,
        r.polarity_score,
        r.emotion_vi,
        r.emotion_confidence,
        r.is_on_topic ? 'Co' : 'Khong',
        r.context_alignment,
        r.needs_audit ? 'Co' : 'Khong',
        (r.has_sarcasm_signal || r.gemma_is_sarcasm) ? 'Co' : 'Khong',
        r.has_disagreement ? 'Co' : 'Khong',
        r.gemma_audited ? r.gemma_polarity : '',
        r.gemma_audited ? r.gemma_emotion_vi : '',
        r.gemma_audited ? r.gemma_reason : ''
      ].map(csvCell).join(','));
    }
    const blob = new Blob(['\uFEFF' + lines.join('\r\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `comments_filtered_${cfg.runName || 'report'}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  document.getElementById('xrayBody').addEventListener('click', function (e) {
    const tr = e.target.closest('tr.xray-row');
    if (!tr) return;
    const stt = Number(tr.dataset.stt);
    openStt = openStt === stt ? null : stt;
    render();
  });

  document.getElementById('xraySearch').addEventListener('input', function (e) {
    const val = e.target.value;
    if (searchTimer) clearTimeout(searchTimer);
    searchTimer = setTimeout(function () {
      currentQuery = val;
      currentPage = 1;
      extraVisible = 0;
      render();
    }, 180);
  });

  document.getElementById('xraySort').addEventListener('change', function (e) {
    currentSort = e.target.value || 'likes_desc';
    currentPage = 1;
    extraVisible = 0;
    render();
  });

  document.getElementById('xrayFilters').addEventListener('click', function (e) {
    const btn = e.target.closest('button.f-btn');
    if (!btn) return;
    document.querySelectorAll('#xrayFilters .f-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentFilter = btn.dataset.filter;
    currentPage = 1;
    extraVisible = 0;
    render();
  });

  document.getElementById('exportCsvBtn').addEventListener('click', exportFilteredCsv);

  document.getElementById('pageSizeSelect').addEventListener('change', function (e) {
    pageSize = Number(e.target.value) || 25;
    extraVisible = 0;
    currentPage = 1;
    render();
  });

  document.getElementById('prevPage').addEventListener('click', function () {
    if (currentPage > 1) {
      currentPage--;
      extraVisible = 0;
      render();
    }
  });

  document.getElementById('nextPage').addEventListener('click', function () {
    currentPage++;
    extraVisible = 0;
    render();
  });

  document.getElementById('loadMoreBtn').addEventListener('click', function () {
    extraVisible += 25;
    render();
  });

  render();
})();

(function () {
  const dataEl = document.getElementById('eval-metrics-data');
  const root = document.getElementById('eval-metrics');
  if (!dataEl || !root) return;

  const payload = JSON.parse(dataEl.textContent || '{}');
  const online = payload.online || { available: false, audited_count: 0, polarity: [], emotion: [] };
  const offline = payload.offline || {};
  const offlineLangs = Object.keys(offline);

  let currentSource = online.available
    ? 'online'
    : (payload.default_offline_lang && offline[payload.default_offline_lang]
        ? 'offline_' + payload.default_offline_lang
        : (offlineLangs.length ? 'offline_' + offlineLangs[0] : 'online'));
  let currentTask = 'polarity';
  let currentCmMode = 'count'; // 'count' | 'pct'
  let currentModelKey = '';

  const tabsEl = document.getElementById('evalSourceTabs');
  const taskEl = document.getElementById('evalTaskToggle');
  const cmModeEl = document.getElementById('evalCmMode');
  const modelSelect = document.getElementById('evalModelSelect');
  const scopeBanner = document.getElementById('evalScopeBanner');
  const contentEl = document.getElementById('evalContent');

  function esc(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
  }

  function fmtPct(val, digits) {
    const d = digits == null ? 1 : digits;
    return (Number(val || 0) * 100).toFixed(d) + '%';
  }

  function fmtNum(val, digits) {
    const d = digits == null ? 4 : digits;
    return Number(val || 0).toFixed(d);
  }

  function getActiveSourceObj() {
    if (currentSource === 'online') {
      return {
        kind: 'online',
        available: !!online.available,
        models: online[currentTask] || [],
        meta: online,
      };
    }
    const lang = currentSource.replace('offline_', '');
    const blk = offline[lang];
    return {
      kind: 'offline',
      lang: lang,
      available: !!(blk && (blk.polarity.length || blk.emotion.length)),
      models: blk ? (blk[currentTask] || []) : [],
      meta: blk || {},
    };
  }

  function renderTabs() {
    const parts = [];
    const onCount = online.available ? `${online.audited_count} mẫu` : 'Chưa bật GĐ 4';
    parts.push(
      `<button type="button" class="eval-tab" role="tab" data-source="online" aria-selected="${currentSource === 'online'}">` +
      `Video hiện tại (AI Đối chiếu) <span class="tab-count">${esc(onCount)}</span></button>`
    );
    for (const lang of offlineLangs) {
      const blk = offline[lang];
      const srcKey = 'offline_' + lang;
      const nTest = currentTask === 'polarity' ? blk.polarity_test_size : blk.emotion_test_size;
      const badge = nTest ? `Test ${nTest}` : lang.toUpperCase();
      parts.push(
        `<button type="button" class="eval-tab" role="tab" data-source="${esc(srcKey)}" aria-selected="${currentSource === srcKey}">` +
        `Tập test chuẩn (${esc(lang.toUpperCase())}) <span class="tab-count">${esc(badge)}</span></button>`
      );
    }
    tabsEl.innerHTML = parts.join('');
  }

  function syncToggleButtons() {
    taskEl.querySelectorAll('button[data-task]').forEach(btn => {
      const active = btn.dataset.task === currentTask;
      btn.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    cmModeEl.querySelectorAll('button[data-cm-mode]').forEach(btn => {
      const active = btn.dataset.cmMode === currentCmMode;
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
  }

  function syncModelOptions(src) {
    const models = src.models || [];
    if (!models.length) {
      modelSelect.innerHTML = '<option value="">Không có mô hình</option>';
      modelSelect.disabled = true;
      currentModelKey = '';
      return null;
    }
    modelSelect.disabled = false;
    let selected = models.find(m => m.model_key === currentModelKey);
    if (!selected) {
      selected = models.find(m => m.is_primary) || models[0];
      currentModelKey = selected.model_key;
    }
    modelSelect.innerHTML = models.map(m => {
      const nameStr = String(m.name || '');
      const tierStr = String(m.tier_label || '');
      const labelTxt = (tierStr && !nameStr.toLowerCase().includes(tierStr.toLowerCase()))
        ? `${nameStr} — ${tierStr}`
        : nameStr;
      return `<option value="${esc(m.model_key)}"${m.model_key === currentModelKey ? ' selected' : ''}>${esc(labelTxt)}</option>`;
    }).join('');
    return selected;
  }

  function cmCellStyle(isDiag, val, rowSum, maxOff) {
    if (val === 0) {
      return { cls: isDiag ? 'cm-cell cm-zero cm-diag' : 'cm-cell cm-zero', style: '' };
    }
    if (isDiag) {
      const ratio = rowSum > 0 ? Math.min(1, val / rowSum) : 0;
      const alpha = 0.14 + ratio * 0.72;
      const textCol = alpha > 0.56 ? '#ffffff' : '#0f172a';
      return {
        cls: 'cm-cell cm-diag',
        style: `background:rgba(21,128,61,${alpha.toFixed(2)});color:${textCol}`,
      };
    }
    const offRatio = maxOff > 0 ? Math.min(1, val / maxOff) : 0;
    const alpha = 0.08 + offRatio * 0.68;
    const textCol = alpha > 0.52 ? '#ffffff' : '#0f172a';
    return {
      cls: 'cm-cell',
      style: `background:rgba(185,28,28,${alpha.toFixed(2)});color:${textCol}`,
    };
  }

  function renderMetricsView() {
    renderTabs();
    syncToggleButtons();
    const src = getActiveSourceObj();

    if (src.kind === 'online' && !src.available) {
      syncModelOptions({ models: [] });
      scopeBanner.className = 'eval-scope-banner';
      scopeBanner.innerHTML = 'Nguồn: <strong>Video hiện tại (Đối chiếu AI GĐ 4)</strong> — Chưa có nhãn tham chiếu trên video này.';
      const fallbackBtn = offlineLangs.length
        ? `<button type="button" class="btn-secondary" id="jumpOfflineBtn">Xem tập test chuẩn (${esc(offlineLangs[0].toUpperCase())})</button>`
        : '';
      contentEl.innerHTML =
        `<div class="eval-empty">` +
        `<div>Lượt chạy này tắt bước đối chiếu AI độc lập (GĐ 4), nên chưa có nhãn tham chiếu để tính Precision / Recall / F1 và Confusion Matrix cho bình luận của video hiện tại. Chạy lại với cờ <code>--ai-audit</code> để bật bảng này.</div>` +
        `${fallbackBtn}</div>`;
      const jumpBtn = document.getElementById('jumpOfflineBtn');
      if (jumpBtn) {
        jumpBtn.addEventListener('click', function () {
          currentSource = 'offline_' + offlineLangs[0];
          currentModelKey = '';
          renderMetricsView();
        });
      }
      return;
    }

    const model = syncModelOptions(src);
    if (!model) {
      contentEl.innerHTML = '<p class="muted">Không có dữ liệu đánh giá cho tổ hợp đang chọn.</p>';
      return;
    }

    if (src.kind === 'online') {
      scopeBanner.className = 'eval-scope-banner';
      scopeBanner.innerHTML =
        `<strong>Phạm vi:</strong> Đánh giá trên <strong>${model.support}</strong> bình luận đã thẩm định của video hiện tại, ` +
        `dùng nhãn của <strong>${esc(src.meta.ai_label || 'AI Đối chiếu')}</strong> làm mốc tham chiếu (giữ nguyên kết quả GĐ 3).`;
    } else {
      scopeBanner.className = 'eval-scope-banner is-offline';
      const trainTxt = model.train_size != null ? model.train_size.toLocaleString('en-US') : '—';
      const testTxt = model.test_size != null ? model.test_size.toLocaleString('en-US') : model.support.toLocaleString('en-US');
      scopeBanner.innerHTML =
        `<strong>Phạm vi:</strong> Tập kiểm thử có nhãn chuẩn <strong>${esc(src.meta.label || src.lang.toUpperCase())}</strong> ` +
        `(Train ${esc(trainTxt)} / Test ${esc(testTxt)}) — <strong>không phải</strong> bình luận của video hiện tại.`;
    }

    const kpiHtml = `
      <div class="eval-kpi-strip">
        <div class="eval-kpi"><div class="ek-lbl">Accuracy</div><div class="ek-val">${fmtPct(model.accuracy, 2)}</div></div>
        <div class="eval-kpi"><div class="ek-lbl">Macro Precision</div><div class="ek-val">${fmtPct(model.macro_precision, 2)}</div></div>
        <div class="eval-kpi"><div class="ek-lbl">Macro Recall</div><div class="ek-val">${fmtPct(model.macro_recall, 2)}</div></div>
        <div class="eval-kpi"><div class="ek-lbl">Macro F1</div><div class="ek-val">${fmtPct(model.macro_f1, 2)}</div></div>
        <div class="eval-kpi"><div class="ek-lbl">Weighted F1</div><div class="ek-val">${fmtPct(model.weighted_f1, 2)}</div></div>
        <div class="eval-kpi"><div class="ek-lbl">Cohen's Kappa</div><div class="ek-val">${fmtNum(model.cohen_kappa, 4)}</div></div>
      </div>
    `;

    const perRowsHtml = (model.per_class || []).map(pc => {
      const f1Pct = Math.max(0, Math.min(100, Number(pc.f1 || 0) * 100));
      return `
        <tr>
          <td><strong>${esc(pc.display)}</strong></td>
          <td class="num">${fmtPct(pc.precision, 1)}</td>
          <td class="num">${fmtPct(pc.recall, 1)}</td>
          <td class="num"><span class="f1-mini"><span class="f1-mini-track"><span class="f1-mini-fill" style="width:${f1Pct.toFixed(1)}%"></span></span><strong>${fmtPct(pc.f1, 1)}</strong></span></td>
          <td class="num">${Number(pc.support || 0).toLocaleString('en-US')}</td>
        </tr>
      `;
    }).join('');

    const reportTableHtml = `
      <div>
        <div class="eval-pane-title">
          <span>Classification Report theo từng lớp</span>
          <span class="muted">Tổng support: ${Number(model.support || 0).toLocaleString('en-US')}</span>
        </div>
        <div class="table-wrap">
          <table class="eval-table">
            <thead>
              <tr>
                <th>Lớp</th>
                <th class="num" title="Tỷ lệ dự đoán đúng trong các mẫu mô hình gán vào lớp này">Precision</th>
                <th class="num" title="Tỷ lệ mô hình bắt đúng trong tổng mẫu thực tế của lớp này">Recall</th>
                <th class="num" title="Trung bình điều hòa giữa Precision và Recall">F1-score</th>
                <th class="num" title="Số mẫu thực tế thuộc lớp này">Support</th>
              </tr>
            </thead>
            <tbody>${perRowsHtml}</tbody>
            <tfoot>
              <tr>
                <td>Macro Avg</td>
                <td class="num">${fmtPct(model.macro_precision, 1)}</td>
                <td class="num">${fmtPct(model.macro_recall, 1)}</td>
                <td class="num">${fmtPct(model.macro_f1, 1)}</td>
                <td class="num">${Number(model.support || 0).toLocaleString('en-US')}</td>
              </tr>
              <tr>
                <td>Weighted Avg</td>
                <td class="num">${fmtPct(model.weighted_precision, 1)}</td>
                <td class="num">${fmtPct(model.weighted_recall, 1)}</td>
                <td class="num">${fmtPct(model.weighted_f1, 1)}</td>
                <td class="num">${Number(model.support || 0).toLocaleString('en-US')}</td>
              </tr>
            </tfoot>
          </table>
        </div>
      </div>
    `;

    const mat = model.matrix || [];
    const shorts = model.short_labels || model.labels || [];
    const dispLabels = model.display_labels || model.labels || [];
    const k = mat.length;
    const isCompact = k > 4;
    let maxOff = 0;
    for (let i = 0; i < k; i++) {
      for (let j = 0; j < k; j++) {
        if (i !== j && mat[i][j] > maxOff) maxOff = mat[i][j];
      }
    }
    const headerCells = shorts.map((lbl, j) =>
      `<th title="Dự đoán: ${esc(dispLabels[j] || lbl)}">${esc(lbl)}</th>`
    ).join('');
    const bodyRows = mat.map((row, i) => {
      const rowSum = row.reduce((acc, v) => acc + Number(v || 0), 0);
      const cells = row.map((rawVal, j) => {
        const val = Number(rawVal || 0);
        const pct = rowSum > 0 ? (val * 100 / rowSum) : 0;
        const st = cmCellStyle(i === j, val, rowSum, maxOff);
        const mainTxt = currentCmMode === 'pct' ? `${pct.toFixed(1)}%` : val.toLocaleString('en-US');
        const subTxt = currentCmMode === 'pct' ? `n=${val}` : `${pct.toFixed(1)}%`;
        const tip = `Thực tế: ${dispLabels[i] || shorts[i]} · Dự đoán: ${dispLabels[j] || shorts[j]} · ${val} mẫu (${pct.toFixed(1)}% hàng)`;
        return `<td class="${st.cls}" style="${st.style}" title="${esc(tip)}"><span class="cm-main">${esc(mainTxt)}</span><span class="cm-sub">${esc(subTxt)}</span></td>`;
      }).join('');
      return `<tr><th title="Thực tế: ${esc(dispLabels[i] || shorts[i])}">${esc(shorts[i])}</th>${cells}</tr>`;
    }).join('');

    const diagPct = model.support > 0 ? (model.diagonal_correct * 100 / model.support).toFixed(1) : '0.0';
    const topConf = model.top_confusion;
    const confInsight = topConf
      ? `Nhầm lẫn nhiều nhất: <strong>${esc(topConf.actual_short)} → ${esc(topConf.predicted_short)}</strong> (${topConf.count.toLocaleString('en-US')} mẫu, ${topConf.row_pct}% hàng ${esc(topConf.actual_short)}).`
      : 'Không có mẫu dự đoán nhầm ngoài đường chéo.';

    const cmHtml = `
      <div>
        <div class="eval-pane-title">
          <span>Confusion Matrix (${k}×${k})</span>
          <span class="muted">${currentCmMode === 'pct' ? 'Tỷ lệ % theo hàng thực tế (Recall)' : 'Số lượng mẫu &amp; % theo hàng'}</span>
        </div>
        <div class="cm-axis-top">Dự đoán (Predicted) →</div>
        <div class="table-wrap">
          <table class="cm-table${isCompact ? ' cm-compact' : ''}" role="table" aria-label="Ma trận nhầm lẫn">
            <thead><tr><th class="cm-corner">Thực tế ↓ \\ Dự đoán →</th>${headerCells}</tr></thead>
            <tbody>${bodyRows}</tbody>
          </table>
        </div>
        <div class="cm-legend">
          <span><span class="cm-swatch" style="background:rgba(22,163,74,0.55);border-color:rgba(22,163,74,0.9)"></span>Đường chéo (dự đoán đúng)</span>
          <span><span class="cm-swatch" style="background:rgba(220,38,38,0.40)"></span>Ngoài đường chéo (nhầm lẫn)</span>
          <span><span class="cm-swatch" style="background:#f8fafc"></span>0 mẫu</span>
        </div>
        <div class="cm-insight">
          Đúng trên đường chéo: <strong>${Number(model.diagonal_correct || 0).toLocaleString('en-US')} / ${Number(model.support || 0).toLocaleString('en-US')}</strong> (${diagPct}%) · ${confInsight}
        </div>
      </div>
    `;

    contentEl.innerHTML = `${kpiHtml}<div class="eval-split">${reportTableHtml}${cmHtml}</div>`;
  }

  tabsEl.addEventListener('click', function (e) {
    const btn = e.target.closest('button[data-source]');
    if (!btn) return;
    currentSource = btn.dataset.source;
    currentModelKey = '';
    renderMetricsView();
  });

  taskEl.addEventListener('click', function (e) {
    const btn = e.target.closest('button[data-task]');
    if (!btn) return;
    currentTask = btn.dataset.task;
    currentModelKey = '';
    renderMetricsView();
  });

  cmModeEl.addEventListener('click', function (e) {
    const btn = e.target.closest('button[data-cm-mode]');
    if (!btn) return;
    currentCmMode = btn.dataset.cmMode;
    renderMetricsView();
  });

  modelSelect.addEventListener('change', function (e) {
    currentModelKey = e.target.value;
    renderMetricsView();
  });

  renderMetricsView();
})();
"""


def generate_html_report(
    report: dict[str, Any],
    preprocessed: Sequence[Any],
    analyzed: Sequence[Any],
    audits: Sequence[Any],
    save_path: str | Path,
) -> Path:
    """Tạo báo cáo HTML tương tác tự chứa (offline) và ghi ra đĩa.

    Báo cáo tổ chức theo 4 phần: Tổng quan khán giả (KPI & SVG), Bình luận tiêu biểu & từ khóa,
    bảng Comment X-Ray tương tác, và Kiến trúc 3 tầng & Pipeline.

    Args:
        report: Dictionary tổng hợp toàn bộ kết quả pipeline.
        preprocessed: Danh sách bình luận sau tiền xử lý (dùng tính dự phòng số lượng thô).
        analyzed: Danh sách bình luận đã phân tích sắc thái/cảm xúc.
        audits: Danh sách kết quả đối chiếu từ AI kiểm chứng (nếu có).
        save_path: Đường dẫn file `report.html` đầu ra.

    Returns:
        Đối tượng `Path` trỏ tới file HTML đã được ghi.
    """
    # Tạo thư mục cha nếu chưa tồn tại trước khi ghi file báo cáo.
    out_file = Path(save_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Tách các khối dữ liệu chính từ report, dùng dict/list rỗng làm giá trị mặc định an toàn.
    run_name = str(report.get("run_name") or out_file.parent.name or "run")
    media = report.get("media_analysis") or {}
    noise = report.get("noise_filter_summary") or {}
    summary = report.get("sentiment_summary") or {}
    comp = report.get("model_comparison") or {}
    stages = list(report.get("pipeline_stages") or [])
    verdict = report.get("ai_audit_verdict") or {}
    ai_audit_status = report.get("ai_audit_status") or {}
    ai_config = report.get("ai_config") or {}
    # Ưu tiên tên hiển thị ở trạng thái audit thực tế, sau đó mới lấy từ cấu hình hoặc nhãn mặc định.
    ai_label = str(
        ai_audit_status.get("display_name")
        or ai_config.get("audit_display_name")
        or "AI Đối chiếu"
    ).strip()
    keywords = report.get("keywords_tfidf") or {}

    # Đọc các bảng thống kê sắc thái, cảm xúc, ngôn ngữ và nhãn chế độ chạy để hiển thị ở Mục 1.
    pol_counts = summary.get("polarity_counts") or {}
    pol_pcts = summary.get("polarity_percentages") or {}
    emo_counts = summary.get("emotion_counts") or {}
    emo_pcts = summary.get("emotion_percentages") or {}
    lang_counts = summary.get("language_counts") or {}
    formula_map = summary.get("ensemble_formula") or {}
    engine_mode = str(summary.get("engine_mode") or "hybrid")
    engine_label = (
        "Classical ML thuần"
        if engine_mode == "classical"
        else "Hybrid (Deep Learning + Classical ML)"
    )
    model_scope_label = (
        "Đầy đủ 10+1 mô hình ML"
        if summary.get("full_models")
        else "Tinh gọn 5 đại diện ML + Ensemble"
    )

    # Tính các chỉ số tổng quan KPI về lượng bình luận hợp lệ và tỷ lệ lọc nhiễu.
    total_raw = int(noise.get("total_raw_comments", len(preprocessed)) or 0)
    total_valid = int(noise.get("valid_comments", len(analyzed)) or 0)
    filtered_noise = int(noise.get("filtered_noise_count", max(0, total_raw - total_valid)) or 0)
    noise_pct = round(filtered_noise * 100.0 / total_raw, 1) if total_raw > 0 else 0.0

    # Chọn cảm xúc chiếm số lượng cao nhất làm KPI nổi trội; mặc định "Other" khi chưa có số liệu.
    top_emo_key = max(emo_counts, key=emo_counts.get) if emo_counts else "Other"
    top_emo_vi = EMOTION_VI_MAP.get(top_emo_key, top_emo_key)
    top_emo_pct = float(emo_pcts.get(top_emo_key, 0.0) or 0.0)
    top_emo_color = _resolve_emotion_color(top_emo_key)
    avg_conf_pct = round(float(summary.get("avg_confidence", 0.0) or 0.0) * 100.0, 1)

    # Nếu report chưa lưu tổng thời gian thì cộng dồn thời lượng các giai đoạn pipeline.
    total_time = report.get("total_duration_sec")
    if total_time is None:
        total_time = round(sum(float(s.get("duration_sec") or 0.0) for s in stages), 3)

    # Chuẩn bị KPI mức độ bám sát nội dung video (chỉ có số liệu khi lượt chạy bật phân tích media).
    on_topic = summary.get("on_topic_summary")
    if isinstance(on_topic, dict):
        on_cnt = int(on_topic.get("on_topic_count", 0) or 0)
        off_cnt = int(on_topic.get("off_topic_count", max(0, total_valid - on_cnt)) or 0)
        on_pct = float(on_topic.get("on_topic_pct", 0.0) or 0.0)
        avg_rel = float(on_topic.get("avg_context_relevance", 0.0) or 0.0)
        on_topic_kpi_val = f"{on_pct}%"
        on_topic_kpi_sub = f"{on_cnt}/{max(1, total_valid)} bám chủ đề • Liên quan TB: {avg_rel:.3f}"
    else:
        on_cnt = 0
        off_cnt = total_valid
        on_pct = 0.0
        on_topic_kpi_val = "Không có ngữ cảnh"
        on_topic_kpi_sub = "Lượt chạy không bật phân tích nội dung video"

    # Tách riêng dòng tham chiếu AI khỏi danh sách mô hình của hệ thống trước khi tính đồng thuận.
    pol_rows_all = list(comp.get("polarity_models") or [])
    pol_rows = [r for r in pol_rows_all if not _is_reference_row(r)]
    ref_row = next((r for r in pol_rows_all if _is_reference_row(r)), None)
    sys_row = next((r for r in pol_rows if str(r.get("model_key", "")) == "system_main"), None)

    # Chỉ hiển thị thẻ KPI đồng thuận AI khi đã có ít nhất một bình luận được thẩm định.
    has_ai_audit = bool(
        (verdict and int(verdict.get("audited_count", 0) or 0) > 0)
        or any(bool(getattr(g, "gemma_audited", False)) for g in (audits or []))
    )
    sys_agreement = _row_ai_agreement(sys_row) if sys_row else None

    ai_kpi_html = ""
    if has_ai_audit:
        aud_cnt = int(verdict.get("audited_count") or (ref_row or {}).get("total_comments") or 0)
        sarc_rate = float(verdict.get("sarcasm_rate_pct", 0.0) or 0.0)
        acc_verdict = str(verdict.get("accuracy_verdict") or "Đã đối chiếu")
        ag_display = f"{sys_agreement:.1f}%" if sys_agreement is not None else "—"
        ai_kpi_html = f"""
        <div class="kpi">
          <div class="k-lbl">Điểm đồng thuận AI</div>
          <div class="k-val">{_esc(ag_display)}</div>
          <div class="k-sub">{_esc(acc_verdict)} • {aud_cnt} câu • Mỉa mai {sarc_rate}%</div>
        </div>
        """

    # Dựng huy hiệu cấu hình phần cứng thực thi (CPU/CUDA/MPS, thiết bị DL, chế độ FP16).
    rt = summary.get("runtime_profile") or {}
    rt_badge_html = ""
    if isinstance(rt, dict) and rt:
        accel = str(rt.get("accelerator", "cpu")).upper()
        gpu_name = str(rt.get("gpu_name") or "").strip()
        accel_str = f"{accel} ({gpu_name})" if gpu_name and accel != "CPU" else accel
        dl_dev = str(rt.get("dl_device", "cpu"))
        fp16_str = "Bật" if rt.get("dl_use_fp16") else "Tắt"
        rt_badge_html = (
            f'<span class="rt-badge">Phần cứng: <strong>{_esc(accel_str)}</strong> '
            f'• dl_device: <strong>{_esc(dl_dev)}</strong> '
            f'• fp16: <strong>{_esc(fp16_str)}</strong></span>'
        )

    # Mục 1: Dựng 4 biểu đồ SVG (sắc thái, 7 cảm xúc, bám sát video, phân bố độ tin cậy).
    pol_svg_items = [
        {
            "label": "Tích cực (POS)",
            "value": float(pol_counts.get("POS", 0) or 0),
            "max_value": max(1, total_valid),
            "color": "#22c55e",
            "value_text": f"{int(pol_counts.get('POS', 0) or 0)} ({pol_pcts.get('POS', 0)}%)",
        },
        {
            "label": "Trung tính (NEU)",
            "value": float(pol_counts.get("NEU", 0) or 0),
            "max_value": max(1, total_valid),
            "color": "#94a3b8",
            "value_text": f"{int(pol_counts.get('NEU', 0) or 0)} ({pol_pcts.get('NEU', 0)}%)",
        },
        {
            "label": "Tiêu cực (NEG)",
            "value": float(pol_counts.get("NEG", 0) or 0),
            "max_value": max(1, total_valid),
            "color": "#ef4444",
            "value_text": f"{int(pol_counts.get('NEG', 0) or 0)} ({pol_pcts.get('NEG', 0)}%)",
        },
    ]
    pol_svg_html = _svg_horizontal_bars(pol_svg_items, label_width=138, value_width=105)

    # Sắp xếp 7 nhãn cảm xúc giảm dần theo tần suất xuất hiện trên video.
    emo_sorted = sorted(
        ((e_key, int(emo_counts.get(e_key, 0) or 0)) for e_key in EMOTION_LABELS),
        key=lambda kv: kv[1],
        reverse=True,
    )
    emo_svg_items = [
        {
            "label": EMOTION_VI_MAP.get(e_key, e_key),
            "value": float(e_cnt),
            "max_value": max(1, total_valid),
            "color": EMOTION_COLOR_MAP.get(e_key, "#94a3b8"),
            "value_text": f"{e_cnt} ({float(emo_pcts.get(e_key, e_cnt * 100.0 / max(1, total_valid))):.1f}%)",
        }
        for e_key, e_cnt in emo_sorted
    ]
    emo_svg_html = _svg_horizontal_bars(emo_svg_items, bar_height=18, row_gap=9, label_width=155, value_width=105)

    # Biểu đồ tỷ lệ bám sát video và các pill phân loại mức độ liên hệ (alignment).
    if isinstance(on_topic, dict):
        off_pct = round(max(0.0, 100.0 - on_pct), 2)
        topic_svg_items = [
            {
                "label": "Bám sát video (On-topic)",
                "value": float(on_cnt),
                "max_value": max(1, total_valid),
                "color": "#10b981",
                "value_text": f"{on_cnt} ({on_pct}%)",
            },
            {
                "label": "Ngoài lề / Ít liên quan",
                "value": float(off_cnt),
                "max_value": max(1, total_valid),
                "color": "#94a3b8",
                "value_text": f"{off_cnt} ({off_pct}%)",
            },
        ]
        topic_svg_html = _svg_horizontal_bars(topic_svg_items, label_width=165, value_width=105)
        align_pills = "".join(
            f'<span class="pill">{_esc(k)}: <strong>{int(v)}</strong></span>'
            for k, v in (on_topic.get("alignment_counts") or {}).items()
        )
        topic_extra_html = f'<div style="margin-top:10px">{align_pills}</div>' if align_pills else ""
    else:
        topic_svg_html = "<p class='muted'>Chưa có dữ liệu ngữ cảnh video để đánh giá mức độ bám sát.</p>"
        topic_extra_html = ""

    # Fallback tự tính bucket độ tin cậy từ `analyzed` nếu báo cáo nguồn không có trường `confidence_distribution`.
    conf_dist = summary.get("confidence_distribution")
    if not conf_dist and analyzed:
        conf_dist = _fallback_confidence_distribution(analyzed)
    conf_svg_html = _svg_confidence_stacked_bars(conf_dist)
    branch_agr_pct = (conf_dist or {}).get("branch_agreement_pct")
    branch_agr_badge = (
        f'<span class="badge badge-blue" title="Tỷ lệ bình luận mà nhánh chính (DL/ML) trùng nhãn với Hệ thống cuối">'
        f'Đồng thuận nhánh: {float(branch_agr_pct):.1f}%</span>'
        if branch_agr_pct is not None
        else ""
    )

    # Thẻ ngữ cảnh video / media (tóm tắt, chủ đề, quan điểm, thực thể và lưu ý diễn giải).
    entities = ", ".join(str(x) for x in (media.get("doi_tuong_chinh") or [])) or "—"
    if media:
        note_txt = str(media.get("luu_y_danh_gia_comment") or "").strip()
        note_html = (
            f'<div class="media-note"><strong>Lưu ý diễn giải bình luận:</strong> {_esc(note_txt)}</div>'
            if note_txt
            else ""
        )
        media_block_html = f"""
        <div class="media-summary-box">
          <strong>Tóm tắt nội dung:</strong> {_esc(media.get('tom_tat_ngan', '—'))}
        </div>
        <div class="media-kv">
          <div><span class="lbl">Chủ đề chính:</span> <strong>{_esc(media.get('chu_de_chinh', '—'))}</strong></div>
          <div><span class="lbl">Quan điểm nội dung:</span> {_esc(media.get('quan_diem_noi_dung', '—'))}</div>
          <div><span class="lbl">Mục đích:</span> {_esc(media.get('muc_dich_chinh', '—'))} &nbsp;•&nbsp;
               <span class="lbl">Sắc thái bài:</span> {_esc(media.get('sac_thai_noi_dung', '—'))}</div>
          <div><span class="lbl">Thực thể chính:</span> {_esc(entities)}</div>
        </div>
        {note_html}
        """
    else:
        media_block_html = "<p class='muted'>Lượt chạy này không có dữ liệu ngữ cảnh video/ảnh (media_analysis=None).</p>"

    # Thẻ nhận định & kiểm chứng từ AI đối chiếu (điểm mạnh, hạn chế, tỷ lệ mỉa mai).
    if verdict and int(verdict.get("audited_count", 0) or 0) > 0:
        best_model_raw = str(verdict.get("best_model") or "").strip()
        # Ẩn badge mô hình tốt nhất nếu nó trỏ lại vào chính LLM tham chiếu.
        show_best = not _is_reference_best_model(best_model_raw, pol_rows_all, ai_label)
        best_badge = (
            f'<span class="pill pill-pos">Mô hình tốt nhất: <strong>{_esc(best_model_raw)}</strong></span>'
            if show_best
            else ""
        )
        strengths = [str(s) for s in (verdict.get("strengths") or []) if str(s).strip()]
        weaknesses = [str(w) for w in (verdict.get("weaknesses") or []) if str(w).strip()]
        strengths_html = (
            "".join(f"<li>{_esc(s)}</li>" for s in strengths)
            if strengths
            else "<li class='muted'>Không có ghi nhận riêng.</li>"
        )
        weaknesses_html = (
            "".join(f"<li>{_esc(w)}</li>" for w in weaknesses)
            if weaknesses
            else "<li class='muted'>Không có ghi nhận riêng.</li>"
        )
        summary_text = str(verdict.get("summary_vi") or verdict.get("summary") or "").strip()
        verdict_card_html = f"""
        <div class="verdict-box">
          <div class="verdict-meta">
            <span class="badge badge-blue">{_esc(ai_label)}</span>
            <span class="badge badge-amber">{_esc(verdict.get('accuracy_verdict', 'Đã đối chiếu'))}</span>
            <span class="pill">Đối chiếu: <strong>{int(verdict.get('audited_count', 0))}</strong> bình luận</span>
            <span class="pill">Mỉa mai: <strong>{verdict.get('sarcasm_rate_pct', 0)}%</strong> ({int(verdict.get('sarcasm_detected_count', 0))}/{int(verdict.get('audited_count', 0))})</span>
            {best_badge}
          </div>
          {f'<div class="media-summary-box" style="margin:0;border-left-color:#d97706">{_esc(summary_text)}</div>' if summary_text else ''}
          <div class="verdict-lists">
            <div>
              <strong class="c-pos">Điểm mạnh của hệ thống</strong>
              <ul>{strengths_html}</ul>
            </div>
            <div>
              <strong class="c-neg">Điểm cần lưu ý / Hạn chế</strong>
              <ul>{weaknesses_html}</ul>
            </div>
          </div>
        </div>
        """
    else:
        status_msg = str(ai_audit_status.get("message") or "Chưa bật bước đối chiếu AI độc lập (GĐ 4).")
        verdict_card_html = f"<p class='muted'>{_esc(status_msg)}</p>"

    # Mục 2: Dựng 3 cột bình luận tiêu biểu và danh sách pill từ khóa TF-IDF theo nhóm.
    top_examples = summary.get("top_examples") or {}
    top_examples_html = _render_top_examples_html(top_examples)

    # Giới hạn tối đa 10 từ khóa POS/NEG và 12 từ khóa chung để tránh tràn bố cục.
    kw_pos = "".join(
        f'<span class="pill pill-pos">{_esc(k["keyword"])} <small>({float(k.get("tfidf_score", 0)):.2f})</small></span>'
        for k in (keywords.get("positive") or [])[:10]
    )
    kw_neg = "".join(
        f'<span class="pill pill-neg">{_esc(k["keyword"])} <small>({float(k.get("tfidf_score", 0)):.2f})</small></span>'
        for k in (keywords.get("negative") or [])[:10]
    )
    kw_overall = "".join(
        f'<span class="pill">{_esc(k["keyword"])} <small>({float(k.get("tfidf_score", 0)):.3f})</small></span>'
        for k in (keywords.get("overall") or [])[:12]
    )

    # Mục 4: Dựng các thẻ tóm tắt nhánh kiến trúc, badge tham chiếu AI và bảng so sánh mô hình.
    branch_cards = _build_branch_summary_cards(report, analyzed)
    branch_cards_html: list[str] = []
    for bc in branch_cards:
        ag_pill = (
            f'<span class="pill">Khớp AI: <strong>{bc["agreement"]:.1f}%</strong></span>'
            if bc["agreement"] is not None
            else ""
        )
        branch_cards_html.append(
            f"""
            <div class="model-card" style="border-top:4px solid {_esc(bc['color'])}">
              <div class="model-card-head">
                <div>
                  <div class="model-fam">{_esc(bc['tier_label'])}</div>
                  <div class="model-name">{_esc(bc['title'])}</div>
                </div>
                <span class="badge {_esc(bc['badge_cls'])}">{bc['n_samples']} mẫu</span>
              </div>
              <p class="model-desc">{_esc(bc['desc'])}</p>
              <div class="dist-bar" title="POS {bc['pos_pct']}% | NEU {bc['neu_pct']}% | NEG {bc['neg_pct']}%">
                <span class="seg-pos" style="width:{bc['pos_pct']}%"></span>
                <span class="seg-neu" style="width:{bc['neu_pct']}%"></span>
                <span class="seg-neg" style="width:{bc['neg_pct']}%"></span>
              </div>
              <div class="dist-legend">
                <span class="c-pos">POS {bc['pos_pct']}%</span>
                <span class="c-neu">NEU {bc['neu_pct']}%</span>
                <span class="c-neg">NEG {bc['neg_pct']}%</span>
              </div>
              <div class="model-meta">
                <span class="pill">Thời gian: <strong>{_esc(bc['time_str'])}</strong></span>
                {ag_pill}
              </div>
            </div>
            """
        )

    # Chỉ bật 3 cột Khớp AI / Macro-F1 / Kappa khi ít nhất một mô hình có số liệu đối chiếu.
    has_ai_col = any(_row_ai_agreement(r) is not None for r in pol_rows)
    ref_badge_html = ""
    if ref_row is not None:
        ref_badge_html = (
            f'<div class="ref-badge">'
            f'<strong>Mốc đối chiếu AI ({_esc(ai_label)}):</strong> '
            f'Đã thẩm định <strong>{int(ref_row.get("total_comments", 0))}</strong> bình luận '
            f'• POS {ref_row.get("pos_pct", 0)}% | NEU {ref_row.get("neu_pct", 0)}% | NEG {ref_row.get("neg_pct", 0)}% '
            f'• Thời gian: <strong>{_esc(_fmt_time(ref_row.get("inference_time_sec")))}</strong>'
            f'</div>'
        )

    comp_rows_html: list[str] = []
    # Lặp từng mô hình của hệ thống và gắn màu nền riêng cho dòng `system` và `ensemble`.
    for r in pol_rows:
        tier = str(r.get("tier", "base"))
        row_cls = "row-system" if tier == "system" else ("row-ensemble" if tier == "ensemble" else "")
        ai_cells = ""
        if has_ai_col:
            ag_v = _row_ai_agreement(r)
            mf1_v = _row_ai_macro_f1(r)
            kap_v = _row_ai_kappa(r)
            ag_txt = f"{ag_v:.2f}%" if ag_v is not None else "—"
            mf1_txt = f"{mf1_v:.4f}" if mf1_v is not None else "—"
            kap_txt = f"{kap_v:.4f}" if kap_v is not None else "—"
            ai_cells = f"<td><strong>{ag_txt}</strong></td><td>{mf1_txt}</td><td>{kap_txt}</td>"
        comp_rows_html.append(
            f"""
            <tr class="{row_cls}">
              <td><strong>{_esc(r.get('model'))}</strong></td>
              <td>{_esc(_tier_display_label(r))}</td>
              <td>{int(r.get('total_comments', 0))}</td>
              <td class="c-pos">{r.get('pos_pct', 0)}% ({int(r.get('pos_count', 0))})</td>
              <td class="c-neu">{r.get('neu_pct', 0)}% ({int(r.get('neu_count', 0))})</td>
              <td class="c-neg">{r.get('neg_pct', 0)}% ({int(r.get('neg_count', 0))})</td>
              {ai_cells}
              <td>{_esc(_fmt_time(r.get('inference_time_sec')))}</td>
            </tr>
            """
        )

    # Khối thu gọn 1: Thẻ chi tiết các mô hình Classical ML con và thanh trọng số đặc trưng.
    sub_cards = _build_submodel_cards_data(report)
    sub_cards_html: list[str] = []
    for sc in sub_cards:
        bench_pill = (
            f'<span class="pill">Test {sc["dom_lang"]} Macro-F1: <strong>{sc["bench_macro_f1"]}%</strong></span>'
            if sc["bench_macro_f1"] is not None
            else ""
        )
        ag_pill = (
            f'<span class="pill">Khớp AI: <strong>{sc["agreement_ai"]:.1f}%</strong></span>'
            if sc["agreement_ai"] is not None
            else ""
        )
        sub_cards_html.append(
            f"""
            <div class="model-card" style="border-top:4px solid {_esc(sc['color'])}">
              <div class="model-card-head">
                <div>
                  <div class="model-fam">{_esc(sc['family_vi'])}</div>
                  <div class="model-name">{_esc(sc['model'])}</div>
                </div>
              </div>
              <p class="model-desc">{_esc(sc['desc_vi'])}</p>
              <div class="dist-bar">
                <span class="seg-pos" style="width:{sc['pos_pct']}%"></span>
                <span class="seg-neu" style="width:{sc['neu_pct']}%"></span>
                <span class="seg-neg" style="width:{sc['neg_pct']}%"></span>
              </div>
              <div class="dist-legend">
                <span class="c-pos">POS {sc['pos_pct']}%</span>
                <span class="c-neu">NEU {sc['neu_pct']}%</span>
                <span class="c-neg">NEG {sc['neg_pct']}%</span>
              </div>
              <div class="model-meta">
                <span class="pill">Chạy: <strong>{_esc(sc['time_str'])}</strong></span>
                {bench_pill}
                {ag_pill}
              </div>
            </div>
            """
        )

    # Chọn ngôn ngữ chủ đạo để rút đúng top 7 đặc trưng kéo về POS/NEG từ benchmark offline.
    benchmark = summary.get("classical_ml_benchmark") or {}
    dom_lang = "vi" if int(lang_counts.get("vi", 0) or 0) >= int(lang_counts.get("en", 0) or 0) else "en"
    if dom_lang not in benchmark and benchmark:
        dom_lang = next(iter(benchmark.keys()))
    top_pol_feats = ((benchmark.get(dom_lang) or {}).get("top_features") or {}).get("polarity") or {}
    pos_feats = list(top_pol_feats.get("POS") or [])[:7]
    neg_feats = list(top_pol_feats.get("NEG") or [])[:7]
    # Dùng trọng số lớn nhất chung giữa cả hai cực để so sánh độ dài thanh trực quan.
    max_fw = max([float(x.get("weight", 0.0)) for x in pos_feats + neg_feats] or [1.0]) or 1.0

    def _feat_bars(items: Sequence[dict[str, Any]], bar_cls: str) -> str:
        """Dựng danh sách thanh ngang hiển thị trọng số các đặc trưng từ ngữ/ký tự.

        Args:
            items: Danh sách mục `{"feature": str, "weight": float}`.
            bar_cls: Lớp CSS màu thanh (`fill-pos` hoặc `fill-neg`).

        Returns:
            Chuỗi HTML các dòng `.feat-row` hoặc đoạn văn báo trống.
        """
        if not items:
            return "<p class='muted'>Không có dữ liệu.</p>"
        rows: list[str] = []
        # Chuẩn hóa chiều rộng thanh theo `max_fw` của nhóm POS/NEG và chặn trần 100%.
        for it in items:
            w = float(it.get("weight", 0.0))
            pct = min(100.0, w * 100.0 / max_fw)
            rows.append(
                f'<div class="feat-row">'
                f'<span class="feat-name">{_esc(_clean_feature_label(str(it.get("feature", ""))))}</span>'
                f'<div class="feat-track"><div class="feat-fill {bar_cls}" style="width:{pct:.1f}%"></div></div>'
                f'<span class="feat-val">{w:.2f}</span>'
                f'</div>'
            )
        return "".join(rows)

    # Khối thu gọn 2: Ma trận đồng thuận (heatmap % trùng nhãn giữa các cặp mô hình).
    agr = _compute_agreement_matrix(analyzed, pol_rows)
    agr_html = "<p class='muted'>Chưa đủ số mô hình để tính ma trận đồng thuận.</p>"
    if agr["labels"]:
        th_cells = "".join(f"<th>{_esc(lbl)}</th>" for lbl in agr["labels"])
        body_rows: list[str] = []
        for lbl_r, row_vals in zip(agr["labels"], agr["matrix"]):
            tds: list[str] = [f"<th>{_esc(lbl_r)}</th>"]
            for val in row_vals:
                if val is None:
                    tds.append("<td class='hm-na'>—</td>")
                else:
                    # Ánh xạ % đồng thuận sang độ đậm nền xanh (alpha trong [0.08, 0.75]); nền đậm thì đổi chữ sang trắng.
                    alpha = max(0.08, min(0.75, (float(val) - 35.0) / 85.0))
                    tds.append(
                        f"<td style='background:rgba(37,99,235,{alpha:.2f});"
                        f"color:{'#ffffff' if alpha > 0.45 else '#0f172a'}'>{val:.1f}%</td>"
                    )
            body_rows.append(f"<tr>{''.join(tds)}</tr>")
        agr_html = f"""
        <p class="muted" style="margin-top:0">Tỷ lệ % số bình luận trên video mà hai mô hình dự đoán cùng một nhãn POS / NEU / NEG.</p>
        <div class="table-wrap">
          <table class="heatmap-table">
            <thead><tr><th>Mô hình</th>{th_cells}</tr></thead>
            <tbody>{''.join(body_rows)}</tbody>
          </table>
        </div>
        """

    # Khối thu gọn 4: Luồng các giai đoạn pipeline, lý do lọc nhiễu và công thức tổ hợp GĐ 3.
    status_badge_map = {
        "completed": ("ĐÃ CHẠY", "badge-green"),
        "cached": ("DÙNG CACHE", "badge-blue"),
        "skipped": ("BỎ QUA", "badge-gray"),
        "failed": ("LỖI", "badge-red"),
    }
    stage_cards_html: list[str] = []
    # Tạo thẻ từng giai đoạn nối nhau bằng mũi tên `→` (trừ giai đoạn cuối).
    for idx, st in enumerate(stages):
        st_status = str(st.get("status", "completed")).lower()
        st_text, st_cls = status_badge_map.get(st_status, (st_status.upper(), "badge-gray"))
        metrics_html = "".join(
            f"<li><span>{_esc(k)}:</span> <strong>{_esc(v)}</strong></li>"
            for k, v in (st.get("metrics") or {}).items()
        )
        arrow = '<div class="stage-arrow">→</div>' if idx < len(stages) - 1 else ""
        stage_cards_html.append(
            f"""
            <div class="stage-card">
              <div class="stage-top">
                <span class="stage-id">{_esc(st.get("id", f"GĐ {idx}"))}</span>
                <span class="badge {st_cls}">{_esc(st_text)}</span>
              </div>
              <h4>{_esc(st.get("title", ""))}</h4>
              <div class="stage-time">Thời gian: <strong>{_esc(_fmt_time(st.get("duration_sec")))}</strong></div>
              <p class="stage-summary">{_esc(st.get("summary", ""))}</p>
              {f'<ul class="stage-metrics">{metrics_html}</ul>' if metrics_html else ''}
            </div>
            {arrow}
            """
        )

    # Quy đổi mã lý do lọc nhiễu kỹ thuật sang nhãn tiếng Việt ngắn gọn.
    reason_vi = {
        "FILTERED_EMPTY": "Rỗng",
        "FILTERED_UNSUPPORTED_LANG": "Ngoại ngữ",
        "FILTERED_URL_OR_SYMBOL": "URL/Số/Emoji",
        "FILTERED_TAG_FRIEND": "Chỉ @tag",
        "FILTERED_NAME_ONLY": "Chỉ tên riêng",
        "FILTERED_SPAM_AD": "Spam/QC",
        "FILTERED_MEANINGLESS": "Vô nghĩa/Seeding",
    }
    noise_pills = "".join(
        f'<span class="pill">{_esc(reason_vi.get(k, k))}: <strong>{int(v)}</strong></span>'
        for k, v in (noise.get("filter_reasons") or {}).items()
    )
    formula_rows = "".join(
        f'<div class="formula-row"><span class="badge badge-blue">{_esc(k.upper())}</span> <code>{_esc(v)}</code></div>'
        for k, v in formula_map.items()
    )

    # Khối thu gọn 3: Nạp benchmark đầy đủ (VI & EN) và tính bộ chỉ số Online (so với AI GĐ 4).
    full_offline_bench = _load_full_offline_benchmark(benchmark)
    emo_rows_all = list(comp.get("emotion_models") or [])
    online_eval_payload = _build_online_evaluation_payload(
        analyzed=analyzed,
        audits=audits,
        pol_rows=pol_rows,
        emo_rows=emo_rows_all,
        ai_label=ai_label,
    )
    default_offline_lang = dom_lang if dom_lang in full_offline_bench else (
        next(iter(full_offline_bench.keys()), "vi")
    )
    eval_metrics_json = _safe_json_for_script(
        {
            "online": online_eval_payload,
            "offline": full_offline_bench,
            "default_offline_lang": default_offline_lang,
        }
    )

    benchmark_details_html = _render_benchmark_details_html(
        benchmark,
        dom_lang,
        bool(summary.get("full_models")),
        pos_feats,
        neg_feats,
        full_offline_bench=full_offline_bench,
    )

    # Đóng gói payload JSON cho bảng Comment X-Ray và cấu hình JS đã thoát an toàn.
    xray_items = _build_xray_items(analyzed, audits)
    xray_json = _safe_json_for_script(xray_items)
    xray_config_json = _safe_json_for_script(
        {"aiLabel": ai_label, "hasAiAudit": has_ai_audit, "runName": run_name}
    )

    # Chỉ chèn nút lọc "AI khác Hệ thống" khi lượt chạy có dữ liệu đối chiếu AI.
    ai_diff_pill = (
        '<button class="f-btn" data-filter="ai_diff" '
        'title="Các bình luận mà AI đối chiếu chọn nhãn POS/NEU/NEG khác với Hệ thống chính">'
        'AI khác Hệ thống</button>'
        if has_ai_audit
        else ""
    )

    # Tạo tiêu đề 3 cột đánh giá chéo với AI (để trống nếu không có đối chiếu).
    ai_th_cols = (
        '<th>Khớp AI</th>'
        '<th class="th-tip" title="Macro-F1 (0–1): Trung bình F1 không trọng số giữa 3 lớp POS/NEU/NEG, đánh giá công bằng ngay cả khi dữ liệu mất cân bằng.">Macro-F1</th>'
        '<th class="th-tip" title="Cohen\'s Kappa (-1 đến 1): Đo mức độ đồng thuận giữa mô hình và AI sau khi loại trừ yếu tố trùng hợp ngẫu nhiên.">Kappa</th>'
        if has_ai_col
        else ""
    )

    # Khung HTML tổng thể tự chứa (giữ nguyên chuỗi template `html_doc` gốc).
    # Cấu trúc trang và các khối nội dung được tiêm vào:
    # - `<head>`: metadata UTF-8/viewport, tiêu đề theo `run_name`, CSS nội tuyến `_HTML_CSS`.
    # - `<header class="topbar">`: thanh điều hướng dính trỏ tới 4 neo mục (#overview, #highlights, #xray, #models).
    # - Mục 1 `#overview`: lưới KPI (kèm `ai_kpi_html`), dải runtime `rt_badge_html`, 4 biểu đồ SVG,
    #   thẻ ngữ cảnh video `media_block_html` và thẻ nhận định AI `verdict_card_html`.
    # - Mục 2 `#highlights`: 3 cột bình luận tiêu biểu `top_examples_html` và từ khóa TF-IDF (`kw_pos`, `kw_neg`, `kw_overall`).
    # - Mục 3 `#xray`: thanh tìm kiếm/sắp xếp/xuất CSV, bộ pill lọc (kèm `ai_diff_pill`), bảng rỗng `#xrayBody` và phân trang.
    # - Mục 4 `#models`: thẻ tầng `branch_cards_html`, bảng so sánh `comp_rows_html` (kèm `ref_badge_html`, `ai_th_cols`),
    #   cùng 4 khối mở rộng `<details>` (ML con + đặc trưng, heatmap đồng thuận, benchmark offline, pipeline + lọc nhiễu + công thức).
    # - Cuối `<body>`: 2 thẻ JSON (`#xray-config`, `#xray-data`) và script tương tác `_HTML_SCRIPT`.
    html_doc = f"""<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Báo cáo Phân tích Cảm xúc — {_esc(run_name)}</title>
  <style>{_HTML_CSS}</style>
</head>
<body>
  <header class="topbar">
    <div class="title">Báo cáo Phân tích Cảm xúc TikTok <code>{_esc(run_name)}</code></div>
    <nav>
      <a href="#overview">1. Tổng quan Khán giả</a>
      <a href="#highlights">2. Tiêu biểu &amp; Từ khóa</a>
      <a href="#xray">3. Khám phá Bình luận</a>
      <a href="#models">4. Kiến trúc 3 Tầng &amp; Pipeline</a>
    </nav>
  </header>

  <main class="container">
    <section id="overview" class="section">
      <h2 class="section-title">1. Tổng quan Khán giả</h2>
      <div class="kpi-grid">
        <div class="kpi">
          <div class="k-lbl">Tổng bình luận hợp lệ</div>
          <div class="k-val">{total_valid:,} <small style="font-size:13px;color:var(--muted);font-weight:500">/ {total_raw:,}</small></div>
          <div class="k-sub">Lọc nhiễu: {filtered_noise:,} ({noise_pct}%) • VI: {int(lang_counts.get('vi', 0))} | EN: {int(lang_counts.get('en', 0))}</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">Sắc thái chủ đạo</div>
          <div class="k-val">{_esc(summary.get('overall_tendency', '—'))}</div>
          <div class="k-sub">POS {pol_pcts.get('POS', 0)}% | NEU {pol_pcts.get('NEU', 0)}% | NEG {pol_pcts.get('NEG', 0)}%</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">Cảm xúc nổi trội</div>
          <div class="k-val"><span class="dot" style="background:{_esc(top_emo_color)};width:12px;height:12px"></span>{_esc(top_emo_vi)}</div>
          <div class="k-sub">Chiếm {top_emo_pct}% • Tự tin TB: {avg_conf_pct}%</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">Tỷ lệ bám sát nội dung video</div>
          <div class="k-val">{_esc(on_topic_kpi_val)}</div>
          <div class="k-sub">{_esc(on_topic_kpi_sub)}</div>
        </div>
        {ai_kpi_html}
      </div>

      <div class="rt-strip">
        <span class="rt-badge">Chế độ: <strong>{_esc(engine_label)}</strong></span>
        <span class="rt-badge">Phạm vi ML: <strong>{_esc(model_scope_label)}</strong></span>
        <span class="rt-badge">Tổng thời gian: <strong>{_esc(_fmt_time(total_time))}</strong></span>
        {rt_badge_html}
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-title"><span>Phân bố Sắc thái Bình luận</span><span class="muted">{total_valid:,} bình luận</span></div>
          {pol_svg_html}
        </div>
        <div class="card">
          <div class="card-title"><span>Phân bố 7 Cung bậc Cảm xúc</span><span class="muted">Màu ngữ nghĩa</span></div>
          {emo_svg_html}
        </div>
        <div class="card">
          <div class="card-title"><span>Tỷ lệ Bám sát Nội dung Video</span><span class="muted">Ngữ cảnh Media</span></div>
          {topic_svg_html}
          {topic_extra_html}
        </div>
        <div class="card">
          <div class="card-title"><span>Phân bố Độ tin cậy Dự đoán</span>{branch_agr_badge}</div>
          <div class="legend-inline">
            <span class="legend-item"><span class="dot" style="background:#22c55e"></span>POS</span>
            <span class="legend-item"><span class="dot" style="background:#94a3b8"></span>NEU</span>
            <span class="legend-item"><span class="dot" style="background:#ef4444"></span>NEG</span>
          </div>
          {conf_svg_html}
        </div>
      </div>

      <div class="grid-2" style="margin-top:16px">
        <div class="card">
          <div class="card-title"><span>Ngữ cảnh Video / Media</span></div>
          {media_block_html}
        </div>
        <div class="card">
          <div class="card-title"><span>Nhận định &amp; Kiểm chứng từ AI</span></div>
          {verdict_card_html}
        </div>
      </div>
    </section>

    <section id="highlights" class="section">
      <h2 class="section-title">2. Tiêu biểu &amp; Từ khóa</h2>
      <div class="grid-3">
        {top_examples_html}
      </div>
      <div class="card" style="margin-top:16px">
        <div class="card-title"><span>Từ khóa đặc trưng trong bình luận (TF-IDF)</span></div>
        <div class="grid-2">
          <div>
            <div style="margin-bottom:6px"><strong class="c-pos">Từ khóa nhóm Tích cực (POS)</strong></div>
            <div>{kw_pos or '<span class="muted">Không có từ khóa POS nổi bật.</span>'}</div>
          </div>
          <div>
            <div style="margin-bottom:6px"><strong class="c-neg">Từ khóa nhóm Tiêu cực (NEG)</strong></div>
            <div>{kw_neg or '<span class="muted">Không có từ khóa NEG nổi bật.</span>'}</div>
          </div>
        </div>
        <div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--border)">
          <div style="margin-bottom:6px"><strong>Từ khóa nổi bật chung toàn video</strong></div>
          <div>{kw_overall or '<span class="muted">—</span>'}</div>
        </div>
      </div>
    </section>

    <section id="xray" class="section">
      <h2 class="section-title">3. Khám phá Bình luận (Comment X-Ray)</h2>
      <div class="card">
        <div class="xray-controls">
          <input id="xraySearch" type="text" placeholder="Tìm nội dung bình luận, @username hoặc từ khóa..." />
          <select id="xraySort" aria-label="Sắp xếp bình luận">
            <option value="likes_desc">Sắp xếp: Lượt thích ↓</option>
            <option value="conf_asc">Sắp xếp: Độ tin cậy ↑</option>
            <option value="score_desc">Sắp xếp: Điểm tích cực ↓</option>
            <option value="score_asc">Sắp xếp: Điểm tiêu cực ↓</option>
          </select>
          <button id="exportCsvBtn" class="btn-export" type="button">Xuất CSV (theo bộ lọc)</button>
        </div>
        <div id="xrayFilters" class="filter-pills">
          <button class="f-btn active" data-filter="all">Tất cả</button>
          <button class="f-btn" data-filter="POS">Tích cực</button>
          <button class="f-btn" data-filter="NEU">Trung tính</button>
          <button class="f-btn" data-filter="NEG">Tiêu cực</button>
          <button class="f-btn" data-filter="needs_audit" title="Hệ thống chưa thật sự tự tin hoặc phát hiện dấu hiệu mỉa mai/trái chiều nên đánh dấu cần kiểm tra lại">Cần rà soát</button>
          <button class="f-btn" data-filter="sarcasm">Nghi mỉa mai</button>
          <button class="f-btn" data-filter="disagree" title="Nhánh Deep Learning, Classical ML Meta-Ensemble và Hệ thống chính (hoặc ViSoBERT vs PhoBERT) đưa ra nhãn khác nhau">Nhánh bất đồng</button>
          <button class="f-btn" data-filter="on_topic" title="Bình luận đề cập trực tiếp tới chủ đề hoặc thực thể trong video">Bám sát video</button>
          {ai_diff_pill}
        </div>
        <div class="muted" id="xrayCount" style="margin-bottom:8px"></div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>#</th>
                <th>Bình luận</th>
                <th class="th-tip" title="Nhãn sắc thái, độ tự tin (%) và Điểm cực tính (Polarity Score) nằm trong khoảng [-1.0 .. +1.0]">Sắc thái &amp; Điểm</th>
                <th>Cảm xúc</th>
                <th>Likes</th>
                <th>Ngôn ngữ</th>
                <th>Cờ</th>
              </tr>
            </thead>
            <tbody id="xrayBody"></tbody>
          </table>
        </div>
        <div class="pager">
          <div class="pager-btns">
            <button id="prevPage" type="button">← Trước</button>
            <span id="pageInfo"></span>
            <button id="nextPage" type="button">Sau →</button>
            <button id="loadMoreBtn" type="button">Xem thêm (+25)</button>
          </div>
          <div>
            <label for="pageSizeSelect" class="muted">Số dòng/trang:</label>
            <select id="pageSizeSelect">
              <option value="25" selected>25</option>
              <option value="50">50</option>
              <option value="100">100</option>
            </select>
          </div>
        </div>
      </div>
    </section>

    <section id="models" class="section">
      <h2 class="section-title">4. Kiến trúc 3 Tầng &amp; Pipeline</h2>
      <div class="model-cards">
        {''.join(branch_cards_html) or '<p class="muted">Chưa có thông tin nhánh mô hình.</p>'}
      </div>

      <div class="card">
        <div class="card-title"><span>Bảng so sánh các mô hình trên video hiện tại</span></div>
        {ref_badge_html}
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Mô hình</th>
                <th>Tầng kiến trúc</th>
                <th>Số mẫu</th>
                <th>Tích cực (POS)</th>
                <th>Trung tính (NEU)</th>
                <th>Tiêu cực (NEG)</th>
                {ai_th_cols}
                <th>Thời gian</th>
              </tr>
            </thead>
            <tbody>{''.join(comp_rows_html)}</tbody>
          </table>
        </div>
      </div>

      <div id="eval-metrics" class="card eval-card" style="margin-top:16px">
        <div class="card-title">
          <span>Chỉ số Phân loại (Precision / Recall / F1-score) &amp; Confusion Matrix</span>
          <span class="muted">Đánh giá chi tiết từng lớp</span>
        </div>
        <div id="evalSourceTabs" class="eval-source-tabs" role="tablist" aria-label="Nguồn dữ liệu đánh giá"></div>
        <div class="eval-toolbar">
          <div class="eval-toolbar-left">
            <div id="evalTaskToggle" class="eval-seg" role="tablist" aria-label="Chọn bài toán đánh giá">
              <button type="button" role="tab" data-task="polarity" aria-selected="true">Sắc thái (3 lớp)</button>
              <button type="button" role="tab" data-task="emotion" aria-selected="false">Cảm xúc (7 lớp)</button>
            </div>
            <select id="evalModelSelect" class="eval-select" aria-label="Chọn mô hình xem chỉ số"></select>
          </div>
          <div class="eval-toolbar-right">
            <div id="evalCmMode" class="eval-seg" role="group" aria-label="Chế độ hiển thị ô ma trận nhầm lẫn">
              <button type="button" data-cm-mode="count" aria-pressed="true">Số lượng</button>
              <button type="button" data-cm-mode="pct" aria-pressed="false">% theo hàng (Recall)</button>
            </div>
          </div>
        </div>
        <div id="evalScopeBanner" class="eval-scope-banner"></div>
        <div id="evalContent"></div>
      </div>

      <details class="collapse-box">
        <summary>Chi tiết từng mô hình ML con &amp; Đặc trưng từ ngữ (Offline)</summary>
        <div class="collapse-body">
          <div class="model-cards">
            {''.join(sub_cards_html) or '<p class="muted">Không có mô hình ML con nào khác.</p>'}
          </div>
          <div class="grid-2">
            <div>
              <div style="margin-bottom:8px"><strong class="c-pos">Đặc trưng kéo về Tích cực (POS)</strong></div>
              {_feat_bars(pos_feats, 'fill-pos')}
            </div>
            <div>
              <div style="margin-bottom:8px"><strong class="c-neg">Đặc trưng kéo về Tiêu cực (NEG)</strong></div>
              {_feat_bars(neg_feats, 'fill-neg')}
            </div>
          </div>
        </div>
      </details>

      <details class="collapse-box">
        <summary>Ma trận đồng thuận giữa các mô hình (Heatmap)</summary>
        <div class="collapse-body">{agr_html}</div>
      </details>

      <details class="collapse-box">
        <summary>Benchmark tập test chuẩn (Offline Classical ML)</summary>
        <div class="collapse-body">{benchmark_details_html}</div>
      </details>

      <details class="collapse-box">
        <summary>Live Pipeline Funnel &amp; Công thức tổ hợp GĐ 3</summary>
        <div class="collapse-body">
          <div class="pipeline-flow">{''.join(stage_cards_html)}</div>
          <div style="margin-top:12px;font-size:13.5px">
            <strong>Chi tiết lọc nhiễu:</strong>
            {noise_pills if noise_pills else '<span class="muted">Không có bình luận nhiễu.</span>'}
          </div>
          {f'<div class="formula-box"><strong>Công thức tổ hợp điểm cuối (Giai đoạn 3):</strong>{formula_rows}</div>' if formula_rows else ''}
        </div>
      </details>
    </section>
  </main>

  <script id="xray-config" type="application/json">{xray_config_json}</script>
  <script id="xray-data" type="application/json">{xray_json}</script>
  <script id="eval-metrics-data" type="application/json">{eval_metrics_json}</script>
  <script>{_HTML_SCRIPT}</script>
</body>
</html>
"""
    # Ghi file báo cáo theo UTF-8 để giữ nguyên tiếng Việt và ký tự emoji.
    out_file.write_text(html_doc, encoding="utf-8")
    return out_file
