"""Vẽ dashboard Matplotlib 2x2 từ báo cáo phân tích cảm xúc.

Luồng xử lý chính:
- Ánh xạ màu sắc, tên hiển thị rút gọn, tầng kiến trúc và thứ tự sắp xếp mô hình.
- Dựng các panel độc lập: sắc thái (polarity), 7 cảm xúc, bám sát nội dung/ngôn ngữ,
  từ khóa TF-IDF, so sánh độ đồng thuận/Macro-F1, benchmark offline, tốc độ suy luận
  (thang log) và phân bố độ tin cậy.
- Cung cấp 3 hàm xuất hình qua `save_path`: `plot_overview_dashboard` (thường lưu
  `dashboard_overview.png`), `plot_models_dashboard` (thường lưu `dashboard_models.png`)
  và `plot_sentiment_dashboard` (dashboard 2x2 gộp cũ để tương thích ngược).
"""

# Cho phép dùng chú thích kiểu trễ (forward reference) trong Python
from __future__ import annotations

# Thư viện chuẩn quản lý đường dẫn và chú thích kiểu
from pathlib import Path
from typing import Any

# Thành phần Matplotlib cho chú giải tùy chỉnh, khung vẽ và định dạng trục số
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# Siêu dữ liệu mô hình, nhãn 7 cảm xúc và bản đồ dịch tiếng Việt từ module Classical ML
from src.models.classical_ml import (
    CORE_POLARITY_MODEL_KEYS,
    EMOTION_LABELS,
    EMOTION_VI_MAP,
    POLARITY_MODEL_META,
)

# Cấu hình font chữ để dấu tiếng Việt và dấu trừ hiển thị đúng trên Windows
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

# Bảng màu cố định cho 7 nhãn cảm xúc (khớp với báo cáo HTML)
EMOTION_COLOR_MAP: dict[str, str] = {
    "Enjoyment": "#22c55e",  # xanh lá
    "Other": "#94a3b8",      # xám xanh
    "Surprise": "#f59e0b",   # vàng hổ phách
    "Sadness": "#3b82f6",    # xanh dương
    "Fear": "#8b5cf6",       # tím
    "Disgust": "#ea580c",    # cam đậm
    "Anger": "#ef4444",      # đỏ
}

# Tên nhãn hiển thị cho từng tầng mô hình trên biểu đồ so sánh và tốc độ
TIER_CLASSICAL_ML = "Classical ML"
TIER_LEXICON = "Từ điển & Luật"
TIER_DEEP_LEARNING = "Deep Learning"
TIER_SYSTEM_MAIN = "Hệ thống chính"
TIER_AI_REFERENCE = "AI Đối chiếu"

# Ánh xạ màu sắc theo tầng kiến trúc để người đọc nhận diện nhanh trên legend
_TIER_COLORS: dict[str, str] = {
    TIER_CLASSICAL_ML: "#3b82f6",
    TIER_LEXICON: "#64748b",
    TIER_DEEP_LEARNING: "#ec4899",
    TIER_SYSTEM_MAIN: "#16a34a",
    TIER_AI_REFERENCE: "#f59e0b",
}

# Thứ tự cố định của các tầng trong legend
_TIER_ORDER: tuple[str, ...] = (
    TIER_CLASSICAL_ML,
    TIER_LEXICON,
    TIER_DEEP_LEARNING,
    TIER_SYSTEM_MAIN,
    TIER_AI_REFERENCE,
)


def _is_reference_ai_row(r: dict[str, Any]) -> bool:
    """Kiểm tra dòng dữ liệu mô hình có phải AI đối chiếu (ví dụ Gemma 4) hay không.

    Args:
        r: Bản ghi thống kê của một mô hình trong `model_comparison.polarity_models`.

    Returns:
        `True` nếu dòng này thuộc tầng tham chiếu AI đối chiếu.
    """
    # Nhận diện qua nhãn tier, model_key cố định hoặc tên hiển thị chứa "Gemma 4"
    return (
        r.get("tier") == "reference"
        or r.get("model_key") in {"gemma4", "gemma4_emo"}
        or "Gemma 4" in str(r.get("model", ""))
    )


def _shorten_ai_label(raw: str) -> str:
    """Loại bỏ các hậu tố nguồn chạy/nhiệm vụ khỏi tên mô hình AI đối chiếu.

    Args:
        raw: Chuỗi tên gốc của mô hình AI đối chiếu.

    Returns:
        Tên rút gọn, hoặc `"AI Đối chiếu"` nếu chuỗi sau khi cắt bị rỗng.
    """
    # Chuẩn hóa đầu vào rỗng/None và xóa khoảng trắng thừa hai đầu
    label = str(raw or "").strip()
    # Cắt lần lượt các hậu tố mô tả backend hoặc tác vụ để trục biểu đồ không quá dài
    for suffix in (
        " (Thẩm định ngữ cảnh)",
        " (Emotion)",
        " (Google API)",
        " (Ollama)",
        " (Local)",
    ):
        label = label.replace(suffix, "")
    # Trả về tên đã rút gọn hoặc nhãn mặc định khi không còn nội dung
    return label.strip() or "AI Đối chiếu"


def _get_ai_ref_label(report: dict[str, Any], ref_row: dict[str, Any] | None = None) -> str:
    """Lấy nhãn ngắn của mô hình AI đối chiếu từ báo cáo hoặc dòng tham chiếu.

    Args:
        report: Dict báo cáo tổng hợp đầu vào.
        ref_row: Bản ghi AI đối chiếu đã lọc sẵn (nếu có).

    Returns:
        Tên rút gọn của mô hình đối chiếu; mặc định `"Gemma 4 E2B"`.
    """
    # Ưu tiên lấy tên hiển thị từ trạng thái kiểm định AI hoặc cấu hình AI
    audit_status = report.get("ai_audit_status") or {}
    ai_cfg = report.get("ai_config") or {}
    label = str(
        audit_status.get("display_name")
        or ai_cfg.get("audit_display_name")
        or ""
    ).strip()
    # Nếu cấu hình đã có tên hiển thị thì rút gọn và trả về ngay
    if label:
        return _shorten_ai_label(label)
    # Fallback sang trường `model` của bản ghi đối chiếu nếu báo cáo thiếu metadata
    if ref_row:
        raw = str(ref_row.get("model", "")).strip()
        if raw:
            return _shorten_ai_label(raw)
    # Trường hợp không có thông tin nào thì dùng tên mặc định của dự án
    return "Gemma 4 E2B"


def _classify_visual_tier(row: dict[str, Any]) -> str:
    """Phân loại một dòng mô hình vào tầng hiển thị màu trên biểu đồ.

    Args:
        row: Bản ghi thống kê của một mô hình.

    Returns:
        Một trong các hằng `TIER_*`.
    """
    # Đọc trước các trường định danh để kiểm tra theo thứ tự ưu tiên từ cao xuống thấp
    model_key = str(row.get("model_key") or "")
    tier = str(row.get("tier") or "")
    fam = str(row.get("family") or "")
    # Tầng đối chiếu AI được ưu tiên nhận diện đầu tiên
    if tier == "reference" or _is_reference_ai_row(row):
        return TIER_AI_REFERENCE
    # Tiếp theo là hệ thống chính (hybrid hoặc kết hợp chính)
    if tier == "system" or model_key == "system_main" or "Hybrid" in fam:
        return TIER_SYSTEM_MAIN
    # Nhóm từ điển cảm xúc và luật viết tay
    if model_key == "lexicon" or fam == "Rule-based NLP":
        return TIER_LEXICON
    # Nhóm mạng nơ-ron sâu / transformer
    if model_key in {"phobert", "visobert", "roberta"} or fam == "Deep Learning":
        return TIER_DEEP_LEARNING
    # Các mô hình còn lại xếp vào Classical ML
    return TIER_CLASSICAL_ML


def _short_model_label(
    row: dict[str, Any],
    total_valid: int = 0,
    ai_ref_label: str | None = None,
) -> str:
    """Tạo nhãn ngắn cho trục Y biểu đồ, kèm cỡ mẫu `n=...` nếu chỉ chạy một phần.

    Args:
        row: Bản ghi thống kê của mô hình.
        total_valid: Tổng số bình luận hợp lệ của báo cáo.
        ai_ref_label: Nhãn rút gọn của AI đối chiếu (nếu đã lấy trước).

    Returns:
        Nhãn ngắn gọn để hiển thị trên trục Y.
    """
    model_key = str(row.get("model_key") or "")
    # Ánh xạ tên ngắn đặc thù cho AI đối chiếu, hệ thống chính, meta-ensemble, DL và lexicon
    if _is_reference_ai_row(row):
        name = ai_ref_label or _shorten_ai_label(str(row.get("model", "")))
    elif model_key == "system_main":
        raw = str(row.get("model", ""))
        if "Hybrid" in raw:
            name = "Hybrid Ensemble (Chính)"
        elif "Lexicon" in raw:
            name = "ML + Lexicon (Chính)"
        else:
            name = raw.replace(" (Hệ thống chính)", " (Chính)").strip() or "Hệ thống chính"
    elif model_key == "ml_ensemble":
        name = "ML Meta-Ensemble"
    elif model_key == "visobert":
        name = "ViSoBERT (VI)"
    elif model_key == "phobert":
        name = "PhoBERT (VI)"
    elif model_key == "roberta":
        name = "Twitter-RoBERTa (EN)"
    elif model_key == "lexicon":
        name = "Bilingual Lexicon + Rules"
    else:
        # Với mô hình Classical ML, lấy short_name trong metadata và lược bớt tiền tố đặc trưng
        meta = POLARITY_MODEL_META.get(model_key, {})
        name = str(meta.get("short_name") or row.get("model", "") or model_key)
        name = (
            name.replace(" (Hệ thống chính)", " (Chính)")
            .replace("TF-IDF + ", "")
            .replace("SVD+Social + ", "")
            .replace("SVD + ", "")
            .replace(" (NB-Weighted SVM)", "")
            .replace("HistGradientBoosting", "HistGB")
            .strip()
        )

    # Ghi chú cỡ mẫu khi mô hình chỉ đánh giá trên tập con (ví dụ model đơn ngôn ngữ VI/EN)
    row_total = int(row.get("total_comments", 0) or 0)
    if total_valid > 0 and 0 < row_total < total_valid:
        # Ghép `n=...` vào trong ngoặc ngôn ngữ để nhãn gọn hơn
        if name.endswith(" (VI)") or name.endswith(" (EN)"):
            name = f"{name[:-1]}, n={row_total})"
        else:
            name = f"{name} (n={row_total})"
    return name


def _get_agreement_pct(row: dict[str, Any]) -> float | None:
    """Lấy tỷ lệ đồng thuận (%) so với AI đối chiếu, hỗ trợ tên khóa cũ.

    Args:
        row: Bản ghi thống kê của mô hình.

    Returns:
        Giá trị phần trăm dạng `float` hoặc `None` nếu chưa có kiểm định.
    """
    # Ưu tiên khóa mới `agreement_vs_ai_pct`, fallback về khóa cũ `agreement_vs_gemma_pct`
    val = row.get("agreement_vs_ai_pct")
    if val is None:
        val = row.get("agreement_vs_gemma_pct")
    return float(val) if val is not None else None


def _get_macro_f1(row: dict[str, Any]) -> float | None:
    """Lấy điểm Macro-F1 so với AI đối chiếu, hỗ trợ tên khóa cũ.

    Args:
        row: Bản ghi thống kê của mô hình.

    Returns:
        Điểm Macro-F1 dạng `float` hoặc `None` nếu chưa có kiểm định.
    """
    # Ưu tiên khóa mới `macro_f1_vs_ai`, fallback về khóa cũ `macro_f1_vs_gemma`
    val = row.get("macro_f1_vs_ai")
    if val is None:
        val = row.get("macro_f1_vs_gemma")
    return float(val) if val is not None else None


def _model_sort_key(row: dict[str, Any], idx: int) -> tuple[int, int, int]:
    """Sinh khóa sắp xếp ổn định cho các dòng mô hình theo tầng kiến trúc.

    Args:
        row: Bản ghi thống kê của mô hình.
        idx: Chỉ số gốc để giữ thứ tự ban đầu khi cùng nhóm.

    Returns:
        Bộ 3 `(nhóm_chính, nhóm_phụ, chỉ_số_gốc)`.
    """
    tier = str(row.get("tier") or "")
    key = str(row.get("model_key") or "")
    fam = str(row.get("family") or "")
    # Đưa AI đối chiếu xuống cuối cùng, phía trên là hệ thống chính và meta-ensemble
    if tier == "reference" or _is_reference_ai_row(row):
        return (3, 0, idx)
    if tier == "system" or key == "system_main" or "Hybrid" in fam:
        return (2, 0, idx)
    if tier == "ensemble" or key == "ml_ensemble" or fam == "Classical ML Ensemble":
        return (1, 0, idx)
    # Các mô hình cơ sở đứng đầu, xếp theo Classical ML -> Từ điển & Luật -> Deep Learning
    visual_tier = _classify_visual_tier(row)
    sub_order = {
        TIER_CLASSICAL_ML: 0,
        TIER_LEXICON: 1,
        TIER_DEEP_LEARNING: 2,
    }.get(visual_tier, 3)
    return (0, sub_order, idx)


def _sort_model_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int | None]:
    """Sắp xếp danh sách mô hình và tìm vị trí vạch ngăn giữa mô hình đơn và tổng hợp.

    Args:
        rows: Danh sách bản ghi mô hình chưa sắp xếp.

    Returns:
        Tuple `(danh_sách_đã_sắp_xếp, chỉ_số_bắt_đầu_nhóm_tổng_hợp)`.
    """
    # Sắp xếp kèm chỉ số gốc để bảo toàn thứ tự ổn định trong từng nhóm
    indexed = sorted(enumerate(rows), key=lambda pair: _model_sort_key(pair[1], pair[0]))
    sorted_rows = [r for _, r in indexed]
    # Tìm dòng đầu tiên thuộc nhóm ensemble, hệ thống chính hoặc AI đối chiếu để kẻ vạch ngang
    split_idx: int | None = None
    for idx, r in enumerate(sorted_rows):
        tier = str(r.get("tier") or "")
        key = str(r.get("model_key") or "")
        fam = str(r.get("family") or "")
        if (
            tier in {"ensemble", "system", "reference"}
            or key in {"ml_ensemble", "system_main", "gemma4", "gemma4_emo"}
            or "Ensemble" in fam
            or "Hybrid" in fam
            or _is_reference_ai_row(r)
        ):
            split_idx = idx
            break
    return sorted_rows, split_idx


def _dominant_language(summary: dict[str, Any], benchmark: dict[str, Any]) -> str:
    """Chọn ngôn ngữ hiển thị benchmark ưu tiên theo số bình luận nhiều hơn.

    Args:
        summary: Dict `sentiment_summary` chứa `language_counts`.
        benchmark: Dict `classical_ml_benchmark` theo mã ngôn ngữ.

    Returns:
        Mã ngôn ngữ (`"vi"` hoặc `"en"`).
    """
    lang_counts = summary.get("language_counts") or {}
    vi_cnt = int(lang_counts.get("vi", 0) or 0)
    en_cnt = int(lang_counts.get("en", 0) or 0)
    # Ưu tiên tiếng Việt nếu bằng nhau để phù hợp bối cảnh dữ liệu chính
    preferred = "vi" if vi_cnt >= en_cnt else "en"
    if preferred in benchmark:
        return preferred
    # Nếu thiếu benchmark cho ngôn ngữ ưu tiên thì lấy ngôn ngữ còn lại hiện có
    for cand in ("vi", "en"):
        if cand in benchmark:
            return cand
    return preferred


def _build_suptitle(report: dict[str, Any], title_prefix: str = "") -> str:
    """Tạo tiêu đề chính hai dòng cho figure gồm chủ đề, chế độ chạy và cỡ mẫu.

    Args:
        report: Dict báo cáo tổng hợp.
        title_prefix: Tiền tố đặt trước tiêu đề tùy loại dashboard.

    Returns:
        Chuỗi tiêu đề dùng cho `fig.suptitle`.
    """
    summary = report.get("sentiment_summary") or {}
    media_info = report.get("media_analysis") or {}
    topic = media_info.get("chu_de_chinh")
    noise_info = report.get("noise_filter_summary") or {}
    lang_counts = summary.get("language_counts") or {}
    # Ghép thống kê số lượng theo ngôn ngữ và chế độ động cơ chạy pipeline
    lang_str = f"VI: {lang_counts.get('vi', 0)} | EN: {lang_counts.get('en', 0)}"
    engine = "Classical ML" if summary.get("engine_mode") == "classical" else "Hybrid ML + DL"
    subtitle = (
        f"Chế độ: {engine} | Hợp lệ: {noise_info.get('valid_comments', summary.get('total_valid_comments', 0))} "
        f"({lang_str}) | Đã lọc nhiễu: {noise_info.get('filtered_noise_count', 0)}"
    )
    # Nếu có chủ đề chính của video thì đưa vào dòng đầu; nếu không dùng tiêu đề mặc định
    if topic:
        head = f"{title_prefix}Chủ đề: {topic}" if title_prefix else f"Chủ đề: {topic}"
        return f"{head}\n({subtitle})"
    head = title_prefix.rstrip(" —-") if title_prefix else "Dashboard Phân tích Cảm xúc"
    return f"{head}\n({subtitle})"


def _draw_polarity_panel(ax: plt.Axes, report: dict[str, Any]) -> None:
    """Vẽ panel phân bố sắc thái POS/NEU/NEG, đối chiếu với AI tham chiếu nếu có.

    Args:
        ax: Đối tượng trục Matplotlib cần vẽ.
        report: Dict báo cáo tổng hợp.
    """
    # Rút trích số lượng sắc thái hệ thống và chặn mẫu số tối thiểu là 1 để tránh chia 0
    summary = report.get("sentiment_summary") or {}
    pol_counts = summary.get("polarity_counts") or {}
    total_valid = max(1, int(summary.get("total_valid_comments", 0) or sum(pol_counts.values()) or 1))
    pol_labels = ["Tích cực (POS)", "Trung tính (NEU)", "Tiêu cực (NEG)"]
    sys_vals = [int(pol_counts.get("POS", 0)), int(pol_counts.get("NEU", 0)), int(pol_counts.get("NEG", 0))]

    # Tìm dòng AI đối chiếu trong bảng so sánh mô hình (nếu pipeline có chạy kiểm định)
    comp = report.get("model_comparison") or {}
    pol_models = comp.get("polarity_models") or []
    gemma_row = next((r for r in pol_models if _is_reference_ai_row(r)), None)
    ai_ref_label = _get_ai_ref_label(report, gemma_row)

    x_idx = [0, 1, 2]
    if gemma_row:
        # Chế độ cột đôi: đặt cột hệ thống và AI đối chiếu cạnh nhau
        g_vals = [int(gemma_row["pos_count"]), int(gemma_row["neu_count"]), int(gemma_row["neg_count"])]
        gemma_total = int(gemma_row.get("total_comments", 0) or sum(g_vals))
        w = 0.36
        if 0 < gemma_total < total_valid:
            # Khi AI chỉ chấm một tập con, quy đổi sang phần trăm để so sánh công bằng
            sys_pcts = [v * 100.0 / total_valid for v in sys_vals]
            g_pcts = [v * 100.0 / gemma_total for v in g_vals]
            b1 = ax.bar([x - w / 2 for x in x_idx], sys_pcts, width=w, label="Hệ thống", color="#3b82f6")
            b2 = ax.bar([x + w / 2 for x in x_idx], g_pcts, width=w, label=ai_ref_label, color="#f59e0b")
            max_p = max(sys_pcts + g_pcts + [1.0])
            # Ghi cả phần trăm lẫn số đếm tuyệt đối trên đầu mỗi cột
            for bar, pct, cnt in zip(list(b1) + list(b2), sys_pcts + g_pcts, sys_vals + g_vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    pct + max_p * 0.02,
                    f"{pct:.1f}%\n({cnt})",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                )
            # Nới trần trục Y khoảng 24% để nhãn 2 dòng không chạm tiêu đề
            ax.set_ylim(0, max_p * 1.24 + 4)
            ax.set_ylabel("Tỷ lệ (%)")
            ax.set_title(
                f"Sắc thái Polarity (%): Hệ thống (n={total_valid}) vs {ai_ref_label} (n={gemma_total})",
                pad=28,
            )
        else:
            # Khi cùng cỡ mẫu, vẽ trực tiếp số bình luận
            b1 = ax.bar([x - w / 2 for x in x_idx], sys_vals, width=w, label="Hệ thống", color="#3b82f6")
            b2 = ax.bar([x + w / 2 for x in x_idx], g_vals, width=w, label=ai_ref_label, color="#f59e0b")
            max_v = max(sys_vals + g_vals + [1])
            for bar in list(b1) + list(b2):
                h_v = int(bar.get_height())
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h_v + max_v * 0.02,
                    f"{h_v}",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
            ax.set_ylim(0, max_v * 1.2 + 2)
            ax.set_ylabel("Số bình luận")
            ax.set_title(f"Sắc thái Polarity: Hệ thống vs {ai_ref_label}", pad=28)
        # Đặt legend phía trên khung vẽ (ngoài vùng cột) để tránh che số liệu
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            frameon=False,
            fontsize=8.5,
        )
    else:
        # Không có AI đối chiếu: chỉ vẽ 3 cột đơn của hệ thống
        colors = ["#22c55e", "#94a3b8", "#ef4444"]
        bars = ax.bar(x_idx, sys_vals, color=colors)
        max_v = max(sys_vals + [1])
        for bar in bars:
            h_v = int(bar.get_height())
            pct = h_v * 100.0 / total_valid
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h_v + max_v * 0.02,
                f"{h_v}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.set_ylim(0, max_v * 1.24 + 2)
        ax.set_ylabel("Số bình luận")
        ax.set_title(f"Phân bố Sắc thái ({summary.get('overall_tendency', '')})")

    # Gán nhãn trục X và lưới ngang mờ
    ax.set_xticks(x_idx)
    ax.set_xticklabels(pol_labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def _draw_emotion_panel(ax: plt.Axes, summary: dict[str, Any]) -> None:
    """Vẽ biểu đồ cột ngang phân bố 7 cung bậc cảm xúc giảm dần.

    Args:
        ax: Đối tượng trục Matplotlib cần vẽ.
        summary: Dict `sentiment_summary` chứa `emotion_counts`.
    """
    emo_counts = summary.get("emotion_counts") or {}
    total_valid = max(1, int(summary.get("total_valid_comments", 0) or sum(emo_counts.values()) or 1))
    # Ghép mã nhãn gốc, tên tiếng Việt và số lượng cho cả 7 cảm xúc chuẩn
    emo_items = [
        (e, EMOTION_VI_MAP.get(e, e), int(emo_counts.get(e, 0)))
        for e in EMOTION_LABELS
    ]
    # Sắp xếp giảm dần để cảm xúc chiếm ưu thế nằm trên cùng
    emo_items.sort(key=lambda x: x[2], reverse=True)
    emo_names = [vi for _, vi, _ in emo_items]
    emo_vals = [cnt for _, _, cnt in emo_items]
    emo_colors = [EMOTION_COLOR_MAP.get(key, "#94a3b8") for key, _, _ in emo_items]
    bars_e = ax.barh(emo_names, emo_vals, color=emo_colors)
    # Đảo trục Y để phần tử lớn nhất ở hàng trên cùng
    ax.invert_yaxis()
    ax.set_xlabel("Số bình luận")
    ax.set_title("Phân bố 7 cung bậc cảm xúc")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    # Nới giới hạn trục X thêm 30% cho nhãn số + phần trăm bên phải thanh
    max_e = max(emo_vals, default=1) or 1
    ax.set_xlim(0, max_e * 1.30 + 2)
    for bar, val in zip(bars_e, emo_vals):
        pct = val * 100.0 / total_valid
        label = f"{val} ({pct:.1f}%)" if val > 0 else "0"
        ax.text(
            bar.get_width() + max_e * 0.02,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            fontsize=8.5,
        )


def _draw_context_panel(ax: plt.Axes, summary: dict[str, Any]) -> None:
    """Vẽ panel bám sát nội dung video theo sắc thái, hoặc fallback sang phân bố ngôn ngữ.

    Args:
        ax: Đối tượng trục Matplotlib cần vẽ.
        summary: Dict `sentiment_summary`.
    """
    pol_counts = summary.get("polarity_counts") or {}
    on_topic_info = summary.get("on_topic_summary")
    if on_topic_info:
        # Tính số lượng bình luận bám sát và phần còn lại (ngoài lề) theo từng sắc thái
        on_pol = on_topic_info.get("on_topic_polarity_counts") or {}
        on_vals = [int(on_pol.get("POS", 0)), int(on_pol.get("NEU", 0)), int(on_pol.get("NEG", 0))]
        off_vals = [
            max(0, int(pol_counts.get("POS", 0)) - on_vals[0]),
            max(0, int(pol_counts.get("NEU", 0)) - on_vals[1]),
            max(0, int(pol_counts.get("NEG", 0)) - on_vals[2]),
        ]
        ctx_x = [0, 1, 2]
        w_ctx = 0.36
        # Vẽ cột đôi bám sát video (xanh đậm) vs ngoài lề (xám nhạt)
        b_on = ax.bar(
            [x - w_ctx / 2 for x in ctx_x],
            on_vals,
            width=w_ctx,
            label=f"Bám sát video ({on_topic_info.get('on_topic_count', 0)})",
            color="#2563eb",
        )
        b_off = ax.bar(
            [x + w_ctx / 2 for x in ctx_x],
            off_vals,
            width=w_ctx,
            label=f"Ngoài lề ({on_topic_info.get('off_topic_count', 0)})",
            color="#cbd5e1",
        )
        # Ghi số đếm trực tiếp trên đầu mỗi cột
        max_v = max(on_vals + off_vals + [1])
        for bar in list(b_on) + list(b_off):
            h_v = int(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h_v + max_v * 0.02,
                str(h_v),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.set_ylim(0, max_v * 1.24 + 2)
        ax.set_xticks(ctx_x)
        ax.set_xticklabels(["Tích cực (POS)", "Trung tính (NEU)", "Tiêu cực (NEG)"])
        ax.set_ylabel("Số bình luận")
        ax.set_title(
            f"Bám sát nội dung video: {on_topic_info.get('on_topic_pct', 0)}% "
            f"({on_topic_info.get('on_topic_count', 0)}/{summary.get('total_valid_comments', 0)})",
            pad=26,
        )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            fontsize=8.5,
            frameon=False,
        )
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    else:
        # Chế độ fallback khi chưa phân tích media/ngữ cảnh: thống kê VI vs EN
        lang_map = summary.get("language_counts") or {}
        lang_labels = ["Tiếng Việt (vi)", "Tiếng Anh (en)"]
        lang_vals = [int(lang_map.get("vi", 0)), int(lang_map.get("en", 0))]
        max_l = max(lang_vals + [1])
        bars_l = ax.bar(lang_labels, lang_vals, color=["#14b8a6", "#3b82f6"])
        for bar in bars_l:
            h_v = int(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h_v + max_l * 0.02,
                str(h_v),
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_ylim(0, max_l * 1.22 + 2)
        ax.set_ylabel("Số bình luận")
        ax.set_title(
            f"Phân bố ngôn ngữ (Cực tính TB: {summary.get('avg_polarity_score', 0)} | "
            f"Tự tin TB: {summary.get('avg_confidence', 0)})"
        )
        ax.grid(axis="y", linestyle="--", alpha=0.35)


def _draw_keywords_panel(ax: plt.Axes, report: dict[str, Any]) -> None:
    """Vẽ biểu đồ từ khóa TF-IDF phân cực hai phía (tích cực/tiêu cực) hoặc top chung.

    Args:
        ax: Đối tượng trục Matplotlib cần vẽ.
        report: Dict báo cáo tổng hợp chứa `keywords_tfidf`.
    """
    kw_data = report.get("keywords_tfidf") or {}
    # Giới hạn tối đa 6 từ khóa mỗi cực hoặc 10 từ khóa chung để nhãn dễ đọc
    pos_kw = list(kw_data.get("positive") or [])[:6]
    neg_kw = list(kw_data.get("negative") or [])[:6]
    overall_kw = list(kw_data.get("overall") or [])[:10]

    if pos_kw or neg_kw:
        # Biểu đồ phân kỳ: từ khóa tích cực hướng phải (+), tiêu cực hướng trái (-)
        labels: list[str] = []
        vals: list[float] = []
        colors: list[str] = []
        for item in pos_kw:
            labels.append(f"+ {item['keyword']}")
            vals.append(float(item.get("tfidf_score", 0.0)))
            colors.append("#22c55e")
        for item in neg_kw:
            labels.append(f"- {item['keyword']}")
            vals.append(-float(item.get("tfidf_score", 0.0)))
            colors.append("#ef4444")

        y_pos = list(range(len(labels)))
        bars = ax.barh(y_pos, vals, color=colors)
        # Kẻ đường mốc 0 tách hai cực
        ax.axvline(0, color="#64748b", linewidth=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        # Giữ trục X đối xứng quanh 0 và định dạng nhãn trục bằng trị tuyệt đối
        max_abs = max((abs(v) for v in vals), default=0.05) or 0.05
        ax.set_xlim(-max_abs * 1.32, max_abs * 1.32)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{abs(x):.2f}"))
        # Ghi điểm TF-IDF dương (đã lấy abs) lệch ra ngoài đầu thanh tương ứng
        for bar, v in zip(bars, vals):
            offset = max_abs * 0.03
            ha = "left" if v >= 0 else "right"
            x_txt = v + offset if v >= 0 else v - offset
            ax.text(x_txt, bar.get_y() + bar.get_height() / 2, f"{abs(v):.3f}", va="center", ha=ha, fontsize=8)
        ax.set_xlabel("Điểm TF-IDF (Trái: Tiêu cực | Phải: Tích cực)")
        ax.set_title("Từ khóa nổi bật theo sắc thái (TF-IDF)")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
    elif overall_kw:
        # Không tách được từ khóa theo sắc thái: vẽ danh sách top từ khóa chung
        labels = [str(item["keyword"]) for item in overall_kw]
        vals = [float(item.get("tfidf_score", 0.0)) for item in overall_kw]
        bars = ax.barh(labels, vals, color="#3b82f6")
        ax.invert_yaxis()
        max_v = max(vals, default=0.05) or 0.05
        ax.set_xlim(0, max_v * 1.25)
        for bar, v in zip(bars, vals):
            ax.text(v + max_v * 0.02, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
        ax.set_xlabel("Điểm TF-IDF")
        ax.set_title("Top từ khóa nổi bật (TF-IDF)")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
    else:
        # Không có dữ liệu TF-IDF: hiển thị thông báo trống và ẩn khung trục
        ax.text(0.5, 0.5, "Chưa đủ từ khóa TF-IDF", ha="center", va="center", fontsize=10, color="#64748b")
        ax.set_axis_off()


def _tier_legend_handles(rows: list[dict[str, Any]], extra_handles: list[Any] | None = None) -> list[Any]:
    """Tạo danh sách handle cho legend chỉ gồm các tầng mô hình thực sự xuất hiện.

    Args:
        rows: Danh sách bản ghi mô hình đang được vẽ trên panel.
        extra_handles: Các ký hiệu chú giải bổ sung (ví dụ dấu kim cương Macro-F1).

    Returns:
        Danh sách đối tượng `Patch`/`Line2D` theo thứ tự `_TIER_ORDER`.
    """
    # Thu thập tập tầng có mặt để tránh hiện mục legend rỗng
    present_tiers = {_classify_visual_tier(r) for r in rows}
    handles: list[Any] = [
        Patch(facecolor=_TIER_COLORS[t], label=t)
        for t in _TIER_ORDER
        if t in present_tiers
    ]
    # Nối thêm ký hiệu bổ sung (nếu có) vào cuối legend
    if extra_handles:
        handles.extend(extra_handles)
    return handles


def _draw_model_comparison_panel(ax: plt.Axes, report: dict[str, Any]) -> None:
    """Vẽ panel so sánh các mô hình polarity theo độ đồng thuận/Macro-F1 hoặc tỷ lệ POS/NEU/NEG.

    Args:
        ax: Đối tượng trục Matplotlib cần vẽ.
        report: Dict báo cáo tổng hợp chứa `model_comparison.polarity_models`.
    """
    summary = report.get("sentiment_summary") or {}
    total_valid = int(summary.get("total_valid_comments", 0) or 0)
    comp = report.get("model_comparison") or {}
    pol_models = comp.get("polarity_models") or []
    # Tách riêng dòng AI đối chiếu để làm mốc so sánh, không vẽ chung thành cột đánh giá
    ref_row = next((r for r in pol_models if _is_reference_ai_row(r)), None)
    ai_ref_label = _get_ai_ref_label(report, ref_row)
    non_ref_models = [r for r in pol_models if not _is_reference_ai_row(r)]

    # Nếu không có mô hình nào để so sánh thì hiển thị thông báo trống
    if not non_ref_models:
        ax.text(0.5, 0.5, "Không có dữ liệu so sánh mô hình", ha="center", va="center", fontsize=10, color="#64748b")
        ax.set_axis_off()
        return

    # Sắp xếp mô hình theo tầng và lấy nhãn rút gọn kèm cỡ mẫu nếu cần
    sorted_models, split_idx = _sort_model_rows(non_ref_models)
    m_names = [_short_model_label(r, total_valid=total_valid, ai_ref_label=ai_ref_label) for r in sorted_models]
    y_pos = list(range(len(m_names)))
    # Xác định chế độ vẽ: có điểm kiểm định AI vs chỉ có phân bố nhãn dự đoán
    has_audit_scores = any(_get_agreement_pct(r) is not None for r in sorted_models)
    has_dl_models = any(_classify_visual_tier(r) == TIER_DEEP_LEARNING for r in sorted_models)

    if has_audit_scores:
        # Chế độ kiểm định: thanh ngang thể hiện % đồng thuận, dấu kim cương thể hiện Macro-F1 (%)
        agrees = [_get_agreement_pct(r) or 0.0 for r in sorted_models]
        f1_vals = [_get_macro_f1(r) for r in sorted_models]
        f1_pcts = [(v * 100.0 if v is not None else None) for v in f1_vals]
        bar_colors = [_TIER_COLORS[_classify_visual_tier(r)] for r in sorted_models]

        bars = ax.barh(y_pos, agrees, height=0.64, color=bar_colors, alpha=0.92)
        f1_x = [p for p in f1_pcts if p is not None]
        f1_y = [y for y, p in zip(y_pos, f1_pcts) if p is not None]
        has_f1 = bool(f1_x)
        # Chỉ vẽ scatter Macro-F1 cho các mô hình có chỉ số khác None
        if has_f1:
            ax.scatter(
                f1_x,
                f1_y,
                marker="D",
                s=28,
                color="#0f172a",
                zorder=4,
                label="Macro-F1 (%)",
            )

        # Đặt nhãn % đồng thuận bên phải vị trí xa hơn giữa thanh và điểm Macro-F1 để không chồng chữ
        for y, ag, f1_p in zip(y_pos, agrees, f1_pcts):
            anchor_x = max(ag, f1_p if f1_p is not None else ag)
            ax.text(
                anchor_x + 1.5,
                y,
                f"{ag:.1f}%",
                va="center",
                ha="left",
                fontsize=8.0,
                color="#0f172a",
            )

        # Nới trần trục X tới 114 để nhãn 100.0% không tràn khung
        ax.set_xlim(0, 114)
        ax.set_xlabel(f"Độ đồng thuận (%) & Macro-F1 (◆) so với {ai_ref_label}")
        ax.set_title(
            f"So sánh mô hình vs {ai_ref_label}"
            if has_dl_models
            else f"So sánh Classical ML vs {ai_ref_label}",
            pad=30,
        )
        # Gắn thêm ký hiệu kim cương vào legend nếu panel có vẽ Macro-F1
        extra = (
            [Line2D([0], [0], marker="D", color="w", markerfacecolor="#0f172a", markersize=5.5, label="Macro-F1 (%)")]
            if has_f1
            else []
        )
        handles = _tier_legend_handles(sorted_models, extra_handles=extra)
        ax.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=min(5, max(1, len(handles))),
            frameon=False,
            fontsize=7.8,
            columnspacing=1.0,
            handletextpad=0.4,
        )
    else:
        # Chế độ chưa có AI đối chiếu: vẽ thanh chồng ngang 100% theo POS/NEU/NEG
        pos_p = [float(r["pos_pct"]) for r in sorted_models]
        neu_p = [float(r["neu_pct"]) for r in sorted_models]
        neg_p = [float(r["neg_pct"]) for r in sorted_models]
        ax.barh(y_pos, pos_p, height=0.66, label="POS %", color="#22c55e")
        ax.barh(y_pos, neu_p, height=0.66, left=pos_p, label="NEU %", color="#94a3b8")
        left_neg = [a + b for a, b in zip(pos_p, neu_p)]
        ax.barh(y_pos, neg_p, height=0.66, left=left_neg, label="NEG %", color="#ef4444")
        # Chỉ in số % bên trong đoạn thanh đủ rộng (>= 14%) để chữ không tràn viền
        for y, p_val, u_val, n_val in zip(y_pos, pos_p, neu_p, neg_p):
            if p_val >= 14.0:
                ax.text(p_val / 2.0, y, f"{p_val:.0f}%", va="center", ha="center", fontsize=7.5, color="#ffffff")
            if u_val >= 14.0:
                ax.text(p_val + u_val / 2.0, y, f"{u_val:.0f}%", va="center", ha="center", fontsize=7.5, color="#0f172a")
            if n_val >= 14.0:
                ax.text(p_val + u_val + n_val / 2.0, y, f"{n_val:.0f}%", va="center", ha="center", fontsize=7.5, color="#ffffff")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Phân bố dự đoán (%)")
        ax.set_title(
            "Phân bố dự đoán các tầng mô hình (ML, Luật & DL)"
            if has_dl_models
            else "Phân bố dự đoán Classical ML & Từ điển",
            pad=28,
        )
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=8.5)

    # Kẻ vạch đứt ngang ngăn cách nhóm mô hình đơn và nhóm ensemble/hệ thống chính
    if split_idx is not None and split_idx > 0:
        ax.axhline(split_idx - 0.5, color="#0f172a", linestyle="--", linewidth=1.1, alpha=0.75)

    # Gán nhãn trục Y và in đậm riêng dòng hệ thống chính
    ax.set_yticks(y_pos)
    ax.set_yticklabels(m_names, fontsize=8.2)
    for tick, row in zip(ax.get_yticklabels(), sorted_models):
        if row.get("model_key") == "system_main" or row.get("tier") == "system":
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.25)


def _format_duration_ms(ms_val: float) -> str:
    """Định dạng thời gian thực thi từ mili-giây sang chuỗi ngắn `ms` hoặc `s`.

    Args:
        ms_val: Thời gian tính bằng mili-giây.

    Returns:
        Chuỗi đã làm tròn phù hợp với thang độ lớn.
    """
    # Xử lý riêng các giá trị rất nhỏ để tránh hiển thị `0.0 ms` gây hiểu lầm
    if ms_val <= 0.05:
        return "< 0.1 ms"
    if ms_val < 1.0:
        return f"{ms_val:.1f} ms"
    if ms_val < 100.0:
        return f"{ms_val:.1f} ms"
    if ms_val < 1000.0:
        return f"{ms_val:.0f} ms"
    # Từ 1 giây trở lên chuyển sang đơn vị giây
    sec = ms_val / 1000.0
    if sec < 10.0:
        return f"{sec:.2f} s"
    return f"{sec:.1f} s"


def _format_log_tick_ms(val: float, _pos: int = 0) -> str:
    """Định dạng nhãn vạch chia trên trục log thời gian suy luận.

    Args:
        val: Giá trị vạch chia tính bằng mili-giây.
        _pos: Vị trí tick (tham số bắt buộc của `FuncFormatter`).

    Returns:
        Chuỗi đơn vị `ms` hoặc `s` ngắn gọn.
    """
    if val >= 1000.0:
        sec = val / 1000.0
        return f"{sec:.1f} s" if sec < 10.0 else f"{sec:.0f} s"
    if val >= 1.0:
        return f"{val:.0f} ms"
    return f"{val:.1f} ms"


def _resolve_stage3_total_sec(report: dict[str, Any], summary: dict[str, Any]) -> float | None:
    """Tìm tổng thời gian GĐ 3 làm fallback cho dòng `system_main` nếu thiếu timing riêng.

    Args:
        report: Dict báo cáo tổng hợp chứa `pipeline_stages`.
        summary: Dict `sentiment_summary` chứa `model_timings_sec`.

    Returns:
        Thời gian tính bằng giây dạng `float`, hoặc `None` nếu không có.
    """
    # Ưu tiên số đo tổng hợp trực tiếp trong `model_timings_sec`
    timings = summary.get("model_timings_sec") or {}
    if timings.get("stage3_total_sec") is not None:
        return float(timings["stage3_total_sec"])
    # Fallback quét danh sách stage để lấy thời lượng của GĐ 3
    for stage in report.get("pipeline_stages") or []:
        if str(stage.get("id", "")).strip() == "GĐ 3" and stage.get("duration_sec") is not None:
            return float(stage["duration_sec"])
    return None


def _draw_speed_panel(ax: plt.Axes, report: dict[str, Any]) -> None:
    """Vẽ panel thời gian thực thi từng mô hình theo thang log (ms / s).

    Args:
        ax: Đối tượng trục Matplotlib cần vẽ.
        report: Dict báo cáo tổng hợp chứa `model_comparison` và thời gian pipeline.
    """
    summary = report.get("sentiment_summary") or {}
    total_valid = int(summary.get("total_valid_comments", 0) or 0)
    comp = report.get("model_comparison") or {}
    pol_models = comp.get("polarity_models") or []
    ref_row = next((r for r in pol_models if _is_reference_ai_row(r)), None)
    ai_ref_label = _get_ai_ref_label(report, ref_row)

    # Thu thập danh sách mô hình có thời gian chạy; dùng tổng GĐ 3 làm fallback cho system_main
    fallback_stage3_sec = _resolve_stage3_total_sec(report, summary)
    speed_rows: list[dict[str, Any]] = []
    for r in pol_models:
        t_val = r.get("inference_time_sec")
        if t_val is None and r.get("model_key") == "system_main" and fallback_stage3_sec is not None:
            t_val = fallback_stage3_sec
        if t_val is not None:
            row_copy = dict(r)
            row_copy["inference_time_sec"] = float(t_val)
            speed_rows.append(row_copy)

    # Nếu chưa ghi nhận thời gian suy luận thì hiển thị thông báo trống
    if not speed_rows:
        ax.text(0.5, 0.5, "Chưa có dữ liệu thời gian suy luận", ha="center", va="center", color="#64748b")
        ax.set_axis_off()
        return

    # Sắp xếp mô hình theo tầng và chuyển thời gian sang mili-giây; kẹp sàn 0.1 ms cho trục log
    sorted_rows, split_idx = _sort_model_rows(speed_rows)
    s_labels = [_short_model_label(r, total_valid=total_valid, ai_ref_label=ai_ref_label) for r in sorted_rows]
    raw_ms = [float(r["inference_time_sec"]) * 1000.0 for r in sorted_rows]
    plotted_ms = [max(v, 0.1) for v in raw_ms]
    s_colors = [_TIER_COLORS[_classify_visual_tier(r)] for r in sorted_rows]

    y_s = list(range(len(s_labels)))
    bars_s = ax.barh(y_s, plotted_ms, height=0.64, color=s_colors, alpha=0.92)
    # Dùng thang log để hiển thị cùng lúc cả model Classical ML (<1 ms) lẫn LLM/DL (nhiều giây)
    ax.set_xscale("log")
    max_ms = max(plotted_ms, default=10.0) or 10.0
    min_ms = min(plotted_ms, default=0.1)
    # Nới biên phải theo hệ số nhân (4.5x) do đặc thù khoảng cách trên thang log
    ax.set_xlim(min(0.05, min_ms * 0.5), max_ms * 4.5)
    ax.xaxis.set_major_formatter(FuncFormatter(_format_log_tick_ms))

    # In nhãn thời gian thực tế (`raw_ms`) lệch phải 1.18x để tránh đè đầu thanh
    for bar, r_ms, p_ms in zip(bars_s, raw_ms, plotted_ms):
        ax.text(
            p_ms * 1.18,
            bar.get_y() + bar.get_height() / 2,
            _format_duration_ms(r_ms),
            va="center",
            ha="left",
            fontsize=8.0,
            color="#0f172a",
        )

    # Kẻ vạch đứt ngang ngăn cách nhóm mô hình đơn và nhóm tổng hợp/đối chiếu
    if split_idx is not None and split_idx > 0:
        ax.axhline(split_idx - 0.5, color="#0f172a", linestyle="--", linewidth=1.1, alpha=0.75)

    # Gán nhãn trục Y và in đậm riêng dòng hệ thống chính
    ax.set_yticks(y_s)
    ax.set_yticklabels(s_labels, fontsize=8.2)
    for tick, row in zip(ax.get_yticklabels(), sorted_rows):
        if row.get("model_key") == "system_main" or row.get("tier") == "system":
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlabel("Thời gian thực thi (thang log: ms / s)")
    ax.set_title("Tốc độ thực thi từng mô hình (Log scale)", pad=28)
    handles = _tier_legend_handles(sorted_rows)
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=min(5, max(1, len(handles))),
        frameon=False,
        fontsize=7.6,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    ax.grid(axis="x", which="major", linestyle="--", alpha=0.35)


def _draw_benchmark_panel(ax: plt.Axes, summary: dict[str, Any]) -> None:
    """Vẽ panel điểm Macro-F1 offline trên tập test chuẩn cho Classical ML.

    Args:
        ax: Đối tượng trục Matplotlib cần vẽ.
        summary: Dict `sentiment_summary` chứa `classical_ml_benchmark`.
    """
    # Chọn benchmark theo ngôn ngữ chiếm đa số trong bình luận của video
    benchmark = summary.get("classical_ml_benchmark") or {}
    dom_lang = _dominant_language(summary, benchmark)
    lang_bench = benchmark.get(dom_lang) or {}
    pol_bench = lang_bench.get("polarity_models") or {}

    # Nếu chưa có số liệu benchmark offline thì hiển thị thông báo trống
    if not pol_bench:
        ax.text(0.5, 0.5, "Chưa có dữ liệu Benchmark", ha="center", va="center", color="#64748b")
        ax.set_axis_off()
        return

    # Kiểm tra cờ bật đầy đủ mô hình để phân biệt trực quan nhóm Core đang bật và nhóm mở rộng đang tắt
    is_full_models = bool(summary.get("full_models", False))
    core_keys = set(CORE_POLARITY_MODEL_KEYS)
    # Sắp xếp giảm dần theo Macro-F1 trên tập test chuẩn
    items_b = sorted(
        pol_bench.items(),
        key=lambda kv: float((kv[1] or {}).get("macro_f1") or 0.0),
        reverse=True,
    )
    b_labels: list[str] = []
    b_scores: list[float] = []
    b_colors: list[str] = []
    b_edges: list[str] = []
    b_alphas: list[float] = []

    # Chuẩn bị nhãn ngắn, điểm phần trăm và màu sắc phân biệt trạng thái từng mô hình
    for m_key, m_val in items_b:
        meta = POLARITY_MODEL_META.get(m_key, {})
        short = (
            meta.get("short_name", m_key)
            .replace("HistGradientBoosting", "HistGB")
            .replace(" (NB-Weighted SVM)", "")
        )
        is_core = m_key in core_keys
        b_labels.append(short)
        b_scores.append(float((m_val or {}).get("macro_f1") or 0.0) * 100.0)
        if m_key == "ml_ensemble":
            # Nhấn mạnh meta-ensemble bằng xanh đậm và viền đen
            b_colors.append("#1d4ed8")
            b_edges.append("#0f172a")
            b_alphas.append(0.95)
        elif is_full_models or is_core:
            # Mô hình đang bật dùng xanh dương chuẩn
            b_colors.append("#3b82f6")
            b_edges.append("none")
            b_alphas.append(0.90)
        else:
            # Mô hình mở rộng đang tắt làm mờ xám để dễ phân biệt
            b_colors.append("#cbd5e1")
            b_edges.append("#94a3b8")
            b_alphas.append(0.78)

    y_b = list(range(len(b_labels)))
    bars_b = ax.barh(y_b, b_scores, height=0.66, color=b_colors, edgecolor=b_edges, linewidth=1.2)
    # Áp dụng độ trong suốt riêng cho từng thanh theo trạng thái bật/tắt
    for bar, alpha_v in zip(bars_b, b_alphas):
        bar.set_alpha(alpha_v)

    ax.set_yticks(y_b)
    ax.set_yticklabels(b_labels, fontsize=8.2)
    # In đậm tên meta-ensemble và các mô hình core khi không bật full_models
    for tick, (m_key, _) in zip(ax.get_yticklabels(), items_b):
        if m_key == "ml_ensemble" or (not is_full_models and m_key in core_keys):
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    # Giới hạn trần trục X tối đa 108% để nhãn điểm không cắt mép
    max_b = max(b_scores, default=80.0) or 80.0
    ax.set_xlim(0, min(108.0, max_b * 1.18))
    for bar, sc in zip(bars_b, b_scores):
        ax.text(sc + 1.0, bar.get_y() + bar.get_height() / 2, f"{sc:.1f}%", va="center", fontsize=8.0)

    ax.set_xlabel("Macro-F1 trên tập Test chuẩn (%)")
    title_str = (
        f"Benchmark Offline Classical ML ({dom_lang.upper()})\n"
        "Đo trên tập test chuẩn (không phải video này)"
    )
    # Chỉ hiển thị legend Core/Mở rộng khi có mô hình mở rộng đang tắt
    if not is_full_models:
        ax.set_title(title_str, pad=26)
        legend_handles = [
            Patch(facecolor="#3b82f6", label="Core đang bật"),
            Patch(facecolor="#1d4ed8", edgecolor="#0f172a", label="ML Meta-Ensemble"),
            Patch(facecolor="#cbd5e1", edgecolor="#94a3b8", label="Mở rộng (tắt)"),
        ]
        ax.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.005),
            ncol=3,
            frameon=False,
            fontsize=7.6,
            columnspacing=0.9,
        )
    else:
        ax.set_title(title_str, pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.35)


def _draw_confidence_distribution_panel(ax: plt.Axes, summary: dict[str, Any]) -> None:
    """Vẽ biểu đồ cột chồng phân bố độ tin cậy dự đoán theo từng khoảng (bucket) và sắc thái.

    Args:
        ax: Đối tượng trục Matplotlib cần vẽ.
        summary: Dict `sentiment_summary` chứa `confidence_distribution`.
    """
    conf_dist = summary.get("confidence_distribution")
    # Trường hợp báo cáo cũ chưa lưu histogram độ tin cậy thì hiện thông báo nhắc chạy lại
    if not conf_dist or not conf_dist.get("buckets"):
        ax.text(
            0.5,
            0.5,
            "Chưa có dữ liệu Phân bố Độ tin cậy\n(Cần chạy lại với phiên bản pipeline mới)",
            ha="center",
            va="center",
            fontsize=9.5,
            color="#64748b",
        )
        ax.set_axis_off()
        return

    # Giải nén số lượng từng sắc thái và tổng cộng trên mỗi bucket độ tin cậy
    buckets = list(conf_dist.get("buckets") or [])
    labels = [str(b.get("label", b.get("key", ""))) for b in buckets]
    pos_vals = [int(b.get("pos", 0)) for b in buckets]
    neu_vals = [int(b.get("neu", 0)) for b in buckets]
    neg_vals = [int(b.get("neg", 0)) for b in buckets]
    totals = [int(b.get("total", p + u + n)) for b, p, u, n in zip(buckets, pos_vals, neu_vals, neg_vals)]
    total_all = max(1, sum(totals))
    x_idx = list(range(len(buckets)))

    # Vẽ cột chồng 3 lớp: POS ở đáy, NEU ở giữa, NEG trên cùng
    ax.bar(x_idx, pos_vals, width=0.52, label="Tích cực (POS)", color="#22c55e")
    ax.bar(x_idx, neu_vals, width=0.52, bottom=pos_vals, label="Trung tính (NEU)", color="#94a3b8")
    bottom_neg = [p + u for p, u in zip(pos_vals, neu_vals)]
    ax.bar(x_idx, neg_vals, width=0.52, bottom=bottom_neg, label="Tiêu cực (NEG)", color="#ef4444")

    # Ghi tổng số + % trên đỉnh mỗi cột, và số từng phần nếu đoạn đủ cao (>= 14% cột cao nhất)
    max_t = max(totals, default=1) or 1
    for x, p_v, u_v, n_v, tot in zip(x_idx, pos_vals, neu_vals, neg_vals, totals):
        pct = tot * 100.0 / total_all
        ax.text(
            x,
            tot + max_t * 0.025,
            f"{tot} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#0f172a",
        )
        if p_v >= max_t * 0.14 and p_v > 0:
            ax.text(x, p_v / 2.0, str(p_v), ha="center", va="center", fontsize=7.8, color="#ffffff")
        if u_v >= max_t * 0.14 and u_v > 0:
            ax.text(x, p_v + u_v / 2.0, str(u_v), ha="center", va="center", fontsize=7.8, color="#0f172a")
        if n_v >= max_t * 0.14 and n_v > 0:
            ax.text(x, p_v + u_v + n_v / 2.0, str(n_v), ha="center", va="center", fontsize=7.8, color="#ffffff")

    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylabel("Số bình luận")
    ax.set_ylim(0, max_t * 1.24 + 1)

    # Kèm tỷ lệ đồng thuận giữa nhánh chính (DL/ML) và kết quả cuối nếu có
    branch_agree = conf_dist.get("branch_agreement_pct")
    if branch_agree is not None:
        title = (
            "Độ tin cậy & Đồng thuận trên Video hiện tại\n"
            f"Đồng thuận nhánh chính (DL/ML vs Kết quả): {float(branch_agree):.1f}%"
        )
    else:
        title = "Phân bố Độ tin cậy trên Video hiện tại"
    ax.set_title(title, pad=26)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=3,
        frameon=False,
        fontsize=8.2,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def plot_sentiment_dashboard(
    report: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Dashboard 2x2 tổng hợp (tương thích ngược, đã sửa lỗi cắt chữ và legend che cột).

    Args:
        report: Dict báo cáo tổng hợp đầu vào.
        save_path: Đường dẫn file ảnh cần xuất (tùy chọn).

    Returns:
        Đối tượng `plt.Figure` đã dựng xong 4 panel.
    """
    # Chặn sớm nếu báo cáo không có dữ liệu bình luận hợp lệ để vẽ
    summary = report.get("sentiment_summary")
    if not summary or summary.get("total_valid_comments", 0) == 0:
        raise ValueError("Báo cáo chưa có dữ liệu thống kê bình luận để vẽ biểu đồ.")

    # Khởi tạo lưới 2x2 và vẽ 4 panel: polarity, cảm xúc, ngữ cảnh/ngôn ngữ và so sánh mô hình
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.8))
    _draw_polarity_panel(axes[0, 0], report)
    _draw_emotion_panel(axes[0, 1], summary)
    _draw_context_panel(axes[1, 0], summary)
    _draw_model_comparison_panel(axes[1, 1], report)

    # Căn lề tiêu đề chung và khoảng cách giữa các panel để không bị chồng nhãn
    fig.suptitle(_build_suptitle(report), fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.subplots_adjust(hspace=0.40, wspace=0.42)
    # Lưu ảnh ra đĩa (tạo thư mục cha nếu chưa tồn tại) khi người gọi truyền `save_path`
    if save_path is not None:
        out_img = Path(save_path)
        out_img.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_img, dpi=150, bbox_inches="tight")

    return fig


def plot_overview_dashboard(
    report: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Dashboard Tổng quan Nội dung & Khán giả (2x2): Polarity, 7 Cảm xúc, Bám sát video, Top từ khóa.

    Args:
        report: Dict báo cáo tổng hợp đầu vào.
        save_path: Đường dẫn file ảnh cần xuất (thường là `dashboard_overview.png`).

    Returns:
        Đối tượng `plt.Figure` đã dựng xong 4 panel tổng quan.
    """
    # Chặn sớm nếu báo cáo không có dữ liệu bình luận hợp lệ để vẽ
    summary = report.get("sentiment_summary")
    if not summary or summary.get("total_valid_comments", 0) == 0:
        raise ValueError("Báo cáo chưa có dữ liệu thống kê bình luận để vẽ biểu đồ.")

    # Khởi tạo lưới 2x2 hướng nội dung khán giả
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.6))
    _draw_polarity_panel(axes[0, 0], report)
    _draw_emotion_panel(axes[0, 1], summary)
    _draw_context_panel(axes[1, 0], summary)
    _draw_keywords_panel(axes[1, 1], report)

    # Căn lề tiêu đề chung và khoảng cách giữa 4 panel
    fig.suptitle(_build_suptitle(report, "Tổng quan Khán giả — "), fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.subplots_adjust(hspace=0.38, wspace=0.42)
    # Lưu ảnh PNG ra đĩa nếu có `save_path`
    if save_path is not None:
        out_img = Path(save_path)
        out_img.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_img, dpi=150, bbox_inches="tight")

    return fig


def plot_models_dashboard(
    report: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Dashboard Kỹ thuật Mô hình (2x2): So sánh mô hình, Benchmark Offline, Tốc độ (Log), Độ tin cậy.

    Args:
        report: Dict báo cáo tổng hợp đầu vào.
        save_path: Đường dẫn file ảnh cần xuất (thường là `dashboard_models.png`).

    Returns:
        Đối tượng `plt.Figure` đã dựng xong 4 panel kỹ thuật.
    """
    # Chặn sớm nếu báo cáo không có dữ liệu bình luận hợp lệ để vẽ
    summary = report.get("sentiment_summary")
    if not summary or summary.get("total_valid_comments", 0) == 0:
        raise ValueError("Báo cáo chưa có dữ liệu thống kê bình luận để vẽ biểu đồ.")

    # Khởi tạo lưới 2x2 rộng hơn để chứa tên mô hình dài và chú giải nhiều cột
    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.2))
    ax_pred, ax_bench = axes[0, 0], axes[0, 1]
    ax_speed, ax_conf = axes[1, 0], axes[1, 1]

    # Vẽ 4 panel đánh giá kỹ thuật mô hình
    _draw_model_comparison_panel(ax_pred, report)
    _draw_benchmark_panel(ax_bench, summary)
    _draw_speed_panel(ax_speed, report)
    _draw_confidence_distribution_panel(ax_conf, summary)

    # Căn lề tiêu đề chung và khoảng cách rộng hơn giữa các hàng/cột
    fig.suptitle(_build_suptitle(report, "Phân tích & Đánh giá Mô hình — "), fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.subplots_adjust(hspace=0.44, wspace=0.44)
    # Lưu ảnh PNG ra đĩa nếu có `save_path`
    if save_path is not None:
        out_img = Path(save_path)
        out_img.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_img, dpi=150, bbox_inches="tight")

    return fig
