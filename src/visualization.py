from __future__ import annotations

from pathlib import Path
from typing import Any

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from src.models.classical_ml import (
    CORE_POLARITY_MODEL_KEYS,
    EMOTION_LABELS,
    EMOTION_VI_MAP,
    POLARITY_MODEL_META,
)

# Đảm bảo font tiếng Việt hiển thị sạch trên biểu đồ Windows
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False

EMOTION_COLOR_MAP: dict[str, str] = {
    "Enjoyment": "#22c55e",  # green
    "Other": "#94a3b8",      # slate gray
    "Surprise": "#f59e0b",   # amber
    "Sadness": "#3b82f6",    # blue
    "Fear": "#8b5cf6",       # violet
    "Disgust": "#ea580c",    # dark orange
    "Anger": "#ef4444",      # red
}

TIER_CLASSICAL_ML = "Classical ML"
TIER_LEXICON = "Từ điển & Luật"
TIER_DEEP_LEARNING = "Deep Learning"
TIER_SYSTEM_MAIN = "Hệ thống chính"
TIER_AI_REFERENCE = "AI Đối chiếu"

_TIER_COLORS: dict[str, str] = {
    TIER_CLASSICAL_ML: "#3b82f6",
    TIER_LEXICON: "#64748b",
    TIER_DEEP_LEARNING: "#ec4899",
    TIER_SYSTEM_MAIN: "#16a34a",
    TIER_AI_REFERENCE: "#f59e0b",
}

_TIER_ORDER: tuple[str, ...] = (
    TIER_CLASSICAL_ML,
    TIER_LEXICON,
    TIER_DEEP_LEARNING,
    TIER_SYSTEM_MAIN,
    TIER_AI_REFERENCE,
)


def _is_reference_ai_row(r: dict[str, Any]) -> bool:
    return (
        r.get("tier") == "reference"
        or r.get("model_key") in {"gemma4", "gemma4_emo"}
        or "Gemma 4" in str(r.get("model", ""))
    )


def _shorten_ai_label(raw: str) -> str:
    label = str(raw or "").strip()
    for suffix in (
        " (Thẩm định ngữ cảnh)",
        " (Emotion)",
        " (Google API)",
        " (Ollama)",
        " (Local)",
    ):
        label = label.replace(suffix, "")
    return label.strip() or "AI Đối chiếu"


def _get_ai_ref_label(report: dict[str, Any], ref_row: dict[str, Any] | None = None) -> str:
    audit_status = report.get("ai_audit_status") or {}
    ai_cfg = report.get("ai_config") or {}
    label = str(
        audit_status.get("display_name")
        or ai_cfg.get("audit_display_name")
        or ""
    ).strip()
    if label:
        return _shorten_ai_label(label)
    if ref_row:
        raw = str(ref_row.get("model", "")).strip()
        if raw:
            return _shorten_ai_label(raw)
    return "Gemma 4 E2B"


def _classify_visual_tier(row: dict[str, Any]) -> str:
    model_key = str(row.get("model_key") or "")
    tier = str(row.get("tier") or "")
    fam = str(row.get("family") or "")
    if tier == "reference" or _is_reference_ai_row(row):
        return TIER_AI_REFERENCE
    if tier == "system" or model_key == "system_main" or "Hybrid" in fam:
        return TIER_SYSTEM_MAIN
    if model_key == "lexicon" or fam == "Rule-based NLP":
        return TIER_LEXICON
    if model_key in {"phobert", "visobert", "roberta"} or fam == "Deep Learning":
        return TIER_DEEP_LEARNING
    return TIER_CLASSICAL_ML


def _short_model_label(
    row: dict[str, Any],
    total_valid: int = 0,
    ai_ref_label: str | None = None,
) -> str:
    model_key = str(row.get("model_key") or "")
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

    row_total = int(row.get("total_comments", 0) or 0)
    if total_valid > 0 and 0 < row_total < total_valid:
        if name.endswith(" (VI)") or name.endswith(" (EN)"):
            name = f"{name[:-1]}, n={row_total})"
        else:
            name = f"{name} (n={row_total})"
    return name


def _get_agreement_pct(row: dict[str, Any]) -> float | None:
    val = row.get("agreement_vs_ai_pct")
    if val is None:
        val = row.get("agreement_vs_gemma_pct")
    return float(val) if val is not None else None


def _get_macro_f1(row: dict[str, Any]) -> float | None:
    val = row.get("macro_f1_vs_ai")
    if val is None:
        val = row.get("macro_f1_vs_gemma")
    return float(val) if val is not None else None


def _model_sort_key(row: dict[str, Any], idx: int) -> tuple[int, int, int]:
    tier = str(row.get("tier") or "")
    key = str(row.get("model_key") or "")
    fam = str(row.get("family") or "")
    if tier == "reference" or _is_reference_ai_row(row):
        return (3, 0, idx)
    if tier == "system" or key == "system_main" or "Hybrid" in fam:
        return (2, 0, idx)
    if tier == "ensemble" or key == "ml_ensemble" or fam == "Classical ML Ensemble":
        return (1, 0, idx)
    visual_tier = _classify_visual_tier(row)
    sub_order = {
        TIER_CLASSICAL_ML: 0,
        TIER_LEXICON: 1,
        TIER_DEEP_LEARNING: 2,
    }.get(visual_tier, 3)
    return (0, sub_order, idx)


def _sort_model_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int | None]:
    indexed = sorted(enumerate(rows), key=lambda pair: _model_sort_key(pair[1], pair[0]))
    sorted_rows = [r for _, r in indexed]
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
    lang_counts = summary.get("language_counts") or {}
    vi_cnt = int(lang_counts.get("vi", 0) or 0)
    en_cnt = int(lang_counts.get("en", 0) or 0)
    preferred = "vi" if vi_cnt >= en_cnt else "en"
    if preferred in benchmark:
        return preferred
    for cand in ("vi", "en"):
        if cand in benchmark:
            return cand
    return preferred


def _build_suptitle(report: dict[str, Any], title_prefix: str = "") -> str:
    summary = report.get("sentiment_summary") or {}
    media_info = report.get("media_analysis") or {}
    topic = media_info.get("chu_de_chinh")
    noise_info = report.get("noise_filter_summary") or {}
    lang_counts = summary.get("language_counts") or {}
    lang_str = f"VI: {lang_counts.get('vi', 0)} | EN: {lang_counts.get('en', 0)}"
    engine = "Classical ML" if summary.get("engine_mode") == "classical" else "Hybrid ML + DL"
    subtitle = (
        f"Chế độ: {engine} | Hợp lệ: {noise_info.get('valid_comments', summary.get('total_valid_comments', 0))} "
        f"({lang_str}) | Đã lọc nhiễu: {noise_info.get('filtered_noise_count', 0)}"
    )
    if topic:
        head = f"{title_prefix}Chủ đề: {topic}" if title_prefix else f"Chủ đề: {topic}"
        return f"{head}\n({subtitle})"
    head = title_prefix.rstrip(" —-") if title_prefix else "Dashboard Phân tích Cảm xúc"
    return f"{head}\n({subtitle})"


def _draw_polarity_panel(ax: plt.Axes, report: dict[str, Any]) -> None:
    summary = report.get("sentiment_summary") or {}
    pol_counts = summary.get("polarity_counts") or {}
    total_valid = max(1, int(summary.get("total_valid_comments", 0) or sum(pol_counts.values()) or 1))
    pol_labels = ["Tích cực (POS)", "Trung tính (NEU)", "Tiêu cực (NEG)"]
    sys_vals = [int(pol_counts.get("POS", 0)), int(pol_counts.get("NEU", 0)), int(pol_counts.get("NEG", 0))]

    comp = report.get("model_comparison") or {}
    pol_models = comp.get("polarity_models") or []
    gemma_row = next((r for r in pol_models if _is_reference_ai_row(r)), None)
    ai_ref_label = _get_ai_ref_label(report, gemma_row)

    x_idx = [0, 1, 2]
    if gemma_row:
        g_vals = [int(gemma_row["pos_count"]), int(gemma_row["neu_count"]), int(gemma_row["neg_count"])]
        gemma_total = int(gemma_row.get("total_comments", 0) or sum(g_vals))
        w = 0.36
        if 0 < gemma_total < total_valid:
            sys_pcts = [v * 100.0 / total_valid for v in sys_vals]
            g_pcts = [v * 100.0 / gemma_total for v in g_vals]
            b1 = ax.bar([x - w / 2 for x in x_idx], sys_pcts, width=w, label="Hệ thống", color="#3b82f6")
            b2 = ax.bar([x + w / 2 for x in x_idx], g_pcts, width=w, label=ai_ref_label, color="#f59e0b")
            max_p = max(sys_pcts + g_pcts + [1.0])
            for bar, pct, cnt in zip(list(b1) + list(b2), sys_pcts + g_pcts, sys_vals + g_vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    pct + max_p * 0.02,
                    f"{pct:.1f}%\n({cnt})",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                )
            ax.set_ylim(0, max_p * 1.24 + 4)
            ax.set_ylabel("Tỷ lệ (%)")
            ax.set_title(
                f"Sắc thái Polarity (%): Hệ thống (n={total_valid}) vs {ai_ref_label} (n={gemma_total})",
                pad=28,
            )
        else:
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
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=2,
            frameon=False,
            fontsize=8.5,
        )
    else:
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

    ax.set_xticks(x_idx)
    ax.set_xticklabels(pol_labels)
    ax.grid(axis="y", linestyle="--", alpha=0.35)


def _draw_emotion_panel(ax: plt.Axes, summary: dict[str, Any]) -> None:
    emo_counts = summary.get("emotion_counts") or {}
    total_valid = max(1, int(summary.get("total_valid_comments", 0) or sum(emo_counts.values()) or 1))
    emo_items = [
        (e, EMOTION_VI_MAP.get(e, e), int(emo_counts.get(e, 0)))
        for e in EMOTION_LABELS
    ]
    emo_items.sort(key=lambda x: x[2], reverse=True)
    emo_names = [vi for _, vi, _ in emo_items]
    emo_vals = [cnt for _, _, cnt in emo_items]
    emo_colors = [EMOTION_COLOR_MAP.get(key, "#94a3b8") for key, _, _ in emo_items]
    bars_e = ax.barh(emo_names, emo_vals, color=emo_colors)
    ax.invert_yaxis()
    ax.set_xlabel("Số bình luận")
    ax.set_title("Phân bố 7 cung bậc cảm xúc")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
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
    pol_counts = summary.get("polarity_counts") or {}
    on_topic_info = summary.get("on_topic_summary")
    if on_topic_info:
        on_pol = on_topic_info.get("on_topic_polarity_counts") or {}
        on_vals = [int(on_pol.get("POS", 0)), int(on_pol.get("NEU", 0)), int(on_pol.get("NEG", 0))]
        off_vals = [
            max(0, int(pol_counts.get("POS", 0)) - on_vals[0]),
            max(0, int(pol_counts.get("NEU", 0)) - on_vals[1]),
            max(0, int(pol_counts.get("NEG", 0)) - on_vals[2]),
        ]
        ctx_x = [0, 1, 2]
        w_ctx = 0.36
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
    kw_data = report.get("keywords_tfidf") or {}
    pos_kw = list(kw_data.get("positive") or [])[:6]
    neg_kw = list(kw_data.get("negative") or [])[:6]
    overall_kw = list(kw_data.get("overall") or [])[:10]

    if pos_kw or neg_kw:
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
        ax.axvline(0, color="#64748b", linewidth=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        max_abs = max((abs(v) for v in vals), default=0.05) or 0.05
        ax.set_xlim(-max_abs * 1.32, max_abs * 1.32)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _pos: f"{abs(x):.2f}"))
        for bar, v in zip(bars, vals):
            offset = max_abs * 0.03
            ha = "left" if v >= 0 else "right"
            x_txt = v + offset if v >= 0 else v - offset
            ax.text(x_txt, bar.get_y() + bar.get_height() / 2, f"{abs(v):.3f}", va="center", ha=ha, fontsize=8)
        ax.set_xlabel("Điểm TF-IDF (Trái: Tiêu cực | Phải: Tích cực)")
        ax.set_title("Từ khóa nổi bật theo sắc thái (TF-IDF)")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
    elif overall_kw:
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
        ax.text(0.5, 0.5, "Chưa đủ từ khóa TF-IDF", ha="center", va="center", fontsize=10, color="#64748b")
        ax.set_axis_off()


def _tier_legend_handles(rows: list[dict[str, Any]], extra_handles: list[Any] | None = None) -> list[Any]:
    present_tiers = {_classify_visual_tier(r) for r in rows}
    handles: list[Any] = [
        Patch(facecolor=_TIER_COLORS[t], label=t)
        for t in _TIER_ORDER
        if t in present_tiers
    ]
    if extra_handles:
        handles.extend(extra_handles)
    return handles


def _draw_model_comparison_panel(ax: plt.Axes, report: dict[str, Any]) -> None:
    summary = report.get("sentiment_summary") or {}
    total_valid = int(summary.get("total_valid_comments", 0) or 0)
    comp = report.get("model_comparison") or {}
    pol_models = comp.get("polarity_models") or []
    ref_row = next((r for r in pol_models if _is_reference_ai_row(r)), None)
    ai_ref_label = _get_ai_ref_label(report, ref_row)
    non_ref_models = [r for r in pol_models if not _is_reference_ai_row(r)]

    if not non_ref_models:
        ax.text(0.5, 0.5, "Không có dữ liệu so sánh mô hình", ha="center", va="center", fontsize=10, color="#64748b")
        ax.set_axis_off()
        return

    sorted_models, split_idx = _sort_model_rows(non_ref_models)
    m_names = [_short_model_label(r, total_valid=total_valid, ai_ref_label=ai_ref_label) for r in sorted_models]
    y_pos = list(range(len(m_names)))
    has_audit_scores = any(_get_agreement_pct(r) is not None for r in sorted_models)
    has_dl_models = any(_classify_visual_tier(r) == TIER_DEEP_LEARNING for r in sorted_models)

    if has_audit_scores:
        agrees = [_get_agreement_pct(r) or 0.0 for r in sorted_models]
        f1_vals = [_get_macro_f1(r) for r in sorted_models]
        f1_pcts = [(v * 100.0 if v is not None else None) for v in f1_vals]
        bar_colors = [_TIER_COLORS[_classify_visual_tier(r)] for r in sorted_models]

        bars = ax.barh(y_pos, agrees, height=0.64, color=bar_colors, alpha=0.92)
        f1_x = [p for p in f1_pcts if p is not None]
        f1_y = [y for y, p in zip(y_pos, f1_pcts) if p is not None]
        has_f1 = bool(f1_x)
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

        ax.set_xlim(0, 114)
        ax.set_xlabel(f"Độ đồng thuận (%) & Macro-F1 (◆) so với {ai_ref_label}")
        ax.set_title(
            f"So sánh mô hình vs {ai_ref_label}"
            if has_dl_models
            else f"So sánh Classical ML vs {ai_ref_label}",
            pad=30,
        )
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
        pos_p = [float(r["pos_pct"]) for r in sorted_models]
        neu_p = [float(r["neu_pct"]) for r in sorted_models]
        neg_p = [float(r["neg_pct"]) for r in sorted_models]
        ax.barh(y_pos, pos_p, height=0.66, label="POS %", color="#22c55e")
        ax.barh(y_pos, neu_p, height=0.66, left=pos_p, label="NEU %", color="#94a3b8")
        left_neg = [a + b for a, b in zip(pos_p, neu_p)]
        ax.barh(y_pos, neg_p, height=0.66, left=left_neg, label="NEG %", color="#ef4444")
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

    if split_idx is not None and split_idx > 0:
        ax.axhline(split_idx - 0.5, color="#0f172a", linestyle="--", linewidth=1.1, alpha=0.75)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(m_names, fontsize=8.2)
    for tick, row in zip(ax.get_yticklabels(), sorted_models):
        if row.get("model_key") == "system_main" or row.get("tier") == "system":
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.25)


def _format_duration_ms(ms_val: float) -> str:
    if ms_val <= 0.05:
        return "< 0.1 ms"
    if ms_val < 1.0:
        return f"{ms_val:.1f} ms"
    if ms_val < 100.0:
        return f"{ms_val:.1f} ms"
    if ms_val < 1000.0:
        return f"{ms_val:.0f} ms"
    sec = ms_val / 1000.0
    if sec < 10.0:
        return f"{sec:.2f} s"
    return f"{sec:.1f} s"


def _format_log_tick_ms(val: float, _pos: int = 0) -> str:
    if val >= 1000.0:
        sec = val / 1000.0
        return f"{sec:.1f} s" if sec < 10.0 else f"{sec:.0f} s"
    if val >= 1.0:
        return f"{val:.0f} ms"
    return f"{val:.1f} ms"


def _resolve_stage3_total_sec(report: dict[str, Any], summary: dict[str, Any]) -> float | None:
    timings = summary.get("model_timings_sec") or {}
    if timings.get("stage3_total_sec") is not None:
        return float(timings["stage3_total_sec"])
    for stage in report.get("pipeline_stages") or []:
        if str(stage.get("id", "")).strip() == "GĐ 3" and stage.get("duration_sec") is not None:
            return float(stage["duration_sec"])
    return None


def _draw_speed_panel(ax: plt.Axes, report: dict[str, Any]) -> None:
    summary = report.get("sentiment_summary") or {}
    total_valid = int(summary.get("total_valid_comments", 0) or 0)
    comp = report.get("model_comparison") or {}
    pol_models = comp.get("polarity_models") or []
    ref_row = next((r for r in pol_models if _is_reference_ai_row(r)), None)
    ai_ref_label = _get_ai_ref_label(report, ref_row)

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

    if not speed_rows:
        ax.text(0.5, 0.5, "Chưa có dữ liệu thời gian suy luận", ha="center", va="center", color="#64748b")
        ax.set_axis_off()
        return

    sorted_rows, split_idx = _sort_model_rows(speed_rows)
    s_labels = [_short_model_label(r, total_valid=total_valid, ai_ref_label=ai_ref_label) for r in sorted_rows]
    raw_ms = [float(r["inference_time_sec"]) * 1000.0 for r in sorted_rows]
    plotted_ms = [max(v, 0.1) for v in raw_ms]
    s_colors = [_TIER_COLORS[_classify_visual_tier(r)] for r in sorted_rows]

    y_s = list(range(len(s_labels)))
    bars_s = ax.barh(y_s, plotted_ms, height=0.64, color=s_colors, alpha=0.92)
    ax.set_xscale("log")
    max_ms = max(plotted_ms, default=10.0) or 10.0
    min_ms = min(plotted_ms, default=0.1)
    ax.set_xlim(min(0.05, min_ms * 0.5), max_ms * 4.5)
    ax.xaxis.set_major_formatter(FuncFormatter(_format_log_tick_ms))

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

    if split_idx is not None and split_idx > 0:
        ax.axhline(split_idx - 0.5, color="#0f172a", linestyle="--", linewidth=1.1, alpha=0.75)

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
    benchmark = summary.get("classical_ml_benchmark") or {}
    dom_lang = _dominant_language(summary, benchmark)
    lang_bench = benchmark.get(dom_lang) or {}
    pol_bench = lang_bench.get("polarity_models") or {}

    if not pol_bench:
        ax.text(0.5, 0.5, "Chưa có dữ liệu Benchmark", ha="center", va="center", color="#64748b")
        ax.set_axis_off()
        return

    is_full_models = bool(summary.get("full_models", False))
    core_keys = set(CORE_POLARITY_MODEL_KEYS)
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
            b_colors.append("#1d4ed8")
            b_edges.append("#0f172a")
            b_alphas.append(0.95)
        elif is_full_models or is_core:
            b_colors.append("#3b82f6")
            b_edges.append("none")
            b_alphas.append(0.90)
        else:
            b_colors.append("#cbd5e1")
            b_edges.append("#94a3b8")
            b_alphas.append(0.78)

    y_b = list(range(len(b_labels)))
    bars_b = ax.barh(y_b, b_scores, height=0.66, color=b_colors, edgecolor=b_edges, linewidth=1.2)
    for bar, alpha_v in zip(bars_b, b_alphas):
        bar.set_alpha(alpha_v)

    ax.set_yticks(y_b)
    ax.set_yticklabels(b_labels, fontsize=8.2)
    for tick, (m_key, _) in zip(ax.get_yticklabels(), items_b):
        if m_key == "ml_ensemble" or (not is_full_models and m_key in core_keys):
            tick.set_fontweight("bold")
    ax.invert_yaxis()
    max_b = max(b_scores, default=80.0) or 80.0
    ax.set_xlim(0, min(108.0, max_b * 1.18))
    for bar, sc in zip(bars_b, b_scores):
        ax.text(sc + 1.0, bar.get_y() + bar.get_height() / 2, f"{sc:.1f}%", va="center", fontsize=8.0)

    ax.set_xlabel("Macro-F1 trên tập Test chuẩn (%)")
    title_str = (
        f"Benchmark Offline Classical ML ({dom_lang.upper()})\n"
        "Đo trên tập test chuẩn (không phải video này)"
    )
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
    conf_dist = summary.get("confidence_distribution")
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

    buckets = list(conf_dist.get("buckets") or [])
    labels = [str(b.get("label", b.get("key", ""))) for b in buckets]
    pos_vals = [int(b.get("pos", 0)) for b in buckets]
    neu_vals = [int(b.get("neu", 0)) for b in buckets]
    neg_vals = [int(b.get("neg", 0)) for b in buckets]
    totals = [int(b.get("total", p + u + n)) for b, p, u, n in zip(buckets, pos_vals, neu_vals, neg_vals)]
    total_all = max(1, sum(totals))
    x_idx = list(range(len(buckets)))

    ax.bar(x_idx, pos_vals, width=0.52, label="Tích cực (POS)", color="#22c55e")
    ax.bar(x_idx, neu_vals, width=0.52, bottom=pos_vals, label="Trung tính (NEU)", color="#94a3b8")
    bottom_neg = [p + u for p, u in zip(pos_vals, neu_vals)]
    ax.bar(x_idx, neg_vals, width=0.52, bottom=bottom_neg, label="Tiêu cực (NEG)", color="#ef4444")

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
    """Dashboard 2x2 tổng hợp (tương thích ngược, đã sửa lỗi cắt chữ và legend che cột)."""
    summary = report.get("sentiment_summary")
    if not summary or summary.get("total_valid_comments", 0) == 0:
        raise ValueError("Báo cáo chưa có dữ liệu thống kê bình luận để vẽ biểu đồ.")

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.8))
    _draw_polarity_panel(axes[0, 0], report)
    _draw_emotion_panel(axes[0, 1], summary)
    _draw_context_panel(axes[1, 0], summary)
    _draw_model_comparison_panel(axes[1, 1], report)

    fig.suptitle(_build_suptitle(report), fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.subplots_adjust(hspace=0.40, wspace=0.42)
    if save_path is not None:
        out_img = Path(save_path)
        out_img.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_img, dpi=150, bbox_inches="tight")

    return fig


def plot_overview_dashboard(
    report: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Dashboard Tổng quan Nội dung & Khán giả (2x2): Polarity, 7 Cảm xúc, Bám sát video, Top từ khóa."""
    summary = report.get("sentiment_summary")
    if not summary or summary.get("total_valid_comments", 0) == 0:
        raise ValueError("Báo cáo chưa có dữ liệu thống kê bình luận để vẽ biểu đồ.")

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.6))
    _draw_polarity_panel(axes[0, 0], report)
    _draw_emotion_panel(axes[0, 1], summary)
    _draw_context_panel(axes[1, 0], summary)
    _draw_keywords_panel(axes[1, 1], report)

    fig.suptitle(_build_suptitle(report, "Tổng quan Khán giả — "), fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.subplots_adjust(hspace=0.38, wspace=0.42)
    if save_path is not None:
        out_img = Path(save_path)
        out_img.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_img, dpi=150, bbox_inches="tight")

    return fig


def plot_models_dashboard(
    report: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Dashboard Kỹ thuật Mô hình (2x2): So sánh mô hình, Benchmark Offline, Tốc độ (Log), Độ tin cậy."""
    summary = report.get("sentiment_summary")
    if not summary or summary.get("total_valid_comments", 0) == 0:
        raise ValueError("Báo cáo chưa có dữ liệu thống kê bình luận để vẽ biểu đồ.")

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 11.2))
    ax_pred, ax_bench = axes[0, 0], axes[0, 1]
    ax_speed, ax_conf = axes[1, 0], axes[1, 1]

    _draw_model_comparison_panel(ax_pred, report)
    _draw_benchmark_panel(ax_bench, summary)
    _draw_speed_panel(ax_speed, report)
    _draw_confidence_distribution_panel(ax_conf, summary)

    fig.suptitle(_build_suptitle(report, "Phân tích & Đánh giá Mô hình — "), fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.subplots_adjust(hspace=0.44, wspace=0.44)
    if save_path is not None:
        out_img = Path(save_path)
        out_img.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_img, dpi=150, bbox_inches="tight")

    return fig
