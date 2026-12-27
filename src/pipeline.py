"""Điều phối pipeline phân tích cảm xúc bình luận TikTok song ngữ (VI/EN) từ GĐ 0 đến GĐ 5.

Luồng xử lý chính:
- GĐ 0 (Chuẩn bị dữ liệu): thu thập bài đăng từ TikTok URL hoặc dò file trong thư mục cục bộ.
- GĐ 1 (Ngữ cảnh media): dùng `MediaAnalyzer` (LLM + Whisper) đọc video/ảnh và cache `media_context.json`;
  có thể dừng sớm với `prepare_only=True`.
- GĐ 2 (Tiền xử lý): `TextPreprocessor` lọc nhiễu, nhận diện VI/EN và tính độ liên quan chủ đề.
- GĐ 3 (Cảm xúc & thống kê): `CommentAnalyzer` chạy chế độ `hybrid` hoặc `classical`, tổng hợp số liệu
  (tùy chọn `deduplicate_stats`) và trích xuất từ khóa TF-IDF.
- GĐ 4 (Đối chiếu AI độc lập, tắt mặc định): `GemmaAuditor` kiểm tra chéo và không ghi đè nhãn GĐ 3.
- GĐ 5 (Xuất báo cáo): tạo 4 file CSV, biểu đồ PNG, `report.html` và `report.json`; kèm CLI `main()`.
"""

# Thư viện chuẩn Python: xử lý kiểu trễ, CLI, kiểm tra chữ ký hàm, JSON, đo thời gian và đường dẫn.
from __future__ import annotations

import argparse
import inspect
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

# Thư viện dữ liệu và vẽ biểu đồ.
import matplotlib.pyplot as plt
import pandas as pd

# Thu thập dữ liệu TikTok và đọc file bình luận cục bộ.
from src.ingestion.tiktok_collector import (
    TikTokMediaBundle,
    collect_tiktok_post,
    extract_post_id,
    load_comments_dataframe,
)
# Danh sách khóa mô hình cốt lõi của nhánh Classical ML.
from src.models.classical_ml import CORE_EMOTION_MODEL_KEYS, CORE_POLARITY_MODEL_KEYS
# Đối chiếu độc lập ở GĐ 4 và tổng hợp bảng so sánh mô hình.
from src.models.gemma_auditor import GemmaAuditItem, GemmaAuditor, build_model_comparison
# Client LLM dùng chung (Ollama cục bộ / Gemini dự phòng).
from src.models.llm_client import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    LLMClient,
)
# Phân tích ngữ cảnh video/ảnh (GĐ 1) và định dạng tệp media hỗ trợ.
from src.models.media_context import IMAGE_EXTS, VIDEO_EXTS, MediaAnalysisResult, MediaAnalyzer
# Động cơ phân tích cảm xúc song ngữ (GĐ 3), tên mô hình mặc định và bảng nhãn tiếng Việt.
from src.models.sentiment_engine import (
    DEFAULT_EN_EMOTION_MODEL,
    DEFAULT_EN_SENTIMENT_MODEL,
    DEFAULT_PHOBERT_EMOTION_MODEL,
    DEFAULT_PHOBERT_SENTIMENT_MODEL,
    DEFAULT_VISOBERT_MODEL,
    LABEL_VI_MAP,
    AnalyzedComment,
    CommentAnalyzer,
)
# Tiền xử lý bình luận (GĐ 2) và trích xuất từ khóa TF-IDF.
from src.preprocessing.text_cleaner import (
    PreprocessedComment,
    TextPreprocessor,
    extract_keywords_tfidf,
)
# Tạo báo cáo HTML, cấu hình phần cứng/luồng CPU và xuất dashboard PNG.
from src.report_html import generate_html_report
from src.runtime_profile import (
    RuntimeProfile,
    apply_cpu_thread_settings,
    detect_runtime_profile,
)
from src.visualization import (
    plot_models_dashboard,
    plot_overview_dashboard,
    plot_sentiment_dashboard,
)


# Tên file lưu ngữ cảnh được phân tích từ video/ảnh.
MEDIA_CONTEXT_FILENAME = "media_context.json"

# Ánh xạ mã ngôn ngữ sang nhãn tiếng Việt để hiển thị trong báo cáo.
_LANG_VI_MAP: dict[str, str] = {
    "vi": "Tiếng Việt",  # Bình luận tiếng Việt.
    "en": "Tiếng Anh",  # Bình luận tiếng Anh.
    "other": "Ngôn ngữ khác",  # Ngôn ngữ nằm ngoài phạm vi VI/EN.
}

# Ánh xạ mã lý do lọc nhiễu ở GĐ 2 sang mô tả tiếng Việt xuất trong `filtered_noise.csv`.
FILTER_REASON_VI_MAP: dict[str, str] = {
    "FILTERED_EMPTY": "Bình luận rỗng",
    "FILTERED_UNSUPPORTED_LANG": "Ngôn ngữ khác ngoài Tiếng Việt / Tiếng Anh",
    "FILTERED_URL_OR_SYMBOL": "Chỉ chứa URL, số hoặc ký tự/emoji",
    "FILTERED_TAG_FRIEND": "Chỉ gắn thẻ (@tag) bạn bè",
    "FILTERED_NAME_ONLY": "Chỉ gọi tên riêng (không có cảm xúc)",
    "FILTERED_SPAM_AD": "Quảng cáo / spam bán hàng",
    "FILTERED_MEANINGLESS": "Từ rác / seeding ngắn vô nghĩa",
}

# Tập cột cố định cho `final_results.csv` (định danh bình luận, tương tác, nhãn cảm xúc, độ bám chủ đề).
_FINAL_CORE_COLUMNS: tuple[str, ...] = (
    "stt",
    "comment_type",
    "comment_id",
    "reply_id",
    "parent_comment_id",
    "username",
    "likes",
    "reply_count",
    "language",
    "created_at",
    "comment",
    "polarity",
    "polarity_vi",
    "polarity_score",
    "polarity_confidence_pct",
    "emotion",
    "emotion_vi",
    "emotion_confidence_pct",
    "is_on_topic",
    "context_relevance",
    "needs_review",
)

# Nhóm cột bổ sung vào `final_results.csv` chỉ khi có ít nhất 1 dòng được đối chiếu ở GĐ 4.
_FINAL_AI_COLUMNS: tuple[str, ...] = (
    "ai_polarity",
    "ai_polarity_vi",
    "ai_emotion",
    "ai_emotion_vi",
    "ai_is_sarcasm",
    "ai_agrees_polarity",
    "ai_agrees_emotion",
    "ai_reason",
)

# Ánh xạ khóa mô hình polarity (Classical ML) sang tên cột dự đoán trong `detailed_model_outputs.csv`.
_POLARITY_KEY_TO_COL: dict[str, str] = {
    "tfidf_nb": "pred_nb",
    "tfidf_cnb": "pred_cnb",
    "tfidf_lr": "pred_lr",
    "tfidf_ridge": "pred_ridge",
    "tfidf_sgd": "pred_sgd",
    "tfidf_svm": "pred_svm",
    "tfidf_nbsvm": "pred_nbsvm",
    "tfidf_rbf_svm": "pred_rbf_svm",
    "tfidf_rf": "pred_rf",
    "tfidf_tree": "pred_tree",
    "ml_ensemble": "pred_ml_ensemble",
}

# Ánh xạ khóa mô hình emotion (Classical ML) sang tên cột dự đoán trong `detailed_model_outputs.csv`.
_EMOTION_KEY_TO_COL: dict[str, str] = {
    "emo_cnb": "pred_emo_cnb",
    "emo_lr": "pred_emo_lr",
    "emo_ridge": "pred_emo_ridge",
    "emo_svm": "pred_emo_svm",
    "emo_nbsvm": "pred_emo_nbsvm",
    "emo_sgd": "pred_emo_sgd",
    "emo_ensemble": "emotion_ml_label",
}

# Tập cột chi tiết cho `detailed_model_outputs.csv`: metadata, văn bản tiền xử lý,
# ngữ cảnh, điểm xác suất và đầu ra từng mô hình (ML, từ điển, Deep Learning, cảm xúc).
_DETAILED_CORE_COLUMNS: tuple[str, ...] = (
    # Định danh và metadata tương tác.
    "stt",
    "comment_type",
    "comment_id",
    "reply_id",
    "parent_comment_id",
    "username",
    "nickname",
    "likes",
    "reply_count",
    "language",
    "created_at",
    # Văn bản gốc, văn bản sau làm sạch/tách từ và cờ chất lượng.
    "comment",
    "cleaned_text",
    "segmented_text",
    "is_duplicate",
    "has_sarcasm_signal",
    "needs_review",
    # Chỉ số liên quan tới ngữ cảnh video/ảnh.
    "is_on_topic",
    "context_relevance",
    "matched_video_terms",
    "context_alignment",
    # Kết quả phân tích cực tính, xác suất từng lớp và cảm xúc cuối cùng.
    "polarity",
    "polarity_vi",
    "polarity_score",
    "polarity_confidence_pct",
    "score_pos",
    "score_neg",
    "score_neu",
    "emotion",
    "emotion_vi",
    "emotion_confidence_pct",
    # Dự đoán cực tính từ từng mô hình Classical ML và từ điển/luật.
    "pred_nb",
    "pred_cnb",
    "pred_lr",
    "pred_ridge",
    "pred_sgd",
    "pred_svm",
    "pred_nbsvm",
    "pred_rbf_svm",
    "pred_rf",
    "pred_tree",
    "pred_ml_ensemble",
    "pred_lexicon",
    # Dự đoán cực tính từ nhánh Deep Learning theo ngôn ngữ.
    "dl_primary_model",
    "pred_phobert",
    "pred_visobert",
    "pred_roberta",
    # Dự đoán cảm xúc từ nhánh Classical ML.
    "emotion_ml_label",
    "pred_emo_cnb",
    "pred_emo_lr",
    "pred_emo_ridge",
    "pred_emo_svm",
    "pred_emo_nbsvm",
    "pred_emo_sgd",
)

# Nhóm cột kết quả đối chiếu AI GĐ 4 nối thêm vào `detailed_model_outputs.csv`.
_DETAILED_AI_COLUMNS: tuple[str, ...] = (
    "ai_audited",
    "ai_polarity",
    "ai_polarity_vi",
    "ai_emotion",
    "ai_emotion_vi",
    "ai_is_sarcasm",
    "ai_agrees_polarity",
    "ai_agrees_emotion",
    "ai_reason",
)

# Tập cột xuất cho danh sách bình luận bị loại ở `filtered_noise.csv`.
_NOISE_COLUMNS: tuple[str, ...] = (
    "stt",
    "comment",
    "filter_reason_vi",
    "filter_reason",
    "language",
    "likes",
    "username",
    "nickname",
    "comment_id",
)


def _strip_row_keys(row: dict[str, Any]) -> dict[str, Any]:
    """Chuẩn hóa khóa về tên cột 1 dòng và thay giá trị NaN bằng chuỗi rỗng.

    Args:
        row: Từ điển đại diện cho một dòng bình luận (có thể chứa header nhiều dòng từ bảng cũ).

    Returns:
        Từ điển mới với khóa đã cắt phần xuống dòng và giá trị NaN chuyển thành `""`.
    """
    cleaned: dict[str, Any] = {}
    for k, v in row.items():
        # Lấy phần tên cột đầu tiên nếu header chứa chú thích ở dòng sau.
        base_k = str(k).split("\n", 1)[0].strip()
        # Chuẩn hóa NaN sang chuỗi rỗng để tránh xuất 'nan' ra CSV.
        if pd.isna(v):
            cleaned[base_k] = ""
        else:
            cleaned[base_k] = v
    return cleaned


def _has_ai_audit_rows(norm_rows: Sequence[dict[str, Any]]) -> bool:
    """Kiểm tra có ít nhất một dòng đã qua đối chiếu AI ở GĐ 4 hay không.

    Args:
        norm_rows: Danh sách dòng đã chuẩn hóa khóa cột.

    Returns:
        `True` nếu tồn tại dòng có cờ `ai_audited` (hoặc tên cũ `gemma_audited`) bật.
    """
    # Hỗ trợ cả khóa mới `ai_audited` và khóa tương thích ngược `gemma_audited`.
    return any(
        _parse_bool_flag(r.get("ai_audited", r.get("gemma_audited", False)))
        for r in norm_rows
    )


def _safe_int(val: Any, default: int = 0) -> int:
    """Ép giá trị bất kỳ sang số nguyên an toàn, trả về `default` khi rỗng hoặc lỗi.

    Args:
        val: Giá trị cần chuyển đổi (có thể là chuỗi số thực, None hoặc NaN).
        default: Giá trị thay thế khi không thể chuyển đổi.

    Returns:
        Số nguyên sau chuyển đổi hoặc `default`.
    """
    try:
        # Bỏ qua chuỗi rỗng, None và NaN trước khi ép kiểu số.
        if val == "" or val is None or pd.isna(val):
            return default
        # Đi qua `float` để xử lý chuỗi dạng "12.0".
        return int(float(val))
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, digits: int = 4) -> float | None:
    """Ép giá trị bất kỳ sang số thực làm tròn `digits` chữ số thập phân.

    Args:
        val: Giá trị cần chuyển đổi.
        digits: Số chữ số sau dấu phẩy khi làm tròn.

    Returns:
        Số thực đã làm tròn, hoặc `None` nếu giá trị rỗng/NaN/không hợp lệ.
    """
    try:
        # Giữ ô trống (None) thay vì thay bằng 0 để tránh sai lệch thống kê.
        if val == "" or val is None or pd.isna(val):
            return None
        return round(float(val), digits)
    except (TypeError, ValueError):
        return None


def _to_pct_num(row: dict[str, Any], pct_key: str, prob_key: str) -> float | None:
    """Lấy độ tin cậy dạng phần trăm (0–100), suy ra từ xác suất (0–1) nếu thiếu cột pct.

    Args:
        row: Dòng dữ liệu đã chuẩn hóa khóa.
        pct_key: Tên cột phần trăm ưu tiên (ví dụ `polarity_confidence_pct`).
        prob_key: Tên cột xác suất dự phòng (ví dụ `polarity_confidence`).

    Returns:
        Giá trị phần trăm làm tròn 2 chữ số, hoặc `None` nếu cả hai cột đều thiếu.
    """
    # Ưu tiên giá trị phần trăm có sẵn nếu hợp lệ.
    pct_val = _safe_float(row.get(pct_key), digits=2)
    if pct_val is not None:
        return pct_val
    # Quy đổi từ thang xác suất [0, 1] sang thang phần trăm [0, 100].
    prob_val = _safe_float(row.get(prob_key), digits=6)
    if prob_val is None:
        return None
    return round(prob_val * 100.0, 2)


def _parse_bool_flag(val: Any) -> bool:
    """Chuẩn hóa cờ boolean từ giá trị bool, số hoặc chuỗi tiếng Anh/Việt.

    Args:
        val: Giá trị cần phân tích.

    Returns:
        `True` nếu giá trị là `True` hoặc thuộc tập biểu diễn khẳng định.
    """
    # Giữ nguyên nếu đã là kiểu bool để tránh chuyển sang chuỗi.
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"true", "1", "yes", "y", "có"}


def _sort_rows_by_likes_desc(norm_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sắp xếp bình luận chính theo `likes` giảm dần và xếp trả lời ngay sau bình luận cha.

    Args:
        norm_rows: Danh sách dòng bình luận đã chuẩn hóa khóa.

    Returns:
        Danh sách dòng mới giữ nguyên thứ tự tương đối trong từng nhóm trả lời.
    """
    # Tách bình luận gốc, trả lời có `parent_comment_id` và trả lời mồ côi.
    roots: list[dict[str, Any]] = []
    replies_by_parent: dict[str, list[dict[str, Any]]] = {}
    orphan_replies: list[dict[str, Any]] = []

    for row in norm_rows:
        parent_id = str(row.get("parent_comment_id") or "").strip()
        # Xem là reply nếu cờ `is_reply` bật hoặc có ID bình luận cha.
        is_reply = _parse_bool_flag(row.get("is_reply", False)) or bool(parent_id)
        if not is_reply:
            roots.append(row)
            continue
        if parent_id:
            replies_by_parent.setdefault(parent_id, []).append(row)
        else:
            orphan_replies.append(row)

    # Sắp xếp ổn định các bình luận chính theo lượt thích giảm dần.
    roots.sort(key=lambda row: _safe_int(row.get("likes"), 0), reverse=True)

    # Ghép từng bình luận chính kèm toàn bộ trả lời thuộc cùng `comment_id`.
    ordered: list[dict[str, Any]] = []
    for root in roots:
        ordered.append(root)
        comment_id = str(root.get("comment_id") or "").strip()
        if comment_id:
            # Dùng `pop` để các nhóm cha không tồn tại còn sót lại chuyển thành trả lời mồ côi.
            ordered.extend(replies_by_parent.pop(comment_id, []))

    # Gom các trả lời không tìm thấy bình luận cha rồi xếp ở cuối theo lượt thích giảm dần.
    for replies in replies_by_parent.values():
        orphan_replies.extend(replies)
    orphan_replies.sort(key=lambda row: _safe_int(row.get("likes"), 0), reverse=True)
    ordered.extend(orphan_replies)
    return ordered


def format_final_results_df(clean_rows: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Tạo DataFrame cho `final_results.csv` theo lược đồ cột snake_case 1 dòng.

    Args:
        clean_rows: Danh sách dòng bình luận sạch đã phân tích cảm xúc (và tùy chọn đối chiếu AI).

    Returns:
        DataFrame đã sắp xếp theo `likes`, gắn lại `stt` và chỉ nối cột AI khi có dữ liệu GĐ 4.
    """
    # Chuẩn hóa khóa cột rồi sắp xếp bình luận chính kèm trả lời.
    norm_rows = _sort_rows_by_likes_desc([_strip_row_keys(r) for r in clean_rows])
    # Chỉ thêm nhóm cột `_FINAL_AI_COLUMNS` khi thực sự có dòng đã đối chiếu AI.
    has_ai = _has_ai_audit_rows(norm_rows)

    cols = list(_FINAL_CORE_COLUMNS)
    if has_ai:
        cols.extend(_FINAL_AI_COLUMNS)

    out_rows: list[dict[str, Any]] = []
    for stt, r in enumerate(norm_rows, start=1):
        # Tách ID bình luận chính và ID trả lời để hai cột không chứa trùng giá trị.
        parent_id = str(r.get("parent_comment_id") or "").strip()
        is_reply = _parse_bool_flag(r.get("is_reply", False)) or bool(parent_id)
        raw_cid = str(r.get("comment_id") or "").strip()
        raw_rid = str(r.get("reply_id") or "").strip()
        comment_id = "" if is_reply else raw_cid
        reply_id = (raw_rid or raw_cid) if is_reply else ""

        # Đọc mã nhãn cực tính, cảm xúc và ngôn ngữ theo cả tên khóa mới lẫn tên cũ.
        pol_code = str(r.get("polarity", r.get("polarity_label", "")) or "").strip()
        emo_code = str(r.get("emotion", r.get("emotion_label", "")) or "").strip()
        lang_code = str(r.get("language", "") or "").strip().lower()

        # Trích xuất kết quả đối chiếu AI GĐ 4 (hỗ trợ tương thích khóa `gemma_*`).
        ai_audited = _parse_bool_flag(r.get("ai_audited", r.get("gemma_audited", False)))
        ai_pol = str(r.get("ai_polarity", r.get("gemma_polarity", "")) or "").strip()
        ai_pol_vi = str(r.get("ai_polarity_vi", "") or "").strip() or (
            LABEL_VI_MAP.get(ai_pol, ai_pol) if ai_audited else ""
        )
        ai_emo = str(r.get("ai_emotion", r.get("gemma_emotion", "")) or "").strip()
        ai_emo_vi = str(r.get("ai_emotion_vi", r.get("gemma_emotion_vi", "")) or "").strip()
        raw_sarcasm = r.get("ai_is_sarcasm", r.get("gemma_is_sarcasm", ""))
        raw_agree_pol = r.get("ai_agrees_polarity", r.get("gemma_agrees_polarity", ""))
        raw_agree_emo = r.get("ai_agrees_emotion", r.get("gemma_agrees_emotion", ""))
        ai_reason = str(r.get("ai_reason", r.get("gemma_reason", "")) or "").strip()

        # Dựng bản ghi chuẩn hóa với giá trị số thuần túy để dễ xử lý bằng Excel/pandas.
        row_out: dict[str, Any] = {
            "stt": stt,
            "comment_type": "Trả lời" if is_reply else "Bình luận chính",
            "comment_id": comment_id,
            "reply_id": reply_id,
            "parent_comment_id": parent_id if is_reply else "",
            "username": r.get("username", ""),
            "likes": _safe_int(r.get("likes"), 0),
            "reply_count": _safe_int(r.get("reply_count"), 0),
            "language": lang_code,
            "created_at": r.get("created_at", ""),
            "comment": r.get("comment", r.get("original_text", "")),
            "polarity": pol_code,
            "polarity_vi": r.get("polarity_vi", LABEL_VI_MAP.get(pol_code, pol_code)),
            "polarity_score": _safe_float(r.get("polarity_score"), digits=4),
            "polarity_confidence_pct": _to_pct_num(r, "polarity_confidence_pct", "polarity_confidence"),
            "emotion": emo_code,
            "emotion_vi": r.get("emotion_vi", ""),
            "emotion_confidence_pct": _to_pct_num(r, "emotion_confidence_pct", "emotion_confidence"),
            "is_on_topic": _parse_bool_flag(r.get("is_on_topic", False)),
            "context_relevance": _safe_float(r.get("context_relevance"), digits=4),
            "needs_review": _parse_bool_flag(r.get("needs_review", r.get("needs_audit", False))),
            "ai_polarity": ai_pol if ai_audited else "",
            "ai_polarity_vi": ai_pol_vi if ai_audited else "",
            "ai_emotion": ai_emo if ai_audited else "",
            "ai_emotion_vi": ai_emo_vi if ai_audited else "",
            "ai_is_sarcasm": _parse_bool_flag(raw_sarcasm) if ai_audited else "",
            "ai_agrees_polarity": (
                _parse_bool_flag(raw_agree_pol) if (ai_audited and raw_agree_pol != "") else ""
            ),
            "ai_agrees_emotion": (
                _parse_bool_flag(raw_agree_emo) if (ai_audited and raw_agree_emo != "") else ""
            ),
            "ai_reason": ai_reason if ai_audited else "",
        }
        # Chỉ giữ các cột nằm trong danh sách `cols` đã chốt.
        out_rows.append({c: row_out[c] for c in cols})

    # Trả DataFrame rỗng nhưng đúng thứ tự cột nếu không có dòng hợp lệ nào.
    return pd.DataFrame(out_rows, columns=cols) if out_rows else pd.DataFrame(columns=cols)


def build_detailed_model_outputs_df(
    clean_rows: Sequence[dict[str, Any]],
    full_models: bool = False,
) -> pd.DataFrame:
    """Tạo DataFrame cho `detailed_model_outputs.csv`, chỉ giữ các cột mô hình thực tế có dữ liệu.

    Args:
        clean_rows: Danh sách dòng bình luận sạch đã qua GĐ 3 (và tùy chọn GĐ 4).
        full_models: `True` để giữ thêm các cột Classical ML mở rộng; `False` chỉ giữ nhóm Core.

    Returns:
        DataFrame đã sắp xếp theo `likes`, gắn lại `stt` và lược bỏ các cột dự đoán rỗng.
    """
    # Chuẩn hóa khóa, sắp xếp bình luận chính kèm trả lời và phát hiện dữ liệu GĐ 4.
    norm_rows = _sort_rows_by_likes_desc([_strip_row_keys(r) for r in clean_rows])
    has_ai = _has_ai_audit_rows(norm_rows)

    def _is_vi(r: dict[str, Any]) -> bool:
        """Kiểm tra dòng dữ liệu có nhãn ngôn ngữ tiếng Việt hay không."""
        return str(r.get("language", "")).strip().lower() in {"vi", "tiếng việt"}

    def _is_en(r: dict[str, Any]) -> bool:
        """Kiểm tra dòng dữ liệu có nhãn ngôn ngữ tiếng Anh hay không."""
        return str(r.get("language", "")).strip().lower() in {"en", "tiếng anh"}

    # Xác định dữ liệu thực tế có bình luận/dự đoán VI, EN hoặc Deep Learning hay không.
    has_vi = any(
        _is_vi(r) or bool(str(r.get("pred_phobert", "")).strip()) or bool(str(r.get("pred_visobert", "")).strip())
        for r in norm_rows
    )
    has_en = any(
        _is_en(r) or bool(str(r.get("pred_roberta", "")).strip())
        for r in norm_rows
    )

    has_dl = any(
        bool(str(r.get("dl_primary_model", "")).strip())
        or bool(str(r.get("pred_phobert", "")).strip())
        or bool(str(r.get("pred_roberta", "")).strip())
        or bool(str(r.get("pred_visobert", "")).strip())
        or bool(str(r.get("pred_dl_primary", "")).strip())
        for r in norm_rows
    )

    # Xác định tập cột Classical ML polarity/emotion được phép giữ lại theo cờ `full_models`.
    allowed_pol_cols = (
        set(_POLARITY_KEY_TO_COL.values())
        if full_models
        else {_POLARITY_KEY_TO_COL[k] for k in CORE_POLARITY_MODEL_KEYS if k in _POLARITY_KEY_TO_COL}
    )
    disallowed_pol_cols = set(_POLARITY_KEY_TO_COL.values()) - allowed_pol_cols
    allowed_emo_cols = (
        set(_EMOTION_KEY_TO_COL.values())
        if full_models
        else {_EMOTION_KEY_TO_COL[k] for k in CORE_EMOTION_MODEL_KEYS if k in _EMOTION_KEY_TO_COL}
    )
    disallowed_emo_cols = set(_EMOTION_KEY_TO_COL.values()) - allowed_emo_cols

    # Lọc danh sách cột hiển thị: bỏ mô hình ML mở rộng khi không bật `full_models` và ẩn cột DL không dùng.
    cols: list[str] = []
    for col in _DETAILED_CORE_COLUMNS:
        if col in disallowed_pol_cols or col in disallowed_emo_cols:
            continue
        if col == "dl_primary_model":
            if has_dl:
                cols.append(col)
        elif col in {"pred_phobert", "pred_visobert"}:
            if has_dl and (has_vi or (not has_vi and not has_en)):
                cols.append(col)
        elif col == "pred_roberta":
            if has_dl and (has_en or (not has_vi and not has_en)):
                cols.append(col)
        else:
            cols.append(col)

    # Nối thêm cột đối chiếu AI nếu tồn tại dòng đã chạy GĐ 4.
    if has_ai:
        cols.extend(_DETAILED_AI_COLUMNS)

    out_rows: list[dict[str, Any]] = []
    for stt, r in enumerate(norm_rows, start=1):
        # Sao chép dòng để không làm biến đổi danh sách `norm_rows` gốc.
        row_copy = dict(r)
        # Tách định danh bình luận chính và trả lời để cột rõ ràng khi xem bảng.
        parent_id = str(row_copy.get("parent_comment_id") or "").strip()
        is_reply = _parse_bool_flag(row_copy.get("is_reply", False)) or bool(parent_id)
        raw_cid = str(row_copy.get("comment_id") or "").strip()
        raw_rid = str(row_copy.get("reply_id") or "").strip()

        row_copy["stt"] = stt
        row_copy["comment_type"] = "Trả lời" if is_reply else "Bình luận chính"
        row_copy["comment_id"] = "" if is_reply else raw_cid
        row_copy["reply_id"] = (raw_rid or raw_cid) if is_reply else ""
        row_copy["parent_comment_id"] = parent_id if is_reply else ""
        row_copy["likes"] = _safe_int(row_copy.get("likes"), 0)
        row_copy["reply_count"] = _safe_int(row_copy.get("reply_count"), 0)

        # Chuẩn hóa mã ngôn ngữ về `vi`/`en`, văn bản gốc và các cờ boolean/số.
        lang_raw = str(row_copy.get("language", "")).strip().lower()
        is_vi_row = lang_raw in {"vi", "tiếng việt"}
        is_en_row = lang_raw in {"en", "tiếng anh"}
        row_copy["language"] = "vi" if is_vi_row else ("en" if is_en_row else lang_raw)
        row_copy["comment"] = row_copy.get("comment", row_copy.get("original_text", ""))
        row_copy["needs_review"] = _parse_bool_flag(
            row_copy.get("needs_review", row_copy.get("needs_audit", False))
        )
        row_copy["is_on_topic"] = _parse_bool_flag(row_copy.get("is_on_topic", False))
        row_copy["is_duplicate"] = _parse_bool_flag(row_copy.get("is_duplicate", False))
        row_copy["has_sarcasm_signal"] = _parse_bool_flag(row_copy.get("has_sarcasm_signal", False))
        row_copy["context_relevance"] = _safe_float(row_copy.get("context_relevance"), digits=4)

        # Chuẩn hóa điểm cực tính, xác suất từng lớp (hỗ trợ cả khóa viết hoa cũ) và cảm xúc.
        pol_code = str(row_copy.get("polarity", row_copy.get("polarity_label", "")) or "").strip()
        emo_code = str(row_copy.get("emotion", row_copy.get("emotion_label", "")) or "").strip()
        row_copy["polarity"] = pol_code
        row_copy["polarity_vi"] = row_copy.get("polarity_vi", LABEL_VI_MAP.get(pol_code, pol_code))
        row_copy["polarity_score"] = _safe_float(row_copy.get("polarity_score"), digits=4)
        row_copy["polarity_confidence_pct"] = _to_pct_num(
            row_copy, "polarity_confidence_pct", "polarity_confidence"
        )
        row_copy["score_pos"] = _safe_float(row_copy.get("score_pos", row_copy.get("score_POS")), digits=4)
        row_copy["score_neg"] = _safe_float(row_copy.get("score_neg", row_copy.get("score_NEG")), digits=4)
        row_copy["score_neu"] = _safe_float(row_copy.get("score_neu", row_copy.get("score_NEU")), digits=4)
        row_copy["emotion"] = emo_code
        row_copy["emotion_confidence_pct"] = _to_pct_num(
            row_copy, "emotion_confidence_pct", "emotion_confidence"
        )

        # Suy ra tên mô hình Deep Learning chính khi dữ liệu cũ chưa ghi `dl_primary_model`.
        dl_primary_fallback = str(row_copy.get("pred_dl_primary", "")).strip()
        if not str(row_copy.get("dl_primary_model", "")).strip():
            row_copy["dl_primary_model"] = (
                "PhoBERT" if (has_dl and is_vi_row) else ("Twitter-RoBERTa" if (has_dl and is_en_row) else "")
            )

        # Gán cột dự đoán DL đúng theo ngôn ngữ của từng dòng, để trống cột ngôn ngữ kia.
        if is_vi_row:
            row_copy["pred_phobert"] = str(row_copy.get("pred_phobert", "")).strip() or dl_primary_fallback
            row_copy["pred_visobert"] = str(row_copy.get("pred_visobert", "")).strip()
            row_copy["pred_roberta"] = ""
        elif is_en_row:
            row_copy["pred_phobert"] = ""
            row_copy["pred_visobert"] = ""
            row_copy["pred_roberta"] = str(row_copy.get("pred_roberta", "")).strip() or dl_primary_fallback
        else:
            for k in ("pred_phobert", "pred_visobert", "pred_roberta"):
                row_copy[k] = str(row_copy.get(k, "")).strip()

        # Chuẩn hóa nhóm cột đối chiếu AI GĐ 4; để trống nếu dòng chưa được thẩm định.
        ai_audited = _parse_bool_flag(row_copy.get("ai_audited", row_copy.get("gemma_audited", False)))
        ai_pol = str(row_copy.get("ai_polarity", row_copy.get("gemma_polarity", "")) or "").strip()
        ai_emo = str(row_copy.get("ai_emotion", row_copy.get("gemma_emotion", "")) or "").strip()
        ai_emo_vi = str(row_copy.get("ai_emotion_vi", row_copy.get("gemma_emotion_vi", "")) or "").strip()
        raw_sarcasm = row_copy.get("ai_is_sarcasm", row_copy.get("gemma_is_sarcasm", ""))
        raw_agree_pol = row_copy.get("ai_agrees_polarity", row_copy.get("gemma_agrees_polarity", ""))
        raw_agree_emo = row_copy.get("ai_agrees_emotion", row_copy.get("gemma_agrees_emotion", ""))
        row_copy["ai_audited"] = ai_audited
        row_copy["ai_polarity"] = ai_pol if ai_audited else ""
        row_copy["ai_polarity_vi"] = (
            str(row_copy.get("ai_polarity_vi", "") or "").strip() or LABEL_VI_MAP.get(ai_pol, ai_pol)
            if ai_audited
            else ""
        )
        row_copy["ai_emotion"] = ai_emo if ai_audited else ""
        row_copy["ai_emotion_vi"] = ai_emo_vi if ai_audited else ""
        row_copy["ai_is_sarcasm"] = _parse_bool_flag(raw_sarcasm) if ai_audited else ""
        row_copy["ai_agrees_polarity"] = (
            _parse_bool_flag(raw_agree_pol) if (ai_audited and raw_agree_pol != "") else ""
        )
        row_copy["ai_agrees_emotion"] = (
            _parse_bool_flag(raw_agree_emo) if (ai_audited and raw_agree_emo != "") else ""
        )
        row_copy["ai_reason"] = (
            str(row_copy.get("ai_reason", row_copy.get("gemma_reason", "")) or "").strip()
            if ai_audited
            else ""
        )

        # Chiếu bản ghi về đúng thứ tự cột `cols`.
        out_rows.append({c: row_copy.get(c, "") for c in cols})

    # Lược bỏ các cột dự đoán mô hình hoàn toàn rỗng (hoặc chỉ chứa "—") để bảng gọn.
    optional_pred_cols = (
        set(_POLARITY_KEY_TO_COL.values())
        | set(_EMOTION_KEY_TO_COL.values())
        | {"pred_lexicon", "pred_phobert", "pred_visobert", "pred_roberta"}
    )
    if out_rows:
        cols = [
            c
            for c in cols
            if c not in optional_pred_cols
            or any(str(row.get(c, "") or "").strip() not in {"", "—"} for row in out_rows)
        ]

    # Trả DataFrame rỗng giữ nguyên schema cột nếu không có bản ghi đầu vào.
    return pd.DataFrame(out_rows, columns=cols) if out_rows else pd.DataFrame(columns=cols)


def resolve_local_input_dir(input_dir: str | Path) -> dict[str, Any]:
    """Dò tìm file bình luận, media (video/ảnh), `metadata.json` và `media_context.json` trong thư mục cục bộ.

    Args:
        input_dir: Đường dẫn thư mục đầu vào (thường là `data/<post_id>`).

    Returns:
        Từ điển gồm `comments_source`, `media_input`, `media_context_path`, `caption`, và `run_name`.

    Raises:
        FileNotFoundError: Nếu thư mục không tồn tại.
        ValueError: Nếu không tìm thấy comment, media hay `media_context.json` nào.
    """
    folder = Path(input_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục đầu vào: {folder}")

    # Ưu tiên tìm file bình luận theo danh sách tên chuẩn trước.
    comments_source: Path | None = None
    priority_names = (
        "raw_comments.csv",
        "comments.csv",
        "comments.json",
    )
    for fname in priority_names:
        candidate = folder / fname
        if candidate.is_file():
            comments_source = candidate
            break

    # Fallback: lấy file CSV/JSON đầu tiên không phải file metadata hoặc ngữ cảnh media.
    if comments_source is None:
        comment_exts = {".csv", ".json"}
        ignored_json_names = {"metadata.json", MEDIA_CONTEXT_FILENAME}
        for p in sorted(folder.iterdir()):
            if (
                p.is_file()
                and p.suffix.lower() in comment_exts
                and p.name.lower() not in ignored_json_names
            ):
                comments_source = p
                break

    # Dò media theo thứ tự: `video.mp4` -> video đầu tiên -> thư mục `images/` -> ảnh ngay trong thư mục gốc.
    media_input: Path | None = None
    video_mp4 = folder / "video.mp4"
    if video_mp4.is_file():
        media_input = video_mp4
    else:
        video_files = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS
        )
        if video_files:
            media_input = video_files[0]
        else:
            images_sub = folder / "images"
            if images_sub.is_dir() and any(
                p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in images_sub.iterdir()
            ):
                media_input = images_sub
            elif any(p.is_file() and p.suffix.lower() in IMAGE_EXTS for p in folder.iterdir()):
                media_input = folder

    # Đọc caption từ `metadata.json` nếu có; bỏ qua lỗi JSON hỏng để không chặn luồng phân tích.
    caption = ""
    meta_file = folder / "metadata.json"
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(meta, dict):
                caption = str(meta.get("caption") or "").strip()
        except Exception:
            pass

    # Kiểm tra file cache ngữ cảnh media do lần chạy trước lưu lại.
    media_ctx_file = folder / MEDIA_CONTEXT_FILENAME
    media_context_path = media_ctx_file if media_ctx_file.is_file() else None

    if comments_source is None and media_input is None and media_context_path is None:
        raise ValueError(f"Thư mục `{folder}` không chứa file comment, video/ảnh hay media_context.json hợp lệ.")

    return {
        "comments_source": str(comments_source) if comments_source else None,
        "media_input": str(media_input) if media_input else None,
        "media_context_path": str(media_context_path) if media_context_path else None,
        "caption": caption,
        "run_name": folder.name,
    }


def _infer_run_name(
    tiktok_url: str | None,
    input_dir: str | Path | None = None,
) -> str:
    """Suy ra tên phiên chạy từ `post_id` của TikTok URL hoặc tên thư mục đầu vào.

    Args:
        tiktok_url: Đường dẫn bài đăng TikTok (nếu có).
        input_dir: Thư mục dữ liệu cục bộ (nếu có).

    Returns:
        Chuỗi định danh dùng làm tên thư mục con trong `outputs/` và `data/`.
    """
    # Ưu tiên `post_id` trích từ URL TikTok; nếu không có thì dùng tên thư mục cục bộ.
    if tiktok_url:
        return extract_post_id(tiktok_url)
    if input_dir is not None:
        return Path(input_dir).name or "run"
    return "run"


def normalize_engine_mode(value: str | int | None) -> str:
    """Chuẩn hóa tham số chế độ phân tích GĐ 3 về `'classical'` hoặc `'hybrid'`.

    Args:
        value: Giá trị đầu vào (ví dụ `'1'`, `'classical'`, `'2'`, `'hybrid'` hoặc `None`).

    Returns:
        `'classical'` (ML + từ điển/luật) hoặc `'hybrid'` (mặc định, 3 tầng có Deep Learning).

    Raises:
        ValueError: Nếu giá trị không thuộc tập chế độ được hỗ trợ.
    """
    # Mặc định dùng chế độ 3 tầng `hybrid` khi không truyền tham số.
    if value is None or str(value).strip() == "":
        return "hybrid"
    norm = str(value).strip().lower()
    if norm in {"1", "classical", "ml", "traditional"}:
        return "classical"
    if norm in {"2", "hybrid", "full"}:
        return "hybrid"
    raise ValueError(
        f"engine_mode không hợp lệ: {value!r}. Chỉ hỗ trợ '1'/'classical' hoặc '2'/'hybrid'."
    )


def _select_smart_audit_indices(
    analyzed: Sequence[AnalyzedComment],
    audit_limit: int | None = None,
) -> list[int]:
    """Chấm điểm rủi ro/bất đồng để chọn danh sách chỉ số bình luận đưa vào GĐ 4.

    Args:
        analyzed: Danh sách bình luận đã phân tích ở GĐ 3.
        audit_limit: Số lượng mẫu tối đa cần đối chiếu (`None` để lấy toàn bộ ca có rủi ro > 0).

    Returns:
        Danh sách chỉ số đã sắp xếp tăng dần theo vị trí gốc trong `analyzed`.
    """
    # Mỗi phần tử có dạng (-risk_score, -likes, idx) để sắp ưu tiên rủi ro cao rồi đến likes cao.
    scored: list[tuple[int, int, int]] = []
    for idx, item in enumerate(analyzed):
        risk = 0
        # Cộng điểm cho cờ cần rà soát hoặc có tín hiệu mỉa mai từ GĐ 3.
        if getattr(item, "needs_audit", False):
            risk += 4
        if getattr(item, "has_sarcasm_signal", False):
            risk += 4
        # Cộng điểm khi độ tự tin cực tính hoặc cảm xúc nằm dưới ngưỡng an toàn.
        if float(getattr(item, "polarity_confidence", 1.0)) < 0.68:
            risk += 3
        if float(getattr(item, "emotion_confidence", 1.0)) < 0.55:
            risk += 2
        # Ưu tiên bình luận bám sát chủ đề video nhưng không phải trung tính.
        if (
            float(getattr(item, "context_relevance", 0.0)) >= 0.35
            and str(getattr(item, "polarity_label", "")) != "NEU"
        ):
            risk += 3
        # Bình luận nhiều lượt thích có tác động lớn đến cảm nhận người xem.
        likes = _safe_int(getattr(item, "likes", 0), 0)
        if likes >= 20:
            risk += 2
        # Chỉ đưa vào hàng đợi đối chiếu các ca có ít nhất một dấu hiệu rủi ro.
        if risk > 0:
            scored.append((-risk, -likes, idx))

    # Chọn top `audit_limit` theo mức ưu tiên rồi sắp lại theo chỉ số gốc để giữ thứ tự báo cáo.
    scored.sort()
    selected = [idx for _, _, idx in scored]
    if audit_limit is not None and audit_limit > 0:
        selected = selected[:audit_limit]
    return sorted(selected)


class SentimentPipeline:
    """Điều phối các thành phần phân tích cảm xúc TikTok song ngữ từ GĐ 0 đến GĐ 5."""

    def __init__(
        self,
        media_analyzer: MediaAnalyzer | None = None,
        text_preprocessor: TextPreprocessor | None = None,
        comment_analyzer: CommentAnalyzer | None = None,
        ai_auditor: GemmaAuditor | None = None,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        ollama_model: str | None = None,
        gemini_model: str | None = None,
        gemini_api_key: str | None = None,
        env_path: str | Path | None = None,
        runtime_profile: RuntimeProfile | None = None,
        device: str = "auto",
        cpu_quantize: bool = False,
        min_dl_lang_count: int = 5,
        llm_client: LLMClient | None = None,
        max_frames: int | str | None = "auto",
        video_frame_size: int = 512,
        slideshow_two_pass_threshold: int = 8,
    ) -> None:
        """Khởi tạo các module con, cấu hình phần cứng và client LLM dùng chung.

        Args:
            media_analyzer: Bộ phân tích ngữ cảnh video/ảnh (GĐ 1); tự tạo mới nếu để `None`.
            text_preprocessor: Bộ lọc nhiễu và tiền xử lý văn bản (GĐ 2).
            comment_analyzer: Bộ phân tích cảm xúc song ngữ (GĐ 3).
            ai_auditor: Bộ đối chiếu AI độc lập (GĐ 4).
            ollama_url: Địa chỉ máy chủ Ollama cục bộ.
            ollama_model: Tên mô hình Ollama.
            gemini_model: Tên mô hình Google Gemini dự phòng.
            gemini_api_key: Khóa API Gemini (nếu truyền trực tiếp).
            env_path: Đường dẫn file `.env`.
            runtime_profile: Cấu hình thiết bị/luồng CPU có sẵn; tự dò nếu để `None`.
            device: Thiết bị yêu cầu cho Deep Learning (`auto`, `cuda`, `mps`, `cpu`, `cpu_int8`).
            cpu_quantize: Bật lượng tử hóa INT8 khi chạy Transformer trên CPU.
            min_dl_lang_count: Ngưỡng bình luận tối thiểu mỗi ngôn ngữ để kích hoạt Deep Learning.
            llm_client: Client LLM dùng chung giữa GĐ 1 và GĐ 4.
            max_frames: Số khung hình tối đa tách từ video ở GĐ 1 (`'auto'` hoặc số nguyên).
            video_frame_size: Kích thước cạnh tối đa (px) của khung hình video.
            slideshow_two_pass_threshold: Ngưỡng số ảnh Photo Mode để chuyển sang đọc OCR 2 lượt.
        """
        # Ưu tiên `runtime_profile` truyền vào; kế tiếp lấy từ `comment_analyzer` nếu đã tạo sẵn.
        resolved_profile = (
            runtime_profile
            if runtime_profile is not None
            else (
                getattr(comment_analyzer, "runtime_profile", None)
                if comment_analyzer is not None
                else None
            )
        )
        # Tự phát hiện phần cứng (CUDA/MPS/CPU) khi chưa có hồ sơ thực thi.
        if resolved_profile is None:
            resolved_profile = detect_runtime_profile(
                requested_device=device,
                cpu_quantize=cpu_quantize,
            )
        self.runtime_profile = resolved_profile
        # Áp dụng giới hạn luồng CPU cho các thư viện tính toán trước khi nạp mô hình.
        apply_cpu_thread_settings(self.runtime_profile)

        # Dùng chung một `LLMClient` để tránh kiểm tra trạng thái Ollama/Gemini trùng lặp giữa GĐ 1 và GĐ 4.
        shared_llm_client = llm_client
        if shared_llm_client is None and media_analyzer is not None:
            shared_llm_client = getattr(media_analyzer, "llm_client", None)
        if shared_llm_client is None and ai_auditor is not None:
            shared_llm_client = getattr(ai_auditor, "llm_client", None)
        if shared_llm_client is None:
            shared_llm_client = LLMClient(
                ollama_url=ollama_url,
                model_name=ollama_model,
                gemini_model=gemini_model,
                gemini_api_key=gemini_api_key,
                env_path=env_path,
            )
        self.llm_client = shared_llm_client

        # Khởi tạo GĐ 1 (MediaAnalyzer) với cấu hình Whisper lấy từ `runtime_profile`.
        self.media_analyzer = media_analyzer or MediaAnalyzer(
            ollama_url=ollama_url,
            model_name=ollama_model,
            whisper_device=self.runtime_profile.whisper_device,
            whisper_compute_type=self.runtime_profile.whisper_compute_type,
            whisper_beam_size=self.runtime_profile.whisper_beam_size,
            max_frames=max_frames,
            video_frame_size=video_frame_size,
            slideshow_two_pass_threshold=slideshow_two_pass_threshold,
            gemini_model=gemini_model,
            gemini_api_key=gemini_api_key,
            env_path=env_path,
            llm_client=shared_llm_client,
        )
        # Khởi tạo GĐ 2 (tiền xử lý và lọc nhiễu).
        self.text_preprocessor = text_preprocessor or TextPreprocessor()
        # Khởi tạo GĐ 3 (phân tích cảm xúc song ngữ).
        self.comment_analyzer = comment_analyzer or CommentAnalyzer(
            device=device,
            cpu_quantize=cpu_quantize,
            min_dl_lang_count=min_dl_lang_count,
            runtime_profile=self.runtime_profile,
        )
        # Khởi tạo GĐ 4 (đối chiếu AI độc lập).
        self.ai_auditor = ai_auditor or GemmaAuditor(
            ollama_url=ollama_url,
            model_name=ollama_model,
            gemini_model=gemini_model,
            gemini_api_key=gemini_api_key,
            env_path=env_path,
            llm_client=shared_llm_client,
        )

    @staticmethod
    def _build_noise_summary(preprocessed: Sequence[PreprocessedComment]) -> dict[str, Any]:
        """Tổng hợp thống kê số lượng bình luận thô, hợp lệ, bị lọc nhiễu và trùng lặp.

        Args:
            preprocessed: Danh sách kết quả sau GĐ 2.

        Returns:
            Từ điển thống kê gồm tổng thô, hợp lệ, nhiễu, trùng lặp và phân bố lý do lọc.
        """
        total = len(preprocessed)
        valid_cnt = sum(1 for p in preprocessed if p.is_valid)
        # Tách danh sách bình luận bị loại để đếm theo từng mã lý do lọc.
        noise_items = [p for p in preprocessed if not p.is_valid]
        dup_cnt = sum(1 for p in preprocessed if p.is_valid and p.is_duplicate)
        reason_counts = dict(Counter(p.filter_reason for p in noise_items))
        return {
            "total_raw_comments": total,
            "valid_comments": valid_cnt,
            "filtered_noise_count": len(noise_items),
            "duplicate_valid_count": dup_cnt,
            "filter_reasons": reason_counts,
        }

    @staticmethod
    def _export_outputs(
        out_path: Path,
        report: dict[str, Any],
        preprocessed: Sequence[PreprocessedComment],
        metadata_rows: Sequence[dict[str, Any]],
        analyzed: Sequence[AnalyzedComment],
        audits: Sequence[GemmaAuditItem],
        full_models: bool = False,
        write_report_json: bool = False,
    ) -> dict[str, str]:
        """Ghi các tệp CSV kết quả (`final_results`, `detailed_model_outputs`, `filtered_noise`, `model_comparison`) và tùy chọn `report.json`.

        Args:
            out_path: Thư mục xuất kết quả.
            report: Đối tượng báo cáo tổng hợp chứa `model_comparison`.
            preprocessed: Kết quả GĐ 2 dùng để xuất danh sách bình luận nhiễu.
            metadata_rows: Bản ghi metadata tương ứng theo chỉ số với `preprocessed`.
            analyzed: Danh sách bình luận đã phân tích ở GĐ 3.
            audits: Danh sách kết quả đối chiếu AI ở GĐ 4.
            full_models: Giữ đầy đủ cột mô hình Classical ML mở rộng khi `True`.
            write_report_json: Ghi thêm `report.json` ngay tại đây nếu `True`.

        Returns:
            Ánh xạ khóa logic sang đường dẫn tuyệt đối/tương đối của từng tệp đã ghi.
        """
        # Đảm bảo thư mục đích tồn tại trước khi ghi file.
        out_path.mkdir(parents=True, exist_ok=True)
        exported: dict[str, str] = {}

        # Ánh xạ kết quả đối chiếu AI theo `comment_index` để ghép O(1) với từng bình luận sạch.
        audit_map = {g.comment_index: g for g in audits}
        clean_rows: list[dict[str, Any]] = []
        for idx, item in enumerate(analyzed):
            g = audit_map.get(idx)
            g_audited = bool(g and g.gemma_audited)
            ai_pol = g.gemma_polarity if g else ""
            # Gom đầy đủ thuộc tính GĐ 3 (giữ nguyên nhãn thực tế) kèm kết quả GĐ 4 nếu đã đối chiếu.
            clean_rows.append(
                {
                    "comment_id": item.comment_id,
                    "is_reply": item.is_reply,
                    "parent_comment_id": item.parent_comment_id,
                    "username": item.username,
                    "nickname": item.nickname,
                    "likes": item.likes,
                    "reply_count": item.reply_count,
                    "created_at": item.created_at,
                    "language": item.language,
                    "comment": item.original_text,
                    "original_text": item.original_text,
                    "cleaned_text": item.cleaned_text,
                    "segmented_text": item.segmented_text,
                    "is_duplicate": item.is_duplicate,
                    "has_sarcasm_signal": item.has_sarcasm_signal,
                    "needs_review": item.needs_audit,
                    "needs_audit": item.needs_audit,
                    "is_on_topic": item.is_on_topic,
                    "context_relevance": item.context_relevance,
                    "matched_video_terms": ", ".join(item.matched_video_terms),
                    "context_alignment": item.context_alignment,
                    "polarity": item.polarity_label,
                    "polarity_label": item.polarity_label,
                    "polarity_vi": item.polarity_vi,
                    "polarity_confidence": item.polarity_confidence,
                    "polarity_confidence_pct": round(float(item.polarity_confidence) * 100.0, 2),
                    "polarity_score": item.polarity_score,
                    "score_pos": item.polarity_probs.get("POS", 0.0),
                    "score_neg": item.polarity_probs.get("NEG", 0.0),
                    "score_neu": item.polarity_probs.get("NEU", 0.0),
                    "emotion": item.emotion_label,
                    "emotion_label": item.emotion_label,
                    "emotion_vi": item.emotion_vi,
                    "emotion_confidence": item.emotion_confidence,
                    "emotion_confidence_pct": round(float(item.emotion_confidence) * 100.0, 2),
                    "pred_nb": item.pred_nb,
                    "pred_cnb": item.pred_cnb,
                    "pred_lr": item.pred_lr,
                    "pred_ridge": item.pred_ridge,
                    "pred_sgd": item.pred_sgd,
                    "pred_svm": item.pred_svm,
                    "pred_nbsvm": item.pred_nbsvm,
                    "pred_rbf_svm": item.pred_rbf_svm,
                    "pred_rf": item.pred_rf,
                    "pred_tree": item.pred_tree,
                    "pred_ml_ensemble": item.pred_ml_ensemble,
                    "pred_lexicon": item.pred_lexicon,
                    "dl_primary_model": item.dl_primary_model,
                    "pred_phobert": item.pred_phobert,
                    "pred_visobert": item.pred_visobert,
                    "pred_roberta": item.pred_roberta,
                    "pred_dl_primary": item.pred_dl_primary,
                    "emotion_ml_label": item.emotion_ml_label,
                    "pred_emo_cnb": item.pred_emo_cnb,
                    "pred_emo_lr": item.pred_emo_lr,
                    "pred_emo_ridge": item.pred_emo_ridge,
                    "pred_emo_svm": item.pred_emo_svm,
                    "pred_emo_nbsvm": item.pred_emo_nbsvm,
                    "pred_emo_sgd": item.pred_emo_sgd,
                    "ai_audited": g_audited,
                    "ai_polarity": ai_pol if g_audited else "",
                    "ai_polarity_vi": LABEL_VI_MAP.get(ai_pol, ai_pol) if g_audited else "",
                    "ai_emotion": g.gemma_emotion if g_audited and g else "",
                    "ai_emotion_vi": g.gemma_emotion_vi if g_audited and g else "",
                    "ai_is_sarcasm": g.gemma_is_sarcasm if (g and g_audited) else "",
                    "ai_agrees_polarity": g.gemma_agrees_polarity if (g and g_audited) else "",
                    "ai_agrees_emotion": g.gemma_agrees_emotion if (g and g_audited) else "",
                    "ai_reason": g.gemma_reason if g_audited and g else "",
                }
            )

        # 1. Xuất bảng kết quả chính `final_results.csv` (mã hóa UTF-8 có BOM cho Excel).
        final_csv = out_path / "final_results.csv"
        format_final_results_df(clean_rows).to_csv(final_csv, index=False, encoding="utf-8-sig")
        exported["final_results_csv"] = str(final_csv)

        # 2. Xuất bảng dự đoán chi tiết theo từng mô hình `detailed_model_outputs.csv`.
        detailed_csv = out_path / "detailed_model_outputs.csv"
        build_detailed_model_outputs_df(clean_rows, full_models=full_models).to_csv(
            detailed_csv, index=False, encoding="utf-8-sig"
        )
        exported["detailed_model_outputs_csv"] = str(detailed_csv)

        # 3. Xuất danh sách bình luận bị loại kèm lý do lọc ở `filtered_noise.csv`.
        noise_csv = out_path / "filtered_noise.csv"
        raw_noise_items: list[dict[str, Any]] = []
        for idx, p in enumerate(preprocessed):
            # Chỉ thu thập các bình luận không đạt điều kiện ở GĐ 2.
            if p.is_valid:
                continue
            meta = metadata_rows[idx] if idx < len(metadata_rows) else {}
            lang_code = str(p.language or "").strip().lower()
            raw_noise_items.append(
                {
                    "comment": p.original_text,
                    "filter_reason_vi": FILTER_REASON_VI_MAP.get(p.filter_reason, p.filter_reason),
                    "filter_reason": p.filter_reason,
                    "language": lang_code,
                    "likes": _safe_int(meta.get("likes"), 0),
                    "username": str(meta.get("username", "")),
                    "nickname": str(meta.get("nickname", "")),
                    "comment_id": str(meta.get("comment_id", "")),
                }
            )
        # Sắp xếp bình luận bị loại theo lượt thích giảm dần để dễ kiểm tra ca ảnh hưởng lớn.
        raw_noise_items.sort(key=lambda r: r["likes"], reverse=True)
        noise_rows = [
            {
                "stt": stt,
                "comment": r["comment"],
                "filter_reason_vi": r["filter_reason_vi"],
                "filter_reason": r["filter_reason"],
                "language": r["language"],
                "likes": r["likes"],
                "username": r["username"],
                "nickname": r["nickname"],
                "comment_id": r["comment_id"],
            }
            for stt, r in enumerate(raw_noise_items, start=1)
        ]
        noise_cols = list(_NOISE_COLUMNS)
        df_noise = (
            pd.DataFrame(noise_rows, columns=noise_cols)
            if noise_rows
            else pd.DataFrame(columns=noise_cols)
        )
        df_noise.to_csv(noise_csv, index=False, encoding="utf-8-sig")
        exported["filtered_noise_csv"] = str(noise_csv)

        # 4. Xuất bảng so sánh phân bố và độ đồng thuận các mô hình `model_comparison.csv`.
        comp_csv = out_path / "model_comparison.csv"
        comp_data = report.get("model_comparison") or {}
        # Chỉ thêm các cột agreement/Macro-F1/Kappa khi đã có dữ liệu đối chiếu GĐ 4.
        has_ai = _has_ai_audit_rows(clean_rows) or any(
            (r.get("agreement_vs_ai_pct") is not None or r.get("agreement_vs_gemma_pct") is not None)
            for r in (comp_data.get("polarity_models") or [])
        )

        def _num_int_or_none(val: Any) -> int | None:
            """Chuyển giá trị đếm sang số nguyên hoặc giữ `None` khi rỗng/NaN."""
            if val is None or val == "" or pd.isna(val):
                return None
            return int(round(float(val)))

        def _num_float_or_none(val: Any, digits: int = 4) -> float | None:
            """Chuyển chỉ số thực sang float làm tròn hoặc giữ `None` khi rỗng/NaN."""
            if val is None or val == "" or pd.isna(val):
                return None
            return round(float(val), digits)

        # Gộp danh sách mô hình polarity và emotion vào cùng một bảng có cột `task`.
        comp_raw_items: list[tuple[str, dict[str, Any]]] = []
        for row in comp_data.get("polarity_models") or []:
            comp_raw_items.append(("polarity", row))
        for row in comp_data.get("emotion_models") or []:
            comp_raw_items.append(("emotion", row))

        comp_cols = [
            "task",
            "model_key",
            "tier",
            "model",
            "family",
            "total_comments",
            "pos_count",
            "neu_count",
            "neg_count",
            "pos_pct",
            "neu_pct",
            "neg_pct",
        ]
        if has_ai:
            comp_cols.extend(["agreement_vs_ai_pct", "macro_f1_vs_ai", "cohen_kappa_vs_ai"])
        comp_cols.append("inference_time_sec")

        comp_formatted_rows: list[dict[str, Any]] = []
        for task_label, row in comp_raw_items:
            # Hỗ trợ đọc cả khóa `*_vs_ai` mới và khóa `*_vs_gemma` cũ.
            agree_val = row.get("agreement_vs_ai_pct")
            if agree_val is None:
                agree_val = row.get("agreement_vs_gemma_pct")
            f1_val = row.get("macro_f1_vs_ai")
            if f1_val is None:
                f1_val = row.get("macro_f1_vs_gemma")
            kappa_val = row.get("cohen_kappa_vs_ai")
            if kappa_val is None:
                kappa_val = row.get("cohen_kappa_vs_gemma")

            item_out: dict[str, Any] = {
                "task": task_label,
                "model_key": row.get("model_key", ""),
                "tier": row.get("tier", ""),
                "model": row.get("model", ""),
                "family": row.get("family", ""),
                "total_comments": _num_int_or_none(row.get("total_comments")),
                "pos_count": _num_int_or_none(row.get("pos_count")),
                "neu_count": _num_int_or_none(row.get("neu_count")),
                "neg_count": _num_int_or_none(row.get("neg_count")),
                "pos_pct": _num_float_or_none(row.get("pos_pct"), 2),
                "neu_pct": _num_float_or_none(row.get("neu_pct"), 2),
                "neg_pct": _num_float_or_none(row.get("neg_pct"), 2),
                "agreement_vs_ai_pct": _num_float_or_none(agree_val, 2),
                "macro_f1_vs_ai": _num_float_or_none(f1_val, 4),
                "cohen_kappa_vs_ai": _num_float_or_none(kappa_val, 4),
                "inference_time_sec": _num_float_or_none(row.get("inference_time_sec"), 3),
            }
            comp_formatted_rows.append({c: item_out[c] for c in comp_cols})

        df_comp = (
            pd.DataFrame(comp_formatted_rows, columns=comp_cols)
            if comp_formatted_rows
            else pd.DataFrame(columns=comp_cols)
        )
        # Ép kiểu `Int64` nullable để giữ nguyên ô trống mà không biến số nguyên thành số thực `.0`.
        for int_col in ("total_comments", "pos_count", "neu_count", "neg_count"):
            if int_col in df_comp.columns:
                df_comp[int_col] = pd.array(df_comp[int_col].tolist(), dtype="Int64")
        df_comp.to_csv(comp_csv, index=False, encoding="utf-8-sig")
        exported["model_comparison_csv"] = str(comp_csv)

        # Ghi `report.json` ngay tại hàm này nếu caller yêu cầu xuất độc lập.
        if write_report_json:
            report_file = out_path / "report.json"
            exported["report_json"] = str(report_file)
            report["exported_files"] = dict(exported)
            with report_file.open("w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)

        return exported

    def run(
        self,
        tiktok_url: str | None = None,
        input_dir: str | Path | None = None,
        enable_audio: bool = True,
        run_media_analysis: bool = True,
        force_reanalyze_media: bool = False,
        prepare_only: bool = False,
        unload_ollama_after_stage1: bool = True,
        run_ai_audit: bool = False,
        audit_limit: int | None = None,
        audit_scope: str = "uncertain",
        use_audit_cache: bool = True,
        engine_mode: str | int | None = None,
        full_models: bool | None = None,
        max_comments: int = 500,
        include_replies: bool = True,
        max_replies_per_comment: int | None = 3,
        crawl_headless: bool = False,
        crawl_interactive_pause: bool = True,
        crawl_user_data_dir: str | Path | None = None,
        crawl_use_persistent_profile: bool = True,
        deduplicate_stats: bool = True,
        data_dir: str | Path = "data",
        output_dir: str | Path | None = "outputs",
        save_chart: str | Path | None = None,
        show_progress: bool = True,
    ) -> dict[str, Any]:
        """Thực thi toàn bộ pipeline từ GĐ 0 đến GĐ 5 và trả về từ điển báo cáo tổng hợp.

        Args:
            tiktok_url: URL bài đăng TikTok cần thu thập (tùy chọn nếu có `input_dir`).
            input_dir: Thư mục dữ liệu cục bộ chứa sẵn comment/media/`media_context.json`.
            enable_audio: Tách và nhận dạng giọng nói Whisper ở GĐ 1 khi `True`.
            run_media_analysis: Bật/tắt phân tích ngữ cảnh video/ảnh ở GĐ 1.
            force_reanalyze_media: Buộc chạy lại AI Media + Whisper dù đã có cache `media_context.json`.
            prepare_only: Dừng sớm ngay sau GĐ 0–1 để chuẩn bị gói dữ liệu.
            unload_ollama_after_stage1: Giải phóng model Ollama và Whisper khỏi bộ nhớ sau GĐ 1.
            run_ai_audit: Bật GĐ 4 đối chiếu độc lập (mặc định tắt, không sửa nhãn GĐ 3).
            audit_limit: Giới hạn số bình luận đưa qua GĐ 4.
            audit_scope: `'uncertain'` (lọc theo rủi ro/mỉa mai/top likes) hoặc `'all'`.
            use_audit_cache: Đọc/ghi cache `audit_cache.json` ở GĐ 4.
            engine_mode: Chế độ GĐ 3 (`'classical'`/`'1'` hoặc `'hybrid'`/`'2'`).
            full_models: Chạy và xuất cả các mô hình Classical ML mở rộng khi `True`.
            max_comments: Số bình luận tối đa khi thu thập từ TikTok.
            include_replies: Thu thập thêm bình luận trả lời (reply).
            max_replies_per_comment: Giới hạn số trả lời cho mỗi bình luận chính.
            crawl_headless: Chạy trình duyệt Playwright ở chế độ ẩn.
            crawl_interactive_pause: Tạm dừng chờ nhấn Enter khi cần xử lý đăng nhập/xác minh thủ công.
            crawl_user_data_dir: Đường dẫn thư mục hồ sơ/cookie trình duyệt tùy chỉnh.
            crawl_use_persistent_profile: Lưu và tái sử dụng cookie/profile trình duyệt khi `True`.
            deduplicate_stats: Loại bình luận trùng lặp khỏi thống kê tỷ lệ cảm xúc ở GĐ 3.
            data_dir: Thư mục gốc lưu dữ liệu thu thập.
            output_dir: Thư mục gốc lưu báo cáo đầu ra (`None` để không ghi tệp).
            save_chart: Đường dẫn lưu thêm biểu đồ `sentiment_dashboard.png` (tùy chọn).
            show_progress: Hiển thị tiến trình khi chạy GĐ 3 và GĐ 4.

        Returns:
            Từ điển báo cáo chứa metadata từng giai đoạn, thống kê, bảng so sánh mô hình và đường dẫn file xuất.
        """
        # Bắt buộc có ít nhất một nguồn dữ liệu đầu vào (URL TikTok hoặc thư mục cục bộ).
        if not tiktok_url and input_dir is None:
            raise ValueError(
                "Cần cung cấp `tiktok_url` hoặc `input_dir` (thư mục data/<post_id>/)."
            )
        t_pipeline_start = time.perf_counter()
        # Áp dụng cấu hình luồng CPU theo hồ sơ phần cứng hiện tại.
        runtime_profile = (
            getattr(self.comment_analyzer, "runtime_profile", None) or self.runtime_profile
        )
        apply_cpu_thread_settings(runtime_profile)
        print(runtime_profile.summary_line())

        # Ghi đè chế độ chạy và phạm vi mô hình của GĐ 3 nếu caller truyền tham số.
        if engine_mode is not None and str(engine_mode).strip() != "":
            self.comment_analyzer.engine_mode = normalize_engine_mode(engine_mode)
        if full_models is not None:
            self.comment_analyzer.full_models = bool(full_models)
        effective_full_models = bool(getattr(self.comment_analyzer, "full_models", False))

        pipeline_stages: list[dict[str, Any]] = []

        # Khởi tạo các đường dẫn dữ liệu đầu vào trước khi chạy GĐ 0.
        data_root = Path(data_dir)
        effective_media: str | Path | Sequence[str | Path] | None = None
        effective_caption = ""
        effective_comments: str | Path | None = None
        preexisting_media_context_path: Path | None = None

        # Nếu có thư mục cục bộ thì dò file comment, media, caption và cache `media_context.json`.
        if input_dir is not None:
            resolved_dir = resolve_local_input_dir(input_dir)
            effective_comments = resolved_dir["comments_source"]
            effective_media = resolved_dir["media_input"]
            if resolved_dir.get("media_context_path"):
                preexisting_media_context_path = Path(resolved_dir["media_context_path"])
            effective_caption = resolved_dir["caption"]

        # Xác định tên phiên chạy và thư mục xuất kết quả (tự thêm thư mục con `run_name` dưới `outputs/`).
        run_name = _infer_run_name(
            tiktok_url,
            input_dir=input_dir,
        )

        out_path: Path | None = None
        if output_dir is not None:
            base_out = Path(output_dir)
            out_path = base_out / run_name if base_out.name in {"outputs", "output"} else base_out

        tiktok_bundle: TikTokMediaBundle | None = None

        # GIAI ĐOẠN 0 — CHUẨN BỊ DỮ LIỆU
        t_stage0 = time.perf_counter()
        if tiktok_url:
            print(f"[Giai đoạn 0 — Chuẩn bị dữ liệu] Đang tải video/ảnh & metadata vào {data_root / run_name}...")
            # Chỉ crawl comment nếu thư mục cục bộ chưa cung cấp sẵn file comment.
            collect_kwargs: dict[str, Any] = {
                "url": tiktok_url,
                "data_dir": data_root,
                "collect_comments": (effective_comments is None),
                "max_comments": max_comments,
                "include_replies": include_replies,
                "max_replies_per_comment": max_replies_per_comment,
                "headless": crawl_headless,
                "interactive_pause": crawl_interactive_pause,
            }
            # Kiểm tra chữ ký hàm để tương thích ngược nếu `collect_tiktok_post` bản mock không nhận `user_data_dir`.
            try:
                supports_user_data_dir = (
                    "user_data_dir" in inspect.signature(collect_tiktok_post).parameters
                )
            except (TypeError, ValueError):
                supports_user_data_dir = False
            if supports_user_data_dir:
                if not crawl_use_persistent_profile:
                    collect_kwargs["user_data_dir"] = None
                elif crawl_user_data_dir is not None:
                    collect_kwargs["user_data_dir"] = crawl_user_data_dir
            tiktok_bundle, crawled_csv = collect_tiktok_post(**collect_kwargs)
            # Cập nhật lại `run_name` và `out_path` theo `post_id` thực tế trả về từ TikTok.
            run_name = tiktok_bundle.post_id
            if output_dir is not None:
                base_out = Path(output_dir)
                out_path = base_out / run_name if base_out.name in {"outputs", "output"} else base_out

            # Bổ sung media, caption và comment từ gói vừa tải nếu trước đó chưa có nguồn cục bộ.
            if effective_media is None:
                effective_media = (
                    tiktok_bundle.media_paths[0]
                    if tiktok_bundle.media_type == "video"
                    else tiktok_bundle.media_paths
                )
            if not effective_caption.strip():
                effective_caption = tiktok_bundle.caption

            if effective_comments is None and crawled_csv is not None:
                effective_comments = crawled_csv

        # Ghi nhận tóm tắt GĐ 0 vào tiến trình pipeline.
        stage0_dur = round(time.perf_counter() - t_stage0, 3)
        pipeline_stages.append(
            {
                "id": "GĐ 0",
                "title": "Chuẩn bị dữ liệu đầu vào",
                "status": "completed" if tiktok_url else "cached",
                "duration_sec": stage0_dur,
                "summary": (
                    f"Tải & thu thập từ TikTok ({run_name})"
                    if tiktok_url
                    else f"Đọc từ thư mục cục bộ ({run_name})"
                ),
                "metrics": {
                    "nguồn": "TikTok URL" if tiktok_url else "Thư mục sẵn",
                    "media": "Có" if effective_media is not None else "Không",
                    "comments": "Có" if effective_comments is not None else "Không",
                },
            }
        )

        # Chốt thư mục dữ liệu và vị trí lưu/đọc cache `media_context.json` cho GĐ 1.
        resolved_data_dir: Path | None = None
        if input_dir is not None:
            resolved_data_dir = Path(input_dir)
        elif tiktok_url or effective_media is not None:
            resolved_data_dir = data_root / run_name

        media_context_path: Path | None = (
            preexisting_media_context_path
            if preexisting_media_context_path is not None
            else (resolved_data_dir / MEDIA_CONTEXT_FILENAME if resolved_data_dir is not None else None)
        )

        media_ai_label = getattr(self.media_analyzer, "display_name", "AI Media")

        # GIAI ĐOẠN 1 (NGỮ CẢNH MEDIA)
        t_stage1 = time.perf_counter()
        media_result: MediaAnalysisResult | None = None
        ran_stage1_inference = False
        stage1_status = "skipped"
        stage1_summary = "Không có media đầu vào"
        if run_media_analysis:
            # Ưu tiên nạp lại `media_context.json` có sẵn nếu người dùng không yêu cầu chạy lại.
            if media_context_path is not None and media_context_path.is_file() and not force_reanalyze_media:
                print(
                    f"[Giai đoạn 0 — Chuẩn bị dữ liệu] Đã nạp nội dung video/ảnh có sẵn từ {media_context_path} "
                    "(bỏ qua chạy lại AI Media)."
                )
                media_result = MediaAnalysisResult.load_json(media_context_path)
                stage1_status = "cached"
                stage1_summary = "Nạp ngữ cảnh có sẵn từ media_context.json"
            elif effective_media is not None:
                # Kiểm tra sẵn sàng của LLM (Ollama/Gemini) trước khi chạy suy luận GĐ 1.
                ok_m, reason_m = self.media_analyzer.check_ready()
                if not ok_m:
                    raise ConnectionError(reason_m)
                if getattr(getattr(self.media_analyzer, "llm_client", None), "fallback_used", False):
                    print(f"[Giai đoạn 1 — Auto AI] {reason_m}")
                media_ai_label = getattr(self.media_analyzer, "display_name", media_ai_label)
                print(f"[Giai đoạn 1] {media_ai_label} đang phân tích ngữ cảnh video/ảnh...")
                media_result = self.media_analyzer.analyze(
                    media_input=effective_media,
                    caption=effective_caption,
                    enable_audio=enable_audio,
                )
                media_ai_label = getattr(self.media_analyzer, "display_name", media_ai_label)
                ran_stage1_inference = True
                stage1_status = "completed"
                stage1_summary = f"{media_ai_label} + Whisper trích xuất ngữ cảnh mới"
                # Lưu kết quả ngữ cảnh ra `media_context.json` để các lần chạy sau tái sử dụng.
                if media_context_path is not None:
                    saved_ctx = media_result.save_json(media_context_path)
                    print(f"[Giai đoạn 0 — Chuẩn bị dữ liệu] Đã lưu ngữ cảnh video/ảnh vào {saved_ctx}")
            else:
                print("[Giai đoạn 1] Không có media đầu vào -> chạy thẳng trên bình luận.")
        elif effective_media is not None:
            print("[Giai đoạn 1] Bỏ qua phân tích media (run_media_analysis=False).")
            stage1_summary = "Bỏ qua theo cấu hình (run_media_analysis=False)"
        else:
            print("[Giai đoạn 1] Không có media đầu vào -> chạy thẳng trên bình luận.")

        # Giải phóng VRAM/RAM của Ollama và Whisper ngay sau GĐ 1 để nhường bộ nhớ cho GĐ 3.
        if unload_ollama_after_stage1 and ran_stage1_inference:
            self.media_analyzer.unload_ollama_model()
            self.media_analyzer.unload_whisper_model()

        stage1_dur = round(time.perf_counter() - t_stage1, 3)
        stage1_metrics: dict[str, Any] = {}
        if media_result is not None:
            stage1_metrics = {
                "loại": media_result.media_type,
                "khung hình": media_result.num_frames_used,
                "lời thoại": "Có" if bool(media_result.transcript.strip()) else "Không",
            }
        pipeline_stages.append(
            {
                "id": "GĐ 1",
                "title": f"Ngữ cảnh Media ({media_ai_label} + Whisper)",
                "status": stage1_status,
                "duration_sec": stage1_dur,
                "summary": stage1_summary,
                "metrics": stage1_metrics,
            }
        )

        # Dừng sớm sau GĐ 0–1 khi caller chỉ cần chuẩn bị gói dữ liệu và `media_context.json`.
        if prepare_only:
            print(
                f"[Giai đoạn 0 — Chuẩn bị dữ liệu] Hoàn tất chuẩn bị gói dữ liệu tại "
                f"{resolved_data_dir or (data_root / run_name)} (prepare_only=True)."
            )
            return {
                "run_name": run_name,
                "prepare_only": True,
                "data_dir": str(resolved_data_dir) if resolved_data_dir else None,
                "media_context_path": (
                    str(media_context_path)
                    if (media_context_path is not None and media_context_path.is_file())
                    else None
                ),
                "tiktok_metadata": tiktok_bundle.to_dict() if tiktok_bundle else None,
                "media_analysis": media_result.to_dict() if media_result else None,
            }

        # GIAI ĐOẠN 2 & 3 (KẾT QUẢ PHÂN TÍCH THỰC TẾ CỦA HỆ THỐNG)
        preprocessed: list[PreprocessedComment] = []
        metadata_rows: list[dict[str, Any]] = []
        analyzed: list[AnalyzedComment] = []
        timings: dict[str, float] = {}
        summary: dict[str, Any] | None = None
        keywords_tfidf: dict[str, list[dict[str, Any]]] = {}

        if effective_comments is not None:
            # Đọc file bình luận (CSV/JSON) và tách cột văn bản gốc kèm metadata từng dòng.
            df_comments = load_comments_dataframe(effective_comments)
            metadata_rows = df_comments.to_dict(orient="records")
            raw_texts = df_comments["comment"].tolist()

            # GĐ 2: lọc nhiễu, nhận diện VI/EN và đối chiếu độ liên quan với ngữ cảnh media.
            print(f"[Giai đoạn 2] Lọc nhiễu, nhận diện ngôn ngữ (VI/EN) & đối chiếu ngữ cảnh ({len(raw_texts)} bình luận)...")
            t_stage2 = time.perf_counter()
            preprocessed = self.text_preprocessor.process_batch(
                raw_texts,
                media_context=media_result,
            )
            noise_summary = self._build_noise_summary(preprocessed)
            stage2_dur = round(time.perf_counter() - t_stage2, 3)
            on_topic_cnt = sum(1 for p in preprocessed if p.is_valid and p.is_on_topic)
            pipeline_stages.append(
                {
                    "id": "GĐ 2",
                    "title": "Tiền xử lý NLP & Lọc nhiễu",
                    "status": "completed",
                    "duration_sec": stage2_dur,
                    "summary": f"Giữ {noise_summary['valid_comments']}/{noise_summary['total_raw_comments']} bình luận hợp lệ",
                    "metrics": {
                        "thô": noise_summary["total_raw_comments"],
                        "hợp lệ": noise_summary["valid_comments"],
                        "nhiễu": noise_summary["filtered_noise_count"],
                        "bám video": on_topic_cnt,
                    },
                }
            )
            print(
                f"  -> Hợp lệ: {noise_summary['valid_comments']} | "
                f"Đã lọc nhiễu: {noise_summary['filtered_noise_count']}"
            )

            # Chọn nhãn mô tả hiển thị đúng với chế độ `classical` hay `hybrid`.
            mode_label = (
                "Classical ML Ensemble + Từ điển & Luật (0% Deep Learning)"
                if getattr(self.comment_analyzer, "engine_mode", "hybrid") == "classical"
                else "Kiến trúc 3 tầng (Deep Learning + Classical ML Ensemble + Từ điển & Luật)"
            )
            print(f"[Giai đoạn 3] Đang chạy {mode_label} & Context Alignment...")
            # GĐ 3: phân tích cảm xúc song ngữ (VI/EN) và tổng hợp thống kê.
            t_stage3 = time.perf_counter()
            analyzed, timings = self.comment_analyzer.analyze_comments(
                preprocessed=preprocessed,
                metadata_rows=metadata_rows,
                media_result=media_result,
                show_progress=show_progress,
            )
            # Khử trùng lặp trong thống kê tỷ lệ nếu `deduplicate_stats=True`.
            summary = self.comment_analyzer.summarize(
                analyzed, deduplicate_stats=deduplicate_stats
            )

            # Trích xuất top từ khóa TF-IDF theo từng nhóm cực tính từ tập bình luận hợp lệ.
            valid_pre = [p for p in preprocessed if p.is_valid]
            valid_pols = [a.polarity_label for a in analyzed]
            valid_segmented = [a.segmented_text or a.cleaned_text for a in analyzed]
            keywords_tfidf = extract_keywords_tfidf(
                valid_pre,
                valid_pols,
                top_k=10,
                segmented_texts=valid_segmented,
                preprocessed_comments=valid_pre,
            )
            stage3_dur = round(time.perf_counter() - t_stage3, 3)
            pol_c = (summary or {}).get("polarity_counts") or {}
            pipeline_stages.append(
                {
                    "id": "GĐ 3",
                    "title": "Phân tích Cảm xúc Song ngữ",
                    "status": "completed",
                    "duration_sec": stage3_dur,
                    "summary": (
                        f"Xu hướng: {(summary or {}).get('overall_tendency', '—')} "
                        f"(POS {pol_c.get('POS', 0)} / NEU {pol_c.get('NEU', 0)} / NEG {pol_c.get('NEG', 0)})"
                    ),
                    "metrics": {
                        "chế độ": getattr(self.comment_analyzer, "engine_mode", "hybrid"),
                        "mô hình": "Đầy đủ" if effective_full_models else "Core Ensemble",
                        "tổng câu": len(analyzed),
                    },
                }
            )
        else:
            # Không có file bình luận: ghi nhận thống kê rỗng và đánh dấu bỏ qua GĐ 2–3.
            noise_summary = self._build_noise_summary([])
            pipeline_stages.append(
                {
                    "id": "GĐ 2",
                    "title": "Tiền xử lý NLP & Lọc nhiễu",
                    "status": "skipped",
                    "duration_sec": 0.0,
                    "summary": "Không có file bình luận",
                    "metrics": {},
                }
            )
            pipeline_stages.append(
                {
                    "id": "GĐ 3",
                    "title": "Phân tích Cảm xúc Song ngữ",
                    "status": "skipped",
                    "duration_sec": 0.0,
                    "summary": "Không có bình luận để phân tích",
                    "metrics": {},
                }
            )

        # GIAI ĐOẠN 4 (AI ĐỐI CHIẾU & SO SÁNH ĐỘC LẬP — TẮT MẶC ĐỊNH; KHÔNG SỬA KẾT QUẢ GĐ 3)
        audits: list[GemmaAuditItem] = []
        ai_verdict: dict[str, Any] | None = None
        # Chỉ chấp nhận phạm vi `all` hoặc `uncertain`; giá trị lạ quy về `uncertain`.
        scope_norm = str(audit_scope or "uncertain").strip().lower()
        if scope_norm not in {"all", "uncertain"}:
            scope_norm = "uncertain"

        active_audit_provider = getattr(self.ai_auditor, "active_provider", "local")
        audit_ai_label = getattr(self.ai_auditor, "display_name", "Gemma 4 E2B")
        audit_fallback = bool(getattr(getattr(self.ai_auditor, "llm_client", None), "fallback_used", False))
        # Theo dõi trạng thái chi tiết của GĐ 4 để đưa vào `report.json` và `report.html`.
        ai_audit_status: dict[str, Any] = {
            "requested": bool(run_ai_audit),
            "scope": scope_norm,
            "active_provider": active_audit_provider,
            "fallback_used": audit_fallback,
            "model": getattr(self.ai_auditor, "model_name", DEFAULT_OLLAMA_MODEL),
            "display_name": audit_ai_label,
            "ready": None,
            "ollama_ready": None,
            "selected_count": 0,
            "audited_count": 0,
            "total_comments": len(analyzed),
            "message": "",
        }
        t_stage4 = time.perf_counter()
        stage4_status = "skipped"
        if analyzed and run_ai_audit:
            # Kiểm tra khả năng kết nối Ollama/Gemini (có thể tự chuyển fallback).
            ok, reason = self.ai_auditor.check_ready()
            active_audit_provider = getattr(self.ai_auditor, "active_provider", active_audit_provider)
            audit_ai_label = getattr(self.ai_auditor, "display_name", audit_ai_label)
            audit_fallback = bool(getattr(getattr(self.ai_auditor, "llm_client", None), "fallback_used", False))
            ai_audit_status["active_provider"] = active_audit_provider
            ai_audit_status["fallback_used"] = audit_fallback
            ai_audit_status["model"] = getattr(self.ai_auditor, "model_name", DEFAULT_OLLAMA_MODEL)
            ai_audit_status["display_name"] = audit_ai_label
            ai_audit_status["ready"] = ok
            ai_audit_status["ollama_ready"] = ok if active_audit_provider == "local" else None
            if not ok:
                # Ghi nhận lỗi kết nối nhưng vẫn cho pipeline tiếp tục xuất kết quả GĐ 3.
                print(f"[Cảnh báo Giai đoạn 4] {reason}")
                ai_audit_status["message"] = reason
                stage4_status = "failed"
            else:
                if audit_fallback:
                    print(f"[Giai đoạn 4 — Auto AI] {reason}")

                # Chọn danh sách chỉ số cần đối chiếu theo phạm vi `uncertain` hoặc `all`.
                if scope_norm == "uncertain":
                    target_indices = _select_smart_audit_indices(analyzed, audit_limit=audit_limit)
                else:
                    target_indices = list(range(len(analyzed)))
                    if audit_limit is not None and audit_limit > 0:
                        target_indices = target_indices[:audit_limit]

                # Khởi tạo mảng `audits` đủ độ dài `analyzed` để khớp chỉ số 1-1 khi gọi `build_model_comparison`.
                audits = [
                    GemmaAuditItem(
                        comment_index=i,
                        gemma_audited=False,
                        gemma_polarity="",
                        gemma_emotion="",
                        gemma_emotion_vi="",
                        gemma_is_sarcasm=False,
                        gemma_agrees_polarity=None,
                        gemma_agrees_emotion=None,
                        gemma_reason="",
                    )
                    for i in range(len(analyzed))
                ]

                ai_audit_status["selected_count"] = len(target_indices)
                if target_indices:
                    target_subset = [analyzed[i] for i in target_indices]
                    print(
                        f"[Giai đoạn 4] {audit_ai_label} đang đối chiếu độc lập {len(target_subset)}/{len(analyzed)} "
                        f"bình luận (phạm vi: {scope_norm}, chỉ so sánh — giữ nguyên kết quả GĐ 3)..."
                    )
                    t_aud = time.perf_counter()
                    # Lưu cache đối chiếu AI ngay trong thư mục dữ liệu bài đăng để tiết kiệm lượt gọi LLM.
                    cache_dir = Path(input_dir) if input_dir else resolved_data_dir
                    audit_cache_path = (
                        (cache_dir / "audit_cache.json")
                        if (use_audit_cache and cache_dir is not None)
                        else None
                    )
                    subset_audits = self.ai_auditor.audit_comments(
                        analyzed=target_subset,
                        media_result=media_result,
                        audit_limit=None,
                        audit_scope="all",
                        show_progress=show_progress,
                        cache_path=audit_cache_path,
                        use_cache=use_audit_cache,
                    )
                    # Ánh xạ ngược chỉ số cục bộ của `target_subset` về chỉ số gốc trong `analyzed`.
                    for local_idx, g_item in enumerate(subset_audits):
                        orig_idx = target_indices[local_idx]
                        g_item.comment_index = orig_idx
                        audits[orig_idx] = g_item

                    timings["gemma_audit_sec"] = round(time.perf_counter() - t_aud, 3)
                    # Đồng bộ lại thông tin provider/model sau khi gọi audit phòng trường hợp có fallback giữa chừng.
                    active_audit_provider = getattr(self.ai_auditor, "active_provider", active_audit_provider)
                    audit_ai_label = getattr(self.ai_auditor, "display_name", audit_ai_label)
                    audit_fallback = bool(getattr(getattr(self.ai_auditor, "llm_client", None), "fallback_used", False))
                    ai_audit_status["active_provider"] = active_audit_provider
                    ai_audit_status["fallback_used"] = audit_fallback
                    ai_audit_status["model"] = getattr(self.ai_auditor, "model_name", DEFAULT_OLLAMA_MODEL)
                    ai_audit_status["display_name"] = audit_ai_label
                    audited_cnt = sum(1 for g in audits if g.gemma_audited)
                    ai_audit_status["audited_count"] = audited_cnt
                    if audited_cnt == 0:
                        ai_audit_status["message"] = (
                            f"Không thể đối chiếu bình luận nào trong {len(target_indices)} bình luận đã chọn "
                            "(có thể do lỗi kết nối, hết thời gian chờ hoặc phản hồi AI không hợp lệ)."
                        )
                        stage4_status = "failed"
                        print(f"[Cảnh báo Giai đoạn 4] {ai_audit_status['message']}")
                    else:
                        ai_audit_status["message"] = (
                            f"Đã đối chiếu độc lập {audited_cnt}/{len(analyzed)} bình luận "
                            f"(phạm vi: {scope_norm}, giữ nguyên kết quả thực tế GĐ 3)."
                        )
                        stage4_status = "completed"
                else:
                    ai_audit_status["message"] = "Không phát hiện bình luận rủi ro cao cần đối chiếu."
                    stage4_status = "completed"
        elif analyzed and not run_ai_audit:
            ai_audit_status["message"] = (
                "Đã tắt Giai đoạn 4 theo lựa chọn người dùng (run_ai_audit=False)."
            )
            print("[Giai đoạn 4] Đã bỏ qua thẩm định AI theo tùy chọn người dùng (run_ai_audit=False).")
        else:
            ai_audit_status["message"] = "Không có bình luận hợp lệ để thẩm định."

        # Tính bảng so sánh phân bố và độ đồng thuận giữa các mô hình GĐ 3 (kèm đối chiếu AI nếu có).
        model_comparison = build_model_comparison(
            analyzed=analyzed,
            audits=audits,
            timings=timings,
            full_models=effective_full_models,
            ai_auditor_label=audit_ai_label,
        )

        # Chỉ sinh nhận xét tổng quan GĐ 4 khi có ít nhất một bình luận được AI thẩm định thành công.
        if analyzed and run_ai_audit and any(g.gemma_audited for g in audits):
            ai_verdict = self.ai_auditor.generate_overall_verdict(
                analyzed=analyzed,
                audits=audits,
                model_comparison=model_comparison.get("polarity_models") or [],
                media_result=media_result,
            )

        stage4_dur = round(time.perf_counter() - t_stage4, 3)
        pipeline_stages.append(
            {
                "id": "GĐ 4",
                "title": f"AI Đối chiếu So sánh ({audit_ai_label})",
                "status": stage4_status,
                "duration_sec": stage4_dur if stage4_status != "skipped" else 0.0,
                "summary": ai_audit_status["message"],
                "metrics": {
                    "nguồn": active_audit_provider,
                    "phạm vi": scope_norm,
                    "đã đối chiếu": ai_audit_status["audited_count"],
                },
            }
        )

        # Gom thông tin provider/model của GĐ 1 và GĐ 4 vào cấu trúc báo cáo.
        media_active_provider = getattr(self.media_analyzer, "active_provider", "local")
        media_fallback = bool(getattr(getattr(self.media_analyzer, "llm_client", None), "fallback_used", False))
        ai_config: dict[str, Any] = {
            "active_provider": active_audit_provider,
            "fallback_used": bool(media_fallback or audit_fallback),
            "media_active_provider": media_active_provider,
            "media_model": getattr(self.media_analyzer, "model_name", DEFAULT_OLLAMA_MODEL),
            "media_display_name": media_ai_label,
            "audit_active_provider": active_audit_provider,
            "audit_model": getattr(self.ai_auditor, "model_name", DEFAULT_OLLAMA_MODEL),
            "audit_display_name": audit_ai_label,
        }

        # Khởi tạo từ điển báo cáo dùng chung cho vẽ biểu đồ, sinh HTML và ghi JSON.
        report: dict[str, Any] = {
            "run_name": run_name,
            "total_duration_sec": round(time.perf_counter() - t_pipeline_start, 3),
            "runtime_profile": runtime_profile.to_dict(),
            "ai_config": ai_config,
            "pipeline_stages": pipeline_stages,
            "tiktok_metadata": tiktok_bundle.to_dict() if tiktok_bundle else None,
            "media_analysis": media_result.to_dict() if media_result else None,
            "noise_filter_summary": noise_summary,
            "keywords_tfidf": keywords_tfidf,
            "sentiment_summary": summary,
            "model_comparison": model_comparison,
            "ai_audit_verdict": ai_verdict,
            "ai_audit_status": ai_audit_status,
        }

        # GIAI ĐOẠN 5 (XUẤT KẾT QUẢ CSV/PNG/HTML & GHI REPORT.JSON SAU CÙNG)
        t_stage5 = time.perf_counter()
        exported: dict[str, str] = {}
        stage5_entry: dict[str, Any] = {
            "id": "GĐ 5",
            "title": "Xuất kết quả & Trực quan hóa",
            "status": "skipped",
            "duration_sec": 0.0,
            "summary": "Không có thư mục xuất báo cáo",
            "metrics": {},
        }
        pipeline_stages.append(stage5_entry)

        has_valid_stats = summary is not None and summary.get("total_valid_comments", 0) > 0
        if out_path is not None:
            # Ghi 4 tệp CSV trước; hoãn `report.json` để có đủ đường dẫn PNG/HTML và tổng thời gian.
            exported = self._export_outputs(
                out_path=out_path,
                report=report,
                preprocessed=preprocessed,
                metadata_rows=metadata_rows,
                analyzed=analyzed,
                audits=audits,
                full_models=effective_full_models,
                write_report_json=False,
            )
            # Chỉ vẽ các dashboard PNG khi có ít nhất một bình luận hợp lệ để tránh biểu đồ rỗng.
            if has_valid_stats:
                ov_path = out_path / "dashboard_overview.png"
                fig_ov = plot_overview_dashboard(report, save_path=ov_path)
                plt.close(fig_ov)
                exported["dashboard_overview_png"] = str(ov_path)

                mod_path = out_path / "dashboard_models.png"
                fig_mod = plot_models_dashboard(report, save_path=mod_path)
                plt.close(fig_mod)
                exported["dashboard_models_png"] = str(mod_path)

                if save_chart:
                    chart_path = Path(save_chart)
                    fig_sent = plot_sentiment_dashboard(report, save_path=chart_path)
                    plt.close(fig_sent)
                    exported["sentiment_dashboard_png"] = str(chart_path)
            elif save_chart:
                print("[Cảnh báo Giai đoạn 5] Không có bình luận hợp lệ để vẽ --save-chart.")

            # Cập nhật sơ bộ thời lượng GĐ 5 trước khi nhúng vào báo cáo HTML.
            stage5_entry["status"] = "completed"
            stage5_entry["duration_sec"] = round(time.perf_counter() - t_stage5, 3)
            stage5_entry["summary"] = f"Đã xuất {len(exported) + 2} tệp CSV/PNG/HTML/JSON"
            report["total_duration_sec"] = round(time.perf_counter() - t_pipeline_start, 3)

            # Sinh báo cáo HTML tương tác kèm dữ liệu bình luận và kết quả đối chiếu AI.
            html_path = out_path / "report.html"
            generate_html_report(
                report=report,
                preprocessed=preprocessed,
                analyzed=analyzed,
                audits=audits,
                save_path=html_path,
            )
            exported["report_html"] = str(html_path)

            # Chốt danh sách file xuất, tổng thời gian thực tế rồi ghi `report.json` cuối cùng.
            report_file = out_path / "report.json"
            exported["report_json"] = str(report_file)
            stage5_entry["duration_sec"] = round(time.perf_counter() - t_stage5, 3)
            stage5_entry["summary"] = f"Đã xuất {len(exported)} tệp kết quả vào {out_path.name}"
            stage5_entry["metrics"] = {"số tệp": len(exported)}
            report["total_duration_sec"] = round(time.perf_counter() - t_pipeline_start, 3)
            report["exported_files"] = exported

            with report_file.open("w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
        elif save_chart:
            # Trường hợp `output_dir=None` nhưng caller vẫn yêu cầu lưu riêng file biểu đồ.
            if has_valid_stats:
                chart_path = Path(save_chart)
                fig_sent = plot_sentiment_dashboard(report, save_path=chart_path)
                plt.close(fig_sent)
                exported["sentiment_dashboard_png"] = str(chart_path)
                stage5_entry["status"] = "completed"
                stage5_entry["duration_sec"] = round(time.perf_counter() - t_stage5, 3)
                stage5_entry["summary"] = f"Đã lưu biểu đồ {chart_path.name}"
                stage5_entry["metrics"] = {"số tệp": len(exported)}
                report["exported_files"] = exported
            report["total_duration_sec"] = round(time.perf_counter() - t_pipeline_start, 3)

        return report


def _build_arg_parser() -> argparse.ArgumentParser:
    """Xây dựng bộ phân tích tham số dòng lệnh cho pipeline phân tích cảm xúc TikTok.

    Returns:
        Đối tượng `ArgumentParser` đã đăng ký đầy đủ cờ GĐ 0–5, mô hình và đường dẫn xuất.
    """
    parser = argparse.ArgumentParser(
        description="Hệ thống Sentiment Analysis TikTok Song ngữ (VI/EN): Kiến trúc 3 tầng (Deep Learning + Classical ML Ensemble + Từ điển & Luật)."
    )
    # Nguồn dữ liệu đầu vào (GĐ 0).
    parser.add_argument("--url", default=None, help="Link video/bài viết TikTok.")
    parser.add_argument(
        "--input-dir",
        default=None,
        help="Thư mục cục bộ chứa sẵn file comment/media/media_context.json (vd: data/<post_id>).",
    )
    # Cờ điều khiển GĐ 1 (âm thanh Whisper, bỏ qua/chạy lại phân tích media, dừng sớm prepare_only).
    parser.add_argument("--no-audio", action="store_true", help="Bỏ qua tách và nhận dạng giọng nói.")
    parser.add_argument(
        "--skip-media",
        action="store_true",
        help="Bỏ qua Giai đoạn 1 (không chạy AI đọc video/ảnh).",
    )
    parser.add_argument(
        "--reanalyze-media",
        action="store_true",
        help="Buộc chạy lại AI Media + Whisper ngay cả khi đã có sẵn data/<post_id>/media_context.json.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Chỉ chạy Giai đoạn 0 — Chuẩn bị dữ liệu (lưu media, comments, media_context.json vào data/<post_id>/) rồi dừng.",
    )
    # Nhóm cờ loại trừ lẫn nhau để bật/tắt GĐ 4 (mặc định tắt).
    audit_group = parser.add_mutually_exclusive_group()
    audit_group.add_argument(
        "--ai-audit",
        dest="run_ai_audit",
        action="store_true",
        help="Bật Giai đoạn 4 (dùng AI đối chiếu và so sánh độc lập, không thay đổi kết quả GĐ 3).",
    )
    audit_group.add_argument(
        "--no-ai-audit",
        "--skip-audit",
        dest="run_ai_audit",
        action="store_false",
        help="Tắt Giai đoạn 4 (mặc định tắt — bỏ qua bước đối chiếu AI).",
    )
    parser.set_defaults(run_ai_audit=False)
    parser.add_argument("--audit-limit", type=int, default=None, help="Giới hạn số comment đối chiếu.")
    parser.add_argument(
        "--audit-scope",
        default="uncertain",
        choices=["all", "uncertain"],
        help="Phạm vi Giai đoạn 4 khi bật: uncertain (mặc định — lọc các ca bất đồng/mỉa mai/top like) hoặc all (toàn bộ).",
    )
    parser.add_argument(
        "--no-audit-cache",
        dest="use_audit_cache",
        action="store_false",
        help="Tắt đọc/ghi cache thẩm định AI (audit_cache.json) trong thư mục dữ liệu.",
    )
    parser.set_defaults(use_audit_cache=True)
    # Tham số thu thập bình luận TikTok qua Playwright.
    parser.add_argument("--max-comments", type=int, default=500, help="Số comment tối đa khi crawl.")
    parser.add_argument("--no-replies", action="store_true", help="Không thu thập bình luận trả lời (reply).")
    parser.add_argument(
        "--max-replies-per-comment",
        type=int,
        default=3,
        help="Giới hạn số reply tối đa cho mỗi bình luận chính (mặc định: 3).",
    )
    parser.add_argument("--headless-crawl", action="store_true", help="Crawl ẩn trình duyệt.")
    parser.add_argument("--no-crawl-pause", action="store_true", help="Không tạm dừng nhấn Enter.")
    parser.add_argument(
        "--browser-profile",
        default=None,
        help="Thư mục lưu profile/cookie trình duyệt khi crawl TikTok (mặc định dùng .browser_profile/tiktok_edge).",
    )
    parser.add_argument(
        "--no-browser-profile",
        action="store_true",
        help="Không lưu cookie/profile trình duyệt khi crawl (chạy phiên tạm thời).",
    )
    # Nhóm cờ chọn loại trừ hay giữ bình luận trùng lặp trong thống kê tỷ lệ cảm xúc.
    dedup_group = parser.add_mutually_exclusive_group()
    dedup_group.add_argument(
        "--deduplicate-stats",
        dest="deduplicate_stats",
        action="store_true",
        help="Loại bình luận trùng lặp khỏi thống kê tỷ lệ cảm xúc (mặc định).",
    )
    dedup_group.add_argument(
        "--include-duplicates",
        dest="deduplicate_stats",
        action="store_false",
        help="Tính cả bình luận trùng lặp vào thống kê tỷ lệ cảm xúc.",
    )
    parser.set_defaults(deduplicate_stats=True)
    # Cấu hình GĐ 3 (chế độ hybrid/classical, mô hình mở rộng, huấn luyện lại ML, thiết bị DL).
    parser.add_argument(
        "--engine",
        default="hybrid",
        choices=["hybrid", "classical", "1", "2"],
        help="Chế độ Giai đoạn 3: 1/classical (Classical ML Ensemble + Từ điển & Luật) hoặc 2/hybrid (mặc định: Deep Learning + Classical ML Ensemble + Từ điển & Luật).",
    )
    parser.add_argument(
        "--full-models",
        action="store_true",
        help="Chạy và xuất đầy đủ tất cả mô hình Classical ML mở rộng (mặc định chỉ chạy Core Ensemble để gọn và nhanh).",
    )
    parser.add_argument(
        "--retrain-ml",
        action="store_true",
        help="Huấn luyện lại cụm mô hình Classical ML (VI & EN) trước khi chạy.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "mps", "cpu", "cpu_int8"],
        help="Thiết bị chạy Deep Learning (mặc định: auto — tự phát hiện CUDA/MPS/CPU).",
    )
    parser.add_argument(
        "--cpu-quantize",
        action="store_true",
        help="Bật lượng tử hóa INT8 cho mô hình Transformer khi chạy trên CPU.",
    )
    parser.add_argument(
        "--min-dl-lang-count",
        type=int,
        default=5,
        help="Số bình luận tối thiểu theo từng ngôn ngữ (VI/EN) để kích hoạt Deep Learning (mặc định: 5).",
    )
    # Cấu hình LLM (Ollama cục bộ / Gemini dự phòng) và tên từng checkpoint mô hình.
    parser.add_argument(
        "--gemini-model",
        default=None,
        help=f"Tên model Google Gemini dự phòng khi Local Ollama không chạy (mặc định đọc GEMINI_MODEL từ .env hoặc {DEFAULT_GEMINI_MODEL}).",
    )
    parser.add_argument(
        "--env-file",
        default=None,
        help="Đường dẫn tới tệp .env chứa GEMINI_API_KEY (mặc định tự tìm .env ở thư mục dự án).",
    )
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--visobert-model", default=DEFAULT_VISOBERT_MODEL)
    parser.add_argument("--phobert-model", default=DEFAULT_PHOBERT_SENTIMENT_MODEL)
    parser.add_argument("--emotion-model", default=DEFAULT_PHOBERT_EMOTION_MODEL)
    parser.add_argument("--en-sentiment-model", default=DEFAULT_EN_SENTIMENT_MODEL)
    parser.add_argument("--en-emotion-model", default=DEFAULT_EN_EMOTION_MODEL)
    parser.add_argument("--whisper-model", default="small")
    # Tham số lấy mẫu khung hình video và ngưỡng OCR 2 lượt cho Photo Mode ở GĐ 1.
    parser.add_argument(
        "--max-frames",
        default="auto",
        help="Số khung hình tách từ video ở GĐ 1: 'auto' (mặc định: 8–16 Local / 8–24 Gemini theo thời lượng & lời thoại) hoặc nhập số nguyên dương cố định.",
    )
    parser.add_argument(
        "--video-frame-size",
        type=int,
        default=512,
        help="Kích thước cạnh tối đa (px) cho khung hình video ở GĐ 1 (mặc định: 512; Local tự hạ xuống 448 khi >= 16 khung).",
    )
    parser.add_argument(
        "--slideshow-two-pass-threshold",
        type=int,
        default=8,
        help="Ngưỡng số ảnh tối đa của Photo Mode trước khi bật chế độ đọc OCR 2-pass theo lô 4 ảnh (mặc định: 8).",
    )
    # Đường dẫn thư mục dữ liệu thô, thư mục xuất kết quả và ảnh dashboard tùy chọn.
    parser.add_argument("--data-dir", default="data", help="Thư mục lưu dữ liệu thô thu thập.")
    parser.add_argument("--output", default="outputs", help="Thư mục lưu kết quả cuối sau xử lý.")
    parser.add_argument("--save-chart", default=None, help="Đường dẫn lưu riêng file dashboard (tùy chọn).")
    return parser


def main() -> None:
    """Điểm vào CLI: khởi tạo các bộ phân tích, chạy pipeline và in báo cáo tóm tắt ra màn hình."""
    parser = _build_arg_parser()
    args = parser.parse_args()

    # Chuẩn hóa chế độ GĐ 3 và cấu hình phần cứng/luồng CPU ngay từ đầu.
    engine_mode = normalize_engine_mode(args.engine)
    runtime_profile = detect_runtime_profile(
        requested_device=args.device,
        cpu_quantize=args.cpu_quantize,
    )
    apply_cpu_thread_settings(runtime_profile)

    # Dùng chung `LLMClient` giữa `MediaAnalyzer` (GĐ 1) và `GemmaAuditor` (GĐ 4).
    shared_llm_client = LLMClient(
        ollama_url=args.ollama_url,
        model_name=args.ollama_model,
        gemini_model=args.gemini_model,
        env_path=args.env_file,
    )
    analyzer = MediaAnalyzer(
        ollama_url=args.ollama_url,
        model_name=args.ollama_model,
        whisper_model=args.whisper_model,
        whisper_device=runtime_profile.whisper_device,
        whisper_compute_type=runtime_profile.whisper_compute_type,
        whisper_beam_size=runtime_profile.whisper_beam_size,
        max_frames=args.max_frames,
        video_frame_size=args.video_frame_size,
        slideshow_two_pass_threshold=args.slideshow_two_pass_threshold,
        gemini_model=args.gemini_model,
        env_path=args.env_file,
        llm_client=shared_llm_client,
    )
    # Khởi tạo bộ phân tích cảm xúc song ngữ GĐ 3 với các checkpoint đã chọn qua CLI.
    comment_analyzer = CommentAnalyzer(
        visobert_model=args.visobert_model,
        phobert_sentiment_model=args.phobert_model,
        phobert_emotion_model=args.emotion_model,
        en_sentiment_model=args.en_sentiment_model,
        en_emotion_model=args.en_emotion_model,
        engine_mode=engine_mode,
        full_models=args.full_models,
        device=args.device,
        cpu_quantize=args.cpu_quantize,
        min_dl_lang_count=args.min_dl_lang_count,
        runtime_profile=runtime_profile,
    )
    # Huấn luyện lại cụm Classical ML VI/EN trước khi phân tích nếu bật `--retrain-ml`.
    if args.retrain_ml:
        comment_analyzer.classical_suite.load_or_train("vi", force_retrain=True)
        comment_analyzer.classical_suite.load_or_train("en", force_retrain=True)
    auditor = GemmaAuditor(
        ollama_url=args.ollama_url,
        model_name=args.ollama_model,
        gemini_model=args.gemini_model,
        env_path=args.env_file,
        llm_client=shared_llm_client,
    )
    pipeline = SentimentPipeline(
        media_analyzer=analyzer,
        comment_analyzer=comment_analyzer,
        ai_auditor=auditor,
        runtime_profile=runtime_profile,
        llm_client=shared_llm_client,
    )

    # Thực thi pipeline với đầy đủ cờ người dùng truyền vào.
    report = pipeline.run(
        tiktok_url=args.url,
        input_dir=args.input_dir,
        enable_audio=not args.no_audio,
        run_media_analysis=not args.skip_media,
        force_reanalyze_media=args.reanalyze_media,
        prepare_only=args.prepare_only,
        run_ai_audit=args.run_ai_audit,
        audit_limit=args.audit_limit,
        audit_scope=args.audit_scope,
        use_audit_cache=args.use_audit_cache,
        engine_mode=engine_mode,
        full_models=args.full_models,
        max_comments=args.max_comments,
        include_replies=not args.no_replies,
        max_replies_per_comment=args.max_replies_per_comment,
        crawl_headless=args.headless_crawl,
        crawl_interactive_pause=not args.no_crawl_pause,
        crawl_user_data_dir=args.browser_profile,
        crawl_use_persistent_profile=not args.no_browser_profile,
        deduplicate_stats=args.deduplicate_stats,
        data_dir=args.data_dir,
        output_dir=args.output,
        save_chart=args.save_chart,
    )

    # In thông báo ngắn và thoát sớm khi chạy chế độ `--prepare-only`.
    if report.get("prepare_only"):
        print("\n=== HOÀN TẤT GIAI ĐOẠN 0 — CHUẨN BỊ DỮ LIỆU ===")
        print(f"- Thư mục dữ liệu : {report.get('data_dir')}")
        print(f"- Media context   : {report.get('media_context_path')}")
        return

    # In bảng tiến trình và thời gian từng giai đoạn.
    if report.get("pipeline_stages"):
        print(f"\n=== TIẾN TRÌNH PIPELINE (Tổng: {report.get('total_duration_sec', 0)}s) ===")
        df_stages = pd.DataFrame(
            [
                {
                    "Giai đoạn": f"{st['id']} — {st['title']}",
                    "Trạng thái": st["status"],
                    "Thời gian (s)": st["duration_sec"],
                    "Tóm tắt": st["summary"],
                }
                for st in report["pipeline_stages"]
            ]
        )
        print(df_stages.to_string(index=False))

    # In tóm tắt ngữ cảnh media GĐ 1 nếu có.
    print("\n=== KẾT QUẢ PHÂN TÍCH ===")
    if report["media_analysis"]:
        m = report["media_analysis"]
        print(f"- Chủ đề chính : {m['chu_de_chinh']}")
        print(f"- Mục đích     : {m['muc_dich_chinh']}")
        print(f"- Quan điểm    : {m['quan_diem_noi_dung']}")
        print(f"- Sắc thái bài : {m['sac_thai_noi_dung']}")
        print(f"- Đối tượng    : {', '.join(m['doi_tuong_chinh'])}")
        print(f"- Tóm tắt      : {m['tom_tat_ngan']}")

    # In thống kê lọc nhiễu GĐ 2.
    nf = report["noise_filter_summary"]
    print("\n=== LỌC NHIỄU BÌNH LUẬN ===")
    print(
        f"- Tổng thô: {nf['total_raw_comments']} | Hợp lệ: {nf['valid_comments']} | "
        f"Đã lọc: {nf['filtered_noise_count']} | Trùng lặp: {nf['duplicate_valid_count']}"
    )
    if nf["filter_reasons"]:
        print(f"- Chi tiết lý do lọc: {nf['filter_reasons']}")

    # In thống kê cảm xúc đa tầng và nhóm bám sát chủ đề video nếu có.
    if report["sentiment_summary"]:
        s = report["sentiment_summary"]
        print("\n=== THỐNG KÊ ĐA TẦNG (SONG NGỮ VI/EN) ===")
        print(f"- Ngôn ngữ     : {s['language_counts']}")
        print(f"- Polarity     : {s['polarity_counts']} | Tỷ lệ (%): {s['polarity_percentages']}")
        print(f"- Xu hướng     : {s['overall_tendency']}")
        print(
            f"- Điểm cực tính TB: {s['avg_polarity_score']} [-1..+1] | "
            f"Độ tự tin TB: {s['avg_confidence']}"
        )
        print(f"- 7 Cảm xúc (%): {s['emotion_percentages']}")
        if s.get("on_topic_summary"):
            ot = s["on_topic_summary"]
            print(
                f"- Bám sát video : {ot['on_topic_count']}/{s['total_valid_comments']} "
                f"({ot['on_topic_pct']}%) | Trung bình liên quan: {ot['avg_context_relevance']} | "
                f"Polarity nhóm bám sát: {ot['on_topic_polarity_percentages']}"
            )

    # In bảng so sánh mô hình (chỉ giữ các cột có dữ liệu khác NaN).
    comp = report.get("model_comparison") or {}
    if comp.get("polarity_models"):
        print("\n=== SO SÁNH CÁC MÔ HÌNH ===")
        df_comp = pd.DataFrame(comp["polarity_models"])
        cols = [
            c
            for c in [
                "model",
                "family",
                "pos_pct",
                "neu_pct",
                "neg_pct",
                "agreement_vs_ai_pct",
                "macro_f1_vs_ai",
                "agreement_vs_gemma_pct",
                "macro_f1_vs_gemma",
            ]
            if c in df_comp.columns and df_comp[c].notna().any()
        ]
        print(df_comp[cols].to_string(index=False))

    # In nhận xét đối chiếu GĐ 4 hoặc thông báo lỗi nếu người dùng có bật `--ai-audit`.
    audit_display_name = (report.get("ai_audit_status") or {}).get("display_name") or "AI Audit"
    if report.get("ai_audit_verdict"):
        v = report["ai_audit_verdict"]
        print(f"\n=== ĐỐI CHIẾU & SO SÁNH ĐẦU RA ({audit_display_name.upper()}) ===")
        print(f"- Đánh giá chung : {v.get('accuracy_verdict')} | Tốt nhất: {v.get('best_model')}")
        print(
            f"- Tỷ lệ mỉa mai  : {v.get('sarcasm_rate_pct')}% "
            f"({v.get('sarcasm_detected_count')}/{v.get('audited_count')})"
        )
        print(f"- Nhận xét       : {v.get('summary_vi')}")
    elif (report.get("ai_audit_status") or {}).get("requested"):
        st = report["ai_audit_status"]
        print(f"\n=== ĐỐI CHIẾU & SO SÁNH ĐẦU RA ({audit_display_name.upper()}) ===")
        print(f"- Trạng thái     : Không thực hiện được ({st.get('message')})")

    # Liệt kê đường dẫn tất cả tệp đã xuất ra đĩa.
    if report.get("exported_files"):
        print("\n=== FILE ĐÃ XUẤT ===")
        for k, v in report["exported_files"].items():
            print(f"- {k}: {v}")


if __name__ == "__main__":
    main()