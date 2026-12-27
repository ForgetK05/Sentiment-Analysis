"""Giao diện công khai (public API) của package `src` với cơ chế lazy import.

Module dùng bảng ánh xạ `_EXPORT_MAP` kết hợp hàm `__getattr__` để chỉ nạp
các module con khi thuộc tính tương ứng thực sự được truy cập, tránh kéo theo
PyTorch, Transformers hay Matplotlib ngay lúc `import src`. Khối `TYPE_CHECKING`
giữ đầy đủ chữ ký kiểu cho công cụ kiểm tra tĩnh và IDE.
"""

from __future__ import annotations

# Import kiểu chỉ phục vụ phân tích tĩnh, không chạy lúc runtime
from typing import TYPE_CHECKING, Any

# Khai báo lại symbol theo từng nhóm chức năng cho bộ kiểm tra kiểu (mypy/pyright)
if TYPE_CHECKING:
    # Nhóm Ingestion: thu thập bài đăng, tải media và đọc bình luận TikTok
    from src.ingestion import (
        TikTokMediaBundle,
        collect_tiktok_post,
        extract_hashtags,
        extract_post_id,
        load_comments_dataframe,
    )
    # Nhóm Models: từ điển song ngữ, classical ML, transformer, phân tích media và kiểm định LLM
    from src.models import (
        DEFAULT_EN_EMOTION_MODEL,
        DEFAULT_EN_SENTIMENT_MODEL,
        DEFAULT_PHOBERT_EMOTION_MODEL,
        DEFAULT_PHOBERT_SENTIMENT_MODEL,
        DEFAULT_VISOBERT_MODEL,
        EMOTION_LABELS,
        EMOTION_VI_MAP,
        LABEL_VI_MAP,
        AnalyzedComment,
        BilingualLexiconScorer,
        ClassicalMLSuite,
        CommentAnalyzer,
        GemmaAuditItem,
        GemmaAuditor,
        MediaAnalysisResult,
        MediaAnalyzer,
        build_model_comparison,
        compute_polarity_score,
    )
    # Nhóm Pipeline: điều phối toàn bộ luồng phân tích và định dạng bảng kết quả
    from src.pipeline import (
        SentimentPipeline,
        build_detailed_model_outputs_df,
        format_final_results_df,
        resolve_local_input_dir,
    )
    # Nhóm Preprocessing: làm sạch văn bản, nhận diện ngôn ngữ và trích từ khóa TF-IDF
    from src.preprocessing import (
        PreprocessedComment,
        TextPreprocessor,
        clean_comment_text,
        detect_language,
        extract_keywords_tfidf,
    )
    # Nhóm HTML Report: xuất báo cáo HTML tương tác độc lập
    from src.report_html import generate_html_report
    # Nhóm Runtime Profile: dò cấu hình phần cứng và áp dụng giới hạn luồng CPU
    from src.runtime_profile import (
        RuntimeProfile,
        apply_cpu_thread_settings,
        detect_runtime_profile,
    )
    # Nhóm Visualization: vẽ các dashboard tổng quan, cảm xúc và so sánh mô hình
    from src.visualization import (
        plot_models_dashboard,
        plot_overview_dashboard,
        plot_sentiment_dashboard,
    )

# Danh sách symbol xuất công khai (sắp xếp theo bảng chữ cái), chia thành 7 nhóm:
# - Ingestion: TikTokMediaBundle, collect_tiktok_post, extract_hashtags, extract_post_id,
#   load_comments_dataframe
# - Preprocessing: PreprocessedComment, TextPreprocessor, clean_comment_text,
#   detect_language, extract_keywords_tfidf
# - Models: AnalyzedComment, BilingualLexiconScorer, ClassicalMLSuite, CommentAnalyzer,
#   DEFAULT_EN_EMOTION_MODEL, DEFAULT_EN_SENTIMENT_MODEL, DEFAULT_PHOBERT_EMOTION_MODEL,
#   DEFAULT_PHOBERT_SENTIMENT_MODEL, DEFAULT_VISOBERT_MODEL, EMOTION_LABELS, EMOTION_VI_MAP,
#   GemmaAuditItem, GemmaAuditor, LABEL_VI_MAP, MediaAnalysisResult, MediaAnalyzer,
#   build_model_comparison, compute_polarity_score
# - Pipeline: SentimentPipeline, build_detailed_model_outputs_df, format_final_results_df,
#   resolve_local_input_dir
# - Visualization: plot_models_dashboard, plot_overview_dashboard, plot_sentiment_dashboard
# - HTML Report: generate_html_report
# - Runtime Profile: RuntimeProfile, apply_cpu_thread_settings, detect_runtime_profile
__all__ = [
    "AnalyzedComment",
    "BilingualLexiconScorer",
    "ClassicalMLSuite",
    "CommentAnalyzer",
    "DEFAULT_EN_EMOTION_MODEL",
    "DEFAULT_EN_SENTIMENT_MODEL",
    "DEFAULT_PHOBERT_EMOTION_MODEL",
    "DEFAULT_PHOBERT_SENTIMENT_MODEL",
    "DEFAULT_VISOBERT_MODEL",
    "EMOTION_LABELS",
    "EMOTION_VI_MAP",
    "GemmaAuditItem",
    "GemmaAuditor",
    "LABEL_VI_MAP",
    "MediaAnalysisResult",
    "MediaAnalyzer",
    "PreprocessedComment",
    "RuntimeProfile",
    "SentimentPipeline",
    "TextPreprocessor",
    "TikTokMediaBundle",
    "apply_cpu_thread_settings",
    "build_detailed_model_outputs_df",
    "build_model_comparison",
    "clean_comment_text",
    "collect_tiktok_post",
    "compute_polarity_score",
    "detect_language",
    "detect_runtime_profile",
    "extract_hashtags",
    "extract_keywords_tfidf",
    "extract_post_id",
    "format_final_results_df",
    "generate_html_report",
    "load_comments_dataframe",
    "plot_models_dashboard",
    "plot_overview_dashboard",
    "plot_sentiment_dashboard",
    "resolve_local_input_dir",
]

# Bảng ánh xạ lazy import: tên công khai -> (module đích, tên thuộc tính gốc).
# Giữ nguyên thứ tự chữ cái và ánh xạ theo 7 nhóm chức năng:
# - Ingestion -> src.ingestion.tiktok_collector
# - Preprocessing -> src.preprocessing.text_cleaner
# - Models -> src.models.{sentiment_engine, classical_ml, gemma_auditor, media_context}
# - Pipeline -> src.pipeline
# - Visualization -> src.visualization
# - HTML Report -> src.report_html
# - Runtime Profile -> src.runtime_profile
_EXPORT_MAP = {
    "AnalyzedComment": ("src.models.sentiment_engine", "AnalyzedComment"),
    "BilingualLexiconScorer": ("src.models.classical_ml", "BilingualLexiconScorer"),
    "ClassicalMLSuite": ("src.models.classical_ml", "ClassicalMLSuite"),
    "CommentAnalyzer": ("src.models.sentiment_engine", "CommentAnalyzer"),
    "DEFAULT_EN_EMOTION_MODEL": ("src.models.sentiment_engine", "DEFAULT_EN_EMOTION_MODEL"),
    "DEFAULT_EN_SENTIMENT_MODEL": ("src.models.sentiment_engine", "DEFAULT_EN_SENTIMENT_MODEL"),
    "DEFAULT_PHOBERT_EMOTION_MODEL": ("src.models.sentiment_engine", "DEFAULT_PHOBERT_EMOTION_MODEL"),
    "DEFAULT_PHOBERT_SENTIMENT_MODEL": ("src.models.sentiment_engine", "DEFAULT_PHOBERT_SENTIMENT_MODEL"),
    "DEFAULT_VISOBERT_MODEL": ("src.models.sentiment_engine", "DEFAULT_VISOBERT_MODEL"),
    "EMOTION_LABELS": ("src.models.classical_ml", "EMOTION_LABELS"),
    "EMOTION_VI_MAP": ("src.models.classical_ml", "EMOTION_VI_MAP"),
    "GemmaAuditItem": ("src.models.gemma_auditor", "GemmaAuditItem"),
    "GemmaAuditor": ("src.models.gemma_auditor", "GemmaAuditor"),
    "LABEL_VI_MAP": ("src.models.sentiment_engine", "LABEL_VI_MAP"),
    "MediaAnalysisResult": ("src.models.media_context", "MediaAnalysisResult"),
    "MediaAnalyzer": ("src.models.media_context", "MediaAnalyzer"),
    "PreprocessedComment": ("src.preprocessing.text_cleaner", "PreprocessedComment"),
    "RuntimeProfile": ("src.runtime_profile", "RuntimeProfile"),
    "SentimentPipeline": ("src.pipeline", "SentimentPipeline"),
    "TextPreprocessor": ("src.preprocessing.text_cleaner", "TextPreprocessor"),
    "TikTokMediaBundle": ("src.ingestion.tiktok_collector", "TikTokMediaBundle"),
    "apply_cpu_thread_settings": ("src.runtime_profile", "apply_cpu_thread_settings"),
    "build_detailed_model_outputs_df": ("src.pipeline", "build_detailed_model_outputs_df"),
    "build_model_comparison": ("src.models.gemma_auditor", "build_model_comparison"),
    "clean_comment_text": ("src.preprocessing.text_cleaner", "clean_comment_text"),
    "collect_tiktok_post": ("src.ingestion.tiktok_collector", "collect_tiktok_post"),
    "compute_polarity_score": ("src.models.sentiment_engine", "compute_polarity_score"),
    "detect_language": ("src.preprocessing.text_cleaner", "detect_language"),
    "detect_runtime_profile": ("src.runtime_profile", "detect_runtime_profile"),
    "extract_hashtags": ("src.ingestion.tiktok_collector", "extract_hashtags"),
    "extract_keywords_tfidf": ("src.preprocessing.text_cleaner", "extract_keywords_tfidf"),
    "extract_post_id": ("src.ingestion.tiktok_collector", "extract_post_id"),
    "format_final_results_df": ("src.pipeline", "format_final_results_df"),
    "generate_html_report": ("src.report_html", "generate_html_report"),
    "load_comments_dataframe": ("src.ingestion.tiktok_collector", "load_comments_dataframe"),
    "plot_models_dashboard": ("src.visualization", "plot_models_dashboard"),
    "plot_overview_dashboard": ("src.visualization", "plot_overview_dashboard"),
    "plot_sentiment_dashboard": ("src.visualization", "plot_sentiment_dashboard"),
    "resolve_local_input_dir": ("src.pipeline", "resolve_local_input_dir"),
}


def __getattr__(name: str) -> Any:
    """Nạp trễ (lazy import) symbol công khai của package `src` theo `_EXPORT_MAP`.

    Args:
        name: Tên lớp, hàm hoặc hằng số được truy cập qua `src.<name>`.

    Returns:
        Đối tượng thuộc tính thực tế được lấy từ module con tương ứng.

    Raises:
        AttributeError: Khi `name` không nằm trong bảng `_EXPORT_MAP`.
    """
    # Chặn ngay tên thuộc tính không thuộc API công khai để giữ hành vi chuẩn của Python
    if name not in _EXPORT_MAP:
        raise AttributeError(f"module 'src' has no attribute {name!r}")
    # Tra đường dẫn module con và tên thuộc tính đích
    module_name, attr_name = _EXPORT_MAP[name]
    # Nạp động module đích và truyền fromlist để __import__ trả đúng submodule cuối
    module = __import__(module_name, fromlist=[attr_name])
    # Trả về đối tượng thực tế cho caller
    return getattr(module, attr_name)
