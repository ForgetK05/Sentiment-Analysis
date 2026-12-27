"""Điểm xuất công khai cho package `src.models`.

Tái xuất toàn bộ nhóm mô hình và tiện ích chấm điểm: từ điển cảm xúc song ngữ,
classical ML, mô hình transformer đa ngôn ngữ, phân tích ngữ cảnh media,
LLM client (Ollama/Gemini) và bộ kiểm định nhãn sau suy luận.
"""

# Nhóm Classical ML và Lexicon: nhãn cảm xúc, chấm điểm từ điển song ngữ và suite ML cổ điển
from src.models.classical_ml import (
    EMOTION_LABELS,
    EMOTION_VI_MAP,
    BilingualLexiconScorer,
    ClassicalMLSuite,
)
# Nhóm Auditor: kiểm định nhãn bằng LLM và tổng hợp bảng so sánh giữa các mô hình
from src.models.gemma_auditor import GemmaAuditItem, GemmaAuditor, build_model_comparison
# Nhóm LLM Client: cấu hình mặc định, nạp biến môi trường và giao tiếp Ollama/Gemini
from src.models.llm_client import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    LLMClient,
    format_ai_display_name,
    load_project_env,
    resolve_gemini_api_key,
)
# Nhóm Media Context: trích ngữ cảnh hình ảnh/âm thanh của bài đăng TikTok
from src.models.media_context import MediaAnalysisResult, MediaAnalyzer
# Nhóm Transformer Sentiment/Emotion: tên mô hình mặc định, ánh xạ nhãn và engine phân tích bình luận
from src.models.sentiment_engine import (
    DEFAULT_EN_EMOTION_MODEL,
    DEFAULT_EN_SENTIMENT_MODEL,
    DEFAULT_PHOBERT_EMOTION_MODEL,
    DEFAULT_PHOBERT_SENTIMENT_MODEL,
    DEFAULT_VISOBERT_MODEL,
    LABEL_VI_MAP,
    AnalyzedComment,
    CommentAnalyzer,
    compute_polarity_score,
)

# Danh sách API công khai (sắp xếp theo bảng chữ cái), gồm các nhóm:
# classical_ml, gemma_auditor, llm_client, media_context và sentiment_engine
__all__ = [
    "AnalyzedComment",
    "BilingualLexiconScorer",
    "ClassicalMLSuite",
    "CommentAnalyzer",
    "DEFAULT_EN_EMOTION_MODEL",
    "DEFAULT_EN_SENTIMENT_MODEL",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_URL",
    "DEFAULT_PHOBERT_EMOTION_MODEL",
    "DEFAULT_PHOBERT_SENTIMENT_MODEL",
    "DEFAULT_VISOBERT_MODEL",
    "EMOTION_LABELS",
    "EMOTION_VI_MAP",
    "GemmaAuditItem",
    "GemmaAuditor",
    "LABEL_VI_MAP",
    "LLMClient",
    "MediaAnalysisResult",
    "MediaAnalyzer",
    "build_model_comparison",
    "compute_polarity_score",
    "format_ai_display_name",
    "load_project_env",
    "resolve_gemini_api_key",
]
