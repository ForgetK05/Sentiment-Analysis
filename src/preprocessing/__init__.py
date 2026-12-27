"""Điểm xuất công khai cho package `src.preprocessing`.

Tái xuất lớp tiền xử lý, dataclass kết quả và các tiện ích làm sạch văn bản,
nhận diện ngôn ngữ và trích từ khóa TF-IDF từ `text_cleaner`.
"""

# Nhóm Preprocessing: tái xuất pipeline làm sạch, nhận diện ngôn ngữ và trích từ khóa TF-IDF
from src.preprocessing.text_cleaner import (
    PreprocessedComment,
    TextPreprocessor,
    clean_comment_text,
    detect_language,
    extract_keywords_tfidf,
)

# Danh sách API công khai của package tiền xử lý văn bản
__all__ = [
    "PreprocessedComment",
    "TextPreprocessor",
    "clean_comment_text",
    "detect_language",
    "extract_keywords_tfidf",
]
