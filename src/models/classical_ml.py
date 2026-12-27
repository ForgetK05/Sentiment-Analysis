"""Bộ mô hình Machine Learning cổ điển song ngữ (Việt – Anh) cho phân tích sắc thái và cảm xúc.

Module này quản lý toàn bộ vòng đời huấn luyện, lưu/nạp cache nguyên tử và suy luận theo lô:
- Tiện ích ghi file nguyên tử (`_atomic_joblib_dump`, `_atomic_write_text`), ước lượng số worker theo
  RAM/CPU (`_resolve_training_workers`) và tách từ tiếng Việt song song (`_fast_segment_batch`).
- Bộ trích xuất đặc trưng `FeatureUnion` kết hợp word TF-IDF (1-3), char_wb TF-IDF (3-5) và 15
  đặc trưng từ điển/tín hiệu MXH (`_SocialLexiconFeatureTransformer`), kèm nén `TruncatedSVD(96)`
  float32 dùng chung cho các mô hình phi tuyến và cây quyết định.
- Các estimator tùy biến (`_NBSVMClassifier`, `_SubsampledClassifier`, `_SmallBatchSafeRF`) cùng
  hai chiến lược tổ hợp `_OOFStackingEnsemble` và `_WeightedSoftVoteEnsemble`.
- Bộ nạp corpus Việt/Anh (HuggingFace, TweetEval, `dair-ai/emotion`, kèm fallback cục bộ), quy trình
  tinh chỉnh siêu tham số/benchmark và lớp điều phối `ClassicalMLSuite`.
"""

from __future__ import annotations

# Thư viện chuẩn: xử lý CLI, RAM hệ thống, regex, đếm tần suất, I/O và đa tiến trình.
import argparse
import ctypes
import json
import math
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Sequence

# Thư viện khoa học dữ liệu, ma trận thưa, HTTP tải corpus và lưu trữ mô hình.
import joblib
import numpy as np
import requests
from scipy import sparse

# Các thành phần pipeline, bộ phân loại, hiệu chỉnh xác suất và metric của scikit-learn.
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

# Hàm làm sạch bình luận dùng chung giữa giai đoạn huấn luyện và suy luận.
from src.preprocessing.text_cleaner import clean_comment_text

# Phiên bản schema cache và danh sách nhãn/khóa mô hình cho tác vụ phân cực (Polarity).
ML_BUNDLE_SCHEMA_VERSION = 4
POLARITY_LABELS = ("POS", "NEU", "NEG")
POLARITY_MODEL_KEYS = (
    "tfidf_nb",
    "tfidf_cnb",
    "tfidf_lr",
    "tfidf_ridge",
    "tfidf_sgd",
    "tfidf_svm",
    "tfidf_nbsvm",
    "tfidf_rbf_svm",
    "tfidf_rf",
    "tfidf_tree",
    "ml_ensemble",
)
# Danh sách khóa mô hình cho tác vụ phân loại 7 cảm xúc (Emotion).
EMOTION_MODEL_KEYS = (
    "emo_cnb",
    "emo_lr",
    "emo_ridge",
    "emo_svm",
    "emo_nbsvm",
    "emo_sgd",
    "emo_ensemble",
)

# Phân nhóm nạp lười: core nạp mặc định khi chạy nhanh; extended và SVD chỉ nạp khi yêu cầu đủ mô hình.
CORE_POLARITY_MODEL_KEYS = (
    "tfidf_lr",
    "tfidf_ridge",
    "tfidf_sgd",
    "tfidf_svm",
    "tfidf_nbsvm",
    "ml_ensemble",
)
EXTENDED_POLARITY_MODEL_KEYS = (
    "tfidf_nb",
    "tfidf_cnb",
    "tfidf_rbf_svm",
    "tfidf_rf",
    "tfidf_tree",
)
SVD_POLARITY_MODEL_KEYS = (
    "tfidf_rbf_svm",
    "tfidf_rf",
    "tfidf_tree",
)

# Nhóm mô hình cảm xúc cốt lõi chạy ở chế độ mặc định.
CORE_EMOTION_MODEL_KEYS = (
    "emo_lr",
    "emo_ridge",
    "emo_sgd",
    "emo_svm",
    "emo_ensemble",
)

# Metadata hiển thị báo cáo cho 11 mô hình Polarity, phân theo họ: Generative, Linear, Margin/SVM, Tree-based và Ensemble.
POLARITY_MODEL_META: dict[str, dict[str, str]] = {
    "tfidf_nb": {
        "display_name": "TF-IDF + Multinomial NB",
        "short_name": "Multinomial NB",
        "family": "Classical ML (Generative)",
        "family_vi": "Xác suất sinh (Naive Bayes)",
        "family_color": "#0ea5e9",
        "desc_vi": "Đếm xác suất từ xuất hiện theo từng lớp dựa trên định lý Bayes.",
    },
    "tfidf_cnb": {
        "display_name": "TF-IDF + Complement NB",
        "short_name": "Complement NB",
        "family": "Classical ML (Generative)",
        "family_vi": "Xác suất sinh (Naive Bayes)",
        "family_color": "#0ea5e9",
        "desc_vi": "Ước lượng xác suất phần bù giúp xử lý tốt tập bình luận mất cân bằng lớp.",
    },
    "tfidf_lr": {
        "display_name": "TF-IDF + Logistic Regression",
        "short_name": "Logistic Regression",
        "family": "Classical ML (Linear)",
        "family_vi": "Tuyến tính (Linear)",
        "family_color": "#6366f1",
        "desc_vi": "Học trọng số tuyến tính cho từng từ/n-gram và xuất xác suất qua Softmax.",
    },
    "tfidf_ridge": {
        "display_name": "TF-IDF + Ridge Classifier",
        "short_name": "Ridge Classifier",
        "family": "Classical ML (Linear)",
        "family_vi": "Tuyến tính (Linear)",
        "family_color": "#6366f1",
        "desc_vi": "Phân loại tuyến tính với chuẩn hóa L2 giúp tránh quá khớp trên từ điển lớn.",
    },
    "tfidf_sgd": {
        "display_name": "TF-IDF + SGD Classifier",
        "short_name": "SGD Classifier",
        "family": "Classical ML (Linear)",
        "family_vi": "Tuyến tính (Linear)",
        "family_color": "#6366f1",
        "desc_vi": "Tối ưu tuyến tính bằng hạ gradient ngẫu nhiên (log_loss / modified_huber).",
    },
    "tfidf_svm": {
        "display_name": "TF-IDF + Linear SVM",
        "short_name": "Linear SVM",
        "family": "Classical ML (Margin / SVM)",
        "family_vi": "Biên cực đại (SVM)",
        "family_color": "#8b5cf6",
        "desc_vi": "Tìm siêu phẳng có biên phân cách lớn nhất trong không gian TF-IDF nhiều chiều.",
    },
    "tfidf_nbsvm": {
        "display_name": "TF-IDF + NBSVM (NB-Weighted SVM)",
        "short_name": "NBSVM",
        "family": "Classical ML (Margin / SVM)",
        "family_vi": "Biên cực đại (SVM)",
        "family_color": "#8b5cf6",
        "desc_vi": "Nhân đặc trưng với log-count ratio Naive Bayes trước khi đưa vào LinearSVC.",
    },
    "tfidf_rbf_svm": {
        "display_name": "SVD + RBF Kernel SVM",
        "short_name": "RBF Kernel SVM",
        "family": "Classical ML (Margin / SVM)",
        "family_vi": "Biên cực đại (SVM)",
        "family_color": "#8b5cf6",
        "desc_vi": "SVM hạt nhân phi tuyến RBF trên không gian nén TruncatedSVD(96) + Social.",
    },
    "tfidf_rf": {
        "display_name": "SVD+Social + Random Forest",
        "short_name": "Random Forest",
        "family": "Classical ML (Tree-based)",
        "family_vi": "Cây quyết định (Tree-based)",
        "family_color": "#14b8a6",
        "desc_vi": "Bỏ phiếu từ 150 cây quyết định độc lập trên đặc trưng SVD(96) + 15 tín hiệu MXH.",
    },
    "tfidf_tree": {
        "display_name": "SVD+Social + HistGradientBoosting",
        "short_name": "HistGradientBoosting",
        "family": "Classical ML (Tree-based)",
        "family_vi": "Cây quyết định (Tree-based)",
        "family_color": "#f59e0b",
        "desc_vi": "Chuỗi cây tăng cường tuần tự sửa lỗi của cây trước trên đặc trưng SVD(96) + MXH.",
    },
    "ml_ensemble": {
        "display_name": "Classical ML Meta-Ensemble",
        "short_name": "ML Meta-Ensemble",
        "family": "Classical ML Ensemble",
        "family_vi": "Tổ hợp ML (Meta-Ensemble)",
        "family_color": "#2563eb",
        "desc_vi": "Meta-learner kết hợp xác suất OOF từ nhóm mô hình ML cổ điển mạnh nhất.",
    },
}

# Metadata hiển thị báo cáo cho 7 mô hình Emotion (Generative, Linear, Margin/SVM và Meta-Ensemble).
EMOTION_MODEL_META: dict[str, dict[str, str]] = {
    "emo_cnb": {
        "display_name": "Complement NB (Emotion)",
        "short_name": "Complement NB",
        "family": "Classical ML (Generative)",
        "family_vi": "Xác suất sinh (Naive Bayes)",
        "family_color": "#0ea5e9",
        "desc_vi": "Nhận diện 7 cung bậc cảm xúc bằng phân phối phần bù trên đặc trưng TF-IDF.",
    },
    "emo_lr": {
        "display_name": "Logistic Regression (Emotion)",
        "short_name": "Logistic Regression",
        "family": "Classical ML (Linear)",
        "family_vi": "Tuyến tính (Linear)",
        "family_color": "#6366f1",
        "desc_vi": "Phân loại đa lớp 7 cảm xúc bằng trọng số tuyến tính và Softmax.",
    },
    "emo_ridge": {
        "display_name": "Ridge Classifier (Emotion)",
        "short_name": "Ridge Classifier",
        "family": "Classical ML (Linear)",
        "family_vi": "Tuyến tính (Linear)",
        "family_color": "#6366f1",
        "desc_vi": "Phân loại tuyến tính chuẩn hóa L2 cho 7 cung bậc cảm xúc.",
    },
    "emo_svm": {
        "display_name": "Linear SVM (Emotion)",
        "short_name": "Linear SVM",
        "family": "Classical ML (Margin / SVM)",
        "family_vi": "Biên cực đại (SVM)",
        "family_color": "#8b5cf6",
        "desc_vi": "Phân tách 7 cung bậc cảm xúc bằng siêu phẳng biên cực đại đã hiệu chỉnh xác suất.",
    },
    "emo_nbsvm": {
        "display_name": "NBSVM (Emotion)",
        "short_name": "NBSVM",
        "family": "Classical ML (Margin / SVM)",
        "family_vi": "Biên cực đại (SVM)",
        "family_color": "#8b5cf6",
        "desc_vi": "Kết hợp trọng số Naive Bayes và LinearSVC cho bài toán 7 cảm xúc.",
    },
    "emo_sgd": {
        "display_name": "SGD Classifier (Emotion)",
        "short_name": "SGD Classifier",
        "family": "Classical ML (Linear)",
        "family_vi": "Tuyến tính (Linear)",
        "family_color": "#6366f1",
        "desc_vi": "Huấn luyện tuyến tính theo SGD cho 7 cung bậc cảm xúc.",
    },
    "emo_ensemble": {
        "display_name": "ML Emotion Meta-Ensemble",
        "short_name": "ML Emotion Ensemble",
        "family": "Classical ML Ensemble",
        "family_vi": "Tổ hợp ML (Meta-Ensemble)",
        "family_color": "#2563eb",
        "desc_vi": "Tổng hợp dự đoán xác suất từ các mô hình ML Emotion mạnh nhất.",
    },
}

# Thư mục cache mặc định, danh sách 7 nhãn cảm xúc chuẩn và bảng dịch hiển thị tiếng Việt.
DEFAULT_CACHE_DIR = Path("models") / "classical_ml"

EMOTION_LABELS = (
    "Anger",
    "Sadness",
    "Fear",
    "Enjoyment",
    "Disgust",
    "Surprise",
    "Other",
)

EMOTION_VI_MAP: dict[str, str] = {
    "Anger": "Tức giận",
    "Sadness": "Buồn bã",
    "Fear": "Lo lắng / Sợ hãi",
    "Enjoyment": "Vui vẻ / Hài lòng",
    "Disgust": "Chán ghét / Khó chịu",
    "Surprise": "Ngạc nhiên",
    "Other": "Trung tính / Khác",
}

# Từ điển sắc thái tiếng Việt (trọng số dương cho khen ngợi/tích cực và emoji ủng hộ).
_VI_POSITIVE_LEXICON: dict[str, float] = {
    "tử_tế": 1.6, "tử tế": 1.6, "duyên_dáng": 1.5, "duyên dáng": 1.5,
    "có_duyên": 1.4, "có duyên": 1.4, "tuyệt_vời": 1.8, "tuyệt vời": 1.8,
    "xuất_sắc": 1.8, "xuất sắc": 1.8, "đỉnh": 1.4, "hay": 1.1, "giỏi": 1.3,
    "đẹp_trai": 1.4, "đẹp trai": 1.4, "xinh_đẹp": 1.4, "dễ_thương": 1.4,
    "dễ thương": 1.4, "thương": 1.1, "yêu_thương": 1.5, "chung_thuỷ": 1.5,
    "chung_thủy": 1.5, "thăng_hoa": 1.4, "ủng_hộ": 1.3, "ủng hộ": 1.3,
    "mừng": 1.2, "vui": 1.2, "vui_vẻ": 1.4, "hài_lòng": 1.4, "thích": 1.2,
    "yêu": 1.3, "đồng_hành": 1.1, "nâng_đỡ": 1.1, "chân_thành": 1.3,
    "tốt": 1.1, "ok": 0.7, "ổn": 0.7, "xịn": 1.3, "chuẩn": 1.0,
    "cảm_ơn": 1.1, "hạnh_phúc": 1.5, "ấm_áp": 1.3, "chất_lượng": 1.2,
    "❤️": 1.2, "♥️": 1.2, "🥰": 1.2, "😍": 1.3, "👏": 1.0, "👍": 1.0, "🥹": 0.6,
}

# Từ điển sắc thái tiêu cực tiếng Việt (chỉ trích, cảm xúc buồn/giận, từ lóng và emoji tiêu cực).
_VI_NEGATIVE_LEXICON: dict[str, float] = {
    "ghét": 1.7, "thù": 1.9, "vô_duyên": 1.8, "vô duyên": 1.8,
    "mắc_ói": 2.0, "mắc ói": 2.0, "buồn_nôn": 1.8, "cay_cú": 1.7,
    "cay cú": 1.7, "khó_chịu": 1.5, "khó chịu": 1.5, "chán": 1.4,
    "oải": 1.4, "tụt_năng_lượng": 1.6, "đơm_đặt": 1.7, "đơm đặt": 1.7,
    "tự_ti": 1.3, "ganh_tị": 1.6, "ganh tị": 1.6, "trù": 1.7, "khinh": 1.8,
    "lố": 1.4, "lố_bịch": 1.8, "giả_tạo": 1.7, "giả tạo": 1.7, "tệ": 1.6,
    "dở": 1.5, "tởm": 1.9, "phốt": 1.4, "drama": 0.9, "tào_lao": 1.5,
    "tào lao": 1.5, "nặng_nề": 1.3, "cảm_lạnh": 1.4, "cảm lạnh": 1.4,
    "tội_nghiệp": 1.0, "thất_vọng": 1.6, "thất vọng": 1.6, "bực": 1.5,
    "tức": 1.6, "tức_giận": 1.7, "bức_xúc": 1.6, "sợ": 1.2, "lo_lắng": 1.2,
    "buồn": 1.3, "khóc": 1.1, "đau_lòng": 1.5, "lừa_đảo": 1.9, "xấu": 1.4,
    "kém": 1.5, "rác": 1.7, "nhạt": 1.2, "xàm": 1.5, "đấm": 1.3,
    "chấn_lột": 1.4, "vcl": 1.1, "vl": 0.8, "mắc_cười": 0.3,
    "🙄": 1.2, "🤢": 1.7, "🤮": 1.8, "😡": 1.7, "😠": 1.6,
    "🤬": 1.8, "👎": 1.4, "🤡": 1.0, "😢": 1.0, "😭": 1.0,
}

# Tập từ phủ định, mẫu câu nhấn mạnh tiêu cực (không đảo chiều) và từ tăng/giảm mức độ tiếng Việt.
_VI_NEGATION_WORDS = {"không", "chẳng", "chả", "đéo", "chưa", "hổng", "đừng", "chớ", "hông", "hem"}
_VI_ESCALATION_MARKERS = ("chứ không", "chứ ko", "không chỉ", "hơn cả")
_VI_INTENSIFIERS_HIGH = {
    "quá", "rất", "cực", "cực_kỳ", "vãi", "vcl", "vl",
    "lắm", "thiệt_sự", "thực_sự", "dữ_luôn", "vô_cùng", "luôn", "thêm",
}
_VI_INTENSIFIERS_LOW = {"hơi", "tạm", "khá", "chút", "tí"}

# Từ điển sắc thái tích cực tiếng Anh theo ngữ cảnh MXH/TikTok (gồm biến thể kéo dài ký tự và emoji).
_EN_POSITIVE_LEXICON: dict[str, float] = {
    "peak": 1.7, "peakk": 1.8, "peakkk": 1.8, "peakkkk": 1.8, "peaak": 1.8,
    "fire": 1.6, "smooth": 1.5, "cute": 1.5, "good": 1.4, "great": 1.6,
    "amazing": 1.7, "incredible": 1.8, "awesome": 1.7, "love": 1.6, "loved": 1.4,
    "goated": 1.8, "goat": 1.5, "masterpiece": 1.8, "best": 1.6, "happy": 1.5,
    "merry": 1.2, "perfect": 1.7, "cool": 1.3, "nice": 1.3, "wonderful": 1.6,
    "brilliant": 1.6, "fantastic": 1.7, "clean": 1.2, "insane": 1.3, "crazy": 1.0,
    "wow": 1.2, "gold": 1.2, "enjoy": 1.3, "excited": 1.4, "favorite": 1.4,
    "w": 1.1, "🔥": 1.4, "❤️": 1.3, "💕": 1.2, "😍": 1.4, "🥰": 1.3,
    "👏": 1.1, "👍": 1.0, "🤩": 1.4, "✨": 0.9, "🎬": 0.6, "🍿": 0.6,
}

# Từ điển sắc thái tiêu cực tiếng Anh (sợ hãi, chê bai, giận dữ, từ lóng và emoji tiêu cực).
_EN_NEGATIVE_LEXICON: dict[str, float] = {
    "scared": 1.6, "afraid": 1.5, "fear": 1.5, "terrified": 1.7, "creepy": 1.4,
    "hate": 1.8, "hated": 1.6, "trash": 1.8, "garbage": 1.8, "mid": 1.4,
    "bad": 1.5, "awful": 1.7, "boring": 1.5, "sad": 1.5, "terrible": 1.8,
    "worst": 1.8, "cringe": 1.6, "ugly": 1.5, "cry": 1.2, "crying": 1.1,
    "disappointed": 1.6, "disappointing": 1.6, "angry": 1.7, "mad": 1.5,
    "annoying": 1.5, "pathetic": 1.7, "ruined": 1.6, "fail": 1.5, "sucks": 1.7,
    "stupid": 1.5, "dumb": 1.4, "horrible": 1.8, "disgusting": 1.9,
    "🤢": 1.7, "🤮": 1.8, "😡": 1.7, "😠": 1.6, "🤬": 1.8, "👎": 1.4, "😢": 1.1,
}

# Tập từ phủ định (có cả dạng bỏ dấu nháy) và từ tăng/giảm cường độ tiếng Anh.
_EN_NEGATION_WORDS = {
    "not", "no", "never", "don't", "dont", "doesn't", "doesnt",
    "didn't", "didnt", "isn't", "isnt", "aren't", "arent",
    "can't", "cant", "won't", "wont", "nothing", "none",
}
_EN_INTENSIFIERS_HIGH = {
    "so", "very", "really", "super", "freaking", "fucking",
    "fuckin", "literally", "damn", "holy", "extremely", "truly",
}
_EN_INTENSIFIERS_LOW = {"slightly", "kinda", "kind", "bit", "little"}


class BilingualLexiconScorer:
    """Bộ chấm điểm sắc thái dựa trên từ điển song ngữ Việt – Anh có xử lý phủ định và cường độ.

    Dùng vừa như baseline rule-based, vừa cung cấp tín hiệu xác suất và độ mạnh từ khóa
    cho `_SocialLexiconFeatureTransformer`.
    """

    def score_one(
        self,
        segmented_text: str,
        cleaned_text: str = "",
        language: str = "vi",
    ) -> dict[str, Any]:
        """Chấm điểm một bình luận theo ngôn ngữ được chỉ định.

        Tham số:
            segmented_text: Văn bản đã tách từ (phục vụ tiếng Việt dùng gạch dưới).
            cleaned_text: Văn bản đã làm sạch trước tách từ (ưu tiên dùng cho tiếng Anh).
            language: Mã ngôn ngữ (`"vi"` hoặc `"en"`).

        Trả về:
            Từ điển gồm nhãn dự đoán, xác suất 3 lớp và tổng độ mạnh từ khóa tích cực/tiêu cực.
        """
        # Rẽ nhánh bộ chấm điểm theo ngôn ngữ.
        if language == "en":
            return self._score_en(cleaned_text or segmented_text)
        return self._score_vi(segmented_text, cleaned_text)

    def _score_vi(self, segmented_text: str, cleaned_text: str) -> dict[str, Any]:
        """Tính tổng điểm tích cực/tiêu cực cho bình luận tiếng Việt dựa trên cửa sổ phủ định và cường độ.

        Tham số:
            segmented_text: Chuỗi tiếng Việt đã tách từ.
            cleaned_text: Chuỗi gốc đã làm sạch để phát hiện cụm nhấn mạnh leo thang.

        Trả về:
            Kết quả phân phối xác suất POS/NEU/NEG từ `_to_probs`.
        """
        # Ưu tiên bản tách từ để khớp khóa có dấu gạch dưới trong từ điển tiếng Việt.
        raw_src = segmented_text.strip() or cleaned_text.strip()
        lower_full = (cleaned_text or segmented_text).lower()
        tokens = [t.lower() for t in raw_src.split() if t.strip()]

        pos_sum = 0.0
        neg_sum = 0.0
        # Đánh dấu các mẫu như "chứ không" để tránh đảo nhầm từ tiêu cực thành tích cực.
        has_escalation_neg = any(m in lower_full for m in _VI_ESCALATION_MARKERS)

        # Duyệt từng token, tra trọng số từ điển và điều chỉnh theo ngữ cảnh lân cận ±2.
        for idx, tok in enumerate(tokens):
            clean_tok = tok.strip(".,!?;:\"'()[]{}")
            if not clean_tok:
                continue

            pos_w = _VI_POSITIVE_LEXICON.get(clean_tok, 0.0)
            neg_w = _VI_NEGATIVE_LEXICON.get(clean_tok, 0.0)
            # Bỏ qua token không nằm trong cả hai từ điển sắc thái.
            if pos_w == 0.0 and neg_w == 0.0:
                continue

            # Tính hệ số cường độ từ 2 token đứng trước và 2 token đứng sau.
            multiplier = 1.0
            neighbors = tokens[max(0, idx - 2) : idx] + tokens[idx + 1 : min(len(tokens), idx + 3)]
            for nb in neighbors:
                nb_clean = nb.strip(".,!?;:\"'()[]{}")
                if nb_clean in _VI_INTENSIFIERS_HIGH:
                    multiplier = max(multiplier, 1.35)
                elif nb_clean in _VI_INTENSIFIERS_LOW:
                    multiplier = min(multiplier, 0.7)

            # Kiểm tra từ phủ định trong 2 token liền trước.
            prev_tokens = [t.strip(".,!?;:\"'()[]{}") for t in tokens[max(0, idx - 2) : idx]]
            is_negated = any(pt in _VI_NEGATION_WORDS for pt in prev_tokens)
            # Không đảo cực từ tiêu cực nếu câu thuộc mẫu nhấn mạnh leo thang.
            if is_negated and neg_w > 0 and has_escalation_neg:
                is_negated = False

            # Cộng điểm vào tổng tích cực/tiêu cực; phủ định đảo chiều với hệ số giảm nhẹ bất đối xứng.
            if pos_w > 0:
                val = pos_w * multiplier
                if is_negated:
                    neg_sum += val * 0.9
                else:
                    pos_sum += val
            elif neg_w > 0:
                val = neg_w * multiplier
                if is_negated:
                    pos_sum += val * 0.4
                else:
                    neg_sum += val

        # Chuẩn hóa hai tổng điểm thô sang xác suất POS/NEU/NEG.
        return self._to_probs(pos_sum, neg_sum)

    def _score_en(self, text: str) -> dict[str, Any]:
        """Tính tổng điểm tích cực/tiêu cực cho bình luận tiếng Anh, có rút gọn ký tự kéo dài.

        Tham số:
            text: Chuỗi tiếng Anh đầu vào.

        Trả về:
            Kết quả phân phối xác suất POS/NEU/NEG từ `_to_probs`.
        """
        # Tách từ tiếng Anh kèm dấu nháy đơn và tách riêng emoji/dấu câu.
        raw_tokens = re.findall(r"[A-Za-z0-9']+|[^\w\s]", text.lower())
        tokens = [t for t in raw_tokens if t.strip()]
        lower_full = text.lower()

        pos_sum = 0.0
        neg_sum = 0.0
        # Cụm "no more" đảo sắc thái của từ "love" ngay cả khi cách xa hơn cửa sổ 2 token.
        has_no_more = "no more" in lower_full

        # Duyệt từng token, tra từ điển có fallback rút gọn chuỗi ký tự lặp.
        for idx, tok in enumerate(tokens):
            # Chuẩn hóa kéo dài ký tự kiểu "peakkkk" -> thử dạng gốc, tối đa 2 ký tự lặp và 1 ký tự.
            collapsed = re.sub(r"(.)\1{2,}", r"\1\1", tok)
            collapsed_one = re.sub(r"(.)\1+", r"\1", tok)
            pos_w = (
                _EN_POSITIVE_LEXICON.get(tok, 0.0)
                or _EN_POSITIVE_LEXICON.get(collapsed, 0.0)
                or _EN_POSITIVE_LEXICON.get(collapsed_one, 0.0)
            )
            neg_w = (
                _EN_NEGATIVE_LEXICON.get(tok, 0.0)
                or _EN_NEGATIVE_LEXICON.get(collapsed, 0.0)
            )
            # Bỏ qua token trung tính không có trong từ điển.
            if pos_w == 0.0 and neg_w == 0.0:
                continue

            # Điều chỉnh hệ số cường độ theo 2 token trước và 2 token sau.
            multiplier = 1.0
            neighbors = tokens[max(0, idx - 2) : idx] + tokens[idx + 1 : min(len(tokens), idx + 3)]
            for nb in neighbors:
                if nb in _EN_INTENSIFIERS_HIGH:
                    multiplier = max(multiplier, 1.35)
                elif nb in _EN_INTENSIFIERS_LOW:
                    multiplier = min(multiplier, 0.7)

            # Kiểm tra phủ định trong 2 token đứng trước và ngoại lệ "no more love".
            prev_tokens = tokens[max(0, idx - 2) : idx]
            is_negated = any(pt in _EN_NEGATION_WORDS for pt in prev_tokens)
            if tok == "love" and has_no_more:
                is_negated = True

            # Đảo chiều điểm khi gặp phủ định với hệ số giảm nhẹ để tránh lật cực quá mạnh.
            if pos_w > 0:
                val = pos_w * multiplier
                if is_negated:
                    neg_sum += val * 0.85
                else:
                    pos_sum += val
            elif neg_w > 0:
                val = neg_w * multiplier
                if is_negated:
                    pos_sum += val * 0.45
                else:
                    neg_sum += val

        # Quy đổi tổng điểm sang xác suất 3 lớp POS/NEU/NEG.
        return self._to_probs(pos_sum, neg_sum)

    @staticmethod
    def _to_probs(pos_sum: float, neg_sum: float) -> dict[str, Any]:
        """Chuyển cặp điểm tích cực/tiêu cực sang phân phối xác suất softmax 3 lớp POS/NEU/NEG.

        Tham số:
            pos_sum: Tổng trọng số từ khóa tích cực đã điều chỉnh.
            neg_sum: Tổng trọng số từ khóa tiêu cực đã điều chỉnh.

        Trả về:
            Dict chứa `label`, `scores` (3 lớp), `pos_lex_strength` và `neg_lex_strength`.
        """
        # Độ lệch ròng quyết định mức giảm của lớp trung tính; độ mạnh tổng dùng để phát hiện câu không từ khóa.
        net = pos_sum - neg_sum
        strength = pos_sum + neg_sum
        if strength < 0.15:
            # Mặc định nghiêng về NEU khi bình luận gần như không chứa tín hiệu từ điển.
            probs = {"POS": 0.15, "NEG": 0.15, "NEU": 0.70}
        else:
            # Chặn mũ tối đa 6.0 để tránh tràn số khi bình luận có nhiều từ cảm xúc/emoji lặp lại.
            raw_pos = math.exp(min(6.0, pos_sum * 1.15))
            raw_neg = math.exp(min(6.0, neg_sum * 1.15))
            raw_neu = math.exp(max(0.0, 1.2 - 0.35 * abs(net)))
            total = raw_pos + raw_neg + raw_neu
            probs = {
                "POS": round(raw_pos / total, 4),
                "NEG": round(raw_neg / total, 4),
                "NEU": round(raw_neu / total, 4),
            }
        # Chọn nhãn có xác suất lớn nhất làm kết quả dự đoán.
        best_label = max(probs, key=probs.get)  # type: ignore[arg-type]
        return {
            "label": best_label,
            "scores": probs,
            "pos_lex_strength": round(pos_sum, 4),
            "neg_lex_strength": round(neg_sum, 4),
        }

    def predict_batch(
        self,
        segmented_texts: Sequence[str],
        cleaned_texts: Sequence[str] | None = None,
        languages: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Chấm điểm hàng loạt bình luận song ngữ bằng từ điển sắc thái.

        Tham số:
            segmented_texts: Danh sách văn bản đã tách từ.
            cleaned_texts: Danh sách văn bản đã làm sạch tương ứng (tùy chọn).
            languages: Danh sách mã ngôn ngữ từng mẫu (mặc định `"vi"`).

        Trả về:
            Danh sách kết quả dự đoán từ `score_one` theo đúng thứ tự đầu vào.
        """
        # Chuẩn hóa độ dài hai danh sách phụ để ghép cặp an toàn bằng `zip`.
        cleaned_list = (
            list(cleaned_texts) if cleaned_texts is not None else [""] * len(segmented_texts)
        )
        lang_list = list(languages) if languages is not None else ["vi"] * len(segmented_texts)
        return [
            self.score_one(seg, cln, language=lang)
            for seg, cln, lang in zip(segmented_texts, cleaned_list, lang_list)
        ]


# Tập dữ liệu fallback tối thiểu cho tiếng Việt (Polarity) khi không tải được corpus từ HuggingFace.
_FALLBACK_VI_POLARITY_DATA: list[tuple[str, str]] = [
    ("sản_phẩm tuyệt_vời rất thích ủng_hộ", "POS"),
    ("hay quá giỏi thật luôn xuất_sắc", "POS"),
    ("dễ_thương tử_tế ấm_áp quá đi", "POS"),
    ("đẹp_trai duyên_dáng nói_chuyện có_duyên", "POS"),
    ("rất hài_lòng chất_lượng tốt đáng tiền", "POS"),
    ("mừng cho bạn mong sự_nghiệp thăng_hoa", "POS"),
    ("quá đỉnh luôn cảm_ơn nhiều", "POS"),
    ("bình_thường thôi không có gì đặc_biệt", "NEU"),
    ("hình_như hôm_qua mới đăng bài này", "NEU"),
    ("cho hỏi cái này ở đâu vậy ạ", "NEU"),
    ("vẫn chưa xem tập mới nhất", "NEU"),
    ("đây là chương_trình gì thế mọi người", "NEU"),
    ("ghét quá coi riết thù luôn", "NEG"),
    ("vô_duyên thực_sự mắc_ói quá đi", "NEG"),
    ("càng xem càng thấy ghét khó_chịu", "NEG"),
    ("chán quá tụt năng_lượng ghê", "NEG"),
    ("giả_tạo lố_bịch thất_vọng toàn_tập", "NEG"),
    ("tệ hại kém chất_lượng không nên mua", "NEG"),
    ("đơm_đặt tự_ti ganh_tị trù_ẻo người_ta", "NEG"),
]

# Tập dữ liệu fallback tối thiểu cho 7 cảm xúc tiếng Việt.
_FALLBACK_VI_EMOTION_DATA: list[tuple[str, str]] = [
    ("tức_giận cay_cú ghét thù thật_sự", "Anger"),
    ("bực_mình quá sao lại làm vậy", "Anger"),
    ("buồn quá khóc mất thôi thương thật", "Sadness"),
    ("tội_nghiệp cô_đơn thất_vọng buồn_bã", "Sadness"),
    ("sợ quá lo_lắng hồi_hộp run luôn", "Fear"),
    ("hoang_mang lo_sợ không dám xem", "Fear"),
    ("vui quá tuyệt_vời hạnh_phúc hài_lòng", "Enjoyment"),
    ("thích quá cười xỉu luôn hay thật", "Enjoyment"),
    ("mắc_ói vô_duyên kinh_tởm ghê_tởm chán_ghét", "Disgust"),
    ("lố_bịch giả_tạo khinh thường", "Disgust"),
    ("ủa thật hả trời bất_ngờ ngạc_nhiên quá", "Surprise"),
    ("không ngờ luôn đỉnh vậy sao", "Surprise"),
    ("bình_thường hôm_nay thứ mấy vậy", "Other"),
    ("ai biết tên bài hát này không", "Other"),
]

# Tập mẫu bổ sung/fallback Polarity tiếng Anh theo văn phong bình luận TikTok.
_FALLBACK_EN_POLARITY_DATA: list[tuple[str, str]] = [
    ("this is peak edit so freaking good", "POS"),
    ("holy shit this is incredible masterpiece", "POS"),
    ("so cute fire smooth transitions love it", "POS"),
    ("awesome video amazing work best ever", "POS"),
    ("merry christmas happy excited great edit", "POS"),
    ("different mask same task just watching", "NEU"),
    ("what song is this in the background", "NEU"),
    ("see you in december when the movie drops", "NEU"),
    ("how does this say only one repost", "NEU"),
    ("i am so fucking scared terrified", "NEG"),
    ("this is trash boring mid awful edit", "NEG"),
    ("hate this so disappointed worst video", "NEG"),
    ("cringe disgusting pathetic terrible waste", "NEG"),
    ("no more love so sad crying", "NEG"),
]

# Tập huấn luyện bổ sung cho đủ 7 nhãn cảm xúc tiếng Anh (đặc biệt bù lớp Disgust và Other thiếu trong TweetEval/dair-ai).
_SUPPLEMENT_EN_EMOTION_TRAIN: list[tuple[str, str]] = [
    ("this makes me so angry mad furious hate it", "Anger"),
    ("wtf stop doing this so annoying pissed off", "Anger"),
    ("shut up stop ruining everything i am furious", "Anger"),
    ("why would anyone defend this garbage makes my blood boil", "Anger"),
    ("i am so sad crying miss him heartbroken", "Sadness"),
    ("so disappointed lonely depressing makes me cry", "Sadness"),
    ("i feel empty today nothing hurts more than this", "Sadness"),
    ("rest in peace crying watching this scene again", "Sadness"),
    ("i am so fucking scared terrified creepy afraid", "Fear"),
    ("this gives me anxiety so nervous worried fear", "Fear"),
    ("chills down my spine horrifying nightmare fuel", "Fear"),
    ("genuinely terrified of what happens next so eerie", "Fear"),
    ("so cute peak edit fire smooth love this amazing", "Enjoyment"),
    ("holy shit this is incredible so freaking good happy", "Enjoyment"),
    ("best edit ever made my whole day smiling nonstop", "Enjoyment"),
    ("goosebumps pure perfection i love this so much", "Enjoyment"),
    ("disgusting trash cringe pathetic gross awful", "Disgust"),
    ("ew hate this fake garbage makes me sick", "Disgust"),
    ("repulsive behavior nauseating worst take ever", "Disgust"),
    ("so cringe and toxic i want to throw up", "Disgust"),
    ("vile nasty attitude completely grossed out", "Disgust"),
    ("literally unwatchable garbage content gross", "Disgust"),
    ("sickening hypocrisy ew why is this even allowed", "Disgust"),
    ("revolting clout chasing behavior so nasty", "Disgust"),
    ("no way what is this i am witnessing omg shocked", "Surprise"),
    ("unbelievable plot twist unexpected surprise", "Surprise"),
    ("wait what just happened my jaw dropped", "Surprise"),
    ("did not see that coming at all insane twist", "Surprise"),
    ("different mask same task see you in december", "Other"),
    ("what is the name of this song or movie", "Other"),
    ("does anyone know which episode this clip is from", "Other"),
    ("watching this at 2am on my feed today", "Other"),
    ("here is the timestamp for the background audio", "Other"),
    ("commenting to save this video for later", "Other"),
    ("who else came here from the fyp page", "Other"),
    ("what filter or editing app did you use", "Other"),
]

# Tập kiểm thử bổ sung cho 7 cảm xúc tiếng Anh, dùng đầy đủ khi offline hoặc trích Disgust/Other khi đánh giá online.
_SUPPLEMENT_EN_EMOTION_TEST: list[tuple[str, str]] = [
    ("this stupid decision pisses me off so much", "Anger"),
    ("get this nonsense out of my feed right now", "Anger"),
    ("breaks my heart every time i hear that song", "Sadness"),
    ("feeling down and missing the old days tonight", "Sadness"),
    ("that sudden jump scare almost gave me a heart attack", "Fear"),
    ("walking alone in that dark hallway sounds terrifying", "Fear"),
    ("the transitions in this fan edit are pure art", "Enjoyment"),
    ("cheering so loud for this comeback love the energy", "Enjoyment"),
    ("yuck that is genuinely foul and hard to look at", "Disgust"),
    ("such a slimy dishonest grift makes my stomach turn", "Disgust"),
    ("cringing so hard at this shameless fake apology", "Disgust"),
    ("that attitude is rotten and utterly repulsive", "Disgust"),
    ("filthy clickbait garbage ruins the whole platform", "Disgust"),
    ("cannot stand this pretentious disgusting nonsense", "Disgust"),
    ("wait did they actually announce a sequel just now", "Surprise"),
    ("never expected that cameo to show up at the end", "Surprise"),
    ("scrolling through comments before watching part two", "Other"),
    ("drop the link for the soundtrack in the caption", "Other"),
    ("can somebody tell me what city this was filmed in", "Other"),
    ("saving this tutorial to try over the weekend", "Other"),
    ("anyone know the release date for the next chapter", "Other"),
    ("first time seeing this creator on my timeline", "Other"),
]

# Regex phát hiện emoji và ký tự kéo dài liên tiếp (tối thiểu 3 lần) làm tín hiệu biểu cảm MXH.
_EMOJI_PATTERN = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_REPEAT_CHAR_PATTERN = re.compile(r"(.)\1{2,}")


class _SocialLexiconFeatureTransformer(BaseEstimator, TransformerMixin):
    """Transformer trích xuất 15 đặc trưng phi âm trong đoạn [0, 1] từ từ điển và tín hiệu MXH.

    Mọi cột đều giữ giá trị không âm để tương thích trực tiếp với `MultinomialNB` và `ComplementNB`.
    """

    # Thứ tự cố định 15 cột: 7 đặc trưng điểm/chênh lệch từ điển, 2 cờ phủ định/cường độ, 6 tín hiệu hình thức văn bản.
    FEATURE_NAMES: tuple[str, ...] = (
        "pos_lex_score",
        "neg_lex_score",
        "neu_lex_score",
        "pos_lex_strength",
        "neg_lex_strength",
        "lex_margin_pos",
        "lex_margin_neg",
        "has_negation",
        "has_intensifier",
        "excl_ratio",
        "quest_ratio",
        "upper_ratio",
        "char_len_norm",
        "word_count_norm",
        "emoji_repeat_signal",
    )

    def __init__(self, language: str = "vi") -> None:
        """Khởi tạo transformer theo ngôn ngữ cần tra cứu từ điển.

        Tham số:
            language: Mã ngôn ngữ (`"en"` hoặc mặc định `"vi"`).
        """
        # Chuẩn hóa mọi giá trị khác "en" về nhánh tiếng Việt.
        self.language = "en" if language == "en" else "vi"

    def fit(self, X: Sequence[str], y: Any = None) -> "_SocialLexiconFeatureTransformer":
        """Ghi nhận danh sách tên cột để tương thích giao diện sklearn (không học tham số).

        Tham số:
            X: Chuỗi văn bản đầu vào (không sử dụng).
            y: Nhãn huấn luyện (không sử dụng).

        Trả về:
            Chính instance `self`.
        """
        # Lưu tên đặc trưng để `FeatureUnion.get_feature_names_out()` ánh xạ ngược được.
        self.feature_names_ = np.asarray(self.FEATURE_NAMES, dtype=object)
        return self

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Trả về mảng tên 15 đặc trưng theo đúng thứ tự cột.

        Tham số:
            input_features: Tham số giữ chỗ theo chuẩn sklearn.

        Trả về:
            Mảng numpy chứa tên 15 đặc trưng.
        """
        return np.asarray(self.FEATURE_NAMES, dtype=object)

    def transform(self, X: Sequence[str]) -> sparse.csr_matrix:
        """Biến đổi danh sách bình luận thành ma trận thưa CSR kích thước `(N, 15)`.

        Tham số:
            X: Chuỗi văn bản bình luận cần trích xuất đặc trưng.

        Trả về:
            Ma trận `scipy.sparse.csr_matrix` kiểu float64 gồm 15 cột đã kẹp về `[0, 1]`.
        """
        # Khởi tạo bộ chấm từ điển và chọn tập từ phủ định/tăng cường theo ngôn ngữ.
        scorer = BilingualLexiconScorer()
        neg_vocab = _EN_NEGATION_WORDS if self.language == "en" else _VI_NEGATION_WORDS
        int_vocab = _EN_INTENSIFIERS_HIGH if self.language == "en" else _VI_INTENSIFIERS_HIGH

        n_samples = len(X)
        mat = np.zeros((n_samples, len(self.FEATURE_NAMES)), dtype=np.float64)

        # Tính 15 đặc trưng cho từng bình luận.
        for row_idx, raw_text in enumerate(X):
            txt = str(raw_text or "")
            low = txt.lower()
            # Gọi bộ chấm từ điển để lấy xác suất 3 lớp và tổng độ mạnh từ khóa.
            lex = scorer.score_one(segmented_text=txt, cleaned_text=txt, language=self.language)
            scores = lex["scores"]
            p_pos = float(scores.get("POS", 0.0))
            p_neg = float(scores.get("NEG", 0.0))
            p_neu = float(scores.get("NEU", 0.0))
            # Chuẩn hóa độ mạnh từ khóa theo ngưỡng bão hòa 6.0.
            pos_str = min(1.0, float(lex.get("pos_lex_strength", 0.0)) / 6.0)
            neg_str = min(1.0, float(lex.get("neg_lex_strength", 0.0)) / 6.0)

            # Tách token đã bỏ dấu câu để kiểm tra cờ phủ định và từ tăng cường.
            tokens = [t.strip(".,!?;:\"'()[]{}") for t in low.split() if t.strip()]
            has_neg = 1.0 if any(tok in neg_vocab for tok in tokens) else 0.0
            has_int = 1.0 if any(tok in int_vocab for tok in tokens) else 0.0

            # Tính các tín hiệu hình thức văn bản MXH: dấu câu, tỷ lệ chữ hoa, độ dài và emoji/ký tự lặp.
            excl_ratio = min(1.0, txt.count("!") / 3.0)
            quest_ratio = min(1.0, txt.count("?") / 3.0)
            alpha_chars = [ch for ch in txt if ch.isalpha()]
            upper_ratio = (
                sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars)
                if alpha_chars
                else 0.0
            )
            char_len_norm = min(1.0, len(txt) / 160.0)
            word_count_norm = min(1.0, len(tokens) / 30.0)
            has_emoji_or_repeat = (
                1.0
                if (_EMOJI_PATTERN.search(txt) or _REPEAT_CHAR_PATTERN.search(low))
                else 0.0
            )

            # Kẹp toàn bộ vector đặc trưng về [0, 1] nhằm giữ tính phi âm cho Naive Bayes.
            mat[row_idx] = np.clip(
                [
                    p_pos,
                    p_neg,
                    p_neu,
                    pos_str,
                    neg_str,
                    max(0.0, p_pos - p_neg),
                    max(0.0, p_neg - p_pos),
                    has_neg,
                    has_int,
                    excl_ratio,
                    quest_ratio,
                    upper_ratio,
                    char_len_norm,
                    word_count_norm,
                    has_emoji_or_repeat,
                ],
                0.0,
                1.0,
            )

        # Trả về CSR để ghép trực tiếp với khối TF-IDF trong FeatureUnion.
        return sparse.csr_matrix(mat, dtype=np.float64)


class _SharedSVDSocialTransformer(BaseEstimator, TransformerMixin):
    """Nén phần TF-IDF thưa bằng `TruncatedSVD` dùng chung và giữ nguyên 15 đặc trưng MXH ở cuối.

    Xuất mảng dày kiểu `float32` để giảm RAM khi huấn luyện/suy luận RBF-SVM, RandomForest và HistGB.
    """

    def __init__(
        self,
        n_components: int = 96,
        n_social_features: int = 15,
        random_state: int = 42,
        dtype: Any = np.float32,
    ) -> None:
        """Khởi tạo cấu hình nén SVD và kiểu dữ liệu đầu ra.

        Tham số:
            n_components: Số chiều SVD mục tiêu cho khối TF-IDF.
            n_social_features: Số cột đặc trưng từ điển/MXH nằm cuối ma trận đầu vào.
            random_state: Seed tái lập kết quả SVD.
            dtype: Kiểu phần tử mảng đầu ra (mặc định `np.float32`).
        """
        self.n_components = n_components
        self.n_social_features = n_social_features
        self.random_state = random_state
        self.dtype = dtype

    def fit(self, X: Any, y: Any = None) -> "_SharedSVDSocialTransformer":
        """Fit `TruncatedSVD` chỉ trên phần cột TF-IDF (loại trừ khối đặc trưng MXH cuối).

        Tham số:
            X: Ma trận đặc trưng ghép từ `FeatureUnion`.
            y: Nhãn huấn luyện (không sử dụng).

        Trả về:
            Chính instance `self`.
        """
        # Chừa ít nhất 2 cột văn bản để không cắt vào khối đặc trưng khi ma trận rất nhỏ.
        n_samples, total_cols = X.shape
        n_soc = min(self.n_social_features, max(0, total_cols - 2))
        self.n_social_used_ = n_soc
        text_cols = total_cols - n_soc
        # Chỉ nén SVD khi đủ số mẫu và số chiều văn bản; trường hợp nhỏ giữ nguyên ma trận gốc.
        if text_cols >= 3 and n_samples >= 3:
            n_comp = min(self.n_components, text_cols - 1, n_samples - 1)
            self.svd_: TruncatedSVD | None = TruncatedSVD(
                n_components=n_comp, random_state=self.random_state
            )
            self.svd_.fit(X[:, :text_cols])
        else:
            self.svd_ = None
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Chiếu khối TF-IDF qua SVD đã fit rồi nối lại với 15 đặc trưng MXH gốc.

        Tham số:
            X: Ma trận đặc trưng thưa hoặc dày đầu vào.

        Trả về:
            Mảng numpy dày kiểu `self.dtype` chứa `[SVD_features, social_features]`.
        """
        # Ép kiểu đầu ra thống nhất (mặc định float32) để giảm bộ nhớ cho mô hình cây và RBF-SVM.
        target_dtype = np.dtype(self.dtype) if self.dtype is not None else np.dtype(np.float32)
        total_cols = X.shape[1]
        n_soc = int(getattr(self, "n_social_used_", 0))
        text_cols = total_cols - n_soc
        # Xử lý nhánh có SVD và nhánh fallback chuyển thẳng sang mảng dày.
        if self.svd_ is not None:
            left = np.asarray(self.svd_.transform(X[:, :text_cols]), dtype=target_dtype)
        else:
            raw_left = X[:, :text_cols]
            left = np.asarray(
                raw_left.toarray() if sparse.issparse(raw_left) else raw_left,
                dtype=target_dtype,
            )
        # Nối lại khối đặc trưng MXH chưa nén ở cuối ma trận nếu có.
        if n_soc > 0:
            raw_right = X[:, text_cols:]
            right = np.asarray(
                raw_right.toarray() if sparse.issparse(raw_right) else raw_right,
                dtype=target_dtype,
            )
            return np.hstack([left, right]).astype(target_dtype, copy=False)
        return left


class _SVDSocialFeatureExtractor(BaseEstimator, TransformerMixin):
    """Phiên bản cũ của bộ nén TF-IDF bằng `TruncatedSVD` giữ nguyên kiểu float64 (giữ để tương thích pickle)."""

    def __init__(
        self,
        n_components: int = 96,
        n_social_features: int = 15,
        random_state: int = 42,
    ) -> None:
        """Khởi tạo cấu hình nén SVD tương thích ngược.

        Tham số:
            n_components: Số chiều SVD mục tiêu.
            n_social_features: Số cột đặc trưng MXH cuối ma trận.
            random_state: Seed tái lập kết quả SVD.
        """
        self.n_components = n_components
        self.n_social_features = n_social_features
        self.random_state = random_state

    def fit(self, X: Any, y: Any = None) -> "_SVDSocialFeatureExtractor":
        """Fit `TruncatedSVD` trên khối cột TF-IDF, tách riêng phần đặc trưng MXH.

        Tham số:
            X: Ma trận đặc trưng ghép.
            y: Nhãn huấn luyện (không sử dụng).

        Trả về:
            Chính instance `self`.
        """
        # Tính số cột văn bản còn lại sau khi tách phần đặc trưng xã hội cuối ma trận.
        n_samples, total_cols = X.shape
        n_soc = min(self.n_social_features, max(0, total_cols - 2))
        self.n_social_used_ = n_soc
        text_cols = total_cols - n_soc
        # Guard tránh lỗi TruncatedSVD khi n_components >= số chiều hoặc số mẫu.
        if text_cols >= 3 and n_samples >= 3:
            n_comp = min(self.n_components, text_cols - 1, n_samples - 1)
            self.svd_: TruncatedSVD | None = TruncatedSVD(
                n_components=n_comp, random_state=self.random_state
            )
            self.svd_.fit(X[:, :text_cols])
        else:
            self.svd_ = None
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Biến đổi khối TF-IDF qua SVD và ghép ngang với khối đặc trưng MXH.

        Tham số:
            X: Ma trận đặc trưng đầu vào.

        Trả về:
            Mảng numpy dày chứa đặc trưng SVD và đặc trưng MXH.
        """
        # Xác định ranh giới cột TF-IDF và cột xã hội dựa trên trạng thái đã fit.
        total_cols = X.shape[1]
        n_soc = int(getattr(self, "n_social_used_", 0))
        text_cols = total_cols - n_soc
        # Biến đổi phần văn bản bằng SVD hoặc giải nén thưa nếu không fit SVD.
        if self.svd_ is not None:
            left = self.svd_.transform(X[:, :text_cols])
        else:
            raw_left = X[:, :text_cols]
            left = raw_left.toarray() if sparse.issparse(raw_left) else np.asarray(raw_left)
        # Ghép phần đặc trưng MXH nếu tồn tại.
        if n_soc > 0:
            raw_right = X[:, text_cols:]
            right = raw_right.toarray() if sparse.issparse(raw_right) else np.asarray(raw_right)
            return np.hstack([left, right])
        return left


class _NBSVMClassifier(BaseEstimator, ClassifierMixin):
    """NBSVM đa lớp theo chiến lược One-vs-Rest (Wang & Manning 2012).

    Với mỗi lớp, nhân đặc trưng với log-count ratio `r = log((p/||p||_1) / (q/||q||_1))`
    của Naive Bayes rồi huấn luyện LinearSVC đã hiệu chỉnh xác suất (hoặc LogisticRegression khi thiếu mẫu).
    """

    def __init__(
        self,
        C: float = 0.5,
        alpha: float = 1.0,
        class_weight: str | None = None,
        cv: int = 2,
        random_state: int = 42,
    ) -> None:
        """Khởi tạo siêu tham số NBSVM.

        Tham số:
            C: Hệ số điều chuẩn nghịch đảo cho LinearSVC / LogisticRegression.
            alpha: Hệ số làm trơn Laplace khi đếm đặc trưng theo lớp.
            class_weight: Chiến lược cân bằng trọng số lớp (tùy chọn).
            cv: Số fold hiệu chỉnh sigmoid qua `CalibratedClassifierCV`.
            random_state: Seed tái lập kết quả huấn luyện.
        """
        self.C = C
        self.alpha = alpha
        self.class_weight = class_weight
        self.cv = cv
        self.random_state = random_state

    def fit(self, X: Any, y: Sequence[str]) -> "_NBSVMClassifier":
        """Fit một bộ phân loại nhị phân gắn trọng số Naive Bayes cho từng lớp.

        Tham số:
            X: Ma trận đặc trưng (ưu tiên thưa CSR, không âm).
            y: Dãy nhãn mục tiêu.

        Trả về:
            Chính instance `self`.
        """
        # Lưu danh sách lớp duy nhất và chuyển ma trận đầu vào sang CSR để nhân từng cột nhanh.
        y_arr = np.asarray(list(y), dtype=object)
        self.classes_ = np.unique(y_arr)
        self.models_: dict[str, tuple[np.ndarray, Any]] = {}

        X_csr = X.tocsr() if sparse.issparse(X) else sparse.csr_matrix(X)
        # Huấn luyện từng nhánh nhị phân OvR.
        for cls in self.classes_:
            mask = y_arr == cls
            y_bin = mask.astype(np.int32)
            pos_cnt = int(mask.sum())
            neg_cnt = int((~mask).sum())

            # Tính vector log-count ratio `r` đã làm trơn alpha và chuẩn hóa L1 để tránh chia 0 / log(0).
            p = np.asarray(X_csr[mask].sum(axis=0)).ravel() + float(self.alpha)
            q = np.asarray(X_csr[~mask].sum(axis=0)).ravel() + float(self.alpha)
            p_norm = p / max(float(p.sum()), 1e-12)
            q_norm = q / max(float(q.sum()), 1e-12)
            r = np.log(np.clip(p_norm, 1e-12, None) / np.clip(q_norm, 1e-12, None))

            # Nhân từng đặc trưng với trọng số Naive Bayes trước khi fit bộ phân loại tuyến tính.
            X_nb = X_csr.multiply(r).tocsr()
            eff_cv = min(int(self.cv), pos_cnt, neg_cnt)
            # Khi đủ mẫu cho ít nhất 2 fold thì dùng LinearSVC hiệu chỉnh sigmoid; ngược lại fallback LogisticRegression.
            if eff_cv >= 2:
                base_svc = LinearSVC(
                    C=self.C,
                    class_weight=self.class_weight,
                    max_iter=3000,
                    random_state=self.random_state,
                )
                clf: Any = CalibratedClassifierCV(base_svc, cv=eff_cv, method="sigmoid")
            else:
                clf = LogisticRegression(
                    C=self.C,
                    max_iter=1000,
                    class_weight=self.class_weight,
                    random_state=self.random_state,
                )
            clf.fit(X_nb, y_bin)
            self.models_[str(cls)] = (r, clf)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Tính ma trận xác suất chuẩn hóa hàng cho mọi lớp trong `self.classes_`.

        Tham số:
            X: Ma trận đặc trưng đầu vào.

        Trả về:
            Mảng float64 kích thước `(n_samples, n_classes)` có tổng mỗi hàng bằng 1 (hoặc đều nhau nếu tổng = 0).
        """
        X_csr = X.tocsr() if sparse.issparse(X) else sparse.csr_matrix(X)
        n_samples = X_csr.shape[0]
        n_classes = len(self.classes_)
        # Trả ngay mảng rỗng khi batch không có phần tử nào.
        if n_samples == 0:
            return np.zeros((0, n_classes), dtype=np.float64)

        probs = np.zeros((n_samples, n_classes), dtype=np.float64)
        # Thu thập xác suất dương từ từng mô hình OvR tương ứng với từng cột lớp.
        for col_idx, cls in enumerate(self.classes_):
            r, clf = self.models_[str(cls)]
            X_nb = X_csr.multiply(r).tocsr()
            p_mat = clf.predict_proba(X_nb)
            clf_classes = list(clf.classes_)
            if 1 in clf_classes:
                probs[:, col_idx] = p_mat[:, clf_classes.index(1)]
            elif p_mat.shape[1] >= 2:
                probs[:, col_idx] = p_mat[:, -1]
            else:
                probs[:, col_idx] = p_mat[:, 0]

        # Chuẩn hóa lại theo hàng để tổng xác suất đa lớp bằng 1; dùng phân phối đều nếu hàng toàn 0.
        row_sums = probs.sum(axis=1, keepdims=True)
        safe = row_sums > 0
        out = np.full_like(probs, 1.0 / max(1, n_classes))
        np.divide(probs, row_sums, out=out, where=safe)
        return out

    def predict(self, X: Any) -> np.ndarray:
        """Dự đoán nhãn có xác suất cao nhất cho từng mẫu.

        Tham số:
            X: Ma trận đặc trưng đầu vào.

        Trả về:
            Mảng nhãn dự đoán từ `self.classes_`.
        """
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class _SubsampledClassifier(BaseEstimator, ClassifierMixin):
    """Wrapper lấy mẫu phân tầng tối đa `max_samples` dòng trước khi fit mô hình phi tuyến nặng trên CPU."""

    def __init__(
        self,
        estimator: Any,
        max_samples: int = 3500,
        random_state: int = 42,
    ) -> None:
        """Khởi tạo bộ bọc lấy mẫu con.

        Tham số:
            estimator: Mô hình nền tuân thủ giao diện scikit-learn.
            max_samples: Giới hạn số dòng huấn luyện tối đa.
            random_state: Seed tái lập quá trình lấy mẫu.
        """
        self.estimator = estimator
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X: Any, y: Sequence[str]) -> "_SubsampledClassifier":
        """Clone estimator gốc và fit trên toàn bộ hoặc tập con phân tầng tối đa `max_samples`.

        Tham số:
            X: Ma trận đặc trưng đầu vào.
            y: Dãy nhãn huấn luyện.

        Trả về:
            Chính instance `self`.
        """
        y_arr = np.asarray(list(y), dtype=object)
        n_total = len(y_arr)
        self.estimator_ = clone(self.estimator)
        # Chỉ lấy mẫu con khi số dòng vượt ngưỡng cho phép.
        if n_total > self.max_samples:
            try:
                sub_idx, _ = train_test_split(
                    np.arange(n_total),
                    train_size=self.max_samples,
                    random_state=self.random_state,
                    stratify=y_arr,
                )
            except Exception:
                # Fallback lấy mẫu ngẫu nhiên không hoàn lại nếu lớp quá ít mẫu để stratify.
                rng = np.random.default_rng(self.random_state)
                sub_idx = rng.choice(n_total, size=self.max_samples, replace=False)
            self.estimator_.fit(X[sub_idx], y_arr[sub_idx])
        else:
            self.estimator_.fit(X, y_arr)
        self.classes_ = np.asarray(self.estimator_.classes_, dtype=object)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Ủy quyền dự đoán xác suất cho estimator đã huấn luyện.

        Tham số:
            X: Ma trận đặc trưng đầu vào.

        Trả về:
            Ma trận xác suất từ `self.estimator_`.
        """
        return self.estimator_.predict_proba(X)

    def predict(self, X: Any) -> np.ndarray:
        """Ủy quyền dự đoán nhãn cho estimator đã huấn luyện.

        Tham số:
            X: Ma trận đặc trưng đầu vào.

        Trả về:
            Mảng nhãn từ `self.estimator_`.
        """
        return self.estimator_.predict(X)


class _SmallBatchSafeRF(BaseEstimator, ClassifierMixin):
    """Wrapper RandomForest tự hạ `n_jobs=1` khi suy luận lô nhỏ dưới ngưỡng để giảm overhead thread pool."""

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int = 18,
        min_samples_leaf: int = 3,
        class_weight: str | None = "balanced_subsample",
        n_jobs: int = -1,
        small_batch_threshold: int = 500,
        random_state: int = 42,
    ) -> None:
        """Khởi tạo siêu tham số RandomForest và ngưỡng suy luận đơn luồng.

        Tham số:
            n_estimators: Số cây quyết định trong rừng.
            max_depth: Độ sâu tối đa mỗi cây.
            min_samples_leaf: Số mẫu tối thiểu tại nút lá.
            class_weight: Trọng số cân bằng lớp cho từng mẫu bootstrap.
            n_jobs: Số luồng khi train và suy luận lô lớn.
            small_batch_threshold: Số dòng dưới ngưỡng này sẽ chuyển `n_jobs=1` khi predict.
            random_state: Seed tái lập.
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.n_jobs = n_jobs
        self.small_batch_threshold = small_batch_threshold
        self.random_state = random_state

    def fit(self, X: Any, y: Sequence[str]) -> "_SmallBatchSafeRF":
        """Khởi tạo và huấn luyện `RandomForestClassifier` nội bộ.

        Tham số:
            X: Ma trận đặc trưng dày (thường là SVD + Social).
            y: Dãy nhãn huấn luyện.

        Trả về:
            Chính instance `self`.
        """
        self.estimator_ = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        )
        self.estimator_.fit(X, y)
        self.classes_ = np.asarray(self.estimator_.classes_, dtype=object)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Dự đoán xác suất, tạm đặt `n_jobs=1` với batch nhỏ để tránh chi phí tạo pool.

        Tham số:
            X: Ma trận đặc trưng đầu vào.

        Trả về:
            Ma trận xác suất lớp theo thứ tự `self.classes_`.
        """
        n_rows = X.shape[0]
        if n_rows < int(self.small_batch_threshold):
            # Lưu lại giá trị `n_jobs` gốc và khôi phục trong `finally` kể cả khi có lỗi.
            orig_n_jobs = getattr(self.estimator_, "n_jobs", self.n_jobs)
            self.estimator_.n_jobs = 1
            try:
                return self.estimator_.predict_proba(X)
            finally:
                self.estimator_.n_jobs = orig_n_jobs
        return self.estimator_.predict_proba(X)

    def predict(self, X: Any) -> np.ndarray:
        """Chọn nhãn có xác suất lớn nhất từ `predict_proba`.

        Tham số:
            X: Ma trận đặc trưng đầu vào.

        Trả về:
            Mảng nhãn dự đoán.
        """
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class _OOFStackingEnsemble(BaseEstimator):
    """Meta-learner `LogisticRegression` xếp chồng trên xác suất out-of-fold của các mô hình ML thành phần."""

    def __init__(
        self,
        base_model_names: Sequence[str],
        classes: Sequence[str],
        base_models: dict[str, Any] | None = None,
        meta_model: LogisticRegression | None = None,
    ) -> None:
        """Khởi tạo ensemble stacking từ danh sách mô hình nền và meta-model đã fit.

        Tham số:
            base_model_names: Thứ tự cố định các mô hình nền khi ghép đặc trưng meta.
            classes: Danh sách nhãn mục tiêu cố định.
            base_models: Ánh xạ tên -> estimator nền đã huấn luyện.
            meta_model: `LogisticRegression` đóng bộ phân loại tầng 2.
        """
        self.base_model_names = list(base_model_names)
        self.classes_ = np.asarray(list(classes), dtype=object)
        self.base_models = dict(base_models or {})
        self.meta_model = meta_model

    @staticmethod
    def _probs_dict_to_meta_features(
        probs_by_model: dict[str, np.ndarray],
        base_model_names: Sequence[str],
    ) -> np.ndarray:
        """Ghép ngang các ma trận xác suất thành phần thành ma trận đặc trưng tầng meta.

        Tham số:
            probs_by_model: Từ điển ánh xạ tên mô hình -> mảng xác suất `(N, C)`.
            base_model_names: Thứ tự ghép cột phải khớp lúc huấn luyện meta-learner.

        Trả về:
            Mảng numpy `(N, len(base_model_names) * C)`.
        """
        blocks = [probs_by_model[name] for name in base_model_names]
        return np.hstack(blocks)

    @staticmethod
    def _extract_aligned_probs(clf: Any, X: Any, target_classes: Sequence[str]) -> np.ndarray:
        """Lấy xác suất từ một classifier và căn chỉnh đúng thứ tự cột `target_classes`.

        Tham số:
            clf: Estimator có phương thức `predict_proba` và thuộc tính `classes_`.
            X: Ma trận đặc trưng đầu vào.
            target_classes: Thứ tự nhãn đích cần ánh xạ.

        Trả về:
            Mảng float64 `(N, len(target_classes))`; lớp thiếu trong `clf` được điền `0.0`.
        """
        raw_probs = clf.predict_proba(X)
        clf_classes = [str(c) for c in clf.classes_]
        cls_to_col = {cls_name: idx for idx, cls_name in enumerate(clf_classes)}
        aligned = np.zeros((raw_probs.shape[0], len(target_classes)), dtype=np.float64)
        # Chép từng cột xác suất từ vị trí gốc sang vị trí chuẩn hóa.
        for tgt_idx, cls_name in enumerate(target_classes):
            src_idx = cls_to_col.get(str(cls_name))
            if src_idx is not None:
                aligned[:, tgt_idx] = raw_probs[:, src_idx]
        return aligned

    def predict_proba_from_base_probs(
        self,
        base_prob_dicts: dict[str, list[dict[str, Any]]],
    ) -> np.ndarray:
        """Tái sử dụng kết quả xác suất đã tính sẵn của các mô hình nền để chạy meta-model không tốn thêm inference.

        Tham số:
            base_prob_dicts: Từ điển tên mô hình -> danh sách dict dự đoán có khóa `"scores"`.

        Trả về:
            Ma trận xác suất `(N, C)` đã căn chỉnh theo `self.classes_`.
        """
        assert self.meta_model is not None
        classes = [str(c) for c in self.classes_]
        first_list = base_prob_dicts[self.base_model_names[0]]
        n = len(first_list)
        if n == 0:
            return np.zeros((0, len(classes)), dtype=np.float64)
        # Dựng lại ma trận meta từ dict điểm theo đúng thứ tự `base_model_names` và `classes`.
        blocks: list[np.ndarray] = []
        for name in self.base_model_names:
            rows = base_prob_dicts[name]
            mat = np.array(
                [[float(item["scores"].get(c, 0.0)) for c in classes] for item in rows],
                dtype=np.float64,
            )
            blocks.append(mat)
        meta_X = np.hstack(blocks)
        return self._extract_aligned_probs(self.meta_model, meta_X, classes)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Chạy tuần tự mọi mô hình nền trên `X` rồi đưa vào meta-model để lấy xác suất cuối.

        Tham số:
            X: Ma trận đặc trưng đầu vào.

        Trả về:
            Ma trận xác suất `(N, C)`.
        """
        assert self.meta_model is not None
        classes = [str(c) for c in self.classes_]
        probs_by_model = {
            name: self._extract_aligned_probs(self.base_models[name], X, classes)
            for name in self.base_model_names
        }
        meta_X = self._probs_dict_to_meta_features(probs_by_model, self.base_model_names)
        return self._extract_aligned_probs(self.meta_model, meta_X, classes)

    def predict(self, X: Any) -> np.ndarray:
        """Trả về nhãn có xác suất cao nhất từ tổ hợp stacking.

        Tham số:
            X: Ma trận đặc trưng đầu vào.

        Trả về:
            Mảng nhãn dự đoán từ `self.classes_`.
        """
        probs = self.predict_proba(X)
        best_idx = np.argmax(probs, axis=1)
        return self.classes_[best_idx]


class _WeightedSoftVoteEnsemble(BaseEstimator):
    """Ensemble bỏ phiếu mềm (soft voting) lấy trung bình có trọng số theo điểm OOF/validation Macro-F1."""

    def __init__(
        self,
        base_model_names: Sequence[str],
        weights: dict[str, float],
        classes: Sequence[str],
        base_models: dict[str, Any] | None = None,
    ) -> None:
        """Khởi tạo tổ hợp bỏ phiếu mềm có trọng số.

        Tham số:
            base_model_names: Danh sách tên mô hình tham gia bỏ phiếu.
            weights: Trọng số tương ứng từng mô hình (sàn tối thiểu `0.05`).
            classes: Danh sách nhãn mục tiêu.
            base_models: Ánh xạ tên -> estimator nền đã huấn luyện.
        """
        self.base_model_names = list(base_model_names)
        self.weights = dict(weights)
        self.classes_ = np.asarray(list(classes), dtype=object)
        self.base_models = dict(base_models or {})

    def predict_proba_from_base_probs(
        self,
        base_prob_dicts: dict[str, list[dict[str, Any]]],
    ) -> np.ndarray:
        """Tổng hợp xác suất trung bình có trọng số từ kết quả dự đoán sẵn có của mô hình nền.

        Tham số:
            base_prob_dicts: Từ điển tên mô hình -> danh sách dict có khóa `"scores"`.

        Trả về:
            Ma trận xác suất `(N, C)` sau khi chia cho tổng trọng số.
        """
        classes = [str(c) for c in self.classes_]
        n = len(base_prob_dicts[self.base_model_names[0]])
        out = np.zeros((n, len(classes)), dtype=np.float64)
        total_w = 0.0
        # Cộng dồn ma trận xác suất theo trọng số (giữ sàn 0.05 để tránh triệt tiêu hoàn toàn mô hình).
        for name in self.base_model_names:
            w = max(0.05, float(self.weights.get(name, 1.0)))
            rows = base_prob_dicts[name]
            mat = np.array(
                [[float(item["scores"].get(c, 0.0)) for c in classes] for item in rows],
                dtype=np.float64,
            )
            out += w * mat
            total_w += w
        if total_w > 0:
            out /= total_w
        return out

    def predict_proba(self, X: Any) -> np.ndarray:
        """Gọi trực tiếp từng mô hình nền trên `X` và tính trung bình xác suất có trọng số.

        Tham số:
            X: Ma trận đặc trưng đầu vào.

        Trả về:
            Ma trận xác suất `(N, C)`.
        """
        classes = [str(c) for c in self.classes_]
        n = X.shape[0]
        out = np.zeros((n, len(classes)), dtype=np.float64)
        total_w = 0.0
        for name in self.base_model_names:
            w = max(0.05, float(self.weights.get(name, 1.0)))
            probs = _OOFStackingEnsemble._extract_aligned_probs(self.base_models[name], X, classes)
            out += w * probs
            total_w += w
        if total_w > 0:
            out /= total_w
        return out

    def predict(self, X: Any) -> np.ndarray:
        """Chọn nhãn có xác suất tổ hợp lớn nhất.

        Tham số:
            X: Ma trận đặc trưng đầu vào.

        Trả về:
            Mảng nhãn dự đoán từ `self.classes_`.
        """
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


# Gán lại `__module__` để joblib/pickle luôn giải tuần tự đúng dù file được chạy dưới dạng `__main__`.
for _ml_cls in (
    _SocialLexiconFeatureTransformer,
    _SharedSVDSocialTransformer,
    _SVDSocialFeatureExtractor,
    _NBSVMClassifier,
    _SubsampledClassifier,
    _SmallBatchSafeRF,
    _OOFStackingEnsemble,
    _WeightedSoftVoteEnsemble,
):
    _ml_cls.__module__ = "src.models.classical_ml"


def _atomic_joblib_dump(obj: Any, target_path: Path, compress: int = 1) -> None:
    """Ghi đối tượng bằng joblib vào file `.tmp` rồi gọi `os.replace` nguyên tử để tránh hỏng cache.

    Tham số:
        obj: Đối tượng Python/sklearn cần tuần tự hóa.
        target_path: Đường dẫn file đích `.joblib`.
        compress: Mức nén zlib của joblib (mặc định `1`).
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    try:
        joblib.dump(obj, tmp_path, compress=compress)
        os.replace(tmp_path, target_path)
    except Exception:
        # Dọn file tạm nếu ghi hoặc đổi tên thất bại trước khi ném lại ngoại lệ.
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_text(text: str, target_path: Path) -> None:
    """Ghi chuỗi UTF-8 qua file `.tmp` rồi hoán đổi bằng `os.replace` nguyên tử.

    Tham số:
        text: Nội dung văn bản (thường là JSON benchmark).
        target_path: Đường dẫn file đích.
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, target_path)
    except Exception:
        # Xóa file tạm dở dang nếu quá trình ghi gặp lỗi.
        tmp_path.unlink(missing_ok=True)
        raise


def _get_system_ram_gb() -> tuple[float | None, float | None]:
    """Đọc tổng RAM và RAM khả dụng (đơn vị GB) theo cơ chế fallback đa nền tảng.

    Trả về:
        Bộ `(total_ram_gb, available_ram_gb)`; trả `(None, None)` nếu không truy vấn được.
    """
    # Ưu tiên `psutil` vì API nhất quán giữa Windows, Linux và macOS.
    try:
        # Thư viện tùy chọn nên bỏ qua kiểm tra import tĩnh khi môi trường thiếu psutil.
        import psutil  # type: ignore[import-not-found]

        vm = psutil.virtual_memory()
        return vm.total / (1024**3), vm.available / (1024**3)
    except Exception:
        pass

    # Nhánh Windows: gọi trực tiếp Win32 API `GlobalMemoryStatusEx` qua `ctypes`.
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                """Cấu trúc bộ nhớ Win32 `MEMORYSTATUSEX` ánh xạ từ kernel32."""

                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullTotalPhys / (1024**3), stat.ullAvailPhys / (1024**3)
        except Exception:
            pass
    else:
        # Nhánh POSIX (Linux/macOS): tính theo kích thước trang và số trang vật lý/khả dụng.
        try:
            page_size = os.sysconf("SC_PAGE_SIZE")
            phys_pages = os.sysconf("SC_PHYS_PAGES")
            avail_pages = os.sysconf("SC_AVPHYS_PAGES")
            total = (page_size * phys_pages) / (1024**3)
            avail = (page_size * avail_pages) / (1024**3)
            return total, avail
        except Exception:
            pass
    return None, None


def _resolve_training_workers() -> int:
    """Tính số worker huấn luyện song song an toàn theo cấu hình CPU và dung lượng RAM.

    Ưu tiên đọc `runtime_profile` (tránh circular import bằng import nội bộ), sau đó fallback
    về quy tắc bảo vệ OOM dựa trên `cpu_count` và RAM khả dụng.

    Trả về:
        Số nguyên nằm trong khoảng `[1, 4]`.
    """
    try:
        # Thử lấy cấu hình đã phát hiện sẵn từ `runtime_profile`; bỏ qua nếu không khả dụng.
        try:
            from src.runtime_profile import detect_runtime_profile

            prof = detect_runtime_profile()
            ml_workers = getattr(prof, "ml_train_workers", None)
            if isinstance(ml_workers, int) and ml_workers >= 1:
                return max(1, min(4, ml_workers))
        except Exception:
            pass

        # Với máy ít lõi hoặc RAM thấp, hạ về 1 worker để tránh tràn bộ nhớ.
        cpu_count = os.cpu_count() or 1
        if cpu_count <= 2:
            return 1
        total_gb, avail_gb = _get_system_ram_gb()
        if total_gb is not None and total_gb < 6.0:
            return 1
        if avail_gb is not None and avail_gb < 2.5:
            return 1
        # Chừa lại 1 lõi cho hệ điều hành và giới hạn trần 4 worker.
        return min(4, max(1, cpu_count - 1))
    except Exception:
        return 1


def _segment_chunk_worker(chunk: list[str]) -> list[str]:
    """Hàm worker tách từ tiếng Việt bằng `underthesea` cho một phân đoạn văn bản.

    Tham số:
        chunk: Danh sách chuỗi văn bản thuộc một mảnh xử lý của `ProcessPoolExecutor`.

    Trả về:
        Danh sách chuỗi đã tách từ dạng nối gạch dưới (`format="text"`).
    """
    # Import trong tiến trình con để tránh chi phí/lỗi tuần tự hóa module ở tiến trình cha.
    from underthesea import word_tokenize

    return [word_tokenize(str(t), format="text") for t in chunk]


def _fast_segment_batch(texts: Sequence[str], workers: int | None = None) -> list[str]:
    """Tách từ tiếng Việt theo lô có khử trùng lặp và tùy chọn chạy đa tiến trình.

    Tham số:
        texts: Chuỗi văn bản cần tách từ.
        workers: Số tiến trình mong muốn (mặc định tự tính qua `_resolve_training_workers`).

    Trả về:
        Danh sách văn bản đã tách từ khớp đúng thứ tự đầu vào; trả bản gốc nếu thiếu `underthesea`.
    """
    str_texts = [str(t) for t in texts]
    if not str_texts:
        return []
    # Kiểm tra nhanh xem môi trường có cài `underthesea` hay không trước khi tách song song.
    try:
        from underthesea import word_tokenize
    except Exception:
        return str_texts

    # Khử trùng lặp mà vẫn giữ thứ tự để giảm số lần gọi `word_tokenize` trên câu lặp lại.
    unique_texts = list(dict.fromkeys(str_texts))
    eff_workers = _resolve_training_workers() if workers is None else max(1, int(workers))

    seg_map: dict[str, str] | None = None
    # Chỉ mở ProcessPoolExecutor khi lô đủ lớn để bù chi phí khởi tạo tiến trình con.
    if len(str_texts) >= 1000 and len(unique_texts) >= 400 and eff_workers > 1:
        try:
            n_chunks = min(eff_workers * 2, len(unique_texts))
            chunk_size = max(1, math.ceil(len(unique_texts) / n_chunks))
            chunks = [
                unique_texts[i : i + chunk_size]
                for i in range(0, len(unique_texts), chunk_size)
            ]
            segmented_unique: list[str] = []
            with ProcessPoolExecutor(max_workers=eff_workers) as executor:
                for out_chunk in executor.map(_segment_chunk_worker, chunks):
                    segmented_unique.extend(out_chunk)
            if len(segmented_unique) == len(unique_texts):
                seg_map = dict(zip(unique_texts, segmented_unique))
        except Exception:
            # Nếu pool gặp lỗi (vd. môi trường bị giới hạn spawn), chuyển sang chạy tuần tự.
            seg_map = None

    # Nhánh chạy tuần tự cho lô nhỏ hoặc khi đa tiến trình thất bại.
    if seg_map is None:
        try:
            seg_map = {t: word_tokenize(t, format="text") for t in unique_texts}
        except Exception:
            return str_texts

    # Ánh xạ ngược kết quả đã tách từ về danh sách đầu vào đầy đủ (kể cả phần tử trùng).
    return [seg_map.get(t, t) for t in str_texts]


def _normalize_corpus_texts(
    texts: Sequence[str],
    labels: Sequence[str],
    language: str,
    segment_vi: bool = True,
    workers: int | None = None,
) -> tuple[list[str], list[str]]:
    """Chuẩn hóa đồng bộ văn bản corpus bằng `clean_comment_text()` giống hệt lúc suy luận.

    Tham số:
        texts: Danh sách bình luận thô.
        labels: Danh sách nhãn tương ứng.
        language: Mã ngôn ngữ (`"vi"` hoặc `"en"`).
        segment_vi: Có chạy tách từ tiếng Việt hay không.
        workers: Số worker tách từ (chỉ dùng cho tiếng Việt).

    Trả về:
        Cặp `(norm_texts, norm_labels)` đã loại bỏ chuỗi rỗng sau khi làm sạch.
    """
    clean_pairs: list[tuple[str, str]] = []
    # Làm sạch từng cặp và giữ lại các dòng còn nội dung khác rỗng.
    for txt, lbl in zip(texts, labels):
        cleaned = clean_comment_text(str(txt), normalize_teencode=True, language=language)
        if cleaned:
            clean_pairs.append((cleaned, str(lbl)))
    if not clean_pairs:
        return [], []
    norm_texts = [t for t, _ in clean_pairs]
    norm_labels = [l for _, l in clean_pairs]
    # Tách từ hàng loạt nếu là tiếng Việt và được bật cờ `segment_vi`.
    if language == "vi" and segment_vi:
        norm_texts = _fast_segment_batch(norm_texts, workers=workers)
    return norm_texts, norm_labels


def _build_feature_union(language: str, sample_count: int = 1000) -> FeatureUnion:
    """Xây dựng pipeline đặc trưng hợp nhất: word TF-IDF (1-3), char_wb TF-IDF (3-5) và 15 đặc trưng MXH.

    Tham số:
        language: Mã ngôn ngữ (`"vi"` hoặc `"en"`) truyền vào transformer từ điển.
        sample_count: Số mẫu huấn luyện để tự hạ `min_df=1` khi tập nhỏ (chế độ fallback).

    Trả về:
        Đối tượng `sklearn.pipeline.FeatureUnion` chưa fit.
    """
    # Hạ ngưỡng tần suất tài liệu tối thiểu khi tập dữ liệu dưới 200 mẫu để tránh rỗng từ vựng.
    min_word_df = 2 if sample_count >= 200 else 1
    min_char_df = 3 if sample_count >= 200 else 1
    return FeatureUnion(
        [
            # Nhánh n-gram từ (giữ dấu gạch dưới để bảo toàn từ ghép tiếng Việt đã tách).
            (
                "word_tfidf",
                TfidfVectorizer(
                    token_pattern=r"(?u)\b[\w_]{1,}\b",
                    ngram_range=(1, 3),
                    min_df=min_word_df,
                    max_df=0.95,
                    max_features=35000,
                    sublinear_tf=True,
                ),
            ),
            # Nhánh n-gram ký tự trong ranh giới từ để bắt teencode, biến thể chính tả và từ lặp.
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=min_char_df,
                    max_df=0.95,
                    max_features=30000,
                    sublinear_tf=True,
                ),
            ),
            # Nhánh 15 đặc trưng từ điển sắc thái và tín hiệu hình thức MXH (phi âm).
            (
                "social_lex",
                _SocialLexiconFeatureTransformer(language=language),
            ),
        ]
    )


def _load_vi_corpora() -> tuple[
    list[str], list[str], list[str], list[str], list[str], list[str], list[str], list[str]
]:
    """Tải corpus tiếng Việt từ HuggingFace (`vietnamese-SA-dataset` và `UIT-VSMEC`).

    Trả về:
        Bộ 8 danh sách: `(pol_tr_x, pol_tr_y, pol_te_x, pol_te_y, emo_tr_x, emo_tr_y, emo_te_x, emo_te_y)`.
    """
    import pandas as pd
    from huggingface_hub import hf_hub_download

    pol_train_texts: list[str] = []
    pol_train_labels: list[str] = []
    pol_test_texts: list[str] = []
    pol_test_labels: list[str] = []
    emo_train_texts: list[str] = []
    emo_train_labels: list[str] = []
    emo_test_texts: list[str] = []
    emo_test_labels: list[str] = []

    def _norm_pol(val: Any) -> str | None:
        """Chuẩn hóa nhãn sắc thái dạng chữ hoặc mã số (0/1/2) về `POS`/`NEU`/`NEG`."""
        up = str(val or "").strip().upper()
        if up in {"POS", "POSITIVE", "2"}:
            return "POS"
        if up in {"NEG", "NEGATIVE", "0"}:
            return "NEG"
        if up in {"NEU", "NEUTRAL", "1"}:
            return "NEU"
        return None

    # Nguồn 1: tập phân cực h-i-e-u/vietnamese-SA-dataset (bỏ dấu gạch dưới cũ để làm sạch đồng bộ lại).
    try:
        train_csv = hf_hub_download(
            repo_id="h-i-e-u/vietnamese-SA-dataset",
            filename="train_phobert.csv",
            repo_type="dataset",
        )
        test_csv = hf_hub_download(
            repo_id="h-i-e-u/vietnamese-SA-dataset",
            filename="test_phobert.csv",
            repo_type="dataset",
        )
        df_tr = pd.read_csv(train_csv)
        for txt, lbl in zip(df_tr["text"].fillna(""), df_tr["label"].fillna("")):
            norm_lbl = _norm_pol(lbl)
            clean_txt = str(txt).replace("_", " ").strip()
            if clean_txt and norm_lbl:
                pol_train_texts.append(clean_txt)
                pol_train_labels.append(norm_lbl)

        df_te = pd.read_csv(test_csv)
        for txt, lbl in zip(df_te["text"].fillna(""), df_te["label"].fillna("")):
            norm_lbl = _norm_pol(lbl)
            clean_txt = str(txt).replace("_", " ").strip()
            if clean_txt and norm_lbl:
                pol_test_texts.append(clean_txt)
                pol_test_labels.append(norm_lbl)
    except Exception as exc:
        print(f"[Cảnh báo] Không tải được h-i-e-u/vietnamese-SA-dataset: {exc}")

    # Nguồn 2: ura-hcmut/UIT-VSMEC (7 cảm xúc) đồng thời ánh xạ sang 3 nhãn Polarity để làm giàu dữ liệu.
    vsmec_pol_map = {
        "Enjoyment": "POS",
        "Anger": "NEG",
        "Disgust": "NEG",
        "Sadness": "NEG",
        "Fear": "NEG",
        "Surprise": "NEU",
        "Other": "NEU",
    }
    try:
        # Gộp train + validation vào tập huấn luyện và giữ nguyên split test để đánh giá.
        for split_name, fname in (
            ("train", "train.csv"),
            ("validation", "validation.csv"),
            ("test", "test.csv"),
        ):
            csv_path = hf_hub_download(
                repo_id="ura-hcmut/UIT-VSMEC",
                filename=fname,
                repo_type="dataset",
            )
            df_v = pd.read_csv(csv_path)
            for emo_raw, sent_raw in zip(
                df_v["Emotion"].fillna("Other"), df_v["Sentence"].fillna("")
            ):
                txt = str(sent_raw).strip()
                emo_name = str(emo_raw).strip()
                if emo_name not in EMOTION_LABELS:
                    emo_name = "Other"
                if not txt:
                    continue
                mapped_pol = vsmec_pol_map.get(emo_name, "NEU")
                if split_name == "test":
                    emo_test_texts.append(txt)
                    emo_test_labels.append(emo_name)
                    pol_test_texts.append(txt)
                    pol_test_labels.append(mapped_pol)
                else:
                    emo_train_texts.append(txt)
                    emo_train_labels.append(emo_name)
                    pol_train_texts.append(txt)
                    pol_train_labels.append(mapped_pol)
    except Exception as exc:
        print(f"[Cảnh báo] Không tải được ura-hcmut/UIT-VSMEC: {exc}")

    return (
        pol_train_texts,
        pol_train_labels,
        pol_test_texts,
        pol_test_labels,
        emo_train_texts,
        emo_train_labels,
        emo_test_texts,
        emo_test_labels,
    )


def _fetch_text_lines(url: str, timeout: int = 20) -> list[str]:
    """Tải nội dung văn bản từ URL và tách thành danh sách dòng đã cắt khoảng trắng.

    Tham số:
        url: Đường dẫn HTTP(S) cần tải.
        timeout: Thời gian chờ tối đa (giây).

    Trả về:
        Danh sách dòng chuỗi.
    """
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return [line.strip() for line in resp.text.splitlines()]


def _load_dair_ai_emotion(
    max_train: int = 6000,
    max_test: int = 1500,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Tải bộ `dair-ai/emotion` (6 cảm xúc chuẩn) với fallback HTTP rows API khi thiếu `pyarrow`.

    Tham số:
        max_train: Số mẫu huấn luyện tối đa cần lấy.
        max_test: Số mẫu kiểm thử tối đa cần lấy.

    Trả về:
        Bộ 4 danh sách `(tr_x, tr_y, te_x, te_y)`; trả các list rỗng nếu cả hai cách đều lỗi.
    """
    # Ánh xạ cả mã số lẫn tên gốc của `dair-ai/emotion` về tập nhãn `EMOTION_LABELS`.
    label_id_map = {
        0: "Sadness",
        1: "Enjoyment",
        2: "Enjoyment",
        3: "Anger",
        4: "Fear",
        5: "Surprise",
        "sadness": "Sadness",
        "joy": "Enjoyment",
        "love": "Enjoyment",
        "anger": "Anger",
        "fear": "Fear",
        "surprise": "Surprise",
    }

    def _map_lbl(raw: Any) -> str | None:
        """Quy đổi nhãn thô (số nguyên, chuỗi số hoặc tên chữ thường) sang nhãn chuẩn của hệ thống."""
        if isinstance(raw, (int, np.integer)):
            return label_id_map.get(int(raw))
        low = str(raw).strip().lower()
        if low.isdigit():
            return label_id_map.get(int(low))
        return label_id_map.get(low)

    tr_x: list[str] = []
    tr_y: list[str] = []
    te_x: list[str] = []
    te_y: list[str] = []

    # Ưu tiên đọc trực tiếp file parquet từ HuggingFace Hub (nhanh hơn nhiều so với phân trang API).
    try:
        import pandas as pd
        from huggingface_hub import hf_hub_download

        tr_pq = hf_hub_download(
            repo_id="dair-ai/emotion",
            filename="split/train-00000-of-00001.parquet",
            repo_type="dataset",
        )
        te_pq = hf_hub_download(
            repo_id="dair-ai/emotion",
            filename="split/test-00000-of-00001.parquet",
            repo_type="dataset",
        )
        df_tr = pd.read_parquet(tr_pq)
        df_te = pd.read_parquet(te_pq)
        for txt, lbl in zip(df_tr["text"].fillna(""), df_tr["label"]):
            m = _map_lbl(lbl)
            if str(txt).strip() and m:
                tr_x.append(str(txt).strip())
                tr_y.append(m)
                if len(tr_x) >= max_train:
                    break
        for txt, lbl in zip(df_te["text"].fillna(""), df_te["label"]):
            m = _map_lbl(lbl)
            if str(txt).strip() and m:
                te_x.append(str(txt).strip())
                te_y.append(m)
                if len(te_x) >= max_test:
                    break
        if tr_x and te_x:
            return tr_x, tr_y, te_x, te_y
    except Exception:
        # Xóa dữ liệu dở dang trước khi chuyển sang nhánh HTTP API.
        tr_x.clear()
        tr_y.clear()
        te_x.clear()
        te_y.clear()

    # Fallback: gọi API phân trang `datasets-server` (mỗi lần tối đa 100 dòng, giới hạn thấp hơn để tránh chờ lâu).
    try:
        base_api = "https://datasets-server.huggingface.co/rows"
        for split_name, limit_n, out_x, out_y in (
            ("train", min(max_train, 3000), tr_x, tr_y),
            ("test", min(max_test, 1000), te_x, te_y),
        ):
            offset = 0
            while offset < limit_n:
                batch_len = min(100, limit_n - offset)
                resp = requests.get(
                    base_api,
                    params={
                        "dataset": "dair-ai/emotion",
                        "config": "split",
                        "split": split_name,
                        "offset": offset,
                        "length": batch_len,
                    },
                    timeout=15,
                )
                resp.raise_for_status()
                rows = resp.json().get("rows") or []
                if not rows:
                    break
                for item in rows:
                    row = item.get("row") or {}
                    txt = str(row.get("text") or "").strip()
                    m = _map_lbl(row.get("label"))
                    if txt and m:
                        out_x.append(txt)
                        out_y.append(m)
                offset += len(rows)
                if len(rows) < batch_len:
                    break
        if tr_x and te_x:
            return tr_x, tr_y, te_x, te_y
    except Exception as exc:
        print(f"[Cảnh báo] Không tải được dair-ai/emotion: {exc}")

    return [], [], [], []


def _load_en_corpora() -> tuple[
    list[str], list[str], list[str], list[str], list[str], list[str], list[str], list[str]
]:
    """Tải dữ liệu Sentiment và Emotion tiếng Anh từ TweetEval và `dair-ai/emotion`.

    Trả về:
        Bộ 8 danh sách: `(pol_tr_x, pol_tr_y, pol_te_x, pol_te_y, emo_tr_x, emo_tr_y, emo_te_x, emo_te_y)`.
    """
    # Cấu hình URL gốc GitHub của TweetEval và bảng ánh xạ nhãn số về tên chuẩn.
    base = "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets"
    pol_map = {"0": "NEG", "1": "NEU", "2": "POS"}
    emo_map = {"0": "Anger", "1": "Enjoyment", "2": "Enjoyment", "3": "Sadness"}

    pol_train_x: list[str] = []
    pol_train_y: list[str] = []
    pol_test_x: list[str] = []
    pol_test_y: list[str] = []
    emo_train_x: list[str] = []
    emo_train_y: list[str] = []
    emo_test_x: list[str] = []
    emo_test_y: list[str] = []

    # Nguồn 1: TweetEval sentiment (3 lớp NEG/NEU/POS).
    try:
        tr_t = _fetch_text_lines(f"{base}/sentiment/train_text.txt")
        tr_l = _fetch_text_lines(f"{base}/sentiment/train_labels.txt")
        te_t = _fetch_text_lines(f"{base}/sentiment/test_text.txt")
        te_l = _fetch_text_lines(f"{base}/sentiment/test_labels.txt")
        for txt, lbl in zip(tr_t, tr_l):
            if txt and lbl in pol_map:
                pol_train_x.append(txt)
                pol_train_y.append(pol_map[lbl])
        for txt, lbl in zip(te_t, te_l):
            if txt and lbl in pol_map:
                pol_test_x.append(txt)
                pol_test_y.append(pol_map[lbl])
    except Exception as exc:
        print(f"[Cảnh báo] Không tải được TweetEval sentiment EN: {exc}")

    # Nguồn 2: TweetEval emotion (gộp joy và optimism thành Enjoyment).
    try:
        etr_t = _fetch_text_lines(f"{base}/emotion/train_text.txt")
        etr_l = _fetch_text_lines(f"{base}/emotion/train_labels.txt")
        ete_t = _fetch_text_lines(f"{base}/emotion/test_text.txt")
        ete_l = _fetch_text_lines(f"{base}/emotion/test_labels.txt")
        for txt, lbl in zip(etr_t, etr_l):
            if txt and lbl in emo_map:
                emo_train_x.append(txt)
                emo_train_y.append(emo_map[lbl])
        for txt, lbl in zip(ete_t, ete_l):
            if txt and lbl in emo_map:
                emo_test_x.append(txt)
                emo_test_y.append(emo_map[lbl])
    except Exception as exc:
        print(f"[Cảnh báo] Không tải được TweetEval emotion EN: {exc}")

    # Nguồn 3: bổ sung `dair-ai/emotion` để có thêm nhãn Fear và Surprise.
    d_tr_x, d_tr_y, d_te_x, d_te_y = _load_dair_ai_emotion()
    if d_tr_x:
        emo_train_x.extend(d_tr_x)
        emo_train_y.extend(d_tr_y)
    if d_te_x:
        emo_test_x.extend(d_te_x)
        emo_test_y.extend(d_te_y)

    return (
        pol_train_x,
        pol_train_y,
        pol_test_x,
        pol_test_y,
        emo_train_x,
        emo_train_y,
        emo_test_x,
        emo_test_y,
    )


def _evaluate_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> dict[str, Any]:
    """Tính Accuracy, Macro-F1, Weighted-F1, P/R/F1 theo từng lớp và ma trận nhầm lẫn.

    Tham số:
        y_true: Nhãn thực tế của tập đánh giá.
        y_pred: Nhãn dự đoán từ mô hình.
        labels: Thứ tự nhãn chuẩn cần báo cáo.

    Trả về:
        Dict metric đã làm tròn 4 chữ số thập phân kèm `confusion_matrix`.
    """
    # Chỉ giữ các nhãn thực sự xuất hiện trong `y_true` hoặc `y_pred` để báo cáo gọn và nhất quán.
    present_labels = [lbl for lbl in labels if lbl in set(y_true) or lbl in set(y_pred)]
    if not present_labels:
        present_labels = list(labels)

    # Tạo báo cáo phân loại dạng dict (zero_division=0 tránh cảnh báo khi lớp không có dự đoán).
    report = classification_report(
        y_true,
        y_pred,
        labels=present_labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=present_labels)
    per_class: dict[str, dict[str, Any]] = {}
    for lbl in present_labels:
        row = report.get(lbl, {})
        per_class[lbl] = {
            "precision": round(float(row.get("precision", 0.0)), 4),
            "recall": round(float(row.get("recall", 0.0)), 4),
            "f1": round(float(row.get("f1-score", 0.0)), 4),
            "support": int(row.get("support", 0)),
        }

    # Trả về bộ metric tổng thể và ma trận nhầm lẫn dạng số nguyên thuần (dễ serialize JSON).
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(present_labels),
            "matrix": [[int(v) for v in row] for row in cm.tolist()],
        },
    }


def _extract_top_features(
    vectorizer: FeatureUnion,
    linear_clf: Any,
    top_k: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """Rút trích `top_k` đặc trưng có trọng số dương lớn nhất cho từng lớp từ mô hình tuyến tính.

    Tham số:
        vectorizer: `FeatureUnion` đã fit để lấy tên đặc trưng.
        linear_clf: Bộ phân loại có thuộc tính `coef_` và `classes_` (vd. `LogisticRegression`).
        top_k: Số đặc trưng đứng đầu cần giữ mỗi lớp.

    Trả về:
        Dict ánh xạ tên lớp -> danh sách `{"feature", "weight"}`; trả `{}` nếu mô hình không hỗ trợ.
    """
    try:
        feat_names = vectorizer.get_feature_names_out()
        coef = getattr(linear_clf, "coef_", None)
        # Bỏ qua nếu mô hình không có ma trận trọng số tuyến tính.
        if coef is None:
            return {}
        classes = [str(c) for c in linear_clf.classes_]
        top_map: dict[str, list[dict[str, Any]]] = {}
        # Sắp xếp giảm dần trọng số từng lớp và chỉ giữ các đặc trưng có đóng góp dương.
        for idx, cls_name in enumerate(classes):
            row = coef[idx] if coef.ndim == 2 else coef
            top_indices = np.argsort(row)[::-1][:top_k]
            top_map[cls_name] = [
                {
                    "feature": str(feat_names[f_i]),
                    "weight": round(float(row[f_i]), 4),
                }
                for f_i in top_indices
                if float(row[f_i]) > 0
            ]
        return top_map
    except Exception:
        return {}


def _build_tree_pipeline() -> HistGradientBoostingClassifier:
    """Khởi tạo `HistGradientBoostingClassifier` chạy trực tiếp trên đặc trưng SVD(96) float32 + 15 tín hiệu MXH.

    Trả về:
        Instance `HistGradientBoostingClassifier` chưa huấn luyện.
    """
    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.07,
        max_depth=6,
        min_samples_leaf=20,
        l2_regularization=0.2,
        random_state=42,
    )


def _build_rf_pipeline(n_jobs: int = -1) -> _SmallBatchSafeRF:
    """Khởi tạo `_SmallBatchSafeRF` chạy trực tiếp trên đặc trưng SVD(96) float32 + 15 tín hiệu MXH.

    Tham số:
        n_jobs: Số luồng sử dụng khi huấn luyện và suy luận lô lớn.

    Trả về:
        Instance `_SmallBatchSafeRF` chưa huấn luyện.
    """
    return _SmallBatchSafeRF(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        n_jobs=n_jobs,
        small_batch_threshold=500,
        random_state=42,
    )


def _build_rbf_svm_pipeline(max_samples: int = 3500) -> _SubsampledClassifier:
    """Khởi tạo pipeline `StandardScaler` + `CalibratedClassifierCV(SVC(kernel='rbf'))` có giới hạn mẫu con.

    Tham số:
        max_samples: Số dòng tối đa dùng để fit kernel SVM nhằm giữ thời gian chạy CPU ổn định.

    Trả về:
        Instance `_SubsampledClassifier` bọc pipeline RBF-SVM.
    """
    return _SubsampledClassifier(
        estimator=Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "svc",
                    CalibratedClassifierCV(
                        SVC(
                            kernel="rbf",
                            C=1.5,
                            gamma="scale",
                            class_weight="balanced",
                            random_state=42,
                        ),
                        cv=3,
                        ensemble=False,
                    ),
                ),
            ]
        ),
        max_samples=max_samples,
        random_state=42,
    )


def _tune_classifier(
    factory: Any,
    grid: Sequence[dict[str, Any]],
    X_tr_sub: Any,
    y_tr_sub: Sequence[str],
    X_val_sub: Any,
    y_val_sub: Sequence[str],
    default_params: dict[str, Any],
    workers: int = 1,
) -> tuple[dict[str, Any], float]:
    """Dò lưới siêu tham số trên validation split theo tiêu chí Macro-F1 cao nhất.

    Tham số:
        factory: Hàm tạo estimator từ `**params`.
        grid: Danh sách cấu hình siêu tham số ứng viên.
        X_tr_sub, y_tr_sub: Tập con dùng để huấn luyện ứng viên.
        X_val_sub, y_val_sub: Tập validation nội bộ để chấm Macro-F1.
        default_params: Bộ tham số mặc định nếu mọi ứng viên đều lỗi.
        workers: Số luồng `joblib.Parallel` (`prefer="threads"`).

    Trả về:
        Cặp `(best_params, best_macro_f1)`.
    """
    grid_list = list(grid)
    best_params = dict(default_params)
    best_f1 = -1.0

    def _eval_candidate(params: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Huấn luyện và chấm điểm Macro-F1 cho một bộ siêu tham số ứng viên."""
        try:
            clf = factory(**params)
            clf.fit(X_tr_sub, y_tr_sub)
            preds = clf.predict(X_val_sub)
            score = float(f1_score(y_val_sub, preds, average="macro", zero_division=0))
            return dict(params), score
        except Exception:
            # Trả -1.0 để loại bỏ ứng viên lỗi mà không làm dừng cả vòng tìm kiếm.
            return dict(params), -1.0

    results: list[tuple[dict[str, Any], float]] | None = None
    # Chạy song song theo luồng khi có nhiều hơn 1 ứng viên và cho phép đa luồng.
    if workers > 1 and len(grid_list) > 1:
        try:
            results = joblib.Parallel(
                n_jobs=min(workers, len(grid_list)),
                prefer="threads",
            )(joblib.delayed(_eval_candidate)(params) for params in grid_list)
        except Exception:
            results = None

    # Fallback chạy tuần tự nếu `Parallel` gặp lỗi hoặc chỉ có 1 worker.
    if results is None:
        results = [_eval_candidate(params) for params in grid_list]

    # Chọn bộ tham số đạt Macro-F1 cao nhất trên tập validation.
    for params, score in results:
        if score > best_f1:
            best_f1 = score
            best_params = dict(params)
    return best_params, round(max(0.0, best_f1), 4)


def _fit_oof_ensemble(
    base_factories: dict[str, Any],
    X_train: Any,
    y_train: Sequence[str],
    classes: Sequence[str],
    val_scores: dict[str, float],
    meta_pool_names: Sequence[str] | None = None,
    workers: int = 1,
) -> tuple[dict[str, Any], Any, str, dict[str, Any]]:
    """Huấn luyện các mô hình cơ sở và chọn chiến lược tổ hợp dựa trên Macro-F1 out-of-fold (OOF).

    So sánh ba ứng viên trên 3-fold OOF khi đủ dữ liệu:
    1. `oof_stacking_lr`: `LogisticRegression` meta-learner trên top-5 mô hình (có inner-CV chọn `C`, `class_weight`).
    2. `top4_weighted_soft_vote`: trung bình xác suất top-4 mô hình với trọng số `max(0.05, F1 - 0.30)^2`.
    3. `top4_uniform_soft_vote`: trung bình đều top-4 mô hình.

    Tham số:
        base_factories: Ánh xạ tên mô hình -> hàm tạo estimator chưa fit.
        X_train, y_train: Dữ liệu huấn luyện đầy đủ.
        classes: Thứ tự nhãn mục tiêu cố định.
        val_scores: Điểm validation dùng làm trọng số fallback khi dữ liệu quá nhỏ để chạy OOF.
        meta_pool_names: Tập con mô hình được phép tham gia tổ hợp meta (mặc định toàn bộ).
        workers: Số luồng song song.

    Trả về:
        Bộ 4 phần tử `(fitted_bases, ensemble, best_method, selection_details)`.
    """
    y_arr = np.asarray(list(y_train), dtype=object)
    counts = Counter(y_arr.tolist())
    min_count = min(counts.values()) if counts else 0
    all_names = list(base_factories.keys())
    # Lọc danh sách ứng viên meta nằm trong `base_factories`.
    pool_names = [n for n in (meta_pool_names or all_names) if n in base_factories]
    if not pool_names:
        pool_names = list(all_names)
    classes_list = list(classes)

    def _fit_single_base(name: str) -> tuple[str, Any]:
        """Khởi tạo và fit một mô hình cơ sở trên toàn bộ tập huấn luyện."""
        clf = base_factories[name]()
        clf.fit(X_train, y_arr)
        return name, clf

    def _fit_all_bases() -> dict[str, Any]:
        """Fit toàn bộ mô hình cơ sở (song song theo luồng nếu `workers > 1`, ngược lại tuần tự)."""
        if workers > 1 and len(base_factories) > 1:
            try:
                pairs = joblib.Parallel(
                    n_jobs=min(workers, len(base_factories)),
                    prefer="threads",
                )(joblib.delayed(_fit_single_base)(name) for name in base_factories)
                return dict(pairs)
            except Exception:
                pass
        return {name: make_fn().fit(X_train, y_arr) for name, make_fn in base_factories.items()}

    fitted_bases: dict[str, Any] = {}
    # Chỉ chạy đánh giá 3-fold OOF khi mọi lớp có ít nhất 3 mẫu và tổng số dòng >= 30.
    if min_count >= 3 and len(y_arr) >= 30:
        n_splits = 3
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        folds = list(skf.split(np.zeros(len(y_arr)), y_arr))
        oof_blocks: dict[str, np.ndarray] = {
            name: np.zeros((len(y_arr), len(classes_list)), dtype=np.float64)
            for name in pool_names
        }

        def _run_oof_task(
            tr_idx: np.ndarray, va_idx: np.ndarray, name: str
        ) -> tuple[str, np.ndarray, np.ndarray]:
            """Huấn luyện một mô hình cơ sở trên 1 fold train và xuất xác suất căn chỉnh cho fold val."""
            clf = base_factories[name]()
            clf.fit(X_train[tr_idx], y_arr[tr_idx])
            probs = _OOFStackingEnsemble._extract_aligned_probs(
                clf, X_train[va_idx], classes_list
            )
            return name, va_idx, probs

        # Thực thi ma trận tác vụ (fold x model), song song nếu bật đa luồng.
        oof_results: list[tuple[str, np.ndarray, np.ndarray]] | None = None
        if workers > 1 and (len(folds) * len(pool_names)) > 1:
            try:
                oof_results = joblib.Parallel(
                    n_jobs=min(workers, len(folds) * len(pool_names)),
                    prefer="threads",
                )(
                    joblib.delayed(_run_oof_task)(tr_idx, va_idx, name)
                    for tr_idx, va_idx in folds
                    for name in pool_names
                )
            except Exception:
                oof_results = None

        if oof_results is None:
            oof_results = [
                _run_oof_task(tr_idx, va_idx, name)
                for tr_idx, va_idx in folds
                for name in pool_names
            ]

        # Điền xác suất OOF về đúng chỉ số dòng gốc.
        for name, va_idx, probs in oof_results:
            oof_blocks[name][va_idx] = probs

        # Chấm điểm OOF Macro-F1 cho từng mô hình cơ sở để xếp hạng.
        oof_f1_by_model: dict[str, float] = {}
        cls_arr = np.asarray(classes_list, dtype=object)
        for name in pool_names:
            oof_preds = cls_arr[np.argmax(oof_blocks[name], axis=1)]
            oof_f1_by_model[name] = round(
                float(f1_score(y_arr, oof_preds, average="macro", zero_division=0)),
                4,
            )

        ranked_models = sorted(pool_names, key=lambda n: oof_f1_by_model[n], reverse=True)
        top5_names = ranked_models[: min(5, len(ranked_models))]
        top4_names = ranked_models[: min(4, len(ranked_models))]

        # Ứng viên A: stacking LogisticRegression trên top-5, dò C và class_weight bằng 3-fold CV nội bộ.
        meta_X_top5 = _OOFStackingEnsemble._probs_dict_to_meta_features(oof_blocks, top5_names)
        best_stack_params = {"C": 0.5, "class_weight": None}
        best_stack_f1 = -1.0
        inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=123)
        for cw in (None, "balanced"):
            for c_val in (0.05, 0.1, 0.5, 1.0):
                inner_preds = np.empty(len(y_arr), dtype=object)
                for itr, iva in inner_skf.split(np.zeros(len(y_arr)), y_arr):
                    m_clf = LogisticRegression(
                        C=c_val,
                        max_iter=1000,
                        class_weight=cw,
                        random_state=42,
                    )
                    m_clf.fit(meta_X_top5[itr], y_arr[itr])
                    inner_preds[iva] = m_clf.predict(meta_X_top5[iva])
                score_a = float(f1_score(y_arr, inner_preds, average="macro", zero_division=0))
                if score_a > best_stack_f1:
                    best_stack_f1 = score_a
                    best_stack_params = {"C": c_val, "class_weight": cw}

        # Ứng viên B: bỏ phiếu mềm có trọng số bình phương theo độ vượt ngưỡng 0.30 của OOF Macro-F1.
        weights_b = {m: round(max(0.05, oof_f1_by_model[m] - 0.30) ** 2, 4) for m in top4_names}
        prob_b = np.zeros((len(y_arr), len(classes_list)), dtype=np.float64)
        total_wb = sum(weights_b.values()) or 1.0
        for m in top4_names:
            prob_b += (weights_b[m] / total_wb) * oof_blocks[m]
        preds_b = cls_arr[np.argmax(prob_b, axis=1)]
        f1_b = float(f1_score(y_arr, preds_b, average="macro", zero_division=0))

        # Ứng viên C: bỏ phiếu mềm đều giữa top-4 mô hình mạnh nhất.
        prob_c = sum(oof_blocks[m] for m in top4_names) / max(1, len(top4_names))
        preds_c = cls_arr[np.argmax(prob_c, axis=1)]
        f1_c = float(f1_score(y_arr, preds_c, average="macro", zero_division=0))

        # Huấn luyện lại toàn bộ mô hình cơ sở trên 100% tập train.
        fitted_bases = _fit_all_bases()

        candidates_f1 = {
            "oof_stacking_lr": round(best_stack_f1, 4),
            "top4_weighted_soft_vote": round(f1_b, 4),
            "top4_uniform_soft_vote": round(f1_c, 4),
        }
        # Chọn chiến lược đạt OOF Macro-F1 cao nhất.
        best_method = max(candidates_f1, key=candidates_f1.get)  # type: ignore[arg-type]
        selection_details: dict[str, Any] = {
            "selected_method": best_method,
            "oof_strategy_macro_f1": candidates_f1,
            "oof_base_macro_f1": oof_f1_by_model,
            "top5_stacking_models": top5_names,
            "top4_vote_models": top4_names,
            "stacking_best_params": best_stack_params,
        }

        # Đóng gói đối tượng ensemble tương ứng với chiến lược thắng cuộc.
        if best_method == "oof_stacking_lr":
            meta_clf = LogisticRegression(
                C=best_stack_params["C"],
                max_iter=1000,
                class_weight=best_stack_params["class_weight"],
                random_state=42,
            )
            meta_clf.fit(meta_X_top5, y_arr)
            ensemble: Any = _OOFStackingEnsemble(
                base_model_names=top5_names,
                classes=classes_list,
                base_models={m: fitted_bases[m] for m in top5_names},
                meta_model=meta_clf,
            )
        elif best_method == "top4_weighted_soft_vote":
            ensemble = _WeightedSoftVoteEnsemble(
                base_model_names=top4_names,
                weights=weights_b,
                classes=classes_list,
                base_models={m: fitted_bases[m] for m in top4_names},
            )
        else:
            ensemble = _WeightedSoftVoteEnsemble(
                base_model_names=top4_names,
                weights={m: 1.0 for m in top4_names},
                classes=classes_list,
                base_models={m: fitted_bases[m] for m in top4_names},
            )
        return fitted_bases, ensemble, best_method, selection_details

    # Fallback khi tập train quá nhỏ để chia 3-fold stratified: dùng weighted soft voting theo điểm validation.
    fitted_bases = _fit_all_bases()

    ensemble_ws = _WeightedSoftVoteEnsemble(
        base_model_names=pool_names,
        weights=val_scores,
        classes=classes_list,
        base_models={m: fitted_bases[m] for m in pool_names},
    )
    return fitted_bases, ensemble_ws, "weighted_soft_vote", {"selected_method": "weighted_soft_vote"}


class _LanguageMLBundle:
    """Quản lý cache, huấn luyện và suy luận toàn bộ mô hình ML cổ điển v4 cho một ngôn ngữ (`'vi'` hoặc `'en'`)."""

    def __init__(self, language: str, cache_dir: Path) -> None:
        """Khởi tạo trạng thái rỗng cho một ngôn ngữ cụ thể.

        Tham số:
            language: Mã ngôn ngữ (`"vi"` hoặc `"en"`).
            cache_dir: Thư mục chứa 3 file `.joblib` và `benchmark_metrics.json`.
        """
        self.language = language
        self.cache_dir = cache_dir
        # Nhánh Polarity (nạp tách core / extended để giảm thời gian khởi động).
        self.polarity_vectorizer: FeatureUnion | None = None
        self.polarity_models: dict[str, Any] = {}
        self.polarity_shared_svd: _SharedSVDSocialTransformer | None = None
        self.polarity_core_loaded: bool = False
        self.polarity_extended_loaded: bool = False
        # Nhánh Emotion (chỉ nạp khi có yêu cầu suy luận cảm xúc).
        self.emotion_vectorizer: FeatureUnion | None = None
        self.emotion_models: dict[str, Any] = {}
        self.emotion_loaded: bool = False
        # Thống kê benchmark và thời gian suy luận gần nhất theo từng mô hình.
        self.benchmark_metrics: dict[str, Any] = {}
        self.last_polarity_timings: dict[str, float] = {}
        self.last_emotion_timings: dict[str, float] = {}

    def _cache_paths(self) -> tuple[Path, Path, Path, Path]:
        """Trả về 4 đường dẫn cache chuẩn: `(polarity_core, polarity_extended, emotion, benchmark_json)`."""
        return (
            self.cache_dir / "polarity_core.joblib",
            self.cache_dir / "polarity_extended.joblib",
            self.cache_dir / "emotion_ml_model.joblib",
            self.cache_dir / "benchmark_metrics.json",
        )

    @staticmethod
    def _format_prob_predictions(
        probs_mat: np.ndarray,
        classes: Sequence[str],
        target_labels: Sequence[str],
        include_vi: bool = False,
    ) -> list[dict[str, Any]]:
        """Chuyển ma trận xác suất thành danh sách dict dự đoán chuẩn hóa cho báo cáo và ensemble.

        Tham số:
            probs_mat: Mảng xác suất `(N, C)` do estimator trả về.
            classes: Thứ tự nhãn tương ứng từng cột của `probs_mat`.
            target_labels: Tập nhãn đích cố định (`POLARITY_LABELS` hoặc `EMOTION_LABELS`).
            include_vi: Nếu `True`, thêm trường `label_vi` theo `EMOTION_VI_MAP`.

        Trả về:
            Danh sách dict gồm `label`, `confidence`, `scores` (và tùy chọn `label_vi`).
        """
        preds: list[dict[str, Any]] = []
        # Duyệt từng dòng xác suất, điền đủ khóa nhãn đích và làm tròn 4 chữ số thập phân.
        for row in probs_mat:
            score_map = {lbl: 0.0 for lbl in target_labels}
            for cls_name, p in zip(classes, row):
                if cls_name in score_map:
                    score_map[cls_name] = round(float(p), 4)
            # Chọn nhãn có xác suất lớn nhất sau khi ánh xạ về tập nhãn chuẩn.
            best_lbl = max(score_map, key=score_map.get)  # type: ignore[arg-type]
            item: dict[str, Any] = {
                "label": best_lbl,
                "confidence": score_map[best_lbl],
                "scores": score_map,
            }
            if include_vi:
                item["label_vi"] = EMOTION_VI_MAP.get(best_lbl, best_lbl)
            preds.append(item)
        return preds

    def load_or_train(
        self,
        force_retrain: bool = False,
        tune: bool = True,
        full_models: bool = False,
    ) -> dict[str, Any]:
        """Nạp cache ML v4 đúng schema hoặc huấn luyện lại toàn bộ Polarity (10+1) và Emotion (6+1).

        Tham số:
            force_retrain: Bỏ qua cache hiện có và huấn luyện lại từ đầu.
            tune: Bật dò lưới siêu tham số trên validation split 15%.
            full_models: Nếu `True`, nạp luôn `polarity_extended.joblib` ngay khi dùng cache.

        Trả về:
            Dict `benchmark_metrics` chứa cấu hình feature pipeline, kết quả test và top features.
        """
        core_path, ext_path, emo_path, bench_path = self._cache_paths()

        # Chỉ dùng lại cache khi đủ cả 4 file và khớp đúng `ML_BUNDLE_SCHEMA_VERSION`.
        if (
            not force_retrain
            and core_path.is_file()
            and ext_path.is_file()
            and emo_path.is_file()
            and bench_path.is_file()
        ):
            try:
                bench = json.loads(bench_path.read_text(encoding="utf-8"))
                core_bundle = joblib.load(core_path)
                if (
                    core_bundle.get("schema_version") == ML_BUNDLE_SCHEMA_VERSION
                    and bench.get("schema_version") == ML_BUNDLE_SCHEMA_VERSION
                ):
                    # Chỉ nạp nhánh core để khởi động nhanh; extended và emotion nạp lười khi cần.
                    self.polarity_vectorizer = core_bundle["vectorizer"]
                    self.polarity_models = dict(core_bundle["models"])
                    self.polarity_core_loaded = True
                    self.polarity_shared_svd = None
                    self.polarity_extended_loaded = False
                    self.emotion_vectorizer = None
                    self.emotion_models = {}
                    self.emotion_loaded = False
                    self.benchmark_metrics = bench
                    if full_models:
                        self._ensure_extended_polarity_loaded()
                    return self.benchmark_metrics
            except Exception as exc:
                print(f"[Cảnh báo] Không nạp được cache ML v4 ({self.language}): {exc}")

        # Tính số worker an toàn theo RAM/CPU trước khi tiền xử lý và huấn luyện.
        workers = _resolve_training_workers()
        print(
            f"[Classical ML v4 - {self.language.upper()}] Đang nạp dữ liệu & huấn luyện "
            f"bộ mô hình ML cổ điển (Generative, Linear, Margin/SVM, Tree-based + Smart Ensemble | workers={workers})..."
        )
        # Nạp corpus, chèn dữ liệu fallback/bổ sung nếu cần và chuẩn hóa văn bản đồng bộ theo ngôn ngữ.
        if self.language == "en":
            (
                pol_train_texts,
                pol_train_labels,
                pol_test_texts,
                pol_test_labels,
                emo_train_texts,
                emo_train_labels,
                emo_test_texts,
                emo_test_labels,
            ) = _load_en_corpora()

            # Khi offline hoặc tải thiếu (< 100 mẫu), dùng dữ liệu fallback lặp 6 lần; nếu đủ thì nối lặp 4 lần.
            if len(pol_train_texts) < 100:
                pol_train_texts = [t for t, _ in _FALLBACK_EN_POLARITY_DATA] * 6
                pol_train_labels = [l for _, l in _FALLBACK_EN_POLARITY_DATA] * 6
                pol_test_texts = [t for t, _ in _FALLBACK_EN_POLARITY_DATA]
                pol_test_labels = [l for _, l in _FALLBACK_EN_POLARITY_DATA]
            else:
                pol_train_texts.extend([t for t, _ in _FALLBACK_EN_POLARITY_DATA] * 4)
                pol_train_labels.extend([l for _, l in _FALLBACK_EN_POLARITY_DATA] * 4)

            # Nhân bản tập huấn luyện cảm xúc EN bổ sung (10x) để bù hai lớp hiếm Disgust và Other.
            emo_train_texts.extend([t for t, _ in _SUPPLEMENT_EN_EMOTION_TRAIN] * 10)
            emo_train_labels.extend([l for _, l in _SUPPLEMENT_EN_EMOTION_TRAIN] * 10)
            if not emo_test_texts:
                emo_test_texts = [t for t, _ in _SUPPLEMENT_EN_EMOTION_TEST]
                emo_test_labels = [l for _, l in _SUPPLEMENT_EN_EMOTION_TEST]
            else:
                extra_eval = [
                    (t, l)
                    for t, l in _SUPPLEMENT_EN_EMOTION_TEST
                    if l in {"Disgust", "Other"}
                ]
                emo_test_texts.extend([t for t, _ in extra_eval])
                emo_test_labels.extend([l for _, l in extra_eval])

            pol_train_texts, pol_train_labels = _normalize_corpus_texts(
                pol_train_texts, pol_train_labels, language="en", segment_vi=False, workers=workers
            )
            pol_test_texts, pol_test_labels = _normalize_corpus_texts(
                pol_test_texts, pol_test_labels, language="en", segment_vi=False, workers=workers
            )
            emo_train_texts, emo_train_labels = _normalize_corpus_texts(
                emo_train_texts, emo_train_labels, language="en", segment_vi=False, workers=workers
            )
            emo_test_texts, emo_test_labels = _normalize_corpus_texts(
                emo_test_texts, emo_test_labels, language="en", segment_vi=False, workers=workers
            )
        else:
            (
                pol_train_texts,
                pol_train_labels,
                pol_test_texts,
                pol_test_labels,
                emo_train_texts,
                emo_train_labels,
                emo_test_texts,
                emo_test_labels,
            ) = _load_vi_corpora()

            # Dùng corpus fallback cục bộ nếu không tải đủ mẫu Polarity hoặc Emotion tiếng Việt.
            if len(pol_train_texts) < 100:
                pol_train_texts = [t for t, _ in _FALLBACK_VI_POLARITY_DATA] * 5
                pol_train_labels = [l for _, l in _FALLBACK_VI_POLARITY_DATA] * 5
                pol_test_texts = [t for t, _ in _FALLBACK_VI_POLARITY_DATA]
                pol_test_labels = [l for _, l in _FALLBACK_VI_POLARITY_DATA]

            if len(emo_train_texts) < 100:
                emo_train_texts = [t for t, _ in _FALLBACK_VI_EMOTION_DATA] * 5
                emo_train_labels = [l for _, l in _FALLBACK_VI_EMOTION_DATA] * 5
                emo_test_texts = [t for t, _ in _FALLBACK_VI_EMOTION_DATA]
                emo_test_labels = [l for _, l in _FALLBACK_VI_EMOTION_DATA]

            # Làm sạch và tách từ tiếng Việt song song đồng bộ cho cả train và test.
            pol_train_texts, pol_train_labels = _normalize_corpus_texts(
                pol_train_texts, pol_train_labels, language="vi", segment_vi=True, workers=workers
            )
            pol_test_texts, pol_test_labels = _normalize_corpus_texts(
                pol_test_texts, pol_test_labels, language="vi", segment_vi=True, workers=workers
            )
            emo_train_texts, emo_train_labels = _normalize_corpus_texts(
                emo_train_texts, emo_train_labels, language="vi", segment_vi=True, workers=workers
            )
            emo_test_texts, emo_test_labels = _normalize_corpus_texts(
                emo_test_texts, emo_test_labels, language="vi", segment_vi=True, workers=workers
            )

        # --- PHA A: HUẤN LUYỆN VÀ ĐÁNH GIÁ CÁC MÔ HÌNH POLARITY ---
        self.polarity_vectorizer = _build_feature_union(
            language=self.language, sample_count=len(pol_train_texts)
        )
        X_train = self.polarity_vectorizer.fit_transform(pol_train_texts)
        X_test = self.polarity_vectorizer.transform(pol_test_texts)

        # Tham số mặc định và điểm validation khởi tạo cho 7 mô hình thưa.
        pol_tuned_params: dict[str, dict[str, Any]] = {
            "tfidf_nb": {"alpha": 0.5},
            "tfidf_cnb": {"alpha": 0.5, "norm": False},
            "tfidf_lr": {"C": 1.0, "class_weight": None},
            "tfidf_ridge": {"alpha": 1.0, "class_weight": None},
            "tfidf_sgd": {"loss": "log_loss", "alpha": 5e-5, "class_weight": None},
            "tfidf_svm": {"C": 0.5, "class_weight": None},
            "tfidf_nbsvm": {"C": 0.5, "class_weight": None},
        }
        pol_val_scores: dict[str, float] = {k: 1.0 for k in POLARITY_MODEL_KEYS[:-1]}

        # Dò siêu tham số trên split 85/15 stratified nếu bật `tune` và dữ liệu đủ đại diện mỗi lớp.
        if tune and len(pol_train_labels) >= 60 and min(Counter(pol_train_labels).values()) >= 4:
            tr_i, va_i = train_test_split(
                np.arange(len(pol_train_labels)),
                test_size=0.15,
                random_state=42,
                stratify=pol_train_labels,
            )
            X_tr_sub, X_va_sub = X_train[tr_i], X_train[va_i]
            y_tr_sub = [pol_train_labels[i] for i in tr_i]
            y_va_sub = [pol_train_labels[i] for i in va_i]

            pol_tuned_params["tfidf_nb"], pol_val_scores["tfidf_nb"] = _tune_classifier(
                lambda **kw: MultinomialNB(**kw),
                [{"alpha": 0.2}, {"alpha": 0.5}, {"alpha": 1.0}],
                X_tr_sub,
                y_tr_sub,
                X_va_sub,
                y_va_sub,
                {"alpha": 0.5},
                workers=workers,
            )
            pol_tuned_params["tfidf_cnb"], pol_val_scores["tfidf_cnb"] = _tune_classifier(
                lambda **kw: ComplementNB(norm=False, **kw),
                [{"alpha": 0.2}, {"alpha": 0.5}, {"alpha": 1.0}],
                X_tr_sub,
                y_tr_sub,
                X_va_sub,
                y_va_sub,
                {"alpha": 0.5},
                workers=workers,
            )
            pol_tuned_params["tfidf_cnb"]["norm"] = False
            pol_tuned_params["tfidf_lr"], pol_val_scores["tfidf_lr"] = _tune_classifier(
                lambda **kw: LogisticRegression(max_iter=1500, random_state=42, **kw),
                [
                    {"C": c_v, "class_weight": cw}
                    for cw in (None, "balanced")
                    for c_v in (0.5, 1.0, 2.0)
                ],
                X_tr_sub,
                y_tr_sub,
                X_va_sub,
                y_va_sub,
                {"C": 1.0, "class_weight": None},
                workers=workers,
            )
            pol_tuned_params["tfidf_ridge"], pol_val_scores["tfidf_ridge"] = _tune_classifier(
                lambda **kw: RidgeClassifier(random_state=42, **kw),
                [
                    {"alpha": a_v, "class_weight": cw}
                    for cw in (None, "balanced")
                    for a_v in (0.5, 1.0, 2.0)
                ],
                X_tr_sub,
                y_tr_sub,
                X_va_sub,
                y_va_sub,
                {"alpha": 1.0, "class_weight": None},
                workers=workers,
            )
            pol_tuned_params["tfidf_sgd"], pol_val_scores["tfidf_sgd"] = _tune_classifier(
                lambda **kw: SGDClassifier(max_iter=1500, tol=1e-4, random_state=42, **kw),
                [
                    {"loss": ls, "alpha": a_v, "class_weight": cw}
                    for ls in ("log_loss", "modified_huber")
                    for cw in (None, "balanced")
                    for a_v in (1e-5, 5e-5)
                ],
                X_tr_sub,
                y_tr_sub,
                X_va_sub,
                y_va_sub,
                {"loss": "log_loss", "alpha": 5e-5, "class_weight": None},
                workers=workers,
            )
            pol_tuned_params["tfidf_svm"], pol_val_scores["tfidf_svm"] = _tune_classifier(
                lambda **kw: LinearSVC(max_iter=3000, random_state=42, **kw),
                [
                    {"C": c_v, "class_weight": cw}
                    for cw in (None, "balanced")
                    for c_v in (0.25, 0.5, 1.0)
                ],
                X_tr_sub,
                y_tr_sub,
                X_va_sub,
                y_va_sub,
                {"C": 0.5, "class_weight": None},
                workers=workers,
            )
            pol_tuned_params["tfidf_nbsvm"], pol_val_scores["tfidf_nbsvm"] = _tune_classifier(
                lambda **kw: _NBSVMClassifier(cv=2, random_state=42, **kw),
                [
                    {"C": 0.25, "class_weight": None},
                    {"C": 0.5, "class_weight": None},
                ],
                X_tr_sub,
                y_tr_sub,
                X_va_sub,
                y_va_sub,
                {"C": 0.5, "class_weight": None},
                workers=workers,
            )

        # Đóng băng bản sao tham số cuối cùng trước khi truyền vào lambda factory để tránh lỗi late-binding.
        nb_p = dict(pol_tuned_params["tfidf_nb"])
        cnb_p = {**pol_tuned_params["tfidf_cnb"], "norm": False}
        lr_p = dict(pol_tuned_params["tfidf_lr"])
        ridge_p = dict(pol_tuned_params["tfidf_ridge"])
        sgd_p = dict(pol_tuned_params["tfidf_sgd"])
        svm_p = dict(pol_tuned_params["tfidf_svm"])
        nbsvm_p = dict(pol_tuned_params["tfidf_nbsvm"])

        # Khai báo factory cho 7 mô hình chạy trực tiếp trên ma trận TF-IDF + Social thưa.
        pol_sparse_factories: dict[str, Any] = {
            "tfidf_nb": lambda: MultinomialNB(**nb_p),
            "tfidf_cnb": lambda: ComplementNB(**cnb_p),
            "tfidf_lr": lambda: LogisticRegression(max_iter=1500, random_state=42, **lr_p),
            "tfidf_ridge": lambda: CalibratedClassifierCV(
                RidgeClassifier(random_state=42, **ridge_p),
                cv=3,
                method="sigmoid",
            ),
            "tfidf_sgd": lambda: SGDClassifier(
                max_iter=1500, tol=1e-4, random_state=42, **sgd_p
            ),
            "tfidf_svm": lambda: CalibratedClassifierCV(
                LinearSVC(max_iter=3000, random_state=42, **svm_p),
                cv=3,
                method="sigmoid",
            ),
            "tfidf_nbsvm": lambda: _NBSVMClassifier(cv=2, random_state=42, **nbsvm_p),
        }

        # Chỉ đưa 5 mô hình tuyến tính/SVM mạnh nhất vào nhóm ứng viên meta-ensemble để giảm nhiễu từ Naive Bayes.
        pol_meta_pool = (
            "tfidf_lr",
            "tfidf_ridge",
            "tfidf_sgd",
            "tfidf_svm",
            "tfidf_nbsvm",
        )
        fitted_sparse_pol, pol_ensemble, pol_ens_method, pol_sel_details = _fit_oof_ensemble(
            base_factories=pol_sparse_factories,
            X_train=X_train,
            y_train=pol_train_labels,
            classes=POLARITY_LABELS,
            val_scores=pol_val_scores,
            meta_pool_names=pol_meta_pool,
            workers=workers,
        )

        # Fit 1 TruncatedSVD(96) float32 dùng chung cho RBF-SVM, RandomForest và HistGradientBoosting.
        self.polarity_shared_svd = _SharedSVDSocialTransformer(
            n_components=96,
            n_social_features=15,
            random_state=42,
            dtype=np.float32,
        )
        X_svd_train = self.polarity_shared_svd.fit_transform(X_train)
        X_svd_test = self.polarity_shared_svd.transform(X_test)

        # Huấn luyện 3 mô hình phi tuyến/cây trên không gian nén đặc SVD(96) + 15 Social.
        fitted_svd_pol: dict[str, Any] = {
            "tfidf_rbf_svm": _build_rbf_svm_pipeline(max_samples=3500).fit(
                X_svd_train, pol_train_labels
            ),
            "tfidf_rf": _build_rf_pipeline(n_jobs=-1).fit(X_svd_train, pol_train_labels),
            "tfidf_tree": _build_tree_pipeline().fit(X_svd_train, pol_train_labels),
        }

        # Hợp nhất đủ 10 mô hình cơ sở và 1 meta-ensemble cho tác vụ Polarity.
        self.polarity_models = {
            **fitted_sparse_pol,
            **fitted_svd_pol,
            "ml_ensemble": pol_ensemble,
        }

        # Đánh giá từng mô hình Polarity trên đúng không gian đặc trưng (SVD hoặc thưa).
        pol_bench: dict[str, dict[str, Any]] = {}
        for name, clf in self.polarity_models.items():
            eval_X = X_svd_test if name in SVD_POLARITY_MODEL_KEYS else X_test
            preds = [str(p) for p in clf.predict(eval_X)]
            metrics = _evaluate_predictions(pol_test_labels, preds, POLARITY_LABELS)
            if name in pol_tuned_params:
                metrics["best_params"] = pol_tuned_params[name]
            pol_bench[name] = metrics

        # --- PHA B: HUẤN LUYỆN VÀ ĐÁNH GIÁ CÁC MÔ HÌNH EMOTION ---
        e_train_x, e_test_x, e_train_y, e_test_y = (
            emo_train_texts,
            emo_test_texts,
            emo_train_labels,
            emo_test_labels,
        )
        # Nếu corpus không có sẵn split test, tự tách 15% từ tập huấn luyện để đánh giá.
        if not e_test_x:
            e_train_x, e_test_x, e_train_y, e_test_y = train_test_split(
                emo_train_texts,
                emo_train_labels,
                test_size=0.15,
                random_state=42,
                stratify=emo_train_labels if len(set(emo_train_labels)) > 1 else None,
            )

        self.emotion_vectorizer = _build_feature_union(
            language=self.language, sample_count=len(e_train_x)
        )
        Xe_train = self.emotion_vectorizer.fit_transform(e_train_x)
        Xe_test = self.emotion_vectorizer.transform(e_test_x)

        # Tham số mặc định và điểm validation khởi tạo cho 6 mô hình cảm xúc cơ sở.
        emo_tuned_params: dict[str, dict[str, Any]] = {
            "emo_cnb": {"alpha": 0.5, "norm": False},
            "emo_lr": {"C": 2.0, "class_weight": None},
            "emo_ridge": {"alpha": 1.0, "class_weight": None},
            "emo_svm": {"C": 0.5, "class_weight": None},
            "emo_nbsvm": {"C": 0.5, "class_weight": None},
            "emo_sgd": {"loss": "log_loss", "alpha": 5e-5, "class_weight": None},
        }
        emo_val_scores: dict[str, float] = {k: 1.0 for k in EMOTION_MODEL_KEYS[:-1]}

        # Dò lưới siêu tham số cho nhánh Emotion trên validation split 15% khi đủ mẫu mỗi lớp.
        if tune and len(e_train_y) >= 50 and min(Counter(e_train_y).values()) >= 4:
            etr_i, eva_i = train_test_split(
                np.arange(len(e_train_y)),
                test_size=0.15,
                random_state=42,
                stratify=e_train_y,
            )
            Xe_tr_sub, Xe_va_sub = Xe_train[etr_i], Xe_train[eva_i]
            ye_tr_sub = [e_train_y[i] for i in etr_i]
            ye_va_sub = [e_train_y[i] for i in eva_i]

            # Dò tham số làm trơn alpha cho ComplementNB (giữ norm=False để không triệt tiêu độ lớn đặc trưng).
            emo_tuned_params["emo_cnb"], emo_val_scores["emo_cnb"] = _tune_classifier(
                lambda **kw: ComplementNB(norm=False, **kw),
                [{"alpha": 0.2}, {"alpha": 0.5}, {"alpha": 1.0}],
                Xe_tr_sub,
                ye_tr_sub,
                Xe_va_sub,
                ye_va_sub,
                {"alpha": 0.5},
                workers=workers,
            )
            emo_tuned_params["emo_cnb"]["norm"] = False
            # Dò C và class_weight cho LogisticRegression, RidgeClassifier, LinearSVC, NBSVM và SGD.
            emo_tuned_params["emo_lr"], emo_val_scores["emo_lr"] = _tune_classifier(
                lambda **kw: LogisticRegression(max_iter=1500, random_state=42, **kw),
                [
                    {"C": c_v, "class_weight": cw}
                    for cw in (None, "balanced")
                    for c_v in (0.5, 1.0, 2.0)
                ],
                Xe_tr_sub,
                ye_tr_sub,
                Xe_va_sub,
                ye_va_sub,
                {"C": 2.0, "class_weight": None},
                workers=workers,
            )
            emo_tuned_params["emo_ridge"], emo_val_scores["emo_ridge"] = _tune_classifier(
                lambda **kw: RidgeClassifier(random_state=42, **kw),
                [
                    {"alpha": a_v, "class_weight": cw}
                    for cw in (None, "balanced")
                    for a_v in (0.5, 1.0, 2.0)
                ],
                Xe_tr_sub,
                ye_tr_sub,
                Xe_va_sub,
                ye_va_sub,
                {"alpha": 1.0, "class_weight": None},
                workers=workers,
            )
            emo_tuned_params["emo_svm"], emo_val_scores["emo_svm"] = _tune_classifier(
                lambda **kw: LinearSVC(max_iter=3000, random_state=42, **kw),
                [
                    {"C": c_v, "class_weight": cw}
                    for cw in (None, "balanced")
                    for c_v in (0.25, 0.5, 1.0)
                ],
                Xe_tr_sub,
                ye_tr_sub,
                Xe_va_sub,
                ye_va_sub,
                {"C": 0.5, "class_weight": None},
                workers=workers,
            )
            emo_tuned_params["emo_nbsvm"], emo_val_scores["emo_nbsvm"] = _tune_classifier(
                lambda **kw: _NBSVMClassifier(cv=2, random_state=42, **kw),
                [
                    {"C": 0.25, "class_weight": None},
                    {"C": 0.5, "class_weight": None},
                ],
                Xe_tr_sub,
                ye_tr_sub,
                Xe_va_sub,
                ye_va_sub,
                {"C": 0.5, "class_weight": None},
                workers=workers,
            )
            emo_tuned_params["emo_sgd"], emo_val_scores["emo_sgd"] = _tune_classifier(
                lambda **kw: SGDClassifier(max_iter=1500, tol=1e-4, random_state=42, **kw),
                [
                    {"loss": ls, "alpha": a_v, "class_weight": cw}
                    for ls in ("log_loss", "modified_huber")
                    for cw in (None, "balanced")
                    for a_v in (1e-5, 5e-5)
                ],
                Xe_tr_sub,
                ye_tr_sub,
                Xe_va_sub,
                ye_va_sub,
                {"loss": "log_loss", "alpha": 5e-5, "class_weight": None},
                workers=workers,
            )

        # Tách đóng băng tham số đã chọn cho 6 mô hình cảm xúc cơ sở trước khi tạo lambda factory.
        ecnb_p = {**emo_tuned_params["emo_cnb"], "norm": False}
        elr_p = dict(emo_tuned_params["emo_lr"])
        eridge_p = dict(emo_tuned_params["emo_ridge"])
        esvm_p = dict(emo_tuned_params["emo_svm"])
        enbsvm_p = dict(emo_tuned_params["emo_nbsvm"])
        esgd_p = dict(emo_tuned_params["emo_sgd"])

        # Khai báo factory cho 6 mô hình cảm xúc chạy trên ma trận thưa TF-IDF + Social.
        emo_factories: dict[str, Any] = {
            "emo_cnb": lambda: ComplementNB(**ecnb_p),
            "emo_lr": lambda: LogisticRegression(max_iter=1500, random_state=42, **elr_p),
            "emo_ridge": lambda: CalibratedClassifierCV(
                RidgeClassifier(random_state=42, **eridge_p),
                cv=3,
                method="sigmoid",
            ),
            "emo_svm": lambda: CalibratedClassifierCV(
                LinearSVC(max_iter=3000, random_state=42, **esvm_p),
                cv=3,
                method="sigmoid",
            ),
            "emo_nbsvm": lambda: _NBSVMClassifier(cv=2, random_state=42, **enbsvm_p),
            "emo_sgd": lambda: SGDClassifier(
                max_iter=1500, tol=1e-4, random_state=42, **esgd_p
            ),
        }

        # Huấn luyện 6 mô hình cơ sở và chọn chiến lược tổ hợp Emotion theo OOF Macro-F1.
        fitted_emo, emo_ensemble, emo_ens_method, emo_sel_details = _fit_oof_ensemble(
            base_factories=emo_factories,
            X_train=Xe_train,
            y_train=e_train_y,
            classes=EMOTION_LABELS,
            val_scores=emo_val_scores,
            workers=workers,
        )
        self.emotion_models = {**fitted_emo, "emo_ensemble": emo_ensemble}

        # Chấm điểm từng mô hình Emotion trên tập kiểm thử 7 nhãn.
        emo_bench: dict[str, dict[str, Any]] = {}
        for name, clf in self.emotion_models.items():
            preds = [str(p) for p in clf.predict(Xe_test)]
            metrics = _evaluate_predictions(e_test_y, preds, EMOTION_LABELS)
            if name in emo_tuned_params:
                metrics["best_params"] = emo_tuned_params[name]
            emo_bench[name] = metrics

        # Gom báo cáo benchmark kèm top-10 đặc trưng có trọng số dương cao nhất từ LogisticRegression.
        self.benchmark_metrics = {
            "schema_version": ML_BUNDLE_SCHEMA_VERSION,
            "language": self.language,
            "feature_pipeline": [
                "word_tfidf(1-3)",
                "char_wb_tfidf(3-5)",
                "social_lexicon_features(15)",
                "shared_svd(96, float32)",
            ],
            "polarity_train_size": len(pol_train_texts),
            "polarity_test_size": len(pol_test_texts),
            "polarity_ensemble_method": pol_ens_method,
            "polarity_ensemble_selection": pol_sel_details,
            "polarity_models": pol_bench,
            "emotion_train_size": len(e_train_x),
            "emotion_test_size": len(e_test_x),
            "emotion_ensemble_method": emo_ens_method,
            "emotion_ensemble_selection": emo_sel_details,
            "emotion_models": emo_bench,
            "top_features": {
                "polarity": _extract_top_features(
                    self.polarity_vectorizer, self.polarity_models["tfidf_lr"], top_k=10
                ),
                "emotion": _extract_top_features(
                    self.emotion_vectorizer, self.emotion_models["emo_lr"], top_k=10
                ),
            },
        }

        # Tách riêng nhóm core và extended của Polarity để hỗ trợ nạp lười khi suy luận.
        core_models = {
            k: self.polarity_models[k]
            for k in CORE_POLARITY_MODEL_KEYS
            if k in self.polarity_models
        }
        ext_models = {
            k: self.polarity_models[k]
            for k in EXTENDED_POLARITY_MODEL_KEYS
            if k in self.polarity_models
        }

        # Ghi nguyên tử cả 4 artifact cache ra đĩa để tránh hỏng file nếu dừng đột ngột.
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        _atomic_joblib_dump(
            {
                "schema_version": ML_BUNDLE_SCHEMA_VERSION,
                "vectorizer": self.polarity_vectorizer,
                "models": core_models,
            },
            core_path,
            compress=1,
        )
        _atomic_joblib_dump(
            {
                "schema_version": ML_BUNDLE_SCHEMA_VERSION,
                "shared_svd": self.polarity_shared_svd,
                "models": ext_models,
            },
            ext_path,
            compress=1,
        )
        _atomic_joblib_dump(
            {
                "schema_version": ML_BUNDLE_SCHEMA_VERSION,
                "vectorizer": self.emotion_vectorizer,
                "models": self.emotion_models,
            },
            emo_path,
            compress=1,
        )
        _atomic_write_text(
            json.dumps(self.benchmark_metrics, ensure_ascii=False, indent=2),
            bench_path,
        )

        # Đánh dấu toàn bộ nhánh đã sẵn sàng trong bộ nhớ.
        self.polarity_core_loaded = True
        self.polarity_extended_loaded = True
        self.emotion_loaded = True
        return self.benchmark_metrics

    def _ensure_extended_polarity_loaded(self) -> None:
        """Nạp lười `polarity_extended.joblib` (NB, CNB, RBF-SVM, RF, HistGB và SVD dùng chung)."""
        # Đảm bảo nhánh core đã nạp trước vì extended dùng chung `polarity_vectorizer`.
        if not self.polarity_core_loaded or self.polarity_vectorizer is None:
            self.load_or_train(force_retrain=False, full_models=False)
        if self.polarity_extended_loaded:
            return
        _, ext_path, _, _ = self._cache_paths()
        if ext_path.is_file():
            try:
                ext_bundle = joblib.load(ext_path)
                if ext_bundle.get("schema_version") == ML_BUNDLE_SCHEMA_VERSION:
                    self.polarity_shared_svd = ext_bundle.get("shared_svd")
                    self.polarity_models.update(ext_bundle["models"])
                    self.polarity_extended_loaded = True
                    return
            except Exception as exc:
                print(
                    f"[Cảnh báo] Không nạp được polarity_extended.joblib ({self.language}): {exc}"
                )
        # Fallback: huấn luyện lại toàn bộ nếu file extended thiếu, hỏng hoặc lệch schema.
        self.load_or_train(force_retrain=True, full_models=True)

    def _ensure_emotion_loaded(self) -> None:
        """Nạp lười `emotion_ml_model.joblib`; huấn luyện lại nếu cache thiếu hoặc lệch schema."""
        if (
            self.emotion_loaded
            and self.emotion_vectorizer is not None
            and self.emotion_models
        ):
            return
        _, _, emo_path, _ = self._cache_paths()
        if emo_path.is_file():
            try:
                emo_bundle = joblib.load(emo_path)
                if emo_bundle.get("schema_version") == ML_BUNDLE_SCHEMA_VERSION:
                    self.emotion_vectorizer = emo_bundle["vectorizer"]
                    self.emotion_models = dict(emo_bundle["models"])
                    self.emotion_loaded = True
                    return
            except Exception as exc:
                print(
                    f"[Cảnh báo] Không nạp được emotion_ml_model.joblib ({self.language}): {exc}"
                )
        self.load_or_train(force_retrain=True, full_models=False)

    def ensure_loaded(self, full_models: bool = False) -> None:
        """Đảm bảo nhánh Polarity core (và extended nếu `full_models=True`) đã nằm trong RAM.

        Tham số:
            full_models: Nếu `True`, nạp thêm 5 mô hình mở rộng cùng bộ nén SVD dùng chung.
        """
        if (
            not self.polarity_core_loaded
            or self.polarity_vectorizer is None
            or not self.polarity_models
        ):
            self.load_or_train(force_retrain=False, full_models=full_models)
        elif full_models and not self.polarity_extended_loaded:
            self._ensure_extended_polarity_loaded()

    def predict_polarity_all(
        self,
        texts: Sequence[str],
        full_models: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Suy luận đồng thời các mô hình Polarity trên một lô văn bản và tái sử dụng xác suất cho ensemble.

        Tham số:
            texts: Danh sách bình luận đã làm sạch (và đã tách từ nếu là tiếng Việt).
            full_models: `True` để chạy đủ 10+1 mô hình; `False` để chỉ chạy nhóm core và các phụ thuộc của ensemble.

        Trả về:
            Dict ánh xạ tên mô hình -> danh sách kết quả dự đoán chuẩn hóa kèm ghi nhận `last_polarity_timings`.
        """
        self.ensure_loaded(full_models=full_models)
        assert self.polarity_vectorizer is not None
        self.last_polarity_timings = {}
        if not texts:
            return {}

        # Biến đổi đặc trưng TF-IDF + Social một lần duy nhất rồi dùng chung cho mọi mô hình.
        t_vec0 = time.perf_counter()
        X = self.polarity_vectorizer.transform([str(t) for t in texts])
        vec_sec = time.perf_counter() - t_vec0
        outputs: dict[str, list[dict[str, Any]]] = {}

        # Xác định tập mô hình cơ sở cần chạy (luôn bao gồm các mô hình phụ thuộc của `ml_ensemble`).
        all_base_names = [
            k for k in POLARITY_MODEL_KEYS if k != "ml_ensemble" and k in self.polarity_models
        ]
        ens = self.polarity_models.get("ml_ensemble")
        if full_models:
            base_names = all_base_names
        else:
            ens_deps = set(getattr(ens, "base_model_names", ()) or ()) if ens is not None else set()
            needed = (set(CORE_POLARITY_MODEL_KEYS) - {"ml_ensemble"}) | ens_deps
            base_names = [k for k in all_base_names if k in needed]

        # Chỉ biến đổi SVD(96) float32 khi thực sự có mô hình thuộc `SVD_POLARITY_MODEL_KEYS` cần chạy.
        X_svd: np.ndarray | None = None
        if (
            full_models
            and self.polarity_shared_svd is not None
            and any(name in SVD_POLARITY_MODEL_KEYS for name in base_names)
        ):
            t_svd0 = time.perf_counter()
            X_svd = self.polarity_shared_svd.transform(X)
            self.last_polarity_timings["_shared_svd"] = round(time.perf_counter() - t_svd0, 4)

        # Chạy từng mô hình cơ sở và đo thời gian riêng vào `last_polarity_timings`.
        for name in base_names:
            t_m0 = time.perf_counter()
            clf = self.polarity_models[name]
            model_X = X_svd if (name in SVD_POLARITY_MODEL_KEYS and X_svd is not None) else X
            probs_mat = clf.predict_proba(model_X)
            classes = [str(c) for c in clf.classes_]
            outputs[name] = self._format_prob_predictions(
                probs_mat, classes, POLARITY_LABELS, include_vi=False
            )
            self.last_polarity_timings[name] = round(time.perf_counter() - t_m0, 4)

        # Tính `ml_ensemble` từ xác suất sẵn có để không phải suy luận lặp lại mô hình nền.
        if ens is not None:
            t_ens0 = time.perf_counter()
            if hasattr(ens, "predict_proba_from_base_probs") and all(
                m in outputs for m in getattr(ens, "base_model_names", ())
            ):
                probs_mat = ens.predict_proba_from_base_probs(outputs)
            else:
                probs_mat = ens.predict_proba(X)
            classes = [str(c) for c in ens.classes_]
            outputs["ml_ensemble"] = self._format_prob_predictions(
                probs_mat, classes, POLARITY_LABELS, include_vi=False
            )
            self.last_polarity_timings["ml_ensemble"] = round(time.perf_counter() - t_ens0, 4)

        self.last_polarity_timings["_vectorizer"] = round(vec_sec, 4)
        return outputs

    def predict_polarity_batch(
        self,
        texts: Sequence[str],
        full_models: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Tên gọi tương thích chuyển tiếp sang `predict_polarity_all`."""
        return self.predict_polarity_all(texts, full_models=full_models)

    def predict_emotion_all(
        self,
        texts: Sequence[str],
        full_models: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Suy luận đồng thời các mô hình 7 cảm xúc trên một lô văn bản và ghi thời gian chạy.

        Tham số:
            texts: Danh sách bình luận đã làm sạch (và đã tách từ nếu là tiếng Việt).
            full_models: `True` để chạy đủ 6+1 mô hình; `False` để chỉ chạy nhóm core và phụ thuộc ensemble.

        Trả về:
            Dict ánh xạ tên mô hình -> danh sách kết quả dự đoán có kèm `label_vi`.
        """
        self._ensure_emotion_loaded()
        assert self.emotion_vectorizer is not None
        self.last_emotion_timings = {}
        if not texts:
            return {}

        # Biến đổi đặc trưng TF-IDF + Social dùng chung cho mọi mô hình cảm xúc.
        t_vec0 = time.perf_counter()
        X = self.emotion_vectorizer.transform([str(t) for t in texts])
        vec_sec = time.perf_counter() - t_vec0
        outputs: dict[str, list[dict[str, Any]]] = {}

        # Xác định tập mô hình cơ sở cần suy luận.
        all_base_names = [
            k for k in EMOTION_MODEL_KEYS if k != "emo_ensemble" and k in self.emotion_models
        ]
        ens = self.emotion_models.get("emo_ensemble")
        if full_models:
            base_names = all_base_names
        else:
            ens_deps = set(getattr(ens, "base_model_names", ()) or ()) if ens is not None else set()
            needed = (set(CORE_EMOTION_MODEL_KEYS) - {"emo_ensemble"}) | ens_deps
            base_names = [k for k in all_base_names if k in needed]

        # Chạy từng mô hình cảm xúc cơ sở và định dạng kèm nhãn tiếng Việt.
        for name in base_names:
            t_m0 = time.perf_counter()
            clf = self.emotion_models[name]
            probs_mat = clf.predict_proba(X)
            classes = [str(c) for c in clf.classes_]
            outputs[name] = self._format_prob_predictions(
                probs_mat, classes, EMOTION_LABELS, include_vi=True
            )
            self.last_emotion_timings[name] = round(time.perf_counter() - t_m0, 4)

        # Tổng hợp `emo_ensemble` từ xác suất đã tính của các mô hình nền.
        if ens is not None:
            t_ens0 = time.perf_counter()
            if hasattr(ens, "predict_proba_from_base_probs") and all(
                m in outputs for m in getattr(ens, "base_model_names", ())
            ):
                probs_mat = ens.predict_proba_from_base_probs(outputs)
            else:
                probs_mat = ens.predict_proba(X)
            classes = [str(c) for c in ens.classes_]
            outputs["emo_ensemble"] = self._format_prob_predictions(
                probs_mat, classes, EMOTION_LABELS, include_vi=True
            )
            self.last_emotion_timings["emo_ensemble"] = round(time.perf_counter() - t_ens0, 4)

        self.last_emotion_timings["_vectorizer"] = round(vec_sec, 4)
        return outputs

    def predict_emotion_batch(
        self,
        texts: Sequence[str],
        full_models: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Tên gọi tương thích chuyển tiếp sang `predict_emotion_all`."""
        return self.predict_emotion_all(texts, full_models=full_models)


class ClassicalMLSuite:
    """Bộ điều phối ML cổ điển song ngữ (VI & EN) cho cả Polarity (10+1) và Emotion (6+1).

    Định tuyến từng bình luận trong batch về đúng `_LanguageMLBundle` rồi gộp kết quả theo
    thứ tự chỉ số ban đầu.
    """

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> None:
        """Khởi tạo hai bundle riêng biệt cho tiếng Việt (`vi/`) và tiếng Anh (`en/`).

        Tham số:
            cache_dir: Thư mục gốc chứa các thư mục con ngôn ngữ.
        """
        self.cache_dir = Path(cache_dir)
        self.bundles: dict[str, _LanguageMLBundle] = {
            "vi": _LanguageMLBundle("vi", self.cache_dir / "vi"),
            "en": _LanguageMLBundle("en", self.cache_dir / "en"),
        }
        self.benchmark_metrics: dict[str, Any] = {}
        self.last_polarity_timings: dict[str, float] = {}
        self.last_emotion_timings: dict[str, float] = {}

    def load_or_train(
        self,
        language: str = "vi",
        force_retrain: bool = False,
        tune: bool = True,
        full_models: bool = False,
    ) -> dict[str, Any]:
        """Nạp hoặc huấn luyện bundle cho một ngôn ngữ và lưu benchmark vào `self.benchmark_metrics`.

        Tham số:
            language: Mã ngôn ngữ (`"vi"` hoặc `"en"`).
            force_retrain: Bỏ qua cache cũ để huấn luyện lại.
            tune: Có dò lưới siêu tham số trên validation split hay không.
            full_models: Có nạp luôn nhóm mô hình Polarity mở rộng hay không.

        Trả về:
            Dict `benchmark_metrics` của ngôn ngữ vừa nạp/huấn luyện.
        """
        lang = "en" if language == "en" else "vi"
        metrics = self.bundles[lang].load_or_train(
            force_retrain=force_retrain,
            tune=tune,
            full_models=full_models,
        )
        self.benchmark_metrics[lang] = metrics
        return metrics

    def ensure_loaded(self, language: str = "vi", full_models: bool = False) -> None:
        """Đảm bảo bundle của ngôn ngữ chỉ định đã nạp xong nhánh Polarity cần dùng.

        Tham số:
            language: Mã ngôn ngữ (`"vi"` hoặc `"en"`).
            full_models: Có nạp thêm nhóm extended Polarity hay không.
        """
        lang = "en" if language == "en" else "vi"
        self.bundles[lang].ensure_loaded(full_models=full_models)
        self.benchmark_metrics[lang] = self.bundles[lang].benchmark_metrics

    def predict_polarity_all(
        self,
        segmented_texts: Sequence[str],
        languages: Sequence[str] | None = None,
        full_models: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Định tuyến từng bình luận qua bundle đúng ngôn ngữ rồi gộp dự đoán Polarity theo thứ tự gốc.

        Tham số:
            segmented_texts: Danh sách bình luận đã làm sạch (và đã tách từ nếu là tiếng Việt).
            languages: Danh sách mã ngôn ngữ tương ứng từng bình luận (mặc định `"vi"`).
            full_models: `True` để suy luận đủ 10+1 mô hình; `False` để chạy nhóm core.

        Trả về:
            Dict ánh xạ tên mô hình -> danh sách kết quả dự đoán có đủ phần tử cho mọi mẫu đầu vào.
        """
        self.last_polarity_timings = {}
        n = len(segmented_texts)
        if n == 0:
            return {}

        # Chia chỉ số mẫu theo ngôn ngữ để gom batch suy luận riêng cho VI và EN.
        langs = list(languages) if languages is not None else ["vi"] * n
        vi_idx = [i for i, l in enumerate(langs) if l != "en"]
        en_idx = [i for i, l in enumerate(langs) if l == "en"]

        merged: dict[str, list[dict[str, Any] | None]] = {}

        def _merge_branch(
            indices: list[int],
            branch_res: dict[str, list[dict[str, Any]]],
            branch_timings: dict[str, float],
        ) -> None:
            """Đặt dự đoán của một nhánh ngôn ngữ về đúng vị trí ban đầu và cộng dồn thời gian chạy."""
            for m_name, items in branch_res.items():
                if m_name not in merged:
                    merged[m_name] = [None] * n
                for orig_i, pred in zip(indices, items):
                    merged[m_name][orig_i] = pred
            for m_name, t_val in branch_timings.items():
                self.last_polarity_timings[m_name] = round(
                    self.last_polarity_timings.get(m_name, 0.0) + float(t_val), 4
                )

        # Chạy nhánh tiếng Việt nếu batch có ít nhất 1 bình luận VI.
        if vi_idx:
            self.ensure_loaded("vi", full_models=full_models)
            vi_res = self.bundles["vi"].predict_polarity_all(
                [segmented_texts[i] for i in vi_idx],
                full_models=full_models,
            )
            _merge_branch(vi_idx, vi_res, self.bundles["vi"].last_polarity_timings)

        # Chạy nhánh tiếng Anh nếu batch có ít nhất 1 bình luận EN.
        if en_idx:
            self.ensure_loaded("en", full_models=full_models)
            en_res = self.bundles["en"].predict_polarity_all(
                [segmented_texts[i] for i in en_idx],
                full_models=full_models,
            )
            _merge_branch(en_idx, en_res, self.bundles["en"].last_polarity_timings)

        # Chỉ giữ các mô hình thực sự chạy đủ trên tất cả mẫu hợp lệ (tránh lệch khóa giữa VI và EN).
        out: dict[str, list[dict[str, Any]]] = {}
        for k, v in merged.items():
            if all(item is not None for item in v):
                out[k] = [item for item in v if item is not None]
        return out

    def predict_polarity_batch(
        self,
        segmented_texts: Sequence[str],
        languages: Sequence[str] | None = None,
        full_models: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Tên gọi tương thích chuyển tiếp sang `predict_polarity_all`."""
        return self.predict_polarity_all(
            segmented_texts,
            languages=languages,
            full_models=full_models,
        )

    def predict_emotion_all(
        self,
        segmented_texts: Sequence[str],
        languages: Sequence[str] | None = None,
        full_models: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Định tuyến từng bình luận qua bundle Emotion đúng ngôn ngữ và gộp kết quả theo thứ tự gốc.

        Tham số:
            segmented_texts: Danh sách bình luận đã làm sạch (và đã tách từ nếu là tiếng Việt).
            languages: Danh sách mã ngôn ngữ tương ứng từng bình luận (mặc định `"vi"`).
            full_models: `True` để chạy đủ 6+1 mô hình cảm xúc; `False` để chạy nhóm core.

        Trả về:
            Dict ánh xạ tên mô hình -> danh sách kết quả dự đoán có `label_vi`.
        """
        self.last_emotion_timings = {}
        n = len(segmented_texts)
        if n == 0:
            return {}
        # Tách chỉ số bình luận theo ngôn ngữ để suy luận gom lô.
        langs = list(languages) if languages is not None else ["vi"] * n
        vi_idx = [i for i, l in enumerate(langs) if l != "en"]
        en_idx = [i for i, l in enumerate(langs) if l == "en"]

        merged: dict[str, list[dict[str, Any] | None]] = {}

        def _merge_branch(
            indices: list[int],
            branch_res: dict[str, list[dict[str, Any]]],
            branch_timings: dict[str, float],
        ) -> None:
            """Ghi dự đoán cảm xúc của một nhánh ngôn ngữ về đúng vị trí gốc và cộng dồn thời gian."""
            for m_name, items in branch_res.items():
                if m_name not in merged:
                    merged[m_name] = [None] * n
                for orig_i, pred in zip(indices, items):
                    merged[m_name][orig_i] = pred
            for m_name, t_val in branch_timings.items():
                self.last_emotion_timings[m_name] = round(
                    self.last_emotion_timings.get(m_name, 0.0) + float(t_val), 4
                )

        # Chạy nhánh cảm xúc tiếng Việt và đồng bộ lại benchmark nếu có huấn luyện lại.
        if vi_idx:
            vi_res = self.bundles["vi"].predict_emotion_all(
                [segmented_texts[i] for i in vi_idx],
                full_models=full_models,
            )
            if self.bundles["vi"].benchmark_metrics:
                self.benchmark_metrics["vi"] = self.bundles["vi"].benchmark_metrics
            _merge_branch(vi_idx, vi_res, self.bundles["vi"].last_emotion_timings)

        # Chạy nhánh cảm xúc tiếng Anh và đồng bộ lại benchmark nếu có huấn luyện lại.
        if en_idx:
            en_res = self.bundles["en"].predict_emotion_all(
                [segmented_texts[i] for i in en_idx],
                full_models=full_models,
            )
            if self.bundles["en"].benchmark_metrics:
                self.benchmark_metrics["en"] = self.bundles["en"].benchmark_metrics
            _merge_branch(en_idx, en_res, self.bundles["en"].last_emotion_timings)

        # Chỉ giữ lại các mô hình có đầy đủ dự đoán cho toàn bộ batch.
        out: dict[str, list[dict[str, Any]]] = {}
        for k, v in merged.items():
            if all(item is not None for item in v):
                out[k] = [item for item in v if item is not None]
        return out

    def predict_emotion_batch(
        self,
        segmented_texts: Sequence[str],
        languages: Sequence[str] | None = None,
        full_models: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Tên gọi tương thích chuyển tiếp sang `predict_emotion_all`."""
        return self.predict_emotion_all(
            segmented_texts,
            languages=languages,
            full_models=full_models,
        )


def _print_benchmark_report(lang: str, metrics: dict[str, Any]) -> None:
    """In bảng tóm tắt Accuracy, Macro-F1 và Weighted-F1 cho cả Polarity và Emotion ra stdout.

    Tham số:
        lang: Mã ngôn ngữ đang báo cáo (`"vi"` hoặc `"en"`).
        metrics: Dict `benchmark_metrics` của bundle ngôn ngữ đó.
    """
    print(f"\n=== BENCHMARK CLASSICAL ML v4 ({lang.upper()}) ===")
    print(f"- Feature Pipeline: {' + '.join(metrics.get('feature_pipeline', []))}")
    print(
        f"- Polarity ({metrics.get('polarity_train_size')} train / {metrics.get('polarity_test_size')} test) "
        f"| Ensemble: {metrics.get('polarity_ensemble_method')}"
    )
    # In kết quả từng mô hình Polarity.
    for name, m in (metrics.get("polarity_models") or {}).items():
        print(
            f"  * {name:14s} | Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | "
            f"Weighted-F1={m['weighted_f1']:.4f}"
        )
    print(
        f"- Emotion  ({metrics.get('emotion_train_size')} train / {metrics.get('emotion_test_size')} test) "
        f"| Ensemble: {metrics.get('emotion_ensemble_method')}"
    )
    # In kết quả từng mô hình Emotion.
    for name, m in (metrics.get("emotion_models") or {}).items():
        print(
            f"  * {name:14s} | Acc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f} | "
            f"Weighted-F1={m['weighted_f1']:.4f}"
        )


def main() -> None:
    """Điểm vào CLI để nạp, huấn luyện lại và in báo cáo benchmark Classical ML v4 song ngữ."""
    parser = argparse.ArgumentParser(
        description="Huấn luyện và benchmark bộ mô hình Classical ML v4 song ngữ (VI & EN)."
    )
    parser.add_argument(
        "--lang",
        nargs="+",
        choices=["vi", "en"],
        default=["vi", "en"],
        help="Ngôn ngữ cần nạp hoặc huấn luyện lại.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Bỏ qua cache cũ và huấn luyện lại từ đầu.",
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Tắt bước validation tuning để huấn luyện nhanh với tham số mặc định.",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_CACHE_DIR),
        help="Thư mục lưu model cache và benchmark_metrics.json.",
    )
    args = parser.parse_args()

    # Nạp hoặc huấn luyện tuần tự từng ngôn ngữ được truyền qua `--lang` rồi in kết quả.
    suite = ClassicalMLSuite(cache_dir=args.cache_dir)
    for lang in args.lang:
        metrics = suite.load_or_train(
            language=lang,
            force_retrain=args.retrain,
            tune=not args.no_tune,
        )
        _print_benchmark_report(lang, metrics)


# Import lại từ tên package đầy đủ để pickle/joblib luôn dùng đúng đường dẫn module `src.models.classical_ml`.
if __name__ == "__main__":
    from src.models.classical_ml import main as _module_main

    _module_main()
