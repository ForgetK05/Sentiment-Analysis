from __future__ import annotations

import contextlib
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from tqdm import tqdm

from src.models.classical_ml import (
    DEFAULT_CACHE_DIR,
    EMOTION_LABELS,
    EMOTION_VI_MAP,
    BilingualLexiconScorer,
    ClassicalMLSuite,
)
from src.preprocessing.text_cleaner import PreprocessedComment
from src.runtime_profile import (
    RuntimeProfile,
    apply_cpu_thread_settings,
    detect_runtime_profile,
)

logger = logging.getLogger(__name__)

DEFAULT_VISOBERT_MODEL = "5CD-AI/Vietnamese-Sentiment-visobert"
DEFAULT_PHOBERT_SENTIMENT_MODEL = "wonrax/phobert-base-vietnamese-sentiment"
DEFAULT_PHOBERT_EMOTION_MODEL = "visolex/phobert-emotion"

DEFAULT_EN_SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
DEFAULT_EN_EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"

LABEL_VI_MAP: dict[str, str] = {
    "POS": "Tích cực",
    "NEG": "Tiêu cực",
    "NEU": "Trung tính",
}

_FEAR_CUES = (
    "sợ quá", "lo quá", "lo lắng", "hoang mang", "hãi", "run quá", "ớn lạnh",
    "scared", "terrified", "afraid", "creepy", "fear",
)
_ANGER_CUES = (
    "tức quá", "bực mình", "cay cú", "thù luôn", "phẫn nộ", "đấm", "điên tiết",
    "furious", "pissed off", "angry",
)
_DISGUST_CUES = (
    "mắc ói", "vô duyên", "kinh tởm", "tởm", "ghê tởm", "đơm đặt", "giả tạo", "lố bịch",
    "disgusting", "gross", "cringe", "pathetic",
)
_SADNESS_CUES = (
    "buồn quá", "khóc", "tội quá", "tội nghiệp", "thất vọng", "tụt năng lượng", "chán quá",
    "heartbroken", "depressing", "disappointed",
)
_JOY_CUES = (
    "vui quá", "hạnh phúc", "tuyệt vời", "mừng cho", "yêu thương", "thăng hoa", "dễ thương",
    "peak", "fire", "smooth", "incredible", "so cute", "freaking good",
)

_NEGATION_PREFIX_PATTERN = re.compile(
    r"(?<!\w)(không|không hề|chưa hề|ko|k|chẳng|chả|đâu có|not|no|never|hardly)\s+$",
    flags=re.IGNORECASE | re.UNICODE,
)

_EMPATHY_OR_PRAISE_PATTERN = re.compile(
    r"(?<!\w)("
    r"xúc động|tự hào|thương quá|thương thật|quá đỉnh|đỉnh thật|thật sự đỉnh|"
    r"xuất sắc|hay quá|tuyệt vời|mãi đỉnh|xứng đáng|nghị lực|hiên ngang|bùng nổ"
    r")(?!\w)",
    flags=re.IGNORECASE | re.UNICODE,
)

_PLAYFUL_LAUGH_PATTERN = re.compile(
    r"(😂|🤣|😆|😹|haha|hihi|hehe|kkk+)",
    flags=re.IGNORECASE | re.UNICODE,
)

_HARSH_INSULT_PATTERN = re.compile(
    r"(?<!\w)(ngu|rác|tởm|kinh tởm|cút|nhục|thất đức|lừa đảo|ghê tởm|vô học|mất dạy)(?!\w)",
    flags=re.IGNORECASE | re.UNICODE,
)

_AGREEMENT_CUE_PATTERN = re.compile(
    r"(?<!\w)("
    r"đúng rồi|đồng tình|đồng ý|chuẩn luôn|chuẩn quá|chuẩn|chính xác|quá đúng|nói đúng|"
    r"rất đúng|ủng hộ|công nhận|hợp lý|thuyết phục|tán thành|thật sự đúng|"
    r"so true|totally agree|agreed|agree|facts|preach|spot on|exactly|well said|fair point|"
    r"valid point|couldn't agree more|you're right|that's true"
    r")(?!\w)",
    flags=re.IGNORECASE | re.UNICODE,
)
_DISAGREEMENT_CUE_PATTERN = re.compile(
    r"(?<!\w)("
    r"sai rồi|sai hoàn toàn|không đúng|vô lý|xạo|bịp|lấp liếm|nói bừa|nói phét|nói xàm|tào lao|dắt mũi|"
    r"ngụy biện|phản đối|không đồng ý|cố chấp|ảo tưởng|lạc hậu|chẳng đúng|đâu có đúng|"
    r"disagree|not true|wrong|bullshit|cap|lying|liar|nonsense|propaganda|biased|delusional|"
    r"makes no sense|fake|clickbait"
    r")(?!\w)",
    flags=re.IGNORECASE | re.UNICODE,
)
_CONTROVERSY_MARKERS = (
    "bóc phốt", "chỉ trích", "drama", "tranh luận", "tranh cãi", "phản biện", "tiêu cực",
)
_HUMOR_MEDIA_MARKERS = (
    "hài", "troll", "parody", "skit", "giải trí", "châm biếm", "tiểu phẩm", "cà khịa",
)


@lru_cache(maxsize=2048)
def _compile_word_boundary_pattern(term: str) -> re.Pattern[str]:
    """Cache regex ranh giới từ cho từ khóa cảm xúc và thực thể video."""
    return re.compile(rf"(?<!\w){re.escape(term.lower())}(?!\w)", flags=re.UNICODE)


def _has_active_pattern(text: str, pattern: re.Pattern[str]) -> bool:
    """Kiểm tra pattern có xuất hiện và KHÔNG bị phủ định ngay phía trước."""
    src = text or ""
    for m in pattern.finditer(src):
        prefix = src[max(0, m.start() - 18) : m.start()]
        if not _NEGATION_PREFIX_PATTERN.search(prefix):
            return True
    return False


def _coerce_media_dict(media_result: Any) -> dict[str, Any] | None:
    if media_result is None:
        return None
    if hasattr(media_result, "to_dict"):
        data = media_result.to_dict()
        return data if isinstance(data, dict) else None
    if isinstance(media_result, dict):
        return media_result
    return None


def _compute_context_alignment(
    cleaned_text: str,
    polarity_label: str,
    polarity_confidence: float,
    has_sarcasm_signal: bool,
    is_on_topic: bool,
    media_dict: dict[str, Any] | None,
) -> tuple[str, bool]:
    """Xác định mối liên hệ cảm xúc giữa bình luận với nội dung video và cờ cần thẩm định sâu."""
    if not media_dict:
        return "", False

    if has_sarcasm_signal:
        return "Nghi ngờ mỉa mai / Cần AI kiểm tra ngữ cảnh", True

    has_agree = _has_active_pattern(cleaned_text, _AGREEMENT_CUE_PATTERN)
    has_disagree = _has_active_pattern(cleaned_text, _DISAGREEMENT_CUE_PATTERN)

    context_meta_text = " ".join(
        str(media_dict.get(k) or "")
        for k in ("muc_dich_chinh", "sac_thai_noi_dung", "quan_diem_noi_dung", "chu_de_chinh", "the_loai_noi_dung")
    ).lower()
    is_controversial_video = any(m in context_meta_text for m in _CONTROVERSY_MARKERS)

    if not is_on_topic:
        if polarity_label == "POS" and has_agree:
            return "Ủng hộ / Tích cực với video", False
        if polarity_label == "NEG" and has_disagree:
            return "Phản bác / Tiêu cực với video", False
        return "Ít liên quan / Bình luận ngoài lề", False

    if polarity_label == "POS":
        if has_disagree:
            return "Nghi ngờ mỉa mai / Phản bác (cần AI kiểm tra)", True
        return "Ủng hộ / Tích cực với nội dung video", False

    if polarity_label == "NEG":
        if has_disagree:
            return "Phản bác / Chỉ trích nội dung video", False
        if has_agree or is_controversial_video:
            return "Bức xúc / Tiêu cực về chủ đề video (cần xét đồng tình hay công kích)", True
        return "Tiêu cực đối với nội dung video", False

    if polarity_confidence < 0.70:
        return "Thảo luận trung lập về chủ đề video (cần kiểm tra ẩn ý)", True
    return "Thảo luận trung lập về chủ đề video", False


@dataclass
class AnalyzedComment:
    """Kết quả phân tích đa tầng song ngữ (ML cổ điển + DL chuyên biệt + Hybrid + Ngữ cảnh video)."""

    comment_id: str
    username: str
    nickname: str
    likes: int
    reply_count: int
    created_at: str
    language: str  # "vi" | "en"
    original_text: str
    cleaned_text: str
    segmented_text: str
    is_duplicate: bool
    has_sarcasm_signal: bool
    needs_audit: bool
    # Nhãn & điểm hệ thống Hybrid chính
    polarity_label: str
    polarity_vi: str
    polarity_confidence: float
    polarity_score: float  # Điểm cực tính liên tục [-1.0, +1.0] nhất quán với polarity_label
    polarity_probs: dict[str, float]
    # Cảm xúc 7 cung bậc
    emotion_label: str
    emotion_vi: str
    emotion_confidence: float
    # Dự đoán từng mô hình riêng lẻ để so sánh đối chiếu
    pred_nb: str
    pred_lr: str
    pred_svm: str
    pred_lexicon: str
    pred_visobert: str     # Chỉ chạy cho comment 'vi' ở chế độ hybrid (rỗng nếu 'en' hoặc classical)
    pred_dl_primary: str   # PhoBERT ('vi') / Twitter-RoBERTa ('en') ở chế độ hybrid
    emotion_ml_label: str
    is_reply: bool = False
    parent_comment_id: str = ""
    is_on_topic: bool = False
    context_relevance: float = 0.0
    matched_video_terms: list[str] = field(default_factory=list)
    context_alignment: str = ""
    pred_phobert: str = ""
    pred_roberta: str = ""
    dl_primary_model: str = ""
    pred_cnb: str = ""
    pred_ridge: str = ""
    pred_sgd: str = ""
    pred_nbsvm: str = ""
    pred_rbf_svm: str = ""
    pred_rf: str = ""
    pred_tree: str = ""
    pred_ml_ensemble: str = ""
    pred_emo_cnb: str = ""
    pred_emo_lr: str = ""
    pred_emo_ridge: str = ""
    pred_emo_svm: str = ""
    pred_emo_nbsvm: str = ""
    pred_emo_sgd: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_polarity_score(
    probs: dict[str, float],
    polarity_label: str,
    emotion_label: str,
    emotion_conf: float,
) -> float:
    """Tính điểm cực tính liên tục [-1.0, +1.0] mượt theo biên độ tự tin và nhất quán với nhãn."""
    p_pos = float(probs.get("POS", 0.0))
    p_neg = float(probs.get("NEG", 0.0))
    p_neu = float(probs.get("NEU", 0.0))

    sorted_p = sorted([p_pos, p_neg, p_neu], reverse=True)
    margin = max(0.0, sorted_p[0] - sorted_p[1])

    nudge = 0.0
    if emotion_label in {"Anger", "Disgust"} and emotion_conf >= 0.55:
        nudge = -0.06 * emotion_conf
    elif emotion_label in {"Sadness", "Fear"} and emotion_conf >= 0.60:
        nudge = -0.03 * emotion_conf
    elif emotion_label == "Enjoyment" and emotion_conf >= 0.55:
        nudge = 0.05 * emotion_conf

    raw = (p_pos - p_neg) * (0.65 + 0.35 * margin) + nudge

    if polarity_label == "NEG":
        polarity_score = float(np.clip(min(raw, -0.16), -1.0, -0.16))
    elif polarity_label == "POS":
        polarity_score = float(np.clip(max(raw, 0.16), 0.16, 1.0))
    else:
        polarity_score = float(np.clip(raw * (1.0 - 0.6 * p_neu), -0.14, 0.14))

    return round(polarity_score, 4)


class _HFSequenceClassifier:
    """Wrapper chuẩn cho Transformer sequence classification với tối ưu GPU/CPU & fallback an toàn."""

    def __init__(
        self,
        model_name: str,
        label_normalizer: Any,
        device: str = "cpu",
        batch_size: int = 32,
        max_length: int = 256,
        use_fp16: bool = False,
        sequential_offload: bool = False,
        cpu_quantize: bool = False,
        runtime_profile: RuntimeProfile | None = None,
    ) -> None:
        self.model_name = model_name
        self.label_normalizer = label_normalizer
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(16, int(max_length))
        self.use_fp16 = bool(use_fp16)
        self.sequential_offload = bool(sequential_offload)
        self.cpu_quantize = bool(cpu_quantize)
        self.runtime_profile = runtime_profile
        self._tokenizer: Any = None
        self._model: Any = None
        self._id2label: dict[int, str] = {}
        self._quantized: bool = False

    def _record_fallback(self, note: str) -> None:
        logger.warning(note)
        if self.runtime_profile is not None and note not in self.runtime_profile.fallback_notes:
            self.runtime_profile.fallback_notes.append(note)

    def _apply_cpu_int8_quantization(self) -> None:
        if self._quantized or self._model is None:
            return
        import torch

        try:
            self._model = torch.ao.quantization.quantize_dynamic(
                self._model, {torch.nn.Linear}, dtype=torch.qint8
            )
            self._quantized = True
        except Exception as exc:
            logger.warning(
                "Dynamic INT8 quantization failed for %s (%s); using FP32 CPU.",
                self.model_name,
                exc,
            )

    def load(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=True
            )
        except OSError:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, local_files_only=False
            )

        try:
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, local_files_only=True
            )
        except OSError:
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, local_files_only=False
            )

        self._model.eval()
        if self.device == "cuda" and self.sequential_offload:
            self._model.to("cpu")
        elif self.device == "cpu":
            if self.cpu_quantize:
                self._apply_cpu_int8_quantization()
            else:
                self._model.to("cpu")
        else:
            try:
                self._model.to(self.device)
            except Exception as exc:
                self._record_fallback(
                    f"{self.model_name}: failed moving model to {self.device} ({exc}); falling back to CPU."
                )
                self.device = "cpu"
                self.use_fp16 = False
                self.sequential_offload = False
                self._model.to("cpu")
                if self.cpu_quantize:
                    self._apply_cpu_int8_quantization()

        raw_map = getattr(self._model.config, "id2label", None) or {}
        self._id2label = {
            int(idx): self.label_normalizer(lbl, int(idx))
            for idx, lbl in raw_map.items()
        }

    def _run_batched_inference(
        self,
        texts: Sequence[str],
        target_labels: Sequence[str],
        device: str,
        batch_size: int,
        use_fp16: bool,
        show_progress: bool = False,
    ) -> list[dict[str, float]]:
        import torch

        results: list[dict[str, float]] = []
        starts = range(0, len(texts), batch_size)
        iterator = (
            tqdm(starts, desc=f"Model {self.model_name.split('/')[-1]}", unit="batch")
            if show_progress
            else starts
        )
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if device == "cuda" and use_fp16
            else contextlib.nullcontext()
        )
        with torch.inference_mode():
            for start in iterator:
                batch = [str(t) for t in texts[start : start + batch_size]]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                with amp_ctx:
                    logits = self._model(**encoded).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().tolist()
                for row in probs:
                    score_map = {lbl: 0.0 for lbl in target_labels}
                    for idx, p in enumerate(row):
                        norm_lbl = self._id2label.get(idx)
                        if norm_lbl in score_map:
                            score_map[norm_lbl] += float(p)
                    results.append({k: round(v, 4) for k, v in score_map.items()})
        return results

    def predict_proba(
        self, texts: Sequence[str], target_labels: Sequence[str], show_progress: bool = False
    ) -> list[dict[str, float]]:
        if not texts:
            return []
        self.load()
        import torch

        str_texts = [str(t) for t in texts]
        unique_map: dict[str, int] = {}
        unique_texts: list[str] = []
        orig_to_unique: list[int | None] = []
        for s in str_texts:
            if not s.strip():
                orig_to_unique.append(None)
                continue
            u_idx = unique_map.get(s)
            if u_idx is None:
                u_idx = len(unique_texts)
                unique_map[s] = u_idx
                unique_texts.append(s)
            orig_to_unique.append(u_idx)

        empty_fallback: dict[str, float] = {}
        if target_labels:
            uniform_val = round(1.0 / len(target_labels), 4)
            empty_fallback = {lbl: uniform_val for lbl in target_labels}

        if not unique_texts:
            return [dict(empty_fallback) for _ in str_texts]

        # Sort by descending length to minimize padding per batch, then restore original order.
        sorted_order = sorted(
            range(len(unique_texts)),
            key=lambda i: len(unique_texts[i]),
            reverse=True,
        )
        sorted_texts = [unique_texts[i] for i in sorted_order]

        sorted_probs: list[dict[str, float]] | None = None
        if self.device in {"cuda", "mps"}:
            oom_err_cls = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", RuntimeError)
            cur_batch_size = self.batch_size
            while True:
                try:
                    if self.device == "cuda" and self.sequential_offload:
                        self._model.to("cuda")
                    sorted_probs = self._run_batched_inference(
                        sorted_texts,
                        target_labels,
                        device=self.device,
                        batch_size=cur_batch_size,
                        use_fp16=self.use_fp16,
                        show_progress=show_progress,
                    )
                    break
                except (RuntimeError, oom_err_cls) as exc:
                    if self.device == "cuda" and torch.cuda.is_available():
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass
                    elif self.device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                        try:
                            torch.mps.empty_cache()
                        except Exception:
                            pass

                    if cur_batch_size > 8:
                        next_batch = max(8, cur_batch_size // 2)
                        logger.warning(
                            "%s %s error at batch_size=%d (%s); retrying with batch_size=%d.",
                            self.model_name,
                            self.device,
                            cur_batch_size,
                            exc,
                            next_batch,
                        )
                        cur_batch_size = next_batch
                        continue

                    self._record_fallback(
                        f"{self.model_name}: {self.device} inference failed at batch_size={cur_batch_size} ({exc}); falling back to CPU."
                    )
                    self.device = "cpu"
                    self.use_fp16 = False
                    self.sequential_offload = False
                    self._model.to("cpu")
                    if self.cpu_quantize:
                        self._apply_cpu_int8_quantization()
                    break
                finally:
                    if self.sequential_offload:
                        try:
                            self._model.to("cpu")
                        except Exception:
                            pass
                        if torch.cuda.is_available():
                            try:
                                torch.cuda.empty_cache()
                            except Exception:
                                pass

        if sorted_probs is None:
            sorted_probs = self._run_batched_inference(
                sorted_texts,
                target_labels,
                device="cpu",
                batch_size=self.batch_size,
                use_fp16=False,
                show_progress=show_progress,
            )

        unique_probs: list[dict[str, float]] = [{} for _ in range(len(unique_texts))]
        for sorted_pos, orig_u_idx in enumerate(sorted_order):
            unique_probs[orig_u_idx] = sorted_probs[sorted_pos]

        return [
            dict(unique_probs[u_idx]) if u_idx is not None else dict(empty_fallback)
            for u_idx in orig_to_unique
        ]

    def predict_probs(
        self, texts: Sequence[str], target_labels: Sequence[str], show_progress: bool = False
    ) -> list[dict[str, float]]:
        return self.predict_proba(texts, target_labels, show_progress=show_progress)


def _norm_vi_polarity_label(raw_label: str, idx: int) -> str:
    up = str(raw_label).strip().upper()
    if up in {"POS", "POSITIVE", "LABEL_1"}:
        return "POS"
    if up in {"NEG", "NEGATIVE", "LABEL_0"}:
        return "NEG"
    if up in {"NEU", "NEUTRAL", "LABEL_2"}:
        return "NEU"
    if "POS" in up:
        return "POS"
    if "NEG" in up:
        return "NEG"
    if "NEU" in up:
        return "NEU"
    return {0: "NEG", 1: "POS", 2: "NEU"}.get(idx, "NEU")


def _norm_en_polarity_label(raw_label: str, idx: int) -> str:
    """Chuẩn hóa nhãn cho cardiffnlp/twitter-roberta-base-sentiment-latest (0=NEG, 1=NEU, 2=POS)."""
    up = str(raw_label).strip().upper()
    if "POS" in up:
        return "POS"
    if "NEG" in up:
        return "NEG"
    if "NEU" in up:
        return "NEU"
    return {0: "NEG", 1: "NEU", 2: "POS"}.get(idx, "NEU")


def _norm_emotion_label(raw_label: str, idx: int) -> str:
    """Chuẩn hóa nhãn cảm xúc cho cả visolex/phobert-emotion và j-hartmann/emotion-english-distilroberta-base."""
    low = str(raw_label).strip().lower()
    mapping = {
        "anger": "Anger",
        "angry": "Anger",
        "disgust": "Disgust",
        "enjoyment": "Enjoyment",
        "joy": "Enjoyment",
        "happy": "Enjoyment",
        "fear": "Fear",
        "sadness": "Sadness",
        "sad": "Sadness",
        "surprise": "Surprise",
        "neutral": "Other",
        "other": "Other",
    }
    for key, val in mapping.items():
        if key in low:
            return val
    return "Other"


class CommentAnalyzer:
    """Giai đoạn 3: Hệ thống phân tích đa tầng song ngữ (Tiếng Việt & Tiếng Anh)."""

    def __init__(
        self,
        visobert_model: str = DEFAULT_VISOBERT_MODEL,
        phobert_sentiment_model: str = DEFAULT_PHOBERT_SENTIMENT_MODEL,
        phobert_emotion_model: str = DEFAULT_PHOBERT_EMOTION_MODEL,
        en_sentiment_model: str = DEFAULT_EN_SENTIMENT_MODEL,
        en_emotion_model: str = DEFAULT_EN_EMOTION_MODEL,
        classical_cache_dir: str | Path = DEFAULT_CACHE_DIR,
        engine_mode: str = "hybrid",
        full_models: bool = False,
        device: str = "auto",
        batch_size: int | None = None,
        max_length: int = 256,
        cpu_quantize: bool = False,
        min_dl_lang_count: int = 5,
        runtime_profile: RuntimeProfile | None = None,
    ) -> None:
        raw_mode = str(engine_mode or "hybrid").strip().lower()
        self.engine_mode = (
            "classical" if raw_mode in {"classical", "ml", "classical_ml"} else "hybrid"
        )
        self.full_models = bool(full_models)
        self.runtime_profile = (
            runtime_profile
            if runtime_profile is not None
            else detect_runtime_profile(requested_device=device, cpu_quantize=cpu_quantize)
        )
        apply_cpu_thread_settings(self.runtime_profile)

        self.requested_device = device
        self.device = self.runtime_profile.dl_device
        self.cpu_quantize = bool(cpu_quantize or self.runtime_profile.dl_cpu_quantize)
        self.min_dl_lang_count = max(0, int(min_dl_lang_count))
        self.batch_size = (
            max(1, int(batch_size))
            if batch_size is not None
            else self.runtime_profile.dl_batch_size
        )
        self.max_length = max(16, int(max_length))

        self.classical_suite = ClassicalMLSuite(cache_dir=classical_cache_dir)
        self.lexicon_scorer = BilingualLexiconScorer()

        hf_kwargs = {
            "device": self.device,
            "batch_size": self.batch_size,
            "max_length": self.max_length,
            "use_fp16": self.runtime_profile.dl_use_fp16,
            "sequential_offload": self.runtime_profile.dl_sequential_offload,
            "cpu_quantize": self.cpu_quantize,
            "runtime_profile": self.runtime_profile,
        }

        # Nhánh Tiếng Việt (lazy load)
        self.vi_visobert = _HFSequenceClassifier(
            model_name=visobert_model,
            label_normalizer=_norm_vi_polarity_label,
            **hf_kwargs,
        )
        self.vi_phobert_sentiment = _HFSequenceClassifier(
            model_name=phobert_sentiment_model,
            label_normalizer=_norm_vi_polarity_label,
            **hf_kwargs,
        )
        self.vi_phobert_emotion = _HFSequenceClassifier(
            model_name=phobert_emotion_model,
            label_normalizer=_norm_emotion_label,
            **hf_kwargs,
        )

        # Nhánh Tiếng Anh (lazy load)
        self.en_roberta_sentiment = _HFSequenceClassifier(
            model_name=en_sentiment_model,
            label_normalizer=_norm_en_polarity_label,
            **hf_kwargs,
        )
        self.en_roberta_emotion = _HFSequenceClassifier(
            model_name=en_emotion_model,
            label_normalizer=_norm_emotion_label,
            **hf_kwargs,
        )

        self.last_model_timings: dict[str, float] = {}

    @staticmethod
    def _has_strong_emotion_cue(cleaned_text: str) -> bool:
        low = str(cleaned_text or "").lower()
        return any(
            cue in low
            for group in (_ANGER_CUES, _DISGUST_CUES, _FEAR_CUES, _SADNESS_CUES, _JOY_CUES)
            for cue in group
        )

    @staticmethod
    def _has_active_cue(text: str, cues: Sequence[str]) -> bool:
        """Kiểm tra từ khóa cảm xúc có tồn tại theo ranh giới từ và KHÔNG bị phủ định ngay phía trước."""
        low = (text or "").lower()
        for cue in cues:
            pattern = _compile_word_boundary_pattern(cue)
            for m in pattern.finditer(low):
                prefix = low[max(0, m.start() - 18) : m.start()]
                if not _NEGATION_PREFIX_PATTERN.search(prefix):
                    return True
        return False

    @staticmethod
    def _branch_weight(base_w: float, probs_map: dict[str, float]) -> float:
        """Điều tiết trọng số theo biên độ tự tin của từng nhánh mô hình."""
        if not probs_map:
            return 0.0
        vals = sorted((float(v) for v in probs_map.values()), reverse=True)
        margin = vals[0] - (vals[1] if len(vals) > 1 else 0.0)
        sharpness = max(0.35, min(1.35, 0.55 + margin))
        return base_w * sharpness

    @staticmethod
    def _extract_protected_media_terms(media_dict: dict[str, Any] | None) -> set[str]:
        """Trích xuất thực thể chính và từ khóa từ ngữ cảnh video (đúng schema MediaAnalysisResult)."""
        if not media_dict:
            return set()
        protected: set[str] = set()
        for key in ("doi_tuong_chinh", "tu_khoa"):
            val = media_dict.get(key)
            if isinstance(val, str):
                items = [part.strip() for part in val.split(",") if part.strip()]
            elif isinstance(val, (list, tuple, set)):
                items = [str(x).strip() for x in val if str(x).strip()]
            else:
                items = []
            for raw in items:
                raw_token = raw.lstrip("#").strip()
                clean_term = raw_token.lower()
                if len(clean_term) >= 3 or (len(raw_token) >= 2 and raw_token.isupper()):
                    protected.add(clean_term)
        return protected

    @staticmethod
    def _matches_any_protected_term(text: str, terms: set[str]) -> bool:
        """Kiểm tra văn bản có nhắc tới ít nhất 1 thực thể/từ khóa được bảo vệ theo ranh giới từ."""
        if not text or not terms:
            return False
        low = text.lower()
        for term in terms:
            if _compile_word_boundary_pattern(term).search(low):
                return True
        return False

    @staticmethod
    def _compact_benchmark_metrics(
        raw_bench: dict[str, Any],
        cache_dir: Path,
    ) -> dict[str, Any]:
        """Rút gọn benchmark trong report.json (bỏ per_class & confusion_matrix nặng)."""
        compact: dict[str, Any] = {}
        for lang, b in (raw_bench or {}).items():
            if not isinstance(b, dict) or not b:
                continue
            pol_compact = {
                m_name: {
                    "accuracy": m.get("accuracy"),
                    "macro_f1": m.get("macro_f1"),
                    "weighted_f1": m.get("weighted_f1"),
                }
                for m_name, m in (b.get("polarity_models") or {}).items()
                if isinstance(m, dict)
            }
            emo_compact = {
                m_name: {
                    "accuracy": m.get("accuracy"),
                    "macro_f1": m.get("macro_f1"),
                    "weighted_f1": m.get("weighted_f1"),
                }
                for m_name, m in (b.get("emotion_models") or {}).items()
                if isinstance(m, dict)
            }
            raw_top_pol = (b.get("top_features") or {}).get("polarity") or {}
            top_pol_compact = {
                cls_name: list(items)[:8]
                for cls_name, items in raw_top_pol.items()
                if isinstance(items, list)
            }
            compact[lang] = {
                "schema_version": b.get("schema_version"),
                "feature_pipeline": b.get("feature_pipeline") or [],
                "polarity_train_size": b.get("polarity_train_size"),
                "polarity_test_size": b.get("polarity_test_size"),
                "polarity_ensemble_method": b.get("polarity_ensemble_method"),
                "emotion_train_size": b.get("emotion_train_size"),
                "emotion_test_size": b.get("emotion_test_size"),
                "emotion_ensemble_method": b.get("emotion_ensemble_method"),
                "benchmark_file": str((cache_dir / lang / "benchmark_metrics.json").as_posix()),
                "polarity_models": pol_compact,
                "emotion_models": emo_compact,
                "top_features": {"polarity": top_pol_compact},
            }
        return compact

    def _ensemble_formula_info(self) -> dict[str, str]:
        if self.engine_mode == "classical":
            return {
                "all": "Confidence-Weighted (0.85 × ML Meta-Ensemble + 0.15 × Bilingual Lexicon)",
            }
        return {
            "vi": "Confidence-Weighted (0.40 × PhoBERT + 0.20 × ViSoBERT + 0.25 × ML Meta-Ensemble (VI) + 0.15 × Lexicon (VI))",
            "en": "Confidence-Weighted (0.60 × Twitter-RoBERTa + 0.25 × ML Meta-Ensemble (EN) + 0.15 × Lexicon (EN))",
        }

    @classmethod
    def _apply_emotion_cues(
        cls,
        emo_probs: dict[str, float],
        cleaned_text: str,
        original_text: str = "",
    ) -> dict[str, float]:
        boosted = dict(emo_probs)
        combined_text = f"{cleaned_text} {original_text}".strip()
        has_empathy_praise = bool(_EMPATHY_OR_PRAISE_PATTERN.search(cleaned_text))
        has_laugh = bool(_PLAYFUL_LAUGH_PATTERN.search(combined_text))
        has_harsh_insult = bool(_HARSH_INSULT_PATTERN.search(cleaned_text))

        # Khuếch đại tỷ lệ (multiplicative scaling) + kiểm tra phủ định để tránh méo xác suất
        if cls._has_active_cue(cleaned_text, _ANGER_CUES):
            boosted["Anger"] = boosted.get("Anger", 0.0) * 1.30 + 0.08
        if cls._has_active_cue(cleaned_text, _DISGUST_CUES):
            boosted["Disgust"] = boosted.get("Disgust", 0.0) * 1.30 + 0.08
        if cls._has_active_cue(cleaned_text, _FEAR_CUES):
            boosted["Fear"] = boosted.get("Fear", 0.0) * 1.35 + 0.08
        if cls._has_active_cue(cleaned_text, _SADNESS_CUES) and not has_empathy_praise and not has_laugh:
            boosted["Sadness"] = boosted.get("Sadness", 0.0) * 1.25 + 0.06
        if (cls._has_active_cue(cleaned_text, _JOY_CUES) or has_empathy_praise) and not has_harsh_insult:
            boosted["Enjoyment"] = boosted.get("Enjoyment", 0.0) * 1.25 + 0.08
        elif has_laugh and not has_harsh_insult:
            boosted["Enjoyment"] = boosted.get("Enjoyment", 0.0) * 1.15 + 0.05

        total = sum(boosted.values())
        if total > 0:
            boosted = {k: round(v / total, 4) for k, v in boosted.items()}
        return boosted

    def analyze_comments(
        self,
        preprocessed: Sequence[PreprocessedComment],
        metadata_rows: Sequence[dict[str, Any]] | None = None,
        media_result: Any = None,
        show_progress: bool = True,
    ) -> tuple[list[AnalyzedComment], dict[str, Any]]:
        """Phân tích toàn bộ comment hợp lệ (tự định tuyến VI/EN qua mô hình đúng ngôn ngữ)."""
        t_stage3_start = time.perf_counter()
        media_dict = _coerce_media_dict(media_result)
        protected_media_terms = self._extract_protected_media_terms(media_dict)
        context_meta_text = " ".join(
            str(media_dict.get(k) or "")
            for k in ("muc_dich_chinh", "sac_thai_noi_dung", "quan_diem_noi_dung", "chu_de_chinh", "the_loai_noi_dung")
        ).lower() if media_dict else ""
        is_humor_media = any(m in context_meta_text for m in _HUMOR_MEDIA_MARKERS)

        valid_indices = [idx for idx, item in enumerate(preprocessed) if item.is_valid]
        if not valid_indices:
            self.last_model_timings = {}
            return [], {}

        valid_items = [preprocessed[i] for i in valid_indices]
        n_valid = len(valid_items)
        cleaned_texts = [it.cleaned_text for it in valid_items]
        segmented_texts = [it.segmented_text or it.cleaned_text for it in valid_items]
        languages = ["en" if it.language == "en" else "vi" for it in valid_items]

        vi_positions = [i for i, l in enumerate(languages) if l == "vi"]
        en_positions = [i for i, l in enumerate(languages) if l == "en"]

        timings: dict[str, Any] = {}
        run_dl = self.engine_mode != "classical"
        skipped_dl_langs: dict[str, int] = {}
        run_dl_vi = False
        run_dl_en = False
        if run_dl:
            if vi_positions:
                if 0 < len(vi_positions) < self.min_dl_lang_count:
                    skipped_dl_langs["vi"] = len(vi_positions)
                else:
                    run_dl_vi = True
            if en_positions:
                if 0 < len(en_positions) < self.min_dl_lang_count:
                    skipped_dl_langs["en"] = len(en_positions)
                else:
                    run_dl_en = True
        if skipped_dl_langs:
            timings["dl_skipped_minority_langs"] = skipped_dl_langs

        # 1. Nạp và chạy Classical ML song ngữ
        t0 = time.perf_counter()
        if vi_positions:
            self.classical_suite.ensure_loaded("vi")
        if en_positions:
            self.classical_suite.ensure_loaded("en")
        timings["classical_ml_setup_sec"] = round(time.perf_counter() - t0, 3)

        t1 = time.perf_counter()
        classical_pol = self.classical_suite.predict_polarity_all(
            segmented_texts, languages=languages, full_models=self.full_models
        )
        timings["classical_ml_polarity_sec"] = round(time.perf_counter() - t1, 3)
        timings["ml_model_timings_sec"] = dict(self.classical_suite.last_polarity_timings)

        # Chỉ chạy ML Emotion khi dùng chế độ classical hoặc bật full_models
        classical_emo_all: dict[str, list[dict[str, Any]]] = {}
        minority_emo_probs: dict[int, dict[str, float]] = {}
        if (not run_dl) or self.full_models:
            t2 = time.perf_counter()
            classical_emo_all = self.classical_suite.predict_emotion_all(
                segmented_texts, languages=languages, full_models=self.full_models
            )
            timings["classical_ml_emotion_sec"] = round(time.perf_counter() - t2, 3)
            timings["ml_emo_model_timings_sec"] = dict(self.classical_suite.last_emotion_timings)
        elif skipped_dl_langs:
            skipped_positions = [i for i, l in enumerate(languages) if l in skipped_dl_langs]
            if skipped_positions:
                min_emo = self.classical_suite.predict_emotion_all(
                    [segmented_texts[i] for i in skipped_positions],
                    languages=[languages[i] for i in skipped_positions],
                    full_models=False,
                )
                min_ens_rows = min_emo.get("emo_ensemble") or []
                for pos, row in zip(skipped_positions, min_ens_rows):
                    if isinstance(row, dict) and row.get("scores"):
                        minority_emo_probs[pos] = row["scores"]

        # 2. Chạy Bilingual Lexicon + Rules
        t3 = time.perf_counter()
        lex_results = self.lexicon_scorer.predict_batch(
            segmented_texts, cleaned_texts, languages=languages
        )
        timings["lexicon_rules_sec"] = round(time.perf_counter() - t3, 3)

        # 3. Chạy Deep Learning chuyên biệt theo ngôn ngữ (chỉ khi engine_mode == "hybrid" và đủ ngưỡng min_dl_lang_count)
        viso_probs_all: list[dict[str, float] | None] = [None] * n_valid
        dl_primary_probs_all: list[dict[str, float] | None] = [None] * n_valid
        dl_emo_probs_all: list[dict[str, float] | None] = [None] * n_valid

        if run_dl_vi:
            vi_clean = [cleaned_texts[i] for i in vi_positions]
            vi_seg = [segmented_texts[i] for i in vi_positions]

            t_v = time.perf_counter()
            vi_viso = self.vi_visobert.predict_probs(
                vi_clean, target_labels=("POS", "NEG", "NEU"), show_progress=show_progress
            )
            timings["visobert_sec"] = round(time.perf_counter() - t_v, 3)

            t_p = time.perf_counter()
            vi_pho = self.vi_phobert_sentiment.predict_probs(
                vi_seg, target_labels=("POS", "NEG", "NEU"), show_progress=show_progress
            )
            timings["phobert_sentiment_sec"] = round(time.perf_counter() - t_p, 3)

            t_pe = time.perf_counter()
            vi_emo = self.vi_phobert_emotion.predict_probs(
                vi_seg, target_labels=EMOTION_LABELS, show_progress=show_progress
            )
            timings["phobert_emotion_sec"] = round(time.perf_counter() - t_pe, 3)

            for pos, vp, pp, ep in zip(vi_positions, vi_viso, vi_pho, vi_emo):
                viso_probs_all[pos] = vp
                dl_primary_probs_all[pos] = pp
                dl_emo_probs_all[pos] = ep

        if run_dl_en:
            en_clean = [cleaned_texts[i] for i in en_positions]

            t_er = time.perf_counter()
            en_rob = self.en_roberta_sentiment.predict_probs(
                en_clean, target_labels=("POS", "NEG", "NEU"), show_progress=show_progress
            )
            timings["en_roberta_sentiment_sec"] = round(time.perf_counter() - t_er, 3)

            t_ee = time.perf_counter()
            en_emo = self.en_roberta_emotion.predict_probs(
                en_clean, target_labels=EMOTION_LABELS, show_progress=show_progress
            )
            timings["en_roberta_emotion_sec"] = round(time.perf_counter() - t_ee, 3)

            for pos, rp, ep in zip(en_positions, en_rob, en_emo):
                dl_primary_probs_all[pos] = rp
                dl_emo_probs_all[pos] = ep

        def _pick_pred(
            mapping: dict[str, list[dict[str, Any]]],
            key: str,
            idx: int,
        ) -> dict[str, Any]:
            rows = mapping.get(key)
            if rows and idx < len(rows):
                return rows[idx]
            return {"label": "", "confidence": 0.0, "scores": {}}

        # 4. Tổ hợp Ensemble + Thang điểm kép nhất quán
        analyzed: list[AnalyzedComment] = []
        for pos_idx, orig_idx in enumerate(valid_indices):
            item = preprocessed[orig_idx]
            lang = languages[pos_idx]
            meta = metadata_rows[orig_idx] if metadata_rows and orig_idx < len(metadata_rows) else {}

            nb_res = _pick_pred(classical_pol, "tfidf_nb", pos_idx)
            cnb_res = _pick_pred(classical_pol, "tfidf_cnb", pos_idx)
            lr_res = _pick_pred(classical_pol, "tfidf_lr", pos_idx)
            ridge_res = _pick_pred(classical_pol, "tfidf_ridge", pos_idx)
            sgd_res = _pick_pred(classical_pol, "tfidf_sgd", pos_idx)
            svm_res = _pick_pred(classical_pol, "tfidf_svm", pos_idx)
            nbsvm_res = _pick_pred(classical_pol, "tfidf_nbsvm", pos_idx)
            rbf_svm_res = _pick_pred(classical_pol, "tfidf_rbf_svm", pos_idx)
            rf_res = _pick_pred(classical_pol, "tfidf_rf", pos_idx)
            tree_res = _pick_pred(classical_pol, "tfidf_tree", pos_idx)
            ml_ens_res = _pick_pred(classical_pol, "ml_ensemble", pos_idx)
            lex_res = lex_results[pos_idx]

            emo_cnb_res = _pick_pred(classical_emo_all, "emo_cnb", pos_idx)
            emo_lr_res = _pick_pred(classical_emo_all, "emo_lr", pos_idx)
            emo_ridge_res = _pick_pred(classical_emo_all, "emo_ridge", pos_idx)
            emo_svm_res = _pick_pred(classical_emo_all, "emo_svm", pos_idx)
            emo_nbsvm_res = _pick_pred(classical_emo_all, "emo_nbsvm", pos_idx)
            emo_sgd_res = _pick_pred(classical_emo_all, "emo_sgd", pos_idx)
            emo_ens_res = _pick_pred(classical_emo_all, "emo_ensemble", pos_idx)
            emo_ml_label = emo_ens_res["label"]

            used_dl_for_item = run_dl and (dl_primary_probs_all[pos_idx] is not None)
            if used_dl_for_item:
                dl_probs = dl_primary_probs_all[pos_idx]
                dl_lbl = max(dl_probs, key=dl_probs.get)  # type: ignore[arg-type]
                viso_probs = viso_probs_all[pos_idx]
                viso_lbl = max(viso_probs, key=viso_probs.get) if viso_probs else ""  # type: ignore[arg-type]
                raw_emo_probs = dl_emo_probs_all[pos_idx] or emo_ens_res["scores"] or {"Other": 1.0}
            else:
                dl_probs = None
                dl_lbl = ""
                viso_probs = None
                viso_lbl = ""
                raw_emo_probs = (
                    emo_ens_res["scores"]
                    or minority_emo_probs.get(pos_idx)
                    or {"Other": 1.0}
                )

            emo_probs = self._apply_emotion_cues(
                raw_emo_probs,
                item.cleaned_text,
                original_text=item.original_text,
            )
            emo_label = max(emo_probs, key=emo_probs.get)  # type: ignore[arg-type]
            emo_conf = round(float(emo_probs[emo_label]), 4)

            # Tổ hợp xác suất theo trọng số động dựa trên độ tự tin từng nhánh
            hybrid_probs: dict[str, float] = {}
            if used_dl_for_item and dl_probs is not None:
                if lang == "vi" and viso_probs is not None:
                    w_dl = self._branch_weight(0.40, dl_probs)
                    w_viso = self._branch_weight(0.20, viso_probs)
                    w_ml = self._branch_weight(0.25, ml_ens_res["scores"])
                    w_lex = self._branch_weight(0.15, lex_res["scores"])
                    for lbl in ("POS", "NEG", "NEU"):
                        hybrid_probs[lbl] = (
                            w_dl * float(dl_probs.get(lbl, 0.0))
                            + w_viso * float(viso_probs.get(lbl, 0.0))
                            + w_ml * float(ml_ens_res["scores"].get(lbl, 0.0))
                            + w_lex * float(lex_res["scores"].get(lbl, 0.0))
                        )
                else:
                    w_dl = self._branch_weight(0.60, dl_probs)
                    w_ml = self._branch_weight(0.25, ml_ens_res["scores"])
                    w_lex = self._branch_weight(0.15, lex_res["scores"])
                    for lbl in ("POS", "NEG", "NEU"):
                        hybrid_probs[lbl] = (
                            w_dl * float(dl_probs.get(lbl, 0.0))
                            + w_ml * float(ml_ens_res["scores"].get(lbl, 0.0))
                            + w_lex * float(lex_res["scores"].get(lbl, 0.0))
                        )
            else:
                w_ml = self._branch_weight(0.85, ml_ens_res["scores"])
                w_lex = self._branch_weight(0.15, lex_res["scores"])
                for lbl in ("POS", "NEG", "NEU"):
                    hybrid_probs[lbl] = (
                        w_ml * float(ml_ens_res["scores"].get(lbl, 0.0))
                        + w_lex * float(lex_res["scores"].get(lbl, 0.0))
                    )

            init_total_h = sum(hybrid_probs.values()) or 1.0
            hybrid_probs = {k: v / init_total_h for k, v in hybrid_probs.items()}

            low_clean = (item.cleaned_text or "").lower()
            combined_low = f"{low_clean} {(item.original_text or '').lower()}"
            has_sarcasm = bool(item.has_sarcasm_signal)
            has_empathy_praise = bool(_EMPATHY_OR_PRAISE_PATTERN.search(item.cleaned_text or ""))
            has_disagree_cue = _has_active_pattern(item.cleaned_text or "", _DISAGREEMENT_CUE_PATTERN)
            has_laugh = bool(_PLAYFUL_LAUGH_PATTERN.search(combined_low))
            has_harsh_insult = bool(_HARSH_INSULT_PATTERN.search(item.cleaned_text or ""))
            hits_protected_media_term = self._matches_any_protected_term(low_clean, protected_media_terms)

            # 1. Bảo vệ thực thể chính trong video / lời khen xúc động khỏi phạt nhầm NEG (tránh can thiệp câu mỉa mai)
            if (
                has_empathy_praise
                and not has_disagree_cue
                and not has_harsh_insult
                and not has_sarcasm
            ):
                pos_mult = 1.30 if hits_protected_media_term else 1.25
                hybrid_probs["POS"] = hybrid_probs.get("POS", 0.0) * pos_mult + 0.10
                hybrid_probs["NEG"] = hybrid_probs.get("NEG", 0.0) * 0.65

            # 2. Giảm phạt NEG giả với bình luận trêu vui có emoji cười (bảo toàn câu có dấu hiệu mỉa mai)
            if (
                has_laugh
                and not has_sarcasm
                and not has_disagree_cue
                and not has_harsh_insult
            ):
                if is_humor_media:
                    hybrid_probs["NEG"] = hybrid_probs.get("NEG", 0.0) * 0.70
                    hybrid_probs["POS"] = hybrid_probs.get("POS", 0.0) * 1.15 + 0.04
                elif hybrid_probs.get("NEG", 0.0) < 0.72:
                    hybrid_probs["NEG"] = hybrid_probs.get("NEG", 0.0) * 0.80
                    hybrid_probs["POS"] = hybrid_probs.get("POS", 0.0) * 1.10 + 0.03

            # 3. Nắn các ca phản bác/mỉa mai bị nhận nhầm thành POS (đã kiểm tra phủ định)
            if has_disagree_cue and hybrid_probs.get("POS", 0.0) > hybrid_probs.get("NEG", 0.0):
                hybrid_probs["POS"] = hybrid_probs.get("POS", 0.0) * 0.60
                hybrid_probs["NEG"] = hybrid_probs.get("NEG", 0.0) * 1.25 + 0.12

            # 4. Cơ chế nhất quán Emotion-Polarity (dùng hệ số nhân tỷ lệ, không phạt nhầm ca xúc động)
            if (
                not has_empathy_praise
                and emo_label in {"Anger", "Disgust", "Fear"}
                and emo_conf >= 0.60
                and float(lex_res["scores"].get("NEG", 0.0)) >= 0.55
            ):
                hybrid_probs["NEG"] = hybrid_probs.get("NEG", 0.0) * 1.25 + 0.08
                hybrid_probs["POS"] = hybrid_probs.get("POS", 0.0) * 0.70

            total_h = sum(hybrid_probs.values()) or 1.0
            hybrid_probs = {k: round(v / total_h, 4) for k, v in hybrid_probs.items()}

            pol_label = max(hybrid_probs, key=hybrid_probs.get)  # type: ignore[arg-type]
            pol_conf = round(float(hybrid_probs[pol_label]), 4)

            # Giảm gán nhầm nhãn cảm xúc mạnh (Anger/Sadness...) trên bình luận EN trung tính khi chạy Classical ML
            if (
                not used_dl_for_item
                and lang == "en"
                and pol_label == "NEU"
                and emo_label != "Other"
                and emo_conf < 0.72
                and not self._has_strong_emotion_cue(item.cleaned_text)
            ):
                emo_label = "Other"
                emo_conf = round(max(0.50, 1.0 - emo_conf), 4)

            polarity_score = compute_polarity_score(
                hybrid_probs,
                polarity_label=pol_label,
                emotion_label=emo_label,
                emotion_conf=emo_conf,
            )

            is_on_topic = bool(getattr(item, "is_on_topic", False))
            context_relevance = float(getattr(item, "context_relevance", 0.0) or 0.0)
            matched_video_terms = list(getattr(item, "matched_video_terms", []) or [])
            context_alignment, extra_needs_audit = _compute_context_alignment(
                cleaned_text=item.cleaned_text,
                polarity_label=pol_label,
                polarity_confidence=pol_conf,
                has_sarcasm_signal=item.has_sarcasm_signal,
                is_on_topic=is_on_topic,
                media_dict=media_dict,
            )

            if used_dl_for_item:
                needs_audit = (
                    (bool(viso_lbl) and dl_lbl != viso_lbl)
                    or (bool(nbsvm_res["label"]) and svm_res["label"] != nbsvm_res["label"])
                    or (pol_conf < 0.65)
                    or item.has_sarcasm_signal
                    or extra_needs_audit
                )
            else:
                needs_audit = (
                    (bool(nbsvm_res["label"]) and svm_res["label"] != nbsvm_res["label"])
                    or (bool(lr_res["label"]) and bool(svm_res["label"]) and lr_res["label"] != svm_res["label"])
                    or (bool(ml_ens_res["label"]) and pol_label != ml_ens_res["label"])
                    or (pol_conf < 0.65)
                    or item.has_sarcasm_signal
                    or extra_needs_audit
                )

            raw_is_reply = meta.get("is_reply", False)
            if raw_is_reply is None or (isinstance(raw_is_reply, float) and np.isnan(raw_is_reply)):
                is_reply_val = False
            elif isinstance(raw_is_reply, str):
                is_reply_val = raw_is_reply.strip().lower() in {"true", "1", "yes", "y"}
            else:
                is_reply_val = bool(raw_is_reply)

            analyzed.append(
                AnalyzedComment(
                    comment_id=str(meta.get("comment_id", "")),
                    username=str(meta.get("username", "")),
                    nickname=str(meta.get("nickname", "")),
                    likes=int(meta.get("likes", 0) or 0),
                    reply_count=int(meta.get("reply_count", 0) or 0),
                    created_at=str(meta.get("created_at", "")),
                    language=lang,
                    original_text=item.original_text,
                    cleaned_text=item.cleaned_text,
                    segmented_text=item.segmented_text,
                    is_duplicate=item.is_duplicate,
                    has_sarcasm_signal=item.has_sarcasm_signal,
                    needs_audit=needs_audit,
                    polarity_label=pol_label,
                    polarity_vi=LABEL_VI_MAP[pol_label],
                    polarity_confidence=pol_conf,
                    polarity_score=polarity_score,
                    polarity_probs=hybrid_probs,
                    emotion_label=emo_label,
                    emotion_vi=EMOTION_VI_MAP.get(emo_label, emo_label),
                    emotion_confidence=emo_conf,
                    pred_nb=nb_res["label"],
                    pred_lr=lr_res["label"],
                    pred_svm=svm_res["label"],
                    pred_lexicon=lex_res["label"],
                    pred_visobert=viso_lbl,
                    pred_dl_primary=dl_lbl,
                    emotion_ml_label=emo_ml_label,
                    is_reply=is_reply_val,
                    parent_comment_id=str(meta.get("parent_comment_id", "") or "").strip(),
                    is_on_topic=is_on_topic,
                    context_relevance=round(context_relevance, 4),
                    matched_video_terms=matched_video_terms,
                    context_alignment=context_alignment,
                    pred_phobert=(dl_lbl if lang == "vi" else "") if used_dl_for_item else "",
                    pred_roberta=(dl_lbl if lang == "en" else "") if used_dl_for_item else "",
                    dl_primary_model=("PhoBERT" if lang == "vi" else "Twitter-RoBERTa") if used_dl_for_item else "",
                    pred_cnb=cnb_res["label"],
                    pred_ridge=ridge_res["label"],
                    pred_sgd=sgd_res["label"],
                    pred_nbsvm=nbsvm_res["label"],
                    pred_rbf_svm=rbf_svm_res["label"],
                    pred_rf=rf_res["label"],
                    pred_tree=tree_res["label"],
                    pred_ml_ensemble=ml_ens_res["label"],
                    pred_emo_cnb=emo_cnb_res["label"],
                    pred_emo_lr=emo_lr_res["label"],
                    pred_emo_ridge=emo_ridge_res["label"],
                    pred_emo_svm=emo_svm_res["label"],
                    pred_emo_nbsvm=emo_nbsvm_res["label"],
                    pred_emo_sgd=emo_sgd_res["label"],
                )
            )

        timings["stage3_total_sec"] = round(time.perf_counter() - t_stage3_start, 3)
        self.last_model_timings = timings
        return analyzed, timings

    @staticmethod
    def _build_confidence_distribution(items: Sequence[AnalyzedComment]) -> dict[str, Any]:
        buckets = [
            {"key": "high", "label": "Cao (≥80%)", "pos": 0, "neu": 0, "neg": 0, "total": 0},
            {"key": "medium", "label": "Trung bình (65–80%)", "pos": 0, "neu": 0, "neg": 0, "total": 0},
            {"key": "review", "label": "Cần rà soát (<65%)", "pos": 0, "neu": 0, "neg": 0, "total": 0},
        ]
        agree_cnt = 0
        comparable_cnt = 0
        for a in items:
            conf = float(a.polarity_confidence or 0.0)
            if conf >= 0.80:
                bucket = buckets[0]
            elif conf >= 0.65:
                bucket = buckets[1]
            else:
                bucket = buckets[2]

            pol = a.polarity_label
            if pol == "POS":
                bucket["pos"] += 1
            elif pol == "NEG":
                bucket["neg"] += 1
            else:
                bucket["neu"] += 1
            bucket["total"] += 1

            branch_pred = a.pred_dl_primary or a.pred_ml_ensemble
            if branch_pred:
                comparable_cnt += 1
                if branch_pred == pol:
                    agree_cnt += 1

        branch_agreement_pct = (
            round(agree_cnt * 100.0 / comparable_cnt, 2) if comparable_cnt > 0 else 0.0
        )
        return {
            "buckets": buckets,
            "branch_agreement_pct": branch_agreement_pct,
        }

    def summarize(
        self,
        analyzed: Sequence[AnalyzedComment],
        deduplicate_stats: bool = False,
        top_k: int = 3,
    ) -> dict[str, Any]:
        items = (
            [a for a in analyzed if not a.is_duplicate]
            if deduplicate_stats
            else list(analyzed)
        )
        total = len(items)
        pol_counts = {"POS": 0, "NEG": 0, "NEU": 0}
        emo_counts = {lbl: 0 for lbl in EMOTION_LABELS}
        lang_counts = {"vi": 0, "en": 0}
        confidence_distribution = self._build_confidence_distribution(items)

        if total == 0:
            return {
                "total_valid_comments": 0,
                "engine_mode": self.engine_mode,
                "full_models": self.full_models,
                "ensemble_formula": self._ensemble_formula_info(),
                "language_counts": lang_counts,
                "polarity_counts": pol_counts,
                "polarity_percentages": {"POS": 0.0, "NEG": 0.0, "NEU": 0.0},
                "emotion_counts": emo_counts,
                "emotion_percentages": {lbl: 0.0 for lbl in EMOTION_LABELS},
                "avg_polarity_score": 0.0,
                "avg_confidence": 0.0,
                "overall_tendency": "Không có dữ liệu",
                "sarcasm_flagged_count": 0,
                "confidence_distribution": confidence_distribution,
                "runtime_profile": self.runtime_profile.to_dict(),
                "classical_ml_benchmark": self._compact_benchmark_metrics(
                    self.classical_suite.benchmark_metrics, self.classical_suite.cache_dir
                ),
                "model_timings_sec": self.last_model_timings,
                "top_examples": {"POS": [], "NEG": [], "NEU": []},
                "on_topic_summary": None,
            }

        conf_sum = 0.0
        pol_score_sum = 0.0
        sarcasm_count = 0
        grouped: dict[str, list[AnalyzedComment]] = {"POS": [], "NEG": [], "NEU": []}

        for a in items:
            lang_counts[a.language] = lang_counts.get(a.language, 0) + 1
            pol_counts[a.polarity_label] = pol_counts.get(a.polarity_label, 0) + 1
            emo_counts[a.emotion_label] = emo_counts.get(a.emotion_label, 0) + 1
            conf_sum += a.polarity_confidence
            pol_score_sum += a.polarity_score
            if a.has_sarcasm_signal:
                sarcasm_count += 1
            grouped.setdefault(a.polarity_label, []).append(a)

        pol_pcts = {k: round(v * 100.0 / total, 2) for k, v in pol_counts.items()}
        emo_pcts = {k: round(v * 100.0 / total, 2) for k, v in emo_counts.items()}

        if pol_pcts["POS"] >= 35.0 and pol_pcts["NEG"] >= 35.0:
            tendency = "Tranh cãi (Trái chiều)"
        else:
            dominant = max(pol_counts, key=pol_counts.get)  # type: ignore[arg-type]
            tendency = LABEL_VI_MAP[dominant]

        top_examples: dict[str, list[dict[str, Any]]] = {}
        for lbl in ("POS", "NEG", "NEU"):
            sorted_items = sorted(
                grouped.get(lbl, []),
                key=lambda x: (x.likes, x.polarity_confidence),
                reverse=True,
            )[: max(0, top_k)]
            top_examples[lbl] = [
                {
                    "comment": it.original_text,
                    "language": it.language,
                    "likes": it.likes,
                    "polarity_score": it.polarity_score,
                    "emotion": it.emotion_vi,
                    "confidence": it.polarity_confidence,
                }
                for it in sorted_items
            ]

        has_context_info = any(bool(a.context_alignment) for a in items)
        on_topic_summary: dict[str, Any] | None = None
        if has_context_info:
            on_items = [a for a in items if a.is_on_topic]
            on_cnt = len(on_items)
            on_pol_counts = {"POS": 0, "NEG": 0, "NEU": 0}
            for a in on_items:
                on_pol_counts[a.polarity_label] = on_pol_counts.get(a.polarity_label, 0) + 1
            on_pol_pcts = (
                {k: round(v * 100.0 / on_cnt, 2) for k, v in on_pol_counts.items()}
                if on_cnt > 0
                else {"POS": 0.0, "NEG": 0.0, "NEU": 0.0}
            )
            alignment_counts: dict[str, int] = {}
            rel_sum = 0.0
            for a in items:
                rel_sum += float(a.context_relevance or 0.0)
                if a.context_alignment:
                    alignment_counts[a.context_alignment] = (
                        alignment_counts.get(a.context_alignment, 0) + 1
                    )
            on_topic_summary = {
                "on_topic_count": on_cnt,
                "on_topic_pct": round(on_cnt * 100.0 / total, 2),
                "off_topic_count": total - on_cnt,
                "avg_context_relevance": round(rel_sum / total, 4),
                "on_topic_polarity_counts": on_pol_counts,
                "on_topic_polarity_percentages": on_pol_pcts,
                "alignment_counts": alignment_counts,
            }

        return {
            "total_valid_comments": total,
            "engine_mode": self.engine_mode,
            "full_models": self.full_models,
            "ensemble_formula": self._ensemble_formula_info(),
            "language_counts": lang_counts,
            "polarity_counts": pol_counts,
            "polarity_percentages": pol_pcts,
            "emotion_counts": emo_counts,
            "emotion_percentages": emo_pcts,
            "avg_polarity_score": round(pol_score_sum / total, 4),
            "avg_confidence": round(conf_sum / total, 4),
            "overall_tendency": tendency,
            "sarcasm_flagged_count": sarcasm_count,
            "confidence_distribution": confidence_distribution,
            "runtime_profile": self.runtime_profile.to_dict(),
            "classical_ml_benchmark": self._compact_benchmark_metrics(
                self.classical_suite.benchmark_metrics, self.classical_suite.cache_dir
            ),
            "model_timings_sec": self.last_model_timings,
            "top_examples": top_examples,
            "on_topic_summary": on_topic_summary,
        }

    def summarize_sentiments(
        self,
        analyzed: Sequence[AnalyzedComment],
        deduplicate_stats: bool = False,
        top_k: int = 3,
    ) -> dict[str, Any]:
        return self.summarize(analyzed, deduplicate_stats=deduplicate_stats, top_k=top_k)


SentimentEngine = CommentAnalyzer
