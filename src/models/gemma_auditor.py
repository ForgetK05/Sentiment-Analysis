from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score
from tqdm import tqdm

import src.models.classical_ml as _classical_ml_mod
from src.models.classical_ml import (
    CORE_EMOTION_MODEL_KEYS,
    EMOTION_LABELS,
    EMOTION_MODEL_META,
    EMOTION_VI_MAP,
    POLARITY_MODEL_META,
)
from src.models.llm_client import (
    DEFAULT_OLLAMA_URL,
    LLMClient,
)
from src.models.media_context import MediaAnalysisResult
from src.models.sentiment_engine import AnalyzedComment

BATCH_AUDIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "gemma_polarity": {
                        "type": "string",
                        "enum": ["POS", "NEG", "NEU"],
                    },
                    "gemma_emotion": {
                        "type": "string",
                        "enum": list(EMOTION_LABELS),
                    },
                    "gemma_is_sarcasm": {"type": "boolean"},
                    "gemma_reason": {"type": "string"},
                },
                "required": [
                    "id",
                    "gemma_polarity",
                    "gemma_emotion",
                    "gemma_is_sarcasm",
                    "gemma_reason",
                ],
            },
        }
    },
    "required": ["items"],
}

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "accuracy_verdict": {
            "type": "string",
            "enum": [
                "Chính xác cao",
                "Khá chính xác",
                "Trung bình (cần cải thiện)",
                "Chưa chính xác",
            ],
        },
        "best_model": {"type": "string"},
        "strengths": {
            "type": "array",
            "items": {"type": "string"},
        },
        "weaknesses": {
            "type": "array",
            "items": {"type": "string"},
        },
        "summary_vi": {"type": "string"},
    },
    "required": [
        "accuracy_verdict",
        "best_model",
        "strengths",
        "weaknesses",
        "summary_vi",
    ],
}

_AUDIT_SYSTEM_PROMPT = (
    "Bạn là giám khảo độc lập chuyên thẩm định cảm xúc bình luận TikTok (hỗ trợ cả Tiếng Việt và Tiếng Anh).\n"
    "Hãy đọc kỹ BỐI CẢNH VIDEO và đánh giá cảm xúc thực sự của từng bình luận một cách cân bằng, khách quan:\n"
    "1. PHÂN BIỆT RÕ 3 NHÃN POLARITY:\n"
    "   - POS: Khen ngợi, hào hứng, yêu thích, ủng hộ, đồng cảm tích cực "
    "(lưu ý: từ lóng tiếng Anh như 'peak', 'fire', 'smooth', 'holy shit this is peak', 'so freaking good' là POS).\n"
    "   - NEU: Câu hỏi, bình luận mô tả trung lập, suy ngẫm chung chung, đùa vui nhẹ không khen không chê, "
    "hoặc câu quá mơ hồ/ngắn không rõ thái độ. TUYỆT ĐỐI KHÔNG gán các câu trung lập/hỏi/mô tả này thành NEG.\n"
    "   - NEG: Chê bai, ghét, tức giận, buồn bã, sợ hãi, thất vọng, khinh thường, hoặc mỉa mai tiêu cực.\n"
    "2. PHÁT HIỆN NÓI MỈA / CHÂM BIẾM (`gemma_is_sarcasm`):\n"
    "   - Ví dụ: dùng emoji cười 🤣😂:)) nhưng nội dung thực chất đang cà khịa/chê bai.\n"
    "3. CẢM XÚC CHI TIẾT (`gemma_emotion`):\n"
    "   - Anger (tức giận), Sadness (buồn bã), Fear (lo lắng/sợ), Enjoyment (vui vẻ/hài lòng), "
    "Disgust (chán ghét/khó chịu), Surprise (ngạc nhiên), Other (trung tính/khác).\n"
    "4. Giải thích `gemma_reason` ngắn gọn 1 câu bằng tiếng Việt và trả về ĐẦY ĐỦ tất cả `id`."
)


@dataclass
class GemmaAuditItem:
    """Kết quả thẩm định thực tế của Gemma 4 E2B cho 1 bình luận."""

    comment_index: int
    gemma_audited: bool
    gemma_polarity: str
    gemma_emotion: str
    gemma_emotion_vi: str
    gemma_is_sarcasm: bool
    gemma_agrees_polarity: bool | None
    gemma_agrees_emotion: bool | None
    gemma_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_video_context(media_result: MediaAnalysisResult | dict[str, Any] | None) -> str:
    if media_result is None:
        return "Không có thông tin video (đánh giá thuần theo nội dung bình luận)."
    data = media_result.to_dict() if hasattr(media_result, "to_dict") else dict(media_result)
    doi_tuong = ", ".join(data.get("doi_tuong_chinh") or []) or "Chưa xác định"
    lines = [
        f"- Chủ đề chính: {data.get('chu_de_chinh', '')}",
        f"- Mục đích bài đăng: {data.get('muc_dich_chinh', '')}",
        f"- Quan điểm nội dung: {data.get('quan_diem_noi_dung', '')}",
        f"- Đối tượng chính: {doi_tuong}",
        f"- Sắc thái bài đăng: {data.get('sac_thai_noi_dung', '')}",
        f"- Tóm tắt: {data.get('tom_tat_ngan', '')}",
    ]
    key_points = [str(p).strip() for p in (data.get("chi_tiet_va_luan_diem") or []) if str(p).strip()][:5]
    if key_points:
        lines.append("- Chi tiết & luận điểm chính: " + " | ".join(key_points))
    note = str(data.get("luu_y_danh_gia_comment") or "").strip()
    if note:
        lines.append(f"- Lưu ý diễn giải bình luận: {note}")
    return "\n".join(lines)


def _extract_json_dict(raw_text: str) -> dict[str, Any] | None:
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return None
    fenced = re.sub(
        r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL
    ).strip()
    for candidate in (cleaned, fenced):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    match = re.search(r"\{.*\}", fenced, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _normalize_gemma_polarity(pol: str, is_sarcasm: bool) -> str:
    """Chuẩn hóa nhãn cực tính từ Gemma về POS/NEG/NEU."""
    pol = pol.strip().upper()
    if pol not in {"POS", "NEG", "NEU"}:
        pol = "NEU"
    if is_sarcasm and pol == "POS":
        return "NEG"
    return pol


_FALLBACK_CORE_POLARITY_MODEL_KEYS: tuple[str, ...] = (
    "tfidf_lr",
    "tfidf_ridge",
    "tfidf_sgd",
    "tfidf_svm",
    "tfidf_nbsvm",
    "ml_ensemble",
)


def _normalize_audit_text(item: AnalyzedComment) -> str:
    """Chuẩn hóa văn bản sạch để khử trùng lặp và tạo khóa cache ổn định."""
    base = str(getattr(item, "cleaned_text", "") or "").strip()
    if not base:
        base = str(getattr(item, "original_text", "") or "").strip()
    return " ".join(base.lower().split())


def _resolve_audit_cache_file(cache_path: str | Path | None) -> Path | None:
    if cache_path is None or not str(cache_path).strip():
        return None
    p = Path(cache_path)
    if p.is_dir() or p.suffix.lower() != ".json":
        return p / "audit_cache.json"
    return p


def _load_audit_cache(cache_file: Path | None) -> dict[str, dict[str, Any]]:
    if cache_file is None or not cache_file.is_file():
        return {}
    try:
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    valid: dict[str, dict[str, Any]] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, dict):
            continue
        is_sarcasm = bool(v.get("gemma_is_sarcasm", False))
        pol = _normalize_gemma_polarity(str(v.get("gemma_polarity", "NEU")), is_sarcasm)
        emo = str(v.get("gemma_emotion", "Other")).strip()
        if emo not in EMOTION_LABELS:
            emo = "Other"
        valid[k] = {
            "gemma_polarity": pol,
            "gemma_emotion": emo,
            "gemma_is_sarcasm": is_sarcasm,
            "gemma_reason": str(v.get("gemma_reason", "")).strip(),
        }
    return valid


def _save_audit_cache_atomic(
    cache_file: Path,
    new_entries: dict[str, dict[str, Any]],
) -> None:
    """Gộp và ghi tệp audit_cache.json theo cơ chế atomic replace."""
    if not new_entries:
        return
    merged = _load_audit_cache(cache_file)
    merged.update(new_entries)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(cache_file.parent),
            prefix=f".{cache_file.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_f:
            tmp_path = Path(tmp_f.name)
            json.dump(merged, tmp_f, ensure_ascii=False, indent=2)
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        os.replace(tmp_path, cache_file)
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _is_reference_model_row(row: dict[str, Any]) -> bool:
    return (
        row.get("tier") == "reference"
        or row.get("model_key") in {"gemma4", "gemma4_emo"}
        or "thẩm định ngữ cảnh" in str(row.get("model", "")).lower()
    )


def _row_agreement_pct(row: dict[str, Any]) -> float | None:
    val = row.get("agreement_vs_ai_pct")
    if val is None:
        val = row.get("agreement_vs_gemma_pct")
    return float(val) if val is not None else None


def _row_macro_f1(row: dict[str, Any]) -> float | None:
    val = row.get("macro_f1_vs_ai")
    if val is None:
        val = row.get("macro_f1_vs_gemma")
    return float(val) if val is not None else None


class GemmaAuditor:
    """Giai đoạn 4 (AI Đầu ra): Tự động dùng Gemma 4 (Local) hoặc Gemini API thẩm định thực tế & so sánh mô hình."""

    def __init__(
        self,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        model_name: str | None = None,
        batch_size: int | None = None,
        temperature: float = 0.1,
        timeout: int = 180,
        gemini_model: str | None = None,
        gemini_api_key: str | None = None,
        env_path: str | Path | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.llm_client = llm_client or LLMClient(
            ollama_url=ollama_url,
            model_name=model_name,
            gemini_model=gemini_model,
            gemini_api_key=gemini_api_key,
            temperature=temperature,
            repeat_penalty=1.05,
            timeout=timeout,
            env_path=env_path,
        )
        self.ollama_url = self.llm_client.ollama_url
        self._explicit_batch_size = max(1, int(batch_size)) if batch_size is not None else None
        self.temperature = float(temperature)
        self.timeout = timeout

    @property
    def active_provider(self) -> str:
        return self.llm_client.active_provider

    @property
    def model_name(self) -> str:
        return self.llm_client.model_name

    @property
    def display_name(self) -> str:
        return self.llm_client.display_name

    @property
    def batch_size(self) -> int:
        if self._explicit_batch_size is not None:
            return self._explicit_batch_size
        return 20 if self.llm_client.active_provider == "google" else 8

    def check_ready(self, timeout: float = 6.0) -> tuple[bool, str]:
        """Kiểm tra nhanh kết nối tới backend AI Giai đoạn 4 (Local Ollama hoặc Google Gemini API)."""
        return self.llm_client.check_ready(timeout=timeout)

    def check_ollama_ready(self, timeout: float = 4.0) -> tuple[bool, str]:
        """Kiểm tra nhanh kết nối tới backend AI Giai đoạn 4 (giữ tên cũ để tương thích ngược)."""
        return self.check_ready(timeout=timeout)

    def _call_ollama_json(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        raw_content = self.llm_client.chat_json_text(
            messages=messages,
            schema=schema,
            think=False,
        )
        parsed = _extract_json_dict(raw_content)
        if parsed is None:
            raise ValueError(f"{self.display_name} trả về JSON không hợp lệ: {raw_content[:200]}")
        return parsed

    def _audit_chunk(
        self,
        chunk_pairs: list[tuple[int, AnalyzedComment]],
        context_block: str,
    ) -> dict[int, dict[str, Any]]:
        comment_lines = [
            f"[{idx}] ({item.language.upper()}) {item.original_text}"
            for idx, item in chunk_pairs
        ]
        user_prompt = (
            f"BỐI CẢNH VIDEO/BÀI ĐĂNG:\n{context_block}\n\n"
            "DANH SÁCH BÌNH LUẬN CẦN ĐÁNH GIÁ ĐỘC LẬP:\n"
            + "\n".join(comment_lines)
            + "\n\nHãy đánh giá từng bình luận theo đúng `id` trong ngoặc vuông `[id]`."
        )
        messages = [
            {"role": "system", "content": _AUDIT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        parsed_map: dict[int, dict[str, Any]] = {}
        try:
            resp_obj = self._call_ollama_json(messages, BATCH_AUDIT_SCHEMA)
            for row in resp_obj.get("items") or []:
                if not isinstance(row, dict) or "id" not in row:
                    continue
                cid = int(row["id"])
                raw_pol = str(row.get("gemma_polarity", "NEU"))
                emo = str(row.get("gemma_emotion", "Other")).strip()
                if emo not in EMOTION_LABELS:
                    emo = "Other"
                is_sarcasm = bool(row.get("gemma_is_sarcasm", False))
                pol = _normalize_gemma_polarity(raw_pol, is_sarcasm)

                parsed_map[cid] = {
                    "gemma_polarity": pol,
                    "gemma_emotion": emo,
                    "gemma_is_sarcasm": is_sarcasm,
                    "gemma_reason": str(row.get("gemma_reason", "")).strip(),
                }
        except Exception as exc:
            if len(chunk_pairs) > 1:
                mid = len(chunk_pairs) // 2
                parsed_map.update(self._audit_chunk(chunk_pairs[:mid], context_block))
                parsed_map.update(self._audit_chunk(chunk_pairs[mid:], context_block))
                return parsed_map
            print(f"[Cảnh báo] Lỗi thẩm định {self.display_name} cho comment #{chunk_pairs[0][0]}: {exc}")
            return {}

        missing = [pair for pair in chunk_pairs if pair[0] not in parsed_map]
        if missing and len(chunk_pairs) > 1:
            if len(missing) == len(chunk_pairs):
                mid = len(missing) // 2
                parsed_map.update(self._audit_chunk(missing[:mid], context_block))
                parsed_map.update(self._audit_chunk(missing[mid:], context_block))
            else:
                parsed_map.update(self._audit_chunk(missing, context_block))
        return parsed_map

    def audit_comments(
        self,
        analyzed: Sequence[AnalyzedComment],
        media_result: MediaAnalysisResult | dict[str, Any] | None = None,
        audit_limit: int | None = None,
        audit_scope: str = "all",
        show_progress: bool = True,
        cache_path: str | Path | None = None,
        use_cache: bool = True,
    ) -> list[GemmaAuditItem]:
        """Dùng LLM (Local Gemma 4 hoặc Gemini API) thẩm định bình luận với dedup, cache đĩa và batch song song."""
        total = len(analyzed)
        if total == 0:
            return []

        if not getattr(self.llm_client, "_resolved", False):
            ok, reason = self.check_ready()
            if not ok:
                print(f"[Cảnh báo Giai đoạn 4] {reason}")
                return []
            if self.llm_client.fallback_used:
                print(f"[Giai đoạn 4 — Auto AI] {reason}")

        scope_norm = str(audit_scope or "all").strip().lower()
        if scope_norm not in {"all", "uncertain"}:
            scope_norm = "all"

        if scope_norm == "uncertain":
            candidate_indices = [
                i for i in range(total) if bool(getattr(analyzed[i], "needs_audit", False))
            ]
            if not candidate_indices:
                print("[Giai đoạn 4] Không có bình luận nào có cờ needs_audit=True để thẩm định.")
                return []
        else:
            candidate_indices = list(range(total))

        if audit_limit is not None and audit_limit < len(candidate_indices):
            ordered = sorted(
                candidate_indices,
                key=lambda i: (bool(getattr(analyzed[i], "needs_audit", False)), getattr(analyzed[i], "likes", 0)),
                reverse=True,
            )
            target_indices = sorted(ordered[:audit_limit])
        else:
            target_indices = candidate_indices

        context_block = _format_video_context(media_result)
        media_context_hash = hashlib.sha256(context_block.encode("utf-8")).hexdigest()
        active_model = str(self.llm_client.model_name or "")

        # Khử trùng lặp theo cleaned_text chuẩn hóa trước khi tra cache và gọi LLM
        rep_groups: dict[int, list[int]] = {}
        rep_by_norm: dict[str, int] = {}
        rep_cache_keys: dict[int, str] = {}
        for idx in target_indices:
            norm_text = _normalize_audit_text(analyzed[idx])
            existing_rep = rep_by_norm.get(norm_text)
            if existing_rep is None:
                rep_by_norm[norm_text] = idx
                rep_groups[idx] = [idx]
                key_raw = f"{norm_text}|{active_model}|{media_context_hash}"
                rep_cache_keys[idx] = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()
            else:
                rep_groups[existing_rep].append(idx)

        resolved_cache_file = _resolve_audit_cache_file(cache_path) if use_cache else None
        disk_cache = _load_audit_cache(resolved_cache_file) if resolved_cache_file is not None else {}

        raw_rep_results: dict[int, dict[str, Any]] = {}
        miss_pairs: list[tuple[int, AnalyzedComment]] = []
        for rep_idx in rep_groups:
            c_key = rep_cache_keys[rep_idx]
            cached = disk_cache.get(c_key) if use_cache else None
            if cached is not None:
                raw_rep_results[rep_idx] = cached
            else:
                miss_pairs.append((rep_idx, analyzed[rep_idx]))

        new_cache_entries: dict[str, dict[str, Any]] = {}
        if miss_pairs:
            chunks = [
                miss_pairs[start : start + self.batch_size]
                for start in range(0, len(miss_pairs), self.batch_size)
            ]
            is_gemini_remote = self.llm_client.active_provider in {"google", "gemini"}
            max_workers = 4 if (is_gemini_remote and len(chunks) > 1) else 1

            chunk_outputs: list[dict[int, dict[str, Any]]] = [{} for _ in chunks]
            if max_workers > 1:
                def _run_chunk_with_stagger(
                    chunk_pos: int, chunk_items: list[tuple[int, AnalyzedComment]]
                ) -> dict[int, dict[str, Any]]:
                    if 0 < chunk_pos < max_workers:
                        time.sleep(0.15 * chunk_pos)
                    return self._audit_chunk(chunk_items, context_block)

                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_pos = {
                        executor.submit(_run_chunk_with_stagger, pos, chunk): pos
                        for pos, chunk in enumerate(chunks)
                    }
                    completed_iter = as_completed(future_to_pos)
                    if show_progress:
                        completed_iter = tqdm(
                            completed_iter,
                            total=len(chunks),
                            desc=f"{self.display_name} thẩm định thực tế",
                            unit="batch",
                        )
                    for fut in completed_iter:
                        pos = future_to_pos[fut]
                        try:
                            chunk_outputs[pos] = fut.result()
                        except Exception as exc:
                            print(f"[Cảnh báo] Lỗi batch #{pos} của {self.display_name}: {exc}")
                            chunk_outputs[pos] = {}
            else:
                seq_iter = (
                    tqdm(chunks, desc=f"{self.display_name} thẩm định thực tế", unit="batch")
                    if show_progress
                    else chunks
                )
                for pos, chunk in enumerate(seq_iter):
                    chunk_outputs[pos] = self._audit_chunk(chunk, context_block)

            for part in chunk_outputs:
                for rep_idx, res in part.items():
                    raw_rep_results[rep_idx] = res
                    c_key = rep_cache_keys.get(rep_idx)
                    if c_key:
                        new_cache_entries[c_key] = res

        if resolved_cache_file is not None and new_cache_entries:
            _save_audit_cache_atomic(resolved_cache_file, new_cache_entries)

        raw_results: dict[int, dict[str, Any]] = {}
        for rep_idx, group_indices in rep_groups.items():
            res = raw_rep_results.get(rep_idx)
            if res is not None:
                for target_idx in group_indices:
                    raw_results[target_idx] = res

        audits: list[GemmaAuditItem] = []
        for idx, item in enumerate(analyzed):
            res = raw_results.get(idx)
            if res is None:
                audits.append(
                    GemmaAuditItem(
                        comment_index=idx,
                        gemma_audited=False,
                        gemma_polarity="",
                        gemma_emotion="",
                        gemma_emotion_vi="",
                        gemma_is_sarcasm=False,
                        gemma_agrees_polarity=None,
                        gemma_agrees_emotion=None,
                        gemma_reason="",
                    )
                )
            else:
                g_pol = res["gemma_polarity"]
                g_emo = res["gemma_emotion"]
                base_pol = str(getattr(item, "polarity_label", "") or "").strip()
                base_emo = str(getattr(item, "emotion_label", "") or "").strip()
                audits.append(
                    GemmaAuditItem(
                        comment_index=idx,
                        gemma_audited=True,
                        gemma_polarity=g_pol,
                        gemma_emotion=g_emo,
                        gemma_emotion_vi=EMOTION_VI_MAP.get(g_emo, g_emo),
                        gemma_is_sarcasm=res["gemma_is_sarcasm"],
                        gemma_agrees_polarity=(g_pol == base_pol) if base_pol else None,
                        gemma_agrees_emotion=(g_emo == base_emo) if base_emo else None,
                        gemma_reason=res["gemma_reason"],
                    )
                )
        return audits

    def generate_overall_verdict(
        self,
        analyzed: Sequence[AnalyzedComment],
        audits: Sequence[GemmaAuditItem],
        model_comparison: list[dict[str, Any]],
        media_result: MediaAnalysisResult | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        audited_pairs = [(a, g) for a, g in zip(analyzed, audits) if g.gemma_audited]
        if not audited_pairs:
            return {
                "accuracy_verdict": "Chưa kiểm định",
                "best_model": "",
                "audited_count": 0,
                "sarcasm_detected_count": 0,
                "sarcasm_rate_pct": 0.0,
                "strengths": [],
                "weaknesses": [],
                "summary_vi": f"Chưa chạy bước thẩm định bằng {self.display_name}.",
            }

        sarcasm_cnt = sum(1 for _, g in audited_pairs if g.gemma_is_sarcasm)
        sarcasm_rate = round(sarcasm_cnt * 100.0 / len(audited_pairs), 2)

        mismatches = [
            {
                "comment": a.original_text,
                "language": a.language,
                "hybrid_pred": f"{a.polarity_label} ({a.emotion_vi})",
                "gemma_truth": f"{g.gemma_polarity} ({g.gemma_emotion_vi})",
                "sarcasm": g.gemma_is_sarcasm,
                "reason": g.gemma_reason,
            }
            for a, g in audited_pairs
            if not g.gemma_agrees_polarity
        ][:12]

        non_ref_rows = [r for r in model_comparison if not _is_reference_model_row(r)]
        best_row = max(
            non_ref_rows,
            key=lambda r: (_row_agreement_pct(r) or 0.0, _row_macro_f1(r) or 0.0),
            default={},
        )
        ref_names_lower = {
            str(r.get("model", "")).strip().lower()
            for r in model_comparison
            if _is_reference_model_row(r) and str(r.get("model", "")).strip()
        }
        ref_names_lower.update({"gemma4", "gemma4_emo", self.display_name.strip().lower()})

        comp_summary = [
            {
                "model": row["model"],
                "agreement_pct": _row_agreement_pct(row),
                "macro_f1": _row_macro_f1(row),
                "pos_pct": row["pos_pct"],
                "neg_pct": row["neg_pct"],
                "neu_pct": row["neu_pct"],
            }
            for row in non_ref_rows
        ]

        prompt = (
            f"BỐI CẢNH VIDEO:\n{_format_video_context(media_result)}\n\n"
            f"THỐNG KÊ THẨM ĐỊNH ({len(audited_pairs)} bình luận, {sarcasm_cnt} câu mỉa mai = {sarcasm_rate}%):\n"
            f"{json.dumps(comp_summary, ensure_ascii=False, indent=2)}\n\n"
            f"MỘT SỐ CÂU HỆ THỐNG HYBRID LỆCH SO VỚI {self.display_name.upper()}:\n"
            f"{json.dumps(mismatches, ensure_ascii=False, indent=2)}\n\n"
            "Hãy đưa ra đánh giá tổng quan trung thực xem hệ thống ML/DL đã đánh giá đúng chưa, "
            "chọn `best_model` từ danh sách các mô hình trong thống kê trên (không chọn mô hình tham chiếu AI), "
            "nêu điểm mạnh và điểm yếu còn tồn tại."
        )

        try:
            verdict = self._call_ollama_json(
                [
                    {
                        "role": "system",
                        "content": "Bạn là chuyên gia đánh giá chất lượng hệ thống NLP song ngữ Việt – Anh. Trả về JSON súc tích, khách quan.",
                    },
                    {"role": "user", "content": prompt},
                ],
                VERDICT_SCHEMA,
            )
            chosen_best = str(verdict.get("best_model") or "").strip()
            chosen_lower = chosen_best.lower()
            if (
                not chosen_best
                or chosen_lower in ref_names_lower
                or "thẩm định ngữ cảnh" in chosen_lower
                or "multimodal llm reference" in chosen_lower
            ):
                verdict["best_model"] = best_row.get("model", "Hybrid Ensemble")
        except Exception as exc:
            best_agree = _row_agreement_pct(best_row)
            verdict = {
                "accuracy_verdict": "Khá chính xác",
                "best_model": best_row.get("model", "Hybrid Ensemble"),
                "strengths": ["Hoàn thành phân loại đa mô hình song ngữ và đối chiếu thực tế."],
                "weaknesses": [f"Không tạo được nhận xét LLM chi tiết ({exc})."],
                "summary_vi": (
                    f"Đã thẩm định {len(audited_pairs)} bình luận, tỷ lệ mỉa mai {sarcasm_rate}%. "
                    f"Mô hình khớp cao nhất: {best_row.get('model', 'N/A')} "
                    f"({best_agree if best_agree is not None else 'N/A'}%)."
                ),
            }

        verdict["audited_count"] = len(audited_pairs)
        verdict["sarcasm_detected_count"] = sarcasm_cnt
        verdict["sarcasm_rate_pct"] = sarcasm_rate
        return verdict


def build_model_comparison(
    analyzed: Sequence[AnalyzedComment],
    audits: Sequence[GemmaAuditItem] | None = None,
    timings: dict[str, Any] | None = None,
    full_models: bool = False,
    ai_auditor_label: str = "Gemma 4 E2B",
) -> dict[str, Any]:
    """Tạo bảng so sánh toàn diện các mô hình Classical ML, Lexicon, Deep Learning (nếu bật Hybrid) và Ensemble."""
    total = len(analyzed)
    timings = timings or {}
    if total == 0:
        return {"polarity_models": [], "emotion_models": []}

    has_dl = any(
        bool(getattr(a, "dl_primary_model", ""))
        or bool(getattr(a, "pred_dl_primary", ""))
        or bool(getattr(a, "pred_visobert", ""))
        for a in analyzed
    )
    has_ml = any(
        bool(getattr(a, "pred_cnb", ""))
        or bool(getattr(a, "pred_lr", ""))
        or bool(getattr(a, "pred_ridge", ""))
        or bool(getattr(a, "pred_sgd", ""))
        or bool(getattr(a, "pred_svm", ""))
        or bool(getattr(a, "pred_nbsvm", ""))
        or bool(getattr(a, "pred_nb", ""))
        or bool(getattr(a, "pred_ml_ensemble", ""))
        for a in analyzed
    )
    has_emo_ml = any(bool(getattr(a, "emotion_ml_label", "")) for a in analyzed)

    has_vi = any(a.language == "vi" for a in analyzed)
    has_en = any(a.language == "en" for a in analyzed)
    if has_vi and has_en:
        dl_pol_name = "PhoBERT (VI) / Twitter-RoBERTa (EN)"
        dl_emo_name = "PhoBERT Emotion (VI) / DistilRoBERTa (EN)"
        dl_pol_time = round(
            float(timings.get("phobert_sentiment_sec") or 0.0)
            + float(timings.get("en_roberta_sentiment_sec") or 0.0),
            3,
        )
        dl_emo_time = round(
            float(timings.get("phobert_emotion_sec") or 0.0)
            + float(timings.get("en_roberta_emotion_sec") or 0.0),
            3,
        )
    elif has_en:
        dl_pol_name = "Twitter-RoBERTa Sentiment (EN)"
        dl_emo_name = "DistilRoBERTa Emotion (EN)"
        dl_pol_time = timings.get("en_roberta_sentiment_sec")
        dl_emo_time = timings.get("en_roberta_emotion_sec")
    else:
        dl_pol_name = "PhoBERT + underthesea (wonrax)"
        dl_emo_name = "PhoBERT Emotion (visolex/UIT-VSMEC)"
        dl_pol_time = timings.get("phobert_sentiment_sec")
        dl_emo_time = timings.get("phobert_emotion_sec")

    has_audit = bool(audits and any(g.gemma_audited for g in audits))
    audited_indices = [i for i, g in enumerate(audits) if g.gemma_audited] if audits else []
    gemma_pol_truth = [audits[i].gemma_polarity for i in audited_indices] if has_audit and audits else []
    gemma_emo_truth = [audits[i].gemma_emotion for i in audited_indices] if has_audit and audits else []

    ml_pol_time = timings.get("classical_ml_polarity_sec")
    ml_emo_time = timings.get("classical_ml_emotion_sec")
    ml_pol_timings = timings.get("ml_model_timings_sec") or {}
    ml_emo_timings = timings.get("ml_emo_model_timings_sec") or {}

    def _ml_t(timing_map: dict[str, Any], key: str, fallback: Any) -> Any:
        val = timing_map.get(key)
        if val is not None:
            return round(float(val), 4)
        return fallback

    pol_attr_by_key = {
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
    full_pol_keys = tuple(pol_attr_by_key.keys())
    core_pol_keys = tuple(
        getattr(_classical_ml_mod, "CORE_POLARITY_MODEL_KEYS", _FALLBACK_CORE_POLARITY_MODEL_KEYS)
    )
    selected_pol_keys = full_pol_keys if full_models else core_pol_keys

    polarity_rows: list[dict[str, Any]] = []
    if has_ml or has_dl:
        # Tuple: (model_key, tier, display_name, family, attr, t_sec)
        polarity_specs: list[tuple[str, str, str, str, str, Any]] = []
        for m_key in selected_pol_keys:
            meta = POLARITY_MODEL_META.get(m_key, {})
            tier = "ensemble" if m_key == "ml_ensemble" else "base"
            polarity_specs.append(
                (
                    m_key,
                    tier,
                    meta.get("display_name", m_key),
                    meta.get("family", "Classical ML"),
                    pol_attr_by_key[m_key],
                    _ml_t(ml_pol_timings, m_key, ml_pol_time),
                )
            )
        polarity_specs.append(
            ("lexicon", "base", "Bilingual Lexicon + Rules", "Rule-based NLP", "pred_lexicon", timings.get("lexicon_rules_sec"))
        )
        if has_dl:
            if has_vi and has_en:
                polarity_specs.extend(
                    [
                        ("phobert", "base", "PhoBERT (VI)", "Deep Learning", "pred_phobert", timings.get("phobert_sentiment_sec")),
                        ("visobert", "base", "ViSoBERT (5CD-AI, VI)", "Deep Learning", "pred_visobert", timings.get("visobert_sec")),
                        ("roberta", "base", "Twitter-RoBERTa (EN)", "Deep Learning", "pred_roberta", timings.get("en_roberta_sentiment_sec")),
                    ]
                )
            elif has_en:
                polarity_specs.append(("roberta", "base", dl_pol_name, "Deep Learning", "pred_dl_primary", dl_pol_time))
            else:
                polarity_specs.extend(
                    [
                        ("visobert", "base", "ViSoBERT (5CD-AI, VI)", "Deep Learning", "pred_visobert", timings.get("visobert_sec")),
                        ("phobert", "base", dl_pol_name, "Deep Learning", "pred_dl_primary", dl_pol_time),
                    ]
                )
            polarity_specs.append(("system_main", "system", "Hybrid Ensemble (Hệ thống chính)", "Hybrid ML + DL", "polarity_label", timings.get("stage3_total_sec")))
        else:
            polarity_specs.append(("system_main", "system", "ML Ensemble + Lexicon (Hệ thống chính)", "Classical ML Ensemble", "polarity_label", timings.get("stage3_total_sec")))

        for model_key, tier, display_name, family, attr, t_sec in polarity_specs:
            # Với các mô hình theo từng ngôn ngữ, chỉ đánh giá trên đúng tập bình luận của ngôn ngữ đó
            if attr == "pred_visobert":
                preds_all = [a.pred_visobert for a in analyzed]
                eval_indices = [i for i, p in enumerate(preds_all) if p]
            elif attr == "pred_phobert":
                preds_all = [
                    getattr(a, "pred_phobert", "") or (a.pred_dl_primary if a.language == "vi" else "")
                    for a in analyzed
                ]
                eval_indices = [i for i, p in enumerate(preds_all) if p]
            elif attr == "pred_roberta":
                preds_all = [
                    getattr(a, "pred_roberta", "") or (a.pred_dl_primary if a.language == "en" else "")
                    for a in analyzed
                ]
                eval_indices = [i for i, p in enumerate(preds_all) if p]
            else:
                preds_all = [getattr(a, attr) for a in analyzed]
                eval_indices = [i for i, p in enumerate(preds_all) if p] if not full_models else list(range(total))
                if not eval_indices and full_models:
                    eval_indices = list(range(total))

            if not eval_indices:
                continue

            sub_total = len(eval_indices) or 1
            pos_cnt = sum(1 for i in eval_indices if preds_all[i] == "POS")
            neu_cnt = sum(1 for i in eval_indices if preds_all[i] == "NEU")
            neg_cnt = sum(1 for i in eval_indices if preds_all[i] == "NEG")

            agreement_pct: float | None = None
            macro_f1: float | None = None
            kappa: float | None = None

            if has_audit and audited_indices and audits:
                eval_set = set(eval_indices)
                aud_eval = [i for i in audited_indices if i in eval_set]
                if aud_eval:
                    y_true_sub = [audits[i].gemma_polarity for i in aud_eval]
                    y_pred_sub = [preds_all[i] for i in aud_eval]
                    matches = sum(1 for yt, yp in zip(y_true_sub, y_pred_sub) if yt == yp)
                    agreement_pct = round(matches * 100.0 / len(aud_eval), 2)
                    macro_f1 = round(
                        float(
                            f1_score(
                                y_true_sub,
                                y_pred_sub,
                                labels=["POS", "NEG", "NEU"],
                                average="macro",
                                zero_division=0,
                            )
                        ),
                        4,
                    )
                    try:
                        kappa_val = cohen_kappa_score(
                            y_true_sub, y_pred_sub, labels=["POS", "NEG", "NEU"]
                        )
                        kappa = 0.0 if np.isnan(kappa_val) else round(float(kappa_val), 4)
                    except Exception:
                        kappa = None

            polarity_rows.append(
                {
                    "model_key": model_key,
                    "tier": tier,
                    "model": display_name,
                    "family": family,
                    "total_comments": len(eval_indices),
                    "pos_count": pos_cnt,
                    "neu_count": neu_cnt,
                    "neg_count": neg_cnt,
                    "pos_pct": round(pos_cnt * 100.0 / sub_total, 2),
                    "neu_pct": round(neu_cnt * 100.0 / sub_total, 2),
                    "neg_pct": round(neg_cnt * 100.0 / sub_total, 2),
                    "agreement_vs_ai_pct": agreement_pct,
                    "macro_f1_vs_ai": macro_f1,
                    "cohen_kappa_vs_ai": kappa,
                    "inference_time_sec": t_sec,
                }
            )

    if has_audit and audited_indices:
        g_pos = sum(1 for p in gemma_pol_truth if p == "POS")
        g_neu = sum(1 for p in gemma_pol_truth if p == "NEU")
        g_neg = sum(1 for p in gemma_pol_truth if p == "NEG")
        n_aud = len(audited_indices)
        polarity_rows.append(
            {
                "model_key": "gemma4",
                "tier": "reference",
                "model": f"{ai_auditor_label} (Thẩm định ngữ cảnh)",
                "family": "Multimodal LLM Reference",
                "total_comments": n_aud,
                "pos_count": g_pos,
                "neu_count": g_neu,
                "neg_count": g_neg,
                "pos_pct": round(g_pos * 100.0 / n_aud, 2),
                "neu_pct": round(g_neu * 100.0 / n_aud, 2),
                "neg_pct": round(g_neg * 100.0 / n_aud, 2),
                "agreement_vs_ai_pct": 100.0,
                "macro_f1_vs_ai": 1.0,
                "cohen_kappa_vs_ai": 1.0,
                "inference_time_sec": timings.get("gemma_audit_sec"),
            }
        )

    emo_attr_by_key = {
        "emo_cnb": "pred_emo_cnb",
        "emo_lr": "pred_emo_lr",
        "emo_ridge": "pred_emo_ridge",
        "emo_svm": "pred_emo_svm",
        "emo_nbsvm": "pred_emo_nbsvm",
        "emo_sgd": "pred_emo_sgd",
        "emo_ensemble": "emotion_ml_label",
    }
    full_emo_keys = tuple(emo_attr_by_key.keys())
    selected_emo_keys = full_emo_keys if full_models else CORE_EMOTION_MODEL_KEYS

    emotion_rows: list[dict[str, Any]] = []
    if has_ml or has_dl:
        emotion_specs: list[tuple[str, str, str, str, str, Any]] = []
        if has_emo_ml:
            for e_key in selected_emo_keys:
                meta = EMOTION_MODEL_META.get(e_key, {})
                tier = "ensemble" if e_key == "emo_ensemble" else "base"
                emotion_specs.append(
                    (
                        e_key,
                        tier,
                        meta.get("display_name", e_key),
                        meta.get("family", "Classical ML"),
                        emo_attr_by_key[e_key],
                        _ml_t(ml_emo_timings, e_key, ml_emo_time),
                    )
                )
        if has_dl:
            emotion_specs.append(
                ("dl_emotion", "system", dl_emo_name, "Deep Learning", "emotion_label", dl_emo_time)
            )
        else:
            emotion_specs.append(
                (
                    "emo_system_main",
                    "system",
                    "ML Emotion Ensemble + Cues (Hệ thống chính)",
                    "Classical ML Ensemble",
                    "emotion_label",
                    ml_emo_time,
                )
            )
        for model_key, tier, display_name, family, attr, t_sec in emotion_specs:
            preds = [getattr(a, attr) for a in analyzed]
            if not any(preds):
                continue
            agreement_pct = None
            macro_f1 = None
            kappa = None
            if has_audit and audited_indices:
                sub_preds = [preds[i] for i in audited_indices]
                matches = sum(1 for yt, yp in zip(gemma_emo_truth, sub_preds) if yt == yp)
                agreement_pct = round(matches * 100.0 / len(audited_indices), 2)
                macro_f1 = round(
                    float(
                        f1_score(
                            gemma_emo_truth,
                            sub_preds,
                            labels=list(EMOTION_LABELS),
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    4,
                )
                try:
                    kappa_val = cohen_kappa_score(
                        gemma_emo_truth, sub_preds, labels=list(EMOTION_LABELS)
                    )
                    kappa = 0.0 if np.isnan(kappa_val) else round(float(kappa_val), 4)
                except Exception:
                    kappa = None
            emotion_rows.append(
                {
                    "model_key": model_key,
                    "tier": tier,
                    "model": display_name,
                    "family": family,
                    "agreement_vs_ai_pct": agreement_pct,
                    "macro_f1_vs_ai": macro_f1,
                    "cohen_kappa_vs_ai": kappa,
                    "inference_time_sec": t_sec,
                }
            )
    elif has_audit and audited_indices:
        emotion_rows.append(
            {
                "model_key": "gemma4_emo",
                "tier": "reference",
                "model": f"{ai_auditor_label} (Emotion)",
                "family": "Multimodal LLM Reference",
                "agreement_vs_ai_pct": 100.0,
                "macro_f1_vs_ai": 1.0,
                "cohen_kappa_vs_ai": 1.0,
                "inference_time_sec": timings.get("gemma_audit_sec"),
            }
        )

    return {
        "polarity_models": polarity_rows,
        "emotion_models": emotion_rows,
    }
