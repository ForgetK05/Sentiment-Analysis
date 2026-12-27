"""Giai đoạn 4 (AI Đầu ra): thẩm định bình luận TikTok bằng LLM và đối chiếu mô hình.

Luồng xử lý chính:
- Chọn tập bình luận cần kiểm định theo chế độ ``uncertain`` (chỉ các câu gắn cờ
  ``needs_audit``) hoặc ``all``, sau đó giới hạn theo ``audit_limit`` nếu có.
- Khử trùng lặp theo văn bản đã chuẩn hóa và tra/ghi cache đĩa nguyên tử
  (``audit_cache.json``) theo khóa ``text + model + media_context_hash``.
- Gọi LLM theo lô (chạy song song có lệch nhịp với Gemini API, tuần tự với Ollama),
  ép cấu trúc JSON qua schema và tự chia đôi lô (bisect) khi lỗi parse hoặc thiếu ``id``.
- Tổng hợp bảng đối chiếu mô hình (``build_model_comparison``) gồm tỷ lệ khớp,
  Macro-F1 và Cohen's Kappa trên tập có nhãn thẩm định, rồi sinh nhận định tổng quan
  (``generate_overall_verdict``) kèm cơ chế fallback khi LLM lỗi.
"""

from __future__ import annotations

# Thư viện chuẩn: băm khóa cache, JSON, thao tác tệp nguyên tử, regex, song song hóa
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

# Thư viện tính toán metric và thanh tiến trình
import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score
from tqdm import tqdm

# Metadata mô hình và danh sách nhãn cảm xúc dùng chung từ module Classical ML
import src.models.classical_ml as _classical_ml_mod
from src.models.classical_ml import (
    CORE_EMOTION_MODEL_KEYS,
    EMOTION_LABELS,
    EMOTION_MODEL_META,
    EMOTION_VI_MAP,
    POLARITY_MODEL_META,
)
# Client LLM đa backend (Ollama cục bộ / Google Gemini API) và kiểu dữ liệu đầu vào
from src.models.llm_client import (
    DEFAULT_OLLAMA_URL,
    LLMClient,
)
from src.models.media_context import MediaAnalysisResult
from src.models.sentiment_engine import AnalyzedComment

# Schema JSON cho kết quả thẩm định theo lô: mỗi phần tử bắt buộc chứa id, cực tính,
# nhãn cảm xúc nằm trong EMOTION_LABELS, cờ mỉa mai và lý do ngắn bằng tiếng Việt.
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

# Schema JSON cho nhận định tổng quan cuối Giai đoạn 4: mức độ chính xác, tên mô hình
# tốt nhất (không tính mô hình tham chiếu AI), điểm mạnh, điểm yếu và tóm tắt tiếng Việt.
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

# System prompt định nghĩa quy tắc chấm độc lập song ngữ Việt - Anh:
# 1) ranh giới giữa POS / NEU / NEG (gồm từ lóng tiếng Anh và câu trung lập),
# 2) tiêu chí gắn cờ nói mỉa, 3) ánh xạ 7 nhãn cảm xúc, 4) yêu cầu lý do ngắn và đủ id.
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
    """Kết quả thẩm định của LLM Giai đoạn 4 cho một bình luận.

    Lưu nhãn cực tính/cảm xúc do LLM chấm độc lập, cờ nói mỉa, trạng thái đồng
    thuận so với hệ thống chính và lý do giải thích bằng tiếng Việt.
    """

    # Vị trí bình luận gốc trong danh sách AnalyzedComment đầu vào
    comment_index: int
    # Cờ đánh dấu bình luận có được thẩm định thành công hay bị bỏ qua/lỗi
    gemma_audited: bool
    # Nhãn cực tính (POS/NEG/NEU) và cảm xúc tiếng Anh/tiếng Việt từ LLM
    gemma_polarity: str
    gemma_emotion: str
    gemma_emotion_vi: str
    # Cờ mỉa mai và trạng thái khớp với nhãn cực tính/cảm xúc của hệ thống chính
    gemma_is_sarcasm: bool
    gemma_agrees_polarity: bool | None
    gemma_agrees_emotion: bool | None
    # Lý do chấm ngắn gọn 1 câu bằng tiếng Việt
    gemma_reason: str

    def to_dict(self) -> dict[str, Any]:
        """Chuyển dataclass kết quả thẩm định sang dict thuần để xuất JSON/CSV."""
        # Dùng dataclasses.asdict để giữ nguyên toàn bộ tên trường và giá trị
        return asdict(self)


def _format_video_context(media_result: MediaAnalysisResult | dict[str, Any] | None) -> str:
    """Định dạng kết quả phân tích video thành khối văn bản đưa vào prompt LLM.

    Args:
        media_result: Đối tượng ``MediaAnalysisResult``, dict tương đương hoặc ``None``.

    Returns:
        Chuỗi mô tả bối cảnh video gồm chủ đề, mục đích, quan điểm, đối tượng,
        sắc thái, tóm tắt, tối đa 5 luận điểm và lưu ý diễn giải bình luận.
    """
    # Trường hợp không có dữ liệu media: báo rõ để LLM chỉ dựa trên nội dung chữ
    if media_result is None:
        return "Không có thông tin video (đánh giá thuần theo nội dung bình luận)."
    # Chuẩn hóa đầu vào về dict dù caller truyền dataclass hay dict rời
    data = media_result.to_dict() if hasattr(media_result, "to_dict") else dict(media_result)
    # Ghép danh sách đối tượng chính, fallback sang nhãn mặc định khi rỗng
    doi_tuong = ", ".join(data.get("doi_tuong_chinh") or []) or "Chưa xác định"
    # Tập hợp 6 trường mô tả cốt lõi của bài đăng/video
    lines = [
        f"- Chủ đề chính: {data.get('chu_de_chinh', '')}",
        f"- Mục đích bài đăng: {data.get('muc_dich_chinh', '')}",
        f"- Quan điểm nội dung: {data.get('quan_diem_noi_dung', '')}",
        f"- Đối tượng chính: {doi_tuong}",
        f"- Sắc thái bài đăng: {data.get('sac_thai_noi_dung', '')}",
        f"- Tóm tắt: {data.get('tom_tat_ngan', '')}",
    ]
    # Lọc các luận điểm không rỗng và cắt tối đa 5 ý để không phình độ dài prompt
    key_points = [str(p).strip() for p in (data.get("chi_tiet_va_luan_diem") or []) if str(p).strip()][:5]
    if key_points:
        lines.append("- Chi tiết & luận điểm chính: " + " | ".join(key_points))
    # Bổ sung lưu ý diễn giải comment (nếu Giai đoạn 2 có sinh ra)
    note = str(data.get("luu_y_danh_gia_comment") or "").strip()
    if note:
        lines.append(f"- Lưu ý diễn giải bình luận: {note}")
    # Nối thành khối bullet nhiều dòng
    return "\n".join(lines)


def _extract_json_dict(raw_text: str) -> dict[str, Any] | None:
    """Trích xuất an toàn một object JSON dạng ``dict`` từ phản hồi thô của LLM.

    Thử lần lượt parse nguyên văn, bóc code fence markdown (```json ... ```),
    rồi fallback sang regex tìm khối ``{...}`` ngoài cùng khi model kèm lời dẫn.

    Args:
        raw_text: Chuỗi phản hồi thô do LLM trả về.

    Returns:
        Dict JSON đã parse nếu hợp lệ, ngược lại trả ``None``.
    """
    # Loại bỏ khoảng trắng dư và thoát sớm nếu phản hồi rỗng
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return None
    # Gỡ hàng rào markdown ```json ... ``` nếu LLM bọc JSON trong code block
    fenced = re.sub(
        r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL
    ).strip()
    # Thử parse trực tiếp bản gốc trước rồi mới đến bản đã bỏ code fence
    for candidate in (cleaned, fenced):
        try:
            obj = json.loads(candidate)
            # Chỉ chấp nhận object JSON (dict), bỏ qua array hoặc giá trị đơn lẻ
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Fallback: bắt đoạn từ dấu '{' đầu tiên đến '}' cuối cùng khi có text thừa quanh JSON
    match = re.search(r"\{.*\}", fenced, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    # Không parse được object JSON hợp lệ sau mọi lớp phòng thủ
    return None


def _normalize_gemma_polarity(pol: str, is_sarcasm: bool) -> str:
    """Chuẩn hóa nhãn cực tính từ LLM về tập ``POS`` / ``NEG`` / ``NEU``.

    Nhãn lạ sẽ được đưa về ``NEU``; nếu câu vừa gắn cờ mỉa mai vừa mang nhãn
    ``POS`` (lời khen ngược nghĩa) thì đảo sang ``NEG``.

    Args:
        pol: Chuỗi nhãn cực tính thô.
        is_sarcasm: Cờ chỉ thị bình luận có mang sắc thái mỉa mai/châm biếm không.

    Returns:
        Một trong ba nhãn chuẩn: ``"POS"``, ``"NEG"`` hoặc ``"NEU"``.
    """
    # Chuẩn hóa chữ hoa và bỏ khoảng trắng biên trước khi đối chiếu
    pol = pol.strip().upper()
    # Rơi về NEU nếu model trả nhãn ngoài tập hợp lệ
    if pol not in {"POS", "NEG", "NEU"}:
        pol = "NEU"
    # Với câu nói mỉa kiểu khen ngược, đảo cực tính tích cực thành tiêu cực
    if is_sarcasm and pol == "POS":
        return "NEG"
    # Trả nhãn đã chuẩn hóa
    return pol


# Danh sách khóa mô hình cực tính cốt lõi dự phòng khi không đọc được từ classical_ml
_FALLBACK_CORE_POLARITY_MODEL_KEYS: tuple[str, ...] = (
    "tfidf_lr",
    "tfidf_ridge",
    "tfidf_sgd",
    "tfidf_svm",
    "tfidf_nbsvm",
    "ml_ensemble",
)


def _normalize_audit_text(item: AnalyzedComment) -> str:
    """Chuẩn hóa văn bản bình luận để khử trùng lặp và tạo khóa cache ổn định.

    Ưu tiên ``cleaned_text``; nếu rỗng thì dùng ``original_text``.

    Args:
        item: Đối tượng bình luận đã qua phân tích Giai đoạn 3.

    Returns:
        Chuỗi chữ thường đã gộp mọi khoảng trắng liên tiếp thành một dấu cách.
    """
    # Lấy bản đã tiền xử lý ở Giai đoạn 3 làm khóa ưu tiên để gom biến thể tương đương
    base = str(getattr(item, "cleaned_text", "") or "").strip()
    # Fallback sang văn bản gốc nếu bình luận toàn emoji/ký tự bị làm sạch hết
    if not base:
        base = str(getattr(item, "original_text", "") or "").strip()
    # Hạ chữ thường và thu gọn khoảng trắng liên tiếp
    return " ".join(base.lower().split())


def _resolve_audit_cache_file(cache_path: str | Path | None) -> Path | None:
    """Quy đổi đường dẫn cache đầu vào thành đường dẫn tệp JSON cụ thể.

    Args:
        cache_path: Thư mục hoặc đường dẫn tệp ``.json`` (có thể ``None`` hoặc rỗng).

    Returns:
        Đối tượng ``Path`` trỏ tới tệp cache (mặc định ``audit_cache.json`` nếu là
        thư mục/không có đuôi ``.json``), hoặc ``None`` nếu tắt cache đĩa.
    """
    # Không sử dụng cache đĩa khi caller không truyền đường dẫn
    if cache_path is None or not str(cache_path).strip():
        return None
    p = Path(cache_path)
    # Nếu là thư mục hoặc không kết thúc bằng .json thì gắn tên tệp mặc định
    if p.is_dir() or p.suffix.lower() != ".json":
        return p / "audit_cache.json"
    # Đã là đường dẫn tệp .json rõ ràng
    return p


def _load_audit_cache(cache_file: Path | None) -> dict[str, dict[str, Any]]:
    """Nạp và kiểm tra tính hợp lệ của tệp cache thẩm định trên đĩa.

    Các mục sai cấu trúc bị bỏ qua; nhãn cực tính và cảm xúc được chuẩn hóa lại
    trước khi đưa vào bộ nhớ để chặn dữ liệu cũ hoặc hỏng định dạng.

    Args:
        cache_file: Đường dẫn tới ``audit_cache.json`` hoặc ``None``.

    Returns:
        Dict ánh xạ khóa băm SHA-256 sang kết quả thẩm định đã chuẩn hóa.
    """
    # Trả dict rỗng khi chưa bật cache hoặc tệp chưa tồn tại
    if cache_file is None or not cache_file.is_file():
        return {}
    # Đọc JSON từ đĩa; nếu tệp hỏng thì bỏ qua cache thay vì dừng pipeline
    try:
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
    except Exception:
        return {}
    # Bảo vệ trường hợp nội dung JSON không phải object cấp gốc
    if not isinstance(raw, dict):
        return {}
    valid: dict[str, dict[str, Any]] = {}
    # Lọc và chuẩn hóa từng bản ghi cache trước khi cho phép tái sử dụng
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, dict):
            continue
        is_sarcasm = bool(v.get("gemma_is_sarcasm", False))
        # Chuẩn hóa lại cực tính (áp dụng cả quy tắc đảo nhãn mỉa mai)
        pol = _normalize_gemma_polarity(str(v.get("gemma_polarity", "NEU")), is_sarcasm)
        emo = str(v.get("gemma_emotion", "Other")).strip()
        # Chỉ giữ nhãn cảm xúc nằm trong danh sách EMOTION_LABELS hợp lệ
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
    """Gộp kết quả mới và ghi ``audit_cache.json`` theo cơ chế atomic write.

    Ghi vào tệp tạm cùng thư mục, gọi ``flush`` + ``os.fsync`` rồi dùng
    ``os.replace`` để tránh hỏng tệp cache khi tiến trình bị ngắt giữa chừng.

    Args:
        cache_file: Đường dẫn đích của tệp cache JSON.
        new_entries: Các bản ghi mới cần gộp thêm vào cache hiện có.
    """
    # Không thực hiện ghi đĩa nếu không có bản ghi mới
    if not new_entries:
        return
    # Nạp bản hiện có trên đĩa để gộp theo kiểu cộng dồn, không làm mất cache cũ
    merged = _load_audit_cache(cache_file)
    merged.update(new_entries)
    # Đảm bảo thư mục cha tồn tại trước khi tạo tệp tạm
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        # Tạo tệp tạm ngay trong cùng thư mục để os.replace luôn là thao tác nguyên tử trên cùng ổ đĩa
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
            # Đẩy dữ liệu từ buffer Python và hệ điều hành xuống đĩa trước khi đổi tên
            tmp_f.flush()
            os.fsync(tmp_f.fileno())
        # Thay thế nguyên tử tệp cache cũ bằng tệp tạm đã ghi hoàn tất
        os.replace(tmp_path, cache_file)
    except Exception:
        # Dọn tệp tạm mồ côi nếu quá trình ghi hoặc đổi tên gặp lỗi
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _is_reference_model_row(row: dict[str, Any]) -> bool:
    """Nhận diện dòng mô hình tham chiếu AI để loại khỏi xếp hạng ``best_model``.

    Args:
        row: Một dòng trong bảng ``polarity_models`` của ``build_model_comparison``.

    Returns:
        ``True`` nếu đây là dòng tham chiếu LLM (Gemma/Gemini), ngược lại ``False``.
    """
    # Kiểm tra qua tier, model_key chuẩn và hậu tố tên hiển thị tiếng Việt
    return (
        row.get("tier") == "reference"
        or row.get("model_key") in {"gemma4", "gemma4_emo"}
        or "thẩm định ngữ cảnh" in str(row.get("model", "")).lower()
    )


def _row_agreement_pct(row: dict[str, Any]) -> float | None:
    """Đọc tỷ lệ đồng thuận (%) từ một dòng bảng so sánh (hỗ trợ cả tên khóa cũ).

    Args:
        row: Dict dòng mô hình trong bảng so sánh.

    Returns:
        Giá trị phần trăm dạng ``float``, hoặc ``None`` nếu chưa có dữ liệu thẩm định.
    """
    # Ưu tiên tên khóa mới agreement_vs_ai_pct; fallback về tên khóa cũ để tương thích ngược
    val = row.get("agreement_vs_ai_pct")
    if val is None:
        val = row.get("agreement_vs_gemma_pct")
    return float(val) if val is not None else None


def _row_macro_f1(row: dict[str, Any]) -> float | None:
    """Đọc điểm Macro-F1 từ một dòng bảng so sánh (hỗ trợ cả tên khóa cũ).

    Args:
        row: Dict dòng mô hình trong bảng so sánh.

    Returns:
        Điểm Macro-F1 dạng ``float``, hoặc ``None`` nếu chưa có dữ liệu thẩm định.
    """
    # Ưu tiên tên khóa mới macro_f1_vs_ai; fallback về tên khóa cũ khi đọc dữ liệu lịch sử
    val = row.get("macro_f1_vs_ai")
    if val is None:
        val = row.get("macro_f1_vs_gemma")
    return float(val) if val is not None else None


class GemmaAuditor:
    """Điều phối thẩm định Giai đoạn 4 bằng Gemma 4 cục bộ (Ollama) hoặc Gemini API.

    Lớp này quản lý client LLM, kích thước lô theo backend, kiểm tra sẵn sàng,
    gọi suy luận JSON kèm chia đôi lô khi lỗi, và sinh nhận định tổng quan.
    """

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
        """Khởi tạo bộ thẩm định với ``LLMClient`` sẵn có hoặc tạo mới từ tham số cấu hình.

        Args:
            ollama_url: Địa chỉ máy chủ Ollama cục bộ.
            model_name: Tên model cục bộ (nếu bỏ trống sẽ dùng cấu hình mặc định của client).
            batch_size: Số bình luận mỗi lô; nếu ``None`` tự chọn theo provider (20 hoặc 8).
            temperature: Nhiệt độ sinh văn bản (thấp để nhãn ổn định).
            timeout: Giới hạn thời gian chờ mỗi request LLM (giây).
            gemini_model: Tên model Google Gemini khi dùng API đám mây.
            gemini_api_key: API key Gemini truyền trực tiếp (ưu tiên hơn biến môi trường).
            env_path: Đường dẫn tệp ``.env`` để nạp cấu hình API.
            llm_client: Client dùng chung nếu caller đã khởi tạo trước.
        """
        # Tái sử dụng client truyền vào hoặc khởi tạo mới với repeat_penalty=1.05 để giảm lặp lý do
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
        # Đồng bộ URL Ollama thực tế sau khi client đọc cấu hình môi trường
        self.ollama_url = self.llm_client.ollama_url
        # Ép batch_size >= 1 nếu người dùng chỉ định tường minh; None nghĩa là chọn động
        self._explicit_batch_size = max(1, int(batch_size)) if batch_size is not None else None
        self.temperature = float(temperature)
        self.timeout = timeout

    @property
    def active_provider(self) -> str:
        """Trả tên provider LLM đang hoạt động (``google``, ``ollama``, ...)."""
        # Ủy quyền trực tiếp cho llm_client để luôn phản ánh trạng thái fallback mới nhất
        return self.llm_client.active_provider

    @property
    def model_name(self) -> str:
        """Trả mã model LLM thực tế dùng để tạo khóa cache và ghi log."""
        # Lấy tên model đã phân giải từ client (không cache cứng vì có thể đổi sau check_ready)
        return self.llm_client.model_name

    @property
    def display_name(self) -> str:
        """Trả tên hiển thị thân thiện của backend thẩm định cho log và báo cáo."""
        return self.llm_client.display_name

    @property
    def batch_size(self) -> int:
        """Trả kích thước lô bình luận cho mỗi lần gọi LLM.

        Gemini API dùng lô mặc định 20 để giảm số vòng HTTP; Ollama cục bộ dùng
        lô 8 để tránh tràn ngữ cảnh hoặc quá thời gian chờ.
        """
        # Ưu tiên giá trị caller cấu hình tường minh nếu có
        if self._explicit_batch_size is not None:
            return self._explicit_batch_size
        # Mặc định tách theo năng lực thông lượng giữa API đám mây và model cục bộ
        return 20 if self.llm_client.active_provider == "google" else 8

    def check_ready(self, timeout: float = 6.0) -> tuple[bool, str]:
        """Kiểm tra nhanh kết nối tới backend AI Giai đoạn 4 (Ollama cục bộ hoặc Gemini API).

        Args:
            timeout: Thời gian chờ kiểm tra tối đa (giây).

        Returns:
            Cặp ``(san_sang, mo_ta)`` cho biết trạng thái và lý do/fallback nếu có.
        """
        return self.llm_client.check_ready(timeout=timeout)

    def check_ollama_ready(self, timeout: float = 4.0) -> tuple[bool, str]:
        """Bí danh tương thích ngược của ``check_ready`` cho mã gọi cũ.

        Args:
            timeout: Thời gian chờ kiểm tra tối đa (giây).

        Returns:
            Cặp ``(san_sang, mo_ta)`` từ ``check_ready``.
        """
        return self.check_ready(timeout=timeout)

    def _call_ollama_json(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        """Gọi LLM với schema JSON bắt buộc và parse an toàn thành ``dict``.

        Args:
            messages: Danh sách thông điệp theo định dạng ``role`` / ``content``.
            schema: JSON Schema ràng buộc cấu trúc phản hồi.

        Returns:
            Dict JSON đã kiểm tra hợp lệ.

        Raises:
            ValueError: Nếu nội dung LLM trả về không thể trích xuất thành object JSON.
        """
        # Tắt chế độ suy luận dài (think=False) để giảm độ trễ và giữ phản hồi đúng schema
        raw_content = self.llm_client.chat_json_text(
            messages=messages,
            schema=schema,
            think=False,
        )
        # Bóc JSON an toàn (hỗ trợ cả trường hợp có markdown fence hoặc chữ thừa)
        parsed = _extract_json_dict(raw_content)
        if parsed is None:
            raise ValueError(f"{self.display_name} trả về JSON không hợp lệ: {raw_content[:200]}")
        return parsed

    def _audit_chunk(
        self,
        chunk_pairs: list[tuple[int, AnalyzedComment]],
        context_block: str,
    ) -> dict[int, dict[str, Any]]:
        """Thẩm định một lô bình luận; tự chia đôi lô (bisect) khi lỗi hoặc thiếu ``id``.

        Args:
            chunk_pairs: Danh sách ``(comment_index, AnalyzedComment)`` trong lô hiện tại.
            context_block: Khối văn bản mô tả bối cảnh video đã định dạng.

        Returns:
            Dict ánh xạ ``comment_index`` sang kết quả thẩm định đã chuẩn hóa.
        """
        # Gắn mã [id] và nhãn ngôn ngữ cho từng dòng để LLM trả khớp theo id gốc
        comment_lines = [
            f"[{idx}] ({item.language.upper()}) {item.original_text}"
            for idx, item in chunk_pairs
        ]
        # Ghép bối cảnh video và danh sách bình luận thành prompt người dùng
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
            # Gọi LLM theo BATCH_AUDIT_SCHEMA và chuẩn hóa từng dòng phản hồi
            resp_obj = self._call_ollama_json(messages, BATCH_AUDIT_SCHEMA)
            for row in resp_obj.get("items") or []:
                # Bỏ qua phần tử hỏng cấu trúc hoặc thiếu khóa id
                if not isinstance(row, dict) or "id" not in row:
                    continue
                cid = int(row["id"])
                raw_pol = str(row.get("gemma_polarity", "NEU"))
                emo = str(row.get("gemma_emotion", "Other")).strip()
                # Ép nhãn cảm xúc lạ về Other để tránh lệch tập nhãn khi tính metric
                if emo not in EMOTION_LABELS:
                    emo = "Other"
                is_sarcasm = bool(row.get("gemma_is_sarcasm", False))
                # Áp dụng chuẩn hóa cực tính (kèm đảo POS -> NEG khi mỉa mai)
                pol = _normalize_gemma_polarity(raw_pol, is_sarcasm)

                parsed_map[cid] = {
                    "gemma_polarity": pol,
                    "gemma_emotion": emo,
                    "gemma_is_sarcasm": is_sarcasm,
                    "gemma_reason": str(row.get("gemma_reason", "")).strip(),
                }
        except Exception as exc:
            # Nếu lô còn > 1 bình luận: chia đôi gọi lại đệ quy để cô lập câu gây lỗi
            if len(chunk_pairs) > 1:
                mid = len(chunk_pairs) // 2
                parsed_map.update(self._audit_chunk(chunk_pairs[:mid], context_block))
                parsed_map.update(self._audit_chunk(chunk_pairs[mid:], context_block))
                return parsed_map
            # Đã thu nhỏ còn đúng 1 câu vẫn lỗi: ghi cảnh báo và bỏ qua câu đó
            print(f"[Cảnh báo] Lỗi thẩm định {self.display_name} cho comment #{chunk_pairs[0][0]}: {exc}")
            return {}

        # Rà lại các id LLM bỏ sót trong phản hồi JSON hợp lệ
        missing = [pair for pair in chunk_pairs if pair[0] not in parsed_map]
        if missing and len(chunk_pairs) > 1:
            # Nếu mất toàn bộ lô thì chia đôi để tránh lặp vô hạn cùng một request lỗi
            if len(missing) == len(chunk_pairs):
                mid = len(missing) // 2
                parsed_map.update(self._audit_chunk(missing[:mid], context_block))
                parsed_map.update(self._audit_chunk(missing[mid:], context_block))
            else:
                # Chỉ thiếu một phần: gọi bù đúng danh sách các id còn thiếu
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
        """Thẩm định danh sách bình luận bằng LLM có khử trùng lặp, cache đĩa và chạy lô.

        Args:
            analyzed: Chuỗi bình luận đã qua phân tích Giai đoạn 3.
            media_result: Kết quả phân tích video để gắn ngữ cảnh vào prompt.
            audit_limit: Số bình luận tối đa đưa vào kiểm định (``None`` là không giới hạn).
            audit_scope: ``"all"`` kiểm định toàn bộ hoặc ``"uncertain"`` chỉ các câu có
                cờ ``needs_audit=True``.
            show_progress: Hiển thị thanh tiến trình ``tqdm`` nếu ``True``.
            cache_path: Thư mục hoặc đường dẫn tệp JSON cache thẩm định.
            use_cache: Bật/tắt tra cứu và cập nhật cache đĩa.

        Returns:
            Danh sách ``GemmaAuditItem`` cùng độ dài với ``analyzed`` (hoặc rỗng nếu
            đầu vào rỗng, backend chưa sẵn sàng hoặc không có ứng viên kiểm định).
        """
        total = len(analyzed)
        # Không có bình luận đầu vào thì thoát sớm
        if total == 0:
            return []

        # Tự kiểm tra backend một lần nếu client chưa được phân giải trước đó
        if not getattr(self.llm_client, "_resolved", False):
            ok, reason = self.check_ready()
            if not ok:
                print(f"[Cảnh báo Giai đoạn 4] {reason}")
                return []
            if self.llm_client.fallback_used:
                print(f"[Giai đoạn 4 — Auto AI] {reason}")

        # Chuẩn hóa phạm vi thẩm định; giá trị lạ rơi về "all"
        scope_norm = str(audit_scope or "all").strip().lower()
        if scope_norm not in {"all", "uncertain"}:
            scope_norm = "all"

        # Chọn tập chỉ số ứng viên theo phạm vi uncertain hoặc all
        if scope_norm == "uncertain":
            candidate_indices = [
                i for i in range(total) if bool(getattr(analyzed[i], "needs_audit", False))
            ]
            # Nếu không có câu nào gắn cờ nghi ngờ thì không cần gọi LLM
            if not candidate_indices:
                print("[Giai đoạn 4] Không có bình luận nào có cờ needs_audit=True để thẩm định.")
                return []
        else:
            candidate_indices = list(range(total))

        # Khi có audit_limit: ưu tiên câu needs_audit=True trước, sau đó theo lượt likes giảm dần
        if audit_limit is not None and audit_limit < len(candidate_indices):
            ordered = sorted(
                candidate_indices,
                key=lambda i: (bool(getattr(analyzed[i], "needs_audit", False)), getattr(analyzed[i], "likes", 0)),
                reverse=True,
            )
            # Sắp lại theo thứ tự xuất hiện ban đầu để dễ đọc log và ổn định lô gửi đi
            target_indices = sorted(ordered[:audit_limit])
        else:
            target_indices = candidate_indices

        # Định dạng bối cảnh video và băm SHA-256 làm một phần khóa cache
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
                # Bản xuất hiện đầu tiên làm đại diện nhóm và mang khóa băm cache
                rep_by_norm[norm_text] = idx
                rep_groups[idx] = [idx]
                key_raw = f"{norm_text}|{active_model}|{media_context_hash}"
                rep_cache_keys[idx] = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()
            else:
                # Các bản trùng nội dung chỉ cần kế thừa kết quả từ phần tử đại diện
                rep_groups[existing_rep].append(idx)

        # Nạp cache đĩa nếu bật use_cache và có đường dẫn hợp lệ
        resolved_cache_file = _resolve_audit_cache_file(cache_path) if use_cache else None
        disk_cache = _load_audit_cache(resolved_cache_file) if resolved_cache_file is not None else {}

        # Tách các phần tử đại diện đã trúng cache và các phần tử cần gọi LLM thật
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
            # Cắt danh sách miss thành các lô kích thước self.batch_size
            chunks = [
                miss_pairs[start : start + self.batch_size]
                for start in range(0, len(miss_pairs), self.batch_size)
            ]
            # Chỉ bật tối đa 4 luồng song song khi gọi Gemini API và có nhiều hơn 1 lô
            is_gemini_remote = self.llm_client.active_provider in {"google", "gemini"}
            max_workers = 4 if (is_gemini_remote and len(chunks) > 1) else 1

            chunk_outputs: list[dict[int, dict[str, Any]]] = [{} for _ in chunks]
            if max_workers > 1:
                def _run_chunk_with_stagger(
                    chunk_pos: int, chunk_items: list[tuple[int, AnalyzedComment]]
                ) -> dict[int, dict[str, Any]]:
                    """Chạy một lô trên luồng phụ với độ trễ khởi động lệch nhịp nhẹ.

                    Giúp tránh bắn đồng loạt nhiều request vào Gemini API cùng thời điểm.
                    """
                    # Lệch nhịp 0.15s mỗi slot cho các lô đầu tiên để giảm va chạm rate limit
                    if 0 < chunk_pos < max_workers:
                        time.sleep(0.15 * chunk_pos)
                    return self._audit_chunk(chunk_items, context_block)

                # Thực thi song song các lô và gom kết quả đúng theo vị trí gốc chunk_pos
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
                            # Lỗi một lô không làm mất kết quả của các lô đã hoàn thành khác
                            print(f"[Cảnh báo] Lỗi batch #{pos} của {self.display_name}: {exc}")
                            chunk_outputs[pos] = {}
            else:
                # Chạy tuần tự cho Ollama cục bộ (hoặc khi chỉ có 1 lô) để tránh quá tải GPU/VRAM
                seq_iter = (
                    tqdm(chunks, desc=f"{self.display_name} thẩm định thực tế", unit="batch")
                    if show_progress
                    else chunks
                )
                for pos, chunk in enumerate(seq_iter):
                    chunk_outputs[pos] = self._audit_chunk(chunk, context_block)

            # Hợp nhất kết quả mới từ mọi lô và chuẩn bị bản ghi để lưu xuống cache
            for part in chunk_outputs:
                for rep_idx, res in part.items():
                    raw_rep_results[rep_idx] = res
                    c_key = rep_cache_keys.get(rep_idx)
                    if c_key:
                        new_cache_entries[c_key] = res

        # Ghi nguyên tử các bản ghi mới vào audit_cache.json để tránh hỏng tệp khi ngắt giữa chừng
        if resolved_cache_file is not None and new_cache_entries:
            _save_audit_cache_atomic(resolved_cache_file, new_cache_entries)

        # Nhân bản kết quả từ phần tử đại diện sang toàn bộ bình luận trùng trong cùng nhóm
        raw_results: dict[int, dict[str, Any]] = {}
        for rep_idx, group_indices in rep_groups.items():
            res = raw_rep_results.get(rep_idx)
            if res is not None:
                for target_idx in group_indices:
                    raw_results[target_idx] = res

        # Đóng gói mảng đầu ra đầy đủ theo đúng chỉ số gốc của danh sách analyzed
        audits: list[GemmaAuditItem] = []
        for idx, item in enumerate(analyzed):
            res = raw_results.get(idx)
            if res is None:
                # Bình luận nằm ngoài phạm vi chọn hoặc lỗi khi gọi LLM: giữ bản ghi chưa kiểm định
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
                # Đối chiếu nhãn thẩm định với nhãn cực tính và cảm xúc của hệ thống chính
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
        """Sinh nhận định tổng quan về chất lượng các mô hình dựa trên kết quả thẩm định.

        Loại các dòng tham chiếu AI khỏi lựa chọn ``best_model`` và fallback về
        tóm tắt thống kê thuần nếu lời gọi LLM gặp lỗi.

        Args:
            analyzed: Danh sách bình luận đã phân tích Giai đoạn 3.
            audits: Kết quả thẩm định tương ứng từng phần tử với ``analyzed``.
            model_comparison: Danh sách dòng ``polarity_models`` từ ``build_model_comparison``.
            media_result: Bối cảnh video để LLM đối chiếu các ca lệch nhãn.

        Returns:
            Dict chứa ``accuracy_verdict``, ``best_model``, ``strengths``, ``weaknesses``,
            ``summary_vi`` cùng các số liệu ``audited_count``, ``sarcasm_detected_count``
            và ``sarcasm_rate_pct``.
        """
        # Chỉ giữ các cặp đã được thẩm định thành công
        audited_pairs = [(a, g) for a, g in zip(analyzed, audits) if g.gemma_audited]
        # Chưa có bình luận nào được kiểm định: trả bản ghi trạng thái mặc định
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

        # Đếm số câu phát hiện mỉa mai và quy đổi thành tỷ lệ phần trăm
        sarcasm_cnt = sum(1 for _, g in audited_pairs if g.gemma_is_sarcasm)
        sarcasm_rate = round(sarcasm_cnt * 100.0 / len(audited_pairs), 2)

        # Lấy tối đa 12 mẫu lệch cực tính làm bằng chứng lỗi cụ thể cho LLM phân tích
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

        # Loại dòng tham chiếu AI khỏi danh sách ứng viên mô hình tốt nhất
        non_ref_rows = [r for r in model_comparison if not _is_reference_model_row(r)]
        # Xếp hạng mô hình tốt nhất theo agreement trước, dùng Macro-F1 để phá hòa
        best_row = max(
            non_ref_rows,
            key=lambda r: (_row_agreement_pct(r) or 0.0, _row_macro_f1(r) or 0.0),
            default={},
        )
        # Gom các tên mô hình tham chiếu (chữ thường) để chặn LLM chọn nhầm chính nó
        ref_names_lower = {
            str(r.get("model", "")).strip().lower()
            for r in model_comparison
            if _is_reference_model_row(r) and str(r.get("model", "")).strip()
        }
        ref_names_lower.update({"gemma4", "gemma4_emo", self.display_name.strip().lower()})

        # Rút gọn bảng so sánh chỉ giữ các chỉ số cần thiết cho prompt verdict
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

        # Dựng prompt chứa bối cảnh video, thống kê so sánh và mẫu lệch nhãn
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
            # Gọi LLM theo VERDICT_SCHEMA để lấy đánh giá tổng quan có cấu trúc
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
            # Chốt chặn nếu LLM để trống hoặc chọn nhầm mô hình tham chiếu AI làm best_model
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
            # Fallback về nhận định thống kê khi API/Ollama lỗi ở bước tổng hợp cuối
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

        # Đính kèm số liệu đếm thực tế để đảm bảo báo cáo nhất quán với tập audited_pairs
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
    """Xây dựng bảng so sánh các mô hình cực tính và cảm xúc theo kết quả thẩm định.

    Tổng hợp phân bố ``POS/NEU/NEG``, thời gian suy luận và ba chỉ số đối chiếu
    với nhãn LLM (tỷ lệ khớp %, Macro-F1, Cohen's Kappa) cho Classical ML, Lexicon,
    Deep Learning (nếu bật Hybrid) và Ensemble.

    Args:
        analyzed: Danh sách bình luận đã qua Giai đoạn 3.
        audits: Kết quả thẩm định từ ``GemmaAuditor.audit_comments`` (có thể ``None``).
        timings: Dict ghi nhận thời gian chạy của từng bước/mô hình (giây).
        full_models: ``True`` để xuất toàn bộ mô hình; ``False`` chỉ xuất nhóm cốt lõi.
        ai_auditor_label: Tên hiển thị cho dòng tham chiếu AI trong bảng kết quả.

    Returns:
        Dict gồm hai danh sách ``polarity_models`` và ``emotion_models``.
    """
    total = len(analyzed)
    timings = timings or {}
    # Trả hai bảng rỗng khi không có bình luận đầu vào
    if total == 0:
        return {"polarity_models": [], "emotion_models": []}

    # Phát hiện tự động xem phiên chạy có mô hình Deep Learning, Classical ML và ML Emotion không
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

    # Xác định ngôn ngữ có mặt trong dữ liệu để đặt tên và cộng dồn thời gian mô hình DL phù hợp
    has_vi = any(a.language == "vi" for a in analyzed)
    has_en = any(a.language == "en" for a in analyzed)
    if has_vi and has_en:
        # Dữ liệu song ngữ: cộng thời gian suy luận của nhánh VI và nhánh EN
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
        # Tập thuần tiếng Anh: chỉ lấy nhánh RoBERTa/DistilRoBERTa
        dl_pol_name = "Twitter-RoBERTa Sentiment (EN)"
        dl_emo_name = "DistilRoBERTa Emotion (EN)"
        dl_pol_time = timings.get("en_roberta_sentiment_sec")
        dl_emo_time = timings.get("en_roberta_emotion_sec")
    else:
        # Tập thuần tiếng Việt: dùng cặp PhoBERT sentiment và PhoBERT emotion
        dl_pol_name = "PhoBERT + underthesea (wonrax)"
        dl_emo_name = "PhoBERT Emotion (visolex/UIT-VSMEC)"
        dl_pol_time = timings.get("phobert_sentiment_sec")
        dl_emo_time = timings.get("phobert_emotion_sec")

    # Trích xuất chỉ số và nhãn tham chiếu từ các bình luận đã được LLM thẩm định
    has_audit = bool(audits and any(g.gemma_audited for g in audits))
    audited_indices = [i for i, g in enumerate(audits) if g.gemma_audited] if audits else []
    gemma_pol_truth = [audits[i].gemma_polarity for i in audited_indices] if has_audit and audits else []
    gemma_emo_truth = [audits[i].gemma_emotion for i in audited_indices] if has_audit and audits else []

    # Lấy thời gian tổng và bảng thời gian chi tiết từng mô hình Classical ML
    ml_pol_time = timings.get("classical_ml_polarity_sec")
    ml_emo_time = timings.get("classical_ml_emotion_sec")
    ml_pol_timings = timings.get("ml_model_timings_sec") or {}
    ml_emo_timings = timings.get("ml_emo_model_timings_sec") or {}

    def _ml_t(timing_map: dict[str, Any], key: str, fallback: Any) -> Any:
        """Lấy thời gian chạy (làm tròn 4 chữ số thập phân) của một mô hình ML cụ thể."""
        val = timing_map.get(key)
        # Trả giá trị đã làm tròn nếu có đo riêng, ngược lại fallback về tổng thời gian nhóm ML
        if val is not None:
            return round(float(val), 4)
        return fallback

    # Ánh xạ khóa mô hình cực tính Classical ML sang tên thuộc tính trên AnalyzedComment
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
    # Đọc danh sách khóa cốt lõi từ module classical_ml (kèm tuple dự phòng nếu thiếu)
    core_pol_keys = tuple(
        getattr(_classical_ml_mod, "CORE_POLARITY_MODEL_KEYS", _FALLBACK_CORE_POLARITY_MODEL_KEYS)
    )
    selected_pol_keys = full_pol_keys if full_models else core_pol_keys

    polarity_rows: list[dict[str, Any]] = []
    if has_ml or has_dl:
        # Cấu trúc tuple: (model_key, tier, display_name, family, attr, t_sec)
        polarity_specs: list[tuple[str, str, str, str, str, Any]] = []
        # Nạp danh sách các mô hình Classical ML theo bộ khóa đã chọn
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
        # Bổ sung bộ luật/từ điển song ngữ làm baseline rule-based
        polarity_specs.append(
            ("lexicon", "base", "Bilingual Lexicon + Rules", "Rule-based NLP", "pred_lexicon", timings.get("lexicon_rules_sec"))
        )
        # Bổ sung các mô hình Deep Learning theo ngôn ngữ và dòng hệ thống chính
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

        # Tính thống kê phân bố và metric đối chiếu cho từng dòng mô hình cực tính
        for model_key, tier, display_name, family, attr, t_sec in polarity_specs:
            # Với các mô hình theo từng ngôn ngữ, chỉ đánh giá trên đúng tập bình luận có dự đoán của ngôn ngữ đó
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
                # Chế độ gọn chỉ tính trên các mẫu có dự đoán; full_models giữ toàn tập để hiện đủ cột
                eval_indices = [i for i, p in enumerate(preds_all) if p] if not full_models else list(range(total))
                if not eval_indices and full_models:
                    eval_indices = list(range(total))

            # Bỏ qua mô hình không có bất kỳ dự đoán hợp lệ nào
            if not eval_indices:
                continue

            # Đếm số lượng POS/NEU/NEG trên tập con eval_indices
            sub_total = len(eval_indices) or 1
            pos_cnt = sum(1 for i in eval_indices if preds_all[i] == "POS")
            neu_cnt = sum(1 for i in eval_indices if preds_all[i] == "NEU")
            neg_cnt = sum(1 for i in eval_indices if preds_all[i] == "NEG")

            agreement_pct: float | None = None
            macro_f1: float | None = None
            kappa: float | None = None

            # Tính metric so khớp chỉ trên phần giao giữa tập eval_indices và tập đã thẩm định
            if has_audit and audited_indices and audits:
                eval_set = set(eval_indices)
                aud_eval = [i for i in audited_indices if i in eval_set]
                if aud_eval:
                    y_true_sub = [audits[i].gemma_polarity for i in aud_eval]
                    y_pred_sub = [preds_all[i] for i in aud_eval]
                    # Tỷ lệ đồng thuận (%) = số câu trùng nhãn / tổng câu giao * 100
                    matches = sum(1 for yt, yp in zip(y_true_sub, y_pred_sub) if yt == yp)
                    agreement_pct = round(matches * 100.0 / len(aud_eval), 2)
                    # Macro-F1 trung bình đều 3 lớp POS/NEG/NEU (zero_division=0 tránh lỗi lớp vắng mặt)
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
                    # Cohen's Kappa đo mức đồng thuận đã hiệu chỉnh yếu tố trùng ngẫu nhiên
                    try:
                        kappa_val = cohen_kappa_score(
                            y_true_sub, y_pred_sub, labels=["POS", "NEG", "NEU"]
                        )
                        # Khi cả hai bên chỉ có duy nhất 1 nhãn giống nhau, sklearn trả NaN -> quy về 0.0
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

    # Thêm dòng tham chiếu AI (tự khớp 100%, F1=1.0, Kappa=1.0) khi có dữ liệu thẩm định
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

    # Ánh xạ khóa mô hình cảm xúc Classical ML sang thuộc tính trên AnalyzedComment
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
        # Nạp các mô hình cảm xúc Classical ML khi dữ liệu có emotion_ml_label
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
        # Bổ sung dòng hệ thống cảm xúc chính (Deep Learning hoặc ML Emotion Ensemble)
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
        # Tính agreement, Macro-F1 và Cohen's Kappa trên 7 nhãn cảm xúc
        for model_key, tier, display_name, family, attr, t_sec in emotion_specs:
            preds = [getattr(a, attr) for a in analyzed]
            if not any(preds):
                continue
            agreement_pct = None
            macro_f1 = None
            kappa = None
            if has_audit and audited_indices:
                sub_preds = [preds[i] for i in audited_indices]
                # Tỷ lệ khớp chính xác nhãn cảm xúc trên tập thẩm định
                matches = sum(1 for yt, yp in zip(gemma_emo_truth, sub_preds) if yt == yp)
                agreement_pct = round(matches * 100.0 / len(audited_indices), 2)
                # Macro-F1 trên toàn bộ danh sách nhãn EMOTION_LABELS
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
                # Cohen's Kappa có bảo vệ NaN tương tự nhánh cực tính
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
        # Không có đầu ra ML/DL nhưng vẫn có thẩm định AI: giữ dòng tham chiếu duy nhất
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

    # Trả về hai bảng song song cho báo cáo và bước sinh verdict
    return {
        "polarity_models": polarity_rows,
        "emotion_models": emotion_rows,
    }
