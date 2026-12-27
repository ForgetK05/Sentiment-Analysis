"""Phân tích ngữ cảnh đa phương tiện ở Giai đoạn 1 (video/slideshow TikTok).

Luồng xử lý chính:
- Phân nhánh đầu vào Video so với Photo Mode (slideshow) qua `_resolve_media_input`.
- Với Video: trích xuất khung hình có đóng dấu mốc thời gian bằng OpenCV (`cv2`),
  tự tính ngân sách khung hình (`max_frames="auto"`) theo thời lượng và mật độ lời thoại;
  chạy song song tách âm thanh 16kHz mono bằng PyAV (`av`) và nhận dạng giọng nói bằng
  `faster-whisper` kèm mốc thời gian `[MM:SS-MM:SS]`.
- Với Photo Mode dài (> `slideshow_two_pass_threshold`): chạy 2 lượt (Pass 1 đọc OCR
  và mô tả ngắn theo lô 4 ảnh; Pass 2 tổng hợp toàn bài từ ghi chú và ảnh đại diện).
- Xuất kết quả Evidence-First gồm 11 trường có cấu trúc (`MediaAnalysisResult` ->
  `media_context.json`) thông qua `LLMClient` (Ollama Local hoặc Google Gemini API).
"""

from __future__ import annotations

# Thư viện chuẩn: xử lý đường dẫn, mã hóa ảnh base64, đa luồng video/audio và dọn RAM.
import base64
import concurrent.futures
import gc
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

# Thư viện xử lý ảnh/video và gọi HTTP (requests giữ tương thích ngược của module).
import cv2
import numpy as np
import requests

# Client LLM thống nhất cho cả Local Ollama và Google Gemini API.
from src.models.llm_client import (
    DEFAULT_OLLAMA_URL,
    LLMClient,
)

# Hằng số nhận diện định dạng media và ngưỡng lấy mẫu khung hình mặc định.
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
DEFAULT_SLIDESHOW_TWO_PASS_THRESHOLD = 8
DEFAULT_LOCAL_MAX_VIDEO_FRAMES = 16
DEFAULT_GOOGLE_MAX_VIDEO_FRAMES = 24
DEFAULT_LOCAL_HIGH_FRAME_SIZE = 448
SILENT_TRANSCRIPT_CHAR_THRESHOLD = 30


def _natural_sort_key(path: Path) -> list[int | str]:
    """Tạo khóa sắp xếp tự nhiên cho tên tệp ảnh/video (1.jpg, 2.jpg, ..., 10.jpg).

    Args:
        path: Đường dẫn tệp cần tạo khóa sắp xếp.

    Returns:
        Danh sách token gồm số nguyên và chuỗi thường xen kẽ để sort theo thứ tự số học.
    """
    # Tách phần chữ số khỏi chữ cái, chuyển số sang int để tránh '10.jpg' đứng trước '2.jpg'.
    return [
        int(tok) if tok.isdigit() else tok.lower()
        for tok in re.split(r"(\d+)", path.name)
    ]


def _clean_whisper_prompt(caption: str) -> str | None:
    """Làm sạch caption bài đăng trước khi truyền làm `initial_prompt` mồi Whisper.

    Loại bỏ URL, hashtag, mention và ký tự đặc biệt để giảm ảo giác tên riêng/nhiễu.

    Args:
        caption: Chuỗi caption gốc của bài đăng TikTok.

    Returns:
        Chuỗi ngắn gọn tối đa 200 ký tự, hoặc `None` nếu sau khi lọc không còn nội dung.
    """
    # Bỏ qua sớm nếu caption rỗng hoặc chỉ chứa khoảng trắng.
    if not caption or not caption.strip():
        return None
    # Loại bỏ lần lượt đường dẫn web, #hashtag/@mention và emoji/ký tự ngoài dấu câu cơ bản.
    text = re.sub(r"https?://\S+|www\.\S+", " ", caption)
    text = re.sub(r"[#@]\S+", " ", text)
    text = re.sub(r"[^\w\s,.;:!?\'\"()\-/]", " ", text)
    # Gộp nhiều khoảng trắng liên tiếp và cắt giới hạn 200 ký tự để tránh quá dài cho prompt Whisper.
    text = re.sub(r"\s+", " ", text).strip()
    return text[:200] if text else None


# JSON Schema ép đầu ra 11 trường Evidence-First cho media_context.json:
# - Nhóm bằng chứng thô (1-3): chu_tren_man_hinh, dien_bien_hinh_anh, chi_tiet_va_luan_diem.
# - Nhóm tổng hợp nội dung (4-8): tom_tat_ngan, chu_de_chinh, muc_dich_chinh, quan_diem_noi_dung, doi_tuong_chinh.
# - Nhóm phục vụ phân tích comment (9-11): sac_thai_noi_dung (5 nhãn cố định), tu_khoa, luu_y_danh_gia_comment.
MEDIA_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "chu_tren_man_hinh": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Trích nguyên văn theo trình tự các chữ, tiêu đề, phụ đề, giá tiền, "
                "tên sản phẩm/quán/nhân vật, số liệu xuất hiện trên các khung hình hoặc ảnh."
            ),
        },
        "dien_bien_hinh_anh": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Mô tả cụ thể những gì xảy ra theo trình tự thời gian (từ F1 đến ảnh cuối): "
                "ai xuất hiện, làm hành động gì, bối cảnh/đồ vật gì, biểu cảm, cảnh so sánh hoặc cú twist."
            ),
        },
        "chi_tiet_va_luan_diem": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Các sự kiện, lập luận, lời khen/chê, con số, vấn đề cụ thể hoặc câu thoại đắt giá "
                "tổng hợp từ cả chữ trên ảnh, hình ảnh và lời thoại."
            ),
        },
        "tom_tat_ngan": {
            "type": "string",
            "description": (
                "Bản tóm tắt NỘI DUNG CỐT LÕI (3-5 câu) nêu thẳng video đang nói về chuyện gì cụ thể: "
                "[Ai/Cái gì] + [Sự việc/Vấn đề/Luận điểm cụ thể] + [Chi tiết/Số liệu/Bằng chứng chính] + "
                "[Kết quả/Cú twist/Thông điệp cuối]. TUYỆT ĐỐI KHÔNG viết chung chung."
            ),
        },
        "chu_de_chinh": {
            "type": "string",
            "description": "Chủ đề cụ thể của video/bài đăng (nêu rõ lĩnh vực và đối tượng).",
        },
        "muc_dich_chinh": {
            "type": "string",
            "description": (
                "Mục đích chính: Giải trí/Hài hước, Bóc phốt/Chỉ trích/Drama, "
                "Đánh giá/Review sản phẩm, Chia sẻ thông tin/Tin tức, Tâm sự/Cảm xúc cá nhân, "
                "Bán hàng/Quảng cáo, hoặc Tranh luận quan điểm."
            ),
        },
        "quan_diem_noi_dung": {
            "type": "string",
            "description": "Quan điểm, thái độ hoặc kết luận cụ thể mà tác giả muốn truyền tải.",
        },
        "doi_tuong_chinh": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Tên cụ thể nhân vật, thương hiệu, sản phẩm, địa điểm hoặc sự kiện trung tâm.",
        },
        "sac_thai_noi_dung": {
            "type": "string",
            "enum": [
                "Tích cực",
                "Tiêu cực",
                "Châm biếm / Mỉa mai",
                "Tranh cãi",
                "Trung lập",
            ],
            "description": (
                "Sắc thái chủ đạo của bài đăng: CHỈ chọn 'Châm biếm / Mỉa mai' khi tác giả cố ý nói ngược/cà khịa; "
                "video chia sẻ tích cực/đời thường chọn 'Tích cực'; video phân tích/nêu quan điểm dễ gây tranh luận chọn 'Tranh cãi' hoặc 'Trung lập'; "
                "video bóc phốt/chỉ trích chọn 'Tiêu cực'."
            ),
        },
        "tu_khoa": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "4-8 từ khóa trọng tâm (gồm cả tên riêng, tiếng lóng, viết tắt; "
                "nếu video/caption dùng tiếng Anh thì bổ sung thêm từ khóa tiếng Anh gốc quan trọng)."
            ),
        },
        "luu_y_danh_gia_comment": {
            "type": "string",
            "description": (
                "Chỉ rõ chi tiết nào trong video sẽ khiến người xem khen, chê, tranh cãi hay cà khịa "
                "để phân biệt comment đang đồng tình với tác giả hay công kích tác giả."
            ),
        },
    },
    "required": [
        "chu_tren_man_hinh",
        "dien_bien_hinh_anh",
        "chi_tiet_va_luan_diem",
        "tom_tat_ngan",
        "chu_de_chinh",
        "muc_dich_chinh",
        "quan_diem_noi_dung",
        "doi_tuong_chinh",
        "sac_thai_noi_dung",
        "tu_khoa",
        "luu_y_danh_gia_comment",
    ],
}

# JSON Schema rút gọn dùng cho Pass 1 khi đọc slideshow dài theo từng lô ảnh:
# chỉ trích xuất chữ OCR và mô tả thị giác ngắn để giảm tải ngữ cảnh trước Pass 2.
SLIDE_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "ocr_texts": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Toàn bộ chữ, tiêu đề, giá tiền, số liệu, tên riêng đọc được trên các ảnh trong lô này.",
        },
        "visual_notes": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Mô tả ngắn gọn từng ảnh theo đúng nhãn Anh i/N: nhân vật, hành động, chi tiết chính.",
        },
    },
    "required": ["ocr_texts", "visual_notes"],
}

# System prompt cố định ràng buộc quy trình Evidence-First và cấu trúc tóm tắt 4 phần:
# (1) đối chiếu chữ trên màn hình/caption với lời thoại Whisper để giảm sai tên riêng;
# (2) cấm mở đầu chung chung trong tom_tat_ngan;
# (3) phân biệt mục tiêu khen/chê trong comment và giới hạn chặt nhãn "Châm biếm / Mỉa mai".
_SYSTEM_PROMPT = (
    "Bạn là chuyên gia phân tích chi tiết nội dung video/hình ảnh TikTok phục vụ hệ thống Social Listening song ngữ Việt – Anh.\n"
    "QUY TẮC BẮT BUỘC:\n"
    "1. TRÍCH XUẤT BẰNG CHỨNG TRƯỚC KHI KẾT LUẬN:\n"
    "   - Đọc thật kỹ mọi dòng chữ trên từng ảnh/frame (`chu_tren_man_hinh`), không bỏ sót tiêu đề, phụ đề, mức giá, tên sản phẩm/nhân vật, đoạn chat hay chữ nhỏ ở góc.\n"
    "   - Ghi lại diễn biến theo đúng thứ tự các khung hình F1 -> F cuối hoặc Anh 1 -> Anh cuối (`dien_bien_hinh_anh`), đối chiếu mốc thời gian trên ảnh với mốc thời gian trong lời thoại Whisper.\n"
    "   - Whisper có thể nghe nhầm tên riêng hoặc bị nhiễu do nhạc nền: luôn lấy CHỮ TRÊN MÀN HÌNH và CAPTION làm nguồn đối chiếu chính.\n"
    "   - Không tự bịa thông tin không xuất hiện trong ảnh, lời thoại hoặc caption. Nếu chữ mờ không đọc được, bỏ qua hoặc ghi \"không nhìn rõ\".\n"
    "2. CÁCH VIẾT `tom_tat_ngan` (QUAN TRỌNG NHẤT — TÓM TẮT ĐÚNG NỘI DUNG CHÍNH):\n"
    "   - CẤM TUYỆT ĐỐI các câu mở đầu chung chung, sáo rỗng như: \"Video nói về...\", \"Nội dung xoay quanh...\", \"Người đăng chia sẻ trải nghiệm về...\", \"Video bàn luận về một vấn đề...\".\n"
    "   - BẮT BUỘC đi thẳng vào sự việc cụ thể theo 4 phần:\n"
    "     (1) Ai / Sản phẩm / Sự kiện cụ thể nào ->\n"
    "     (2) Chuyện gì đang xảy ra hoặc tác giả nêu luận điểm/vấn đề cụ thể gì ->\n"
    "     (3) Các chi tiết, con số, hành động, bằng chứng nổi bật trong video ->\n"
    "     (4) Kết quả, cú twist cuối video hoặc thông điệp/kết luận của tác giả.\n"
    "   - Người đọc chỉ cần đọc `tom_tat_ngan` là nắm trọn nội dung chính mà không cần mở xem lại video.\n"
    "3. PHỤC VỤ HIỂU BÌNH LUẬN & CHỌN ĐÚNG `sac_thai_noi_dung`:\n"
    "   - Trong `luu_y_danh_gia_comment`, chỉ rõ: nếu người xem chê/chửi thì họ đang chê nhân vật/sản phẩm trong video (tức đồng tình với tác giả) hay đang chê chính tác giả; nêu rõ các chi tiết dễ gây tranh cãi hoặc meme/câu đùa ở cuối video.\n"
    "   - Về `sac_thai_noi_dung`: CHỈ chọn \"Châm biếm / Mỉa mai\" khi tác giả thực sự nói ngược/cà khịa có chủ ý. Video chia sẻ tích cực/đời thường chọn \"Tích cực\"; video phân tích/bàn luận quan điểm dễ gây tranh luận chọn \"Tranh cãi\" hoặc \"Trung lập\"; video bóc phốt/chỉ trích chọn \"Tiêu cực\".\n"
    "   - Viết tiếng Việt tự nhiên, rõ ràng, giữ nguyên tên riêng và thuật ngữ/từ lóng tiếng Anh gốc.\n"
    "CHỈ trả về duy nhất một đối tượng JSON hợp lệ khớp đúng schema, không thêm lời dẫn hay markdown."
)


@dataclass
class MediaAnalysisResult:
    """Lưu trữ kết quả phân tích đa phương tiện (video/slideshow) của Giai đoạn 1.

    Gồm metadata đầu vào (`media_type`, `source_paths`, `num_frames_used`, `has_audio`,
    `caption`, `transcript`) và 11 trường nội dung Evidence-First từ LLM.
    """

    # Nhóm metadata nguồn và dữ liệu thô trích xuất trước khi gọi LLM.
    media_type: str
    source_paths: list[str]
    num_frames_used: int
    has_audio: bool
    caption: str
    transcript: str
    # Nhóm trường tổng hợp nội dung và định hướng đọc bình luận.
    chu_de_chinh: str
    muc_dich_chinh: str
    quan_diem_noi_dung: str
    doi_tuong_chinh: list[str] = field(default_factory=list)
    sac_thai_noi_dung: str = "Trung lập"
    tom_tat_ngan: str = ""
    tu_khoa: list[str] = field(default_factory=list)
    luu_y_danh_gia_comment: str = ""
    # Nhóm trường bằng chứng thô trích xuất trước khi suy luận kết luận.
    chu_tren_man_hinh: list[str] = field(default_factory=list)
    dien_bien_hinh_anh: list[str] = field(default_factory=list)
    chi_tiet_va_luan_diem: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển dataclass thành dictionary thuần để tuần tự hóa JSON.

        Returns:
            Dict chứa toàn bộ metadata và 11 trường kết quả phân tích.
        """
        # Dùng dataclasses.asdict để sao chép nông/sâu toàn bộ trường sang kiểu Python gốc.
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MediaAnalysisResult":
        """Khôi phục `MediaAnalysisResult` từ dict JSON (lọc key lạ và gán mặc định an toàn).

        Args:
            data: Đối tượng dict đọc từ tệp `media_context.json` hoặc payload API.

        Returns:
            Thực thể `MediaAnalysisResult` đã chuẩn hóa kiểu dữ liệu và nhãn sắc thái.

        Raises:
            ValueError: Nếu `data` không phải là dict.
        """
        # Chặn sớm dữ liệu sai kiểu trước khi truy cập các khóa JSON.
        if not isinstance(data, dict):
            raise ValueError("Dữ liệu media_context phải là dict JSON hợp lệ.")

        def _as_list(val: Any) -> list[str]:
            """Chuẩn hóa trường dạng list/chuỗi phẩy về `list[str]` đã cắt khoảng trắng.

            Args:
                val: Giá trị thô của một trường danh sách trong dict JSON.

            Returns:
                Danh sách chuỗi không rỗng.
            """
            # Ủy quyền cho helper dùng chung của MediaAnalyzer để đồng nhất quy tắc ép kiểu.
            return MediaAnalyzer._coerce_str_list(val)

        # Chỉ chấp nhận 5 nhãn sắc thái khớp enum trong MEDIA_RESPONSE_SCHEMA.
        valid_tones = {
            "Tích cực",
            "Tiêu cực",
            "Châm biếm / Mỉa mai",
            "Tranh cãi",
            "Trung lập",
        }
        # Chuẩn hóa nhãn sắc thái; fallback về 'Trung lập' nếu giá trị nằm ngoài enum.
        tone = str(data.get("sac_thai_noi_dung") or "Trung lập").strip()
        if tone not in valid_tones:
            tone = "Trung lập"

        # Ép kiểu số khung hình an toàn, tránh văng lỗi khi tệp JSON cũ thiếu hoặc chứa chuỗi lỗi.
        try:
            num_frames = int(data.get("num_frames_used", 0) or 0)
        except (TypeError, ValueError):
            num_frames = 0

        # Xây dựng thực thể với giá trị mặc định rõ ràng cho từng trường thiếu.
        return cls(
            media_type=str(data.get("media_type") or "video").strip(),
            source_paths=_as_list(data.get("source_paths")),
            num_frames_used=num_frames,
            has_audio=bool(data.get("has_audio", False)),
            caption=str(data.get("caption") or "").strip(),
            transcript=str(data.get("transcript") or "").strip(),
            chu_de_chinh=str(data.get("chu_de_chinh") or "Chưa xác định").strip(),
            muc_dich_chinh=str(data.get("muc_dich_chinh") or "Chưa xác định").strip(),
            quan_diem_noi_dung=str(data.get("quan_diem_noi_dung") or "Chưa xác định").strip(),
            doi_tuong_chinh=_as_list(data.get("doi_tuong_chinh")),
            sac_thai_noi_dung=tone,
            tom_tat_ngan=str(data.get("tom_tat_ngan") or "").strip(),
            tu_khoa=_as_list(data.get("tu_khoa")),
            luu_y_danh_gia_comment=str(data.get("luu_y_danh_gia_comment") or "").strip(),
            chu_tren_man_hinh=_as_list(data.get("chu_tren_man_hinh")),
            dien_bien_hinh_anh=_as_list(data.get("dien_bien_hinh_anh")),
            chi_tiet_va_luan_diem=_as_list(data.get("chi_tiet_va_luan_diem")),
        )

    def save_json(self, path: str | Path) -> Path:
        """Ghi `MediaAnalysisResult` ra tệp JSON mã hóa UTF-8.

        Args:
            path: Đường dẫn tệp đích (ví dụ `media_context.json`).

        Returns:
            Đối tượng `Path` trỏ tới tệp vừa ghi.
        """
        # Đảm bảo thư mục cha tồn tại trước khi ghi tệp.
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Giữ nguyên ký tự tiếng Việt (`ensure_ascii=False`) và thụt lề dễ kiểm tra thủ công.
        out_path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def load_json(cls, path: str | Path) -> "MediaAnalysisResult":
        """Đọc và khôi phục `MediaAnalysisResult` từ tệp JSON đã lưu.

        Args:
            path: Đường dẫn tới tệp JSON UTF-8.

        Returns:
            Thực thể `MediaAnalysisResult` đã được kiểm tra kiểu dữ liệu.
        """
        # Đọc nguyên văn UTF-8, parse JSON rồi đi qua `from_dict` để chuẩn hóa các trường.
        in_path = Path(path)
        payload = json.loads(in_path.read_text(encoding="utf-8"))
        return cls.from_dict(payload)


class MediaAnalyzer:
    """Bộ phân tích Giai đoạn 1: trích xuất khung hình/âm thanh và gọi LLM đa phương thức.

    Tự động chọn chế độ xử lý Video hoặc Photo Mode (slideshow 1 lượt / 2 lượt)
    và chuyển tiếp suy luận JSON qua `LLMClient` (Ollama Local hoặc Gemini API).
    """

    def __init__(
        self,
        ollama_url: str = DEFAULT_OLLAMA_URL,
        model_name: str | None = None,
        whisper_model: str = "small",
        whisper_device: str = "auto",
        whisper_compute_type: str | None = None,
        whisper_beam_size: int = 2,
        max_frames: int | str | None = "auto",  # "auto" (8-16 Local / 8-24 Gemini theo thời lượng & lời thoại) hoặc số nguyên cố định
        image_size: int = 768,
        video_frame_size: int = 512,
        video_jpeg_quality: int = 80,
        temperature: float = 0.1,
        num_ctx: int = 16384,
        repeat_penalty: float = 1.1,
        enable_two_pass_slideshow: bool = True,
        slideshow_two_pass_threshold: int = DEFAULT_SLIDESHOW_TWO_PASS_THRESHOLD,
        two_pass_batch_size: int = 4,
        timeout: int = 180,
        gemini_model: str | None = None,
        gemini_api_key: str | None = None,
        env_path: str | Path | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        """Khởi tạo cấu hình trích xuất media, Whisper ASR và client LLM.

        Args:
            ollama_url: Địa chỉ Ollama server local.
            model_name: Tên model vision local (mặc định theo `LLMClient`).
            whisper_model: Tên/kích thước checkpoint `faster-whisper`.
            whisper_device: Thiết bị chạy Whisper (`auto`, `cuda`, `cpu`).
            whisper_compute_type: Kiểu số học của Whisper (ví dụ `int8`, `float16`).
            whisper_beam_size: Độ rộng beam search khi giải mã lời thoại.
            max_frames: `"auto"`/`None` để tự tính theo thời lượng hoặc số nguyên cố định.
            image_size: Cạnh dài tối đa (px) cho ảnh Photo Mode.
            video_frame_size: Cạnh dài tối đa (px) cho khung hình video.
            video_jpeg_quality: Chất lượng nén JPEG (50-95) cho frame video gửi LLM.
            temperature: Nhiệt độ sinh văn bản của LLM.
            num_ctx: Cửa sổ ngữ cảnh (token) cho model local.
            repeat_penalty: Hệ số phạt lặp từ khi sinh JSON.
            enable_two_pass_slideshow: Bật chế độ đọc 2 lượt cho slideshow dài.
            slideshow_two_pass_threshold: Số ảnh ngưỡng để chuyển sang chế độ 2 lượt.
            two_pass_batch_size: Số ảnh đọc trong mỗi lô Pass 1.
            timeout: Thời gian chờ HTTP (giây) cho lời gọi LLM.
            gemini_model: Tên model Google Gemini khi dùng provider đám mây.
            gemini_api_key: Khóa API Gemini (nếu không lấy từ `.env`).
            env_path: Đường dẫn tệp `.env` tùy chỉnh.
            llm_client: Thực thể `LLMClient` có sẵn để tái sử dụng kết nối/cấu hình.
        """
        # Tái sử dụng client truyền vào hoặc khởi tạo mới bao cả cấu hình Local lẫn Gemini.
        self.llm_client = llm_client or LLMClient(
            ollama_url=ollama_url,
            model_name=model_name,
            gemini_model=gemini_model,
            gemini_api_key=gemini_api_key,
            temperature=temperature,
            num_ctx=num_ctx,
            repeat_penalty=repeat_penalty,
            timeout=timeout,
            env_path=env_path,
        )
        self.ollama_url = self.llm_client.ollama_url
        # Chuẩn hóa tham số Faster-Whisper để tránh sai lệch hoa/thường và beam_size <= 0.
        self.whisper_model = whisper_model
        self.whisper_device = str(whisper_device or "auto").strip().lower()
        self.whisper_compute_type = (
            str(whisper_compute_type).strip().lower() if whisper_compute_type else None
        )
        self.whisper_beam_size = max(1, int(whisper_beam_size))
        # Phân tách chế độ ngân sách khung hình: auto (`None`) hoặc số khung hình cố định.
        self.max_frames: int | None = self._normalize_max_frames(max_frames)
        self.max_frames_mode: str = "auto" if self.max_frames is None else "fixed"
        # Kẹp giới hạn kích thước ảnh và chất lượng JPEG trong khoảng an toàn.
        self.image_size = max(128, int(image_size))
        self.video_frame_size = max(128, int(video_frame_size))
        self.video_jpeg_quality = min(95, max(50, int(video_jpeg_quality)))
        # Lưu cấu hình suy luận LLM và ngưỡng slideshow 2 lượt.
        self.temperature = float(temperature)
        self.num_ctx = max(2048, int(num_ctx))
        self.repeat_penalty = float(repeat_penalty)
        self.enable_two_pass_slideshow = bool(enable_two_pass_slideshow)
        self.slideshow_two_pass_threshold = max(1, int(slideshow_two_pass_threshold))
        self.two_pass_batch_size = max(1, int(two_pass_batch_size))
        self.timeout = timeout
        # Khởi tạo lười (lazy-load) Whisper để không tốn RAM/VRAM khi chỉ phân tích ảnh.
        self._whisper: Any = None
        self._whisper_active_device: tuple[str, str] | None = None

    @staticmethod
    def _normalize_max_frames(max_frames: int | str | None) -> int | None:
        """Chuẩn hóa tham số `max_frames` về `None` (chế độ auto) hoặc số nguyên dương.

        Args:
            max_frames: Giá trị cấu hình thô (`None`, `"auto"`, chuỗi số hoặc số nguyên).

        Returns:
            `None` nếu dùng chế độ tự động, hoặc số khung hình cố định >= 1.

        Raises:
            ValueError: Nếu truyền `bool`, chuỗi không phải số nguyên hoặc giá trị < 1.
        """
        # `None` tương đương chế độ auto.
        if max_frames is None:
            return None
        # Chặn `bool` vì trong Python `bool` là lớp con của `int`.
        if isinstance(max_frames, bool):
            raise ValueError("max_frames phải là 'auto', None hoặc số nguyên dương.")
        # Xử lý đầu vào dạng chuỗi: chấp nhận rỗng/"auto" hoặc số nguyên dương dạng text.
        if isinstance(max_frames, str):
            cleaned = max_frames.strip().lower()
            if cleaned in {"", "auto"}:
                return None
            try:
                parsed = int(cleaned)
            except ValueError as exc:
                raise ValueError(f"Giá trị max_frames không hợp lệ: {max_frames!r}") from exc
            if parsed < 1:
                raise ValueError(f"max_frames phải >= 1, nhận được: {parsed}")
            return parsed
        # Trường hợp còn lại: ép sang số nguyên và kiểm tra miền dương.
        try:
            parsed = int(max_frames)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Giá trị max_frames không hợp lệ: {max_frames!r}") from exc
        if parsed < 1:
            raise ValueError(f"max_frames phải >= 1, nhận được: {parsed}")
        return parsed

    def _resolve_video_sampling_plan(
        self,
        duration_sec: float,
        *,
        no_speech: bool = False,
        frame_budget_override: int | None = None,
    ) -> tuple[int, int]:
        """Tính số khung hình mục tiêu và cạnh dài tối đa cho video.

        Ngân sách phụ thuộc vào thời lượng video, việc có/không có lời thoại và backend
        (Local giới hạn 16 khung hình để giữ VRAM, Gemini cho phép tới 24 khung hình).

        Args:
            duration_sec: Thời lượng video tính bằng giây (<= 0 nếu thiếu metadata).
            no_speech: `True` khi video không có tiếng hoặc transcript quá ngắn.
            frame_budget_override: Ghi đè cứng số khung hình nếu caller truyền trực tiếp.

        Returns:
            Tuple `(target_frames, video_side)`.
        """
        # Phân biệt giới hạn khung hình giữa provider đám mây (Google) và model local.
        is_cloud = self.active_provider == "google"
        # Ưu tiên giá trị ghi đè trực tiếp, sau đó đến cấu hình cố định, cuối cùng mới tính auto.
        if frame_budget_override is not None:
            target_frames = max(1, int(frame_budget_override))
        elif self.max_frames is not None:
            target_frames = self.max_frames
        else:
            # Gán ngân sách nền tăng dần theo thời lượng video.
            if duration_sec <= 0.0:
                base = 10
            elif duration_sec <= 45.0:
                base = 8
            elif duration_sec <= 90.0:
                base = 10
            elif duration_sec <= 180.0:
                base = 16 if is_cloud else 12
            else:
                base = 20 if is_cloud else 16
            # Video câm/ít thoại cần thêm khung hình vì thông tin nằm chủ yếu ở hình và chữ trên màn hình.
            if no_speech:
                base += 4
            # Kẹp trần theo giới hạn khung hình của từng backend AI.
            cap = (
                DEFAULT_GOOGLE_MAX_VIDEO_FRAMES
                if is_cloud
                else DEFAULT_LOCAL_MAX_VIDEO_FRAMES
            )
            target_frames = min(base, cap)

        # Hạ cạnh dài xuống 448px khi model local phải xử lý nhiều khung hình để tránh tràn VRAM.
        video_side = min(self.video_frame_size, self.image_size)
        if (
            not is_cloud
            and target_frames >= DEFAULT_LOCAL_MAX_VIDEO_FRAMES
            and video_side > DEFAULT_LOCAL_HIGH_FRAME_SIZE
        ):
            video_side = DEFAULT_LOCAL_HIGH_FRAME_SIZE
        return target_frames, video_side

    @property
    def active_provider(self) -> str:
        """Trả về tên provider LLM đang hoạt động (ví dụ `ollama` hoặc `google`)."""
        return self.llm_client.active_provider

    @property
    def model_name(self) -> str:
        """Trả về định danh model đa phương thức đang được `LLMClient` sử dụng."""
        return self.llm_client.model_name

    @property
    def display_name(self) -> str:
        """Trả về tên hiển thị thân thiện của provider/model để in log và báo cáo."""
        return self.llm_client.display_name

    def check_ready(self, timeout: float = 6.0) -> tuple[bool, str]:
        """Kiểm tra nhanh trạng thái sẵn sàng của backend AI (Ollama hoặc Gemini API).

        Args:
            timeout: Thời gian chờ kiểm tra kết nối tính bằng giây.

        Returns:
            Tuple `(is_ready, status_message)`.
        """
        # Chuyển tiếp lệnh ping/xác thực sang LLMClient.
        return self.llm_client.check_ready(timeout=timeout)

    @staticmethod
    def _resize_frame_bgr(frame: np.ndarray, max_side: int) -> np.ndarray:
        """Thu nhỏ ảnh BGR theo tỷ lệ sao cho cạnh dài không vượt quá `max_side`.

        Args:
            frame: Khung hình BGR đầu vào từ OpenCV.
            max_side: Giới hạn cạnh dài tối đa tính bằng pixel.

        Returns:
            Khung hình đã thu nhỏ (dùng `INTER_AREA`), hoặc giữ nguyên nếu đã nhỏ hơn ngưỡng.
        """
        height, width = frame.shape[:2]
        longest = max(height, width)
        # Chỉ resize khi ảnh vượt ngưỡng để tránh phóng to làm mờ chữ trên màn hình.
        if longest > max_side:
            scale = max_side / float(longest)
            new_w = max(1, int(round(width * scale)))
            new_h = max(1, int(round(height * scale)))
            # INTER_AREA giảm răng cưa khi thu nhỏ văn bản và phụ đề trên khung hình.
            return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return frame

    @staticmethod
    def _stamp_frame_label(frame: np.ndarray, label: str) -> np.ndarray:
        """Đóng dấu nhãn mốc thời gian hoặc thứ tự ảnh lên góc trái trên sau khi resize.

        Args:
            frame: Khung hình BGR đã được thu nhỏ.
            label: Chuỗi nhãn cần vẽ (ví dụ `F1 00:05` hoặc `Anh 2/6`).

        Returns:
            Bản sao khung hình có nền đen và chữ trắng sắc nét để model vision đọc đúng thứ tự.
        """
        # Sao chép frame trước khi vẽ để không làm biến đổi buffer gốc.
        annotated = frame.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        # Tính cỡ chữ và độ dày tỷ lệ theo kích thước frame để nhãn luôn dễ đọc ở 448px lẫn 768px.
        scale = max(0.55, min(annotated.shape[0], annotated.shape[1]) / 850.0)
        thickness = max(1, int(round(scale * 2)))
        (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
        # Vẽ hộp nền đen tương phản cao phía sau chữ trắng để không bị chìm trên nền video sáng.
        cv2.rectangle(annotated, (8, 8), (18 + tw, 18 + th + baseline), (0, 0, 0), -1)
        cv2.putText(
            annotated,
            label,
            (13, 13 + th),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        return annotated

    def _encode_frame_bgr(
        self,
        frame: np.ndarray,
        max_side: int,
        label: str | None = None,
        jpeg_quality: int = 90,
        already_resized: bool = False,
    ) -> str:
        """Thu nhỏ, gắn nhãn tùy chọn và mã hóa khung hình BGR sang chuỗi JPEG base64.

        Args:
            frame: Khung hình BGR cần mã hóa.
            max_side: Giới hạn cạnh dài nếu chưa resize sẵn.
            label: Nhãn thời gian/thứ tự cần đóng dấu (bỏ qua nếu `None`).
            jpeg_quality: Chất lượng nén JPEG (0-100).
            already_resized: `True` nếu caller đã resize trước để tránh resize lặp.

        Returns:
            Chuỗi base64 UTF-8 của ảnh JPEG.

        Raises:
            ValueError: Nếu OpenCV mã hóa JPEG thất bại.
        """
        # Chỉ resize khi chưa thu nhỏ ở bước đọc video.
        resized = frame if already_resized else self._resize_frame_bgr(frame, max_side)
        # Đóng dấu nhãn sau khi resize để nét chữ không bị nén nhòe bởi bước thu nhỏ.
        if label:
            resized = self._stamp_frame_label(resized, label)
        # Mã hóa JPEG trong bộ nhớ để gửi trực tiếp qua API LLM.
        ok, buffer = cv2.imencode(
            ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        )
        if not ok:
            raise ValueError("Không thể mã hóa khung hình sang định dạng JPEG.")
        return base64.b64encode(buffer.tobytes()).decode("utf-8")

    def load_image_base64(
        self,
        image_path: str | Path,
        label: str | None = None,
    ) -> str:
        """Đọc tệp ảnh từ đĩa (hỗ trợ đường dẫn Unicode trên Windows) và mã hóa base64.

        Args:
            image_path: Đường dẫn tới tệp ảnh hợp lệ.
            label: Nhãn thứ tự tùy chọn để đóng dấu lên ảnh.

        Returns:
            Chuỗi base64 UTF-8 của ảnh đã resize theo `self.image_size`.

        Raises:
            FileNotFoundError: Nếu tệp ảnh không tồn tại.
            ValueError: Nếu không giải mã được nội dung ảnh.
        """
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file ảnh: {path}")

        # Dùng `np.fromfile` + `cv2.imdecode` thay `cv2.imread` để đọc đúng đường dẫn chứa tiếng Việt trên Windows.
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        frame = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Không thể giải mã nội dung file ảnh: {path}")
        # Photo Mode giữ chất lượng JPEG cao (90) để chữ nhỏ trên slide không bị vỡ.
        return self._encode_frame_bgr(frame, self.image_size, label=label, jpeg_quality=90)

    def _read_video_sequential_safe(
        self,
        path: Path,
        fps: float,
        max_side: int | None = None,
        reservoir_limit: int = 64,
    ) -> list[tuple[int, np.ndarray]]:
        """Đọc tuần tự và lấy mẫu thưa dần cho video VFR hoặc thiếu metadata số frame.

        Resize ngay từng frame khi đọc và nhân đôi `stride` khi vượt `reservoir_limit`
        để tránh tràn RAM trên video dài.

        Args:
            path: Đường dẫn tới tệp video.
            fps: Tốc độ khung hình dự phòng khi metadata timestamp không hợp lệ.
            max_side: Cạnh dài tối đa khi resize ngay từng frame.
            reservoir_limit: Ngưỡng số khung hình giữ lại tối đa trong bộ nhớ.

        Returns:
            Danh sách cặp `(second, resized_frame_bgr)` theo thứ tự thời gian.
        """
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return []
        target_side = max_side if max_side is not None else min(self.video_frame_size, self.image_size)
        sampled: list[tuple[int, np.ndarray]] = []
        stride = 15
        frame_idx = 0
        # Đảm bảo bộ đệm tối thiểu 64 mẫu để vẫn phủ đều được các video ngắn lẫn dài.
        max_keep = max(64, int(reservoir_limit))
        try:
            while True:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                # Chỉ giữ lại frame đúng bước nhảy `stride` và tính mốc giây ưu tiên `CAP_PROP_POS_MSEC`.
                if frame_idx % stride == 0:
                    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    sec = (
                        int(round(pos_msec / 1000.0))
                        if (pos_msec > 0.0 or frame_idx == 0)
                        else int(round(frame_idx / fps))
                    )
                    sampled.append((sec, self._resize_frame_bgr(frame, target_side)))
                    # Khi vượt ngưỡng RAM, bỏ nửa số mẫu cũ và nhân đôi stride để tiếp tục lấy đều toàn video.
                    if len(sampled) > max_keep:
                        sampled = sampled[::2]
                        stride *= 2
                frame_idx += 1
        finally:
            # Luôn đóng handle video kể cả khi đọc gặp ngoại lệ.
            cap.release()
        return sampled

    @staticmethod
    def _filter_video_frames(
        sampled_pairs: list[tuple[int, np.ndarray]],
        blank_mean_threshold: float = 12.0,
        dup_l1_threshold: float = 3.5,
    ) -> list[tuple[int, np.ndarray]]:
        """Lọc bỏ khung hình tối đen và khung hình gần trùng lặp liên tiếp.

        Luôn giữ lại tối thiểu 2 khung hình nếu video quá tối hoặc gần như đứng yên
        để pipeline không bị mất ngữ cảnh hình ảnh.

        Args:
            sampled_pairs: Danh sách cặp `(second, frame_bgr)` vừa trích xuất.
            blank_mean_threshold: Ngưỡng độ sáng trung bình (0-255) dưới mức này coi là khung tối đen.
            dup_l1_threshold: Ngưỡng sai khác L1 trung bình giữa 2 ảnh xám 64x64 để coi là cảnh mới.

        Returns:
            Danh sách cặp `(second, frame_bgr)` đã loại bỏ khung hình thừa.
        """
        if not sampled_pairs:
            return []

        # Đưa từng frame về ảnh xám 64x64 để so sánh độ sáng và sai khác cảnh nhanh.
        thumbs: list[tuple[int, np.ndarray, np.ndarray, float]] = []
        for sec, frame in sampled_pairs:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
            mean_val = float(small.mean())
            thumbs.append((sec, frame, small.astype(np.float32), mean_val))

        # Loại bỏ các frame quá tối (fade-in/fade-out đen hoặc chớp màn hình).
        non_blank = [t for t in thumbs if t[3] >= blank_mean_threshold]
        if not non_blank:
            # Nếu cả video đều tối, giữ lại tối đa 2 khung hình sáng nhất để không trả danh sách rỗng.
            brightest = sorted(thumbs, key=lambda t: t[3], reverse=True)[: min(2, len(thumbs))]
            return [(t[0], t[1]) for t in brightest]

        # Duyệt tuần tự và chỉ giữ frame khi độ lệch L1 so với frame giữ trước đó đạt ngưỡng cảnh mới.
        kept_indices: list[int] = [0]
        last_small = non_blank[0][2]
        for idx in range(1, len(non_blank)):
            cur_small = non_blank[idx][2]
            l1_diff = float(np.mean(np.abs(cur_small - last_small)))
            if l1_diff >= dup_l1_threshold:
                kept_indices.append(idx)
                last_small = cur_small

        # Với video tĩnh chỉ có 1 cảnh, bổ sung thêm frame cuối để đảm bảo giữ tối thiểu 2 mốc.
        min_keep = min(2, len(non_blank))
        if len(kept_indices) < min_keep and (len(non_blank) - 1) not in kept_indices:
            kept_indices.append(len(non_blank) - 1)

        return [(non_blank[i][0], non_blank[i][1]) for i in kept_indices]

    def _extract_video_frames_internal(
        self,
        video_path: str | Path,
        *,
        max_frames: int | None = None,
        no_speech: bool = False,
    ) -> tuple[list[str], float, int]:
        """Trích xuất khung hình có đóng dấu mốc thời gian và trả kèm metadata ngân sách.

        Ưu tiên seek trực tiếp theo `CAP_PROP_POS_FRAMES`, tự động fallback sang đọc
        tuần tự `_read_video_sequential_safe` nếu video VFR hoặc thiếu `total_frames`.

        Args:
            video_path: Đường dẫn tới tệp video.
            max_frames: Ghi đè số khung hình mục tiêu nếu cần.
            no_speech: Cờ tăng ngân sách khung hình cho video câm hoặc ít thoại.

        Returns:
            Tuple `(frames_b64, duration_sec, target_frames)`.

        Raises:
            FileNotFoundError: Nếu tệp video không tồn tại.
            ValueError: Nếu không mở được video hoặc không đọc được khung hình hợp lệ.
        """
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file video: {path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Không thể mở file video: {path}")

        sampled_pairs: list[tuple[int, np.ndarray]] = []
        fps = 30.0
        duration_sec = 0.0
        target_frames = 8
        video_side = min(self.video_frame_size, self.image_size)
        try:
            # Đọc metadata thời lượng và tính kế hoạch lấy mẫu tương ứng.
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            fps = raw_fps if raw_fps > 0.0 else 30.0
            duration_sec = (
                (total_frames / fps)
                if (total_frames > 0 and fps > 0.0)
                else 0.0
            )
            target_frames, video_side = self._resolve_video_sampling_plan(
                duration_sec,
                no_speech=no_speech,
                frame_budget_override=max_frames,
            )

            # Nếu metadata có tổng số frame, lấy mẫu đều khoảng 3%..95% để tránh màn hình đen/outro TikTok.
            if total_frames > 0:
                num_samples = min(target_frames, total_frames)
                start_idx = int(total_frames * 0.03) if total_frames > 30 else 0
                end_idx = int(total_frames * 0.95) if total_frames > 30 else total_frames - 1
                indices = sorted(
                    set(
                        np.linspace(
                            start_idx,
                            max(start_idx, end_idx),
                            num=num_samples,
                            dtype=int,
                        ).tolist()
                    )
                )
                # Seek trực tiếp tới từng mốc chỉ số và resize ngay để tiết kiệm bộ nhớ.
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ret, frame = cap.read()
                    if ret and frame is not None:
                        pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                        sec = (
                            int(round(pos_msec / 1000.0))
                            if (pos_msec > 0.0 or idx == 0)
                            else int(round(idx / fps))
                        )
                        sampled_pairs.append((sec, self._resize_frame_bgr(frame, video_side)))
        finally:
            cap.release()

        # Fallback đọc tuần tự khi thiếu metadata `total_frames` hoặc seek thất bại trên video VFR.
        if len(sampled_pairs) < min(2, target_frames):
            seq_pairs = self._read_video_sequential_safe(
                path,
                fps=fps,
                max_side=video_side,
                reservoir_limit=max(64, target_frames * 2),
            )
            if seq_pairs:
                # Cập nhật lại thời lượng thực và ngân sách nếu ban đầu metadata bằng 0.
                if duration_sec <= 0.0 and seq_pairs[-1][0] > 0:
                    duration_sec = float(seq_pairs[-1][0])
                    target_frames, video_side = self._resolve_video_sampling_plan(
                        duration_sec,
                        no_speech=no_speech,
                        frame_budget_override=max_frames,
                    )
                # Chọn đều `target_frames` mốc từ tập mẫu tuần tự.
                if len(seq_pairs) <= target_frames:
                    sampled_pairs = seq_pairs
                else:
                    pick = np.linspace(
                        0,
                        len(seq_pairs) - 1,
                        num=target_frames,
                        dtype=int,
                    ).tolist()
                    sampled_pairs = [seq_pairs[pos] for pos in pick]

        if not sampled_pairs:
            raise ValueError(f"Video không có khung hình hợp lệ: {path}")

        # Loại khung tối đen và trùng lặp trước khi đóng dấu nhãn `F{i} MM:SS` rồi nén JPEG base64.
        filtered_pairs = self._filter_video_frames(sampled_pairs)

        frames_b64: list[str] = []
        for i, (sec, resized) in enumerate(filtered_pairs, start=1):
            label = f"F{i} {sec // 60:02d}:{sec % 60:02d}"
            frames_b64.append(
                self._encode_frame_bgr(
                    resized,
                    video_side,
                    label=label,
                    jpeg_quality=self.video_jpeg_quality,
                    already_resized=True,
                )
            )
        return frames_b64, duration_sec, target_frames

    def extract_video_frames(
        self,
        video_path: str | Path,
        *,
        max_frames: int | None = None,
        no_speech: bool = False,
    ) -> list[str]:
        """Giao diện công khai trích xuất danh sách khung hình JPEG base64 từ video.

        Args:
            video_path: Đường dẫn tệp video.
            max_frames: Ghi đè số khung hình tối đa nếu cần.
            no_speech: Cờ báo video không có lời thoại để tăng ngân sách khung hình.

        Returns:
            Danh sách chuỗi ảnh JPEG base64 có đóng dấu `F{i} MM:SS`.
        """
        # Gọi hàm nội bộ và chỉ trả về danh sách ảnh base64 cho caller bên ngoài.
        frames_b64, _duration_sec, _target_frames = self._extract_video_frames_internal(
            video_path,
            max_frames=max_frames,
            no_speech=no_speech,
        )
        return frames_b64

    def _decode_audio_16k_mono(self, video_path: str | Path) -> tuple[bool, np.ndarray]:
        """Giải mã luồng âm thanh trong video về mảng float32 mono 16kHz bằng PyAV (`av`).

        Args:
            video_path: Đường dẫn tệp video cần tách âm thanh.

        Returns:
            Tuple `(has_audio_stream, audio_waveform)` với biên độ đã cắt về `[-1.0, 1.0]`.
        """
        # Nạp lười PyAV để môi trường chỉ xử lý ảnh vẫn import được module.
        try:
            import av
        except ImportError:
            print("[Cảnh báo] Chưa cài thư viện `av`. Bỏ qua bước tách âm thanh.")
            return False, np.array([], dtype=np.float32)

        chunks: list[np.ndarray] = []
        try:
            # Mở container, kiểm tra sự tồn tại của track audio và chuẩn bị bộ chuyển tần số 16kHz mono.
            with av.open(str(video_path)) as container:
                if len(container.streams.audio) == 0:
                    return False, np.array([], dtype=np.float32)

                audio_stream = container.streams.audio[0]
                resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)

                # Resample từng frame âm thanh giải mã được sang mảng 1 chiều.
                for frame in container.decode(audio_stream):
                    resampled = resampler.resample(frame)
                    out_frames = resampled if isinstance(resampled, list) else [resampled]
                    for out_frame in out_frames:
                        if out_frame is not None:
                            chunks.append(out_frame.to_ndarray().reshape(-1))

                # Xả phần mẫu còn kẹt trong bộ đệm nội bộ của resampler ở cuối file.
                flushed = resampler.resample(None)
                if flushed is not None:
                    out_frames = flushed if isinstance(flushed, list) else [flushed]
                    for out_frame in out_frames:
                        if out_frame is not None:
                            chunks.append(out_frame.to_ndarray().reshape(-1))
        except Exception as exc:
            # Vẫn trả has_audio=True khi track lỗi để caller biết video gốc có luồng tiếng.
            print(f"[Cảnh báo] Lỗi khi giải mã âm thanh ({exc}). Tiếp tục phân tích hình ảnh.")
            return True, np.array([], dtype=np.float32)

        if not chunks:
            return True, np.array([], dtype=np.float32)

        # Nối toàn bộ chunk, kẹp biên độ an toàn và đảm bảo mảng liên tục trong bộ nhớ cho faster-whisper.
        audio = np.concatenate(chunks).astype(np.float32, copy=False)
        audio = np.clip(audio, -1.0, 1.0)
        return True, np.ascontiguousarray(audio, dtype=np.float32)

    def _resolve_whisper_target(self) -> tuple[str, str]:
        """Chọn thiết bị (`cuda`/`cpu`) và `compute_type` phù hợp cho `faster-whisper`.

        Ưu tiên CUDA khi máy có >= 3GB VRAM (`float16` nếu >= 6GB, ngược lại `int8_float16`),
        fallback về CPU `int8` nếu thiếu GPU hoặc lỗi kiểm tra phần cứng.

        Returns:
            Tuple `(device, compute_type)`.
        """
        req_dev = self.whisper_device or "auto"
        req_comp = self.whisper_compute_type

        if req_dev == "auto":
            # Ưu tiên hỏi `runtime_profile` dùng chung của dự án để đồng bộ ngưỡng VRAM toàn pipeline.
            try:
                from src.runtime_profile import detect_runtime_profile

                profile = detect_runtime_profile(requested_device="auto")
                if profile.accelerator == "cuda" and float(profile.gpu_vram_gb or 0.0) >= 3.0:
                    comp = (
                        req_comp
                        if req_comp and req_comp != "auto"
                        else (profile.whisper_compute_type or ("float16" if profile.gpu_vram_gb >= 6.0 else "int8_float16"))
                    )
                    return "cuda", comp
                return "cpu", (req_comp if req_comp and req_comp != "auto" else "int8")
            except Exception:
                # Fallback tự đo VRAM qua PyTorch nếu không nạp được module runtime_profile.
                try:
                    import torch

                    if torch.cuda.is_available():
                        _, total_b = torch.cuda.mem_get_info()
                        vram_gb = float(total_b) / (1024 ** 3)
                        if vram_gb >= 3.0:
                            comp = (
                                req_comp
                                if req_comp and req_comp != "auto"
                                else ("float16" if vram_gb >= 6.0 else "int8_float16")
                            )
                            return "cuda", comp
                except Exception:
                    pass
                return "cpu", (req_comp if req_comp and req_comp != "auto" else "int8")

        # Nếu người dùng ép cứng CUDA hoặc thiết bị khác, giữ nguyên thiết bị và điền compute_type mặc định.
        if req_dev == "cuda":
            return "cuda", (req_comp if req_comp and req_comp != "auto" else "int8_float16")
        return req_dev, (req_comp if req_comp and req_comp != "auto" else "int8")

    def transcribe_audio(
        self,
        video_path: str | Path,
        language: str | None = None,
        initial_prompt: str | None = None,
    ) -> tuple[bool, str]:
        """Chuyển lời thoại video sang văn bản có mốc thời gian `[MM:SS-MM:SS]` bằng `faster-whisper`.

        Tự động fallback từ CUDA về CPU (`int8`) nếu quá trình suy luận GPU gặp lỗi.

        Args:
            video_path: Đường dẫn tới tệp video cần phiên âm.
            language: Mã ngôn ngữ ép buộc (ví dụ `"vi"`), hoặc `None` để tự phát hiện.
            initial_prompt: Caption gốc dùng để làm sạch và mồi tên riêng cho Whisper.

        Returns:
            Tuple `(has_audio, transcript_text)`.
        """
        # Tách audio 16kHz mono trước; bỏ qua nạp Whisper nếu video câm hoặc mảng audio rỗng.
        has_audio, audio = self._decode_audio_16k_mono(video_path)
        if not has_audio:
            return False, ""
        if audio.size == 0:
            return True, ""

        # Nạp lười `faster_whisper` để không phụ thuộc cứng khi chỉ dùng phân tích ảnh.
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            print("[Cảnh báo] Chưa cài `faster-whisper`. Hệ thống chỉ phân tích phần hình ảnh.")
            return True, ""

        # Làm sạch caption và cấu hình VAD cùng các ngưỡng chống lặp/ảo giác nhạc nền.
        clean_prompt = _clean_whisper_prompt(initial_prompt or "")
        transcribe_kwargs: dict[str, Any] = {
            "vad_filter": True,
            "beam_size": self.whisper_beam_size,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.6,
            "compression_ratio_threshold": 2.4,
        }
        if language:
            transcribe_kwargs["language"] = language
        if clean_prompt:
            transcribe_kwargs["initial_prompt"] = clean_prompt

        def _run_whisper_once(dev: str, comp: str) -> str:
            """Nạp/tái sử dụng checkpoint Whisper trên cặp `(dev, comp)` và định dạng transcript.

            Args:
                dev: Thiết bị chạy (`cuda` hoặc `cpu`).
                comp: Kiểu lượng tử hóa/số học (`float16`, `int8_float16`, `int8`).

            Returns:
                Chuỗi transcript nhiều dòng theo mẫu `[MM:SS-MM:SS] lời thoại`.
            """
            # Chỉ khởi tạo lại model khi chưa nạp hoặc vừa đổi thiết bị/compute_type (ví dụ fallback CPU).
            if self._whisper is None or self._whisper_active_device != (dev, comp):
                self._whisper = WhisperModel(
                    self.whisper_model,
                    device=dev,
                    compute_type=comp,
                )
                self._whisper_active_device = (dev, comp)
            # Chạy giải mã và bỏ qua các đoạn có xác suất không phải tiếng nói cao (>= 0.7).
            segments, _ = self._whisper.transcribe(audio, **transcribe_kwargs)
            lines: list[str] = []
            for seg in segments:
                text = (seg.text or "").strip()
                if text and getattr(seg, "no_speech_prob", 0.0) < 0.7:
                    s_m, s_s = divmod(int(seg.start), 60)
                    e_m, e_s = divmod(int(seg.end), 60)
                    lines.append(f"[{s_m:02d}:{s_s:02d}-{e_m:02d}:{e_s:02d}] {text}")
            return "\n".join(lines).strip()

        # Chạy trên thiết bị mục tiêu; nếu lỗi GPU thì giải phóng bộ nhớ rồi thử lại bằng CPU INT8.
        target_device, target_compute = self._resolve_whisper_target()
        try:
            transcript = _run_whisper_once(target_device, target_compute)
            return True, transcript
        except Exception as exc:
            if target_device != "cpu":
                print(
                    f"[Cảnh báo] Whisper trên {target_device} ({target_compute}) gặp lỗi ({exc}); "
                    "tự động chuyển về CPU (int8)..."
                )
                # Hủy tham chiếu model cũ và gom rác để giải phóng VRAM trước khi nạp bản CPU.
                self._whisper = None
                self._whisper_active_device = None
                gc.collect()
                try:
                    transcript = _run_whisper_once("cpu", "int8")
                    return True, transcript
                except Exception as cpu_exc:
                    print(
                        f"[Cảnh báo] Lỗi khi nhận dạng giọng nói trên CPU ({cpu_exc}). "
                        "Tiếp tục phân tích hình ảnh."
                    )
                    return True, ""
            print(f"[Cảnh báo] Lỗi khi nhận dạng giọng nói ({exc}). Tiếp tục phân tích hình ảnh.")
            return True, ""

    @staticmethod
    def _coerce_str_list(value: Any) -> list[str]:
        """Ép giá trị JSON dạng danh sách hoặc chuỗi phân cách dấu phẩy thành `list[str]`.

        Args:
            value: Dữ liệu thô đọc từ phản hồi LLM hoặc tệp JSON cũ.

        Returns:
            Danh sách các chuỗi không rỗng đã cắt khoảng trắng.
        """
        # Chấp nhận list hoặc chuỗi ngăn cách dấu phẩy; các kiểu khác trả danh sách rỗng an toàn.
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str):
            return [k.strip() for k in value.split(",") if k.strip()]
        return []

    def _parse_json_response(self, raw_text: str) -> dict[str, Any]:
        """Phân tích chuỗi phản hồi LLM thành dict đủ 11 trường theo schema.

        Thử lần lượt chuỗi nguyên văn, nội dung đã bóc code fence markdown và khối `{...}`
        lớn nhất; nếu đều lỗi thì trả dict mặc định để không làm hỏng luồng sau.

        Args:
            raw_text: Chuỗi văn bản trả về từ backend LLM.

        Returns:
            Dict chuẩn hóa chứa đủ 11 trường nội dung Evidence-First.
        """
        # Giá trị mặc định an toàn cho mọi nhánh lỗi JSON hoặc phản hồi rỗng.
        default_payload: dict[str, Any] = {
            "chu_tren_man_hinh": [],
            "dien_bien_hinh_anh": [],
            "chi_tiet_va_luan_diem": [],
            "chu_de_chinh": "Chưa xác định",
            "muc_dich_chinh": "Chưa xác định",
            "quan_diem_noi_dung": "Chưa xác định",
            "doi_tuong_chinh": [],
            "sac_thai_noi_dung": "Trung lập",
            "tom_tat_ngan": "",
            "tu_khoa": [],
            "luu_y_danh_gia_comment": "",
        }
        cleaned = (raw_text or "").strip()
        if not cleaned:
            return default_payload

        # Tạo danh sách ứng viên từ chặt đến lỏng để cứu các phản hồi bị bọc markdown hoặc lời dẫn.
        candidates = [cleaned]
        fenced = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL
        ).strip()
        if fenced and fenced != cleaned:
            candidates.append(fenced)

        # Trích xuất cặp ngoặc nhọn ngoài cùng nếu LLM vẫn chèn câu mở đầu/kết thúc ngoài JSON.
        match = re.search(r"\{.*\}", fenced, flags=re.DOTALL)
        if match:
            candidates.append(match.group(0))

        # Parse tuần tự từng ứng viên; ngay khi được dict hợp lệ thì chuẩn hóa 11 trường và trả về.
        for candidate in candidates:
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    tone = str(parsed.get("sac_thai_noi_dung", "Trung lập")).strip()
                    valid_tones = {
                        "Tích cực",
                        "Tiêu cực",
                        "Châm biếm / Mỉa mai",
                        "Tranh cãi",
                        "Trung lập",
                    }
                    # Ràng buộc nhãn sắc thái nằm trong tập enum hợp lệ.
                    if tone not in valid_tones:
                        tone = "Trung lập"
                    return {
                        "chu_tren_man_hinh": self._coerce_str_list(parsed.get("chu_tren_man_hinh")),
                        "dien_bien_hinh_anh": self._coerce_str_list(parsed.get("dien_bien_hinh_anh")),
                        "chi_tiet_va_luan_diem": self._coerce_str_list(parsed.get("chi_tiet_va_luan_diem")),
                        "chu_de_chinh": str(parsed.get("chu_de_chinh", "Chưa xác định")).strip(),
                        "muc_dich_chinh": str(parsed.get("muc_dich_chinh", "Chưa xác định")).strip(),
                        "quan_diem_noi_dung": str(
                            parsed.get("quan_diem_noi_dung", "Chưa xác định")
                        ).strip(),
                        "doi_tuong_chinh": self._coerce_str_list(parsed.get("doi_tuong_chinh")),
                        "sac_thai_noi_dung": tone,
                        "tom_tat_ngan": str(parsed.get("tom_tat_ngan", "")).strip(),
                        "tu_khoa": self._coerce_str_list(parsed.get("tu_khoa")),
                        "luu_y_danh_gia_comment": str(
                            parsed.get("luu_y_danh_gia_comment", "")
                        ).strip(),
                    }
            except json.JSONDecodeError:
                continue

        # Không gán chuỗi JSON lỗi vào tom_tat_ngan để tránh làm nhiễu gemma_auditor ở Giai đoạn 3.
        return default_payload

    def _build_messages(
        self,
        media_type: str,
        caption: str,
        transcript: str,
        images_b64: list[str],
        slide_notes: str = "",
    ) -> list[dict[str, Any]]:
        """Ghép thông điệp `system` + `user` kèm ảnh base64 theo trình tự Evidence-First.

        Args:
            media_type: `"video"` hoặc `"image"` để mô tả đúng kiểu nhãn trên ảnh.
            caption: Caption/hashtags gốc của bài đăng.
            transcript: Lời thoại có mốc thời gian từ Whisper (nếu có).
            images_b64: Danh sách ảnh/khung hình đã mã hóa JPEG base64.
            slide_notes: Ghi chú OCR/thị giác từ Pass 1 khi xử lý slideshow dài.

        Returns:
            Danh sách message tương thích giao diện `LLMClient.chat_json_text`.
        """
        # Điều chỉnh câu giới thiệu theo nguồn ảnh: chuỗi frame F1..Fn hoặc tập ảnh slideshow.
        media_desc = (
            f"chuỗi {len(images_b64)} khung hình có đóng dấu mốc thời gian (F1..F{len(images_b64)}) từ video TikTok"
            if media_type == "video"
            else f"{len(images_b64)} hình ảnh có đánh số thứ tự của bài đăng TikTok"
        )

        # Mở đầu prompt người dùng bằng mô tả loại dữ liệu đầu vào.
        sections = [
            f"Dữ liệu đầu vào gồm {media_desc}. Hãy đọc kỹ từng chữ trên màn hình, "
            "bối cảnh, biểu cảm nhân vật và trình tự diễn biến."
        ]

        # Đính kèm caption nếu có; ghi rõ "(Không có)" để model không tự suy diễn thiếu ngữ cảnh.
        if caption.strip():
            sections.append(f"Caption / Hashtags bài đăng:\n\"\"\"\n{caption.strip()}\n\"\"\"")
        else:
            sections.append("Caption / Hashtags bài đăng: (Không có).")

        # Đính kèm transcript Whisper kèm cảnh báo có thể sai tên riêng để model ưu tiên chữ trên ảnh.
        if transcript.strip():
            sections.append(
                "Lời thoại có mốc thời gian trích xuất từ âm thanh (Whisper ASR — có thể sai tên riêng, "
                "hãy đối chiếu với chữ trên khung hình và caption để hiệu chỉnh ngữ nghĩa):\n"
                f"\"\"\"\n{transcript.strip()}\n\"\"\""
            )
        else:
            sections.append("Âm thanh / lời thoại: Không có lời thoại hoặc video chỉ có nhạc nền/hình ảnh.")

        # Bổ sung ghi chú OCR Pass 1 khi đang chạy Pass 2 cho slideshow dài.
        if slide_notes.strip():
            sections.append(
                "Ghi chú chi tiết đã đọc từ toàn bộ các slide của bài đăng (Pass 1):\n"
                f"\"\"\"\n{slide_notes.strip()}\n\"\"\""
            )

        # Nhắc lại thứ tự 11 trường Evidence-First ngay cuối prompt để giảm bỏ sót trường.
        sections.append(
            "Hãy phân tích theo đúng trình tự Evidence-First và trả về ĐÚNG JSON khớp 11 trường của schema:\n"
            "1. chu_tren_man_hinh -> 2. dien_bien_hinh_anh -> 3. chi_tiet_va_luan_diem -> "
            "4. tom_tat_ngan (3-5 câu nêu thẳng sự việc cụ thể, cấm mở đầu chung chung) -> "
            "5. chu_de_chinh -> 6. muc_dich_chinh -> 7. quan_diem_noi_dung -> 8. doi_tuong_chinh -> "
            "9. sac_thai_noi_dung -> 10. tu_khoa -> 11. luu_y_danh_gia_comment."
        )

        # Trả payload gồm system prompt cố định và user message có trường `images`.
        return [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "\n\n".join(sections),
                "images": images_b64,
            },
        ]

    def _call_ollama_chat(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        think: bool = False,
    ) -> str:
        """Gửi yêu cầu suy luận có ràng buộc JSON schema qua `LLMClient`.

        Giữ tên hàm cũ để tương thích với các caller/test hiện có; thực tế hỗ trợ cả
        Ollama Local lẫn Google Gemini API tùy cấu hình `self.llm_client`.

        Args:
            messages: Danh sách message `system`/`user` kèm ảnh base64.
            schema: JSON Schema ràng buộc cấu trúc đầu ra.
            think: Bật/tắt chế độ suy luận mở rộng nếu backend hỗ trợ.

        Returns:
            Chuỗi JSON thô từ model.
        """
        # Chuyển tiếp lệnh gọi có schema sang LLMClient thống nhất.
        return self.llm_client.chat_json_text(
            messages=messages,
            schema=schema,
            think=think,
        )

    def unload_whisper_model(self) -> None:
        """Giải phóng Faster-Whisper khỏi RAM/VRAM trước khi nạp mô hình NLP/DL (PhoBERT/ViSoBERT)."""
        # Chỉ dọn tham chiếu và gọi GC khi thực sự đã nạp Whisper trước đó.
        if self._whisper is not None:
            self._whisper = None
            self._whisper_active_device = None
            gc.collect()

    def unload_ollama_model(self) -> None:
        """Yêu cầu `LLMClient` giải phóng model local khỏi VRAM sau Giai đoạn 1."""
        # Ủy quyền dọn VRAM Ollama cho client dùng chung.
        self.llm_client.unload_local_model()

    def _sample_image_paths(self, paths: list[Path], limit: int | None = None) -> list[Path]:
        """Chọn đều tối đa `limit` ảnh trong danh sách slide (luôn bao gồm ảnh đầu và cuối).

        Args:
            paths: Danh sách đường dẫn ảnh đã sắp xếp theo thứ tự tự nhiên.
            limit: Số lượng ảnh muốn giữ lại (mặc định `self.slideshow_two_pass_threshold`).

        Returns:
            Danh sách đường dẫn ảnh sau khi lấy mẫu đều.
        """
        # Kẹp ngưỡng tối thiểu là 1 và trả nguyên danh sách nếu không vượt giới hạn.
        cap = self.slideshow_two_pass_threshold if limit is None else max(1, limit)
        if len(paths) <= cap:
            return paths
        # Dùng linspace từ 0 đến cuối danh sách để không bỏ mất slide mở đầu và slide kết.
        indices = np.linspace(0, len(paths) - 1, num=cap, dtype=int)
        return [paths[idx] for idx in indices.tolist()]

    def _resolve_media_input(
        self,
        media_input: str | Path | Sequence[str | Path],
        sample: bool = True,
    ) -> tuple[str, list[Path]]:
        """Phân loại đầu vào media thành `("video", [path])` hoặc `("image", [paths...])`.

        Hỗ trợ thư mục (ưu tiên ảnh Photo Mode trước video), một tệp đơn lẻ hoặc
        danh sách nhiều đường dẫn ảnh/một đường dẫn video.

        Args:
            media_input: Đường dẫn thư mục, tệp đơn hoặc chuỗi các đường dẫn tệp.
            sample: Nếu `True`, giới hạn số ảnh trả về qua `_sample_image_paths`.

        Returns:
            Tuple `(media_type, resolved_paths)`.

        Raises:
            FileNotFoundError: Nếu đường dẫn đầu vào không tồn tại.
            ValueError: Nếu định dạng không hỗ trợ, thư mục rỗng hoặc trộn lẫn tệp không phải ảnh.
        """
        # Trường hợp truyền một đường dẫn duy nhất (tệp hoặc thư mục).
        if isinstance(media_input, (str, Path)):
            path = Path(media_input)
            if not path.exists():
                raise FileNotFoundError(f"Không tìm thấy đường dẫn media: {path}")

            # Nếu là thư mục: sắp xếp tự nhiên, ưu tiên nhánh ảnh (slideshow) nếu có ảnh.
            if path.is_dir():
                image_files = sorted(
                    (p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
                    key=_natural_sort_key,
                )
                if image_files:
                    chosen = self._sample_image_paths(image_files) if sample else image_files
                    return "image", chosen

                # Không có ảnh thì lấy tệp video đầu tiên theo thứ tự tên tự nhiên.
                video_files = sorted(
                    (p for p in path.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS),
                    key=_natural_sort_key,
                )
                if video_files:
                    return "video", [video_files[0]]

                raise ValueError(f"Thư mục không chứa file ảnh hoặc video hợp lệ: {path}")

            # Nếu là tệp đơn lẻ: phân nhánh trực tiếp theo phần mở rộng.
            ext = path.suffix.lower()
            if ext in VIDEO_EXTS:
                return "video", [path]
            if ext in IMAGE_EXTS:
                return "image", [path]
            raise ValueError(f"Định dạng file chưa được hỗ trợ: {path.suffix}")

        # Trường hợp truyền danh sách nhiều đường dẫn tệp.
        paths = [Path(p) for p in media_input]
        if not paths:
            raise ValueError("Danh sách file media đầu vào đang rỗng.")

        # Danh sách đúng 1 tệp video được xem như đầu vào Video.
        if len(paths) == 1 and paths[0].suffix.lower() in VIDEO_EXTS:
            return "video", paths

        # Với nhiều tệp cùng lúc, kiểm tra toàn bộ đều là ảnh hợp lệ trước khi lấy mẫu.
        for p in paths:
            if p.suffix.lower() not in IMAGE_EXTS:
                raise ValueError(
                    f"Khi truyền nhiều file cùng lúc, tất cả phải là file ảnh hợp lệ. File lỗi: {p}"
                )
        chosen = self._sample_image_paths(paths) if sample else paths
        return "image", chosen

    def _extract_slideshow_two_pass_notes(
        self,
        all_paths: list[Path],
        think: bool = False,
    ) -> str:
        """Thực thi Pass 1 cho slideshow dài: đọc OCR và mô tả ngắn theo từng lô ảnh.

        Mỗi lô tối đa `self.two_pass_batch_size` ảnh (mặc định 4) được mã hóa kèm nhãn
        `Anh i/N` và gửi tới LLM theo `SLIDE_BATCH_SCHEMA` để gom ghi chú trước Pass 2.

        Args:
            all_paths: Toàn bộ danh sách ảnh của bài slideshow theo đúng thứ tự.
            think: Bật/tắt chế độ suy luận mở rộng của LLM.

        Returns:
            Chuỗi ghi chú nhiều đoạn ghép từ các lô đã đọc được.
        """
        total = len(all_paths)
        note_blocks: list[str] = []
        # Chia toàn bộ slide thành từng lô nhỏ (mặc định 4 ảnh) để LLM đọc rõ chữ trên từng ảnh.
        for start in range(0, total, self.two_pass_batch_size):
            batch = all_paths[start : start + self.two_pass_batch_size]
            batch_b64 = [
                self.load_image_base64(p, label=f"Anh {start + i + 1}/{total}")
                for i, p in enumerate(batch)
            ]
            end_idx = start + len(batch)
            prompt = (
                f"Đây là nhóm ảnh {start + 1}..{end_idx} trong tổng số {total} ảnh của bài slideshow TikTok.\n"
                "Hãy trích xuất nguyên văn toàn bộ chữ viết (`ocr_texts`) và mô tả ngắn từng ảnh theo nhãn (`visual_notes`)."
            )
            # Gọi LLM với schema rút gọn 2 trường để giảm token sinh ra ở Pass 1.
            raw = self._call_ollama_chat(
                messages=[
                    {"role": "system", "content": "Trích xuất chính xác chữ trên ảnh và diễn biến ngắn theo đúng JSON schema."},
                    {"role": "user", "content": prompt, "images": batch_b64},
                ],
                schema=SLIDE_BATCH_SCHEMA,
                think=think,
            )
            # Bỏ qua lỗi JSON của riêng một lô để không làm hỏng toàn bộ bài slideshow.
            try:
                parsed = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                parsed = {}
            ocr = self._coerce_str_list(parsed.get("ocr_texts"))
            vis = self._coerce_str_list(parsed.get("visual_notes"))
            # Đóng gói ghi chú từng lô kèm chỉ số ảnh để Pass 2 theo dõi đúng diễn biến.
            lines = [f"[Lô Anh {start + 1}-{end_idx}]"]
            if ocr:
                lines.append("Chữ trên ảnh: " + " | ".join(ocr))
            if vis:
                lines.append("Hình ảnh: " + " ; ".join(vis))
            if len(lines) > 1:
                note_blocks.append("\n".join(lines))
        return "\n\n".join(note_blocks)

    def analyze(
        self,
        media_input: str | Path | Sequence[str | Path],
        caption: str = "",
        enable_audio: bool = True,
        language: str | None = None,
        think: bool = False,
    ) -> MediaAnalysisResult:
        """Chạy trọn quy trình Giai đoạn 1 để phân tích video hoặc slideshow TikTok.

        - Video: chạy song song trích xuất frame (`cv2`) và phiên âm Whisper; nếu chế độ
          `auto` phát hiện transcript quá ngắn (< `SILENT_TRANSCRIPT_CHAR_THRESHOLD`),
          tự động trích xuất lại với ngân sách khung hình tăng thêm.
        - Photo Mode: đọc trực tiếp (<= ngưỡng) hoặc chạy 2 lượt (Pass 1 theo lô 4 ảnh +
          Pass 2 tổng hợp cùng tối đa 4 ảnh đại diện).

        Args:
            media_input: Thư mục, tệp video/ảnh đơn hoặc danh sách tệp ảnh.
            caption: Caption/hashtags gốc của bài đăng.
            enable_audio: Có tách âm thanh và chạy Whisper với đầu vào video hay không.
            language: Mã ngôn ngữ ép buộc cho Whisper (tùy chọn).
            think: Bật/tắt chế độ suy luận mở rộng của LLM.

        Returns:
            Thực thể `MediaAnalysisResult` chứa metadata và 11 trường nội dung JSON.
        """
        # Lấy toàn bộ danh sách đường dẫn gốc (`sample=False`) để tự quyết định 1 lượt hay 2 lượt.
        media_type, all_paths = self._resolve_media_input(media_input, sample=False)

        has_audio = False
        transcript = ""
        slide_notes = ""
        used_paths = all_paths

        if media_type == "video":
            video_path = all_paths[0]
            if enable_audio:
                # Dùng caption làm prompt mồi tên riêng cho Whisper khi không rỗng.
                whisper_prompt = caption.strip() if caption.strip() else None
                # Chạy song song trích xuất khung hình OpenCV và nhận dạng giọng nói Whisper để giảm thời gian chờ.
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    fut_frames = pool.submit(
                        self._extract_video_frames_internal,
                        video_path,
                        no_speech=False,
                    )
                    fut_audio = pool.submit(
                        self.transcribe_audio,
                        video_path,
                        language=language,
                        initial_prompt=whisper_prompt,
                    )
                    images_b64, duration_sec, initial_target_frames = fut_frames.result()
                    has_audio, transcript = fut_audio.result()
                # Ở chế độ auto, nếu video câm/chỉ nhạc nền thì trích xuất lại với thêm 4 khung hình.
                if (
                    self.max_frames is None
                    and len(transcript.strip()) < SILENT_TRANSCRIPT_CHAR_THRESHOLD
                ):
                    boosted_target, _ = self._resolve_video_sampling_plan(
                        duration_sec,
                        no_speech=True,
                    )
                    if boosted_target > initial_target_frames:
                        images_b64, _, _ = self._extract_video_frames_internal(
                            video_path,
                            no_speech=True,
                        )
            else:
                # Khi tắt âm thanh, xem như video không có lời thoại để tăng ngân sách frame ngay từ đầu.
                images_b64, _, _ = self._extract_video_frames_internal(
                    video_path,
                    no_speech=True,
                )
            num_frames_used = len(images_b64)
        else:
            # Nhánh Photo Mode (slideshow): quyết định chạy 2 lượt khi vượt ngưỡng `slideshow_two_pass_threshold`.
            total = len(all_paths)
            slide_limit = self.slideshow_two_pass_threshold
            if self.enable_two_pass_slideshow and total > slide_limit:
                # Pass 1 đọc OCR/mô tả ngắn toàn bộ slide theo lô 4 ảnh.
                slide_notes = self._extract_slideshow_two_pass_notes(all_paths, think=think)
                # Pass 2 giữ tối đa 4 ảnh đại diện mang nhãn chỉ số gốc để neo lại bố cục thị giác.
                sampled_paths = self._sample_image_paths(all_paths, limit=min(4, slide_limit))
                index_map = {p: idx + 1 for idx, p in enumerate(all_paths)}
                images_b64 = [
                    self.load_image_base64(p, label=f"Anh {index_map[p]}/{total}")
                    for p in sampled_paths
                ]
                # Ghi nhận tổng số ảnh đã đọc ở Pass 1 làm số frame thực tế được phân tích.
                num_frames_used = total
            else:
                # Slideshow ngắn: đọc trực tiếp toàn bộ ảnh trong một lượt suy luận duy nhất.
                sampled_paths = self._sample_image_paths(all_paths, limit=slide_limit)
                used_paths = sampled_paths
                images_b64 = [
                    self.load_image_base64(p, label=f"Anh {i}/{len(sampled_paths)}")
                    for i, p in enumerate(sampled_paths, start=1)
                ]
                num_frames_used = len(images_b64)

        # Đóng gói prompt Evidence-First, gọi LLM theo schema 11 trường và chuẩn hóa JSON trả về.
        messages = self._build_messages(
            media_type=media_type,
            caption=caption,
            transcript=transcript,
            images_b64=images_b64,
            slide_notes=slide_notes,
        )

        raw_content = self._call_ollama_chat(
            messages=messages,
            schema=MEDIA_RESPONSE_SCHEMA,
            think=think,
        )
        parsed = self._parse_json_response(raw_content)

        # Kết hợp metadata đầu vào với 11 trường nội dung thành đối tượng MediaAnalysisResult hoàn chỉnh.
        return MediaAnalysisResult(
            media_type=media_type,
            source_paths=[str(p) for p in used_paths],
            num_frames_used=num_frames_used,
            has_audio=has_audio,
            caption=caption.strip(),
            transcript=transcript,
            chu_de_chinh=parsed["chu_de_chinh"],
            muc_dich_chinh=parsed["muc_dich_chinh"],
            quan_diem_noi_dung=parsed["quan_diem_noi_dung"],
            doi_tuong_chinh=parsed["doi_tuong_chinh"],
            sac_thai_noi_dung=parsed["sac_thai_noi_dung"],
            tom_tat_ngan=parsed["tom_tat_ngan"],
            tu_khoa=parsed["tu_khoa"],
            luu_y_danh_gia_comment=parsed["luu_y_danh_gia_comment"],
            chu_tren_man_hinh=parsed["chu_tren_man_hinh"],
            dien_bien_hinh_anh=parsed["dien_bien_hinh_anh"],
            chi_tiet_va_luan_diem=parsed["chi_tiet_va_luan_diem"],
        )
