"""Phát hiện cấu hình phần cứng cục bộ và tính ngân sách chạy an toàn.

Luồng chính:
1. Dò tổng RAM vật lý đa nền tảng (`psutil`, Win32, Linux `/proc/meminfo`, macOS `sysctl`).
2. Dò bộ tăng tốc CUDA/VRAM và Apple MPS qua PyTorch (nếu đã cài).
3. Quyết định thiết bị suy luận, độ chính xác `fp16`/INT8, `batch_size`, cấu hình Whisper
   và số luồng CPU trong dataclass `RuntimeProfile`.
4. Áp dụng giới hạn luồng nội toán tử của PyTorch qua `apply_cpu_thread_settings`.
"""

from __future__ import annotations

# Thư viện chuẩn: đọc số lõi CPU, gọi sysctl trên macOS, nhận diện nền tảng và dataclass
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any


def _detect_ram_gb() -> float:
    """Phát hiện tổng RAM vật lý của máy theo đơn vị GiB với chuỗi fallback đa nền tảng.

    Thứ tự ưu tiên: `psutil` -> Win32 `GlobalMemoryStatusEx` -> Linux `/proc/meminfo`
    -> macOS `sysctl hw.memsize` -> giá trị an toàn mặc định `8.0` GiB.

    Returns:
        Tổng dung lượng RAM vật lý ước tính theo GiB (làm tròn 2 chữ số thập phân).
    """
    # Nhánh 1: ưu tiên psutil nếu đã cài vì hỗ trợ nhất quán mọi hệ điều hành
    try:
        # Bỏ qua cảnh báo thiếu type stub của psutil
        import psutil  # type: ignore[import-untyped]

        # Đọc tổng byte bộ nhớ ảo (thực chất là RAM vật lý)
        total = float(psutil.virtual_memory().total)
        # Chỉ nhận kết quả dương hợp lệ, đổi byte sang GiB
        if total > 0:
            return round(total / (1024 ** 3), 2)
    except Exception:
        # Bỏ qua lỗi thiếu gói hoặc quyền đọc để chuyển sang nhánh đặc thù hệ điều hành
        pass

    # Nhánh 2: Windows dùng Win32 API GlobalMemoryStatusEx qua ctypes
    if sys.platform == "win32":
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                """Ánh xạ cấu trúc Win32 `MEMORYSTATUSEX` để nhận thông số bộ nhớ từ kernel32."""

                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            # Khởi tạo struct và gán kích thước bắt buộc theo đặc tả Win32 API
            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            # Bỏ qua cảnh báo attr-defined do windll chỉ tồn tại trên Windows
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                # Đổi ullTotalPhys (byte) sang GiB nếu hệ điều hành trả giá trị dương
                if stat.ullTotalPhys > 0:
                    return round(float(stat.ullTotalPhys) / (1024 ** 3), 2)
        except Exception:
            # Tiếp tục fallback nếu lời gọi kernel32 thất bại
            pass

    # Nhánh 3: Linux đọc dòng MemTotal trong /proc/meminfo (đơn vị KiB)
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        # Tách nhãn và giá trị KiB từ dòng "MemTotal: <số> kB"
                        parts = line.split()
                        if len(parts) >= 2:
                            kb = float(parts[1])
                            # Quy đổi KiB sang GiB (1024^2 KiB = 1 GiB)
                            if kb > 0:
                                return round(kb / (1024 ** 2), 2)
        except Exception:
            # Tiếp tục fallback nếu không mở/đọc được /proc/meminfo
            pass

    # Nhánh 4: macOS gọi sysctl -n hw.memsize với timeout 2 giây để tránh treo
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2.0)
            # Chuyển chuỗi byte trả về từ sysctl sang số thực rồi đổi ra GiB
            total_bytes = float(out.strip())
            if total_bytes > 0:
                return round(total_bytes / (1024 ** 3), 2)
        except Exception:
            # Tiếp tục fallback nếu sysctl lỗi hoặc hết thời gian chờ
            pass

    # Nhánh mặc định an toàn khi mọi cách dò RAM đều không khả dụng
    return 8.0


def _probe_cuda_device(torch_mod: Any) -> tuple[bool, str, float, str]:
    """Dò khả năng dùng CUDA, tên GPU số 0 và dung lượng VRAM (GiB) một cách an toàn.

    Args:
        torch_mod: Module `torch` đã được nạp động.

    Returns:
        Tuple `(ok, gpu_name, vram_gb, error_reason)` mô tả trạng thái CUDA.
    """
    # Kiểm tra nhanh CUDA có khả dụng trong môi trường PyTorch hiện tại không
    try:
        if not torch_mod.cuda.is_available():
            return False, "", 0.0, "CUDA is not available in this PyTorch environment."
    except Exception as exc:
        # Bắt lỗi driver/runtime CUDA để không làm sập bước nhận diện phần cứng
        return False, "", 0.0, f"CUDA probe failed: {exc}"

    # Lấy tên hiển thị của GPU đầu tiên; dùng nhãn mặc định nếu gọi API lỗi
    gpu_name = ""
    try:
        gpu_name = str(torch_mod.cuda.get_device_name(0) or "").strip()
    except Exception:
        gpu_name = "CUDA GPU"

    # Ưu tiên mem_get_info(0) để lấy tổng VRAM thực tế do driver báo cáo
    vram_gb = 0.0
    try:
        if hasattr(torch_mod.cuda, "mem_get_info"):
            _free_bytes, total_bytes = torch_mod.cuda.mem_get_info(0)
            vram_gb = float(total_bytes) / (1024 ** 3)
    except Exception:
        vram_gb = 0.0

    # Dự phòng bằng get_device_properties(0).total_memory khi mem_get_info không trả kết quả dương
    if vram_gb <= 0.0:
        try:
            props = torch_mod.cuda.get_device_properties(0)
            vram_gb = float(getattr(props, "total_memory", 0.0)) / (1024 ** 3)
        except Exception:
            vram_gb = 0.0

    # Trả kết quả CUDA khả dụng kèm VRAM làm tròn 2 chữ số thập phân
    return True, gpu_name, round(vram_gb, 2), ""


def _probe_mps_available(torch_mod: Any) -> bool:
    """Kiểm tra backend Apple Metal (MPS) có sẵn và khả dụng trong PyTorch hay không.

    Args:
        torch_mod: Module `torch` đã được nạp động.

    Returns:
        `True` nếu `torch.backends.mps.is_available()` trả về giá trị đúng, ngược lại `False`.
    """
    try:
        # Truy cập an toàn thuộc tính lồng nhau cho các bản PyTorch cũ hoặc không có MPS
        backends = getattr(torch_mod, "backends", None)
        mps = getattr(backends, "mps", None)
        return bool(mps is not None and mps.is_available())
    except Exception:
        # Xem như không khả dụng nếu kiểm tra phát sinh ngoại lệ
        return False


@dataclass
class RuntimeProfile:
    """Hồ sơ năng lực phần cứng và ngân sách suy luận/huấn luyện an toàn cho máy hiện tại.

    Lưu thông số CPU, RAM, GPU phát hiện được cùng các lựa chọn dẫn xuất cho
    mô hình deep learning (device, fp16, sequential offload, batch size, INT8),
    Whisper (device, compute type, beam size), số worker ML cổ điển, số luồng PyTorch
    và danh sách ghi chú fallback khi cấu hình yêu cầu không khả dụng.
    """

    platform: str
    cpu_count: int
    ram_gb: float
    accelerator: str  # "cuda" | "mps" | "cpu"
    gpu_name: str
    gpu_vram_gb: float
    dl_device: str  # "cuda" | "mps" | "cpu"
    dl_use_fp16: bool
    dl_sequential_offload: bool
    dl_batch_size: int
    dl_cpu_quantize: bool
    whisper_device: str
    whisper_compute_type: str
    whisper_beam_size: int
    ml_train_workers: int
    torch_num_threads: int
    fallback_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển toàn bộ trường của `RuntimeProfile` thành dictionary để ghi log hoặc JSON.

        Returns:
            Dictionary chứa bản sao các trường của dataclass hiện tại.
        """
        return asdict(self)

    def summary_line(self) -> str:
        """Tạo chuỗi tóm tắt một dòng phục vụ log khởi động pipeline.

        Returns:
            Chuỗi mô tả nền tảng, CPU/RAM/GPU, cấu hình DL, Whisper và số ghi chú fallback.
        """
        # Chỉ kèm phần VRAM khi biết cả tên GPU lẫn dung lượng dương
        gpu_part = (
            f" | GPU={self.gpu_name} ({self.gpu_vram_gb:.1f} GB VRAM)"
            if self.gpu_name and self.gpu_vram_gb > 0
            else (f" | GPU={self.gpu_name}" if self.gpu_name else "")
        )
        # Gom các cờ chạy deep learning đang bật để hiển thị gọn trong ngoặc
        dl_flags = [f"batch={self.dl_batch_size}"]
        if self.dl_use_fp16:
            dl_flags.append("fp16")
        if self.dl_sequential_offload:
            dl_flags.append("seq_offload")
        if self.dl_cpu_quantize:
            dl_flags.append("int8")
        # Chỉ in số lượng ghi chú fallback khi thực sự có cảnh báo chuyển hướng
        notes_part = f" | Notes={len(self.fallback_notes)}" if self.fallback_notes else ""
        # Ghép thành một dòng log thống nhất
        return (
            f"[Runtime] {self.platform} | CPU={self.cpu_count} (torch_threads={self.torch_num_threads}, "
            f"ml_workers={self.ml_train_workers}) | RAM={self.ram_gb:.1f} GB{gpu_part} | "
            f"DL={self.dl_device}({', '.join(dl_flags)}) | "
            f"Whisper={self.whisper_device}/{self.whisper_compute_type}(beam={self.whisper_beam_size})"
            f"{notes_part}"
        )


def detect_runtime_profile(
    requested_device: str = "auto",
    cpu_quantize: bool = False,
) -> RuntimeProfile:
    """Dò CPU/RAM/GPU cục bộ và tính cấu hình mặc định an toàn cho DL, Whisper và ML.

    Args:
        requested_device: Thiết bị mong muốn (`"auto"`, `"cuda"`, `"mps"`, `"cpu"`, `"cpu_int8"`).
        cpu_quantize: Bật lượng tử hóa INT8 khi chạy mô hình trên CPU.

    Returns:
        Đối tượng `RuntimeProfile` đã giải quyết thiết bị, batch size, độ chính xác,
        số luồng CPU và các ghi chú fallback (nếu có).
    """
    # Thu thập thông tin hệ điều hành, số lõi CPU và RAM vật lý
    plat = sys.platform
    cpu_count = os.cpu_count() or 1
    ram_gb = _detect_ram_gb()
    # Chuẩn hóa tên thiết bị yêu cầu để so khớp không phân biệt hoa thường
    req = str(requested_device or "auto").strip().lower()
    fallback_notes: list[str] = []

    # Nếu giá trị đầu vào không hợp lệ thì ghi cảnh báo và quay về chế độ tự động
    if req not in {"auto", "cuda", "mps", "cpu", "cpu_int8"}:
        fallback_notes.append(
            f"Unknown requested device {requested_device!r}; falling back to 'auto'."
        )
        req = "auto"

    # Bật INT8 trên CPU khi người dùng truyền cờ cpu_quantize hoặc chọn chế độ cpu_int8
    dl_cpu_quantize = bool(cpu_quantize or req == "cpu_int8")

    # Chỉ nạp PyTorch khi cần dò CUDA hoặc MPS để tiết kiệm thời gian ở chế độ CPU thuần
    torch_mod: Any = None
    torch_err = ""
    if req in {"auto", "cuda", "mps"}:
        try:
            # Bỏ qua cảnh báo thiếu type stub của torch
            import torch  # type: ignore[import-untyped]

            torch_mod = torch
        except ImportError as exc:
            torch_err = f"PyTorch is not installed ({exc})."

    # Khởi tạo mặc định về CPU trước khi xét các bộ tăng tốc phần cứng
    accelerator = "cpu"
    gpu_name = ""
    gpu_vram_gb = 0.0

    # Nhánh 1: ép buộc CUDA, yêu cầu >= 2.5 GiB VRAM để tránh lỗi OOM khi nạp transformer
    if req == "cuda":
        if torch_mod is None:
            fallback_notes.append(
                f"CUDA requested, but {torch_err or 'PyTorch is unavailable'}; falling back to CPU."
            )
        else:
            ok, name, vram, reason = _probe_cuda_device(torch_mod)
            if not ok:
                fallback_notes.append(f"CUDA requested, but {reason} Falling back to CPU.")
            elif vram < 2.5:
                fallback_notes.append(
                    f"CUDA requested on {name or 'GPU'} ({vram:.2f} GB VRAM < 2.5 GB minimum); falling back to CPU."
                )
            else:
                accelerator = "cuda"
                gpu_name = name
                gpu_vram_gb = vram
    # Nhánh 2: ép buộc Apple MPS
    elif req == "mps":
        if torch_mod is None:
            fallback_notes.append(
                f"MPS requested, but {torch_err or 'PyTorch is unavailable'}; falling back to CPU."
            )
        elif not _probe_mps_available(torch_mod):
            fallback_notes.append("MPS requested, but Apple MPS backend is unavailable; falling back to CPU.")
        else:
            accelerator = "mps"
            gpu_name = "Apple MPS"
    # Nhánh 3: chế độ tự động ưu tiên CUDA đủ VRAM, sau đó Apple MPS, cuối cùng là CPU
    elif req == "auto" and torch_mod is not None:
        ok, name, vram, _reason = _probe_cuda_device(torch_mod)
        if ok:
            if vram >= 2.5:
                accelerator = "cuda"
                gpu_name = name
                gpu_vram_gb = vram
            else:
                fallback_notes.append(
                    f"CUDA GPU {name or 'device'} detected with {vram:.2f} GB VRAM (< 2.5 GB minimum); using CPU."
                )
        elif _probe_mps_available(torch_mod):
            accelerator = "mps"
            gpu_name = "Apple MPS"

    # Cấu hình deep learning theo bộ tăng tốc đã chọn:
    # - Chỉ bật fp16 trên CUDA có >= 3.0 GiB VRAM
    # - Bật sequential offload trong vùng 3.0–6.0 GiB VRAM để tránh giữ nhiều mô hình cùng lúc
    dl_device = accelerator
    dl_use_fp16 = bool(dl_device == "cuda" and gpu_vram_gb >= 3.0)
    dl_sequential_offload = bool(dl_device == "cuda" and 3.0 <= gpu_vram_gb < 6.0)

    # Quy tắc chọn batch size cho suy luận transformer theo thiết bị và bộ nhớ
    if dl_device == "cuda":
        if gpu_vram_gb >= 6.0:
            dl_batch_size = 64
        elif gpu_vram_gb >= 3.0:
            dl_batch_size = 32
        else:
            dl_batch_size = 16
    elif dl_device == "mps":
        dl_batch_size = 32
    else:
        # Trên CPU phân tách theo mốc 12 GiB RAM
        dl_batch_size = 32 if ram_gb >= 12.0 else 16

    # Quy tắc cấu hình faster-whisper: CUDA >= 6 GiB dùng float16, 3–6 GiB dùng int8_float16, còn lại chạy CPU int8
    if accelerator == "cuda" and gpu_vram_gb >= 3.0:
        whisper_device = "cuda"
        whisper_compute_type = "float16" if gpu_vram_gb >= 6.0 else "int8_float16"
    else:
        whisper_device = "cpu"
        whisper_compute_type = "int8"

    # Giữ beam_size=2 để cân bằng tốc độ giải mã và chất lượng phiên âm tiếng Việt/Anh
    whisper_beam_size = 2
    # Giới hạn số tiến trình huấn luyện ML cổ điển: RAM < 8 GiB chỉ chạy 1 worker, ngược lại tối đa 4 và chừa 1 lõi
    ml_train_workers = 1 if ram_gb < 8.0 else min(4, max(1, cpu_count - 1))
    # Giới hạn số luồng PyTorch: máy >= 8 lõi dùng một nửa số lõi để giảm tranh chấp cache/ngữ cảnh
    torch_num_threads = max(
        1,
        min(cpu_count, cpu_count // 2 if cpu_count >= 8 else cpu_count),
    )

    # Đóng gói toàn bộ thông số đã tính vào RuntimeProfile
    return RuntimeProfile(
        platform=plat,
        cpu_count=cpu_count,
        ram_gb=ram_gb,
        accelerator=accelerator,
        gpu_name=gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        dl_device=dl_device,
        dl_use_fp16=dl_use_fp16,
        dl_sequential_offload=dl_sequential_offload,
        dl_batch_size=dl_batch_size,
        dl_cpu_quantize=dl_cpu_quantize,
        whisper_device=whisper_device,
        whisper_compute_type=whisper_compute_type,
        whisper_beam_size=whisper_beam_size,
        ml_train_workers=ml_train_workers,
        torch_num_threads=torch_num_threads,
        fallback_notes=fallback_notes,
    )


def apply_cpu_thread_settings(profile: RuntimeProfile) -> None:
    """Áp dụng số luồng CPU nội toán tử cho PyTorch nếu gói `torch` đã được cài.

    Args:
        profile: Hồ sơ cấu hình chứa giá trị `torch_num_threads`.
    """
    try:
        # Bỏ qua cảnh báo thiếu type stub của torch
        import torch  # type: ignore[import-untyped]

        # Chặn cận dưới 1 luồng trước khi gọi API thiết lập luồng của PyTorch
        torch.set_num_threads(max(1, int(profile.torch_num_threads)))
    except Exception:
        # Bỏ qua an toàn khi không cài torch hoặc backend từ chối đổi số luồng sau khi khởi tạo
        pass
