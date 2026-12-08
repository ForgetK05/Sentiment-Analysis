from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any


def _detect_ram_gb() -> float:
    """Detect total system physical RAM in GiB with cross-platform fallbacks."""
    try:
        import psutil  # type: ignore[import-untyped]

        total = float(psutil.virtual_memory().total)
        if total > 0:
            return round(total / (1024 ** 3), 2)
    except Exception:
        pass

    if sys.platform == "win32":
        try:
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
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

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                if stat.ullTotalPhys > 0:
                    return round(float(stat.ullTotalPhys) / (1024 ** 3), 2)
        except Exception:
            pass

    if sys.platform.startswith("linux"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            kb = float(parts[1])
                            if kb > 0:
                                return round(kb / (1024 ** 2), 2)
        except Exception:
            pass

    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2.0)
            total_bytes = float(out.strip())
            if total_bytes > 0:
                return round(total_bytes / (1024 ** 3), 2)
        except Exception:
            pass

    return 8.0


def _probe_cuda_device(torch_mod: Any) -> tuple[bool, str, float, str]:
    """Probe CUDA availability, device name, and VRAM (GiB) safely."""
    try:
        if not torch_mod.cuda.is_available():
            return False, "", 0.0, "CUDA is not available in this PyTorch environment."
    except Exception as exc:
        return False, "", 0.0, f"CUDA probe failed: {exc}"

    gpu_name = ""
    try:
        gpu_name = str(torch_mod.cuda.get_device_name(0) or "").strip()
    except Exception:
        gpu_name = "CUDA GPU"

    vram_gb = 0.0
    try:
        if hasattr(torch_mod.cuda, "mem_get_info"):
            _free_bytes, total_bytes = torch_mod.cuda.mem_get_info(0)
            vram_gb = float(total_bytes) / (1024 ** 3)
    except Exception:
        vram_gb = 0.0

    if vram_gb <= 0.0:
        try:
            props = torch_mod.cuda.get_device_properties(0)
            vram_gb = float(getattr(props, "total_memory", 0.0)) / (1024 ** 3)
        except Exception:
            vram_gb = 0.0

    return True, gpu_name, round(vram_gb, 2), ""


def _probe_mps_available(torch_mod: Any) -> bool:
    try:
        backends = getattr(torch_mod, "backends", None)
        mps = getattr(backends, "mps", None)
        return bool(mps is not None and mps.is_available())
    except Exception:
        return False


@dataclass
class RuntimeProfile:
    """Resolved hardware capability and safe inference/training budget for this machine."""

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
        return asdict(self)

    def summary_line(self) -> str:
        gpu_part = (
            f" | GPU={self.gpu_name} ({self.gpu_vram_gb:.1f} GB VRAM)"
            if self.gpu_name and self.gpu_vram_gb > 0
            else (f" | GPU={self.gpu_name}" if self.gpu_name else "")
        )
        dl_flags = [f"batch={self.dl_batch_size}"]
        if self.dl_use_fp16:
            dl_flags.append("fp16")
        if self.dl_sequential_offload:
            dl_flags.append("seq_offload")
        if self.dl_cpu_quantize:
            dl_flags.append("int8")
        notes_part = f" | Notes={len(self.fallback_notes)}" if self.fallback_notes else ""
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
    """Detect local CPU/RAM/GPU capabilities and compute safe DL/Whisper/ML defaults."""
    plat = sys.platform
    cpu_count = os.cpu_count() or 1
    ram_gb = _detect_ram_gb()
    req = str(requested_device or "auto").strip().lower()
    fallback_notes: list[str] = []

    if req not in {"auto", "cuda", "mps", "cpu", "cpu_int8"}:
        fallback_notes.append(
            f"Unknown requested device {requested_device!r}; falling back to 'auto'."
        )
        req = "auto"

    dl_cpu_quantize = bool(cpu_quantize or req == "cpu_int8")

    torch_mod: Any = None
    torch_err = ""
    if req in {"auto", "cuda", "mps"}:
        try:
            import torch  # type: ignore[import-untyped]

            torch_mod = torch
        except ImportError as exc:
            torch_err = f"PyTorch is not installed ({exc})."

    accelerator = "cpu"
    gpu_name = ""
    gpu_vram_gb = 0.0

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

    dl_device = accelerator
    dl_use_fp16 = bool(dl_device == "cuda" and gpu_vram_gb >= 3.0)
    dl_sequential_offload = bool(dl_device == "cuda" and 3.0 <= gpu_vram_gb < 6.0)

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
        dl_batch_size = 32 if ram_gb >= 12.0 else 16

    if accelerator == "cuda" and gpu_vram_gb >= 3.0:
        whisper_device = "cuda"
        whisper_compute_type = "float16" if gpu_vram_gb >= 6.0 else "int8_float16"
    else:
        whisper_device = "cpu"
        whisper_compute_type = "int8"

    whisper_beam_size = 2
    ml_train_workers = 1 if ram_gb < 8.0 else min(4, max(1, cpu_count - 1))
    torch_num_threads = max(
        1,
        min(cpu_count, cpu_count // 2 if cpu_count >= 8 else cpu_count),
    )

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
    """Apply intra-op PyTorch CPU thread budget safely when torch is installed."""
    try:
        import torch  # type: ignore[import-untyped]

        torch.set_num_threads(max(1, int(profile.torch_num_threads)))
    except Exception:
        pass
