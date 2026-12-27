"""Client LLM thống nhất cho luồng phân tích bình luận TikTok.

Module xử lý ba tác vụ chính:
1. Nạp biến môi trường từ tệp `.env` (hỗ trợ cả khi thiếu `python-dotenv` và
   hot-reload khi chạy lại cell trong Jupyter).
2. Tự dò Ollama cục bộ (`gemma4-e2b-opt`) và tự fallback sang Google Gemini API
   (`GEMINI_API_KEY` / `GOOGLE_API_KEY`) khi local tắt hoặc thiếu model.
3. Gửi yêu cầu structured JSON (văn bản và ảnh mã hóa base64) kèm timeout,
   retry theo exponential backoff, xoay vòng model Gemini dự phòng và chuẩn hóa
   tên hiển thị của model đang hoạt động.
"""

from __future__ import annotations

# Thư viện chuẩn: thao tác biến môi trường, đồng bộ thread, retry delay và đường dẫn tệp.
import os
import threading
import time
from pathlib import Path
from typing import Any, Sequence

# HTTP client dùng Session theo thread kèm connection pool.
import requests
from requests.adapters import HTTPAdapter

# Cấu hình mặc định cho Ollama cục bộ và chuỗi model Gemini API dự phòng.
DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "gemma4-e2b-opt"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-flash-latest",
)

# Các chuỗi placeholder coi như chưa cấu hình API key thật.
_API_KEY_PLACEHOLDERS = {
    "your_google_ai_studio_api_key_here",
    "your_gemini_api_key_here",
    "your_api_key_here",
}
# Mã HTTP cho phép thử lại trên cùng model (429 quá hạn mức, 5xx lỗi máy chủ tạm thời).
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
# Mã HTTP cho phép chuyển sang model Gemini dự phòng (gồm thêm 404 không tìm thấy model).
_FALLBACKABLE_STATUS_CODES = {404, 429, 500, 502, 503, 504}
# Theo dõi các key do tệp .env nạp vào để dọn key cũ khi hot-reload.
_DOTENV_MANAGED_KEYS: set[str] = set()


def _parse_env_file_dict(path: Path) -> dict[str, str]:
    """Đọc tệp `.env` thủ công khi môi trường chưa cài `python-dotenv`.

    Args:
        path: Đường dẫn tệp `.env` cần phân tích.

    Returns:
        Từ điển ánh xạ tên biến sang giá trị chuỗi đã bỏ ngoặc kép/đơn bao ngoài.
    """
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        # Bỏ qua dòng trống, dòng chú thích và dòng không có dấu gán '='.
        if not line or line.startswith("#") or "=" not in line:
            continue
        # Hỗ trợ cú pháp shell có tiền tố 'export '.
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        # Chỉ tách ở dấu '=' đầu tiên để giữ nguyên dấu '=' trong giá trị (ví dụ token/URL).
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        # Gỡ cặp ngoặc đơn hoặc ngoặc kép trùng nhau bao quanh giá trị.
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
            val = val[1:-1]
        parsed[key] = val
    return parsed


def _read_env_file_dict(path: Path) -> dict[str, str]:
    """Đọc toàn bộ cặp `key=value` từ tệp `.env`.

    Ưu tiên dùng `python-dotenv`; nếu thiếu thư viện thì fallback sang bộ parser thủ công.

    Args:
        path: Đường dẫn tệp `.env`.

    Returns:
        Từ điển biến môi trường đã chuẩn hóa khóa và loại bỏ giá trị `None`.
    """
    try:
        from dotenv import dotenv_values

        raw_map = dotenv_values(path, encoding="utf-8")
        # Chỉ giữ entry có khóa hợp lệ và giá trị khác None.
        return {
            str(k).strip(): str(v)
            for k, v in raw_map.items()
            if k and v is not None
        }
    except ImportError:
        # Fallback khi môi trường chưa cài python-dotenv.
        return _parse_env_file_dict(path)


def load_project_env(
    env_path: str | Path | None = None,
    override: bool = False,
) -> Path | None:
    """Tìm và nạp/cập nhật biến môi trường từ tệp `.env` (hỗ trợ hot-reload trong Jupyter).

    Args:
        env_path: Đường dẫn tệp `.env` chỉ định rõ; để `None` sẽ dò thư mục hiện tại rồi thư mục gốc dự án.
        override: Nếu `True`, ghi đè cả biến môi trường đặt sẵn từ shell bên ngoài.

    Returns:
        Đường dẫn tuyệt đối tới tệp `.env` đã nạp, hoặc `None` nếu không tìm thấy tệp.
    """
    candidates: list[Path] = []
    # Nếu người gọi truyền đường dẫn rõ ràng thì chỉ kiểm tra tệp đó.
    if env_path is not None and str(env_path).strip():
        candidates.append(Path(env_path))
    else:
        # Thứ tự ưu tiên: thư mục làm việc hiện tại -> thư mục gốc repo (cách file này 2 cấp).
        candidates.append(Path.cwd() / ".env")
        candidates.append(Path(__file__).resolve().parents[2] / ".env")

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        # Tránh đọc lặp cùng một tệp khi cwd trùng thư mục gốc repo.
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.is_file():
            continue
        env_map = _read_env_file_dict(resolved)
        # Xóa khỏi os.environ các key cũ do .env quản lý nhưng nay đã bị gỡ khỏi tệp.
        for stale_key in list(_DOTENV_MANAGED_KEYS):
            if stale_key not in env_map:
                os.environ.pop(stale_key, None)
                _DOTENV_MANAGED_KEYS.discard(stale_key)
        # Cập nhật biến môi trường nếu cho phép ghi đè, chưa tồn tại hoặc từng nạp từ .env.
        for key, val in env_map.items():
            if override or key not in os.environ or key in _DOTENV_MANAGED_KEYS:
                os.environ[key] = val
                _DOTENV_MANAGED_KEYS.add(key)
        return resolved
    return None


def _clean_api_key(raw: str | None) -> str:
    """Làm sạch chuỗi API key và loại bỏ giá trị placeholder mẫu.

    Args:
        raw: Chuỗi API key thô từ tham số hoặc biến môi trường.

    Returns:
        API key đã bỏ khoảng trắng hai đầu, hoặc chuỗi rỗng nếu trống/là placeholder.
    """
    val = (raw or "").strip()
    # Coi chuỗi rỗng hoặc placeholder mẫu như chưa cấu hình key.
    if not val or val.lower() in _API_KEY_PLACEHOLDERS:
        return ""
    return val


def resolve_gemini_api_key(
    api_key: str | None = None,
    env_path: str | Path | None = None,
) -> str:
    """Lấy `GEMINI_API_KEY` từ tham số truyền vào, biến môi trường hoặc tệp `.env`.

    Args:
        api_key: Key truyền trực tiếp (ưu tiên cao nhất).
        env_path: Đường dẫn tệp `.env` tùy chọn khi cần nạp lại môi trường.

    Returns:
        API key hợp lệ đầu tiên tìm được, hoặc chuỗi rỗng nếu thiếu.
    """
    explicit = _clean_api_key(api_key)
    # Trả ngay nếu người gọi đã cung cấp key hợp lệ.
    if explicit:
        return explicit

    # Nạp tệp .env (không ghi đè biến shell) rồi kiểm tra cả GEMINI_API_KEY lẫn GOOGLE_API_KEY.
    load_project_env(env_path=env_path, override=False)
    return _clean_api_key(os.getenv("GEMINI_API_KEY")) or _clean_api_key(
        os.getenv("GOOGLE_API_KEY")
    )


def format_ai_display_name(provider: str, model_name: str) -> str:
    """Tạo tên hiển thị ngắn gọn cho model AI đang hoạt động (`local` hoặc `google`).

    Args:
        provider: Nhà cung cấp hiện tại (`'local'` hoặc `'google'`).
        model_name: Mã model thô (có thể kèm tiền tố `'models/'`).

    Returns:
        Tên model dễ đọc kèm nhãn nguồn chạy, ví dụ `'Gemma 4 E2B (Local)'`.
    """
    prov = (provider or "local").strip().lower()
    raw = (model_name or "").strip()
    # Bỏ tiền tố 'models/' do Gemini API trả về.
    if raw.startswith("models/"):
        raw = raw[len("models/") :]

    if prov == "local":
        # Chuẩn hóa tên dòng model Gemma 4 E2B cục bộ thành nhãn thân thiện.
        if not raw or "gemma4-e2b" in raw.lower():
            return "Gemma 4 E2B (Local)"
        return f"{raw} (Local)"

    # Với nhánh Google API, mặc định dùng model Gemini chính nếu thiếu tên.
    if not raw:
        raw = DEFAULT_GEMINI_MODEL
    if raw.lower().startswith("gemini-"):
        # Tách mã 'gemini-2.5-flash' thành từng token, giữ nguyên số phiên bản và viết hoa phần chữ.
        parts = [p for p in raw.split("-") if p]
        pretty_parts: list[str] = []
        for idx, tok in enumerate(parts):
            if idx == 0:
                pretty_parts.append("Gemini")
            elif tok.replace(".", "", 1).isdigit():
                pretty_parts.append(tok)
            else:
                pretty_parts.append(tok.capitalize())
        return f"{' '.join(pretty_parts)} (Google API)"
    return f"{raw} (Google API)"


class LLMClient:
    """Client tự dò nhà cung cấp LLM: ưu tiên Ollama cục bộ, fallback sang Google Gemini API."""

    def __init__(
        self,
        ollama_url: str | None = None,
        ollama_model: str | None = None,
        gemini_model: str | None = None,
        gemini_api_key: str | None = None,
        model_name: str | None = None,
        temperature: float = 0.1,
        num_ctx: int = 16384,
        repeat_penalty: float = 1.05,
        timeout: int = 180,
        max_retries: int = 4,
        env_path: str | Path | None = None,
        gemini_fallback_models: Sequence[str] | None = None,
    ) -> None:
        """Khởi tạo cấu hình kết nối, trạng thái dò provider và HTTP session theo thread.

        Args:
            ollama_url: URL máy chủ Ollama; mặc định đọc `OLLAMA_URL` hoặc `localhost:11434`.
            ollama_model: Tên model Ollama cục bộ.
            gemini_model: Tên model Gemini ưu tiên khi fallback lên Google API.
            gemini_api_key: API key truyền trực tiếp nếu không lấy từ `.env`/môi trường.
            model_name: Bí danh cũ ghi đè `ollama_model` để tương thích ngược.
            temperature: Nhiệt độ sinh token.
            num_ctx: Kích thước context window tối thiểu 2048 cho Ollama.
            repeat_penalty: Hệ số phạt lặp token của Ollama.
            timeout: Thời gian chờ mỗi HTTP request (giây, tối thiểu 5).
            max_retries: Số lần thử lại tối đa cho mỗi model Gemini khi gặp lỗi tạm thời.
            env_path: Đường dẫn tệp `.env` tùy chọn.
            gemini_fallback_models: Chuỗi model Gemini dự phòng khi model chính lỗi/404.
        """
        # Lưu đường dẫn .env và nạp biến môi trường trước khi đọc cấu hình mặc định.
        self.env_path = env_path
        load_project_env(env_path=env_path, override=False)

        # Trạng thái chọn provider, thông tin fallback và khóa bảo vệ khi cập nhật đa luồng.
        self.active_provider: str = "local"
        self.fallback_used: bool = False
        self.fallback_reason: str = ""
        self._resolved: bool = False
        self._ready_checked: bool = False
        self._last_ready_result: tuple[bool, str] = (False, "")
        self._state_lock = threading.Lock()
        # Gắn Session riêng cho thread khởi tạo và tạo bản sao riêng cho các worker thread khác.
        self._init_thread_id = threading.get_ident()
        self._thread_local = threading.local()
        self._session = self._create_session()
        self._thread_local.session = self._session

        # Xác định URL và model theo thứ tự: tham số truyền vào -> biến môi trường -> hằng mặc định.
        self.ollama_url = (
            (ollama_url or "").strip()
            or (os.getenv("OLLAMA_URL") or "").strip()
            or DEFAULT_OLLAMA_URL
        ).rstrip("/")
        self.ollama_model = (
            (model_name or "").strip()
            or (ollama_model or "").strip()
            or (os.getenv("OLLAMA_MODEL") or "").strip()
            or DEFAULT_OLLAMA_MODEL
        )
        self.gemini_model = (
            (gemini_model or "").strip()
            or (os.getenv("GEMINI_MODEL") or "").strip()
            or DEFAULT_GEMINI_MODEL
        )
        # Nạp danh sách model Gemini dự phòng từ tham số, biến môi trường phân tách dấu phẩy, hoặc mặc định.
        if gemini_fallback_models is not None:
            raw_fallbacks = [str(m).strip() for m in gemini_fallback_models if str(m).strip()]
        else:
            env_fallbacks = (os.getenv("GEMINI_FALLBACK_MODELS") or "").strip()
            if env_fallbacks:
                raw_fallbacks = [m.strip() for m in env_fallbacks.split(",") if m.strip()]
            else:
                raw_fallbacks = list(DEFAULT_GEMINI_FALLBACK_MODELS)
        self.gemini_fallback_models: list[str] = raw_fallbacks

        # Làm sạch API key tường minh và chặn biên an toàn cho các siêu tham số suy luận.
        self._explicit_api_key = _clean_api_key(gemini_api_key)
        self.temperature = float(temperature)
        self.num_ctx = max(2048, int(num_ctx))
        self.repeat_penalty = float(repeat_penalty)
        self.timeout = max(5, int(timeout))
        self.max_retries = max(0, int(max_retries))

    @staticmethod
    def _create_session() -> requests.Session:
        """Tạo `requests.Session` có gắn HTTPAdapter hỗ trợ connection pool.

        Returns:
            Đối tượng `requests.Session` cấu hình sẵn pool cho HTTP và HTTPS.
        """
        session = requests.Session()
        # Tái sử dụng kết nối TCP giữa các request cùng host để giảm độ trễ bắt tay.
        adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session

    def _get_session(self) -> requests.Session:
        """Trả về `requests.Session` riêng theo từng thread để tránh tranh chấp trạng thái.

        Returns:
            `requests.Session` gắn với thread hiện tại.
        """
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            # Dùng lại self._session cho thread gốc, còn thread phụ tạo Session độc lập.
            if threading.get_ident() == self._init_thread_id and self._session is not None:
                sess = self._session
            else:
                sess = self._create_session()
            self._thread_local.session = sess
        return sess

    def _candidate_gemini_models(self) -> list[str]:
        """Tạo danh sách model Gemini không trùng lặp theo thứ tự ưu tiên.

        Returns:
            Danh sách mã model (đã bỏ tiền tố `'models/'`), đứng đầu là model cấu hình.
        """
        candidates: list[str] = []
        seen: set[str] = set()
        # Ghép model chính với chuỗi fallback và giữ lần xuất hiện đầu tiên.
        for raw in [self.gemini_model, *self.gemini_fallback_models]:
            model_id = (raw or "").strip().removeprefix("models/")
            if model_id and model_id not in seen:
                seen.add(model_id)
                candidates.append(model_id)
        return candidates

    def _list_available_gemini_flash_models(
        self,
        key: str,
        timeout: float = 5.0,
        limit: int = 5,
    ) -> list[str]:
        """Lấy nhanh các model Flash hỗ trợ `generateContent` trên API key hiện tại.

        Dùng để gợi ý model thay thế khi toàn bộ danh sách mặc định đều trả 404.

        Args:
            key: Google Gemini API key.
            timeout: Thời gian chờ truy vấn danh sách model (giây).
            limit: Số lượng model gợi ý lấy tối đa.

        Returns:
            Danh sách mã model Flash khả dụng, hoặc list rỗng nếu truy vấn lỗi.
        """
        try:
            resp = self._get_session().get(
                f"{DEFAULT_GEMINI_API_BASE}/models",
                headers={"x-goog-api-key": key},
                timeout=timeout,
            )
            if resp.status_code != 200:
                return []
            models_data = resp.json().get("models") or []
            flash_models: list[str] = []
            # Chỉ lọc model dạng dict có hỗ trợ generateContent và tên chứa 'flash'.
            for entry in models_data:
                if not isinstance(entry, dict):
                    continue
                methods = entry.get("supportedGenerationMethods") or []
                name = str(entry.get("name") or "").removeprefix("models/").strip()
                if "generateContent" in methods and "flash" in name.lower() and name:
                    flash_models.append(name)
                    if len(flash_models) >= limit:
                        break
            return flash_models
        except Exception:
            # Gợi ý là best-effort nên nuốt lỗi mạng để không che thông báo 404 chính.
            return []

    @property
    def model_name(self) -> str:
        """Trả về mã model tương ứng với provider đang hoạt động."""
        return self.ollama_model if self.active_provider == "local" else self.gemini_model

    @property
    def display_name(self) -> str:
        """Trả về tên model thân thiện kèm nhãn nguồn chạy."""
        return format_ai_display_name(self.active_provider, self.model_name)

    @property
    def api_key(self) -> str:
        """Trả về API key tường minh nếu có, ngược lại đọc lại từ môi trường/`.env`."""
        if self._explicit_api_key:
            return self._explicit_api_key
        return resolve_gemini_api_key(env_path=self.env_path)

    def check_ready(self, timeout: float = 6.0, force: bool = False) -> tuple[bool, str]:
        """Dò Ollama cục bộ trước; nếu không sẵn sàng thì tự chuyển sang Google Gemini API.

        Args:
            timeout: Thời gian chờ kiểm tra Google API (riêng probe Ollama bị chặn ở 1.5s).
            force: Nếu `True`, bỏ qua cache kết quả kiểm tra trước đó.

        Returns:
            Bộ `(sẵn_sàng, thông_báo)` phản ánh provider đang dùng hoặc lỗi chi tiết.
        """
        # Trả lại kết quả cache nếu đã kiểm tra và không yêu cầu dò lại.
        if self._ready_checked and not force:
            return self._last_ready_result

        # Giới hạn thời gian dò local ở 1.5s để tránh treo lâu khi container Ollama tắt.
        local_ok, local_reason = self._check_ollama_ready(timeout=min(timeout, 1.5))
        if local_ok:
            self.active_provider = "local"
            self.fallback_used = False
            self.fallback_reason = ""
            self._resolved = True
            self._last_ready_result = (True, "OK")
            self._ready_checked = True
            return self._last_ready_result

        # Local không khả dụng -> kiểm tra tiếp Google Gemini API làm phương án fallback.
        google_ok, google_reason = self._check_gemini_ready(timeout=timeout)
        if google_ok:
            self.active_provider = "google"
            self.fallback_used = True
            self.fallback_reason = local_reason
            self._resolved = True
            self._last_ready_result = (
                True,
                f"Không kết nối được Local Ollama -> tự động chuyển sang {self.display_name}.",
            )
            self._ready_checked = True
            return self._last_ready_result

        # Cả hai provider đều lỗi -> gộp lý do từ cả hai nhánh để người dùng chẩn đoán.
        self._resolved = False
        self._last_ready_result = (
            False,
            "Không kết nối được cả Local Ollama lẫn Google API. "
            f"[Local]: {local_reason} | [Google API]: {google_reason}",
        )
        self._ready_checked = True
        return self._last_ready_result

    def _check_ollama_ready(self, timeout: float = 1.5) -> tuple[bool, str]:
        """Kiểm tra máy chủ Ollama có phản hồi và đã kéo đúng model cấu hình chưa.

        Args:
            timeout: Thời gian chờ HTTP probe (bị giới hạn trần ở 1.5s).

        Returns:
            Bộ `(sẵn_sàng, thông_báo)`.
        """
        probe_timeout = min(float(timeout), 1.5)
        try:
            # Gọi endpoint /api/tags để kiểm tra kết nối đồng thời lấy danh sách model đã cài.
            resp = self._get_session().get(
                f"{self.ollama_url}/api/tags", timeout=probe_timeout
            )
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            return (
                False,
                f"Không kết nối được Ollama tại {self.ollama_url} ({exc}).",
            )

        # Trích danh sách tên model hợp lệ từ trường 'models'.
        models_raw = payload.get("models") if isinstance(payload, dict) else []
        available = [
            str(m.get("name", "")).strip()
            for m in (models_raw or [])
            if isinstance(m, dict) and str(m.get("name", "")).strip()
        ]
        target = self.ollama_model.strip()
        # Nếu người dùng ghi rõ tag (ví dụ ':latest') thì so khớp chính xác; ngược lại so khớp theo tên gốc.
        if ":" in target:
            matched = target in available
        else:
            matched = target in available or any(
                m.split(":", 1)[0] == target for m in available
            )

        if not matched:
            avail_text = ", ".join(available) if available else "(trống)"
            return (
                False,
                f"Ollama đang chạy tại {self.ollama_url} nhưng chưa có model '{self.ollama_model}' "
                f"(hiện có: {avail_text}).",
            )
        return (True, "OK")

    def _check_gemini_ready(self, timeout: float = 6.0) -> tuple[bool, str]:
        """Xác thực `GEMINI_API_KEY` và tìm model Gemini đầu tiên còn khả dụng.

        Args:
            timeout: Thời gian chờ cho từng request metadata model (giây).

        Returns:
            Bộ `(sẵn_sàng, thông_báo)`; cập nhật `self.gemini_model` nếu phải chuyển sang model dự phòng.
        """
        key = self.api_key
        # Dừng sớm nếu chưa cấu hình API key.
        if not key:
            return (
                False,
                "Chưa cấu hình GEMINI_API_KEY trong tệp .env (hoặc biến môi trường).",
            )

        candidates = self._candidate_gemini_models()
        primary_id = candidates[0] if candidates else DEFAULT_GEMINI_MODEL
        last_404_msg = ""

        # Duyệt lần lượt model chính rồi các model fallback để tìm model tồn tại trên API key.
        for idx, model_id in enumerate(candidates):
            url = f"{DEFAULT_GEMINI_API_BASE}/models/{model_id}"
            try:
                resp = self._get_session().get(
                    url,
                    headers={"x-goog-api-key": key},
                    timeout=timeout,
                )
            except requests.exceptions.RequestException as exc:
                return (
                    False,
                    f"Không kết nối được tới Google Gemini API ({exc}).",
                )

            if resp.status_code == 200:
                # Nếu model đầu tiên trả 404 và model dự phòng hợp lệ thì ghi nhận chuyển đổi.
                if idx > 0:
                    print(
                        f"[Auto AI — Fallback] Model '{primary_id}' không tồn tại (HTTP 404) "
                        f"-> tự động chuyển sang '{model_id}'."
                    )
                    self.gemini_model = model_id
                return (True, "OK")
            # Lỗi xác thực/quyền (400/401/403) dừng ngay vì đổi tên model cũng không xử lý được.
            if resp.status_code in {400, 401, 403}:
                return (
                    False,
                    f"Google Gemini API từ chối xác thực (HTTP {resp.status_code}). "
                    "Vui lòng kiểm tra lại GEMINI_API_KEY trong tệp .env.",
                )
            # Riêng 404 tiếp tục thử model kế tiếp trong danh sách dự phòng.
            if resp.status_code == 404:
                last_404_msg = f"Không tìm thấy model '{model_id}' trên Google Gemini API (HTTP 404)."
                continue
            return (
                False,
                f"Google Gemini API trả về HTTP {resp.status_code}: {resp.text[:200]}",
            )

        # Khi mọi ứng viên đều 404, truy vấn thêm danh sách Flash khả dụng để gợi ý trong thông báo lỗi.
        suggestions = self._list_available_gemini_flash_models(key=key, timeout=min(timeout, 5.0))
        if suggestions:
            return (
                False,
                f"{last_404_msg} Các model Flash khả dụng hiện tại: {', '.join(suggestions)}.",
            )
        return (False, last_404_msg or "Không tìm thấy model Gemini hợp lệ.")

    def chat_json_text(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        think: bool = False,
    ) -> str:
        """Gửi hội thoại và trả về chuỗi JSON tuân thủ schema từ provider đang hoạt động.

        Nếu đang dùng Ollama cục bộ mà mất kết nối giữa chừng, tự động dò và chuyển sang Google API.

        Args:
            messages: Danh sách message theo định dạng `role`, `content` (và tùy chọn `images` base64).
            schema: JSON Schema ràng buộc cấu trúc đầu ra.
            think: Bật/tắt chế độ suy luận nội bộ (thinking) của model nếu hỗ trợ.

        Returns:
            Chuỗi JSON do LLM trả về.
        """
        # Chưa xác định provider thì chạy dò tự động một lần trước khi gọi API.
        if not self._resolved:
            ok, msg = self.check_ready()
            if not ok:
                raise ConnectionError(msg)
            if self.fallback_used:
                print(f"[Auto AI] {msg}")

        if self.active_provider == "local":
            try:
                return self._call_ollama_chat(messages=messages, schema=schema, think=think)
            except ConnectionError as exc:
                # Local sập giữa chừng -> thử chuyển sang Google Gemini API nếu cấu hình hợp lệ.
                g_ok, _ = self._check_gemini_ready()
                if g_ok:
                    self.active_provider = "google"
                    self.fallback_used = True
                    self.fallback_reason = str(exc)
                    self._resolved = True
                    self._ready_checked = True
                    self._last_ready_result = (
                        True,
                        f"Mất kết nối Local Ollama -> tự động chuyển sang {self.display_name}.",
                    )
                    print(
                        f"[Auto AI] Mất kết nối Local Ollama -> tự động chuyển sang {self.display_name}."
                    )
                    return self._call_gemini_generate(
                        messages=messages, schema=schema, think=think
                    )
                raise
        return self._call_gemini_generate(messages=messages, schema=schema, think=think)

    def _call_ollama_chat(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        think: bool = False,
    ) -> str:
        """Gọi endpoint `/api/chat` của Ollama với ràng buộc JSON Schema.

        Args:
            messages: Danh sách message gửi tới Ollama (hỗ trợ trường `images` base64).
            schema: JSON Schema đặt vào trường `format` để ép đầu ra có cấu trúc.
            think: Cờ bật/tắt thinking tokens trên Ollama.

        Returns:
            Nội dung văn bản (JSON string) ở `message.content`.
        """
        # Đóng gói payload tắt stream để nhận trọn một JSON phản hồi duy nhất.
        payload = {
            "model": self.ollama_model,
            "stream": False,
            "think": think,
            "format": schema,
            "options": {
                "temperature": self.temperature,
                "top_p": 0.9,
                "num_ctx": self.num_ctx,
                "repeat_penalty": self.repeat_penalty,
            },
            "messages": messages,
        }

        try:
            resp = self._get_session().post(
                f"{self.ollama_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.exceptions.ConnectionError as exc:
            # Tách ConnectionError để tầng gọi (chat_json_text) biết có thể fallback sang Gemini.
            raise ConnectionError(
                f"Không kết nối được tới Ollama tại {self.ollama_url}. "
                "Hãy kiểm tra container Docker `gemma4-e2b` đã khởi động chưa "
                "(chạy `docker compose up -d` trong thư mục AI_Local/gemma4-e2b)."
            ) from exc
        except requests.exceptions.HTTPError as exc:
            detail = exc.response.text if exc.response is not None else str(exc)
            raise RuntimeError(
                f"Ollama trả về lỗi khi phân tích với model `{self.ollama_model}`: {detail}"
            ) from exc

        return str(resp.json().get("message", {}).get("content", "") or "")

    @staticmethod
    def _build_gemini_payload(
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        model_name: str,
        temperature: float,
        think: bool,
    ) -> dict[str, Any]:
        """Chuyển đổi danh sách message kiểu Ollama sang payload chuẩn của Gemini `generateContent`.

        Tách riêng `systemInstruction`, đổi vai trò `assistant` sang `model` và gắn ảnh base64
        dưới dạng `inlineData` (`image/jpeg`).

        Args:
            messages: Danh sách message đầu vào.
            schema: JSON Schema đưa vào `responseJsonSchema`.
            model_name: Tên model Gemini đích để quyết định cấu hình `thinkingConfig`.
            temperature: Nhiệt độ sinh token.
            think: Cờ bật/tắt thinking budget (áp dụng cho dòng Gemini 2.5).

        Returns:
            Từ điển request body cho Gemini REST API.
        """
        system_texts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            text = str(msg.get("content", "") or "")
            images = msg.get("images") or []

            # Gom toàn bộ system message vào systemInstruction thay vì đưa vào mảng contents.
            if role == "system":
                if text.strip():
                    system_texts.append(text.strip())
                continue

            parts: list[dict[str, Any]] = []
            if text:
                parts.append({"text": text})
            # Đính kèm ảnh base64 (nếu có) theo định dạng inlineData của Gemini.
            for b64 in images:
                if b64:
                    parts.append(
                        {
                            "inlineData": {
                                "mimeType": "image/jpeg",
                                "data": str(b64),
                            }
                        }
                    )
            if parts:
                gemini_role = "model" if role in {"assistant", "model"} else "user"
                contents.append({"role": gemini_role, "parts": parts})

        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "topP": 0.9,
            "responseMimeType": "application/json",
            "responseJsonSchema": schema,
        }
        # Tắt thinking budget cho Gemini 2.5 khi không cần suy luận sâu để giảm độ trễ và token.
        if not think and "2.5" in model_name:
            generation_config["thinkingConfig"] = {"thinkingBudget": 0}

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        # Ghép nhiều system message bằng dòng trống nếu tồn tại.
        if system_texts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_texts)}]
            }
        return payload

    def _call_gemini_generate(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        think: bool = False,
    ) -> str:
        """Gọi Google Gemini API với cơ chế retry và xoay vòng model dự phòng.

        Args:
            messages: Danh sách message đầu vào (văn bản và tùy chọn ảnh base64).
            schema: JSON Schema ràng buộc phản hồi.
            think: Cờ bật/tắt thinking budget.

        Returns:
            Chuỗi JSON đã ghép từ các `part` văn bản không phải suy luận nội bộ (`thought`).
        """
        key = self.api_key
        if not key:
            raise RuntimeError(
                "Chưa cấu hình GEMINI_API_KEY trong tệp .env (hoặc biến môi trường)."
            )

        candidates = self._candidate_gemini_models()
        initial_model_id = candidates[0] if candidates else DEFAULT_GEMINI_MODEL
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        }

        attempt_errors: list[str] = []
        resp: requests.Response | None = None
        selected_model_id = initial_model_id

        # Vòng ngoài: xoay vòng từng model ứng viên khi model trước lỗi thuộc nhóm fallback.
        for cand_idx, model_id in enumerate(candidates):
            url = f"{DEFAULT_GEMINI_API_BASE}/models/{model_id}:generateContent"
            payload = self._build_gemini_payload(
                messages=messages,
                schema=schema,
                model_name=model_id,
                temperature=self.temperature,
                think=think,
            )
            # Model đầu thử tối đa 2 lần retry, các model dự phòng thử tối đa 1 lần để giảm chờ đợi.
            max_model_retries = min(self.max_retries, 2 if cand_idx == 0 else 1)
            model_fail_reason = ""
            can_fallback = False

            # Vòng trong: thử lại cùng model khi timeout, lỗi mạng hoặc HTTP 429/5xx.
            for attempt in range(max_model_retries + 1):
                try:
                    resp = self._get_session().post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout,
                    )
                except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                    model_fail_reason = str(exc)
                    # Backoff lũy thừa chặn trần 8 giây giữa các lần thử lại.
                    if attempt < max_model_retries:
                        time.sleep(min(8.0, float(2**attempt)))
                        continue
                    can_fallback = True
                    resp = None
                    break

                if resp.status_code == 200:
                    selected_model_id = model_id
                    break

                # Với mã 429/5xx còn lượt retry, ưu tiên header Retry-After nếu máy chủ trả về.
                if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < max_model_retries:
                    retry_after = resp.headers.get("Retry-After", "").strip()
                    delay = min(8.0, float(2**attempt))
                    if retry_after:
                        try:
                            delay = min(8.0, max(1.0, float(retry_after)))
                        except ValueError:
                            pass
                    time.sleep(delay)
                    continue

                detail = resp.text[:300] if resp.text else f"HTTP {resp.status_code}"
                # Mã 404/429/5xx sau khi hết retry thì cho phép chuyển sang model dự phòng kế tiếp.
                if resp.status_code in _FALLBACKABLE_STATUS_CODES:
                    model_fail_reason = f"HTTP {resp.status_code}: {detail}"
                    can_fallback = True
                    resp = None
                    break

                # Lỗi không phục hồi được (ví dụ 400 payload sai, 401/403 key lỗi) thì ném ngoại lệ ngay.
                raise RuntimeError(
                    f"Google Gemini API trả về lỗi HTTP {resp.status_code} "
                    f"với model `{model_id}`: {detail}"
                )

            if resp is not None and resp.status_code == 200:
                # Khóa khi cập nhật self.gemini_model để an toàn khi nhiều luồng chạy song song.
                if selected_model_id != initial_model_id:
                    with self._state_lock:
                        self.gemini_model = selected_model_id
                break

            if can_fallback:
                attempt_errors.append(f"{model_id} ({model_fail_reason})")
                if cand_idx + 1 < len(candidates):
                    next_model = candidates[cand_idx + 1]
                    short_reason = (model_fail_reason or "error").splitlines()[0][:120]
                    print(
                        f"[Auto AI — Fallback] Model '{model_id}' quá tải/lỗi ({short_reason}) "
                        f"-> tự động chuyển sang '{next_model}'..."
                    )
                continue

        # Không có model nào trả HTTP 200 -> báo lỗi tổng hợp mọi lần thử.
        if resp is None or resp.status_code != 200:
            tried_summary = " | ".join(attempt_errors) if attempt_errors else initial_model_id
            raise RuntimeError(
                f"Tất cả model Google Gemini đều thất bại ({tried_summary})."
            )

        data = resp.json()
        candidates_out = data.get("candidates") or []
        if not candidates_out:
            # Thiếu candidates thường do bộ lọc an toàn; kèm promptFeedback để chẩn đoán.
            feedback = data.get("promptFeedback") or {}
            raise RuntimeError(
                f"Google Gemini API không trả về candidates cho model `{selected_model_id}`: {feedback}"
            )

        content = candidates_out[0].get("content") or {}
        parts = content.get("parts") or []
        # Bỏ qua các phần suy luận nội bộ ('thought') và chỉ ghép text trả lời chính.
        text_chunks = [
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, dict) and not part.get("thought") and part.get("text")
        ]
        result = "".join(text_chunks).strip()
        if not result:
            finish_reason = candidates_out[0].get("finishReason", "UNKNOWN")
            raise RuntimeError(
                f"Google Gemini API trả về nội dung rỗng (finishReason={finish_reason})."
            )
        return result

    def unload_local_model(self) -> None:
        """Giải phóng model cục bộ khỏi VRAM của Ollama (bỏ qua khi đang dùng Google API)."""
        if self.active_provider != "local":
            return
        try:
            # Gửi keep_alive=0 yêu cầu Ollama dỡ model khỏi bộ nhớ ngay lập tức.
            self._get_session().post(
                f"{self.ollama_url}/api/chat",
                json={"model": self.ollama_model, "keep_alive": 0},
                timeout=15,
            )
        except requests.RequestException:
            # Lỗi khi dỡ model không làm hỏng kết quả phân tích đã hoàn tất.
            pass
