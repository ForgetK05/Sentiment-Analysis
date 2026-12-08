from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Sequence

import requests
from requests.adapters import HTTPAdapter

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

_API_KEY_PLACEHOLDERS = {
    "your_google_ai_studio_api_key_here",
    "your_gemini_api_key_here",
    "your_api_key_here",
}
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_FALLBACKABLE_STATUS_CODES = {404, 429, 500, 502, 503, 504}
_DOTENV_MANAGED_KEYS: set[str] = set()


def _parse_env_file_dict(path: Path) -> dict[str, str]:
    """Đọc tệp .env tối giản khi môi trường chưa cài python-dotenv."""
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
            val = val[1:-1]
        parsed[key] = val
    return parsed


def _read_env_file_dict(path: Path) -> dict[str, str]:
    """Đọc toàn bộ cặp key=value từ tệp .env."""
    try:
        from dotenv import dotenv_values

        raw_map = dotenv_values(path, encoding="utf-8")
        return {
            str(k).strip(): str(v)
            for k, v in raw_map.items()
            if k and v is not None
        }
    except ImportError:
        return _parse_env_file_dict(path)


def load_project_env(
    env_path: str | Path | None = None,
    override: bool = False,
) -> Path | None:
    """Tìm và nạp/cập nhật biến môi trường từ tệp .env (hỗ trợ hot-reload trong Jupyter)."""
    candidates: list[Path] = []
    if env_path is not None and str(env_path).strip():
        candidates.append(Path(env_path))
    else:
        candidates.append(Path.cwd() / ".env")
        candidates.append(Path(__file__).resolve().parents[2] / ".env")

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if not resolved.is_file():
            continue
        env_map = _read_env_file_dict(resolved)
        for stale_key in list(_DOTENV_MANAGED_KEYS):
            if stale_key not in env_map:
                os.environ.pop(stale_key, None)
                _DOTENV_MANAGED_KEYS.discard(stale_key)
        for key, val in env_map.items():
            if override or key not in os.environ or key in _DOTENV_MANAGED_KEYS:
                os.environ[key] = val
                _DOTENV_MANAGED_KEYS.add(key)
        return resolved
    return None


def _clean_api_key(raw: str | None) -> str:
    val = (raw or "").strip()
    if not val or val.lower() in _API_KEY_PLACEHOLDERS:
        return ""
    return val


def resolve_gemini_api_key(
    api_key: str | None = None,
    env_path: str | Path | None = None,
) -> str:
    """Lấy GEMINI_API_KEY từ tham số truyền vào, biến môi trường hoặc tệp .env."""
    explicit = _clean_api_key(api_key)
    if explicit:
        return explicit

    load_project_env(env_path=env_path, override=False)
    return _clean_api_key(os.getenv("GEMINI_API_KEY")) or _clean_api_key(
        os.getenv("GOOGLE_API_KEY")
    )


def format_ai_display_name(provider: str, model_name: str) -> str:
    """Tạo tên hiển thị thân thiện cho model AI đang hoạt động ('local' hoặc 'google')."""
    prov = (provider or "local").strip().lower()
    raw = (model_name or "").strip()
    if raw.startswith("models/"):
        raw = raw[len("models/") :]

    if prov == "local":
        if not raw or "gemma4-e2b" in raw.lower():
            return "Gemma 4 E2B (Local)"
        return f"{raw} (Local)"

    if not raw:
        raw = DEFAULT_GEMINI_MODEL
    if raw.lower().startswith("gemini-"):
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
    """Client tự động nhận diện: ưu tiên Local Gemma 4 (Ollama), tự chuyển sang Google Gemini API nếu Local tắt."""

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
        self.env_path = env_path
        load_project_env(env_path=env_path, override=False)

        self.active_provider: str = "local"
        self.fallback_used: bool = False
        self.fallback_reason: str = ""
        self._resolved: bool = False
        self._ready_checked: bool = False
        self._last_ready_result: tuple[bool, str] = (False, "")
        self._state_lock = threading.Lock()
        self._init_thread_id = threading.get_ident()
        self._thread_local = threading.local()
        self._session = self._create_session()
        self._thread_local.session = self._session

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
        if gemini_fallback_models is not None:
            raw_fallbacks = [str(m).strip() for m in gemini_fallback_models if str(m).strip()]
        else:
            env_fallbacks = (os.getenv("GEMINI_FALLBACK_MODELS") or "").strip()
            if env_fallbacks:
                raw_fallbacks = [m.strip() for m in env_fallbacks.split(",") if m.strip()]
            else:
                raw_fallbacks = list(DEFAULT_GEMINI_FALLBACK_MODELS)
        self.gemini_fallback_models: list[str] = raw_fallbacks

        self._explicit_api_key = _clean_api_key(gemini_api_key)
        self.temperature = float(temperature)
        self.num_ctx = max(2048, int(num_ctx))
        self.repeat_penalty = float(repeat_penalty)
        self.timeout = max(5, int(timeout))
        self.max_retries = max(0, int(max_retries))

    @staticmethod
    def _create_session() -> requests.Session:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session

    def _get_session(self) -> requests.Session:
        """Trả về requests.Session riêng theo từng thread với connection pooling."""
        sess = getattr(self._thread_local, "session", None)
        if sess is None:
            if threading.get_ident() == self._init_thread_id and self._session is not None:
                sess = self._session
            else:
                sess = self._create_session()
            self._thread_local.session = sess
        return sess

    def _candidate_gemini_models(self) -> list[str]:
        """Trả về danh sách model Gemini không trùng lặp, ưu tiên model cấu hình rồi đến fallback."""
        candidates: list[str] = []
        seen: set[str] = set()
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
        """Lấy nhanh danh sách model Flash hỗ trợ generateContent trên API key (best-effort)."""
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
            return []

    @property
    def model_name(self) -> str:
        return self.ollama_model if self.active_provider == "local" else self.gemini_model

    @property
    def display_name(self) -> str:
        return format_ai_display_name(self.active_provider, self.model_name)

    @property
    def api_key(self) -> str:
        if self._explicit_api_key:
            return self._explicit_api_key
        return resolve_gemini_api_key(env_path=self.env_path)

    def check_ready(self, timeout: float = 6.0, force: bool = False) -> tuple[bool, str]:
        """Tự động kiểm tra Local Ollama trước; nếu không sẵn sàng thì tự chuyển sang Google API."""
        if self._ready_checked and not force:
            return self._last_ready_result

        local_ok, local_reason = self._check_ollama_ready(timeout=min(timeout, 1.5))
        if local_ok:
            self.active_provider = "local"
            self.fallback_used = False
            self.fallback_reason = ""
            self._resolved = True
            self._last_ready_result = (True, "OK")
            self._ready_checked = True
            return self._last_ready_result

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

        self._resolved = False
        self._last_ready_result = (
            False,
            "Không kết nối được cả Local Ollama lẫn Google API. "
            f"[Local]: {local_reason} | [Google API]: {google_reason}",
        )
        self._ready_checked = True
        return self._last_ready_result

    def _check_ollama_ready(self, timeout: float = 1.5) -> tuple[bool, str]:
        probe_timeout = min(float(timeout), 1.5)
        try:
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

        models_raw = payload.get("models") if isinstance(payload, dict) else []
        available = [
            str(m.get("name", "")).strip()
            for m in (models_raw or [])
            if isinstance(m, dict) and str(m.get("name", "")).strip()
        ]
        target = self.ollama_model.strip()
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
        key = self.api_key
        if not key:
            return (
                False,
                "Chưa cấu hình GEMINI_API_KEY trong tệp .env (hoặc biến môi trường).",
            )

        candidates = self._candidate_gemini_models()
        primary_id = candidates[0] if candidates else DEFAULT_GEMINI_MODEL
        last_404_msg = ""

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
                if idx > 0:
                    print(
                        f"[Auto AI — Fallback] Model '{primary_id}' không tồn tại (HTTP 404) "
                        f"-> tự động chuyển sang '{model_id}'."
                    )
                    self.gemini_model = model_id
                return (True, "OK")
            if resp.status_code in {400, 401, 403}:
                return (
                    False,
                    f"Google Gemini API từ chối xác thực (HTTP {resp.status_code}). "
                    "Vui lòng kiểm tra lại GEMINI_API_KEY trong tệp .env.",
                )
            if resp.status_code == 404:
                last_404_msg = f"Không tìm thấy model '{model_id}' trên Google Gemini API (HTTP 404)."
                continue
            return (
                False,
                f"Google Gemini API trả về HTTP {resp.status_code}: {resp.text[:200]}",
            )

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
        """Gọi LLM trả về chuỗi JSON tuân thủ schema (tự nhận diện Local -> Google API)."""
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
        system_texts: list[str] = []
        contents: list[dict[str, Any]] = []

        for msg in messages:
            role = str(msg.get("role", "user")).strip().lower()
            text = str(msg.get("content", "") or "")
            images = msg.get("images") or []

            if role == "system":
                if text.strip():
                    system_texts.append(text.strip())
                continue

            parts: list[dict[str, Any]] = []
            if text:
                parts.append({"text": text})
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
        if not think and "2.5" in model_name:
            generation_config["thinkingConfig"] = {"thinkingBudget": 0}

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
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

        for cand_idx, model_id in enumerate(candidates):
            url = f"{DEFAULT_GEMINI_API_BASE}/models/{model_id}:generateContent"
            payload = self._build_gemini_payload(
                messages=messages,
                schema=schema,
                model_name=model_id,
                temperature=self.temperature,
                think=think,
            )
            max_model_retries = min(self.max_retries, 2 if cand_idx == 0 else 1)
            model_fail_reason = ""
            can_fallback = False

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
                    if attempt < max_model_retries:
                        time.sleep(min(8.0, float(2**attempt)))
                        continue
                    can_fallback = True
                    resp = None
                    break

                if resp.status_code == 200:
                    selected_model_id = model_id
                    break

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
                if resp.status_code in _FALLBACKABLE_STATUS_CODES:
                    model_fail_reason = f"HTTP {resp.status_code}: {detail}"
                    can_fallback = True
                    resp = None
                    break

                raise RuntimeError(
                    f"Google Gemini API trả về lỗi HTTP {resp.status_code} "
                    f"với model `{model_id}`: {detail}"
                )

            if resp is not None and resp.status_code == 200:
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

        if resp is None or resp.status_code != 200:
            tried_summary = " | ".join(attempt_errors) if attempt_errors else initial_model_id
            raise RuntimeError(
                f"Tất cả model Google Gemini đều thất bại ({tried_summary})."
            )

        data = resp.json()
        candidates_out = data.get("candidates") or []
        if not candidates_out:
            feedback = data.get("promptFeedback") or {}
            raise RuntimeError(
                f"Google Gemini API không trả về candidates cho model `{selected_model_id}`: {feedback}"
            )

        content = candidates_out[0].get("content") or {}
        parts = content.get("parts") or []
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
        """Giải phóng model local khỏi VRAM Ollama (bỏ qua khi đang dùng Google API)."""
        if self.active_provider != "local":
            return
        try:
            self._get_session().post(
                f"{self.ollama_url}/api/chat",
                json={"model": self.ollama_model, "keep_alive": 0},
                timeout=15,
            )
        except requests.RequestException:
            pass
