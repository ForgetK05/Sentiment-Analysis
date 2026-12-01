from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import requests

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "gemma4-e2b-opt"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

_API_KEY_PLACEHOLDERS = {
    "your_google_ai_studio_api_key_here",
    "your_gemini_api_key_here",
    "your_api_key_here",
}
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _parse_env_file_fallback(path: Path, override: bool = False) -> None:
    """Đọc file .env tối giản khi môi trường chưa cài python-dotenv."""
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
        if override or key not in os.environ:
            os.environ[key] = val


def load_project_env(
    env_path: str | Path | None = None,
    override: bool = False,
) -> Path | None:
    """Tìm và nạp biến môi trường từ tệp .env (nếu có)."""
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
        try:
            from dotenv import load_dotenv

            load_dotenv(resolved, override=override)
        except ImportError:
            _parse_env_file_fallback(resolved, override=override)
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
    ) -> None:
        self.env_path = env_path
        load_project_env(env_path=env_path, override=False)

        self.active_provider: str = "local"
        self.fallback_used: bool = False
        self.fallback_reason: str = ""
        self._resolved: bool = False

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

        self._explicit_api_key = _clean_api_key(gemini_api_key)
        self.temperature = float(temperature)
        self.num_ctx = max(2048, int(num_ctx))
        self.repeat_penalty = float(repeat_penalty)
        self.timeout = max(5, int(timeout))
        self.max_retries = max(0, int(max_retries))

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

    def check_ready(self, timeout: float = 6.0) -> tuple[bool, str]:
        """Tự động kiểm tra Local Ollama trước; nếu không sẵn sàng thì tự chuyển sang Google API."""
        local_ok, local_reason = self._check_ollama_ready(timeout=min(timeout, 4.0))
        if local_ok:
            self.active_provider = "local"
            self.fallback_used = False
            self.fallback_reason = ""
            self._resolved = True
            return (True, "OK")

        google_ok, google_reason = self._check_gemini_ready(timeout=timeout)
        if google_ok:
            self.active_provider = "google"
            self.fallback_used = True
            self.fallback_reason = local_reason
            self._resolved = True
            return (
                True,
                f"Không kết nối được Local Ollama -> tự động chuyển sang {self.display_name}.",
            )

        self._resolved = False
        return (
            False,
            "Không kết nối được cả Local Ollama lẫn Google API. "
            f"[Local]: {local_reason} | [Google API]: {google_reason}",
        )

    def _check_ollama_ready(self, timeout: float = 4.0) -> tuple[bool, str]:
        try:
            resp = requests.get(f"{self.ollama_url}/api/tags", timeout=timeout)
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

        model_id = self.gemini_model.removeprefix("models/")
        url = f"{DEFAULT_GEMINI_API_BASE}/models/{model_id}"
        try:
            resp = requests.get(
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
            return (True, "OK")
        if resp.status_code in {400, 401, 403}:
            return (
                False,
                f"Google Gemini API từ chối xác thực (HTTP {resp.status_code}). "
                "Vui lòng kiểm tra lại GEMINI_API_KEY trong tệp .env.",
            )
        if resp.status_code == 404:
            return (
                False,
                f"Không tìm thấy model '{model_id}' trên Google Gemini API (HTTP 404).",
            )
        return (
            False,
            f"Google Gemini API trả về HTTP {resp.status_code}: {resp.text[:200]}",
        )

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
            resp = requests.post(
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

        model_id = self.gemini_model.removeprefix("models/")
        url = f"{DEFAULT_GEMINI_API_BASE}/models/{model_id}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        }
        payload = self._build_gemini_payload(
            messages=messages,
            schema=schema,
            model_name=model_id,
            temperature=self.temperature,
            think=think,
        )

        last_exc: Exception | None = None
        resp: requests.Response | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(min(30, 2**attempt))
                    continue
                raise ConnectionError(
                    f"Không kết nối được tới Google Gemini API ({exc})."
                ) from exc

            if resp.status_code == 200:
                break

            if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                retry_after = resp.headers.get("Retry-After", "").strip()
                delay = min(30.0, float(2**attempt))
                if retry_after:
                    try:
                        delay = min(30.0, max(1.0, float(retry_after)))
                    except ValueError:
                        pass
                time.sleep(delay)
                continue

            detail = resp.text[:400] if resp.text else f"HTTP {resp.status_code}"
            raise RuntimeError(
                f"Google Gemini API trả về lỗi HTTP {resp.status_code} "
                f"với model `{model_id}`: {detail}"
            )

        if resp is None:
            raise RuntimeError(f"Không nhận được phản hồi từ Google Gemini API ({last_exc}).")

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback") or {}
            raise RuntimeError(
                f"Google Gemini API không trả về candidates cho model `{model_id}`: {feedback}"
            )

        content = candidates[0].get("content") or {}
        parts = content.get("parts") or []
        text_chunks = [
            str(part.get("text", ""))
            for part in parts
            if isinstance(part, dict) and not part.get("thought") and part.get("text")
        ]
        result = "".join(text_chunks).strip()
        if not result:
            finish_reason = candidates[0].get("finishReason", "UNKNOWN")
            raise RuntimeError(
                f"Google Gemini API trả về nội dung rỗng (finishReason={finish_reason})."
            )
        return result

    def unload_local_model(self) -> None:
        """Giải phóng model local khỏi VRAM Ollama (bỏ qua khi đang dùng Google API)."""
        if self.active_provider != "local":
            return
        try:
            requests.post(
                f"{self.ollama_url}/api/chat",
                json={"model": self.ollama_model, "keep_alive": 0},
                timeout=15,
            )
        except requests.RequestException:
            pass
