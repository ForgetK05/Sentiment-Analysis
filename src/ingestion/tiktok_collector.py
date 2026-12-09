from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
import io
import json
import random
import re
import shutil
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError


@contextlib.contextmanager
def _windows_proactor_loop_context() -> Iterator[None]:
    """Tạm thời đặt WindowsProactorEventLoopPolicy cho Playwright rồi khôi phục policy/loop cũ."""
    if sys.platform != "win32":
        yield
        return

    prev_policy = asyncio.get_event_loop_policy()
    policy_cls = getattr(asyncio, "WindowsProactorEventLoopPolicy", None)
    proactor_cls = getattr(asyncio, "ProactorEventLoop", None)

    running_loop: asyncio.AbstractEventLoop | None = None
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        pass

    prev_loop: asyncio.AbstractEventLoop | None = None
    if running_loop is None:
        local_obj = getattr(prev_policy, "_local", None)
        if local_obj is not None and hasattr(local_obj, "_loop"):
            prev_loop = local_obj._loop
        else:
            try:
                prev_loop = prev_policy.get_event_loop()
            except Exception:
                prev_loop = None

    policy_changed = False
    created_loop: asyncio.AbstractEventLoop | None = None
    try:
        if policy_cls is not None and not isinstance(prev_policy, policy_cls):
            asyncio.set_event_loop_policy(policy_cls())
            policy_changed = True

        if running_loop is None and proactor_cls is not None:
            if prev_loop is None or not isinstance(prev_loop, proactor_cls) or prev_loop.is_closed():
                created_loop = proactor_cls()
                asyncio.set_event_loop(created_loop)

        yield
    finally:
        try:
            if created_loop is not None:
                if not created_loop.is_running() and not created_loop.is_closed():
                    created_loop.close()
                asyncio.set_event_loop(None)
        finally:
            if policy_changed:
                asyncio.set_event_loop_policy(prev_policy)
            if created_loop is not None and prev_loop is not None and not prev_loop.is_closed():
                asyncio.set_event_loop(prev_loop)


COMMENT_COLUMN_CANDIDATES = (
    "comment",
    "original_text",
    "nội dung bình luận",
    "text",
    "content",
    "noi_dung",
    "binh_luan",
    "message",
)

_COMMENT_CSV_COLUMNS: tuple[str, ...] = (
    "comment",
    "comment_id",
    "is_reply",
    "reply_id",
    "parent_comment_id",
    "username",
    "nickname",
    "likes",
    "reply_count",
    "created_at",
    "post_url",
)

_NORMALIZED_COMMENT_COLUMNS: tuple[str, ...] = (
    "comment",
    "comment_id",
    "is_reply",
    "parent_comment_id",
    "reply_to_comment_id",
    "reply_to_username",
    "username",
    "nickname",
    "likes",
    "reply_count",
    "created_at",
    "post_url",
)

DEFAULT_BROWSER_PROFILE_DIR = Path(__file__).resolve().parents[2] / ".browser_profile" / "tiktok_edge"


def _clean_id(val: Any) -> str:
    """Chuẩn hóa ID TikTok dạng chuỗi (trả về '' nếu là None, '0', 'nan')."""
    if val is None:
        return ""
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    if not s or s == "0" or s.lower() == "nan":
        return ""
    return s


def _parse_bool(val: Any) -> bool:
    """Chuyển đổi an toàn giá trị bool/chuỗi/số sang bool thực thụ."""
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    if isinstance(val, (int, float)):
        try:
            if pd.isna(val):
                return False
        except Exception:
            pass
        return bool(val)
    s = str(val).strip().lower()
    if s in {"true", "1", "yes", "y"}:
        return True
    if s in {"false", "0", "", "no", "n", "nan", "none"}:
        return False
    return False


def _make_comment_adder(
    collected: dict[str, dict[str, Any]],
) -> Callable[[list[dict[str, Any]]], int]:
    """Tạo hàm thêm bình luận có chống trùng và nâng cấp dòng DOM fallback bằng dữ liệu API."""
    seen_content_keys: set[str] = set()
    fallback_key_map: dict[str, str] = {}

    def add_rows(rows: list[dict[str, Any]]) -> int:
        added = 0
        for row in rows:
            cid = _clean_id(row.get("comment_id"))
            username = str(row.get("username") or "").strip().lower()
            comment_text = str(row.get("comment") or "").strip()
            content_key = f"{username}::{comment_text}"

            if cid:
                if cid in collected:
                    continue
                old_fb_key = fallback_key_map.pop(content_key, None)
                if old_fb_key and old_fb_key in collected:
                    collected.pop(old_fb_key, None)
                    collected[cid] = row
                    seen_content_keys.add(content_key)
                    continue
                collected[cid] = row
                seen_content_keys.add(content_key)
                added += 1
            else:
                if content_key in seen_content_keys:
                    continue
                fb_key = f"dom::{content_key}"
                if fb_key not in collected:
                    collected[fb_key] = row
                    seen_content_keys.add(content_key)
                    fallback_key_map[content_key] = fb_key
                    added += 1
        return added

    return add_rows


_HASHTAG_RE = re.compile(r"#([^\s#.,!?;:()\[\]{}\"']+)")
_DEFAULT_BROWSER_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
    "Referer": "https://www.tiktok.com/",
}
_UNIVERSAL_DATA_RE = re.compile(
    r'<script[^>]+id=["\']__UNIVERSAL_DATA_FOR_REHYDRATION__["\'][^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)
_SIGI_STATE_RE = re.compile(
    r'<script[^>]+id=["\']SIGI_STATE["\'][^>]*>(.*?)</script>',
    re.DOTALL | re.IGNORECASE,
)


@dataclass
class TikTokMediaBundle:
    """Thông tin media và metadata tải tự động từ link TikTok (lưu trong data/<post_id>/)."""

    url: str
    resolved_url: str
    post_id: str
    media_type: str  # "video" | "image"
    media_paths: list[str]
    caption: str
    hashtags: list[str]
    uploader: str
    title: str
    duration: float | None
    like_count: int
    comment_count: int
    metadata_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_post_id(url: str) -> str:
    """Trích xuất ID bài viết từ URL TikTok (/video/... hoặc /photo/...)."""
    match = re.search(r"/(?:video|photo)/(\d+)", str(url))
    if match:
        return match.group(1)
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def extract_hashtags(text: str) -> list[str]:
    """Trích xuất danh sách hashtag (giữ nguyên thứ tự, loại trùng lặp)."""
    seen: set[str] = set()
    tags: list[str] = []
    for match in _HASHTAG_RE.findall(text or ""):
        clean = match.strip()
        lower = clean.lower()
        if clean and lower not in seen:
            seen.add(lower)
            tags.append(f"#{clean}")
    return tags


def _resolve_short_url(url: str, timeout: int = 20) -> str:
    """Giải mã link rút gọn vt.tiktok.com / vm.tiktok.com nếu cần."""
    clean_url = url.strip()
    if "vt.tiktok.com" not in clean_url and "vm.tiktok.com" not in clean_url:
        return clean_url
    try:
        resp = requests.head(
            clean_url,
            allow_redirects=True,
            timeout=timeout,
            headers=_DEFAULT_BROWSER_HEADERS,
        )
        if resp.url and resp.url != clean_url:
            return resp.url
    except requests.RequestException:
        pass
    try:
        with requests.get(
            clean_url,
            allow_redirects=True,
            stream=True,
            timeout=timeout,
            headers=_DEFAULT_BROWSER_HEADERS,
        ) as resp:
            if resp.url:
                return resp.url
    except requests.RequestException:
        pass
    return clean_url


def _cleanup_empty_dir(path: Path) -> None:
    """Dọn thư mục rỗng nếu quá trình tải gặp lỗi."""
    try:
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    except OSError:
        pass


def _browser_channel_candidates(preferred: str | None) -> list[str | None]:
    """Xây dựng chuỗi fallback trình duyệt đa nền tảng: msedge -> chrome -> chromium mặc định."""
    norm = preferred.strip().lower() if isinstance(preferred, str) and preferred.strip() else None
    if norm == "chromium":
        norm = None
    raw_order: list[str | None] = [norm, "msedge", "chrome", None] if norm else [None, "msedge", "chrome"]
    deduped: list[str | None] = []
    for ch in raw_order:
        if ch not in deduped:
            deduped.append(ch)
    return deduped


def _browser_display_label(channel: str | None) -> str:
    if channel == "msedge":
        return "Microsoft Edge"
    if channel == "chrome":
        return "Google Chrome"
    if channel is None:
        return "Playwright Chromium"
    return str(channel)


_COMMENT_ITEM_SELECTOR = (
    '[data-e2e="comment-level-1"], [data-e2e="comment-level-2"], '
    '[data-e2e="comment-text"], [class*="DivCommentItemContainer"]'
)


def _resolve_channel_profile_dir(base_dir: Path, channel: str | None) -> Path:
    """Tách thư mục profile riêng cho từng trình duyệt để tránh xung đột khóa/token giữa Edge, Chrome và Chromium."""
    ch_norm = channel.strip().lower() if isinstance(channel, str) and channel.strip() else "chromium"
    if ch_norm == "msedge":
        suffix = "tiktok_edge"
    elif ch_norm == "chrome":
        suffix = "tiktok_chrome"
    else:
        suffix = f"tiktok_{ch_norm}"

    if base_dir.name.lower() in {"tiktok_edge", "tiktok_chrome", "tiktok_chromium"}:
        return base_dir.parent / suffix
    if ch_norm == "msedge":
        return base_dir
    return base_dir.parent / f"{base_dir.name}_{ch_norm}"


def _classify_comment_api_url(resp_url: str) -> tuple[bool, bool]:
    """Phân loại URL API bình luận TikTok bất kể có dấu '/' cuối trước '?' hay không."""
    path = urlparse(resp_url or "").path.rstrip("/").lower()
    if path.endswith("/api/comment/list/reply"):
        return False, True
    if path.endswith("/api/comment/list"):
        return True, False
    return False, False


def _process_comment_api_response(
    response: Any,
    resolved_url: str,
    *,
    is_reply: bool,
    include_replies: bool,
    add_rows: Callable[[list[dict[str, Any]]], int],
    api_warnings: list[str],
) -> None:
    """Đọc phản hồi API bình luận an toàn, cảnh báo rõ khi rỗng hoặc status_code != 0."""
    resp_path = urlparse(getattr(response, "url", "") or "").path or "/api/comment/list"
    status = getattr(response, "status", None)
    if status != 200:
        msg = f"HTTP {status} từ {resp_path}"
        if msg not in api_warnings:
            api_warnings.append(msg)
            print(f"[Cảnh báo API bình luận] {msg}")
        return

    payload: Any = None
    try:
        text_fn = getattr(response, "text", None)
        if callable(text_fn):
            body_text = text_fn()
            if not body_text or not str(body_text).strip():
                msg = f"Body rỗng từ {resp_path}"
                if msg not in api_warnings:
                    api_warnings.append(msg)
                    print(f"[Cảnh báo API bình luận] {msg}")
                return
            payload = json.loads(body_text)
        else:
            payload = response.json()
    except Exception as exc:
        msg = f"Lỗi giải mã JSON từ {resp_path}: {exc}"
        if msg not in api_warnings:
            api_warnings.append(msg)
            print(f"[Cảnh báo API bình luận] {msg}")
        return

    if not isinstance(payload, dict):
        msg = f"Phản hồi không phải JSON object từ {resp_path}"
        if msg not in api_warnings:
            api_warnings.append(msg)
            print(f"[Cảnh báo API bình luận] {msg}")
        return

    status_code = payload.get("status_code")
    status_msg = str(payload.get("status_msg") or "").strip()
    comments_val = payload.get("comments")
    has_more = payload.get("has_more")
    if status_code not in (None, 0, "0") or (comments_val is None and not has_more):
        msg = (
            f"TikTok trả về status_code={status_code} "
            f"(status_msg={status_msg or 'không có'}, comments={'None' if comments_val is None else len(comments_val)}) "
            f"tại {resp_path}"
        )
        if msg not in api_warnings:
            api_warnings.append(msg)
            print(f"[Cảnh báo API bình luận] {msg}")
        return

    add_rows(
        _parse_comment_items(
            payload,
            resolved_url,
            is_reply_response=is_reply,
            include_replies=include_replies,
        )
    )


def _open_persistent_browser_context(
    playwright_obj: Any,
    browser_channel: str | None = "msedge",
    headless: bool = False,
    user_data_dir: str | Path | None = DEFAULT_BROWSER_PROFILE_DIR,
) -> tuple[Any, Any, bool]:
    """Mở context trình duyệt với chuỗi fallback msedge -> chrome -> chromium mặc định của Playwright."""
    launch_args = [
        "--disable-blink-features=AutomationControlled",
        "--disable-notifications",
        "--mute-audio",
    ]
    ignore_args = ["--enable-automation", "--no-sandbox"]
    use_persistent_dir = user_data_dir is not None and str(user_data_dir).strip() != ""
    base_profile_path = Path(user_data_dir) if use_persistent_dir else None

    viewport_kwargs: dict[str, Any] = (
        {"viewport": {"width": 1280, "height": 860}}
        if headless
        else {"no_viewport": True}
    )

    candidates = _browser_channel_candidates(browser_channel)
    last_exc: Exception | None = None

    for ch in candidates:
        label = _browser_display_label(ch)
        if base_profile_path is not None:
            ch_profile_path = _resolve_channel_profile_dir(base_profile_path, ch)
            ch_profile_path.mkdir(parents=True, exist_ok=True)
            try:
                kwargs: dict[str, Any] = {
                    "user_data_dir": str(ch_profile_path),
                    "headless": headless,
                    "locale": "vi-VN",
                    "args": launch_args,
                    "ignore_default_args": ignore_args,
                    **viewport_kwargs,
                }
                if ch:
                    kwargs["channel"] = ch
                context = playwright_obj.chromium.launch_persistent_context(**kwargs)
                page = context.pages[0] if context.pages else context.new_page()
                print(f"[Trình duyệt] Đã khởi chạy {label} (lưu phiên tại {ch_profile_path}).")
                return context, page, True
            except Exception as exc:
                last_exc = exc
                print(
                    f"[Cảnh báo] Không mở được {label} với Persistent Profile ({exc}), "
                    "thử phiên tạm thời hoặc trình duyệt dự phòng..."
                )

        try:
            browser_kwargs: dict[str, Any] = {
                "headless": headless,
                "args": launch_args,
                "ignore_default_args": ignore_args,
            }
            if ch:
                browser_kwargs["channel"] = ch
            browser = playwright_obj.chromium.launch(**browser_kwargs)
            context = browser.new_context(
                locale="vi-VN",
                **viewport_kwargs,
            )
            page = context.new_page()
            print(f"[Trình duyệt] Đã khởi chạy {label} (phiên tạm thời).")
            return context, page, False
        except Exception as exc:
            last_exc = exc
            print(f"[Cảnh báo] Không khởi chạy được {label} ({exc}), chuyển sang lựa chọn tiếp theo...")

    raise RuntimeError(
        f"Không thể khởi chạy bất kỳ trình duyệt nào trong chuỗi {[_browser_display_label(c) for c in candidates]}: {last_exc}"
    )


def _has_loaded_comments_in_dom(page: Any) -> bool:
    """Kiểm tra DOM đã hiển thị ít nhất một bình luận hay chưa (không phụ thuộc thẻ div)."""
    try:
        return bool(
            page.evaluate(
                """(sel) => Boolean(document.querySelector(sel))""",
                _COMMENT_ITEM_SELECTOR,
            )
        )
    except Exception:
        return False


def _try_open_comments_panel(page: Any) -> bool:
    """Thử bấm nút mở khung bình luận bằng thao tác Playwright thật nếu DOM chưa hiển thị comment."""
    if _has_loaded_comments_in_dom(page):
        return True
    selectors = (
        '[data-e2e="comment-icon"]',
        'button[aria-label*="comment" i]',
        'button[aria-label*="bình luận" i]',
    )
    for sel in selectors:
        try:
            loc = page.locator(sel).first
            if loc.is_visible(timeout=400):
                loc.click(timeout=1500)
                return True
        except Exception:
            continue
    return False


def _wait_for_page_ready(
    page: Any,
    collected: dict[str, dict[str, Any]],
    captured_structs: list[dict[str, Any]] | None = None,
    max_wait_sec: float = 5.0,
) -> None:
    """Chờ có điều kiện và thoát sớm khi có dữ liệu bình luận, struct media, hoặc captcha chặn trang."""
    deadline = time.monotonic() + max_wait_sec
    ready_selector = (
        f"{_COMMENT_ITEM_SELECTOR}, #captcha-verify-image, "
        'iframe[src*="captcha"], [class*="secsdk-captcha"]'
    )
    while time.monotonic() < deadline:
        if collected or (captured_structs is not None and len(captured_structs) > 0):
            return
        try:
            ready = page.evaluate(
                """(sel) => Boolean(document.querySelector(sel))""",
                ready_selector,
            )
            if ready:
                return
        except Exception:
            pass
        time.sleep(0.15)


def _is_logged_in_tiktok(context: Any) -> bool:
    """Kiểm tra profile hiện tại có cookie đăng nhập TikTok hợp lệ và còn hạn sử dụng hay không."""
    try:
        cookies = context.cookies("https://www.tiktok.com")
        auth_names = {"sessionid", "sessionid_ss", "sid_tt", "uid_tt", "sid_guard"}
        now = time.time()
        for c in cookies:
            if c.get("name") not in auth_names:
                continue
            val = str(c.get("value") or "").strip()
            if not val:
                continue
            expires = c.get("expires")
            if expires is None:
                return True
            try:
                exp_val = float(expires)
            except (TypeError, ValueError):
                return True
            if exp_val <= 0 or exp_val > now:
                return True
        return False
    except Exception:
        return False


def _find_image_post_struct(obj: Any) -> dict[str, Any] | None:
    """Tìm đệ quy dict chứa `imagePost.images` trong JSON cấu trúc TikTok."""
    if isinstance(obj, dict):
        img_post = obj.get("imagePost")
        if isinstance(img_post, dict) and isinstance(img_post.get("images"), list) and img_post["images"]:
            return obj
        for val in obj.values():
            found = _find_image_post_struct(val)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = _find_image_post_struct(item)
            if found is not None:
                return found
    return None


def _extract_item_struct_from_universal_data(data: dict[str, Any]) -> dict[str, Any] | None:
    """Trích `itemStruct` từ JSON `__UNIVERSAL_DATA_FOR_REHYDRATION__` hoặc API `/api/item/detail/`."""
    if not isinstance(data, dict):
        return None

    item_info = data.get("itemInfo")
    if isinstance(item_info, dict) and isinstance(item_info.get("itemStruct"), dict):
        return item_info["itemStruct"]

    default_scope = data.get("__DEFAULT_SCOPE__")
    if isinstance(default_scope, dict):
        for scope_key in ("webapp.video-detail", "webapp.reflow.video.detail"):
            detail = default_scope.get(scope_key)
            if isinstance(detail, dict):
                scope_info = detail.get("itemInfo")
                if isinstance(scope_info, dict) and isinstance(scope_info.get("itemStruct"), dict):
                    return scope_info["itemStruct"]

    item_module = data.get("ItemModule")
    if isinstance(item_module, dict):
        for val in item_module.values():
            if isinstance(val, dict) and val.get("imagePost"):
                return val

    return _find_image_post_struct(data)


def _extract_item_struct_from_html(html: str) -> dict[str, Any] | None:
    """Tách JSON nhúng trong HTML trang TikTok và tìm `itemStruct`."""
    if not html:
        return None
    for pattern in (_UNIVERSAL_DATA_RE, _SIGI_STATE_RE):
        match = pattern.search(html)
        if not match:
            continue
        raw_json = match.group(1).strip()
        if not raw_json:
            continue
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        found = _extract_item_struct_from_universal_data(parsed)
        if found is not None:
            return found
    return None


def _extract_url_list_from_image_entry(entry: Any) -> list[str]:
    """Lấy toàn bộ danh sách URL mirror cho 1 slide từ cấu trúc `imagePost.images[i]`."""
    if not isinstance(entry, dict):
        return []
    urls: list[str] = []
    for key in ("imageURL", "displayImage", "ownerWatermarkImage", "thumbnail"):
        node = entry.get(key)
        if isinstance(node, dict):
            url_list = node.get("urlList") or node.get("url_list")
            if isinstance(url_list, list):
                for u in url_list:
                    u_str = str(u).strip()
                    if u_str and u_str not in urls:
                        urls.append(u_str)
    for direct_key in ("url", "src"):
        val = entry.get(direct_key)
        if isinstance(val, str) and val.strip() and val.strip() not in urls:
            urls.append(val.strip())
    return urls


def _parse_photo_item_struct(item_struct: dict[str, Any]) -> dict[str, Any]:
    """Chuẩn hóa danh sách URL từng slide và metadata từ `itemStruct` của bài Photo Mode."""
    image_post = item_struct.get("imagePost") if isinstance(item_struct.get("imagePost"), dict) else {}
    raw_images = image_post.get("images") if isinstance(image_post.get("images"), list) else []

    image_url_groups: list[list[str]] = []
    for entry in raw_images:
        urls = _extract_url_list_from_image_entry(entry)
        if urls:
            image_url_groups.append(urls)

    author = item_struct.get("author") if isinstance(item_struct.get("author"), dict) else {}
    stats = item_struct.get("stats") if isinstance(item_struct.get("stats"), dict) else {}
    if not stats and isinstance(item_struct.get("statsV2"), dict):
        stats = item_struct["statsV2"]

    caption = str(item_struct.get("desc") or "").strip()
    title = str(image_post.get("title") or "").strip()
    if not caption and title:
        caption = title
    uploader = str(author.get("uniqueId") or author.get("nickname") or "").strip()

    def _safe_int(val: Any) -> int:
        try:
            return int(val or 0)
        except (TypeError, ValueError):
            return 0

    return {
        "post_id": str(item_struct.get("id") or "").strip(),
        "image_url_groups": image_url_groups,
        "caption": caption,
        "title": title,
        "uploader": uploader,
        "like_count": _safe_int(stats.get("diggCount")),
        "comment_count": _safe_int(stats.get("commentCount")),
    }


def _save_image_bytes_as_jpeg(
    raw_bytes: bytes,
    out_file: Path,
    seen_hashes: set[str],
    min_dim: int = 64,
) -> bool:
    """Kiểm tra ảnh hợp lệ, khử trùng lặp MD5 và lưu chuẩn JPEG (.jpg)."""
    if not raw_bytes:
        return False

    digest = hashlib.md5(raw_bytes).hexdigest()
    if digest in seen_hashes:
        return False

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            width, height = img.size
            if min(width, height) < min_dim:
                return False
            rgb = img.convert("RGB")
            out_file.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(out_file, format="JPEG", quality=92)
    except (UnidentifiedImageError, OSError, ValueError):
        return False

    seen_hashes.add(digest)
    return True


def _download_slide_images(
    image_url_groups: Sequence[Sequence[str]],
    images_dir: Path,
    fetcher: Callable[[str], bytes | None],
    max_images: int | None = None,
    max_workers: int = 4,
) -> list[str]:
    """Tải song song toàn bộ slide (hỗ trợ nhiều CDN mirror cho mỗi slide) và lưu thành slide_01.jpg, ..."""
    images_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []
    seen_hashes: set[str] = set()
    groups = list(image_url_groups) if max_images is None else list(image_url_groups)[:max_images]
    if not groups:
        _cleanup_empty_dir(images_dir)
        return []

    def _fetch_group(url_group: Sequence[str]) -> bytes | None:
        for img_url in url_group:
            raw_bytes = fetcher(img_url)
            if raw_bytes:
                return raw_bytes
        return None

    workers = max(1, min(max_workers, len(groups)))
    if workers == 1:
        fetched_bytes = [_fetch_group(g) for g in groups]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            fetched_bytes = list(pool.map(_fetch_group, groups))

    slide_num = 0
    for raw_bytes in fetched_bytes:
        if not raw_bytes:
            continue
        out_file = images_dir / f"slide_{slide_num + 1:02d}.jpg"
        if _save_image_bytes_as_jpeg(raw_bytes, out_file, seen_hashes):
            slide_num += 1
            saved_paths.append(str(out_file))

    if not saved_paths:
        _cleanup_empty_dir(images_dir)
    return saved_paths


def _try_fetch_photo_post_http(
    url: str,
    images_dir: Path,
    timeout: int = 20,
    max_images: int | None = None,
) -> dict[str, Any] | None:
    """Tầng 1 (Nhanh, không mở trình duyệt): đọc JSON __UNIVERSAL_DATA_FOR_REHYDRATION__ để tải ảnh."""
    session = requests.Session()
    session.headers.update(_DEFAULT_BROWSER_HEADERS)
    try:
        resp = session.get(url, allow_redirects=True, timeout=timeout)
        if resp.status_code != 200 or not resp.text:
            return None
        resolved_url = resp.url or url
        item_struct = _extract_item_struct_from_html(resp.text)
        if item_struct is None:
            return None
        parsed = _parse_photo_item_struct(item_struct)
        if not parsed["image_url_groups"]:
            return None

        thread_local = threading.local()
        base_cookies = session.cookies.get_dict()

        def _fetch_bytes(img_url: str) -> bytes | None:
            local_sess = getattr(thread_local, "sess", None)
            if local_sess is None:
                local_sess = requests.Session()
                local_sess.headers.update({**_DEFAULT_BROWSER_HEADERS, "Referer": resolved_url})
                local_sess.cookies.update(base_cookies)
                thread_local.sess = local_sess
            try:
                r = local_sess.get(img_url, timeout=timeout)
                if r.status_code == 200 and r.content:
                    return r.content
            except requests.RequestException:
                return None
            return None

        saved_paths = _download_slide_images(
            parsed["image_url_groups"],
            images_dir=images_dir,
            fetcher=_fetch_bytes,
            max_images=max_images,
        )
        if not saved_paths:
            return None

        return {
            "media_paths": saved_paths,
            "caption": parsed["caption"],
            "title": parsed["title"],
            "uploader": parsed["uploader"],
            "like_count": parsed["like_count"],
            "comment_count": parsed["comment_count"],
            "post_id": parsed["post_id"] or extract_post_id(resolved_url),
            "resolved_url": resolved_url,
        }
    except requests.RequestException:
        return None
    finally:
        session.close()


def _extract_dom_photo_urls(page: Any) -> list[str]:
    """Quét DOM tìm các ảnh slide thực tế (loại avatar, icon, thumbnail đề xuất)."""
    try:
        found = page.evaluate(
            """() => {
                const imgs = Array.from(document.querySelectorAll('img'));
                const candidates = [];
                for (const img of imgs) {
                    const src = (img.currentSrc || img.src || '').trim();
                    if (!src) continue;
                    const lower = src.toLowerCase();
                    if (lower.includes('avatar') || lower.includes('logo') || lower.includes('emoji')) continue;
                    if (img.closest('[data-e2e="comment-list"], [class*="DivCommentListContainer"], [data-e2e="search-card-list"]')) continue;
                    const rect = img.getBoundingClientRect();
                    const w = img.naturalWidth || rect.width || 0;
                    const h = img.naturalHeight || rect.height || 0;
                    if (w < 200 || h < 200) continue;
                    const isCdn = (
                        lower.includes('tiktokcdn')
                        || lower.includes('ibyteimg')
                        || lower.includes('byteoversea')
                        || lower.includes('muscdn')
                    );
                    if (!isCdn) continue;
                    candidates.push(src);
                }
                return Array.from(new Set(candidates));
            }"""
        )
        return [str(u).strip() for u in (found or []) if str(u).strip()]
    except Exception:
        return []


def _dismiss_tiktok_login_modal(page: Any) -> bool:
    """Tự động đóng popup đăng nhập/khách bằng thao tác Playwright Locator thật."""
    close_selectors = (
        '[data-e2e="modal-close-inner-button"]',
        'div[role="dialog"] button[aria-label*="Close" i]',
        'div[role="dialog"] button[aria-label*="Đóng" i]',
        'div[id*="login"] [class*="Close"]',
        'div[role="dialog"] button:has-text("Tiếp tục với tư cách khách")',
        'div[role="dialog"] div:has-text("Tiếp tục với tư cách khách")',
        'div[role="dialog"] button:has-text("Continue as guest")',
        'div[role="dialog"] div:has-text("Continue as guest")',
    )
    for sel in close_selectors:
        try:
            loc = page.locator(sel).first
            if loc.is_visible(timeout=300):
                loc.click(timeout=1500)
                return True
        except Exception:
            continue
    return False


def _has_blocking_captcha_or_login(page: Any) -> bool:
    """Kiểm tra xem trang có đang bị chặn bởi Captcha, hộp thoại đăng nhập, hoặc lỗi tải trang không."""
    try:
        return bool(
            page.evaluate(
                """(commentSel) => {
                    const captchaSels = [
                        '#captcha-verify-image',
                        'iframe[src*="captcha"]',
                        '[id*="captcha"]',
                        '[class*="captcha_verify"]',
                        '[class*="secsdk-captcha"]',
                    ];
                    for (const sel of captchaSels) {
                        const el = document.querySelector(sel);
                        if (el && (el.offsetParent !== null || el.tagName === 'IFRAME')) {
                            return true;
                        }
                    }
                    const modal = document.querySelector('div[role="dialog"], [class*="TUXModal"]');
                    if (modal && modal.offsetParent !== null) {
                        const txt = (modal.innerText || '').toLowerCase();
                        if (
                            txt.includes('đăng nhập')
                            || txt.includes('log in')
                            || txt.includes('xác minh')
                            || txt.includes('verify')
                        ) {
                            return true;
                        }
                    }
                    const bodyTxt = (document.body ? (document.body.innerText || '') : '').toLowerCase();
                    const errPhrases = [
                        'something went wrong',
                        "couldn't load",
                        'video currently unavailable',
                        'không thể tải',
                        'đã xảy ra lỗi',
                        'tải lại',
                    ];
                    if (errPhrases.some((p) => bodyTxt.includes(p)) && !document.querySelector(commentSel)) {
                        return true;
                    }
                    return false;
                }""",
                _COMMENT_ITEM_SELECTOR,
            )
        )
    except Exception:
        return False


def _expand_visible_replies(
    page: Any,
    collected: dict[str, dict[str, Any]],
    add_rows: Callable[[list[dict[str, Any]]], int],
    get_resolved_url: Callable[[], str],
    max_comments: int,
    max_replies_per_comment: int | None = None,
    reply_pause_sec: float = 0.9,
) -> int:
    """Tự động bấm nhẹ nhàng nút 'Xem thêm câu trả lời' cho từng thread để tránh chạm rate-limit."""
    if max_replies_per_comment is not None and max_replies_per_comment <= 0:
        return 0

    total_added = 0
    consecutive_empty = 0
    if max_replies_per_comment is not None:
        max_clicks_per_thread: int | None = max(2, (int(max_replies_per_comment) + 2) // 3)
        max_stalls = 1
        max_clicks_per_scroll = 3
    else:
        max_clicks_per_thread = None
        max_stalls = 2
        max_clicks_per_scroll = 4

    for _ in range(max_clicks_per_scroll):
        if len(collected) >= max_comments:
            break
        try:
            target_info = page.evaluate(
                r"""({ maxPerComment, maxClicks, maxStalls }) => {
                    const viewRe = /^(?:xem\s+(?:thêm\s+)?(?:\d+\s+)?(?:câu\s+trả\s+lời|phản\s+hồi)(?:\s+khác)?|xem\s+thêm(?:\s*\(\d+\))?|view\s+(?:\d+\s+)?(?:more\s+)?repl(?:y|ies)|view\s+more(?:\s*\(\d+\))?)$/i;
                    const hideRe = /^(?:ẩn|hide|thu\s*gọn|collapse|trả\s*lời|reply)(?:\b|\s|$)/i;

                    document.querySelectorAll('[data-agy-next-reply-btn]').forEach((el) => {
                        el.removeAttribute('data-agy-next-reply-btn');
                    });

                    const selector = [
                        '[data-e2e="view-more-1"]',
                        '[data-e2e="view-more-2"]',
                        '[class*="DivViewRepliesContainer"] p',
                        '[class*="DivViewRepliesContainer"] span',
                        '[class*="DivViewRepliesContainer"] button',
                        '[class*="DivViewMoreRepliesWrapper"] p',
                        '[class*="DivViewMoreRepliesWrapper"] span',
                        '[class*="DivViewMoreRepliesWrapper"] button',
                        '[class*="DivReplyContainer"] p',
                        '[class*="DivReplyContainer"] span',
                        '[class*="DivReplyContainer"] button',
                        '[data-e2e="comment-list"] p',
                        '[data-e2e="comment-list"] span',
                        '[data-e2e="comment-list"] button',
                    ].join(', ');

                    const rawEls = document.querySelectorAll(selector);
                    const matched = [];
                    for (const el of rawEls) {
                        const text = (el.innerText || '').replace(/\s+/g, ' ').trim();
                        if (!text || text.length > 45) continue;
                        if (hideRe.test(text) || !viewRe.test(text)) continue;
                        matched.push(el);
                    }
                    if (!matched.length) return { found: false, threadId: '' };

                    const matchedSet = new Set(matched);
                    for (const el of matched) {
                        let p = el.parentElement;
                        while (p && p !== document.body) {
                            if (matchedSet.has(p)) matchedSet.delete(p);
                            p = p.parentElement;
                        }
                    }

                    const findThreadContainer = (el) => {
                        const direct = el.closest('[class*="DivCommentObjectWrapper"], [class*="DivCommentItemContainer"], [data-e2e="comment-list"] > div');
                        if (direct) return direct;
                        let node = el.parentElement;
                        for (let d = 0; d < 6 && node && node !== document.body; d++) {
                            if (node.querySelector('[data-e2e="comment-level-1"]')) {
                                return node;
                            }
                            node = node.parentElement;
                        }
                        return el.parentElement;
                    };

                    for (const el of matched) {
                        if (!matchedSet.has(el)) continue;
                        const container = findThreadContainer(el);
                        if (!container) continue;
                        const stalls = parseInt(container.dataset.agyReplyStalls || '0', 10);
                        if (stalls >= maxStalls) continue;
                        const clicks = parseInt(container.dataset.agyReplyClicks || '0', 10);
                        if (maxClicks !== null && clicks >= maxClicks) continue;
                        const loaded = parseInt(container.dataset.agyRepliesLoaded || '0', 10);
                        if (maxPerComment !== null && loaded >= maxPerComment) continue;

                        const style = window.getComputedStyle(el);
                        if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') continue;
                        const rect = el.getBoundingClientRect();
                        if (rect.width <= 0 || rect.height <= 0) continue;

                        if (!container.dataset.agyThreadId) {
                            window.__agyThreadSeq = (window.__agyThreadSeq || 0) + 1;
                            container.dataset.agyThreadId = String(window.__agyThreadSeq);
                        }
                        el.setAttribute('data-agy-next-reply-btn', '1');
                        return { found: true, threadId: container.dataset.agyThreadId };
                    }
                    return { found: false, threadId: '' };
                }""",
                {
                    "maxPerComment": max_replies_per_comment,
                    "maxClicks": max_clicks_per_thread,
                    "maxStalls": max_stalls,
                },
            )
        except Exception:
            break

        if not target_info or not target_info.get("found"):
            break

        thread_id = str(target_info.get("threadId") or "")
        before_count = len(collected)
        btn = page.locator('[data-agy-next-reply-btn="1"]').first

        clicked = False
        try:
            btn.scroll_into_view_if_needed(timeout=1200)
            btn.click(timeout=1200)
            clicked = True
        except Exception:
            try:
                btn.click(force=True, timeout=1200)
                clicked = True
            except Exception:
                clicked = False

        if clicked:
            deadline = time.monotonic() + max(0.6, reply_pause_sec)
            while time.monotonic() < deadline:
                if len(collected) > before_count:
                    time.sleep(random.uniform(0.75, 1.15))
                    break
                time.sleep(0.1)
            if len(collected) == before_count:
                add_rows(_extract_dom_fallback(page, get_resolved_url(), include_replies=True))

        gained = len(collected) - before_count
        total_added += gained

        if thread_id:
            try:
                page.evaluate(
                    """({ threadId, gained }) => {
                        const container = document.querySelector(`[data-agy-thread-id="${threadId}"]`);
                        if (!container) return;
                        const prevClicks = parseInt(container.dataset.agyReplyClicks || '0', 10);
                        container.dataset.agyReplyClicks = String(prevClicks + 1);
                        if (gained > 0) {
                            const prev = parseInt(container.dataset.agyRepliesLoaded || '0', 10);
                            container.dataset.agyRepliesLoaded = String(prev + gained);
                            container.dataset.agyReplyStalls = '0';
                        } else {
                            const prevStalls = parseInt(container.dataset.agyReplyStalls || '0', 10);
                            container.dataset.agyReplyStalls = String(prevStalls + 1);
                        }
                    }""",
                    {"threadId": thread_id, "gained": gained},
                )
            except Exception:
                pass

        if gained > 0:
            consecutive_empty = 0
        else:
            consecutive_empty += 1
            if consecutive_empty >= 3:
                break

    return total_added


def _scroll_and_collect_comments_on_page(
    page: Any,
    collected: dict[str, dict[str, Any]],
    add_rows: Callable[[list[dict[str, Any]]], int],
    get_resolved_url: Callable[[], str],
    max_comments: int,
    max_scrolls: int,
    scroll_pause_sec: float,
    include_replies: bool = True,
    max_replies_per_comment: int | None = 3,
    reply_pause_sec: float = 0.65,
) -> None:
    """Cuộn danh sách bình luận tốc độ cao và gom comment (kèm reply giới hạn thông minh)."""
    add_rows(_extract_dom_fallback(page, get_resolved_url(), include_replies=include_replies))
    if include_replies and len(collected) < max_comments:
        _expand_visible_replies(
            page=page,
            collected=collected,
            add_rows=add_rows,
            get_resolved_url=get_resolved_url,
            max_comments=max_comments,
            max_replies_per_comment=max_replies_per_comment,
            reply_pause_sec=reply_pause_sec,
        )

    idle_scrolls = 0
    for step in range(1, max_scrolls + 1):
        if len(collected) >= max_comments:
            print(f"Đã đạt giới hạn {max_comments} bình luận.")
            break

        before_count = len(collected)

        try:
            page.evaluate(
                """(commentSel) => {
                    const items = document.querySelectorAll(commentSel);
                    const lastItem = items.length > 0 ? items[items.length - 1] : null;
                    if (lastItem) {
                        lastItem.scrollIntoView({ behavior: 'smooth', block: 'center' });
                    }
                    const listAnchor = document.querySelector('[data-e2e="comment-list"], [class*="DivCommentListContainer"]');
                    let node = (lastItem && lastItem.parentElement) || (listAnchor && listAnchor.parentElement) || listAnchor;
                    let scrolledContainer = false;
                    while (node && node !== document.body && node !== document.documentElement) {
                        const style = window.getComputedStyle(node);
                        const overflowY = style.overflowY;
                        if ((overflowY === 'auto' || overflowY === 'scroll') && node.scrollHeight > node.clientHeight + 20) {
                            const delta = Math.max(550, Math.round(node.clientHeight * 0.85));
                            node.scrollTop = Math.min(node.scrollHeight, node.scrollTop + delta);
                            scrolledContainer = true;
                            break;
                        }
                        node = node.parentElement;
                    }
                    if (!scrolledContainer) {
                        window.scrollBy({ top: 900, behavior: 'smooth' });
                    }
                }""",
                _COMMENT_ITEM_SELECTOR,
            )
        except Exception:
            pass

        # Chờ tự nhiên có giới hạn để tôn trọng rate-limit và tránh nhảy cuộn liên hoàn
        min_dwell = random.uniform(0.85, 1.35)
        deadline = time.monotonic() + max(float(scroll_pause_sec), 1.5)
        dwell_until = time.monotonic() + min_dwell
        while time.monotonic() < deadline:
            now = time.monotonic()
            if len(collected) > before_count and now >= dwell_until:
                break
            time.sleep(0.12)
        if time.monotonic() < dwell_until:
            time.sleep(dwell_until - time.monotonic())

        if len(collected) == before_count:
            add_rows(_extract_dom_fallback(page, get_resolved_url(), include_replies=include_replies))

        if include_replies and len(collected) < max_comments:
            _expand_visible_replies(
                page=page,
                collected=collected,
                add_rows=add_rows,
                get_resolved_url=get_resolved_url,
                max_comments=max_comments,
                max_replies_per_comment=max_replies_per_comment,
                reply_pause_sec=reply_pause_sec,
            )

        after_count = len(collected)
        if include_replies:
            reply_cnt = sum(1 for r in collected.values() if r.get("is_reply"))
            main_cnt = after_count - reply_cnt
            print(
                f"  Lần cuộn {step}/{max_scrolls}: thu được {after_count} bình luận "
                f"({main_cnt} chính, {reply_cnt} reply)"
            )
        else:
            print(f"  Lần cuộn {step}/{max_scrolls}: thu được {after_count} bình luận")

        if after_count == before_count:
            idle_scrolls += 1
            if idle_scrolls >= 4:
                print("Không tải thêm được bình luận mới sau 4 lần cuộn liên tiếp, dừng thu thập.")
                if after_count <= 20:
                    print(
                        "[Gợi ý] TikTok thường giới hạn chỉ hiện 10-20 bình luận đầu nếu chưa đăng nhập trên cửa sổ trình duyệt đó."
                    )
                break
        else:
            idle_scrolls = 0


def _download_photo_post_playwright(
    url: str,
    images_dir: Path,
    browser_channel: str | None = "msedge",
    headless: bool = False,
    interactive_pause: bool = True,
    max_images: int | None = None,
    collect_comments: bool = False,
    max_comments: int = 500,
    max_scrolls: int = 30,
    scroll_pause_sec: float = 1.2,
    include_replies: bool = True,
    max_replies_per_comment: int | None = 3,
    user_data_dir: str | Path | None = DEFAULT_BROWSER_PROFILE_DIR,
) -> dict[str, Any]:
    """Tầng 2: Dùng Microsoft Edge tải toàn bộ ảnh Photo Mode (và thu thập comment trong cùng phiên nếu cần)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise ImportError(
            "Bài viết dạng ảnh (/photo/...) cần `playwright` để tải. "
            "Hãy chạy: pip install playwright"
        ) from exc

    resolved_url = url
    captured_item_structs: list[dict[str, Any]] = []
    collected_comments: dict[str, dict[str, Any]] = {}
    api_warnings: list[str] = []
    saved_paths: list[str] = []
    photo_meta: dict[str, Any] = {
        "caption": "",
        "title": "",
        "uploader": "",
        "like_count": 0,
        "comment_count": 0,
        "post_id": "",
    }

    add_comment_rows = _make_comment_adder(collected_comments)

    def _run_sync() -> None:
        nonlocal resolved_url, saved_paths
        loop_ctx = _windows_proactor_loop_context() if sys.platform == "win32" else contextlib.nullcontext()
        with loop_ctx:
            with sync_playwright() as p:
                context, page, is_persistent = _open_persistent_browser_context(
                    p,
                    browser_channel=browser_channel,
                    headless=headless,
                    user_data_dir=user_data_dir,
                )
                browser = getattr(context, "browser", None)
                try:
                    def handle_response(response: Any) -> None:
                        resp_url = response.url
                        if "/api/item/detail/" in resp_url:
                            if response.status != 200:
                                return
                            try:
                                payload = response.json()
                                struct = _extract_item_struct_from_universal_data(payload)
                                if struct is not None:
                                    captured_item_structs.append(struct)
                            except Exception:
                                pass
                            return

                        if not collect_comments:
                            return
                        is_main, is_reply = _classify_comment_api_url(resp_url)
                        if not (is_main or (include_replies and is_reply)):
                            return
                        _process_comment_api_response(
                            response,
                            resolved_url,
                            is_reply=is_reply,
                            include_replies=include_replies,
                            add_rows=add_comment_rows,
                            api_warnings=api_warnings,
                        )

                    page.on("response", handle_response)

                    print(f"Đang mở trình duyệt tới bài viết Photo Mode: {url}")
                    page.goto(url, wait_until="domcontentloaded", timeout=60000)
                    time.sleep(1.0)
                    _dismiss_tiktok_login_modal(page)
                    _wait_for_page_ready(
                        page,
                        collected=collected_comments,
                        captured_structs=captured_item_structs,
                        max_wait_sec=5.0,
                    )
                    resolved_url = page.url

                    need_pause = interactive_pause and not headless and (
                        not _is_logged_in_tiktok(context)
                        or _has_blocking_captcha_or_login(page)
                        or (collect_comments and bool(api_warnings) and not collected_comments)
                        or (collect_comments and not collected_comments and not _has_loaded_comments_in_dom(page))
                    )
                    if need_pause:
                        profile_note = (
                            "chỉ cần đăng nhập 1 lần, hệ thống sẽ tự lưu cookie"
                            if is_persistent
                            else "phiên tạm thời, không lưu cookie"
                        )
                        print(f"\n[Tạm dừng] Trên cửa sổ trình duyệt vừa mở ({profile_note}):")
                        print("  1. Đóng popup đăng nhập (hoặc đăng nhập để TikTok mở khóa toàn bộ comment).")
                        print("  2. Đảm bảo ảnh bài viết & phần bình luận đã hiển thị / hoàn tất xác minh.")
                        input("Khi sẵn sàng, nhấn Enter tại đây để tiếp tục tải ảnh & thu thập...")
                        _wait_for_page_ready(
                            page,
                            collected=collected_comments,
                            captured_structs=captured_item_structs,
                            max_wait_sec=2.5,
                        )

                    resolved_url = page.url

                    image_url_groups: list[list[str]] = []
                    for struct in captured_item_structs:
                        parsed = _parse_photo_item_struct(struct)
                        if parsed["image_url_groups"]:
                            image_url_groups = parsed["image_url_groups"]
                            for k in ("caption", "title", "uploader", "like_count", "comment_count", "post_id"):
                                if parsed[k]:
                                    photo_meta[k] = parsed[k]
                            break

                    if not image_url_groups:
                        try:
                            html = page.content()
                            struct = _extract_item_struct_from_html(html)
                            if struct is not None:
                                parsed = _parse_photo_item_struct(struct)
                                if parsed["image_url_groups"]:
                                    image_url_groups = parsed["image_url_groups"]
                                    for k in ("caption", "title", "uploader", "like_count", "comment_count", "post_id"):
                                        if parsed[k]:
                                            photo_meta[k] = parsed[k]
                        except Exception:
                            pass

                    if not image_url_groups:
                        dom_urls: list[str] = []
                        for _ in range(12):
                            for u in _extract_dom_photo_urls(page):
                                if u not in dom_urls:
                                    dom_urls.append(u)
                            next_btn = page.locator(
                                '[data-e2e="arrow-right"], button[aria-label*="Next"], [class*="SwiperButtonNext"]'
                            ).first
                            try:
                                if next_btn.is_visible(timeout=400):
                                    next_btn.click(timeout=800)
                                    time.sleep(0.4)
                                else:
                                    break
                            except Exception:
                                break
                        image_url_groups = [[u] for u in dom_urls]

                    if not photo_meta["caption"]:
                        try:
                            photo_meta["caption"] = (
                                page.evaluate(
                                    """() => {
                                        const desc = document.querySelector('[data-e2e="browse-video-desc"], [data-e2e="video-desc"]');
                                        return desc ? desc.innerText.trim() : '';
                                    }"""
                                )
                                or ""
                            )
                        except Exception:
                            pass

                    try:
                        context_cookies = {
                            c["name"]: c["value"]
                            for c in context.cookies("https://www.tiktok.com")
                            if c.get("name") and c.get("value") is not None
                        }
                    except Exception:
                        context_cookies = {}
                    thread_local_img = threading.local()

                    def _fetch_bytes_parallel(img_url: str) -> bytes | None:
                        local_sess = getattr(thread_local_img, "sess", None)
                        if local_sess is None:
                            local_sess = requests.Session()
                            local_sess.headers.update(
                                {**_DEFAULT_BROWSER_HEADERS, "Referer": resolved_url or "https://www.tiktok.com/"}
                            )
                            if context_cookies:
                                local_sess.cookies.update(context_cookies)
                            thread_local_img.sess = local_sess
                        try:
                            r = local_sess.get(img_url, timeout=20)
                            if r.status_code == 200 and r.content:
                                return r.content
                        except requests.RequestException:
                            pass
                        return None

                    saved_paths = _download_slide_images(
                        image_url_groups,
                        images_dir=images_dir,
                        fetcher=_fetch_bytes_parallel,
                        max_images=max_images,
                        max_workers=4,
                    )
                    if not saved_paths:
                        def _fetch_bytes_with_context(img_url: str) -> bytes | None:
                            try:
                                api_resp = context.request.get(
                                    img_url,
                                    timeout=20000,
                                    headers={"Referer": resolved_url or "https://www.tiktok.com/"},
                                )
                                if api_resp.ok:
                                    body = api_resp.body()
                                    if body:
                                        return body
                            except Exception:
                                pass
                            return None

                        saved_paths = _download_slide_images(
                            image_url_groups,
                            images_dir=images_dir,
                            fetcher=_fetch_bytes_with_context,
                            max_images=max_images,
                            max_workers=1,
                        )

                    if collect_comments:
                        _scroll_and_collect_comments_on_page(
                            page=page,
                            collected=collected_comments,
                            add_rows=add_comment_rows,
                            get_resolved_url=lambda: resolved_url,
                            max_comments=max_comments,
                            max_scrolls=max_scrolls,
                            scroll_pause_sec=scroll_pause_sec,
                            include_replies=include_replies,
                            max_replies_per_comment=max_replies_per_comment,
                        )
                finally:
                    try:
                        context.close()
                    except Exception:
                        pass
                    finally:
                        if not is_persistent and browser is not None:
                            try:
                                browser.close()
                            except Exception:
                                pass

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(_run_sync).result()

    if not saved_paths:
        _cleanup_empty_dir(images_dir)
        raise RuntimeError(
            "Không thể tự động tải ảnh từ bài viết Photo Mode này (có thể TikTok yêu cầu đăng nhập/xác minh). "
            "Vui lòng tải ảnh/video thủ công."
        )

    return {
        "media_paths": saved_paths,
        "caption": photo_meta["caption"],
        "title": photo_meta["title"],
        "uploader": photo_meta["uploader"],
        "like_count": photo_meta["like_count"],
        "comment_count": photo_meta["comment_count"],
        "post_id": photo_meta["post_id"] or extract_post_id(resolved_url),
        "resolved_url": resolved_url,
        "comment_rows": list(collected_comments.values())[:max_comments] if collect_comments else [],
    }


def _build_ytdlp_options(outtmpl: str, has_ffmpeg: bool | None = None) -> dict[str, Any]:
    """Tạo cấu hình yt-dlp an toàn: tự chọn định dạng gộp sẵn nếu máy chưa cài ffmpeg."""
    ffmpeg_ok = shutil.which("ffmpeg") is not None if has_ffmpeg is None else bool(has_ffmpeg)
    opts: dict[str, Any] = {
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "http_headers": dict(_DEFAULT_BROWSER_HEADERS),
    }
    if ffmpeg_ok:
        opts["format"] = "bv*+ba/b[ext=mp4]/b"
        opts["merge_output_format"] = "mp4"
    else:
        opts["format"] = "b[ext=mp4]/best[ext=mp4]/b"
    return opts


def _build_photo_bundle(
    url: str,
    post_data_dir: Path,
    photo_result: dict[str, Any],
) -> TikTokMediaBundle:
    """Đóng gói TikTokMediaBundle cho bài Photo Mode và ghi metadata.json."""
    actual_id = str(photo_result.get("post_id") or post_data_dir.name)
    caption = str(photo_result.get("caption") or "").strip()
    bundle = TikTokMediaBundle(
        url=url,
        resolved_url=str(photo_result.get("resolved_url") or url),
        post_id=actual_id,
        media_type="image",
        media_paths=list(photo_result["media_paths"]),
        caption=caption,
        hashtags=extract_hashtags(caption),
        uploader=str(photo_result.get("uploader") or "").strip(),
        title=str(photo_result.get("title") or "").strip(),
        duration=None,
        like_count=int(photo_result.get("like_count") or 0),
        comment_count=int(photo_result.get("comment_count") or 0),
    )
    meta_path = post_data_dir / "metadata.json"
    bundle.metadata_path = str(meta_path)
    meta_path.write_text(
        json.dumps(bundle.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return bundle


def _sort_comment_rows_by_likes(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sắp xếp bình luận gốc giảm dần theo likes và giữ các phản hồi ngay dưới bình luận cha."""
    roots: list[dict[str, Any]] = []
    replies_by_parent: dict[str, list[dict[str, Any]]] = {}
    orphan_replies: list[dict[str, Any]] = []

    for row in rows:
        parent_id = _clean_id(row.get("parent_comment_id"))
        is_reply = _parse_bool(row.get("is_reply")) or bool(parent_id)
        if not is_reply:
            roots.append(row)
        elif parent_id:
            replies_by_parent.setdefault(parent_id, []).append(row)
        else:
            orphan_replies.append(row)

    def like_count(row: dict[str, Any]) -> int:
        try:
            val = row.get("likes")
            if val is None or val == "":
                return 0
            return int(float(val))
        except (TypeError, ValueError, OverflowError):
            return 0

    roots.sort(key=like_count, reverse=True)

    ordered: list[dict[str, Any]] = []
    for root in roots:
        ordered.append(root)
        comment_id = _clean_id(root.get("comment_id"))
        if comment_id:
            ordered.extend(replies_by_parent.pop(comment_id, []))

    for replies in replies_by_parent.values():
        orphan_replies.extend(replies)
    orphan_replies.sort(key=like_count, reverse=True)
    ordered.extend(orphan_replies)
    return ordered


def _write_comments_csv(rows: list[dict[str, Any]], out_path: Path) -> str:
    """Sắp xếp bình luận theo likes, gom phản hồi theo bình luận cha và xuất CSV chuẩn utf-8-sig."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_rows: list[dict[str, Any]] = []
    for row in _sort_comment_rows_by_likes(rows):
        export_row = dict(row)
        parent_id = _clean_id(row.get("parent_comment_id"))
        is_reply = _parse_bool(row.get("is_reply")) or bool(parent_id)
        export_row["is_reply"] = is_reply
        export_row["reply_id"] = _clean_id(row.get("comment_id")) if is_reply else ""
        export_row["parent_comment_id"] = parent_id if is_reply else ""
        if is_reply:
            export_row["comment_id"] = ""
        export_rows.append(export_row)

    df = pd.DataFrame(export_rows, columns=list(_COMMENT_CSV_COLUMNS))
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return str(out_path)


def _download_video_with_ytdlp(
    url: str,
    resolved_url: str,
    post_id: str,
    post_data_dir: Path,
) -> TikTokMediaBundle:
    """Tải video MP4 và metadata bằng yt-dlp."""
    try:
        import yt_dlp
    except ImportError as exc:
        raise ImportError("Chưa cài thư viện `yt-dlp`. Hãy chạy: pip install yt-dlp") from exc

    ydl_opts = _build_ytdlp_options(str(post_data_dir / "video.%(ext)s"))
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(resolved_url, download=True)
        downloaded_path = Path(ydl.prepare_filename(info))
        mp4_candidate = post_data_dir / "video.mp4"
        if mp4_candidate.is_file():
            downloaded_path = mp4_candidate
        if not downloaded_path.is_file():
            matches = sorted(post_data_dir.glob("video.*"))
            video_matches = [
                m for m in matches if m.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv"}
            ]
            if video_matches:
                downloaded_path = video_matches[0]

        if not downloaded_path.is_file():
            raise FileNotFoundError(
                f"yt-dlp không tạo được file video trong {post_data_dir}"
            )

        caption = str(info.get("description") or info.get("title") or "").strip()
        hashtags = extract_hashtags(caption)
        if not hashtags and isinstance(info.get("tags"), list):
            hashtags = [f"#{str(t).lstrip('#')}" for t in info["tags"] if str(t).strip()]

        actual_id = str(info.get("id") or post_id)
        bundle = TikTokMediaBundle(
            url=url,
            resolved_url=str(info.get("webpage_url") or resolved_url),
            post_id=actual_id,
            media_type="video",
            media_paths=[str(downloaded_path)],
            caption=caption,
            hashtags=hashtags,
            uploader=str(info.get("uploader") or info.get("creator") or "").strip(),
            title=str(info.get("title") or "").strip(),
            duration=float(info["duration"]) if info.get("duration") is not None else None,
            like_count=int(info.get("like_count") or 0),
            comment_count=int(info.get("comment_count") or 0),
        )
        meta_path = post_data_dir / "metadata.json"
        bundle.metadata_path = str(meta_path)
        meta_path.write_text(
            json.dumps(bundle.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return bundle


def download_tiktok_media(
    url: str,
    data_dir: str | Path = "data",
    browser_channel: str | None = "msedge",
    headless: bool = False,
    interactive_pause: bool = True,
    max_images: int | None = None,
    user_data_dir: str | Path | None = DEFAULT_BROWSER_PROFILE_DIR,
) -> TikTokMediaBundle:
    """Tự động tải video (.mp4) hoặc bộ ảnh Photo Mode cùng metadata vào data/<post_id>/."""
    bundle, _ = collect_tiktok_post(
        url=url,
        data_dir=data_dir,
        collect_comments=False,
        browser_channel=browser_channel,
        headless=headless,
        interactive_pause=interactive_pause,
        max_images=max_images,
        user_data_dir=user_data_dir,
    )
    return bundle


def collect_tiktok_post(
    url: str,
    data_dir: str | Path = "data",
    collect_comments: bool = True,
    max_comments: int = 500,
    max_scrolls: int = 30,
    scroll_pause_sec: float = 1.2,
    include_replies: bool = True,
    max_replies_per_comment: int | None = 3,
    browser_channel: str | None = "msedge",
    headless: bool = False,
    interactive_pause: bool = True,
    max_images: int | None = None,
    user_data_dir: str | Path | None = DEFAULT_BROWSER_PROFILE_DIR,
) -> tuple[TikTokMediaBundle, str | None]:
    """Tải media + thu thập comment trong một luồng thống nhất (tối ưu tốc độ & lưu cookie đăng nhập)."""
    resolved_url = _resolve_short_url(url)
    post_id = extract_post_id(resolved_url)
    post_data_dir = Path(data_dir) / post_id
    post_data_dir.mkdir(parents=True, exist_ok=True)
    raw_csv_path = post_data_dir / "raw_comments.csv"

    is_photo_url = "/photo/" in resolved_url
    ydl_error: Exception | None = None
    crawled_csv: str | None = None

    if not is_photo_url:
        try:
            bundle = _download_video_with_ytdlp(
                url=url,
                resolved_url=resolved_url,
                post_id=post_id,
                post_data_dir=post_data_dir,
            )
            if collect_comments:
                print(
                    f"[Giai đoạn 0 — Chuẩn bị dữ liệu] Đã tải video xong, chờ nhẹ rồi thu thập bình luận vào {raw_csv_path}..."
                )
                time.sleep(1.2)
                _, crawled_csv = crawl_tiktok_comments(
                    url=bundle.resolved_url or resolved_url,
                    output_csv=raw_csv_path,
                    data_dir=data_dir,
                    max_comments=max_comments,
                    max_scrolls=max_scrolls,
                    scroll_pause_sec=scroll_pause_sec,
                    include_replies=include_replies,
                    max_replies_per_comment=max_replies_per_comment,
                    browser_channel=browser_channel,
                    headless=headless,
                    interactive_pause=interactive_pause,
                    user_data_dir=user_data_dir,
                )
            return bundle, crawled_csv
        except Exception as exc:
            if "bundle" in locals():
                raise
            ydl_error = exc
            print(
                f"[Cảnh báo] yt-dlp không tải được video ({exc}), chuyển sang chế độ Photo/Browser..."
            )

    http_photo = _try_fetch_photo_post_http(
        resolved_url,
        images_dir=post_data_dir / "images",
        max_images=max_images,
    )
    if http_photo is not None:
        bundle = _build_photo_bundle(url, post_data_dir, http_photo)
        if collect_comments and crawled_csv is None:
            print(f"[Giai đoạn 0 — Chuẩn bị dữ liệu] Đang thu thập bình luận vào {raw_csv_path}...")
            _, crawled_csv = crawl_tiktok_comments(
                url=bundle.resolved_url,
                output_csv=raw_csv_path,
                data_dir=data_dir,
                max_comments=max_comments,
                max_scrolls=max_scrolls,
                scroll_pause_sec=scroll_pause_sec,
                include_replies=include_replies,
                max_replies_per_comment=max_replies_per_comment,
                browser_channel=browser_channel,
                headless=headless,
                interactive_pause=interactive_pause,
                user_data_dir=user_data_dir,
            )
        return bundle, crawled_csv

    need_pw_comments = bool(collect_comments and crawled_csv is None)
    try:
        pw_photo = _download_photo_post_playwright(
            resolved_url,
            images_dir=post_data_dir / "images",
            browser_channel=browser_channel,
            headless=headless,
            interactive_pause=interactive_pause,
            max_images=max_images,
            collect_comments=need_pw_comments,
            max_comments=max_comments,
            max_scrolls=max_scrolls,
            scroll_pause_sec=scroll_pause_sec,
            include_replies=include_replies,
            max_replies_per_comment=max_replies_per_comment,
            user_data_dir=user_data_dir,
        )
    except Exception as pw_exc:
        _cleanup_empty_dir(post_data_dir)
        if not is_photo_url and ydl_error is not None:
            raise RuntimeError(
                f"Không thể tự động tải media từ link TikTok `{url}` (yt-dlp: {ydl_error}; Photo Mode: {pw_exc}). "
                "Hãy kiểm tra kết nối mạng, cập nhật `yt-dlp -U`, hoặc dùng thư mục cục bộ qua `--input-dir`."
            ) from pw_exc
        raise

    bundle = _build_photo_bundle(url, post_data_dir, pw_photo)
    if need_pw_comments:
        crawled_csv = _write_comments_csv(pw_photo.get("comment_rows") or [], raw_csv_path)
    return bundle, crawled_csv


def _format_unix_ts(ts_value: Any) -> str:
    if not ts_value:
        return ""
    try:
        dt = datetime.fromtimestamp(int(ts_value), tz=timezone.utc).astimezone()
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError, OSError):
        return ""


def _build_comment_row(
    item: dict[str, Any],
    post_url: str,
    *,
    force_is_reply: bool = False,
    fallback_parent_id: str = "",
) -> dict[str, Any] | None:
    """Chuẩn hóa một object comment/reply TikTok thành dict đầy đủ metadata."""
    text = str(item.get("text") or "").strip()
    if not text:
        return None
    user = item.get("user") if isinstance(item.get("user"), dict) else {}
    cid = _clean_id(item.get("cid"))
    reply_id = _clean_id(item.get("reply_id"))
    reply_to_reply_id = _clean_id(item.get("reply_to_reply_id"))
    parent_id = reply_id or fallback_parent_id
    is_reply = bool(force_is_reply or parent_id)
    reply_to_username = (
        str(item.get("reply_to_username") or item.get("reply_to_nickname") or "").strip()
        if is_reply
        else ""
    )

    return {
        "comment": text,
        "comment_id": cid,
        "is_reply": is_reply,
        "parent_comment_id": parent_id if is_reply else "",
        "reply_to_comment_id": reply_to_reply_id if is_reply else "",
        "reply_to_username": reply_to_username,
        "username": str(user.get("unique_id") or "").strip(),
        "nickname": str(user.get("nickname") or "").strip(),
        "likes": int(item.get("digg_count") or 0),
        "reply_count": int(item.get("reply_comment_total") or 0),
        "created_at": _format_unix_ts(item.get("create_time")),
        "post_url": post_url,
    }


def _parse_comment_items(
    payload: dict[str, Any],
    post_url: str,
    *,
    is_reply_response: bool = False,
    include_replies: bool = True,
) -> list[dict[str, Any]]:
    """Chuyển JSON response của API bình luận TikTok thành danh sách dict chuẩn (gồm cả reply)."""
    if not isinstance(payload, dict):
        return []
    raw_comments = payload.get("comments") or []
    if not isinstance(raw_comments, list):
        return []

    rows: list[dict[str, Any]] = []
    for item in raw_comments:
        if not isinstance(item, dict):
            continue
        row = _build_comment_row(item, post_url, force_is_reply=is_reply_response)
        if row is not None:
            rows.append(row)

        if include_replies and not is_reply_response:
            embedded_replies = item.get("reply_comment")
            if isinstance(embedded_replies, list):
                parent_cid = row["comment_id"] if row is not None else _clean_id(item.get("cid"))
                for rep in embedded_replies:
                    if not isinstance(rep, dict):
                        continue
                    rep_row = _build_comment_row(
                        rep,
                        post_url,
                        force_is_reply=True,
                        fallback_parent_id=parent_cid,
                    )
                    if rep_row is not None:
                        rows.append(rep_row)
    return rows


def _extract_dom_fallback(
    page: Any,
    post_url: str,
    include_replies: bool = False,
) -> list[dict[str, Any]]:
    """Dự phòng đọc bình luận đã render sẵn trên DOM nếu API response xảy ra trước khi gắn listener."""
    try:
        dom_items = page.evaluate(
            r"""(includeReplies) => {
                const results = [];
                const pickItems = (nodes, isReply) => {
                    for (const el of nodes) {
                        const isSelfText = el.matches('[data-e2e="comment-level-1"], [data-e2e="comment-level-2"], [data-e2e="comment-text"]');
                        const nestedText = el.querySelector('[data-e2e="comment-text"], [data-e2e="comment-level-1"], [data-e2e="comment-level-2"]');
                        const textNode = nestedText || (isSelfText ? el : (el.querySelector('span, p') || el));
                        const text = (textNode.innerText || el.innerText || '').trim();
                        if (!text) continue;
                        let container = el.closest('[class*="DivCommentItemContainer"], [class*="DivReplyContainer"], [class*="DivCommentObjectWrapper"]');
                        if (!container) {
                            let cur = el.parentElement;
                            for (let d = 0; d < 4 && cur && cur !== document.body; d++) {
                                if (cur.querySelector('[data-e2e="comment-username-1"], [data-e2e="comment-username-2"], [data-e2e="comment-username"], a[href*="/@"]')) {
                                    container = cur;
                                    break;
                                }
                                cur = cur.parentElement;
                            }
                            if (!container) container = el.parentElement;
                        }
                        let username = '';
                        if (container) {
                            const userSel = isReply
                                ? '[data-e2e="comment-username-2"], [data-e2e="comment-username"], a[href*="/@"]'
                                : '[data-e2e="comment-username-1"], [data-e2e="comment-username"], a[href*="/@"]';
                            const uEl = container.querySelector(userSel);
                            if (uEl) username = (uEl.innerText || '').trim();
                        }
                        results.push({ comment: text, username, is_reply: isReply });
                    }
                };

                let lvl1 = Array.from(document.querySelectorAll('[data-e2e="comment-level-1"]'));
                if (!lvl1.length) {
                    lvl1 = Array.from(document.querySelectorAll('[class*="DivCommentItemContainer"]'));
                }
                pickItems(lvl1, false);

                if (includeReplies) {
                    let lvl2 = Array.from(document.querySelectorAll('[data-e2e="comment-level-2"]'));
                    if (!lvl2.length) {
                        lvl2 = Array.from(document.querySelectorAll('[class*="DivReplyContainer"] [data-e2e="comment-text"]'));
                    }
                    pickItems(lvl2, true);
                }
                return results;
            }""",
            include_replies,
        )
    except Exception:
        return []

    rows: list[dict[str, Any]] = []
    for item in dom_items or []:
        text = str(item.get("comment") or "").strip()
        if not text:
            continue
        rows.append(
            {
                "comment": text,
                "comment_id": "",
                "is_reply": bool(item.get("is_reply", False)),
                "parent_comment_id": "",
                "reply_to_comment_id": "",
                "reply_to_username": "",
                "username": str(item.get("username") or "").strip(),
                "nickname": "",
                "likes": 0,
                "reply_count": 0,
                "created_at": "",
                "post_url": post_url,
            }
        )
    return rows


def _collect_comments_sync(
    url: str,
    max_comments: int = 500,                  # Giới hạn số bình luận thu thập tối đa
    max_scrolls: int = 30,                    # Giới hạn số lần cuộn trang để tải thêm bình luận
    scroll_pause_sec: float = 1.2,            # Thời gian chờ tối đa sau mỗi lần cuộn (early-exit khi API về sớm)
    include_replies: bool = True,             # Có thu thập bình luận trả lời (reply) hay không
    max_replies_per_comment: int | None = 3,  # Giới hạn reply mỗi bình luận chính để tránh cào loãng
    browser_channel: str | None = "msedge",   # Trình duyệt Playwright channel (msedge, chrome, chromium, firefox, webkit)
    headless: bool = False,                   # Chạy trình duyệt ở chế độ không có giao diện
    interactive_pause: bool = True,           # Tạm dừng nếu chưa đăng nhập hoặc dính captcha
    user_data_dir: str | Path | None = DEFAULT_BROWSER_PROFILE_DIR,  # Lưu cookie/session giữa các lần chạy
) -> tuple[list[dict[str, Any]], str]:
    """Chạy Playwright Sync API tốc độ cao để thu thập comment TikTok."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise ImportError(
            "Chưa cài đặt `playwright`. Hãy chạy: pip install playwright"
        ) from exc

    collected: dict[str, dict[str, Any]] = {}
    api_warnings: list[str] = []
    resolved_url = url
    add_rows = _make_comment_adder(collected)

    loop_ctx = _windows_proactor_loop_context() if sys.platform == "win32" else contextlib.nullcontext()
    with loop_ctx:
        with sync_playwright() as p:
            context, page, is_persistent = _open_persistent_browser_context(
                p,
                browser_channel=browser_channel,
                headless=headless,
                user_data_dir=user_data_dir,
            )
            browser = getattr(context, "browser", None)
            try:
                def handle_response(response: Any) -> None:
                    is_main, is_reply = _classify_comment_api_url(response.url)
                    if not (is_main or (include_replies and is_reply)):
                        return
                    _process_comment_api_response(
                        response,
                        resolved_url,
                        is_reply=is_reply,
                        include_replies=include_replies,
                        add_rows=add_rows,
                        api_warnings=api_warnings,
                    )

                page.on("response", handle_response)

                print(f"Đang mở trình duyệt tới: {url}")
                page.goto(url, wait_until="domcontentloaded", timeout=60000)
                time.sleep(1.0)
                _dismiss_tiktok_login_modal(page)
                _wait_for_page_ready(page, collected=collected, max_wait_sec=5.0)
                if (
                    not collected
                    and not _has_loaded_comments_in_dom(page)
                    and not _has_blocking_captcha_or_login(page)
                ):
                    _dismiss_tiktok_login_modal(page)
                    _try_open_comments_panel(page)
                    _wait_for_page_ready(page, collected=collected, max_wait_sec=2.5)
                resolved_url = page.url

                logged_in = _is_logged_in_tiktok(context)
                blocked = _has_blocking_captcha_or_login(page) or (bool(api_warnings) and not collected)
                comments_ready = bool(collected) or _has_loaded_comments_in_dom(page)
                if interactive_pause and not headless and (not logged_in or blocked or not comments_ready):
                    profile_note = (
                        "hệ thống tự lưu cookie cho các lần sau"
                        if is_persistent
                        else "phiên tạm thời, không lưu cookie"
                    )
                    print(f"\n[Tạm dừng] Trên cửa sổ trình duyệt vừa mở ({profile_note}):")
                    if not comments_ready and logged_in and not blocked:
                        print(
                            "  - Chưa thấy bình luận tải lên — hãy kiểm tra trình duyệt, tải lại trang (F5), "
                            "hoàn tất captcha (nếu có) hoặc bấm mở mục bình luận."
                        )
                    else:
                        print("  1. Đăng nhập tài khoản TikTok (chỉ cần làm 1 lần duy nhất) hoặc đóng popup.")
                        print("  2. Hoàn tất xác minh Captcha (nếu có) và mở phần bình luận.")
                    input("Khi khu vực bình luận đã sẵn sàng, nhấn Enter tại đây để thu thập...")
                    _wait_for_page_ready(page, collected=collected, max_wait_sec=2.5)
                elif logged_in:
                    print("[Tối ưu] Đã nhận diện phiên đăng nhập TikTok lưu sẵn và khu vực bình luận đã sẵn sàng.")

                resolved_url = page.url
                _scroll_and_collect_comments_on_page(
                    page=page,
                    collected=collected,
                    add_rows=add_rows,
                    get_resolved_url=lambda: resolved_url,
                    max_comments=max_comments,
                    max_scrolls=max_scrolls,
                    scroll_pause_sec=scroll_pause_sec,
                    include_replies=include_replies,
                    max_replies_per_comment=max_replies_per_comment,
                )
            finally:
                try:
                    context.close()
                except Exception:
                    pass
                finally:
                    if not is_persistent and browser is not None:
                        try:
                            browser.close()
                        except Exception:
                            pass

    rows = list(collected.values())[:max_comments]
    return rows, resolved_url


def crawl_tiktok_comments(
    url: str,
    output_csv: str | Path | None = None,
    data_dir: str | Path = "data",
    max_comments: int = 500,
    max_scrolls: int = 30,
    scroll_pause_sec: float = 1.2,
    include_replies: bool = True,
    max_replies_per_comment: int | None = 3,
    browser_channel: str | None = "msedge",
    headless: bool = False,
    interactive_pause: bool = True,
    user_data_dir: str | Path | None = DEFAULT_BROWSER_PROFILE_DIR,
) -> tuple[list[dict[str, Any]], str]:
    """Thu thập bình luận TikTok và lưu ra data/<post_id>/raw_comments.csv (utf-8-sig)."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        rows, resolved_url = executor.submit(
            _collect_comments_sync,
            url,
            max_comments,
            max_scrolls,
            scroll_pause_sec,
            include_replies,
            max_replies_per_comment,
            browser_channel,
            headless,
            interactive_pause,
            user_data_dir,
        ).result()

    post_id = extract_post_id(resolved_url)
    out_path = (
        Path(output_csv)
        if output_csv is not None
        else Path(data_dir) / post_id / "raw_comments.csv"
    )
    saved_csv = _write_comments_csv(rows, out_path)
    return rows, saved_csv


def _normalize_comments_df(df: pd.DataFrame, comment_col: str) -> pd.DataFrame:
    """Chuẩn hóa DataFrame bình luận và giữ lại các cột metadata quan trọng."""
    out = df.reset_index(drop=True)
    if "reply_id" in out.columns:
        if "comment_id" not in out.columns:
            out["comment_id"] = ""
        if "is_reply" not in out.columns:
            out["is_reply"] = False

        has_parent_ids = "parent_comment_id" in out.columns
        if not has_parent_ids:
            out["parent_comment_id"] = ""
        else:
            out["parent_comment_id"] = (
                out["parent_comment_id"].fillna("").astype(str).map(_clean_id)
            )

        reply_ids = out["reply_id"].fillna("").astype(str).map(_clean_id)
        out["comment_id"] = out["comment_id"].fillna("").astype(str).map(_clean_id)
        out["is_reply"] = out["is_reply"].map(_parse_bool)

        current_parent_id = ""
        for index in out.index:
            rid = reply_ids.at[index]
            is_rep = bool(rid) or bool(out.at[index, "is_reply"])
            if rid:
                out.at[index, "comment_id"] = rid
            if is_rep:
                out.at[index, "is_reply"] = True
                if not has_parent_ids:
                    out.at[index, "parent_comment_id"] = current_parent_id
                else:
                    out.at[index, "parent_comment_id"] = _clean_id(
                        out.at[index, "parent_comment_id"]
                    )
            else:
                if not has_parent_ids:
                    out.at[index, "parent_comment_id"] = ""
                current_parent_id = _clean_id(out.at[index, "comment_id"])

        out = out.drop(columns=["reply_id"])

    out["comment"] = out[comment_col].fillna("").astype(str).str.strip()
    out = out[out["comment"] != ""].reset_index(drop=True)

    if "is_reply" not in out.columns and "comment_type" in out.columns:
        out["is_reply"] = (
            out["comment_type"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
            .isin({"trả lời", "tra loi", "reply", "phản hồi"})
        )

    defaults: dict[str, Any] = {
        "comment_id": "",
        "is_reply": False,
        "parent_comment_id": "",
        "reply_to_comment_id": "",
        "reply_to_username": "",
        "username": "",
        "nickname": "",
        "likes": 0,
        "reply_count": 0,
        "created_at": "",
        "post_url": "",
    }
    for col, default_val in defaults.items():
        if col not in out.columns:
            out[col] = default_val
        elif col == "is_reply":
            out[col] = out[col].map(_parse_bool)
        elif col in {"likes", "reply_count"}:
            cleaned_num = (
                out[col]
                .fillna("0")
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
            )
            out[col] = pd.to_numeric(cleaned_num, errors="coerce").fillna(0).astype(int)
        elif col in {"comment_id", "parent_comment_id", "reply_to_comment_id"}:
            out[col] = out[col].fillna("").astype(str).map(_clean_id)
        else:
            out[col] = out[col].fillna("").astype(str)

    ordered = list(_NORMALIZED_COMMENT_COLUMNS)
    extra_cols = [c for c in out.columns if c not in ordered and c != comment_col]
    return out[ordered + extra_cols]


_TABULAR_ID_DTYPES: dict[str, Any] = {
    "comment_id": str,
    "reply_id": str,
    "parent_comment_id": str,
    "reply_to_comment_id": str,
    "reply_to_username": str,
    "username": str,
    "nickname": str,
}


def _build_csv_id_dtypes(path: Path) -> dict[str, Any]:
    """Áp dụng kiểu str cho cả tiêu đề 1 dòng và tiêu đề 2 dòng ('col\\n(mô tả)') để không mất độ chính xác ID."""
    dtypes: dict[str, Any] = dict(_TABULAR_ID_DTYPES)
    try:
        header_df = pd.read_csv(path, encoding="utf-8-sig", nrows=0)
        for raw_col in header_df.columns:
            base_col = str(raw_col).split("\n", 1)[0].strip()
            if base_col in _TABULAR_ID_DTYPES:
                dtypes[str(raw_col)] = str
    except Exception:
        pass
    return dtypes


def _select_comment_column(
    columns: Sequence[Any],
    text_column: str | None,
    source_path: Path,
) -> str:
    """Chọn cột chứa nội dung bình luận từ DataFrame tabular (hỗ trợ tiêu đề 1 dòng và 2 dòng)."""
    col_strs = [str(c) for c in columns]
    if text_column is not None:
        if text_column in col_strs:
            return text_column
        raise ValueError(
            f"Không tìm thấy cột `{text_column}` trong {source_path}. Các cột hiện có: {col_strs}"
        )

    lower_map = {c.lower(): c for c in col_strs}
    for candidate in COMMENT_COLUMN_CANDIDATES:
        if candidate in lower_map:
            return lower_map[candidate]
    return col_strs[0]


def load_comments_dataframe(
    comments_source: str | Path | Sequence[str],
    text_column: str | None = None,
) -> pd.DataFrame:
    """Đọc bình luận từ list Python hoặc file CSV / JSON (hỗ trợ cả CSV 1 dòng/ai_* và 2 dòng/gemma_* cũ)."""
    if not isinstance(comments_source, (str, Path)):
        rows = [
            {"comment": str(item).strip()}
            for item in comments_source
            if str(item).strip()
        ]
        if not rows:
            return _normalize_comments_df(pd.DataFrame(columns=["comment"]), "comment")
        return _normalize_comments_df(pd.DataFrame(rows), "comment")

    path = Path(comments_source)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file comment: {path}")

    ext = path.suffix.lower()
    if ext == ".csv":
        csv_dtypes = _build_csv_id_dtypes(path)
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=csv_dtypes)
        if df.empty:
            return _normalize_comments_df(pd.DataFrame(columns=["comment"]), "comment")

        df.columns = [str(c).split("\n", 1)[0].strip() for c in df.columns]
        col = _select_comment_column(list(df.columns), text_column=text_column, source_path=path)
        return _normalize_comments_df(df, col)

    if ext == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            if "comments" in data and isinstance(data["comments"], list):
                data = data["comments"]
            else:
                raise ValueError("File JSON dạng object cần có key `comments` chứa danh sách.")
        if not isinstance(data, list):
            raise ValueError("File JSON comment phải là danh sách chuỗi hoặc object.")

        dict_rows: list[dict[str, Any]] = []
        for item in data:
            if isinstance(item, str):
                if item.strip():
                    dict_rows.append({"comment": item.strip()})
            elif isinstance(item, dict):
                key = text_column
                if key is None:
                    lower_map = {k.lower(): k for k in item.keys()}
                    for candidate in COMMENT_COLUMN_CANDIDATES:
                        if candidate in lower_map:
                            key = lower_map[candidate]
                            break
                    if key is None and item:
                        key = next(iter(item.keys()))
                if key and item.get(key) is not None and str(item[key]).strip():
                    row_copy = dict(item)
                    row_copy["comment"] = str(item[key]).strip()
                    dict_rows.append(row_copy)

        if not dict_rows:
            return _normalize_comments_df(pd.DataFrame(columns=["comment"]), "comment")
        return _normalize_comments_df(pd.DataFrame(dict_rows), "comment")

    raise ValueError(
        f"Định dạng file comment chưa hỗ trợ: {path.suffix} "
        "(chỉ hỗ trợ .csv, .json)"
    )