"""Điểm xuất công khai cho package `src.ingestion`.

Tập hợp cấu trúc dữ liệu `TikTokMediaBundle` và các hàm thu thập bài đăng,
tải media, trích hashtag/post ID và nạp bình luận TikTok từ `tiktok_collector`.
"""

# Nhóm Ingestion: tái xuất cấu trúc media bundle và các hàm thu thập/nạp bình luận TikTok
from src.ingestion.tiktok_collector import (
    TikTokMediaBundle,
    collect_tiktok_post,
    crawl_tiktok_comments,
    download_tiktok_media,
    extract_hashtags,
    extract_post_id,
    load_comments_dataframe,
)

# Danh sách API công khai của package thu thập dữ liệu
__all__ = [
    "TikTokMediaBundle",
    "collect_tiktok_post",
    "crawl_tiktok_comments",
    "download_tiktok_media",
    "extract_hashtags",
    "extract_post_id",
    "load_comments_dataframe",
]
