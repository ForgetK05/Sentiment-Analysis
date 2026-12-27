"""Giai đoạn 2 của pipeline: tiền xử lý, lọc nhiễu và tách từ bình luận TikTok.

Luồng dữ liệu chính:
1. Trích xuất hồ sơ ngữ cảnh từ ``media_context`` để bảo vệ thực thể video và tính độ bám sát.
2. Chuẩn hóa emoji dạng chữ TikTok, ký tự Unicode cách điệu và teencode tiếng Việt.
3. Nhận diện ngôn ngữ bình luận (``vi``, ``en``, ``other``) bằng dấu tiếng Việt, mẫu ký tự và từ điển.
4. Lọc bình luận nhiễu theo 7 mã lý do ``FILTERED_*`` và đánh dấu bình luận trùng lặp.
5. Tách từ tiếng Việt bằng ``underthesea`` (hoặc regex fallback), chấm điểm ``context_relevance``/``is_on_topic``.
6. Trích xuất từ khóa nổi bật bằng TF-IDF cho toàn bộ, nhóm tích cực (``POS``) và tiêu cực (``NEG``).
"""

# Cho phép dùng chú thích kiểu mới (PEP 563) tương thích nhiều phiên bản Python
from __future__ import annotations

# Thư viện chuẩn xử lý regex, chuẩn hóa Unicode và mô hình dữ liệu dạng dataclass
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

# Tính toán ma trận điểm tương đồng cosine và trung bình TF-IDF
import numpy as np

# Chuẩn hóa biểu tượng cảm xúc dạng chữ của TikTok sang emoji Unicode tương ứng
TIKTOK_TEXT_EMOJI_MAP: dict[str, str] = {
    # Nhóm cười và tích cực nhẹ
    "[cười chảy nước mắt]": "😂",
    "[cười to tán thành]": "😂",
    "[cười lớn]": "😆",
    "[cười]": "😄",
    "[cười nhếch mép]": "😏",
    "[cười thầm]": "🤭",
    # Nhóm buồn, khóc và tức giận
    "[khóc]": "😭",
    "[khóc lớn]": "😭",
    "[buồn]": "😢",
    "[tức giận]": "😠",
    "[giận dữ]": "😠",
    "[nổi giận]": "😡",
    # Nhóm sợ hãi và bất ngờ
    "[sợ]": "😱",
    "[hoảng sợ]": "😨",
    "[ngạc nhiên]": "😮",
    "[sửng sốt]": "😲",
    # Nhóm yêu thích, khen ngợi và biểu cảm khác
    "[tim]": "❤️",
    "[yêu]": "❤️",
    "[thích]": "👍",
    "[vỗ tay]": "👏",
    "[tuyệt vời]": "🤩",
    "[chán nản]": "😒",
    "[im lặng]": "🤫",
}

# Ánh xạ teencode tiếng Việt phổ biến; loại bỏ các từ viết tắt đa nghĩa ("bt", "v", "t")
TEENCODE_MAP: dict[str, str] = {
    # Biến thể phủ định của "không"
    "ko": "không",
    "k": "không",
    "kh": "không",
    "hk": "không",
    "hok": "không",
    "kg": "không",
    "khum": "không",
    "hong": "không",
    "hông": "không",
    "hem": "không",
    "hổng": "không",
    # Từ rút gọn thường gặp trong bình luận mạng xã hội
    "dc": "được",
    "đc": "được",
    "mn": "mọi người",
    "sp": "sản phẩm",
    "cx": "cũng",
    "vs": "với",
    "ntn": "như thế nào",
    "đr": "đúng rồi",
    "mik": "mình",
    "mk": "mình",
    "bth": "bình thường",
    # Từ lóng, sai chính tả nhẹ và khẩu ngữ cuối câu
    "ghéc": "ghét",
    "get": "ghét",
    "ngta": "người ta",
    "nhìu": "nhiều",
    "wa": "quá",
    "wá": "quá",
    "iu": "yêu",
    "trc": "trước",
    "nx": "nữa",
    "lun": "luôn",
    "thui": "thôi",
    "zay": "vậy",
    "zậy": "vậy",
    "oke": "ok",
    "okela": "ok",
    "j": "gì",
}

# Biên dịch trước regex thay thế emoji và teencode theo thứ tự khóa dài trước để tránh khớp con sai
_TIKTOK_EMOJI_PATTERN = re.compile(
    "|".join(re.escape(k) for k in sorted(TIKTOK_TEXT_EMOJI_MAP, key=len, reverse=True)),
    flags=re.IGNORECASE,
)
_TEENCODE_PATTERN = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(k) for k in sorted(TEENCODE_MAP, key=len, reverse=True)) + r")(?!\w)",
    flags=re.IGNORECASE,
)
# Regex làm sạch URL, @mention, #hashtag, ký tự lặp kéo dài và khoảng trắng thừa
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+|vt\.tiktok\.com/\S+", flags=re.IGNORECASE)
_MENTION_PATTERN = re.compile(r"@\S+")
_HASHTAG_PATTERN = re.compile(r"#[^\s#]+")
_REPEAT_CHAR_PATTERN = re.compile(r"(.)\1{3,}")
_WHITESPACE_PATTERN = re.compile(r"\s+")
# Regex kiểm tra sự hiện diện chữ cái và phát hiện câu chỉ gồm số/dấu câu/emoji
_ALPHA_PATTERN = re.compile(r"[^\W\d_]", flags=re.UNICODE)
_PURE_PUNCT_OR_EMOJI_PATTERN = re.compile(r"^[\W\d_]+$", flags=re.UNICODE)

# Ký tự thuần Việt không xuất hiện trong tiếng Tây Ban Nha, Bồ Đào Nha hay Pháp
_VI_UNIQUE_DIACRITIC_PATTERN = re.compile(
    r"[ăđơưảạằắẳẵặầấẩẫậẻẽẹềếểễệỉĩịỏọồốổỗộờớởỡợủũụừứửữựỳýỷỹỵ]",
    flags=re.IGNORECASE,
)
# Toàn bộ nguyên âm/phụ âm mang dấu tiếng Việt (bao gồm cả dấu dùng chung với ngôn ngữ Latin khác)
_VI_DIACRITIC_PATTERN = re.compile(
    r"[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]",
    flags=re.IGNORECASE,
)
# Ký tự đặc trưng của các ngôn ngữ Latin khác và thanh điệu Pinyin
_OTHER_LATIN_UNIQUE_CHARS = re.compile(
    r"[ñ¿¡çßäöüåøæłżźśńćšžčřğşāēīōūǖǎěǐǒǔǚǜ]",
    flags=re.IGNORECASE,
)
# Mẫu đặc trưng tiếng Bồ Đào Nha (-ão/-ãos/-ães) và chuỗi cười kkkk
_OTHER_LATIN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b[a-zà-ỹ]*ã(?:o|os|es)\b", flags=re.IGNORECASE),
    re.compile(r"\bk{4,}\b", flags=re.IGNORECASE),
)
# Chữ cái hoặc cụm phụ âm không tồn tại trong âm tiết chuẩn tiếng Việt
_NON_VI_WORD_STRUCTURE_RE = re.compile(
    r"[fjwz]|(?:pr|pl|br|bl|cr|cl|dr|fr|fl|gr|gl|ll|rr|ss|lh)",
    flags=re.IGNORECASE,
)

# Chữ cái phi-Latin (Trung, Nhật, Hàn, Cyrillic, Ả Rập, Thái, Devanagari, Hy Lạp, Hebrew)
_NON_LATIN_SCRIPT_PATTERN = re.compile(
    r"[\u0370-\u03FF\u0400-\u052F\u0590-\u05FF\u0600-\u06FF\u0900-\u097F"
    r"\u0E00-\u0E7F\u1100-\u11FF\u3040-\u30FF\u3130-\u318F\u4E00-\u9FFF\uAC00-\uD7AF]"
)

# Từ gọi bạn/tiếng gọi đi kèm @mention hoặc tên riêng trong bình luận tag bạn bè
_FRIEND_CALL_WORDS = {
    "ơi", "oi", "nè", "ne", "kìa", "kia", "đây", "day", "vào", "vao",
    "xem", "coi", "đi", "di", "này", "nay", "ê", "nhé", "nhe", "nha",
    "hả", "ha", "đó", "do", "bạn", "ban", "mày", "may", "tao", "tui",
    "bro", "sis", "look", "see", "watch", "this", "here", "yo", "hey",
}

# Token seeding, tương tác rỗng hoặc thán từ ngắn không mang thông tin cảm xúc
_MEANINGLESS_TOKENS = {
    "viral", "fyp", "fpy", "xuhuong", "xu hướng", "xh", "tem", "first",
    "top", "hóng", "hong", "chấm", "cham", "up", "fl", "follow", "ib",
    "inbox", "link", "share", "cmt", "comment", "ok", "oke", "ừ", "uh",
    "ờ", "à", "ha", "hả", "ủa", "tr", "ui", "real", "fr",
}

# Mẫu quảng cáo bán hàng, tuyển cộng tác viên, dẫn link và số điện thoại Việt Nam
_SPAM_AD_PATTERNS = [
    re.compile(r"\bvào\s+shop\s+em\b", flags=re.IGNORECASE),
    re.compile(r"\bsắm\s+đồ\b.*\bshop\b", flags=re.IGNORECASE),
    re.compile(r"\binbox\s+(?:tư\s+vấn|mua|đặt|ngay)\b", flags=re.IGNORECASE),
    re.compile(r"\b(?:liên\s+hệ|lh|add|nhắn)\s*zalo\b", flags=re.IGNORECASE),
    re.compile(r"\btuyển\s+(?:ctv|cộng\s+tác\s+viên|sỉ|lẻ)\b", flags=re.IGNORECASE),
    re.compile(r"\bkiếm\s+tiền\s+online\b", flags=re.IGNORECASE),
    re.compile(r"\bgiỏ\s+hàng\s+góc\s+trái\b", flags=re.IGNORECASE),
    re.compile(r"\bsăn\s+sale\b", flags=re.IGNORECASE),
    re.compile(r"\blink\s+mua\b", flags=re.IGNORECASE),
    re.compile(r"(?<!\d)0[35789]\d{8}(?!\d)"),
]

# Stopword trung tính tiếng Việt (giữ lại từ phủ định và phó từ cường độ cho mô hình ML)
_VI_NEUTRAL_STOPWORDS = {
    "là", "của", "và", "các", "những", "thì", "mà", "ở", "tại", "cho",
    "về", "với", "từ", "trong", "ngoài", "trên", "dưới", "khi", "lúc",
    "này", "đó", "kia", "ấy", "nọ", "một", "hai", "ba", "bốn", "năm",
    "cái", "con", "chiếc", "người", "ai", "gì", "nào", "đâu", "sao",
    "vậy", "thế", "nhé", "nha", "ạ", "ơi", "á", "à", "ừ", "ờ", "thôi",
    "lun", "luôn", "rồi", "òi", "đã", "đang", "sẽ", "cũng", "đều",
    "vẫn", "còn", "lại", "ra", "vào", "lên", "xuống", "đi", "đến", "tới",
    "bằng", "như", "theo", "để", "nên", "nếu", "vì", "do", "bởi", "tuy",
    "nhưng", "hoặc", "hay_là", "rằng", "mình", "tui", "tôi", "tao", "mày",
    "bạn", "anh", "chị", "em", "ông", "bà", "ổng", "bả", "ảnh", "chú",
    "cô", "bác", "mọi_người", "người_ta",
}

# Stopword trung tính tiếng Anh dùng chung cho nhận diện ngôn ngữ và lọc đặc trưng TF-IDF
_EN_NEUTRAL_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "when",
    "where", "why", "how", "what", "which", "who", "whom", "whose",
    "this", "that", "these", "those", "is", "am", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "shall", "should", "can", "could", "may", "might",
    "must", "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "up", "about", "into", "over", "after", "before", "under", "again",
    "further", "once", "here", "there", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "only", "own",
    "same", "so", "than", "too", "very", "just", "now", "i", "me", "my",
    "myself", "we", "our", "ours", "you", "your", "yours", "he", "him",
    "his", "she", "her", "hers", "it", "its", "they", "them", "their",
    "im", "i'm", "it's", "that's", "there's", "don't", "doesn't", "didn't",
    "can't", "won't", "isn't", "aren't", "as", "because", "until", "while",
    "get", "got", "going", "go", "make", "made", "one", "two", "see",
    "say", "says", "said", "way", "bro", "man", "guy", "guys",
}

# Tập từ nhận diện tiếng Anh: hợp stopword trung tính với từ lóng/cảm xúc TikTok phổ biến
_EN_SIGNAL_WORDS = _EN_NEUTRAL_STOPWORDS | {
    "peak", "peakk", "peakkk", "fire", "cute", "love", "hate", "good",
    "bad", "nice", "wow", "edit", "edits", "movie", "movies", "video",
    "scared", "afraid", "holy", "shit", "fuck", "fuckin", "fucking",
    "freaking", "smooth", "damn", "best", "worst", "sad", "happy",
    "angry", "lol", "lmao", "omg", "wtf", "ngl", "tbh", "goat", "goated",
    "amazing", "incredible", "awesome", "cool", "insane", "crazy", "merry",
    "christmas", "time", "left", "repost", "reposts", "task", "mask",
    "think", "wants", "want", "family", "feel", "feeling", "quiet",
    "ride", "angel", "gold", "hard", "find", "even", "used", "less",
    "witnessing", "transition", "transitions", "cinema", "masterpiece",
    "cringe", "trash", "mid", "boring", "disappointed", "terrible",
    "great", "perfect", "december", "doom", "marvel",
}

# Từ vựng tiếng Việt không dấu rõ nghĩa để phân biệt với ASCII tiếng Anh/ngoại ngữ
_VI_UNACCENTED_WORDS = {
    "khong", "khum", "hong", "duoc", "dc", "lam",
    "vui", "buon", "ghet", "thuong", "yeu", "thich", "nguoi", "minh",
    "tui", "may", "anh", "chi", "ong", "troi",
    "choy", "nha", "nhe", "nhaa", "lun", "thui", "zay", "vay",
    "dau", "roi", "nay", "kia", "cai",
    "xem", "coi", "hay", "xau", "dep", "gioi", "dinh",
    "ghec", "chan", "oai", "kieu", "nhin", "nghe", "noi", "biet", "bt",
    "nhung", "nhug", "truyen", "cam", "hung", "khac", "chuyen", "thay",
    "cung", "nhieu", "doi", "phut", "giay", "ngay", "thang", "nam",
}

# Các từ ngắn tiếng Việt không dấu dễ trùng với tiếng Bồ Đào Nha/Tây Ban Nha (chỉ tính khi đủ tín hiệu)
_VI_AMBIGUOUS_UNACCENTED_WORDS = {
    "te", "do", "em", "sao", "nao", "tao", "oi", "ba", "qua", "la", "ma", "co", "di", "ra", "vo",
}

# Từ phổ biến của các ngôn ngữ Latin khác để lọc nhãn 'other'
_OTHER_LATIN_STOPWORDS = {
    # Nhóm tiếng Tây Ban Nha và Bồ Đào Nha
    "que", "para", "muy", "esto", "pero", "gracias", "hola", "como", "una",
    "los", "las", "por", "con", "não", "muito", "você", "uma", "isso", "obrigado",
    "todo", "toda", "todos", "el", "la", "de", "en", "pro", "cada", "dia", "día",
    "buen", "buena", "bueno", "este", "esta", "está", "são", "mas", "dos", "nos",
    "tudo", "mais", "odio", "raiva", "nada", "destruir", "publicación", "emocionada",
    "abandonem", "amargura", "perdoem", "outros",
    "um", "com", "ele", "ela", "eles", "elas", "nao", "sao", "tao", "sim", "bem",
    "essa", "esse", "mano", "tem", "pra", "vai", "foi", "tinha", "gente", "boa",
    "legais", "quando", "cuando", "algo", "tambien", "también", "había", "habia",
    "personas", "mayores", "porque", "qué", "eso", "son", "malas", "só", "dá", "é",
    "das", "nas", "pelo", "pela", "del", "al", "lo", "sin", "sobre", "hace", "solo",
    "ves", "hermoso", "llena", "sentimiento", "contigo", "serem", "acabou", "sair",
    "banheiro", "papel", "sorriso", "grande", "abri", "lava", "muie", "mil",
    "perguntando", "musica", "coisa", "falta", "unica", "reconhecimento",
    "tranquilo", "equivocas", "creés", "déjame",
    # Nhóm tiếng Pháp
    "c'est", "très", "je", "suis", "merci", "avec", "pour", "pas", "une", "les", "mais",
    # Nhóm tiếng Indonesia và Mã Lai
    "yang", "tidak", "ini", "dengan", "untuk", "sekali", "aku", "kamu", "dan", "dari", "banget",
    # Nhóm tiếng Đức, Ý và Thổ Nhĩ Kỳ
    "ich", "und", "nicht", "das", "ist", "sehr", "ein", "mit", "die", "der",
    "che", "per", "sono", "molto", "grazie", "bir", "çok", "için", "değil",
}

# Tín hiệu phát hiện mỉa mai: emoji cười, từ tiêu cực và câu trích dẫn trong ngoặc kép
_LAUGH_EMOJI_PATTERN = re.compile(r"[😂🤣😆🤡]|:\)\)+|=+\)+")
_NEGATIVE_SIGNAL_WORDS = (
    "ghét", "thù", "vô duyên", "mắc ói", "cay cú", "chán", "trù",
    "khinh", "đơm đặt", "tự ti", "ganh tị", "phốt", "drama", "tệ",
    "dở", "lố", "tào lao", "báo công an", "tội nghiệp", "cảm lạnh",
    "oải", "nặng nề", "hate", "trash", "mid", "awful", "terrible",
    "worst", "cringe", "boring", "disappointed",
)
_QUOTED_IRONY_PATTERN = re.compile(r'["“][^"”]{4,}["”]')

# Dấu hiệu bày tỏ quan điểm/cảm xúc giúp không lọc nhầm bình luận ngắn là tên bạn bè
_OPINION_OR_EMOTION_MARKERS = {
    # Nhóm tiếng Việt
    "hay", "dở", "tệ", "ghét", "thích", "yêu", "thương", "vui", "buồn",
    "giận", "tức", "sợ", "lo", "đẹp", "xấu", "giỏi", "ngu", "khùng",
    "đỉnh", "chán", "tội", "khổ", "thật", "đúng", "sai", "không", "chẳng",
    "chưa", "quá", "lắm", "duyên", "tử tế", "vô duyên", "bình thường",
    "hóng", "ảo", "ganh",
    # Nhóm tiếng Anh
    "holy", "fuck", "fuckin", "fucking", "shit", "peak", "fire", "cute",
    "good", "bad", "nice", "wow", "no", "way", "love", "hate", "scared",
    "damn", "smooth", "crazy", "insane", "amazing", "incredible", "awesome",
    "best", "worst", "lol", "lmao", "omg", "wtf", "transition", "edit",
    "great", "cool", "mid", "trash", "cringe", "sad", "happy", "angry",
}


@dataclass
class PreprocessedComment:
    """Kết quả tiền xử lý, lọc nhiễu, nhận diện ngôn ngữ và chấm độ bám sát cho một bình luận."""

    original_text: str
    cleaned_text: str
    segmented_text: str
    ml_text: str
    tokens: list[str]
    language: str  # "vi" | "en" | "other"
    is_valid: bool
    filter_reason: str
    is_duplicate: bool
    has_sarcasm_signal: bool
    matched_video_terms: list[str] = field(default_factory=list)
    context_relevance: float = 0.0
    is_on_topic: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Chuyển đổi bản ghi ``PreprocessedComment`` sang dictionary để xuất báo cáo hoặc JSON."""
        # Dùng ``asdict`` để sao chép đệ quy cả các trường danh sách
        return asdict(self)


def _coerce_context_dict(media_context: Any) -> dict[str, Any] | None:
    """Chuẩn hóa ``media_context`` (dict hoặc đối tượng có ``to_dict``) thành dictionary.

    Args:
        media_context: Ngữ cảnh video truyền vào pipeline tiền xử lý.

    Returns:
        Dictionary ngữ cảnh hợp lệ, hoặc ``None`` nếu rỗng/không đúng định dạng.
    """
    if media_context is None:
        return None
    # Ưu tiên gọi ``to_dict()`` nếu ngữ cảnh là dataclass/model từ Stage 1
    if hasattr(media_context, "to_dict"):
        data = media_context.to_dict()
        return data if isinstance(data, dict) else None
    # Nếu đã là dict thì giữ nguyên tham chiếu
    if isinstance(media_context, dict):
        return media_context
    return None


def _split_context_term_candidates(raw_items: Sequence[Any]) -> list[str]:
    """Tách các thực thể và từ khóa từ danh sách thô, bao gồm cả cụm trong ngoặc đơn và dấu phân cách.

    Args:
        raw_items: Chuỗi phần tử thô lấy từ ``doi_tuong_chinh`` hoặc ``tu_khoa``.

    Returns:
        Danh sách thuật ngữ đã làm sạch, khử trùng lặp không phân biệt hoa thường.
    """
    # Loại stopword trung tính và token vô nghĩa để tránh bảo vệ nhầm từ chung chung
    combined_stopwords = _VI_NEUTRAL_STOPWORDS | _EN_NEUTRAL_STOPWORDS | _MEANINGLESS_TOKENS
    candidates: list[str] = []
    seen_low: set[str] = set()

    def _add(term: str) -> None:
        """Làm sạch, kiểm tra hợp lệ và thêm một thuật ngữ ứng viên nếu chưa trùng."""
        # Bỏ dấu câu ở hai đầu và gom khoảng trắng nội bộ
        cleaned = _WHITESPACE_PATTERN.sub(" ", term.strip(" .,!?;:\"'()[]{}")).strip()
        if len(cleaned) < 2:
            return
        # Chuẩn hóa chữ thường để đối chiếu trùng lặp và stopword
        low = cleaned.lower()
        if low in combined_stopwords or low in seen_low:
            return
        # Bỏ qua các mảnh chỉ chứa số hoặc ký hiệu
        if not _ALPHA_PATTERN.search(cleaned):
            return
        seen_low.add(low)
        candidates.append(cleaned)

    for raw in raw_items:
        text = str(raw or "").strip()
        if not text:
            continue
        # Tách phần trong ngoặc đơn trước, ví dụ: "Các cường quốc (Mỹ, Châu Âu)"
        for group in re.findall(r"\(([^)]+)\)", text):
            for part in re.split(r"[,;/|]", group):
                _add(part)
        # Sau đó tách phần bên ngoài ngoặc theo các dấu phân cách thông dụng
        outer = re.sub(r"\([^)]*\)", " ", text)
        for part in re.split(r"[,;/|]", outer):
            _add(part)
        # Giữ lại nguyên cụm gốc để khớp được cả tên đầy đủ
        _add(text)

    return candidates


def _extract_media_context_profile(media_context: Any) -> dict[str, Any] | None:
    """Trích xuất tập thuật ngữ bảo vệ và văn bản tham chiếu ngữ cảnh từ ``media_context``.

    Args:
        media_context: Dữ liệu mô tả video từ Stage 1 (dict hoặc đối tượng có ``to_dict``).

    Returns:
        Dictionary chứa ``terms``, ``protected_terms``, regex đã biên dịch và tài liệu BoW tham chiếu;
        trả về ``None`` nếu không đủ thông tin ngữ cảnh.
    """
    data = _coerce_context_dict(media_context)
    if not data:
        return None

    # Đọc danh sách thực thể chính và từ khóa; chấp nhận cả chuỗi phân tách bởi dấu phẩy
    raw_entities = data.get("doi_tuong_chinh") or []
    raw_keywords = data.get("tu_khoa") or []
    if isinstance(raw_entities, str):
        raw_entities = [s.strip() for s in raw_entities.split(",") if s.strip()]
    if isinstance(raw_keywords, str):
        raw_keywords = [s.strip() for s in raw_keywords.split(",") if s.strip()]

    # Tách ứng viên thuật ngữ và hạ chữ thường để tra cứu nhanh tập từ được bảo vệ
    terms = _split_context_term_candidates([*raw_entities, *raw_keywords])
    protected_terms = {t.lower() for t in terms}

    # Gom các trường văn bản mô tả video để tạo tài liệu tham chiếu TF-IDF đầy đủ
    text_parts: list[str] = []
    for key in ("chu_de_chinh", "tom_tat_ngan", "quan_diem_noi_dung", "caption"):
        val = str(data.get(key) or "").strip()
        if val:
            text_parts.append(val)
    for key in ("doi_tuong_chinh", "tu_khoa", "chi_tiet_va_luan_diem", "chu_tren_man_hinh"):
        items = data.get(key) or []
        if isinstance(items, str):
            items = [items]
        for item in items:
            s = str(item or "").strip()
            if s:
                text_parts.append(s)
    # Bỏ mốc thời gian [MM:SS-MM:SS] và cắt 1.500 ký tự đầu của transcript để tránh làm loãng TF-IDF
    transcript = str(data.get("transcript") or "").strip()
    clean_tr = re.sub(r"\[\d{2}:\d{2}-\d{2}:\d{2}\]", " ", transcript)[:1500] if transcript else ""
    if clean_tr:
        text_parts.append(clean_tr)

    # Làm sạch URL và dấu # trước khi dựng tài liệu bag-of-words tham chiếu tổng hợp
    raw_ref = " ".join(text_parts)
    raw_ref = _URL_PATTERN.sub(" ", raw_ref)
    raw_ref = raw_ref.replace("#", " ")
    reference_doc = _build_context_bow_doc(raw_ref)

    # Dựng thêm tài liệu tham chiếu chỉ từ caption và transcript gốc để tăng độ phủ từ vựng thực tế
    caption_part = str(data.get("caption") or "").strip()
    raw_media_text = _URL_PATTERN.sub(" ", f"{caption_part} {clean_tr}").replace("#", " ")
    media_text_doc = _build_context_bow_doc(raw_media_text)

    if not terms and not reference_doc and not media_text_doc:
        return None

    # Biên dịch sẵn một regex alternation duy nhất cho cả batch bình luận
    terms_pattern, terms_canonical = _compile_terms_matcher(terms)

    return {
        "terms": terms,
        "protected_terms": protected_terms,
        "terms_pattern": terms_pattern,
        "terms_canonical": terms_canonical,
        "reference_doc": reference_doc,
        "media_text_doc": media_text_doc,
    }


def _build_context_bow_doc(text: str, *, already_cleaned: bool = False) -> str:
    """Chuẩn hóa văn bản (giữ nguyên khoảng trắng từ ghép) để tính TF-IDF giữa bình luận và video.

    Args:
        text: Văn bản nguồn của video hoặc bình luận.
        already_cleaned: Đặt ``True`` nếu chuỗi đã qua ``clean_comment_text`` để tránh xử lý lặp.

    Returns:
        Chuỗi các token chữ cái tối thiểu 2 ký tự đã loại stopword trung tính.
    """
    combined_stopwords = _VI_NEUTRAL_STOPWORDS | _EN_NEUTRAL_STOPWORDS
    # Chỉ gọi ``clean_comment_text`` khi đầu vào chưa được làm sạch trước đó
    cleaned = text if already_cleaned else clean_comment_text(text, normalize_teencode=False)
    # Tách token Unicode giữ dấu nháy đơn tiếng Anh (ví dụ: "don't")
    tokens = re.findall(r"[^\W_][\w']*", cleaned.lower(), flags=re.UNICODE)
    # Bỏ dấu nháy thừa ở hai đầu, lọc token quá ngắn, stopword và chuỗi thuần số
    kept = [
        tok.strip("'")
        for tok in tokens
        if len(tok.strip("'")) >= 2
        and tok.strip("'") not in combined_stopwords
        and _ALPHA_PATTERN.search(tok)
    ]
    return " ".join(kept)


def _compile_terms_matcher(
    terms: Sequence[str] | set[str] | None,
) -> tuple[re.Pattern[str] | None, dict[str, str]]:
    """Biên dịch một regex alternation duy nhất cho toàn bộ tập thuật ngữ video.

    Args:
        terms: Danh sách hoặc tập thuật ngữ/thực thể cần dò khớp nguyên từ.

    Returns:
        Cặp ``(pattern, canonical_by_low)``; trả về ``(None, {})`` nếu không có thuật ngữ hợp lệ.
    """
    if not terms:
        return None, {}
    # Lưu dạng hiển thị gốc đầu tiên tương ứng với mỗi khóa chữ thường
    canonical_by_low: dict[str, str] = {}
    for term in terms:
        t = str(term).strip()
        if not t:
            continue
        low = t.lower()
        if low not in canonical_by_low:
            canonical_by_low[low] = t
    if not canonical_by_low:
        return None, {}
    # Sắp xếp thuật ngữ dài trước để cụm từ đầy đủ được ưu tiên trước từ con
    ordered_terms = sorted(canonical_by_low.values(), key=len, reverse=True)
    # Dùng ranh giới ký tự Unicode ``(?<!\w)...(?!\w)`` để không khớp lồng bên trong từ khác
    pattern = re.compile(
        r"(?<!\w)(" + "|".join(re.escape(t) for t in ordered_terms) + r")(?!\w)",
        flags=re.IGNORECASE | re.UNICODE,
    )
    return pattern, canonical_by_low


def _matches_any_term(
    text: str,
    terms: Sequence[str] | set[str],
    _compiled: tuple[re.Pattern[str] | None, dict[str, str]] | None = None,
) -> list[str]:
    """Trả về danh sách thuật ngữ hoặc thực thể video xuất hiện nguyên vẹn trong câu.

    Args:
        text: Văn bản cần kiểm tra.
        terms: Tập thuật ngữ/thực thể video.
        _compiled: Cặp ``(pattern, canonical_by_low)`` đã biên dịch sẵn khi gọi theo batch.

    Returns:
        Danh sách tên thuật ngữ chuẩn (dạng gốc) không trùng lặp theo thứ tự xuất hiện.
    """
    if not text or not terms:
        return []
    # Tái sử dụng regex đã biên dịch nếu có để giảm chi phí xử lý batch lớn
    if _compiled is not None:
        pattern, canonical_by_low = _compiled
    else:
        pattern, canonical_by_low = _compile_terms_matcher(terms)
    if pattern is None:
        return []
    # Thu thập các cụm khớp không trùng nhau và trả về dạng chữ gốc
    matched: list[str] = []
    seen_low: set[str] = set()
    for match in pattern.finditer(text):
        low = match.group(1).lower()
        if low in seen_low:
            continue
        seen_low.add(low)
        matched.append(canonical_by_low.get(low, match.group(1)))
    return matched


def _score_context_relevance(
    valid_docs: Sequence[str],
    reference_doc: str,
    matched_lists: Sequence[list[str]],
    media_text_doc: str = "",
) -> list[tuple[float, bool]]:
    """Tính độ bám sát nội dung video dựa trên TF-IDF cosine similarity và số thực thể khớp.

    Args:
        valid_docs: Danh sách tài liệu BoW của các bình luận hợp lệ.
        reference_doc: Tài liệu tham chiếu tổng hợp từ metadata video.
        matched_lists: Danh sách thuật ngữ video khớp với từng bình luận.
        media_text_doc: Tài liệu tham chiếu bổ sung chỉ gồm caption và transcript.

    Returns:
        Danh sách cặp ``(context_relevance, is_on_topic)`` cho từng bình luận hợp lệ.
    """
    if not valid_docs:
        return []

    # Ghép các tài liệu tham chiếu không rỗng để lấy điểm cosine lớn nhất
    ref_docs = [d for d in (reference_doc.strip(), media_text_doc.strip()) if d]
    sims = np.zeros(len(valid_docs), dtype=float)
    if ref_docs:
        try:
            # Import cục bộ tránh tải scikit-learn nếu chỉ dùng tiền xử lý không có media_context
            from sklearn.feature_extraction.text import TfidfVectorizer

            # Dùng unigram + bigram và sublinear TF để giảm thiên lệch từ lặp lại nhiều
            vec = TfidfVectorizer(
                token_pattern=r"(?u)\b[\w']{2,}\b",
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
            )
            mat = vec.fit_transform([*ref_docs, *valid_docs])
            n_refs = len(ref_docs)
            ref_mat = mat[:n_refs]
            doc_mat = mat[n_refs:]
            # Vector TF-IDF đã chuẩn hóa L2 nên tích vô hướng bằng cosine similarity
            sim_mat = np.asarray((doc_mat @ ref_mat.T).toarray())
            sims = sim_mat.max(axis=1)
        except ValueError:
            # Vocabulary rỗng (chỉ còn token không hợp lệ) -> giữ mảng điểm 0
            sims = np.zeros(len(valid_docs), dtype=float)

    results: list[tuple[float, bool]] = []
    for idx, matched in enumerate(matched_lists):
        cos_sim = float(sims[idx]) if idx < len(sims) else 0.0
        # Cộng thưởng +0.25 mỗi thực thể khớp (trần 0.60), phóng đại cosine 1.8x và kẹp trong [0, 1]
        term_bonus = min(0.60, 0.25 * len(matched))
        relevance = round(min(1.0, max(0.0, cos_sim * 1.8 + term_bonus)), 4)
        # Đánh dấu đúng chủ đề nếu khớp trực tiếp thực thể hoặc đạt ngưỡng điểm >= 0.12
        is_on_topic = bool(matched) or (relevance >= 0.12)
        results.append((relevance, is_on_topic))
    return results


def normalize_tiktok_emojis(text: str) -> str:
    """Chuyển đổi emoji dạng chữ của TikTok (ví dụ ``[Cười lớn]``) sang emoji Unicode chuẩn.

    Args:
        text: Văn bản bình luận gốc.

    Returns:
        Văn bản sau khi thay các nhãn emoji trong ngoặc vuông kèm khoảng trắng hai bên.
    """
    # Chèn khoảng trắng quanh emoji để bước tách từ không dính vào từ liền kề
    return _TIKTOK_EMOJI_PATTERN.sub(
        lambda m: f" {TIKTOK_TEXT_EMOJI_MAP.get(m.group(0).lower(), '')} ",
        text,
    )


def _has_vietnamese_diacritic_word(words: Sequence[str]) -> bool:
    """Kiểm tra có từ mang dấu dùng chung nào khớp cấu trúc âm tiết tiếng Việt hay không.

    Args:
        words: Danh sách từ trong bình luận sau khi tách theo khoảng trắng.

    Returns:
        ``True`` nếu tìm thấy ít nhất một từ có dấu hợp lệ với quy tắc chính tả tiếng Việt.
    """
    for raw_w in words:
        w = raw_w.strip(".,!?;:\"'()[]{}").lower()
        # Bỏ qua từ rỗng hoặc không chứa nguyên âm/phụ âm có dấu
        if not w or not _VI_DIACRITIC_PATTERN.search(w):
            continue
        # Loại từ chứa ký tự riêng của ngôn ngữ Latin khác hoặc Pinyin
        if _OTHER_LATIN_UNIQUE_CHARS.search(w):
            continue
        # Loại từ khớp mẫu hậu tố tiếng Bồ Đào Nha (-ão) hoặc chuỗi cười kkkk
        if any(pat.search(w) for pat in _OTHER_LATIN_PATTERNS):
            continue
        # Loại stopword phổ biến của ngoại ngữ Latin khác
        if w in _OTHER_LATIN_STOPWORDS:
            continue
        # Âm tiết tiếng Việt tối đa 7 ký tự (nghiêng) và không chứa f/j/w/z hay cụm phụ âm ngoại lai
        if len(w) > 7 or _NON_VI_WORD_STRUCTURE_RE.search(w):
            continue
        return True
    return False


def detect_language(text: str) -> str:
    """Nhận diện ngôn ngữ bình luận thành ``'vi'``, ``'en'`` hoặc ``'other'``.

    Args:
        text: Chuỗi bình luận gốc.

    Returns:
        Mã ngôn ngữ: ``'vi'`` (tiếng Việt), ``'en'`` (tiếng Anh) hoặc ``'other'`` (ngôn ngữ khác).
    """
    # Loại bỏ @mention, URL và #hashtag trước khi chấm tín hiệu ngôn ngữ
    sample = _MENTION_PATTERN.sub(" ", text or "")
    sample = _URL_PATTERN.sub(" ", sample)
    sample = _HASHTAG_PATTERN.sub(" ", sample).strip()
    if not sample:
        return "vi"

    # Nếu không có chữ cái (chỉ emoji/số/dấu câu) thì mặc định gán 'vi'
    alpha_chars = [ch for ch in sample if ch.isalpha()]
    if not alpha_chars:
        return "vi"

    # Bước 1: tỷ lệ chữ viết phi-Latin (Trung, Nhật, Hàn, Nga, Ả Rập, Thái...) >= 35% -> 'other'
    non_latin_cnt = len(_NON_LATIN_SCRIPT_PATTERN.findall(sample))
    if non_latin_cnt / max(1, len(alpha_chars)) >= 0.35:
        return "other"

    # Bước 2: chứa ký tự thuần Việt (ă, đ, ơ, ư, thanh hỏi/nặng, dấu kép...) -> 'vi'
    if _VI_UNIQUE_DIACRITIC_PATTERN.search(sample):
        return "vi"

    # Bước 3: chứa ký tự hoặc mẫu riêng của ngôn ngữ Latin khác/Pinyin -> 'other'
    if _OTHER_LATIN_UNIQUE_CHARS.search(sample) or any(
        pat.search(sample) for pat in _OTHER_LATIN_PATTERNS
    ):
        return "other"

    # Tách từ và loại dấu câu bao quanh để đối chiếu với các từ điển tín hiệu
    words = [
        w.strip(".,!?;:\"'()[]{}").lower()
        for w in sample.split()
        if w.strip(".,!?;:\"'()[]{}")
    ]
    if not words:
        return "vi"

    # Đếm số từ khớp từng nhóm từ điển: Việt không dấu, Việt đa nghĩa, Anh và Latin khác
    vi_hits = sum(1 for w in words if w in _VI_UNACCENTED_WORDS)
    vi_ambig_hits = sum(1 for w in words if w in _VI_AMBIGUOUS_UNACCENTED_WORDS)
    en_hits = sum(1 for w in words if w in _EN_SIGNAL_WORDS)
    other_latin_hits = sum(1 for w in words if w in _OTHER_LATIN_STOPWORDS)

    # Bước 4: stopword ngoại ngữ Latin áp đảo tiếng Anh và tiếng Việt -> 'other'
    if other_latin_hits >= 2 and other_latin_hits > en_hits and other_latin_hits >= vi_hits:
        return "other"

    # Bước 5: có dấu Latin dùng chung (á, é, ó, ê, ô, à...) -> xác minh theo cấu trúc âm tiết Việt
    if _VI_DIACRITIC_PATTERN.search(sample):
        if other_latin_hits >= 1 and vi_hits == 0 and not _has_vietnamese_diacritic_word(words):
            return "other"
        if _has_vietnamese_diacritic_word(words):
            return "vi"
        return "other"

    # Phân giải bình luận không dấu dựa trên số từ khớp giữa các tập từ điển
    if vi_hits >= 2 and vi_hits >= en_hits:
        return "vi"
    if en_hits >= 1 and en_hits >= vi_hits:
        return "en"
    if vi_hits == 1 and en_hits == 0 and other_latin_hits == 0:
        return "vi"
    if other_latin_hits >= 1 and en_hits == 0 and vi_hits == 0:
        return "other"
    if vi_ambig_hits >= 2 and en_hits == 0 and other_latin_hits == 0:
        return "vi"

    # Chuỗi chỉ dùng ASCII chuẩn và không khớp từ Việt -> ưu tiên tiếng Anh
    if all(ord(ch) < 128 for ch in "".join(alpha_chars)):
        return "en"

    return "other"


def clean_comment_text(
    text: str,
    normalize_teencode: bool = True,
    language: str | None = None,
) -> str:
    """Làm sạch bình luận, giữ nguyên emoji và chỉ chuẩn hóa teencode khi là tiếng Việt.

    Args:
        text: Văn bản bình luận gốc.
        normalize_teencode: Có thay thế teencode tiếng Việt theo ``TEENCODE_MAP`` hay không.
        language: Mã ngôn ngữ đã nhận diện trước; nếu ``None`` sẽ tự gọi ``detect_language``.

    Returns:
        Chuỗi bình luận đã chuẩn hóa khoảng trắng và ký tự lặp.
    """
    if text is None:
        return ""
    cleaned = str(text).strip()
    if not cleaned:
        return ""

    # Đổi emoji dạng chữ TikTok, xóa URL và rút gọn ký tự lặp từ 4 lần trở lên xuống 2 ký tự
    cleaned = normalize_tiktok_emojis(cleaned)
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = _REPEAT_CHAR_PATTERN.sub(r"\1\1", cleaned)

    # Chỉ mở rộng teencode tiếng Việt để tránh làm hỏng từ viết tắt tiếng Anh/ngoại ngữ
    lang = language or detect_language(cleaned)
    if normalize_teencode and lang == "vi":
        cleaned = _TEENCODE_PATTERN.sub(
            lambda m: TEENCODE_MAP.get(m.group(1).lower(), m.group(1)),
            cleaned,
        )
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


def _safe_word_tokenize(text: str, language: str = "vi") -> list[str]:
    """Tách từ tiếng Việt bằng ``underthesea`` hoặc tách từ tiếng Anh bằng regex an toàn.

    Args:
        text: Văn bản bình luận đã làm sạch.
        language: Mã ngôn ngữ (``'vi'`` hoặc ``'en'``).

    Returns:
        Danh sách token từ/dấu câu đã tách.
    """
    if not text.strip():
        return []
    # Với tiếng Anh, tách trực tiếp theo từ/số (giữ dấu nháy đơn) và ký hiệu rời
    if language == "en":
        return [
            tok
            for tok in re.findall(r"[A-Za-z0-9']+|[^\w\s]", text, flags=re.UNICODE)
            if tok.strip()
        ]
    try:
        # Import cục bộ và gọi ``underthesea`` với định dạng nối từ ghép bằng dấu gạch dưới
        from underthesea import word_tokenize

        tokenized = word_tokenize(text, format="text")
        return [tok for tok in tokenized.split() if tok.strip()]
    except Exception:
        # Fallback regex khi thiếu thư viện hoặc lỗi mô hình ``underthesea``
        return [tok for tok in re.findall(r"[\w_]+|[^\w\s]", text, flags=re.UNICODE) if tok.strip()]


def _safe_pos_tag(text: str) -> list[tuple[str, str]]:
    """Gán nhãn từ loại tiếng Việt bằng ``underthesea`` kèm fallback nhãn ``'X'``.

    Args:
        text: Chuỗi văn bản tiếng Việt.

    Returns:
        Danh sách cặp ``(token, pos_tag)``.
    """
    if not text.strip():
        return []
    try:
        from underthesea import pos_tag

        return pos_tag(text)
    except Exception:
        # Khi lỗi thư viện, trả về nhãn trung tính 'X' cho từng từ cách nhau bởi khoảng trắng
        return [(tok, "X") for tok in text.split()]


def _safe_ner(text: str) -> list[tuple[str, str, str, str]]:
    """Nhận dạng thực thể tên riêng (NER) tiếng Việt bằng ``underthesea``.

    Args:
        text: Chuỗi văn bản tiếng Việt.

    Returns:
        Danh sách tuple kết quả NER từ ``underthesea``, hoặc danh sách rỗng khi lỗi.
    """
    if not text.strip():
        return []
    try:
        from underthesea import ner

        return ner(text)
    except Exception:
        # Fallback rỗng để không chặn pipeline lọc nhiễu nếu mô hình CRF gặp lỗi
        return []


def _strip_fancy_unicode(text: str) -> str:
    """Chuẩn hóa NFKC ký tự toán học/cách điệu (ví dụ ``𝓐𝓻𝓲𝓮𝓵𝓵𝓪`` -> ``Ariella``)."""
    return unicodedata.normalize("NFKC", text)


def _is_name_only_comment(
    cleaned: str,
    language: str,
    protected_terms: set[str] | None = None,
    protected_pattern: re.Pattern[str] | None = None,
) -> bool:
    """Phát hiện bình luận ngắn chỉ gọi tên bạn bè (không có ``@``) bằng NER/POS ``underthesea``.

    Args:
        cleaned: Văn bản bình luận đã làm sạch.
        language: Mã ngôn ngữ đã nhận diện.
        protected_terms: Tập thuật ngữ/thực thể video cần bảo vệ không lọc nhầm.
        protected_pattern: Regex biên dịch sẵn cho ``protected_terms``.

    Returns:
        ``True`` nếu bình luận chỉ gồm từ gọi bạn hoặc tên người riêng.
    """
    # Không lọc nhầm thực thể/đối tượng đang được bàn luận trong video
    if protected_pattern is not None:
        if protected_pattern.search(cleaned):
            return False
    elif protected_terms and _matches_any_term(cleaned, protected_terms):
        return False

    # Giữ lại bình luận viết IN HOA toàn bộ dạng cảm thán ("HOLY TRANSITION", "NO FUCKIN WAY")
    alpha_chars = [c for c in cleaned if c.isalpha()]
    if alpha_chars and all(c.isupper() for c in alpha_chars):
        return False

    # Chỉ xét các bình luận ngắn từ 1 đến 4 từ
    words = [w.strip(".,!?;:\"'()[]{}") for w in cleaned.split()]
    words = [w for w in words if w]
    if not words or len(words) > 4:
        return False

    # Nếu chứa từ bày tỏ cảm xúc/quan điểm thì không phải bình luận chỉ gọi tên
    lower_words = {_strip_fancy_unicode(w).lower() for w in words}
    if lower_words & _OPINION_OR_EMOTION_MARKERS:
        return False

    # Bỏ các từ gọi bạn ("ơi", "nè", "vào xem"...); hết từ thì coi là gọi tên rỗng
    remaining = [w for w in words if w.lower() not in _FRIEND_CALL_WORDS]
    if not remaining:
        return True
    if len(remaining) < 2:
        return False

    # Không gọi NER tiếng Việt cho câu tiếng Anh ngắn không có @
    if language == "en":
        return False

    # Chỉ chạy CRF NER khi có từ viết hoa chữ đầu để bỏ qua khoảng 75-85% câu thường
    if not any(tok[:1].isupper() for tok in remaining):
        return False

    try:
        # Gọi NER và kiểm tra toàn bộ token có chữ cái đều thuộc nhãn người (PER) hoặc danh từ riêng (Np)
        ner_items = _safe_ner(" ".join(remaining))
        if ner_items:
            all_per_or_np = True
            has_per_or_np = False
            for item in ner_items:
                tok = str(item[0]).strip()
                pos = str(item[1]) if len(item) > 1 else ""
                ner_tag = str(item[3]) if len(item) > 3 else "O"
                if ner_tag.endswith("PER") or pos == "Np":
                    has_per_or_np = True
                elif tok.lower() in _FRIEND_CALL_WORDS or not _ALPHA_PATTERN.search(tok):
                    continue
                else:
                    all_per_or_np = False
                    break
            if has_per_or_np and all_per_or_np:
                return True
    except Exception:
        # Bỏ qua lỗi NER và mặc định giữ lại bình luận để tránh lọc sai dữ liệu
        pass

    return False


def _detect_filter_reason(
    raw_text: str,
    cleaned_text: str,
    language: str,
    protected_terms: set[str] | None = None,
    protected_pattern: re.Pattern[str] | None = None,
) -> str:
    """Kiểm tra bình luận theo 7 quy tắc lọc nhiễu và trả về mã lý do ``FILTERED_*``.

    Các mã lý do: ``FILTERED_EMPTY``, ``FILTERED_URL_OR_SYMBOL``, ``FILTERED_TAG_FRIEND``,
    ``FILTERED_SPAM_AD``, ``FILTERED_UNSUPPORTED_LANG``, ``FILTERED_MEANINGLESS``,
    ``FILTERED_NAME_ONLY``.

    Args:
        raw_text: Bình luận gốc trước khi làm sạch.
        cleaned_text: Bình luận đã làm sạch.
        language: Mã ngôn ngữ (``'vi'``, ``'en'``, ``'other'``).
        protected_terms: Tập thực thể video được miễn trừ lọc seeding/tên riêng.
        protected_pattern: Regex biên dịch sẵn cho ``protected_terms``.

    Returns:
        Mã lý do lọc nhiễu, hoặc chuỗi rỗng ``""`` nếu bình luận hợp lệ.
    """
    # 1. Bình luận rỗng hoặc chỉ toàn khoảng trắng
    raw_stripped = (raw_text or "").strip()
    if not raw_stripped:
        return "FILTERED_EMPTY"

    # 2. Bình luận chỉ chứa URL, hashtag, dấu câu, số hoặc emoji
    no_url = _URL_PATTERN.sub(" ", raw_stripped).strip()
    no_hashtag = _HASHTAG_PATTERN.sub(" ", no_url).strip()
    if not no_hashtag or _PURE_PUNCT_OR_EMOJI_PATTERN.match(no_hashtag):
        return "FILTERED_URL_OR_SYMBOL"

    if not cleaned_text or not _ALPHA_PATTERN.search(cleaned_text):
        return "FILTERED_URL_OR_SYMBOL"

    # 3. Tag bạn bè bằng @mention (kể cả tên hiển thị có dấu cách hoặc ký tự đặc biệt)
    if "@" in raw_stripped:
        without_mentions = _MENTION_PATTERN.sub(" ", cleaned_text)
        without_mentions_words = [
            _strip_fancy_unicode(w).strip(".,!?;:\"'()[]{}")
            for w in without_mentions.split()
        ]
        rem_words = [
            w
            for w in without_mentions_words
            if w and _ALPHA_PATTERN.search(w) and w.lower() not in _FRIEND_CALL_WORDS
        ]
        if not rem_words:
            return "FILTERED_TAG_FRIEND"
        # Câu mở đầu bằng @ và chỉ dư 1-2 từ tên hiển thị (không kèm từ cảm xúc) cũng là tag bạn
        if raw_stripped.startswith("@") and len(rem_words) <= 2:
            if not ({w.lower() for w in rem_words} & _OPINION_OR_EMOTION_MARKERS):
                return "FILTERED_TAG_FRIEND"

    # 4. Mẫu quảng cáo, bán hàng, tuyển dụng hoặc số điện thoại Việt Nam
    for ad_pat in _SPAM_AD_PATTERNS:
        if ad_pat.search(raw_stripped) or ad_pat.search(cleaned_text):
            return "FILTERED_SPAM_AD"

    # 5. Ngôn ngữ ngoài tiếng Việt và tiếng Anh
    if language == "other":
        return "FILTERED_UNSUPPORTED_LANG"

    # Kiểm tra trước xem bình luận có nhắc đúng thực thể trọng tâm của video hay không
    if protected_pattern is not None:
        matches_video_entity = bool(protected_pattern.search(cleaned_text))
    else:
        matches_video_entity = bool(
            protected_terms and _matches_any_term(cleaned_text, protected_terms)
        )

    # 6. Chuỗi chỉ còn ký hiệu hoặc 1-2 token seeding/vô nghĩa (miễn trừ nếu khớp thực thể video)
    alpha_only = re.sub(r"[^\w\s]", " ", cleaned_text, flags=re.UNICODE)
    alpha_only = _WHITESPACE_PATTERN.sub(" ", alpha_only).strip().lower()
    if not alpha_only:
        return "FILTERED_URL_OR_SYMBOL"
    if not matches_video_entity:
        if alpha_only in _MEANINGLESS_TOKENS:
            return "FILTERED_MEANINGLESS"
        words = alpha_only.split()
        if len(words) <= 2 and all(w in _MEANINGLESS_TOKENS for w in words):
            return "FILTERED_MEANINGLESS"

    # 7. Bình luận ngắn chỉ gọi tên người không dùng ký tự @
    if not matches_video_entity and _is_name_only_comment(
        cleaned_text,
        language=language,
        protected_terms=protected_terms,
        protected_pattern=protected_pattern,
    ):
        return "FILTERED_NAME_ONLY"

    return ""


def _build_ml_text(tokens: list[str], language: str) -> str:
    """Tạo chuỗi đầu vào cho mô hình ML cổ điển bằng cách bỏ stopword trung tính và token không chứa chữ.

    Args:
        tokens: Danh sách token sau bước tách từ.
        language: Mã ngôn ngữ để chọn tập stopword tương ứng.

    Returns:
        Chuỗi token chữ thường cách nhau bởi khoảng trắng, vẫn giữ từ phủ định và từ cường độ.
    """
    # Chọn bộ stopword theo ngôn ngữ bình luận
    stopwords = _EN_NEUTRAL_STOPWORDS if language == "en" else _VI_NEUTRAL_STOPWORDS
    kept: list[str] = []
    for tok in tokens:
        low = tok.lower().strip()
        # Bỏ token rỗng, dấu câu thuần hoặc stopword trung tính
        if not low or not _ALPHA_PATTERN.search(low):
            continue
        if low in stopwords:
            continue
        kept.append(low)
    return " ".join(kept)


def _has_sarcasm_signal(original_text: str, cleaned_text: str) -> bool:
    """Phát hiện tín hiệu mỉa mai/châm biếm để đánh dấu ưu tiên theo dõi ở các giai đoạn sau.

    Args:
        original_text: Bình luận gốc còn nguyên dấu ngoặc kép và emoji.
        cleaned_text: Bình luận đã làm sạch.

    Returns:
        ``True`` khi câu kết hợp emoji cười với từ tiêu cực hoặc trích dẫn châm biếm.
    """
    low = cleaned_text.lower()
    # Kiểm tra biểu tượng cười trên cả bản gốc và bản đã chuẩn hóa emoji TikTok
    has_laugh = bool(
        _LAUGH_EMOJI_PATTERN.search(cleaned_text)
        or _LAUGH_EMOJI_PATTERN.search(original_text)
    )
    # Kiểm tra từ khóa mang sắc thái tiêu cực/chê bai
    has_neg_word = any(w in low for w in _NEGATIVE_SIGNAL_WORDS)
    # Kiểm tra đoạn trích dẫn trong ngoặc kép thường dùng khi nhại lời mỉa mai
    has_quote = bool(_QUOTED_IRONY_PATTERN.search(original_text))
    return (has_laugh and has_neg_word) or (has_quote and has_laugh)


class TextPreprocessor:
    """Bộ tiền xử lý Giai đoạn 2: lọc nhiễu, nhận diện ngôn ngữ (VI/EN) và tách từ bằng ``underthesea``."""

    def __init__(
        self,
        normalize_teencode: bool = True,
        enable_noise_filter: bool = True,
    ) -> None:
        """Khởi tạo bộ tiền xử lý bình luận với tùy chọn chuẩn hóa teencode và lọc nhiễu.

        Args:
            normalize_teencode: Bật/tắt thay thế teencode tiếng Việt.
            enable_noise_filter: Bật/tắt bộ lọc 7 nhóm bình luận rác/nhiễu.
        """
        self.normalize_teencode = normalize_teencode
        self.enable_noise_filter = enable_noise_filter

    def process_one(
        self,
        text: str,
        seen_normalized: set[str] | None = None,
        media_context: Any = None,
        _profile: dict[str, Any] | None = None,
        _tokenize_cache: dict[tuple[str, str], list[str]] | None = None,
    ) -> PreprocessedComment:
        """Tiền xử lý một bình luận đơn lẻ, tùy chọn dùng cache và hồ sơ ngữ cảnh video dùng chung.

        Args:
            text: Văn bản bình luận gốc.
            seen_normalized: Tập khóa chữ thường đã gặp để đánh dấu bình luận trùng lặp.
            media_context: Ngữ cảnh video từ Stage 1 (chỉ dùng khi ``_profile`` là ``None``).
            _profile: Hồ sơ ngữ cảnh đã biên dịch sẵn khi gọi từ ``process_batch``.
            _tokenize_cache: Cache ánh xạ ``(language, cleaned_text)`` sang danh sách token.

        Returns:
            Bản ghi ``PreprocessedComment`` đầy đủ các trường văn bản, cờ lọc và điểm ngữ cảnh.
        """
        # Tái sử dụng hồ sơ ngữ cảnh đã tiền xử lý khi chạy theo batch
        profile = _profile if _profile is not None else _extract_media_context_profile(media_context)
        protected_terms = profile["protected_terms"] if profile else None
        terms_pattern = profile.get("terms_pattern") if profile else None

        # Chuyển None thành chuỗi rỗng, nhận diện ngôn ngữ trên bản gốc rồi làm sạch văn bản
        original = "" if text is None else str(text)
        lang = detect_language(original)
        cleaned = clean_comment_text(
            original,
            normalize_teencode=self.normalize_teencode,
            language=lang,
        )

        # Áp dụng 7 quy tắc lọc nhiễu nếu bật cờ; nếu tắt thì chỉ loại bình luận rỗng
        filter_reason = ""
        if self.enable_noise_filter:
            filter_reason = _detect_filter_reason(
                original,
                cleaned,
                language=lang,
                protected_terms=protected_terms,
                protected_pattern=terms_pattern,
            )
        elif not cleaned:
            filter_reason = "FILTERED_EMPTY"

        is_valid = filter_reason == ""

        # Xóa @mention khỏi văn bản phân tích cảm xúc để tên tài khoản không nhiễu mô hình
        analysis_clean = _WHITESPACE_PATTERN.sub(
            " ", _MENTION_PATTERN.sub(" ", cleaned)
        ).strip()

        # Phát hiện bình luận hợp lệ trùng lặp theo chuỗi chữ thường đã chuẩn hóa khoảng trắng
        norm_key = _WHITESPACE_PATTERN.sub(" ", analysis_clean.lower()).strip()
        is_duplicate = False
        if is_valid and seen_normalized is not None and norm_key:
            if norm_key in seen_normalized:
                is_duplicate = True
            else:
                seen_normalized.add(norm_key)

        # Tách từ cho bình luận hợp lệ; ưu tiên tra cứu ``_tokenize_cache`` để tránh gọi CRF lặp
        if is_valid:
            if _tokenize_cache is not None:
                cache_key = (lang, analysis_clean)
                cached_tokens = _tokenize_cache.get(cache_key)
                if cached_tokens is None:
                    cached_tokens = _safe_word_tokenize(analysis_clean, language=lang)
                    _tokenize_cache[cache_key] = cached_tokens
                tokens = list(cached_tokens)
            else:
                tokens = _safe_word_tokenize(analysis_clean, language=lang)
        else:
            tokens = []
        # Ghép chuỗi đã tách từ, lọc stopword cho ML cổ điển và đánh dấu tín hiệu mỉa mai
        segmented_text = " ".join(tokens)
        ml_text = _build_ml_text(tokens, language=lang) if tokens else ""
        sarcasm_signal = _has_sarcasm_signal(original, cleaned) if is_valid else False

        # Khớp thực thể video; nếu gọi lẻ (không qua process_batch) thì tính luôn TF-IDF ngữ cảnh
        matched_terms: list[str] = []
        relevance = 0.0
        on_topic = False
        if is_valid and profile is not None:
            compiled = (
                (terms_pattern, profile.get("terms_canonical") or {})
                if terms_pattern is not None
                else None
            )
            matched_terms = _matches_any_term(
                analysis_clean, profile["terms"], _compiled=compiled
            )
            if _profile is None:
                doc = _build_context_bow_doc(analysis_clean, already_cleaned=True)
                scored = _score_context_relevance(
                    [doc],
                    profile["reference_doc"],
                    [matched_terms],
                    media_text_doc=profile.get("media_text_doc", ""),
                )
                if scored:
                    relevance, on_topic = scored[0]

        # Trả về chuỗi đã bỏ @mention cho bình luận hợp lệ để các bước sau dùng thống nhất
        return PreprocessedComment(
            original_text=original,
            cleaned_text=analysis_clean if is_valid else cleaned,
            segmented_text=segmented_text,
            ml_text=ml_text,
            tokens=tokens,
            language=lang,
            is_valid=is_valid,
            filter_reason=filter_reason,
            is_duplicate=is_duplicate,
            has_sarcasm_signal=sarcasm_signal,
            matched_video_terms=matched_terms,
            context_relevance=relevance,
            is_on_topic=on_topic,
        )

    def process_batch(
        self,
        texts: Sequence[str],
        media_context: Any = None,
    ) -> list[PreprocessedComment]:
        """Tiền xử lý hàng loạt bình luận, dùng chung cache tách từ và chấm TF-IDF theo batch.

        Args:
            texts: Danh sách bình luận thô cần xử lý.
            media_context: Ngữ cảnh video từ Stage 1 (tùy chọn).

        Returns:
            Danh sách ``PreprocessedComment`` cùng thứ tự với ``texts``.
        """
        # Khởi tạo bộ nhớ khử trùng lặp, cache tách từ và biên dịch hồ sơ ngữ cảnh một lần
        seen_normalized: set[str] = set()
        tokenize_cache: dict[tuple[str, str], list[str]] = {}
        profile = _extract_media_context_profile(media_context)
        results = [
            self.process_one(
                t,
                seen_normalized=seen_normalized,
                media_context=media_context,
                _profile=profile,
                _tokenize_cache=tokenize_cache,
            )
            for t in texts
        ]
        # Chấm điểm bám sát chủ đề một lần cho toàn bộ bình luận hợp lệ bằng một ma trận TF-IDF
        if profile is not None:
            valid_indices = [i for i, item in enumerate(results) if item.is_valid]
            if valid_indices:
                bow_cache: dict[str, str] = {}
                valid_docs: list[str] = []
                for i in valid_indices:
                    ct = results[i].cleaned_text
                    doc = bow_cache.get(ct)
                    if doc is None:
                        doc = _build_context_bow_doc(ct, already_cleaned=True)
                        bow_cache[ct] = doc
                    valid_docs.append(doc)
                matched_lists = [results[i].matched_video_terms for i in valid_indices]
                scored = _score_context_relevance(
                    valid_docs,
                    profile["reference_doc"],
                    matched_lists,
                    media_text_doc=profile.get("media_text_doc", ""),
                )
                # Ghi ngược ``context_relevance`` và ``is_on_topic`` vào đúng vị trí trong results
                for idx, (rel, on_topic) in zip(valid_indices, scored):
                    results[idx].context_relevance = rel
                    results[idx].is_on_topic = on_topic
        return results


# Stopword mở rộng chỉ dùng khi trích xuất từ khóa TF-IDF (loại phó từ mức độ, động từ chung chung)
_KEYWORD_EXTRA_STOPWORDS = {
    "không", "chẳng", "chả", "chưa", "có", "được", "bị", "phải",
    "rất", "quá", "lắm", "hơi", "cực", "cực_kỳ", "siêu", "thật", "thiệt",
    "nhiều", "ít", "hơn", "nhất", "cả", "mọi", "kiểu", "nào", "đó", "này",
    "kia", "làm", "nói", "xem", "coi", "thấy", "biết", "nhìn", "nghe",
    "bảo", "kêu", "dùng", "xài", "muốn", "cần", "nên", "chỉ", "toàn",
    "chút", "xíu", "tí", "thật_sự", "thực_sự", "nói_chung",
}


def _select_dedup_keywords(
    scored_terms: Sequence[tuple[str, float]],
    top_k: int,
) -> list[dict[str, Any]]:
    """Chọn ``top_k`` từ khóa nổi bật và loại unigram bị bao hàm bởi bigram có điểm tương đương.

    Args:
        scored_terms: Danh sách cặp ``(term, score)`` từ TF-IDF hoặc chênh lệch POS/NEG.
        top_k: Số lượng từ khóa tối đa cần giữ lại.

    Returns:
        Danh sách dict ``{"keyword": ..., "tfidf_score": ...}`` đã đổi ``_`` về khoảng trắng.
    """
    # Loại điểm <= 0, sắp xếp theo điểm giảm dần (làm tròn 4 số), ưu tiên cụm dài hơn khi hòa điểm
    ordered = sorted(
        ((str(kw), float(sc)) for kw, sc in scored_terms if sc > 0),
        key=lambda item: (-round(item[1], 4), -len(item[0].split()), item[0]),
    )
    selected: list[tuple[str, float]] = []
    for raw_kw, sc in ordered:
        parts = raw_kw.split()
        # Bỏ unigram nếu đã chọn một cụm n-gram chứa nó với điểm xấp xỉ hoặc cao hơn
        if len(parts) == 1:
            subsumed = any(
                len(sel_kw.split()) > 1
                and raw_kw in sel_kw.split()
                and round(sel_sc, 4) >= round(sc, 4) - 1e-4
                for sel_kw, sel_sc in selected
            )
            if subsumed:
                continue
        selected.append((raw_kw, sc))
        if len(selected) >= top_k:
            break
    return [
        {
            "keyword": raw_kw.replace("_", " "),
            "tfidf_score": round(sc, 4),
        }
        for raw_kw, sc in selected
    ]


def extract_keywords_tfidf(
    comments: Sequence[PreprocessedComment],
    polarity_labels: Sequence[str] | None = None,
    top_k: int = 10,
    segmented_texts: Sequence[str] | None = None,
    preprocessed_comments: Sequence[PreprocessedComment] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Trích xuất từ khóa nổi bật bằng TF-IDF cho toàn bộ, nhóm ``POS`` và nhóm ``NEG``.

    Tái sử dụng token từ Giai đoạn 2, lọc stopword mở rộng, chọn từ khóa phân biệt giữa
    hai cực cảm xúc ``POS``/``NEG`` và khử trùng n-gram bị bao hàm.

    Args:
        comments: Danh sách ``PreprocessedComment`` đầu vào.
        polarity_labels: Nhãn cực cảm xúc tương ứng (``"POS"``, ``"NEG"``, ``"NEU"``...).
        top_k: Số từ khóa tối đa cho mỗi nhóm.
        segmented_texts: Chuỗi đã tách từ ghi đè (tùy chọn).
        preprocessed_comments: Danh sách ``PreprocessedComment`` thay thế cho ``comments`` (tùy chọn).

    Returns:
        Dictionary gồm 3 khóa: ``"overall"``, ``"positive"``, ``"negative"``.
    """
    # Import cục bộ để module nhẹ khi không chạy bước tổng hợp từ khóa
    from sklearn.feature_extraction.text import TfidfVectorizer

    source_comments = preprocessed_comments if preprocessed_comments is not None else comments
    # Hợp toàn bộ tập stopword trung tính, seeding và phó từ mức độ
    combined_stopwords = (
        _VI_NEUTRAL_STOPWORDS
        | _EN_NEUTRAL_STOPWORDS
        | _MEANINGLESS_TOKENS
        | _KEYWORD_EXTRA_STOPWORDS
    )
    valid_pairs: list[tuple[str, str]] = []

    # Chuẩn bị cặp (document, label) chỉ từ các bình luận hợp lệ
    for idx, item in enumerate(source_comments):
        if not item.is_valid:
            continue
        lbl = polarity_labels[idx] if polarity_labels and idx < len(polarity_labels) else "ALL"

        # Ưu tiên segmented_texts truyền ngoài -> tokens đã cache -> segmented_text -> tách từ mới
        if segmented_texts is not None and idx < len(segmented_texts) and segmented_texts[idx]:
            raw_tokens = str(segmented_texts[idx]).split()
        elif item.tokens:
            raw_tokens = item.tokens
        elif item.segmented_text:
            raw_tokens = item.segmented_text.split()
        else:
            raw_tokens = _safe_word_tokenize(item.cleaned_text, language=item.language)

        # Chuẩn hóa từng token và giữ lại từ ghép dạng nối dấu gạch dưới
        filtered_words: list[str] = []
        for tok in raw_tokens:
            norm_w = tok.strip().lower().strip("'").replace(" ", "_")
            if not norm_w or len(norm_w) < 2:
                continue
            if not _ALPHA_PATTERN.search(norm_w):
                continue
            if norm_w in combined_stopwords:
                continue
            filtered_words.append(norm_w)

        # Fallback về ``item.ml_text`` nếu lọc stopword mở rộng làm rỗng toàn bộ câu
        doc = " ".join(filtered_words) if filtered_words else item.ml_text
        if doc.strip():
            valid_pairs.append((doc, lbl))

    def _top_terms(docs: list[str]) -> list[dict[str, Any]]:
        """Tính điểm TF-IDF trung bình trên một tập tài liệu và chọn ``top_k`` từ khóa khử trùng."""
        if not docs:
            return []
        try:
            # Giới hạn 300 đặc trưng unigram/bigram để tập trung vào chủ đề phổ biến
            vec = TfidfVectorizer(
                token_pattern=r"(?u)\b[\w_]{2,}\b",
                ngram_range=(1, 2),
                max_features=300,
                min_df=1,
            )
            mat = vec.fit_transform(docs)
            scores = np.asarray(mat.mean(axis=0)).ravel()
            names = vec.get_feature_names_out()
            # Lấy dư ứng viên (tối thiểu 40) trước khi khử trùng unigram bị bigram bao hàm
            cand_limit = min(len(names), max(top_k * 4, 40))
            order = np.argsort(scores)[::-1][:cand_limit]
            scored_terms = [
                (str(names[i]), float(scores[i]))
                for i in order
                if scores[i] > 0
            ]
            return _select_dedup_keywords(scored_terms, top_k=top_k)
        except ValueError:
            return []

    def _distinctive_pos_neg(
        pos_list: list[str],
        neg_list: list[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Tìm từ khóa đặc trưng cho ``POS`` và ``NEG`` theo chênh lệch TF-IDF trung bình."""
        if not pos_list and not neg_list:
            return [], []
        # Nếu chỉ có một cực, trả về top TF-IDF thông thường của cực đó
        if not neg_list:
            return _top_terms(pos_list), []
        if not pos_list:
            return [], _top_terms(neg_list)
        try:
            # Fit chung một không gian vector cho POS và NEG để so sánh trực tiếp trên cùng trọng số IDF
            vec = TfidfVectorizer(
                token_pattern=r"(?u)\b[\w_]{2,}\b",
                ngram_range=(1, 2),
                max_features=600,
                min_df=1,
            )
            mat = vec.fit_transform([*pos_list, *neg_list])
            n_pos = len(pos_list)
            pos_mean = np.asarray(mat[:n_pos].mean(axis=0)).ravel()
            neg_mean = np.asarray(mat[n_pos:].mean(axis=0)).ravel()
            names = vec.get_feature_names_out()

            # Chỉ giữ từ khóa nổi trội tối thiểu +10% và chênh lệch tuyệt đối > 1e-4 so với cực còn lại
            pos_scored: list[tuple[str, float]] = []
            neg_scored: list[tuple[str, float]] = []
            for idx_name, raw_name in enumerate(names):
                p_val = float(pos_mean[idx_name])
                n_val = float(neg_mean[idx_name])
                if p_val > 0 and p_val > n_val * 1.10:
                    diff = p_val - n_val
                    if diff > 1e-4:
                        pos_scored.append((str(raw_name), diff))
                elif n_val > 0 and n_val > p_val * 1.10:
                    diff = n_val - p_val
                    if diff > 1e-4:
                        neg_scored.append((str(raw_name), diff))

            return (
                _select_dedup_keywords(pos_scored, top_k=top_k),
                _select_dedup_keywords(neg_scored, top_k=top_k),
            )
        except ValueError:
            return [], []

    # Chia tài liệu theo nhãn để trích xuất từ khóa tổng thể và cặp từ khóa đặc trưng POS/NEG
    all_docs = [d for d, _ in valid_pairs]
    pos_docs = [d for d, lbl in valid_pairs if lbl == "POS"]
    neg_docs = [d for d, lbl in valid_pairs if lbl == "NEG"]
    pos_kw, neg_kw = _distinctive_pos_neg(pos_docs, neg_docs)

    return {
        "overall": _top_terms(all_docs),
        "positive": pos_kw,
        "negative": neg_kw,
    }
