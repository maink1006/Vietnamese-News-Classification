"""Tiền xử lý văn bản tin tức tiếng Việt — pipeline dùng lúc huấn luyện.

Được tách nguyên logic từ cell 7 của
`notebooks/preprocessing_vietnamese_news.ipynb` (pipeline cũ, đã tạo ra
`data_preprocessed/news_dataset_preprocessed.csv` và `split_data`).

Thứ tự xử lý:
    Title + ". " + Content
      -> strip_markup  (NFC, HTML entities, HTML tags, URL, email, newline)
      -> word_tokenize (underthesea, format="text")
      -> keep_words    (token có ít nhất 1 chữ cái, lowercase)
      -> remove_stopwords (stopwords tiếng Việt, bỏ token < 2 ký tự)

Lưu ý: KHÔNG dùng "numtoken" — pipeline huấn luyện không tạo token này.
"""

from __future__ import annotations

import html
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from underthesea import word_tokenize

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
STOPWORDS_PATH = ROOT_DIR / "vietnamese-stopwords-dash.txt"

# ----------------------------------------------------------------------
# Regex patterns — giữ nguyên theo notebook huấn luyện
# ----------------------------------------------------------------------
_HTML_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_SPACES = re.compile(r"\s+")

# Token phải chứa ít nhất một chữ cái.
# Cho phép chữ số và dấu "_" trong token (ví dụ: u17, 5g, việt_nam).
_WORD = re.compile(
    r"(?=[^\W_]*[^\W\d_])[^\W_]+(?:_[^\W_]+)*",
    re.UNICODE,
)

_NEGATION_WORDS = {"không", "chưa", "chẳng"}


def load_stopwords(path: Path | str = STOPWORDS_PATH) -> set[str]:
    """Đọc danh sách stopwords tiếng Việt, giữ lại các từ phủ định."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file stopwords: {path}")

    words: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        word = line.strip().lower()
        if word and not word.startswith("#"):
            words.add(word)

    # Không loại bỏ các từ phủ định quan trọng.
    words -= _NEGATION_WORDS
    return words


@lru_cache(maxsize=1)
def get_stopwords() -> frozenset[str]:
    """Cache stopwords để app không phải đọc file mỗi lần dự đoán."""
    return frozenset(load_stopwords())


def strip_markup(text) -> str:
    """Loại phần kỹ thuật (HTML, URL, email) nhưng giữ chữ hoa và dấu câu."""
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFC", text)
    text = html.unescape(text)
    text = _HTML_TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)

    # Giữ ranh giới giữa các đoạn.
    text = text.replace("\n", " . ")
    return _SPACES.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    """Tách từ tiếng Việt bằng underthesea."""
    if not text:
        return []
    segmented = word_tokenize(text, format="text")
    return segmented.split()


def keep_words(tokens: list[str]) -> list[str]:
    """Loại dấu câu, ký hiệu, token chỉ toàn số; chuẩn hoá chữ thường."""
    cleaned_tokens: list[str] = []
    for token in tokens:
        token = token.strip()
        if _WORD.fullmatch(token):
            cleaned_tokens.append(token.lower())
    return cleaned_tokens


def remove_stopwords(
    tokens: list[str],
    stopwords: set[str] | frozenset[str],
    min_len: int = 2,
) -> list[str]:
    """Loại stopwords và token quá ngắn (không tính dấu '_' trong từ ghép)."""
    return [
        token
        for token in tokens
        if token not in stopwords and len(token.replace("_", "")) >= min_len
    ]


def preprocess_text(
    text: str,
    stopwords: set[str] | frozenset[str] | None = None,
) -> list[str]:
    """Văn bản thô -> danh sách token sạch."""
    if stopwords is None:
        stopwords = get_stopwords()

    text = strip_markup(text)
    tokens = tokenize(text)
    tokens = keep_words(tokens)
    tokens = remove_stopwords(tokens, stopwords)
    return tokens


def preprocess_document(
    title: str | None,
    content: str | None,
    stopwords: set[str] | frozenset[str] | None = None,
) -> str:
    """Ghép Title + Content như lúc train rồi trả về chuỗi token đã xử lý.

    Dùng cùng công thức với `build_clean()` trong notebook:
        Title + ". " + Content
    Chỉ trả về một chuỗi đã nối bằng dấu cách, sẵn sàng đưa vào TF-IDF.
    """
    if stopwords is None:
        stopwords = get_stopwords()

    title = "" if title is None else str(title)
    content = "" if content is None else str(content)
    raw_text = title + ". " + content
    return " ".join(preprocess_text(raw_text, stopwords))


def preprocess_content_only(
    content: str | None,
    stopwords: set[str] | frozenset[str] | None = None,
) -> str:
    """Tiền xử lý chỉ phần Content (dùng khi không có tiêu đề)."""
    if stopwords is None:
        stopwords = get_stopwords()
    return " ".join(preprocess_text("" if content is None else str(content), stopwords))


__all__ = [
    "ROOT_DIR",
    "STOPWORDS_PATH",
    "load_stopwords",
    "get_stopwords",
    "strip_markup",
    "tokenize",
    "keep_words",
    "remove_stopwords",
    "preprocess_text",
    "preprocess_document",
    "preprocess_content_only",
]
