"""Shared text helpers: sentence splitting, durations / values (English + Arabic),
and the hybrid word+character TF-IDF vectoriser (language-aware)."""
from __future__ import annotations

import re
from typing import Iterator

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from .lang import ar_tokens, detect_language, is_arabic, normalize_ar

# --------------------------------------------------------------------------- #
# Sentence splitting
# --------------------------------------------------------------------------- #
_ABBR = ("Inc", "Ltd", "Corp", "Co", "No", "Nos", "vs", "etc", "e.g", "i.e",
         "Sec", "St", "Mr", "Ms", "Mrs", "Dr", "U.S", "S.A", "Art", "Cl", "Ch", "L.L.C")
_ABBR_END = re.compile(r"(?:^|[\s(])(?:%s)\.$" % "|".join(re.escape(a) for a in _ABBR))
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"“])")
_SPLIT_AR = re.compile(r"(?<=[.!?؟؛])\s+(?=\S)")
_AR_ABBR_END = re.compile(r"(?:ش\.م\.م|ش\.م\.ع|ج\.م\.ع|ج\.م|ص\.ب|ق\.م|م\.ع)\.$")


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    if is_arabic(text):
        parts = _SPLIT_AR.split(text)
        end_abbr = _AR_ABBR_END
    else:
        parts = _SPLIT.split(text)
        end_abbr = _ABBR_END
    merged: list[str] = []
    for part in parts:
        if merged and end_abbr.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return [p.strip() for p in merged if p.strip()]


# --------------------------------------------------------------------------- #
# Durations ("sixty (60) days", "two (2) years", "30 days", "thirty days")
# --------------------------------------------------------------------------- #
WORD_NUM = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15,
    "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45, "fifty": 50,
    "sixty": 60, "ninety": 90, "one hundred twenty": 120, "one hundred eighty": 180,
}
_UNIT_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}
_DIGIT_DUR = re.compile(
    r"(?:\((?P<p>\d+)\)|(?<![\w.])(?P<d>\d+))\s*(?:calendar\s+|business\s+)?"
    r"(?P<unit>day|week|month|year)s?\b",
    re.I,
)
_WORDS_ALT = "|".join(sorted((re.escape(w) for w in WORD_NUM), key=len, reverse=True))
_WORD_DUR = re.compile(
    rf"\b(?P<w>{_WORDS_ALT})\s+(?:calendar\s+|business\s+)?(?P<unit>day|week|month|year)s?\b", re.I
)


def iter_durations(text: str) -> Iterator[tuple[int, str]]:
    """Yield (number, unit) for every duration expression, e.g. (60, 'day')."""
    seen: set[tuple[int, str]] = set()
    for m in _DIGIT_DUR.finditer(text):
        n = int(m.group("p") or m.group("d"))
        key = (n, m.group("unit").lower())
        yield key
        seen.add(key)
    for m in _WORD_DUR.finditer(text):
        key = (WORD_NUM[m.group("w").lower()], m.group("unit").lower())
        if key not in seen:
            yield key


def to_days(n: int, unit: str) -> int:
    return n * _UNIT_DAYS[unit]


# ---- Arabic durations -------------------------------------------------------
_AR_UNITS = {
    "يوم": "day", "يوما": "day", "ايام": "day", "اسبوع": "week", "اسبوعا": "week", "اسابيع": "week",
    "شهر": "month", "شهرا": "month", "اشهر": "month", "شهور": "month",
    "سنه": "year", "سنوات": "year", "سنين": "year", "عام": "year", "عاما": "year", "اعوام": "year",
}
_AR_DUALS = {"يومين": "day", "اسبوعين": "week", "شهرين": "month", "شهران": "month",
             "سنتين": "year", "سنتان": "year", "عامين": "year", "عامان": "year"}
_AR_NUM_WORDS = {normalize_ar(k): v for k, v in {
    "واحد": 1, "واحدة": 1, "اثنان": 2, "اثنين": 2, "اثنتين": 2, "ثلاث": 3, "ثلاثة": 3, "أربع": 4, "أربعة": 4,
    "خمس": 5, "خمسة": 5, "ست": 6, "ستة": 6, "سبع": 7, "سبعة": 7, "ثمان": 8, "ثماني": 8, "ثمانية": 8,
    "تسع": 9, "تسعة": 9, "عشر": 10, "عشرة": 10, "أحد عشر": 11, "إحدى عشرة": 11, "اثنا عشر": 12, "اثني عشر": 12,
    "ثلاثة عشر": 13, "أربعة عشر": 14, "خمسة عشر": 15, "خمس عشرة": 15, "ستة عشر": 16, "سبعة عشر": 17,
    "ثمانية عشر": 18, "تسعة عشر": 19, "عشرين": 20, "عشرون": 20, "ثلاثين": 30, "ثلاثون": 30,
    "أربعين": 40, "أربعون": 40, "خمسين": 50, "خمسون": 50, "ستين": 60, "ستون": 60, "سبعين": 70,
    "ثمانين": 80, "تسعين": 90, "مائة": 100, "مئة": 100, "مائة وعشرين": 120, "مائة وثمانين": 180,
}.items()}
_AR_U_ALT = "|".join(sorted(_AR_UNITS, key=len, reverse=True))
_AR_D_ALT = "|".join(sorted(_AR_DUALS, key=len, reverse=True))
_AR_W_ALT = "|".join(sorted((w.replace(" ", r"\s+") for w in _AR_NUM_WORDS), key=len, reverse=True))
_B = r"(?<![\u0621-\u064A])[وبلف]?"  # allow an attached one-letter prefix: وسنتين، لمدة
_E = r"(?![\u0621-\u064A])"
_AR_DIGIT_DUR = re.compile(
    rf"(?:\(\s*(?P<p>\d+)\s*\)|(?<![\d./])(?P<d>\d+))\s*(?:\(\s*[\u0621-\u064A ]{{1,25}}\)\s*)?(?P<u>{_AR_U_ALT}){_E}")
_AR_WORD_DUR = re.compile(rf"{_B}(?P<w>{_AR_W_ALT}){_E}\s+(?:\(\s*\d+\s*\)\s*)?(?P<u>{_AR_U_ALT}){_E}")
_AR_DUAL = re.compile(rf"{_B}(?P<u>{_AR_D_ALT}){_E}")
_AR_ONE = re.compile(rf"{_B}(?P<u>سنه|شهر|يوم|اسبوع|عام){_E}\s+واحد[ه]?{_E}")
_AR_UNIT_NAME = {"day": "يوم", "week": "أسبوع", "month": "شهر", "year": "سنة"}


def iter_durations_ar(text: str) -> Iterator[tuple[int, str]]:
    """Arabic durations -> (number, 'day'|'week'|'month'|'year'); digits, number words and duals."""
    t = normalize_ar(text)
    seen: set[tuple[int, str]] = set()

    def emit(key: tuple[int, str]):
        if key not in seen:
            seen.add(key)
            return key
        return None

    for m in _AR_DIGIT_DUR.finditer(t):
        k = emit((int(m.group("p") or m.group("d")), _AR_UNITS[m.group("u")]))
        if k:
            yield k
    for m in _AR_WORD_DUR.finditer(t):
        w = re.sub(r"\s+", " ", m.group("w"))
        if w in _AR_NUM_WORDS:
            k = emit((_AR_NUM_WORDS[w], _AR_UNITS[m.group("u")]))
            if k:
                yield k
    for m in _AR_DUAL.finditer(t):
        k = emit((2, _AR_DUALS[m.group("u")]))
        if k:
            yield k
    for m in _AR_ONE.finditer(t):
        k = emit((1, _AR_UNITS[m.group("u")]))
        if k:
            yield k


# --------------------------------------------------------------------------- #
# Money / percentage / duration tokens (used to describe changes between versions)
# --------------------------------------------------------------------------- #
_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?")
_PERCENT = re.compile(r"\d+(?:\.\d+)?\s*%")
_AR_MONEY = re.compile(
    r"(?<![\d.,/])(?P<a>\d[\d,]*(?:\.\d+)?)\s*(?:\([^)]{1,40}\)\s*)?(?P<c>جنيها مصريا|جنيه مصري|جنيها|جنيه|ج\.م|دولارا امريكيا|دولار امريكي|دولارا|دولار|يورو)")
_AR_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|بالمايه|في المايه)")
_CURRENCY_NORM = {"جنيها مصريا": "جنيه", "جنيه مصري": "جنيه", "جنيها": "جنيه", "ج.م": "جنيه",
                  "دولارا امريكيا": "دولار", "دولار امريكي": "دولار", "دولارا": "دولار"}


def _extract_values_ar(text: str) -> list[str]:
    t = normalize_ar(text)
    vals = [f"{m.group('a').replace(',', '')} {_CURRENCY_NORM.get(m.group('c'), m.group('c'))}" for m in _AR_MONEY.finditer(t)]
    vals += [f"{m.group(1)}%" for m in _AR_PERCENT.finditer(t)]
    vals += [f"{n} {_AR_UNIT_NAME[u]}" for n, u in iter_durations_ar(text)]
    return vals


def extract_values(text: str) -> list[str]:
    """Normalised money / percentage / duration tokens found in `text`."""
    if is_arabic(text):
        return _extract_values_ar(text)
    vals = [re.sub(r"\s+", "", m.group()) for m in _MONEY.finditer(text)]
    vals += [re.sub(r"\s+", "", m.group()) for m in _PERCENT.finditer(text)]
    vals += [f"{n} {u}{'s' if n != 1 else ''}" for n, u in iter_durations(text)]
    return vals


# --------------------------------------------------------------------------- #
# Hybrid word + character TF-IDF (robust to legal morphology: liable/liability)
# --------------------------------------------------------------------------- #
class HybridVectorizer:
    """Concatenates word(1-2)-gram and char_wb(3-5)-gram TF-IDF so that
    cosine similarity == w * cos_word + (1 - w) * cos_char.

    ``lang`` ("en" | "ar") is detected from the fitting corpus when omitted. For Arabic the
    word analyser normalises, drops stop-words and light-stems; the character analyser works on
    normalised text.
    """

    def __init__(self, word_weight: float = 0.6, lang: str | None = None):
        self.word_weight = word_weight
        self.lang = lang
        self.word: TfidfVectorizer | None = None
        self.char: TfidfVectorizer | None = None

    def _build(self, lang: str) -> None:
        if lang == "ar":
            self.word = TfidfVectorizer(tokenizer=ar_tokens, token_pattern=None, lowercase=False,
                                        ngram_range=(1, 2), sublinear_tf=True)
            self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                        preprocessor=normalize_ar, lowercase=False)
        else:
            self.word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)

    def fit(self, texts: list[str]) -> "HybridVectorizer":
        self.lang = self.lang or detect_language(" ".join(texts)[:20000])
        self._build(self.lang)
        try:
            self.word.fit(texts)
        except ValueError:  # empty vocabulary (e.g. only stop-words) -> character n-grams only
            self.word = None
        self.char.fit(texts)
        return self

    def transform(self, texts: list[str]):
        xc = self.char.transform(texts)
        if self.word is None:
            return xc.tocsr()
        xw = self.word.transform(texts) * np.sqrt(self.word_weight)
        return sparse.hstack([xw, xc * np.sqrt(1.0 - self.word_weight)]).tocsr()

    def similarity(self, a: list[str], b: list[str]) -> np.ndarray:
        return (self.transform(a) @ self.transform(b).T).toarray()
