"""Language detection and Arabic text normalisation.

Everything Arabic-specific that other modules share lives here:

* ``detect_language`` / ``is_arabic``      - script-based detection ("ar" | "en")
* ``normalize_ar``                          - orthographic normalisation used for matching
* ``normalize_ar_map``                      - same, plus an index map back to the original text
* ``normalize_ar_pattern``                  - normalise a regex written in natural Arabic spelling
* ``ar_tokens``                             - tokeniser with a light stemmer (for TF-IDF)

Normalisation is deliberately *character-for-character* (or deletion) so that
match offsets found in normalised text can be mapped back onto the original
text, which is what the UI highlights.

    alef variants  أ إ آ ٱ -> ا          ya / alef maqsura  ى -> ي
    ta marbuta     ة -> ه                hamza on seat      ؤ -> و , ئ -> ي
    Arabic-Indic digits ٠-٩ and Persian ۰-۹ -> 0-9
    tashkeel (harakat) and tatweel (ـ)   -> removed
    ، ؛ ؟ ٪ -> , ; ? %          ASCII upper-case -> lower-case
"""
from __future__ import annotations

import re

_AR_RANGE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LETTER = re.compile(r"[^\W\d_]")


def arabic_ratio(text: str) -> float:
    """Share of alphabetic characters (first 20k chars) that are Arabic-script."""
    letters = _LETTER.findall(text[:20000])
    if not letters:
        return 0.0
    return sum(1 for ch in letters if _AR_RANGE.match(ch)) / len(letters)


def is_arabic(text: str, threshold: float = 0.3) -> bool:
    return arabic_ratio(text) >= threshold


def detect_language(text: str) -> str:
    return "ar" if is_arabic(text) else "en"


# --------------------------------------------------------------------------- #
# Normalisation tables
# --------------------------------------------------------------------------- #
_BASE: dict[int, str | None] = {}
for _c in "أإآٱ":
    _BASE[ord(_c)] = "ا"
_BASE.update({
    ord("ى"): "ي", ord("ة"): "ه", ord("ؤ"): "و", ord("ئ"): "ي", ord("ک"): "ك", ord("ی"): "ي",
    ord("٪"): "%", ord("،"): ",", ord("؛"): ";", ord("؟"): "?",
})
for _i, (_a, _p) in enumerate(zip("٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹")):
    _BASE[ord(_a)] = str(_i)
    _BASE[ord(_p)] = str(_i)
for _c in list(range(0x064B, 0x0660)) + [0x0670, 0x0640]:  # tashkeel, dagger alef, tatweel
    _BASE[_c] = None

_TEXT_TRANS = dict(_BASE)
for _c in range(ord("A"), ord("Z") + 1):
    _TEXT_TRANS[_c] = chr(_c + 32)


def normalize_ar(text: str) -> str:
    return text.translate(_TEXT_TRANS)


def normalize_ar_pattern(pattern: str) -> str:
    """Normalise a regex written with natural Arabic spelling (does not lower-case ASCII,
    so escapes such as \\S / \\W survive)."""
    return pattern.translate(_BASE)


def normalize_ar_map(text: str) -> tuple[str, list[int]]:
    """Return (normalised_text, idx_map) where idx_map[i] is the index in `text`
    of the character that produced normalised_text[i]."""
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text):
        o = ord(ch)
        rep = _TEXT_TRANS.get(o, ch)
        if rep is None:
            continue
        out.append(rep)
        idx.append(i)
    return "".join(out), idx


def slice_original(original: str, idx_map: list[int], start: int, end: int) -> str:
    """Original-text substring corresponding to normalised span [start, end)."""
    if end <= start or start >= len(idx_map):
        return ""
    return original[idx_map[start]: idx_map[min(end, len(idx_map)) - 1] + 1]


# --------------------------------------------------------------------------- #
# Tokeniser with a light stemmer
# --------------------------------------------------------------------------- #
_TOKEN = re.compile(r"[\u0621-\u064A]+|[a-z]+|\d+(?:[./]\d+)*")
_PREFIXES = tuple(sorted(
    (normalize_ar(p) for p in ("وبال", "وكال", "وال", "ولل", "بال", "كال", "فال", "لل", "ال")),
    key=len, reverse=True))
_SUFFIXES = tuple(sorted(
    (normalize_ar(s) for s in ("ات", "ان", "ين", "ها", "هم", "هن", "كم", "نا", "ه", "ي")),
    key=len, reverse=True))

AR_STOP = frozenset(normalize_ar(w) for w in """
من في على الى عن ان أن إن او أو ثم هذا هذه ذلك تلك الذي التي الذين اللذان كل اي أي ما قد كان يكون تكون
وفقا طبقا بان بأن لدى لدي بين عند حتى حتي اذا إذا اذ كما كذلك هو هي هم هن نحن انه أنه انها أنها
به بها بهم له لها لهم فيه فيها منه منها عليه عليها اليه اليها وذلك ايضا أيضا
""".split())


def _stem(tok: str) -> str:
    if len(tok) <= 3 or not tok[0] > "\u0600":
        return tok
    for p in _PREFIXES:
        if tok.startswith(p) and len(tok) - len(p) >= 2:
            tok = tok[len(p):]
            break
    for s in _SUFFIXES:
        if tok.endswith(s) and len(tok) - len(s) >= 3:
            tok = tok[: -len(s)]
            break
    return tok


def ar_tokens(text: str) -> list[str]:
    """Normalise, tokenise, drop stop-words, light-stem. Latin words and numbers are kept."""
    out = []
    for t in _TOKEN.findall(normalize_ar(text)):
        if t in AR_STOP or (len(t) < 2 and not t.isdigit()):
            continue
        out.append(_stem(t))
    return out
