"""Split an Arabic (Egyptian-style) contract into clauses.

Recognises the structures used in Egyptian contracts:

    المادة (1) - مدة العقد            مادة 5 : التزامات الطرف الأول
    المادة الأولى: ...                البند الثالث (السرية): ...
    المادة (4)  <newline> مدة العقد <newline> نص البند ...
    الفصل / الباب / القسم ...         (section headers, used as context only)

When there are no explicit المادة/البند markers it falls back to numbered items
("1-", "2)") or ordinal adverbs ("أولاً:", "ثانياً:"), then to paragraphs.
Preamble text (title, date, parties, تمهيد) becomes one clause headed "الديباجة".
Digits written as ٠-٩ are treated as ASCII digits. Original spelling is preserved in
clause text (only matching is done on normalised text).
"""
from __future__ import annotations

import re

from .lang import normalize_ar, normalize_ar_map, slice_original
from .models import Clause

MIN_CLAUSE_CHARS = 20


# ------------------------------------------------------------------ ordinals
def _build_ordinals() -> dict[str, int]:
    d: dict[str, int] = {}

    def add(word: str, n: int) -> None:
        d[normalize_ar(word)] = n

    units = [("الأول", "الأولى"), ("الثاني", "الثانية"), ("الثالث", "الثالثة"), ("الرابع", "الرابعة"),
             ("الخامس", "الخامسة"), ("السادس", "السادسة"), ("السابع", "السابعة"), ("الثامن", "الثامنة"),
             ("التاسع", "التاسعة"), ("العاشر", "العاشرة")]
    for i, (m, f) in enumerate(units, 1):
        add(m, i)
        add(f, i)
    add("الحادي عشر", 11)
    add("الحادية عشرة", 11)
    add("الثاني عشر", 12)
    add("الثانية عشرة", 12)
    for i in range(3, 10):
        add(units[i - 1][0] + " عشر", 10 + i)
        add(units[i - 1][1] + " عشرة", 10 + i)
    tens = {20: ("العشرون", "العشرين"), 30: ("الثلاثون", "الثلاثين"), 40: ("الأربعون", "الأربعين"),
            50: ("الخمسون", "الخمسين")}
    for t, forms in tens.items():
        for tw in forms:
            add(tw, t)
        for u in range(1, 10):
            um, uf = ("الحادي", "الحادية") if u == 1 else units[u - 1]
            for tw in forms:
                add(f"{um} و{tw}", t + u)
                add(f"{uf} و{tw}", t + u)
    for k, v in list(d.items()):  # also without the definite article: "اول", "ثانيه"
        if k.startswith("ال"):
            d.setdefault(k[2:], v)
    return d


ORDINALS = _build_ordinals()
_ORD_ALT = "|".join(sorted((re.escape(k).replace(r"\ ", r"\s+") for k in ORDINALS), key=len, reverse=True))
_ADVERBS = {normalize_ar(w): n for n, w in enumerate(
    ["أولاً", "ثانياً", "ثالثاً", "رابعاً", "خامساً", "سادساً", "سابعاً", "ثامناً", "تاسعاً", "عاشراً"], 1)}

_L = r"(?![\u0621-\u064A0-9])"
MARK_RE = re.compile(
    rf"^\s*(?P<kw>الماده|ماده|البند|بند)\s*(?:رقم\s*)?"
    rf"(?P<num>\(\s*(?:\d+|{_ORD_ALT})\s*\)|\d+|{_ORD_ALT}){_L}\s*(?P<rest>.*)$")
SECTION_RE = re.compile(rf"^\s*(?:الفصل|الباب|القسم)\s+(?:\d+|{_ORD_ALT}){_L}\s*[:\-–—]?\s*(?P<t>.*)$")
NUM_RE = re.compile(r"^\s*\(?(?P<n>\d+(?:\.\d+)*)\s*[-–—.)]\s+(?P<rest>\S.*)$")
ADV_RE = re.compile(rf"^\s*(?P<adv>{'|'.join(_ADVERBS)})\s*[:\-–—.]?\s*(?P<rest>.*)$")
SIG_RE = re.compile(r"^\s*(?:الطرف\s+(?:الاول|الثاني)|توقيع\S*|التوقيع|الاسم|ختم\S*|الختم|[.\-_…]{3,})(?:\s.{0,40})?$")
_CROSSREF = re.compile(r"^(?:من|في|الي|علي|وفقا|طبقا|بشان|المشار|السابقه|السابق|اعلاه|المذكوره|والتي|التي|و)\b")
_SEP = re.compile(r"^[\s\-–—:.]*")


def _number_of(token: str) -> str:
    tok = re.sub(r"[()\s]", "", token) if token.startswith("(") else token.strip()
    if tok.isdigit():
        return str(int(tok))
    key = re.sub(r"\s+", " ", token.strip("() ").strip())
    return str(ORDINALS.get(key, key))


def _orig(line: str, mp: list[int], n_start: int, n_end: int) -> str:
    return slice_original(line, mp, n_start, n_end).strip(" \t:-–—.")


def _parse_rest(line: str, norm: str, mp: list[int], start: int) -> tuple[str, str, bool]:
    """Return (heading, body, awaiting_heading_on_next_line) for text after a marker."""
    start += _SEP.match(norm[start:]).end()
    rest = norm[start:]
    if not rest.strip():
        return "", "", True
    if rest.startswith("(") and ")" in rest[:70]:
        close = rest.index(")")
        heading = _orig(line, mp, start + 1, start + close)
        after = start + close + 1
        after += _SEP.match(norm[after:]).end()
        return heading, _orig(line, mp, after, len(norm)), False
    colon = rest.find(":")
    if 0 < colon <= 70 and len(rest[:colon].split()) <= 8:
        return _orig(line, mp, start, start + colon), _orig(line, mp, start + colon + 1, len(norm)), False
    words = rest.split()
    if len(words) <= 8 and not rest.rstrip().endswith((".", ",", ";")) and not _CROSSREF.match(rest):
        return _orig(line, mp, start, len(norm)), "", False
    return "", _orig(line, mp, start, len(norm)), False


def _marker(norm: str):
    """Match an article marker; reject in-text cross references ("المادة 5 من هذا العقد ...")."""
    m = MARK_RE.match(norm)
    if not m:
        return None
    rest = m.group("rest").strip()
    if rest and rest[0] not in "-–—:.(" and (_CROSSREF.match(rest) or len(rest.split()) > 8 or rest.endswith(".")):
        return None
    return m


def _paragraph_fallback(text: str) -> list[Clause]:
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]
    merged: list[str] = []
    for p in paras:
        if merged and len(merged[-1]) < 60:
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return [Clause(clause_id=f"c{i + 1}", number="", heading="", text=p, index=i)
            for i, p in enumerate(merged) if len(p) >= MIN_CLAUSE_CHARS]


def segment_ar(text: str) -> list[Clause]:
    info = []  # (original line, normalised, map)
    for raw in text.split("\n"):
        s = raw.strip()
        if s:
            n, mp = normalize_ar_map(s)
            info.append((s, n, mp))

    explicit = sum(1 for _, n, _ in info if _marker(n))
    numbered = sum(1 for _, n, _ in info if NUM_RE.match(n) or ADV_RE.match(n))
    if explicit >= 2:
        mode = "explicit"
    elif numbered >= 2:
        mode = "numbered"
    else:
        return _paragraph_fallback(text)

    blocks: list[dict] = []
    cur = {"number": "", "heading": "الديباجة", "body": [], "preamble": True, "await": False, "skip": False}
    section = ""
    for line, norm, mp in info:
        marker = None
        if mode == "explicit":
            m = _marker(norm)
            if m:
                marker = (_number_of(m.group("num")), m.start("rest"))
            else:
                sm = SECTION_RE.match(norm)
                if sm:
                    blocks.append(cur)
                    section = _orig(line, mp, sm.start("t"), len(norm)) or section
                    cur = {"number": "", "heading": "", "body": [], "preamble": False, "await": False, "skip": True}
                    continue
        else:
            m = NUM_RE.match(norm)
            if m:
                marker = (m.group("n"), m.start("rest"))
            else:
                a = ADV_RE.match(norm)
                if a:
                    marker = (str(_ADVERBS[a.group("adv")]), a.start("rest"))

        if marker:
            blocks.append(cur)
            heading, body, wait = _parse_rest(line, norm, mp, marker[1])
            cur = {"number": marker[0], "heading": heading or section, "body": [(body, normalize_ar(body))] if body else [],
                   "preamble": False, "await": wait, "skip": False, "own_heading": bool(heading)}
        elif cur.get("await") and len(norm.split()) <= 8 and not norm.rstrip().endswith((".", ":", ";")):
            cur["heading"], cur["await"], cur["own_heading"] = line.strip(" :-–—"), False, True
        else:
            cur["await"] = False
            cur["body"].append((line, norm))
    blocks.append(cur)

    # drop signature lines at the very end of the last block
    last = next((b for b in reversed(blocks) if b["body"]), None)
    if last:
        while last["body"] and SIG_RE.match(last["body"][-1][1]):
            last["body"].pop()

    clauses: list[Clause] = []
    for b in blocks:
        if b.get("skip"):
            continue
        body = " ".join(" ".join(t for t, _ in b["body"]).split())
        if len(body) < MIN_CLAUSE_CHARS:
            continue
        i = len(clauses)
        clauses.append(Clause(clause_id=f"c{i + 1}", number=b["number"], heading=b["heading"], text=body, index=i))
    return clauses or _paragraph_fallback(text)
