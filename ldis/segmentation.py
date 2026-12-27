"""Split a contract into clauses.

Handles numbered structures ("1.", "3.2", "Section 4", "Article IV"), run-in
headings ("10.2 Dispute Resolution. The parties..."), ALL-CAPS headings, and
falls back to paragraph splitting for unstructured text.
"""
from __future__ import annotations

import re

from .models import Clause

_NUM = (
    r"(?:(?:ARTICLE|Article|SECTION|Section)\s+(?:\d+|[IVXLC]+)[.:]?"
    r"|\d+(?:\.\d+)+[.)]?"
    r"|\d+[.)])"
)
NUM_RE = re.compile(rf"^(?P<num>{_NUM})\s+(?P<rest>\S.*)$")
_SMALL = {"and", "of", "the", "for", "to", "or", "in"}
RUNIN_RE = re.compile(
    r"^(?P<h>[A-Z][A-Za-z&/,'-]*(?:\s+(?:[A-Z][A-Za-z&/,'-]*|and|of|the|for|to|or|in)){0,5})"
    r"\.\s+(?P<b>[A-Z(].+)$"
)
MIN_CLAUSE_CHARS = 20


def _looks_like_heading(rest: str) -> bool:
    words = rest.split()
    if not words or len(words) > 9 or rest.rstrip()[-1] in ".;,":
        return False
    capped = sum(1 for w in words if w[0].isupper() or w.lower() in _SMALL or not w[0].isalpha())
    return capped / len(words) >= 0.7


def _is_caps_heading(line: str) -> bool:
    return (
        len(line) <= 80
        and line == line.upper()
        and bool(re.search(r"[A-Z]{3}", line))
        and not line.endswith((".", ";", ","))
        and len(line.split()) <= 10
    )


def _blocks(text: str) -> list[dict]:
    blocks: list[dict] = []
    cur = {"number": "", "heading": "", "body": [], "preamble": True}
    for raw in text.split("\n"):
        s = raw.strip()
        if not s:
            continue
        m = NUM_RE.match(s)
        if m:
            blocks.append(cur)
            num = m.group("num").strip().rstrip(".):")
            rest = m.group("rest").strip()
            heading, body = "", ""
            if _looks_like_heading(rest):
                heading = rest.strip(" :")
            else:
                r = RUNIN_RE.match(rest)
                if r:
                    heading, body = r.group("h"), r.group("b")
                else:
                    body = rest
            cur = {"number": num, "heading": heading, "body": [body] if body else [], "preamble": False}
        elif _is_caps_heading(s) and not (cur["preamble"] and not cur["body"] and not blocks):
            blocks.append(cur)
            cur = {"number": "", "heading": s, "body": [], "preamble": False}
        else:
            cur["body"].append(s)
    blocks.append(cur)
    return blocks


def _paragraph_fallback(text: str) -> list[Clause]:
    paras = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]
    merged: list[str] = []
    for p in paras:
        if merged and len(merged[-1]) < 60:
            merged[-1] = f"{merged[-1]} {p}"
        else:
            merged.append(p)
    return [
        Clause(clause_id=f"c{i + 1}", number="", heading="", text=p, index=i)
        for i, p in enumerate(merged)
        if len(p) >= MIN_CLAUSE_CHARS
    ]


def segment(text: str) -> list[Clause]:
    from .lang import is_arabic

    if is_arabic(text):
        from .segmentation_ar import segment_ar

        return segment_ar(text)
    blocks = _blocks(text)
    if sum(1 for b in blocks if b["number"]) < 2 and sum(1 for b in blocks if b["heading"]) < 2:
        return _paragraph_fallback(text)

    clauses: list[Clause] = []
    section = ""
    for b in blocks:
        body = " ".join(" ".join(b["body"]).split())
        if not body:
            if b["heading"] and not b["preamble"]:
                section = b["heading"]
            continue
        if b["preamble"]:
            heading = "Preamble"
        else:
            heading = b["heading"] or section
        if len(body) < MIN_CLAUSE_CHARS:
            continue
        i = len(clauses)
        clauses.append(Clause(clause_id=f"c{i + 1}", number=b["number"], heading=heading, text=body, index=i))
    return clauses or _paragraph_fallback(text)
