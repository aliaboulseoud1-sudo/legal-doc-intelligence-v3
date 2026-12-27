"""Summaries and key-fact extraction.

* ``extractive_summary``  - TextRank over sentences with legal-cue boosting.
* ``extract_key_info``    - parties, dates, term, governing law, payment terms ...
* ``build_summary``       - overview + highlights + per-topic one-liners.

Abstractive (Transformer / LLM) summaries live in ``backends`` and are plugged
in by the pipeline when available.
"""
from __future__ import annotations

import re
from typing import Any

import numpy as np

from .models import AnalyzedClause
from .keyinfo_ar import extract_key_info_ar, overview_ar
from .lang import is_arabic, normalize_ar
from .textutils import HybridVectorizer, split_sentences

_CUE = re.compile(
    r"\b(shall|must|may\s+not|terminat\w+|pay\w*|liab\w+|indemnif\w+|confidential\w*|govern\w+|"
    r"warrant\w+|renew\w*|assign\w*|exclusive|breach|notice)\b",
    re.I,
)
_NUMBERY = re.compile(r"\$\s?\d|\d+\s*%|\(\d+\)|\b\d+\s+(?:days?|months?|years?)\b", re.I)


def textrank_scores(sentences: list[str], damping: float = 0.85, iters: int = 60) -> np.ndarray:
    n = len(sentences)
    if n == 0:
        return np.array([])
    if n == 1:
        return np.array([1.0])
    x = HybridVectorizer(word_weight=0.7).fit(sentences).transform(sentences)
    sim = (x @ x.T).toarray()
    np.fill_diagonal(sim, 0.0)
    row = sim.sum(axis=1, keepdims=True)
    row[row == 0] = 1.0
    p = sim / row
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        r_new = (1 - damping) / n + damping * (p.T @ r)
        if np.abs(r_new - r).sum() < 1e-9:
            r = r_new
            break
        r = r_new
    return r


_CUE_AR = re.compile(
    r"(?:يلتزم|تلتزم|يجوز|يحق|لا يجوز|فسخ|انهاء|ينتهي|سداد|يسدد|مسوول|مسؤول|تعويض|سري|افشاء|يخضع|ضمان|تجديد|يتجدد|"
    r"التنازل|اخطار|اشعار|غرامه|فايده|فائده|التحكيم|محكمه)")
_NUMBERY_AR = re.compile(r"\d+\s*%|\(\d+\)|\d+\s*(?:يوم|ايام|شهر|اشهر|سنه|سنوات|جنيه)")


def _sentence_scores(sentences: list[str]) -> np.ndarray:
    tr = textrank_scores(sentences)
    if tr.max() > 0:
        tr = tr / tr.max()
    if sentences and is_arabic(" ".join(sentences)):
        ns = [normalize_ar(s) for s in sentences]
        cue = np.array([min(len(_CUE_AR.findall(s)), 3) * 0.08 + (0.07 if _NUMBERY_AR.search(s) else 0.0) for s in ns])
        length_pen = np.array([0.0 if 30 <= len(s) <= 300 else -0.15 for s in sentences])
        return tr + cue + length_pen
    cue = np.array([min(len(_CUE.findall(s)), 3) * 0.08 + (0.07 if _NUMBERY.search(s) else 0.0) for s in sentences])
    length_pen = np.array([0.0 if 40 <= len(s) <= 320 else -0.15 for s in sentences])
    return tr + cue + length_pen


def extractive_summary(text: str, n: int = 5) -> list[str]:
    sentences = split_sentences(text)
    if len(sentences) <= n:
        return sentences
    scores = _sentence_scores(sentences)
    top = sorted(np.argsort(-scores)[:n])
    return [sentences[i] for i in top]


def best_sentence(text: str, max_chars: int = 220) -> str:
    sentences = split_sentences(text)
    if not sentences:
        return text[:max_chars]
    scores = _sentence_scores(sentences) if len(sentences) > 1 else np.array([1.0])
    s = sentences[int(np.argmax(scores))]
    return s if len(s) <= max_chars else s[: max_chars - 1].rstrip() + "…"


# --------------------------------------------------------------------------- #
# Key info
# --------------------------------------------------------------------------- #
_MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
_DATE = re.compile(rf"(?:{_MONTHS})\s+\d{{1,2}},\s+\d{{4}}|\d{{1,2}}\s+(?:{_MONTHS})\s+\d{{4}}|\d{{4}}-\d{{2}}-\d{{2}}")
_PARTIES = re.compile(
    r"(?:by\s+and\s+)?between\s+(?P<a>.+?)\s*\(\s*(?:the\s+|hereinafter\s+)?[\"“'](?P<ra>[^\"”']+)[\"”']\s*\)\s*,?\s*and\s+"
    r"(?P<b>.+?)\s*\(\s*(?:the\s+|hereinafter\s+)?[\"“'](?P<rb>[^\"”']+)[\"”']\s*\)",
    re.I | re.S,
)
_TERM = re.compile(r"(?:initial\s+)?term\s+of\s+(?P<t>[\w-]+(?:\s*\(\d+\))?\s+(?:years?|months?))", re.I)
_GOV = re.compile(
    r"governed\s+by(?:\s+and\s+(?:construed|interpreted)\s+(?:in\s+accordance\s+with|under))?\s+the\s+laws?\s+of\s+(?:the\s+)?"
    r"(?P<j>[A-Z][A-Za-z ]+?)(?=,|\.|\s+without|\s+excluding|\s+and\b)"
)
_PAY_DAYS = re.compile(r"within\s+(?P<d>[\w-]+(?:\s*\(\d+\))?)\s+days\s+of\s+(?:receipt|the\s+invoice|invoice)", re.I)
_NET = re.compile(r"\bnet\s+(\d+)\b", re.I)
_NOTICE_CONV = re.compile(r"(?P<n>[\w-]+\s*\(\d+\))\s+days['’]?\s+(?:prior\s+)?written\s+notice", re.I)
_LATE = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*(?:per\s+month|monthly)", re.I)
_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?")
_DOCTYPE = re.compile(
    r"\b(Master\s+Services?|Services?|Non-?Disclosure|Confidentiality|Employment|Consulting|Lease|License|"
    r"Licensing|Sales?|Purchase|Distribution|Partnership|Loan|Software|Subscription|Supply)\s+Agreement\b", re.I)


def _first(rx: re.Pattern, text: str, group: int | str = 0) -> str | None:
    m = rx.search(text)
    return m.group(group).strip() if m else None


def extract_key_info(text: str, clauses: list[AnalyzedClause] | None = None, lang: str | None = None) -> dict[str, Any]:
    if (lang or ("ar" if is_arabic(text) else "en")) == "ar":
        return extract_key_info_ar(text, clauses)
    head = text[:2500]
    info: dict[str, Any] = {}

    doc_type = _first(_DOCTYPE, head)
    info["document_type"] = " ".join(doc_type.split()).title() if doc_type else None

    m = _PARTIES.search(head)
    if m:
        def clean(s: str) -> str:
            return re.split(r",\s+(?:a|an|the)\s+", " ".join(s.split()), maxsplit=1)[0].strip(" ,")
        info["parties"] = [
            {"name": clean(m.group("a")), "role": m.group("ra")},
            {"name": clean(m.group("b")), "role": m.group("rb")},
        ]
    else:
        info["parties"] = []

    info["effective_date"] = _first(_DATE, head)
    info["term"] = _first(_TERM, text, "t")
    info["governing_law"] = _first(_GOV, text, "j")

    pay = _first(_PAY_DAYS, text, "d")
    net = _first(_NET, text, 1)
    info["payment_terms"] = f"{pay} days from receipt of invoice" if pay else (f"Net {net} days" if net else None)

    info["late_interest"] = (_first(_LATE, text, 1) + "% per month") if _LATE.search(text) else None
    info["convenience_notice"] = (_first(_NOTICE_CONV, text, "n") + " days' written notice") if _NOTICE_CONV.search(text) else None
    info["auto_renewal"] = bool(re.search(r"\bautomatically\s+(?:renew|extend)", text, re.I))
    info["monetary_amounts"] = sorted(set(re.sub(r"\s+", "", x) for x in _MONEY.findall(text)))

    cap = None
    for c in clauses or []:
        if c.clause_type.label == "limitation_of_liability":
            for s in split_sentences(c.clause.text):
                if re.search(r"not\s+exceed|limited\s+to|unlimited", s, re.I):
                    cap = f"{c.clause.label}: {s}"
                    break
        if cap:
            break
    info["liability_cap"] = cap
    return info


# --------------------------------------------------------------------------- #
# Summary assembly
# --------------------------------------------------------------------------- #
def build_summary(text: str, clauses: list[AnalyzedClause], key_info: dict[str, Any], n_highlights: int = 5,
                  lang: str | None = None) -> dict[str, Any]:
    if (lang or ("ar" if is_arabic(text) else "en")) == "ar":
        body = " ".join(c.clause.text for c in clauses)
        by_topic = {}
        for c in clauses:
            label = c.clause_type.label
            if label != "other" and label not in by_topic:
                by_topic[label] = f"[{c.clause.label}] {c.summary}"
        return {"overview": overview_ar(key_info), "highlights": extractive_summary(body, n_highlights),
                "by_topic": by_topic, "method": "extractive (TextRank + legal cue boosting, Arabic)"}
    parts = []
    dt = key_info.get("document_type") or "agreement"
    parties = key_info.get("parties") or []
    if len(parties) == 2:
        parts.append(f"This {dt} is between {parties[0]['name']} ({parties[0]['role']}) and {parties[1]['name']} ({parties[1]['role']})")
    else:
        parts.append(f"This document is a {dt}")
    if key_info.get("effective_date"):
        parts[-1] += f", effective {key_info['effective_date']}"
    parts[-1] += "."
    facts = []
    if key_info.get("term"):
        facts.append(f"initial term of {key_info['term']}")
    if key_info.get("auto_renewal"):
        facts.append("renews automatically")
    if key_info.get("payment_terms"):
        facts.append(f"payment due {key_info['payment_terms']}")
    if key_info.get("governing_law"):
        gl = key_info["governing_law"]
        if re.match(r"(State|Commonwealth|Province|Republic|Federal|Kingdom)\b", gl):
            gl = "the " + gl
        facts.append("governed by the law of " + gl)
    if facts:
        parts.append("Key terms: " + "; ".join(facts) + ".")

    body = " ".join(c.clause.text for c in clauses)
    highlights = extractive_summary(body, n_highlights)

    by_topic: dict[str, str] = {}
    for c in clauses:
        label = c.clause_type.label
        if label == "other" or label in by_topic:
            continue
        by_topic[label] = f"[{c.clause.label}] {c.summary}"

    return {
        "overview": " ".join(parts),
        "highlights": highlights,
        "by_topic": by_topic,
        "method": "extractive (TextRank + legal cue boosting)",
    }
