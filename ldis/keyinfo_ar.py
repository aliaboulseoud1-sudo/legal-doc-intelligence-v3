"""Arabic key-fact extraction and overview sentence (rule-based, explainable)."""
from __future__ import annotations

import re
from typing import Any

from .lang import normalize_ar, normalize_ar_map, normalize_ar_pattern, slice_original
from .models import AnalyzedClause
from .textutils import iter_durations_ar, split_sentences

_DOCTYPE = re.compile(r"^\s*((?:عقد|اتفاقيه|اتفاقية)\s+[^\n]{2,70})", re.M)
_PARTY = re.compile(
    r"(?:اولا|ثانيا|ثالثا)\s*[:：]\s*(?P<name>[^،\n]{3,90}?)\s*[،,]"
    r"(?P<rest>[^\n]*?)(?:يشار اليه\S*|ويشار اليه\S*|المشار اليه\S*)\s+فيما بعد\s+ب[ـ]?\s*[\"“«'](?P<role>[^\"”»']+)[\"”»']"
)
_DATE = re.compile(r"(?:الموافق\s+)?(?P<d>\d{1,2}\s*[/\-.]\s*\d{1,2}\s*[/\-.]\s*\d{4})")
_DATE_WORD = re.compile(r"\d{1,2}\s+(?:يناير|فبراير|مارس|ابريل|مايو|يونيو|يوليو|اغسطس|سبتمبر|اكتوبر|نوفمبر|ديسمبر)\s+\d{4}")
_GOV = re.compile(r"(?:يخضع|تخضع|يحكم|تحكم|تسري|يسري|يطبق|تطبق)(?: \S+){0,10}? (?:القانون|قانون|قوانين) (?P<j>[^\.،\n]{2,40})")
_COURT = re.compile(r"(?:محكمه|محاكم)\s+(?:ال)?\S+(?:\s+(?:الاقتصاديه|الابتدايي[هة]|الاستيناف|الجزييه|الكليه|الجزئيه))?")
_ARB = re.compile(r"التحكيم\s+(?:النهايي\s+)?(?:ب\S*\s+)?(?:مدينه\s+)?(?:\S+\s+){0,2}?(?:لندن|دبي|باريس|جنيف|القاهره|نيويورك)")
_LATE_AR = re.compile(r"فايد[هة]\s+تاخيري[هة][^\.\n]{0,40}?(?P<n>\d+(?:\.\d+)?)\s*%\s*(?P<p>شهريا|سنويا)")
_NOTICE_CONV = re.compile(r"اخطار[اً]?[^\.\n]{0,40}?(?:قبل|بمده)")
_AUTO = re.compile(normalize_ar_pattern(r"(?:يتجدد|تجدد|يمتد|تمتد)(?: \S+){0,6}? (?:تلقائي\S*|ضمني\S*|من تلقاء نفسه)"))
_MONEY = re.compile(r"\d[\d,\.]*\s*(?:جنيه|دولار|يورو)")

def _unit_word(n: int, unit: str) -> str:
    if unit == "year":
        return {1: "سنة واحدة", 2: "سنتان"}.get(n) or (f"{n} سنوات" if 3 <= n <= 10 else f"{n} سنة")
    if unit == "month":
        return {1: "شهر واحد", 2: "شهران"}.get(n) or (f"{n} أشهر" if 3 <= n <= 10 else f"{n} شهراً")
    return {1: "يوم واحد", 2: "يومان"}.get(n) or (f"{n} أيام" if 3 <= n <= 10 else f"{n} يوماً")


def _n(text: str) -> str:
    return normalize_ar(text)


def _fmt_dur(n: int, unit: str) -> str:
    return _unit_word(n, unit)


def _restore(text: str, norm_full: str, frag: str) -> str:
    """Original spelling of a normalised fragment (first occurrence)."""
    n, idx = normalize_ar_map(text)
    k = n.find(frag)
    return slice_original(text, idx, k, k + len(frag)) if k >= 0 else frag


def extract_key_info_ar(text: str, clauses: list[AnalyzedClause] | None = None) -> dict[str, Any]:
    """Return the same keys as the English extractor so the UI/API can treat both alike."""
    head_raw = text[:3500]
    head, hidx = normalize_ar_map(head_raw)
    t = _n(text)
    info: dict[str, Any] = {}

    m = _DOCTYPE.search(head_raw)
    info["document_type"] = " ".join(m.group(1).split()) if m else None

    parties = []
    for pm in _PARTY.finditer(head):
        s, e = pm.span("name")
        rs, re_ = pm.span("role")
        parties.append({"name": " ".join(slice_original(head_raw, hidx, s, e).split()),
                        "role": " ".join(slice_original(head_raw, hidx, rs, re_).split())})
    info["parties"] = parties[:2]

    dm = _DATE.search(head) or _DATE_WORD.search(head)
    info["effective_date"] = slice_original(head_raw, hidx, *dm.span()).replace("الموافق", "").strip() if dm else None

    term = None
    for c in clauses or []:
        if c.clause_type.label in ("term_renewal", "renewal", "term"):
            for n, u in iter_durations_ar(_n(c.clause.text)):
                if u in ("year", "month"):
                    term = _fmt_dur(n, u)
                    break
        if term:
            break
    if not term:
        mt = re.search(r"مده (?:هذا )?العقد\s*[^\.\n]{0,30}?", t)
        if mt:
            for n, u in iter_durations_ar(t[mt.start(): mt.end() + 80]):
                if u in ("year", "month"):
                    term = _fmt_dur(n, u)
                    break
    info["term"] = term

    gm = _GOV.search(t)
    t_idx_gl = None
    info["governing_law"] = None
    if gm:
        # take the original text span when lengths match (normalisation is char-for-char except deletions)
        j = slice_original(text, t_idx_gl, *gm.span("j")).strip() if False else gm.group("j").strip()
        info["governing_law"] = "القانون المصري" if ("مصري" in j or "مصر" in j) else "القانون " + _restore(text, t, j)
    t_n, t_idx = normalize_ar_map(text)
    cm = _COURT.search(t_n)
    am = _ARB.search(t_n)
    forum = None
    if am:
        forum = slice_original(text, t_idx, *am.span()).strip()
    elif cm:
        forum = slice_original(text, t_idx, *cm.span()).strip()
    info["dispute_forum"] = forum

    pay = None
    for n, u in iter_durations_ar(t[t.find("فاتور"): t.find("فاتور") + 220]) if "فاتور" in t else []:
        if u == "day":
            pay = f"خلال {_unit_word(n, 'day')} من تاريخ استلام الفاتورة"
            break
    info["payment_terms"] = pay

    lm = _LATE_AR.search(t)
    info["late_interest"] = f"{lm.group('n')}% " + ("شهرياً" if lm.group("p") == "شهريا" else "سنوياً") if lm else None

    info["convenience_notice"] = None
    for c in clauses or []:
        if c.clause_type.label == "termination":
            for s in split_sentences(_n(c.clause.text)):
                if "اخطار" in s or "اشعار" in s:
                    d = [x for x in iter_durations_ar(s) if x[1] == "day"]
                    if d:
                        info["convenience_notice"] = f"إخطار كتابي قبل {_unit_word(d[0][0], 'day')}"
                        break
        if info["convenience_notice"]:
            break

    info["auto_renewal"] = bool(_AUTO.search(t))
    info["monetary_amounts"] = sorted({re.sub(r"\s+", " ", x).strip() for x in _MONEY.findall(t)})

    cap = None
    for c in clauses or []:
        if c.clause_type.label == "limitation_of_liability":
            for s in split_sentences(c.clause.text):
                ns = _n(s)
                if re.search(r"لا (?:تزيد|تتجاوز|يزيد|يتجاوز|تجاوز|يجاوز)|حد اقصي|غير محدود|بحد اقصي", ns):
                    cap = f"{c.clause.label}: {s}"
                    break
        if cap:
            break
    info["liability_cap"] = cap
    return info


def overview_ar(key_info: dict[str, Any]) -> str:
    dt = key_info.get("document_type") or "اتفاق"
    parties = key_info.get("parties") or []
    if len(parties) == 2:
        s = f"هذا المستند ({dt}) مبرم بين {parties[0]['name']} ({parties[0]['role']}) و{parties[1]['name']} ({parties[1]['role']})"
    else:
        s = f"هذا المستند: {dt}"
    if key_info.get("effective_date"):
        s += f"، بتاريخ {key_info['effective_date']}"
    s += "."
    facts = []
    if key_info.get("term"):
        facts.append(f"المدة {key_info['term']}")
    if key_info.get("auto_renewal"):
        facts.append("يتجدد تلقائياً")
    if key_info.get("payment_terms"):
        facts.append(f"السداد {key_info['payment_terms']}")
    if key_info.get("governing_law"):
        facts.append(f"القانون الواجب التطبيق: {key_info['governing_law']}")
    if facts:
        s += " أهم الشروط: " + "؛ ".join(facts) + "."
    return s
