"""Clause-level comparison of two analysed documents.

1. Align clauses: similarity (hybrid TF-IDF) + bonuses for matching clause type /
   heading; greedy one-to-one matching above a threshold.
2. For each aligned pair: unchanged vs modified, word-level diff segments,
   changed values (money / % / durations), risk delta.
3. Unmatched clauses are reported as added / removed.
"""
from __future__ import annotations

import difflib
import re
from collections import Counter
from typing import Any

import numpy as np

from .lang import normalize_ar
from .models import AnalyzedClause, AnalyzedDocument
from .textutils import HybridVectorizer, extract_values

MATCH_THRESHOLD = 0.30


def _norm(t: str) -> str:
    t = re.sub(r"\s+", " ", t.strip().lower())
    return normalize_ar(t)  # no-op for Latin text; folds hamza/ya/ta-marbuta/diacritics for Arabic


def _rule_name_en(rule_id: str) -> str:
    try:
        from .risk_ar import RULE_INDEX
        return RULE_INDEX[rule_id].name_en or rule_id
    except Exception:
        return rule_id


def _rule_name(rule_id: str, lang: str) -> str:
    """Human-readable name for a rule id (falls back to the id)."""
    try:
        if lang == "ar":
            from .risk_ar import RULE_INDEX
            return RULE_INDEX[rule_id].name
        from .risk import RULES
        return next(r.name for r in RULES if r.id == rule_id)
    except Exception:
        return rule_id


def diff_segments(a: str, b: str) -> list[dict[str, str]]:
    ta, tb = a.split(), b.split()
    sm = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
    segs: list[dict[str, str]] = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            segs.append({"t": "equal", "text": " ".join(ta[i1:i2])})
        else:
            if i2 > i1:
                segs.append({"t": "del", "text": " ".join(ta[i1:i2])})
            if j2 > j1:
                segs.append({"t": "ins", "text": " ".join(tb[j1:j2])})
    return segs


def _align(a: list[AnalyzedClause], b: list[AnalyzedClause]) -> list[tuple[int, int, float]]:
    ta = [c.clause.full_text() for c in a]
    tb = [c.clause.full_text() for c in b]
    vec = HybridVectorizer(word_weight=0.6).fit(ta + tb)
    sim = vec.similarity(ta, tb)
    score = sim.copy()
    for i, ca in enumerate(a):
        for j, cb in enumerate(b):
            if ca.clause_type.label == cb.clause_type.label and ca.clause_type.label != "other":
                score[i, j] += 0.10
            if ca.clause.heading and _norm(ca.clause.heading) == _norm(cb.clause.heading):
                score[i, j] += 0.05
            if ca.clause.number and ca.clause.number == cb.clause.number:
                score[i, j] += 0.03
    pairs = sorted(((score[i, j], i, j) for i in range(len(a)) for j in range(len(b))), reverse=True)
    used_a, used_b, out = set(), set(), []
    for sc, i, j in pairs:
        if sc < MATCH_THRESHOLD:
            break
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        out.append((i, j, float(sim[i, j])))
    return sorted(out)


def _brief(c: AnalyzedClause) -> dict[str, Any]:
    return {
        "label": c.clause.label, "heading": c.clause.heading, "clause_type": c.clause_type.label,
        "text": c.clause.text, "risk_score": c.risk_score, "risk_level": c.risk_level,
        "findings": [f.rule_id for f in c.findings],
    }


def compare_documents(da: AnalyzedDocument, db: AnalyzedDocument) -> dict[str, Any]:
    if da.language != db.language:
        raise ValueError("Cannot compare documents in different languages (one is Arabic, the other English). "
                         "Compare two Arabic documents or two English documents.")
    lang = da.language
    ar = lang == "ar"
    a, b = da.clauses, db.clauses
    pairs = _align(a, b)
    matched_a = {i for i, _, _ in pairs}
    matched_b = {j for _, j, _ in pairs}
    changes: list[dict[str, Any]] = []

    for i, j, sim in pairs:
        ca, cb = a[i], b[j]
        if _norm(ca.clause.text) == _norm(cb.clause.text):
            status = "unchanged"
            segs, added, removed = [], [], []
        else:
            status = "modified"
            segs = diff_segments(ca.clause.text, cb.clause.text)
            va, vb = Counter(extract_values(ca.clause.text)), Counter(extract_values(cb.clause.text))
            removed, added = sorted((va - vb).elements()), sorted((vb - va).elements())
        ra, rb = {f.rule_id for f in ca.findings}, {f.rule_id for f in cb.findings}
        delta = round(cb.risk_score - ca.risk_score, 3)
        material = status == "modified" and (bool(added or removed) or ra != rb or abs(delta) >= 0.2
                                             or ca.clause_type.label != cb.clause_type.label)
        changes.append({
            "status": status, "similarity": round(sim, 3), "a": _brief(ca), "b": _brief(cb),
            "segments": segs, "values_removed": removed, "values_added": added,
            "risk_delta": delta, "new_risks": sorted(rb - ra), "resolved_risks": sorted(ra - rb),
            "material": material,
        })
    for i, ca in enumerate(a):
        if i not in matched_a:
            changes.append({"status": "removed", "a": _brief(ca), "b": None, "risk_delta": round(-ca.risk_score, 3),
                            "new_risks": [], "resolved_risks": [f.rule_id for f in ca.findings],
                            "material": True, "segments": [], "values_removed": [], "values_added": [], "similarity": 0.0})
    for j, cb in enumerate(b):
        if j not in matched_b:
            changes.append({"status": "added", "a": None, "b": _brief(cb), "risk_delta": cb.risk_score,
                            "new_risks": [f.rule_id for f in cb.findings], "resolved_risks": [],
                            "material": True, "segments": [], "values_removed": [], "values_added": [],
                            "similarity": 0.0})

    status_rank = {"added": 0, "removed": 0, "modified": 1, "unchanged": 2}

    def sort_key(c: dict[str, Any]):
        ref = c["b"] or c["a"]
        return (0 if c["material"] else 1, -abs(c["risk_delta"]), status_rank[c["status"]], ref["label"])

    changes.sort(key=sort_key)
    rule_names = {}
    for c in changes:
        for rid in list(c["new_risks"]) + list(c["resolved_risks"]):
            rule_names[rid] = {"name": _rule_name(rid, lang), "name_en": _rule_name(rid, "en") if not ar else _rule_name_en(rid)}
    counts = Counter(c["status"] for c in changes)
    delta_doc = round(db.risk.score - da.risk.score, 1)

    lv = {"Low": "منخفض", "Medium": "متوسط", "High": "مرتفع"}
    if ar:
        lines = [
            f"{counts.get('unchanged', 0)} بند دون تغيير، {counts.get('modified', 0)} معدّل، "
            f"{counts.get('added', 0)} مضاف، {counts.get('removed', 0)} محذوف.",
            f"تغيّرت درجة المخاطر الإجمالية من {da.risk.score:g} ({lv.get(da.risk.level, da.risk.level)}) إلى "
            f"{db.risk.score:g} ({lv.get(db.risk.level, db.risk.level)}) ({'+' if delta_doc >= 0 else ''}{delta_doc:g}).",
        ]
    else:
        lines = [
            f"{counts.get('unchanged', 0)} unchanged, {counts.get('modified', 0)} modified, "
            f"{counts.get('added', 0)} added, {counts.get('removed', 0)} removed clauses.",
            f"Overall risk moves from {da.risk.score:g} ({da.risk.level}) to {db.risk.score:g} ({db.risk.level}) "
            f"({'+' if delta_doc >= 0 else ''}{delta_doc:g}).",
        ]
    def excerpt(t: str, n: int = 80) -> str:
        return t if len(t) <= n else t[: n - 1].rstrip() + "…"

    notable = []
    for c in changes:
        if not c["material"]:
            continue
        ref = c["b"] or c["a"]
        what = ref["heading"] or ref["clause_type"]
        names = lambda ids: ", ".join(_rule_name(i, lang) for i in ids)  # noqa: E731
        if c["status"] == "added":
            if ar:
                notable.append(f"بند مضاف {ref['label']} ({what}): «{excerpt(ref['text'])}»"
                               + (f" - يضيف مخاطر: {names(c['new_risks'])}" if c["new_risks"] else ""))
            else:
                notable.append(f"Added {ref['label']} ({what}): \"{excerpt(ref['text'])}\""
                               + (f" - introduces: {names(c['new_risks'])}" if c["new_risks"] else ""))
        elif c["status"] == "removed":
            notable.append((f"بند محذوف {ref['label']} ({what}): «{excerpt(ref['text'])}»") if ar
                           else f"Removed {ref['label']} ({what}): \"{excerpt(ref['text'])}\"")
        else:
            bits = []
            if c["values_removed"] or c["values_added"]:
                bits.append(f"{', '.join(c['values_removed']) or '-'} → {', '.join(c['values_added']) or '-'}")
            if c["new_risks"]:
                bits.append(("مخاطر جديدة: " if ar else "new risk: ") + names(c["new_risks"]))
            if c["resolved_risks"]:
                bits.append(("مخاطر زالت: " if ar else "resolved: ") + names(c["resolved_risks"]))
            if ar:
                was = f" (كان {c['a']['label']})" if c["a"]["label"] != c["b"]["label"] else ""
                notable.append(f"{c['b']['label']}{was} {what}: " + ("؛ ".join(bits) or "تغيّر في الصياغة"))
            else:
                was = f" (was {c['a']['label']})" if c["a"]["label"] != c["b"]["label"] else ""
                notable.append(f"{c['b']['label']}{was} {what}: " + ("; ".join(bits) or "wording changed"))
    return {
        "doc_a": {"doc_id": da.doc_id, "name": da.name, "risk": {"score": da.risk.score, "level": da.risk.level}},
        "doc_b": {"doc_id": db.doc_id, "name": db.name, "risk": {"score": db.risk.score, "level": db.risk.level}},
        "language": lang, "rule_names": rule_names, "counts": dict(counts), "risk_delta": delta_doc,
        "summary": " ".join(lines), "notable_changes": notable[:20], "changes": changes,
        "key_info_diff": {
            k: {"a": da.key_info.get(k), "b": db.key_info.get(k)}
            for k in ("effective_date", "term", "governing_law", "payment_terms", "late_interest",
                      "convenience_notice", "auto_renewal", "liability_cap")
            if da.key_info.get(k) != db.key_info.get(k)
        },
    }
