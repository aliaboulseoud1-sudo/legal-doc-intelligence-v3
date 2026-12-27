"""Explainable risk detection.

Every finding carries the exact text span that triggered it, a plain-language
reason and a suggested mitigation. Rules are deliberately transparent so a
reviewer can see *why* something was flagged. Findings describe language that
is *commonly* unfavourable to the party bound by it; whether it is a problem
depends on which side you are on - this is decision support, not legal advice.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from .egypt_law import ref_label
from .lang import is_arabic, normalize_ar, normalize_ar_map
from .models import AnalyzedClause, Clause, ClauseType, DocumentRisk, RiskFinding
from .textutils import iter_durations, to_days

SEVERITY_WEIGHT = {"low": 0.2, "medium": 0.5, "high": 0.8}


def _c(pattern: str, flags: int = re.I) -> re.Pattern:
    return re.compile(pattern, flags)


@dataclass(frozen=True)
class Rule:
    id: str
    name: str
    severity: str
    pattern: re.Pattern
    explanation: str
    recommendation: str
    unless: re.Pattern | None = None  # mitigating language -> skip the finding
    requires: re.Pattern | None = None  # clause must also contain this
    predicate: Callable[[re.Match, str], bool] | None = None
    context: int = 80  # characters before the match searched for `unless`
    # Arabic rules: `name`/`explanation`/`recommendation` are Arabic, these are the English versions
    name_en: str = ""
    explanation_en: str = ""
    recommendation_en: str = ""
    legal_ref: str = ""  # key into egypt_law.REFS


# --------------------------------------------------------------------------- #
# Predicates
# --------------------------------------------------------------------------- #
def _pct_at_least(threshold: float) -> Callable[[re.Match, str], bool]:
    return lambda m, _t: float(m.group(1)) >= threshold


def _long_or_worldwide_noncompete(_m: re.Match, clause: str) -> bool:
    if re.search(r"\bworldwide\b|anywhere\s+in\s+the\s+world|\bglobal(?:ly)?\b", clause, re.I):
        return True
    return any(to_days(n, u) >= 730 for n, u in iter_durations(clause))


_NOTICE = _c(
    r"(?:at\s+least|not\s+less\s+than|no\s+later\s+than|at\s+minimum)\s+(?P<dur>[^.;]{0,40}?(?:days?|months?))"
)


def _long_renewal_notice(_m: re.Match, clause: str) -> bool:
    for m in _NOTICE.finditer(clause):
        if any(to_days(n, u) >= 60 for n, u in iter_durations(m.group("dur"))):
            return True
    return False


# --------------------------------------------------------------------------- #
# Rules
# --------------------------------------------------------------------------- #
RULES: list[Rule] = [
    Rule(
        "unlimited_liability", "Unlimited / uncapped liability", "high",
        _c(r"\b(?:unlimited|uncapped)\s+liabilit\w+|\bliabilit\w+\s+(?:under\s+this\s+agreement\s+)?is\s+unlimited"
           r"|\bliable\s+for\s+all\s+(?:direct\s+and\s+indirect\s+)?(?:damages|losses|claims)"),
        "A party's exposure is not capped, so a single claim could exceed the value of the contract.",
        "Negotiate a mutual cap (e.g. fees paid in the previous 12 months) with carve-outs only for fraud, gross negligence and wilful misconduct.",
    ),
    Rule(
        "uncapped_indemnity", "Indemnity without a liability cap", "high",
        _c(r"\bindemnif(?:y|ies|ication)\b"),
        "The indemnity has no stated monetary limit and covers broad categories of loss.",
        "Limit the indemnity to third-party claims, make it mutual, and subject it to the liability cap.",
        unless=_c(r"shall\s+not\s+exceed|limited\s+to|capped?\s+at|aggregate\s+liability|maximum\s+liability|not\s+to\s+exceed|subject\s+to\s+the\s+limitations", ),
        requires=_c(r"\b(?:any\s+and\s+all|all)\s+(?:claims|losses|damages|liabilities)"),
        context=400,
    ),
    Rule(
        "unilateral_termination", "One-sided right to terminate", "high",
        _c(r"\b(?:may|can|shall\s+have\s+the\s+right\s+to|is\s+(?:free|entitled)\s+to)\s+(?:terminate|cancel|walk\s+away|withdraw\s+from|end\s+(?:this|the)\s+(?:agreement|contract|deal))\b[^.]{0,140}?\b(?:at\s+any\s+time|whenever|for\s+convenience|(?:in|at)\s+its\s+(?:sole\s+)?discretion|without\s+cause|for\s+any\s+reason)"),
        "One party can exit freely while the other cannot, creating lock-in and uncertainty.",
        "Make termination for convenience mutual, or require a reasonable notice period and wind-down fees.",
        unless=_c(r"either\s+party|each\s+party|both\s+parties|any\s+party"),
        context=60,
    ),
    Rule(
        "no_cure_termination", "Termination without cure period", "medium",
        _c(r"\bterminate\w*\b[^.]{0,60}\b(?:immediately|with\s+immediate\s+effect)\b"),
        "Termination can take effect immediately with no opportunity to fix a breach.",
        "Add a cure period (typically 15-30 days) for curable breaches.",
        unless=_c(r"\bcure\b|\bremed(?:y|ied)\b"),
        context=400,
    ),
    Rule(
        "auto_renewal", "Automatic renewal", "medium",
        _c(r"\bautomatically\s+(?:renew|extend)\w*"),
        "The contract renews on its own and may lock the party in for another term if a notice deadline is missed.",
        "Diarise the non-renewal deadline or negotiate renewal by mutual written agreement.",
    ),
    Rule(
        "long_renewal_notice", "Long non-renewal notice window", "high",
        _c(r"\bautomatically\s+(?:renew|extend)\w*"),
        "Cancelling auto-renewal requires 60+ days' notice, which makes it easy to miss the window.",
        "Shorten the notice period to 30 days or less, or require the other side to send a renewal reminder.",
        predicate=_long_renewal_notice,
    ),
    Rule(
        "non_compete", "Non-compete / exclusivity restriction", "medium",
        _c(r"\b(?:shall|will|agrees?\s+to)\s+not\b[^.]{0,120}\bcompet\w+|\bnon-?compet\w+"),
        "Restricts the party's ability to do business with others.",
        "Confirm the scope is limited to legitimate interests and check enforceability in the governing jurisdiction.",
    ),
    Rule(
        "broad_non_compete", "Long or worldwide non-compete", "high",
        _c(r"\b(?:shall|will|agrees?\s+to)\s+not\b[^.]{0,120}\bcompet\w+|\bnon-?compet\w+"),
        "The restriction lasts two years or more and/or applies worldwide, which courts often view as overbroad.",
        "Narrow duration (6-12 months) and geography to where the business actually operates.",
        predicate=_long_or_worldwide_noncompete,
    ),
    Rule(
        "perpetual_irrevocable_license", "Perpetual, irrevocable licence", "medium",
        _c(r"\bperpetual(?:,|\s+and)?\s+irrevocable\b|\birrevocabl\w+(?:,|\s+and)?\s+perpetual\b"),
        "Rights are granted permanently with no way to withdraw them, even for misuse.",
        "Limit the licence to a defined purpose and term, with termination for breach.",
    ),
    Rule(
        "broad_ip_assignment", "Broad IP assignment", "medium",
        _c(r"\bassigns?\b[^.]{0,80}\ball\s+(?:right|rights|title|intellectual\s+property)"),
        "Transfers ownership of all rights rather than granting a licence.",
        "Carve out pre-existing/background IP and limit assignment to deliverables created for you.",
        unless=_c(r"pre-?existing|background\s+(?:ip|intellectual)|excluding"),
    ),
    Rule(
        "unilateral_modification", "Unilateral right to change terms", "high",
        _c(r"\b(?:reserves?\s+the\s+right\s+to|may|can)\s+(?:modify|amend|change|revise|update)\b[^.]{0,80}\b(?:at\s+any\s+time|sole\s+discretion|without\s+(?:prior\s+)?notice|without\s+(?:the\s+)?consent|by\s+posting)"),
        "One party can rewrite the deal (including fees) without the other's agreement.",
        "Require amendments to be in writing and signed by both parties; allow termination if changes are unacceptable.",
    ),
    Rule(
        "high_late_interest", "High late-payment interest", "high",
        _c(r"(\d+(?:\.\d+)?)\s*%\s*(?:per\s+month|monthly|a\s+month)"),
        "Monthly interest of 1.5% or more compounds to 18%+ per year and may exceed legal usury limits.",
        "Negotiate a lower rate (e.g. 1% per month) capped at the maximum rate allowed by law.",
        predicate=_pct_at_least(1.5),
    ),
    Rule(
        "high_annual_interest", "High annual interest rate", "medium",
        _c(r"(\d+(?:\.\d+)?)\s*%\s*(?:per\s+annum|per\s+year|annually)"),
        "Interest rate of 18% or more per year is high.",
        "Negotiate a lower rate capped at the maximum permitted by law.",
        predicate=_pct_at_least(18),
    ),
    Rule(
        "as_is_disclaimer", "'AS IS' warranty disclaimer", "medium",
        _c(r"\bAS[\s-]IS\b|\bdisclaims?\s+all\s+(?:other\s+)?warrant\w+|\bno\s+warrant(?:y|ies)\s+of\s+any\s+kind", 0),
        "All warranties are excluded, leaving little recourse if the service or product is defective.",
        "Seek at least a warranty of conformance to specifications and professional performance.",
    ),
    Rule(
        "jury_class_waiver", "Waiver of jury trial / class action", "medium",
        _c(r"\bwaive\w*\b[^.]{0,80}\b(?:jury|class\s+action|class\s+arbitration)"),
        "Gives up procedural rights that can matter in a dispute.",
        "Confirm you are comfortable waiving these rights; try to make the waiver mutual.",
    ),
    Rule(
        "mandatory_arbitration", "Mandatory binding arbitration", "low",
        _c(r"\bbinding\s+arbitration\b|\b(?:resolved|settled)\s+by\s+(?:final\s+and\s+)?(?:binding\s+)?arbitration"),
        "Disputes cannot go to court; arbitration can be costly and limits appeal rights.",
        "Check the seat, rules and cost allocation; consider mediation first.",
    ),
    Rule(
        "one_sided_assignment", "Assignment without consent", "medium",
        _c(r"\b\w+\s+may\s+assign\b[^.]{0,80}\bwithout\s+(?:the\s+)?(?:prior\s+)?(?:written\s+)?consent"),
        "A party can transfer the contract to a third party you have not vetted.",
        "Require consent for assignment, or at least notice and a right to terminate.",
        unless=_c(r"either\s+party|each\s+party|both\s+parties"),
    ),
    Rule(
        "perpetual_confidentiality", "Indefinite confidentiality obligation", "medium",
        _c(r"\b(?:in\s+perpetuity|perpetual(?:ly)?|indefinite(?:ly)?)\b"),
        "Confidentiality duties never expire, which is burdensome for non-trade-secret information.",
        "Limit to a fixed period (2-5 years), with trade secrets protected for as long as they remain secret.",
        requires=_c(r"confiden|obligations\s+shall\s+continue|these\s+obligations"),
        context=200,
    ),
    Rule(
        "penalty_clause", "Penalty / liquidated damages", "medium",
        _c(r"\bpenalt(?:y|ies)\b|\bliquidated\s+damages\b"),
        "Pre-set damages may be disproportionate to actual loss (penalties can be unenforceable in some jurisdictions).",
        "Ensure the amount is a genuine pre-estimate of loss and is capped.",
    ),
    Rule(
        "non_refundable", "Non-refundable fees", "medium",
        _c(r"\bnon[-\s]?refundable\b"),
        "Fees are paid even if the services are not delivered or the contract ends early.",
        "Allow refunds for undelivered services or termination for the provider's breach.",
    ),
    Rule(
        "remaining_term_fees", "Fees for remainder of term on termination", "medium",
        _c(r"\bpay\s+all\s+fees\s+for\s+the\s+remainder\s+of\s+the\s+(?:then-current\s+)?term"),
        "Early exit triggers payment for the whole remaining term.",
        "Limit to fees for services already performed plus a reasonable wind-down amount.",
    ),
    Rule(
        "sole_discretion", "Decision at sole discretion", "low",
        _c(r"\bsole\s+(?:and\s+absolute\s+)?discretion\b"),
        "A party can decide unilaterally without having to act reasonably.",
        "Replace with 'reasonable discretion' or require reasons/notice.",
    ),
]


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
def _overlaps(a: RiskFinding, b: RiskFinding) -> bool:
    return a.start < b.end and b.start < a.end


def _run_rules(rules: list[Rule], text: str, original: str, idx: list[int] | None) -> list[RiskFinding]:
    """Run rules on `text`. For Arabic, `text` is normalised and `idx` maps its characters back to
    `original` so spans/evidence refer to the text as written."""
    findings: list[RiskFinding] = []
    for rule in rules:
        if rule.requires and not rule.requires.search(text):
            continue
        m = rule.pattern.search(text)
        if not m:
            continue
        if rule.predicate and not rule.predicate(m, text):
            continue
        if rule.unless:
            window = text[max(0, m.start() - rule.context): m.end() + (rule.context if rule.context > 100 else 0)]
            if rule.unless.search(window):
                continue
        if idx is None:
            start, end, evidence = m.start(), m.end(), m.group(0).strip()
        else:
            if m.end() <= m.start():
                continue
            start, end = idx[m.start()], idx[m.end() - 1] + 1
            evidence = original[start:end].strip()
        findings.append(
            RiskFinding(
                rule_id=rule.id, name=rule.name, severity=rule.severity,
                weight=SEVERITY_WEIGHT[rule.severity], evidence=evidence,
                start=start, end=end,
                explanation=rule.explanation, recommendation=rule.recommendation,
                name_en=rule.name_en, explanation_en=rule.explanation_en,
                recommendation_en=rule.recommendation_en,
                legal_reference=ref_label(rule.legal_ref) if rule.legal_ref else "",
            )
        )
    return findings


GENERIC_RULE_IDS = {"sole_discretion", "ar_sole_discretion"}


def _dedupe(findings: list[RiskFinding]) -> list[RiskFinding]:
    # de-duplicate overlapping spans: keep the most severe
    findings.sort(key=lambda f: (-f.weight, f.start))
    kept: list[RiskFinding] = []
    for f in findings:
        if any(_overlaps(k, f) for k in kept):
            continue
        kept.append(f)
    # the generic 'sole discretion' flag is redundant next to a more specific finding
    if any(f.rule_id not in GENERIC_RULE_IDS for f in kept):
        kept = [f for f in kept if f.rule_id not in GENERIC_RULE_IDS]
    kept.sort(key=lambda f: f.start)
    return kept


def detect_risks(clause: Clause, clause_type: str | None = None, lang: str | None = None) -> list[RiskFinding]:
    lang = lang or ("ar" if is_arabic(clause.text) else "en")
    if lang == "ar":
        from .risk_ar import AR_RULES

        norm, idx = normalize_ar_map(clause.text)
        return _dedupe(_run_rules(AR_RULES, norm, clause.text, idx))
    return _dedupe(_run_rules(RULES, clause.text, clause.text, None))


def clause_risk_score(findings: list[RiskFinding]) -> float:
    """Noisy-OR of finding weights: 1 - prod(1 - w)."""
    p = 1.0
    for f in findings:
        p *= 1.0 - f.weight
    return round(1.0 - p, 3)


def level_from_score(score: float) -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "medium"
    if score > 0:
        return "low"
    return "none"


# --------------------------------------------------------------------------- #
# Document-level
# --------------------------------------------------------------------------- #
EXPECTED_CLAUSES = {
    "termination": (_c(r"\bterminat\w+"), "No termination clause found", "medium"),
    "limitation_of_liability": (_c(r"\bnot\s+(?:be\s+)?liable\b|\blimitation\s+of\s+liability\b|\bliability\b[^.]{0,60}\bshall\s+not\s+exceed|\bin\s+no\s+event\b"), "No limitation of liability found", "medium"),
    "governing_law": (_c(r"\bgoverned\s+by\b|\bgoverning\s+law\b|\blaws?\s+of\s+the\s+(?:state|republic|province|kingdom|federal)"), "No governing law specified", "medium"),
    "confidentiality": (_c(r"\bconfidential\w*|\bnon-?disclosure\b"), "No confidentiality clause found", "low"),
    "dispute_resolution": (_c(r"\barbitrat\w+|\bjurisdiction\b|\bmediation\b|\bcourts?\s+(?:of|located)\b|\bdisputes?\b"), "No dispute resolution mechanism found", "low"),
}
MISSING_PENALTY = {"medium": 6, "low": 3}


def score_document(clauses: list[AnalyzedClause], full_text: str, lang: str | None = None) -> DocumentRisk:
    lang = lang or ("ar" if is_arabic(full_text) else "en")
    scores = sorted((c.risk_score for c in clauses), reverse=True)
    top = scores[0] if scores else 0.0
    top3 = sum(scores[:3]) / 3 if scores else 0.0
    missing = []
    penalty = 0
    if lang == "ar":
        from .risk_ar import AR_EXPECTED

        norm = normalize_ar(full_text)
        for key, (pat, msg_ar, msg_en, sev) in AR_EXPECTED.items():
            if not pat.search(norm):
                missing.append({"clause_type": key, "message": msg_ar, "message_en": msg_en, "severity": sev})
                penalty += MISSING_PENALTY[sev]
    else:
        for key, (pat, msg, sev) in EXPECTED_CLAUSES.items():
            if not pat.search(full_text):
                missing.append({"clause_type": key, "message": msg, "message_en": msg, "severity": sev})
                penalty += MISSING_PENALTY[sev]
    score = min(100.0, round(100 * (0.6 * top + 0.4 * top3) + min(penalty, 15), 1))
    level = "High" if score >= 65 else "Medium" if score >= 35 else "Low"
    counts = {"high": 0, "medium": 0, "low": 0}
    for c in clauses:
        for f in c.findings:
            counts[f.severity] += 1
    return DocumentRisk(score=score, level=level, missing_clauses=missing, counts=counts)
