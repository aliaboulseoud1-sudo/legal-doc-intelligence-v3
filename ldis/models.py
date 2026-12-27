"""Plain dataclasses shared across the pipeline (all JSON-serialisable via asdict)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Document:
    doc_id: str
    name: str
    text: str
    language: str = "en"  # "en" | "ar"
    warnings: list[str] = field(default_factory=list)


@dataclass
class Clause:
    clause_id: str
    number: str  # e.g. "3.2" or "" if unnumbered
    heading: str
    text: str
    index: int

    @property
    def label(self) -> str:
        return self.number or f"¶{self.index + 1}"

    def full_text(self) -> str:
        return f"{self.heading}. {self.text}" if self.heading else self.text


@dataclass
class ClauseType:
    label: str
    confidence: float
    # (term, contribution) pairs that pushed the model towards `label`
    top_terms: list[tuple[str, float]] = field(default_factory=list)
    source: str = "tfidf-logreg"


@dataclass
class RiskFinding:
    rule_id: str
    name: str
    severity: str  # low | medium | high
    weight: float
    evidence: str  # exact text span that triggered the rule
    start: int  # offsets into Clause.text
    end: int
    explanation: str
    recommendation: str
    # English counterparts / legal basis (filled for Arabic-language rules)
    name_en: str = ""
    explanation_en: str = ""
    recommendation_en: str = ""
    legal_reference: str = ""


@dataclass
class AnalyzedClause:
    clause: Clause
    clause_type: ClauseType
    risk_score: float  # 0..1
    risk_level: str  # none | low | medium | high
    findings: list[RiskFinding]
    summary: str


@dataclass
class DocumentRisk:
    score: float  # 0..100
    level: str  # Low | Medium | High
    missing_clauses: list[dict[str, Any]]
    counts: dict[str, int]


@dataclass
class AnalyzedDocument:
    doc_id: str
    name: str
    n_chars: int
    clauses: list[AnalyzedClause]
    summary: dict[str, Any]
    key_info: dict[str, Any]
    risk: DocumentRisk
    backend: dict[str, str]
    language: str = "en"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for ac, raw in zip(d["clauses"], self.clauses):  # asdict drops properties: expose the display label
            ac["clause"]["label"] = raw.clause.label
        return d
