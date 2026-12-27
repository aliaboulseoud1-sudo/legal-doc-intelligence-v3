"""Question answering over a contract with clause-level citations.

Pipeline:  question -> hybrid retrieval (TF-IDF word+char, optionally fused with
dense embeddings; synonym expansion at reduced weight) -> clause-type routing ->
either
  * extractive answer (best sentences from the top clauses), or
  * grounded generative answer (LLM sees ONLY the retrieved clauses).
Every answer returns its supporting clauses so it can be verified, and the
engine says "not found" rather than guessing when nothing relevant exists.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from . import qa_ar
from .models import AnalyzedClause
from .lang import normalize_ar
from .textutils import HybridVectorizer, split_sentences

SYNONYMS = {
    "cancel": "terminate termination", "end": "terminate termination expire", "quit": "terminate termination",
    "exit": "terminate termination", "leave": "terminate termination", "pay": "payment fees invoice",
    "paid": "payment fees invoice", "cost": "fees price payment", "price": "fees payment", "fee": "fees payment",
    "charge": "fees payment", "sue": "dispute litigation court arbitration", "court": "jurisdiction dispute",
    "law": "governing governed laws", "secret": "confidential confidentiality", "liable": "liability damages",
    "responsible": "liability indemnify", "refund": "non-refundable refund", "renew": "renewal automatically",
    "compete": "non-compete competing competition", "own": "ownership intellectual property license",
    "owner": "ownership intellectual property", "late": "interest overdue", "transfer": "assign assignment",
    "breach": "material breach cure terminate", "cap": "limit liability exceed", "limit": "limitation liability exceed",
    "warranty": "warrants warranties", "change": "modify amend modification", "increase": "modify fees amend",
    "alter": "modify amend modification", "update": "modify amend modification",
}
EXPANSION_WEIGHT = 0.4

# question keywords -> clause type
TYPE_HINTS = [
    (r"terminat|cancel|exit|end the (?:contract|agreement)", "termination"),
    (r"renew", "renewal"),
    (r"confiden|secret|disclos", "confidentiality"),
    (r"indemn", "indemnification"),
    (r"liab|damages|\bcap\b", "limitation_of_liability"),
    (r"governing|which law|what law|jurisdiction", "governing_law"),
    (r"\bpay|\bfee|invoice|price|cost|interest|refund", "payment"),
    (r"ownership|intellectual|licen[sc]e|\bip\b|\bown", "intellectual_property"),
    (r"compet|exclusiv|solicit", "non_compete"),
    (r"warrant", "warranty"),
    (r"force majeure|act of god|natural disaster|pandemic|earthquake|flood|\bwar\b|strike", "force_majeure"),
    (r"dispute|arbitrat|court|\bsue|litigat", "dispute_resolution"),
    (r"assign|transfer|subcontract", "assignment"),
]

NOT_FOUND = "I could not find a provision in this document that answers that question."

# A clause type counts as present if the classifier labelled a clause with it OR the
# clause text matches the (deliberately strict) presence pattern.
PRESENCE = {
    "termination": r"terminat", "renewal": r"renew", "confidentiality": r"confiden|non-?disclosure",
    "indemnification": r"indemn", "limitation_of_liability": r"liabilit|not\s+be\s+liable",
    "governing_law": r"governed\s+by|governing\s+law", "payment": r"\bpay|\bfees?\b|invoice",
    "intellectual_property": r"intellectual\s+property|licen[sc]e|ownership", "non_compete": r"\bcompet|non-?solicit",
    "warranty": r"warrant", "force_majeure": r"force\s+majeure|beyond\s+(?:its|their)\s+reasonable\s+control",
    "dispute_resolution": r"arbitrat|jurisdiction|mediation|dispute", "assignment": r"\bassign|subcontract",
}
TYPE_NAMES = {k: k.replace("_", " ") for k in PRESENCE}
_STOP = {
    "what", "which", "that", "this", "with", "does", "have", "from", "about", "there", "would", "could",
    "should", "contract", "agreement", "document", "clause", "provision", "party", "parties", "when", "where",
    "will", "shall", "into", "they", "them", "their", "your", "mine", "tell", "show", "give", "need", "want",
}


def _with_the(jurisdiction: str) -> str:
    return ("the " + jurisdiction) if re.match(r"(State|Commonwealth|Province|Republic|Federal|Kingdom)\b", jurisdiction) else jurisdiction


@dataclass
class Hit:
    clause_id: str
    label: str
    heading: str
    clause_type: str
    score: float
    text: str


@dataclass
class Answer:
    question: str
    answer: str
    confidence: float
    mode: str
    supporting: list[Hit] = field(default_factory=list)
    note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def expansion_terms(q: str) -> str:
    extra = []
    for w in re.findall(r"[a-z]+", q.lower()):
        if w in SYNONYMS:
            extra.append(SYNONYMS[w])
        else:  # prefix match for longer keys only: "renewal" -> "renew"
            extra += [v for k, v in SYNONYMS.items() if len(k) >= 5 and w.startswith(k)]
    return " ".join(extra)


def hint_types(question: str) -> list[str]:
    """Clause types a question is about. 'Cancel the renewal' is about renewal, not termination."""
    types = [t for pat, t in TYPE_HINTS if re.search(pat, question, re.I)]
    if "renewal" in types and "termination" in types and not re.search(r"terminat", question, re.I):
        types.remove("termination")
    # Questions about *changing* terms are answered by amendment/modification language, which the
    # topic words (fees, law ...) would otherwise route away from; let lexical retrieval decide.
    if re.search(r"\b(?:change|modify|amend|alter|revise|update|increase)\b", question, re.I):
        return []
    return types


class QAEngine:
    def __init__(self, clauses: list[AnalyzedClause], key_info: dict[str, Any] | None = None,
                 embedder=None, llm=None, max_prompt_chars: int = 6000, lang: str = "en"):
        self.lang = lang
        self.clauses = clauses
        self.key_info = key_info or {}
        self.embedder = embedder
        self.llm = llm
        self.texts = [c.clause.full_text() for c in clauses]
        self.vec = HybridVectorizer(word_weight=0.6).fit(self.texts)
        self.mat = self.vec.transform(self.texts)
        self.dense = embedder.encode(self.texts) if embedder is not None else None
        self.max_prompt_chars = max_prompt_chars

    # ------------------------------------------------- language dispatch
    def _expand(self, q: str) -> str:
        return qa_ar.expansion_terms(q) if self.lang == "ar" else expansion_terms(q)

    def _hints(self, q: str) -> list[str]:
        return qa_ar.hint_types(q) if self.lang == "ar" else hint_types(q)

    @property
    def _not_found(self) -> str:
        return qa_ar.NOT_FOUND if self.lang == "ar" else NOT_FOUND

    @property
    def _exp_weight(self) -> float:
        return qa_ar.EXPANSION_WEIGHT if self.lang == "ar" else EXPANSION_WEIGHT

    # ----------------------------------------------------------- retrieval
    def _cos(self, text: str, against) -> np.ndarray:
        return (self.vec.transform([text]) @ against.T).toarray()[0]

    def _scores(self, question: str, hinted: set[str]) -> np.ndarray:
        lex = self._cos(question, self.mat)
        extra = self._expand(question)
        if extra:
            lex = lex + self._exp_weight * self._cos(extra, self.mat)
        score = lex
        if self.dense is not None:
            dense = np.clip(self.dense @ self.embedder.encode([question])[0], 0, 1)
            score = 0.5 * lex + 0.5 * dense
        score = score.copy()
        for i, c in enumerate(self.clauses):
            if c.clause_type.label in hinted:
                score[i] += 0.12
        return score

    def _hit(self, i: int, score: float) -> Hit:
        c = self.clauses[i]
        return Hit(c.clause.clause_id, c.clause.label, c.clause.heading, c.clause_type.label,
                   round(float(score), 4), c.clause.text)

    def search(self, question: str, k: int = 3) -> list[Hit]:
        hinted = set(self._hints(question))
        score = self._scores(question, hinted)
        hits = [self._hit(i, score[i]) for i in np.argsort(-score)[:k] if score[i] > 0]
        # Type routing: if the question is about a clause type, prefer clauses of that type
        # unless they are far less relevant than the overall best match.
        if hinted and hits:
            typed = [i for i in np.argsort(-score) if self.clauses[i].clause_type.label in hinted][:k]
            if typed and score[typed[0]] >= 0.75 * score[np.argmax(score)]:
                hits = [self._hit(i, score[i]) for i in typed]
        return hits

    # ------------------------------------------------------------- answers
    def _extractive(self, question: str, hits: list[Hit]) -> tuple[str, float]:
        qv = self.vec.transform([question])
        extra = self._expand(question)
        ev = self.vec.transform([extra]) if extra else None
        ar = self.lang == "ar"
        wants_number = qa_ar.wants_number(question) if ar else bool(re.search(r"how (?:long|many|much)|days|period|notice|amount|fee|cost|price|percent|rate", question, re.I))
        wants_money = bool(re.search(r"how much|fee|cost|price|amount|pay", question, re.I)) or (ar and qa_ar.wants_number(question))
        cands: list[tuple[float, str, Hit]] = []
        for h in hits[:1]:  # clause ranking already did the retrieval; answer from the best clause
            for s in split_sentences(h.text):
                sv = self.vec.transform([s])
                sc = float((qv @ sv.T).toarray()[0, 0]) + 0.8 * h.score
                if ev is not None:
                    sc += self._exp_weight * float((ev @ sv.T).toarray()[0, 0])
                if wants_number and re.search(r"\d|\b(?:one|two|three|thirty|sixty|ninety)\b", s, re.I):
                    sc += 0.05
                if wants_money and ("$" in s or "جنيه" in s):
                    sc += 0.05
                cands.append((sc, s, h))
        if not cands:
            return self._not_found, 0.0
        cands.sort(key=lambda t: -t[0])
        best = cands[0]
        chosen = [best]
        for c in cands[1:]:
            if len(chosen) >= 2:
                break
            if c[2].clause_id == best[2].clause_id and c[0] >= 0.6 * best[0]:
                chosen.append(c)
        order = split_sentences(best[2].text)
        chosen.sort(key=lambda t: order.index(t[1]) if t[1] in order else 0)
        text = " ".join(c[1] for c in chosen)
        label = qa_ar.per_clause(best[2].label, text) if ar else f"Per clause {best[2].label}: {text}"
        return label, round(float(min(1.0, best[0] / 0.7)), 2)

    def _fact_answer(self, question: str) -> tuple[str, str] | None:
        ki = self.key_info
        if self.lang == "ar":
            return qa_ar.fact_answer(question, ki)
        q = question.lower()
        if re.search(r"governing law|which law|what law|governed by", q) and ki.get("governing_law"):
            return f"The agreement is governed by the law of {_with_the(ki['governing_law'])}.", "governing_law"
        if re.search(r"\bparties\b|who (?:is|are) .*(?:agreement|contract)|between whom", q) and ki.get("parties"):
            ps = "; ".join(f"{p['name']} ({p['role']})" for p in ki["parties"])
            return f"The parties are {ps}.", "parties"
        if re.search(r"effective date|start date|when (?:does|did) .* (?:start|begin)", q) and ki.get("effective_date"):
            return f"The effective date is {ki['effective_date']}.", "effective_date"
        if (re.search(r"how long .*\b(?:term|last|lasts)\b|\binitial term\b|\bcontract term\b|\blength of (?:the )?(?:contract|agreement|term)\b", q)
                and not re.search(r"notice|terminat|renew|cure|survive", q) and ki.get("term")):
            return f"The initial term is {ki['term']}.", "term"
        return None

    def ask(self, question: str, k: int = 3, mode: str = "auto") -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question is empty")

        # Existence questions: "is there a non-compete?" when the document has none.
        hinted = self._hints(question)
        presence = qa_ar.PRESENCE if self.lang == "ar" else PRESENCE
        for t in hinted:
            present = any(c.clause_type.label == t or re.search(presence[t], normalize_ar(c.clause.text) if self.lang == "ar" else c.clause.text, re.I)
                          for c in self.clauses)
            if not present and self.lang == "ar":
                return Answer(question, qa_ar.absent(t), 0.6, "extractive", [], qa_ar.ABSENT_NOTE)
            if not present:
                return Answer(question, f"This document does not appear to contain a {TYPE_NAMES[t]} provision.", 0.6,
                              "extractive", [], "Absence is inferred from clause classification and keyword search; check the full text to be sure.")

        hits = self.search(question, k=k)
        if not hits:
            return Answer(question, self._not_found, 0.0, "extractive", [])

        # Off-topic guard: the question's content words must appear in the retrieved text.
        if self.lang == "ar":
            qwords = qa_ar.content_words(question + " " + self._expand(question))
            hit_words = {w for h in hits for w in qa_ar.content_words(h.heading + " " + h.text)}
            if qwords and not (qwords & hit_words):
                return Answer(question, self._not_found, 0.0, "extractive", hits)
        qwords = {w[:5] for w in re.findall(r"[a-z]{4,}", (question + " " + expansion_terms(question)).lower()) if w not in _STOP}
        hit_words = {w[:5] for h in hits for w in re.findall(r"[a-z]{4,}", (h.heading + " " + h.text).lower())}
        if self.lang != "ar" and qwords and not (qwords & hit_words):
            return Answer(question, NOT_FOUND, 0.0, "extractive", hits)

        note = None
        if mode == "generative" and self.llm is None:
            note = "Generative mode requested but no LLM is configured (install `anthropic` and set ANTHROPIC_API_KEY); used extractive mode."
        if self.llm is not None and mode in {"auto", "generative"}:
            try:
                from .backends import GROUNDED_QA_SYSTEM

                ctx, used = [], 0
                for h in hits:
                    block = f"[{h.label}] {h.heading}: {h.text}"
                    if used + len(block) > self.max_prompt_chars:
                        break
                    ctx.append(block)
                    used += len(block)
                ans = self.llm.complete(GROUNDED_QA_SYSTEM, "Clauses:\n" + "\n\n".join(ctx) + f"\n\nQuestion: {question}", max_tokens=500)
                conf = 0.0 if ans.lower().startswith("not found") or ans.startswith("غير موجود") else round(min(1.0, hits[0].score / 0.5), 2)
                return Answer(question, ans, conf, "generative", hits)
            except Exception as exc:  # network / auth / quota -> degrade gracefully
                note = f"LLM call failed ({type(exc).__name__}); used extractive mode."

        fact = self._fact_answer(question)
        text, conf = self._extractive(question, hits)
        if fact:
            text = (f"{fact[0]}  ({'النص الداعم' if self.lang == 'ar' else 'supporting text'}: {text})") if conf >= 0.3 else fact[0]
            conf = max(conf, 0.9)
        elif conf < 0.35:
            if hinted and hits[0].clause_type in hinted:  # routed by clause type: trust the routing
                conf = 0.5
            else:
                return Answer(question, self._not_found, conf, "extractive", hits, note)
        return Answer(question, text, conf, "extractive", hits, note)
