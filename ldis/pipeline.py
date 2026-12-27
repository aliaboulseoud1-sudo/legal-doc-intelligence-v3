"""Orchestration: ingestion -> segmentation -> classification -> risk -> summary,
plus Q&A, comparison and a small persistent document registry."""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any

from . import backends
from .clause_classifier import ClauseClassifier, apply_heading_prior
from .compare import compare_documents
from .config import Settings, get_settings
from .ingestion import load_bytes, load_text
from .models import AnalyzedClause, AnalyzedDocument, ClauseType, Document
from .qa import Answer, QAEngine
from .risk import clause_risk_score, detect_risks, level_from_score, score_document
from .segmentation import segment
from .summarizer import best_sentence, build_summary, extract_key_info

log = logging.getLogger("ldis")


class LegalAnalyzer:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        caps = backends.capabilities()
        mode = self.settings.backend
        if mode not in {"classical", "transformer", "auto"}:
            raise ValueError("LDIS_BACKEND must be classical, transformer or auto")

        self.classical = ClauseClassifier.load_or_train("en")
        self.classical_ar = ClauseClassifier.load_or_train("ar")
        self.tf_classifier = None
        self.tf_classifier_ar = None
        self.abstractive_ar = None
        self.embedder = None
        self.abstractive = None
        self.llm = None
        self.notes: list[str] = []
        self.embedder_ar = None

        if mode in {"transformer", "auto"}:
            self._init_transformers(caps, strict=(mode == "transformer"))

        if backends.LLMClient.available() and mode != "classical":
            try:
                self.llm = backends.LLMClient(self.settings.llm_model)
            except Exception as exc:
                self.notes.append(f"LLM disabled: {exc}")

        self._qa_cache: dict[str, QAEngine] = {}

    # ------------------------------------------------------------------
    def _init_transformers(self, caps: dict[str, bool], strict: bool) -> None:
        def fail(msg: str) -> None:
            if strict:
                raise RuntimeError(msg)
            self.notes.append(msg)

        if not caps["transformers"]:
            fail("transformers/torch not installed - using classical components")
        else:
            if self.settings.classifier_model:
                try:
                    self.tf_classifier = backends.TransformerClauseClassifier(self.settings.classifier_model)
                except Exception as exc:
                    fail(f"Transformer classifier unavailable: {exc}")
            if self.settings.classifier_model_ar:
                try:
                    self.tf_classifier_ar = backends.TransformerClauseClassifier(self.settings.classifier_model_ar)
                except Exception as exc:
                    self.notes.append(f"Arabic Transformer classifier unavailable (using TF-IDF): {exc}")
            try:
                self.abstractive = backends.AbstractiveSummarizer(self.settings.summarizer_model)
            except Exception as exc:
                fail(f"Abstractive summariser unavailable: {exc}")
        if caps["sentence_transformers"]:
            try:
                self.embedder_ar = backends.EmbeddingBackend(self.settings.embed_model_multilingual)
            except Exception as exc:
                self.notes.append(f"Multilingual embedding model unavailable (Arabic uses TF-IDF retrieval): {exc}")
            try:
                self.embedder = backends.EmbeddingBackend(self.settings.embed_model)
            except Exception as exc:
                fail(f"Embedding model unavailable: {exc}")
        else:
            fail("sentence-transformers not installed - using TF-IDF retrieval")

    def _abstractive_for(self, lang: str):
        if lang != "ar":
            return self.abstractive
        if self.abstractive is None:  # transformer mode off or unavailable
            return None
        if self.abstractive_ar is None:
            try:
                self.abstractive_ar = backends.AbstractiveSummarizer(self.settings.summarizer_model_ar)
            except Exception as exc:
                self.notes.append(f"Arabic abstractive summariser unavailable: {exc}")
                self.abstractive_ar = False
        return self.abstractive_ar or None

    def describe_backend(self) -> dict[str, str]:
        return {
            "classifier": "transformer:" + self.settings.classifier_model if self.tf_classifier else "tfidf-logreg (+heading prior)",
            "classifier_ar": "transformer:" + self.settings.classifier_model_ar if self.tf_classifier_ar else "tfidf-logreg-ar (+heading prior)",
            "retrieval": "hybrid tf-idf + dense embeddings" if self.embedder else "hybrid tf-idf (word+char)",
            "summarizer": "abstractive:" + self.settings.summarizer_model if self.abstractive else "extractive (TextRank)",
            "qa": "grounded LLM (" + self.settings.llm_model + ")" if self.llm else "extractive with citations",
        }

    # ------------------------------------------------------------------
    def _classify(self, clauses, lang: str = "en") -> list[ClauseType]:
        texts = [c.full_text() for c in clauses]
        # The optional fine-tuned Transformer is English (Legal-BERT); Arabic uses its own classifier
        # (TF-IDF by default, or AraBERT when settings.classifier_model_ar is configured and installed).
        model = self.classical_ar if lang == "ar" else (self.tf_classifier or self.classical)
        if lang == "ar" and self.tf_classifier_ar:
            model = self.tf_classifier_ar
        base = model.predict(texts)
        return [apply_heading_prior(c.heading, p, lang) for c, p in zip(clauses, base)]

    def analyze(self, doc: Document) -> AnalyzedDocument:
        clauses = segment(doc.text)
        if not clauses:
            raise ValueError("No analysable text found in the document.")
        lang = doc.language
        types = self._classify(clauses, lang)
        analyzed: list[AnalyzedClause] = []
        for c, t in zip(clauses, types):
            findings = detect_risks(c, t.label, lang)
            score = clause_risk_score(findings)
            analyzed.append(AnalyzedClause(
                clause=c, clause_type=t, risk_score=score, risk_level=level_from_score(score),
                findings=findings, summary=best_sentence(c.text),
            ))
        key_info = extract_key_info(doc.text, analyzed, lang)
        summary = build_summary(doc.text, analyzed, key_info, lang=lang)
        abstractive = self._abstractive_for(lang)
        if abstractive:
            try:
                summary["abstractive"] = abstractive.summarize(" ".join(a.clause.text for a in analyzed))
                summary["method"] += " + abstractive (" + (self.settings.summarizer_model_ar if lang == "ar" else self.settings.summarizer_model) + ")"
            except Exception as exc:
                summary["abstractive_error"] = str(exc)
        return AnalyzedDocument(
            doc_id=doc.doc_id, name=doc.name, n_chars=len(doc.text), clauses=analyzed, language=lang, warnings=list(doc.warnings),
            summary=summary, key_info=key_info, risk=score_document(analyzed, doc.text, lang),
            backend=self.describe_backend(),
        )

    def generative_summary(self, analyzed: AnalyzedDocument, max_chars: int = 24000) -> str:
        if not self.llm:
            raise RuntimeError("No LLM configured: install `anthropic` and set ANTHROPIC_API_KEY")
        body = "\n\n".join(f"[{c.clause.label}] {c.clause.heading}: {c.clause.text}" for c in analyzed.clauses)[:max_chars]
        risks = "\n".join(f"- [{c.clause.label}] {f.name_en or f.name}: {f.evidence}" for c in analyzed.clauses for f in c.findings)
        if analyzed.language == "ar":
            body += "\n\n(The contract is in Arabic under Egyptian law. Write the summary in Arabic.)"
        return self.llm.complete(backends.SUMMARY_SYSTEM, f"Clauses:\n{body}\n\nAutomated risk flags:\n{risks or 'none'}", max_tokens=900)

    # ------------------------------------------------------------------
    def ask(self, analyzed: AnalyzedDocument, question: str, k: int = 3, mode: str = "auto") -> Answer:
        eng = self._qa_cache.get(analyzed.doc_id)
        if eng is None:
            eng = QAEngine(analyzed.clauses, analyzed.key_info, embedder=self.embedder if analyzed.language == "en" else self.embedder_ar,
                           llm=self.llm, lang=analyzed.language)
            self._qa_cache[analyzed.doc_id] = eng
        return eng.ask(question, k=k, mode=mode)

    def compare(self, a: AnalyzedDocument, b: AnalyzedDocument) -> dict[str, Any]:
        return compare_documents(a, b)


# --------------------------------------------------------------------------- #
# Registry (raw documents persisted as JSON; analyses recomputed lazily)
# --------------------------------------------------------------------------- #
class DocumentRegistry:
    def __init__(self, analyzer: LegalAnalyzer, store_dir: Path | None = None):
        self.analyzer = analyzer
        self.store_dir = Path(store_dir) if store_dir else None
        self._docs: dict[str, Document] = {}
        self._analysis: dict[str, AnalyzedDocument] = {}
        self._lock = threading.RLock()
        if self.store_dir:
            self.store_dir.mkdir(parents=True, exist_ok=True)
            for p in sorted(self.store_dir.glob("*.json")):
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    self._docs[d["doc_id"]] = Document(d["doc_id"], d["name"], d["text"], language=d.get("language", "en"), warnings=d.get("warnings", []))
                except Exception:
                    log.warning("Skipping unreadable store file %s", p)

    def _persist(self, doc: Document) -> None:
        if self.store_dir:
            (self.store_dir / f"{doc.doc_id}.json").write_text(
                json.dumps({"doc_id": doc.doc_id, "name": doc.name, "text": doc.text, "language": doc.language, "warnings": doc.warnings}, ensure_ascii=False), encoding="utf-8")

    def add_bytes(self, name: str, data: bytes) -> AnalyzedDocument:
        return self._add(load_bytes(name, data))

    def add_text(self, name: str, text: str) -> AnalyzedDocument:
        return self._add(load_text(name, text))

    def _add(self, doc: Document) -> AnalyzedDocument:
        analysis = self.analyzer.analyze(doc)  # may raise ValueError before we store anything
        with self._lock:
            self._docs[doc.doc_id] = doc
            self._analysis[doc.doc_id] = analysis
            self._persist(doc)
        return analysis

    def get(self, doc_id: str) -> AnalyzedDocument:
        with self._lock:
            if doc_id not in self._docs:
                raise KeyError(doc_id)
            if doc_id not in self._analysis:
                self._analysis[doc_id] = self.analyzer.analyze(self._docs[doc_id])
            return self._analysis[doc_id]

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [{"doc_id": d.doc_id, "name": d.name, "n_chars": len(d.text), "language": d.language} for d in self._docs.values()]

    def delete(self, doc_id: str) -> None:
        with self._lock:
            if doc_id not in self._docs:
                raise KeyError(doc_id)
            self._docs.pop(doc_id)
            self._analysis.pop(doc_id, None)
            self.analyzer._qa_cache.pop(doc_id, None)
            if self.store_dir:
                (self.store_dir / f"{doc_id}.json").unlink(missing_ok=True)
