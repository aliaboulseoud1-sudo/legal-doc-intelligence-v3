"""Optional Deep-Learning / Generative-AI backends.

Everything here is imported lazily so the rest of the system runs without
torch / transformers / sentence-transformers / anthropic installed. The pipeline
asks ``capabilities()`` what is available and falls back to the classical
components otherwise.

NOTE: these classes need the optional dependencies in
``requirements-transformers.txt`` (plus network access on first use to fetch
model weights). They are written against the public APIs of those libraries.
"""
from __future__ import annotations

import importlib.util
import logging
import os
from typing import Sequence

import numpy as np

from .models import ClauseType

log = logging.getLogger("ldis.backends")


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def capabilities() -> dict[str, bool]:
    return {
        "torch": _has("torch"),
        "transformers": _has("transformers"),
        "sentence_transformers": _has("sentence_transformers"),
        "anthropic_sdk": _has("anthropic"),
        "llm_api_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
    }


# --------------------------------------------------------------------------- #
# Dense embeddings (semantic retrieval / clause alignment)
# --------------------------------------------------------------------------- #
class EmbeddingBackend:
    """Sentence-Transformers encoder producing L2-normalised vectors."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        )


# --------------------------------------------------------------------------- #
# Fine-tuned Transformer clause classifier (e.g. Legal-BERT, see scripts/train_transformer.py)
# --------------------------------------------------------------------------- #
class TransformerClauseClassifier:
    def __init__(self, model_path_or_name: str, device: int = -1):
        from transformers import pipeline  # lazy

        self.name = model_path_or_name
        self.pipe = pipeline("text-classification", model=model_path_or_name, device=device)

    def predict(self, texts: Sequence[str], top_terms: int = 0) -> list[ClauseType]:
        raw = self.pipe(list(texts), truncation=True, max_length=256, batch_size=16)
        out: list[ClauseType] = []
        for item in raw:
            if isinstance(item, list):  # some versions return a list per input
                item = item[0]
            out.append(ClauseType(label=str(item["label"]), confidence=round(float(item["score"]), 4), source="transformer"))
        return out


# --------------------------------------------------------------------------- #
# Abstractive summariser (BART / Legal-Pegasus / T5 ...)
# --------------------------------------------------------------------------- #
class AbstractiveSummarizer:
    def __init__(self, model_name: str, device: int = -1):
        from transformers import pipeline  # lazy

        self.model_name = model_name
        self.pipe = pipeline("summarization", model=model_name, device=device)

    @staticmethod
    def _chunks(text: str, max_words: int = 600) -> list[str]:
        words, chunks = text.split(), []
        for i in range(0, len(words), max_words):
            chunks.append(" ".join(words[i : i + max_words]))
        return chunks

    def summarize(self, text: str, max_len: int = 120, min_len: int = 30) -> str:
        parts = []
        for chunk in self._chunks(text):
            res = self.pipe(chunk, max_length=max_len, min_length=min_len, do_sample=False, truncation=True)
            parts.append(res[0]["summary_text"].strip())
        joined = " ".join(parts)
        if len(parts) > 1 and len(joined.split()) > 250:  # second pass over chunk summaries
            res = self.pipe(joined, max_length=max_len * 2, min_length=min_len, do_sample=False, truncation=True)
            return res[0]["summary_text"].strip()
        return joined


# --------------------------------------------------------------------------- #
# Generative LLM (grounded answers / plain-language summaries)
# --------------------------------------------------------------------------- #
class LLMClient:
    """Thin wrapper over the Anthropic Messages API (needs ANTHROPIC_API_KEY)."""

    def __init__(self, model: str):
        import anthropic  # lazy

        self.model = model
        self.client = anthropic.Anthropic()

    @staticmethod
    def available() -> bool:
        c = capabilities()
        return c["anthropic_sdk"] and c["llm_api_key"]

    def complete(self, system: str, user: str, max_tokens: int = 700) -> str:
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()


GROUNDED_QA_SYSTEM = (
    "You answer questions about a legal document using ONLY the numbered clauses provided. "
    "Cite the clause numbers you rely on in square brackets, e.g. [3.2]. If the clauses do not "
    "contain the answer, reply exactly: 'Not found in the provided clauses.' (in Arabic: "
    "'غير موجود في البنود المقدمة.'). Reply in the same language as the question. Be concise and "
    "precise, quote numbers and durations exactly, and do not give legal advice."
)

SUMMARY_SYSTEM = (
    "You are a contracts analyst. Write a plain-language executive summary of the contract "
    "clauses provided: parties and purpose, key commercial terms, key obligations of each side, "
    "and the 3-5 most important risks. Use only the provided text. Do not give legal advice. "
    "If the contract is in Arabic (Egyptian law), write the summary in Arabic and name the Egyptian "
    "legal basis only if the provided text or flags mention it."
)
