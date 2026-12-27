# 1. Project overview

## 1.1 Purpose

Reading a contract for risk is slow and error-prone. LDIS gives a first-pass review in seconds:

1. **Extract** the clauses of a document.
2. **Classify** each clause (termination, liability, governing law, …).
3. **Flag** potentially risky or one-sided language, with the exact text, the reason and a suggestion.
4. **Summarise** the document and pull out key facts (parties, date, term, payment, governing law, caps).
5. **Answer questions** ("Can the provider change the fees?", "ما القانون الواجب التطبيق؟") with citations to the clauses used.
6. **Compare** two versions of a contract clause by clause, highlighting changed numbers and new or resolved risks.

It is built for *decision support*: a lawyer or business user should be able to verify every output against the source text.

## 1.2 Capabilities

| Capability | English | Arabic (Egyptian context) |
|---|---|---|
| Ingestion | `.txt .md .docx` and text PDFs | same; also cp1256 / UTF-16 text files and visual-order PDF repair |
| Clause segmentation | numbered, headed, run-in headings, paragraph fallback | `المادة (n)` / `البند` / ordinal words (`المادة الأولى`) / parenthesised numbers / paragraph fallback |
| Clause classification | 15 types, TF-IDF + logistic regression + heading prior | same 15 types, Arabic tokeniser/stemmer, Arabic training set, Arabic heading prior |
| Risk rules | 22 | 28, including Egyptian-law-specific rules and legal references |
| Document risk score | 0–100 with missing-clause penalty | same, Arabic missing-clause messages (bilingual) |
| Key facts | parties, date, term, payment, interest, governing law, cap | same, with Arabic number words and duals (`سنتان`) |
| Summary | TextRank extractive; optional BART / LLM | TextRank with Arabic legal cues; optional mT5 / LLM |
| Q&A | hybrid retrieval, type routing, extractive or grounded LLM | Arabic question routing, synonyms, citations (`وفقاً للمادة 5`) |
| Comparison | alignment + word diff + value/risk deltas | same; Arabic output; refuses mixed-language pairs |
| Interfaces | web UI, REST API, CLI | UI in Arabic (RTL) or English; REST and CLI return bilingual findings |

## 1.3 Design principles

* **Explainability first.** Rules are transparent regexes with severities. Classifier predictions list the driving terms. Q&A returns supporting clauses. Nothing is a black box unless you opt in to a Transformer/LLM, and even then answers are grounded in retrieved clauses.
* **Offline and light by default.** No GPU, no downloads, no API keys needed.
* **Optional deep learning.** Legal-BERT / AraBERT classification, Sentence-Transformers retrieval, BART / mT5 summarisation and an LLM for grounded Q&A are lazily imported and degrade gracefully.
* **Honest about uncertainty.** "Not found" and "no such clause" answers instead of guessing; legal references carry a verification status; low-confidence outputs say so.
* **Faithful to the original text.** For Arabic, matching happens on a normalised copy of the text, but every highlighted span is mapped back to the document's original spelling.

## 1.4 Intended users and non-goals

**Users:** in-house counsel and contract managers doing triage, legal-tech developers who need a transparent baseline, students and researchers.

**Non-goals:** giving legal advice; certifying enforceability; replacing review by a licensed lawyer; OCR of scanned documents (the app tells you to OCR first); handling languages other than English and Arabic.

## 1.5 Technology stack

| Layer | Technology |
|---|---|
| Language / runtime | Python 3.12+ |
| Classical NLP / ML | scikit-learn (TF-IDF, logistic regression), NumPy, SciPy, regex rules, TextRank |
| Optional deep learning | Hugging Face Transformers (Legal-BERT, AraBERT, BART, mT5), Sentence-Transformers, Anthropic API for grounded LLM answers |
| Web | Flask, vanilla JS single-page UI (no build step), gunicorn |
| Documents | pypdf, python-docx |
| Tests | pytest |
| Packaging | Dockerfile |
