---
title: "Legal Document Intelligence System (LDIS) — Full Documentation"
subtitle: "English and Arabic (Egyptian legal context)"
date: "23 December 2026"
---


# About this documentation

**Legal Document Intelligence System (LDIS)**: an NLP application that analyses legal documents (English, and Arabic under Egyptian law), extracts and classifies clauses, flags risky language with explanations, summarises, answers questions with clause citations, and compares two versions of a contract.

> **Not legal advice.** LDIS is automated decision support. Egyptian-law references in the Arabic module are *pointers for a lawyer to verify*, not statements of current law. See LEGAL_BASIS.md.

## Reading guide

| # | Document | Read it if you want to… |
|---|---|---|
| 1 | Project overview | understand what the system does, its scope and design principles |
| 2 | Architecture | see the pipeline, modules, data model and language routing |
| 3 | User guide | use the web UI or the command line |
| 4 | API reference | integrate over REST (endpoints, payloads, errors) |
| 5 | NLP and ML details | know exactly how segmentation, classification, risk scoring, Q&A and comparison work, and where Transformers / generative AI plug in |
| 6 | Arabic and Egyptian-law module | understand the Arabic pipeline, normalisation, the 28 Egyptian-aware rules and how to extend them |
| 7 | Legal basis and verification status | see which legal references were checked against a source and which were not |
| 8 | Developer guide | set up, test, extend (new rules, clause types, languages, models) |
| 9 | Deployment and operations | run it in Docker / gunicorn, configure it, secure it |
| 10 | Limitations, evaluation and roadmap | know what has and has not been validated |


## Project at a glance

* **Languages:** English and Arabic (Egyptian legal context). Language is detected per document.
* **Code:** ~3,700 lines of Python in `ldis/`, a single-page bilingual (EN/عربي, RTL-aware) web UI, REST API, CLI.
* **Tests:** 85 automated tests (`pytest -q`), 27 of them for Arabic.
* **Works offline:** the default pipeline needs only scikit-learn, NumPy and Flask. Transformer, dense-embedding and LLM components are optional add-ons that switch on automatically when installed.
* **Explainable by design:** every risk flag returns the exact text span, a plain-language reason, a suggested mitigation and (for Arabic) the Egyptian legal basis with its verification status.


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


# 2. Architecture

## 2.1 Pipeline

```
 file / text
     │
 ingestion ──► Document(language, warnings)         detect script → "ar" | "en"
     │
 segmentation ──► Clause[]                          segment() → segment_ar() for Arabic, English rules otherwise
     │
 classification ──► ClauseType                      per-language classifier + heading prior
     │
 risk rules ──► RiskFinding[] per clause            RULES (22, English)  |  AR_RULES (28, Arabic)
     │
 key info + summary ──► key_info{}, summary{}
     │
 AnalyzedDocument  ──► JSON (REST/CLI) ──► UI
     │
     ├── Q&A      QAEngine(lang)     retrieval → routing → extractive or grounded LLM answer
     └── Compare  compare_documents  alignment → diff → value/risk deltas (same language only)
```

`LegalAnalyzer.analyze()` in `ldis/pipeline.py` is the orchestrator. The language is decided once, at ingestion, and then travels with the data (`Document.language` → `AnalyzedDocument.language`), selecting the classifier, rule set, key-fact extractor, summariser, Q&A language pack and comparison output.

## 2.2 Modules

| Module | Responsibility |
|---|---|
| `ingestion.py` | Read `.txt/.md/.docx/.pdf`; encoding detection (UTF-8, UTF-8-BOM, UTF-16 with BOM, cp1256, latin-1); strip bidi marks; Arabic PDF repair (NFKC + visual-order reversal heuristic); language detection; warnings (e.g. "scanned PDF, run OCR") |
| `lang.py` | Arabic utilities: script ratio, `detect_language`, `normalize_ar`, `normalize_ar_pattern`, `normalize_ar_map` (normalised text + index map to the original), `ar_tokens` (tokeniser, stop-words, light stemmer) |
| `segmentation.py` | English segmenter; dispatches to `segmentation_ar.py` for Arabic |
| `segmentation_ar.py` | Arabic segmenter: article markers, ordinal words, parenthesised numbers, sections, preamble (`الديباجة`), cross-reference rejection, signature-block trimming |
| `clause_classifier.py` | `ClauseClassifier(lang)`: word + char TF-IDF → logistic regression; `apply_heading_prior`; per-language training paths and model cache |
| `risk.py` | Rule engine (`Rule`, `_run_rules`), noisy-OR clause score, document score, missing-clause checks, span mapping for Arabic |
| `risk_ar.py` | The 28 Arabic/Egyptian rules and the `AR_EXPECTED` core-clause list |
| `egypt_law.py` | `LegalRef` registry (`REFS`) with verification status, plus an Arabic→English legal glossary |
| `summarizer.py` | TextRank extractive summary, English key-fact extraction, summary assembly |
| `keyinfo_ar.py` | Arabic key-fact extraction and the Arabic overview sentence |
| `qa.py` / `qa_ar.py` | Retrieval and answer assembly; Arabic language pack (hints, synonyms, presence tests, messages) |
| `compare.py` | Clause alignment, diff, value deltas, risk deltas, bilingual summaries |
| `backends.py` | Lazy wrappers: Transformer classifier, Sentence-Transformers embeddings, abstractive summariser, LLM client, prompts |
| `pipeline.py` | `LegalAnalyzer` and `DocumentRegistry` (in-memory + JSON persistence) |
| `api.py`, `cli.py`, `templates/index.html` | Flask REST API, command line, bilingual web UI |
| `textutils.py` | Sentence splitting, duration/money/percentage extraction (EN + AR), `HybridVectorizer` |
| `config.py` | Environment-driven settings |

## 2.3 Data model (`ldis/models.py`)

```
Document            doc_id, name, text, language, warnings[]
Clause              clause_id, number, heading, text, index        .label = number or "¶n"
ClauseType          label, confidence, top_terms[(term, weight)], source
RiskFinding         rule_id, name, severity, weight, evidence, start, end,
                    explanation, recommendation,
                    name_en, explanation_en, recommendation_en, legal_reference
AnalyzedClause      clause, clause_type, risk_score, risk_level, findings[], summary
DocumentRisk        score 0–100, level, missing_clauses[], counts{high,medium,low}
AnalyzedDocument    doc_id, name, n_chars, clauses[], summary{}, key_info{}, risk,
                    backend{}, language, warnings[]
```

All are dataclasses and serialise with `asdict`. For English findings the `*_en` fields are empty; for Arabic findings the primary fields are Arabic and the `*_en` fields hold the English translation, so any client can show either.

## 2.4 Language routing

| Decision point | English | Arabic |
|---|---|---|
| Segmenter | English rules in `segment()` | `segment_ar()` (called by `segment()`) |
| Classifier | `clause_clf.joblib` (or Legal-BERT if configured) | `clause_clf_ar.joblib` (or AraBERT via `LDIS_CLASSIFIER_MODEL_AR`) |
| Heading prior | `HEADING_RULES` | `HEADING_RULES_AR` |
| Risk rules | `RULES` | `AR_RULES` (matched on normalised text, spans mapped back) |
| Expected clauses | `EXPECTED_CLAUSES` (termination, limitation of liability, governing law, confidentiality, dispute resolution) | `AR_EXPECTED` (termination, governing law, dispute resolution, confidentiality) |
| Key facts | `extract_key_info` | `extract_key_info_ar` |
| Retrieval embeddings | `all-MiniLM-L6-v2` | `paraphrase-multilingual-MiniLM-L12-v2` (else TF-IDF) |
| Abstractive summary | BART | mT5 XLSum (lazy) |
| Q&A pack | built-in English | `qa_ar.py` |
| Comparison | English text | Arabic text; mixed-language pairs rejected with HTTP 400 |

## 2.5 Optional backend selection

`LDIS_BACKEND` = `classical` (never load deep models) · `auto` (default; use whatever is installed, record why something was skipped in `notes`) · `transformer` (fail loudly if a model is missing). `GET /api/health` reports the active classifier, retrieval, summariser and Q&A mode.

## 2.6 Persistence

`DocumentRegistry` keeps documents and analyses in memory and writes each raw document to `store/<doc_id>.json` (text, name, language, warnings; UTF-8, `ensure_ascii=False`). Analyses are recomputed lazily on restart. Trained classifiers are cached as joblib files in `models/` (deleted caches are retrained on demand).

## 2.7 Concurrency

The Flask app is stateless apart from the registry, which is protected by a re-entrant lock. Run several gunicorn workers only if each can have its own registry, or point them at a shared `store/` and accept per-worker analysis caches.


# 3. User guide

## 3.1 Install and run

```bash
cd legal-doc-intelligence
pip install -r requirements.txt
python -m ldis serve          # http://127.0.0.1:8000
```

Optional extras (Transformers, embeddings, LLM): `pip install -r requirements-transformers.txt` (see Deployment).

## 3.2 Web UI

1. Click **Load samples** (**تحميل نماذج**) to load five synthetic contracts, or **Upload…** (**رفع ملف**) your own `.txt`, `.md`, `.docx` or text-based `.pdf`. You can also paste text.
2. Each document in the list shows a language tag (`EN` / `AR`).
3. Switch the interface between English and Arabic with the button at the top right. Arabic switches the whole interface to right-to-left. The language of the *document* is independent of the language of the *interface*: an Arabic contract can be read with English labels, in which case findings are shown in English translation (original clause text stays Arabic).

### Interface tour

![Overview: risk dial, key facts, top risks](images/ui-overview.png)

* **Risk dial.** The needle shows the document score. The three zones are the real thresholds (below 35 Low, 35 to 64 Medium, 65 and above High).
* **Risk map.** In *Clauses & risks* a slim strip beside the clauses has one bar per clause, coloured by risk. Click a bar to jump to that clause; the outlined bar follows where you are in the document. Click a "Top risks" item on the Overview, or a citation chip in *Ask*, to open the clause it refers to.
* **Dark mode.** The moon/sun button switches theme; the choice is remembered (the default follows your system).
* **Drag and drop.** Drop a file anywhere on the page to analyse it.
* **Document list.** The coloured dot next to each document is its overall risk level (green Low, gold Medium, red High).

![Clauses in Arabic, dark theme, right-to-left layout](images/ui-clauses-arabic-dark.png)

![Ask: chat with citations](images/ui-ask-arabic.png)

![Compare two Arabic contracts](images/ui-compare-arabic-dark.png)

*(Screenshots were taken with fallback fonts; with internet access the page loads IBM Plex Sans Arabic, Source Serif 4 and Amiri from Google Fonts.)*

### Tabs

| Tab | What you see |
|---|---|
| **Overview / نظرة عامة** | overall risk score (0–100) and level, key facts (parties, date, term, auto-renewal, payment, late interest, governing law, dispute forum), summary and highlights, possibly-missing provisions, top risks, and any ingestion warnings |
| **Clauses & risks / البنود والمخاطر** | every clause with its type and confidence, risky language highlighted in place, and for each finding: severity, *why* it matters, *what to consider*, and the **legal basis** (Arabic documents) |
| **Ask / اسأل** | a chat: pick a suggested question or type your own in English or Arabic; each answer shows its confidence and citation chips that open the clauses used |
| **Compare / مقارنة** | pick two documents of the same language; see the summary, risk change, notable changes, differing key terms and a clause-by-clause diff |

### Reading the risk colours

| Level | Clause score | Meaning |
|---|---|---|
| high | ≥ 0.75 | at least one high-severity pattern, or several medium ones |
| medium | 0.45 – 0.74 | worth negotiating |
| low | > 0 | minor or conditional |

The **document score** blends the worst clause (60%), the average of the three worst (40%) and a small penalty (capped at 15 points) for missing core clauses (English: termination, limitation of liability, governing law, confidentiality, dispute resolution; Arabic: the same without limitation of liability). A *Low / Medium / High* label corresponds to < 35, 35–64, ≥ 65.

> Risk flags describe language that is *commonly* unfavourable to the party it binds. Whether it is a problem depends on which side you are on.

## 3.3 Asking good questions

* Ask about a topic: *"How can I terminate the contract?"* · *"هل يجوز لمقدم الخدمة إنهاء العقد؟"*
* Ask for a value: *"What are the payment terms?"* · *"ما هي الفائدة على التأخير في السداد؟"*
* Ask about existence: *"Is there a non-compete?"* · *"هل يوجد شرط عدم منافسة؟"* — the answer says when no such provision seems to exist.
* Ask whether something can change: *"Can the provider change the fees?"* · *"هل يمكن تعديل الأتعاب؟"*
* Off-topic questions return "not found" rather than a guess.

Answers always show their supporting clauses; check them. The **mode** selector chooses *auto* (LLM if configured, else extractive), *extractive* (verbatim sentences) or *generative (LLM)*.

## 3.4 Command line

```bash
python -m ldis analyze data/sample_contracts/ar_service_v2.txt           # human-readable report
python -m ldis analyze data/sample_contracts/ar_service_v2.txt --json    # full JSON
python -m ldis ask     data/sample_contracts/ar_service_v2.txt "ما القانون الواجب التطبيق؟"
python -m ldis compare data/sample_contracts/ar_service_v1.txt data/sample_contracts/ar_service_v2.txt
python -m ldis serve --host 0.0.0.0 --port 8000
python -m ldis train          # retrain the English and Arabic classifiers
python -m ldis capabilities   # which optional backends are active
```

Exit code 2 and an `error:` line indicate bad input (unsupported file, empty document, mixed-language comparison).

## 3.5 Example: reviewing an Arabic contract

`data/sample_contracts/ar_service_v2.txt` is a deliberately one-sided Egyptian service contract. Analysing it gives risk **96.5 / High**, with findings such as:

| Clause | Finding | Legal pointer (verify) |
|---|---|---|
| 3 | فائدة تأخيرية تتجاوز الحد القانوني (2% شهرياً = 24% سنوياً) | Civil Code Arts. 226–227 |
| 5 | حق منفرد لأحد الطرفين في إنهاء العقد؛ فسخ تلقائي دون إنذار | Arts. 149; 157–158 |
| 10 | إعفاء من المسؤولية يشمل الخطأ الجسيم؛ مسؤولية غير محدودة | Art. 217 |
| 11 | التنازل عن نظرية الظروف الطارئة | Art. 147(2) |
| 13 | تحكيم في لندن + التنازل عن اللجوء للقضاء | Arbitration Law 27/1994 |
| 17 | إيصال أمانة بمبلغ 500,000 جنيه | Penal Code Arts. 340–341 |

Its balanced twin `ar_service_v1.txt` scores **0 / Low** with no findings. Compare them to see every change.

## 3.6 Troubleshooting

| Symptom | Cause / fix |
|---|---|
| "No analysable text found" | scanned PDF — run OCR first, e.g. `ocrmypdf -l ara+eng in.pdf out.pdf` |
| Warning "PDF stored Arabic in visual order" | the reversal repair was applied (best effort); verify the text or upload DOCX/TXT |
| Arabic text appears as `ï»¿` or `Ø§Ù„…` | the file was decoded with the wrong codec; save it as UTF-8 |
| Compare returns 400 "different languages" | choose two documents with the same language tag |
| Answer says "not found" for a valid question | rephrase using words from the contract; check the supporting clauses; try generative mode if an LLM is configured |
| Classifier confidence is low on unnumbered text | add headings or use a fine-tuned Transformer |


# 4. REST API reference

Base URL: `http://<host>:8000`. All bodies are JSON (UTF-8) except file upload (`multipart/form-data`). Errors are always `{"error": "<message>"}` with the status codes below.

| Status | When |
|---|---|
| 400 | invalid input: empty text/question, unsupported file type, no analysable text, comparing a document with itself, **comparing documents of different languages**, unknown `mode` |
| 404 | unknown `doc_id` |
| 413 | upload larger than `LDIS_MAX_UPLOAD_MB` (default 20) |
| 501 | requested summary mode not available (no abstractive model / no LLM) |
| 500 | unexpected error (logged server-side; details are not leaked) |

There is **no authentication** built in; see Deployment.

---

## `GET /api/health`

Backend status.

```json
{
  "status": "ok", "version": "0.1.0",
  "backend": {
    "classifier": "tfidf-logreg (+heading prior)",
    "classifier_ar": "tfidf-logreg-ar (+heading prior)",
    "retrieval": "hybrid tf-idf (word+char)",
    "summarizer": "extractive (TextRank)",
    "qa": "extractive with citations"
  },
  "capabilities": {"torch": false, "transformers": false, "sentence_transformers": false,
                   "anthropic_sdk": false, "llm_api_key": false},
  "notes": []
}
```

`notes` lists optional components that were requested/available but could not be loaded.

## `POST /api/documents`

Analyse a document and register it. Either:

* `multipart/form-data` with a `file` field (`.txt .md .docx .pdf`; Unicode file names, including Arabic, are preserved), or
* JSON `{"name": "contract.txt", "text": "…"}`.

Returns **201** with the full analysis:

```jsonc
{
  "doc_id": "9e85e19d81", "name": "ar_service_v2.txt", "n_chars": 5321,
  "language": "ar",                // "en" | "ar"
  "warnings": [],                  // ingestion notes, e.g. PDF visual-order repair
  "risk": {"score": 96.5, "level": "High",
           "missing_clauses": [],  // {clause_type, message, message_en, severity}
           "counts": {"high": 8, "medium": 13, "low": 0}},
  "key_info": {"document_type": "عقد تقديم خدمات تحليل البيانات",
               "parties": [{"name": "شركة نورثوايند للتحليلات ش.م.م", "role": "الطرف الأول"}, …],
               "effective_date": "15/1/2027", "term": "3 سنوات",
               "governing_law": "القانون الإنجليزي", "dispute_forum": "التحكيم النهائي بمدينة لندن",
               "payment_terms": "خلال 15 يوماً من تاريخ استلام الفاتورة",
               "late_interest": "2% شهرياً", "convenience_notice": "إخطار كتابي قبل 10 أيام",
               "auto_renewal": true, "monetary_amounts": ["500,000 جنيه"], "liability_cap": "10: …"},
  "summary": {"overview": "…", "highlights": ["…"], "by_topic": {"termination": "[5] …"},
              "method": "extractive (TextRank + legal cue boosting, Arabic)"},
  "backend": {…},
  "clauses": [
    {"clause": {"clause_id": "…", "number": "5", "label": "5", "heading": "الفسخ والإنهاء", "text": "…", "index": 5},   // label = number, or ¶n when unnumbered
     "clause_type": {"label": "termination", "confidence": 1.0, "source": "heading-prior",
                     "top_terms": [["انهاء", 0.31]]},
     "risk_score": 0.95, "risk_level": "high",
     "summary": "best sentence of the clause",
     "findings": [{
        "rule_id": "ar_one_sided_termination", "severity": "high", "weight": 0.8,
        "name": "حق منفرد لأحد الطرفين في إنهاء العقد",
        "explanation": "…", "recommendation": "…",
        "name_en": "One-sided right to terminate", "explanation_en": "…", "recommendation_en": "…",
        "evidence": "يحق للطرف الأول إنهاء هذا العقد في أي وقت",
        "start": 5, "end": 48,             // character offsets into clause.text (original spelling)
        "legal_reference": "المادة 149 من القانون المدني (عقود الإذعان) — Civil Code Art. 149 - adhesion contracts"
     }]}
  ]
}
```

Notes:

* `key_info` fields are `null` when not found. `late_interest`, `term`, etc. are strings formatted in the document's language.
* For English documents `name_en/explanation_en/recommendation_en` are empty strings and `legal_reference` is empty.
* `start`/`end` index into `clause.text`; `text[start:end].strip() == evidence` always holds (this is unit-tested for Arabic).
* `clause_type.source` is `tfidf-logreg` / `tfidf-logreg-ar`, `…+heading`, `heading-prior` or `transformer`.

## `GET /api/documents`

```json
{"documents": [{"doc_id": "9e85e19d81", "name": "ar_service_v2.txt", "n_chars": 5321, "language": "ar"}]}
```

## `GET /api/documents/<doc_id>` · `DELETE /api/documents/<doc_id>`

Fetch the analysis (same shape as the POST response) or delete the document (`{"deleted": "<id>"}`).

## `POST /api/documents/<doc_id>/ask`

```json
{"question": "ما القانون الواجب التطبيق؟", "mode": "auto", "top_k": 3}
```

* `mode`: `auto` (default) · `extractive` · `generative`. `top_k` 1–8.
* The question may be in English or Arabic; the answer is in the **document's** language for extractive answers and in the **question's** language for LLM answers.

```json
{
  "question": "ما القانون الواجب التطبيق؟",
  "answer": "القانون الواجب التطبيق: القانون الإنجليزي.  (النص الداعم: وفقاً للمادة 12: …)",
  "confidence": 1.0, "mode": "extractive", "note": null,
  "supporting": [{"clause_id": "…", "label": "12", "heading": "القانون الواجب التطبيق",
                  "clause_type": "governing_law", "score": 0.93, "text": "…"}]
}
```

`confidence` is a heuristic 0–1 score, not a calibrated probability. When nothing relevant exists, `answer` is the "not found" sentence and `confidence` is 0; for "is there a …?" questions about an absent clause type the answer says the document does not appear to contain it and `note` explains how absence is inferred.

## `POST /api/documents/<doc_id>/summary`

`{"mode": "extractive" | "abstractive" | "llm"}` → `{"summary": …, "mode": …}`. `extractive` returns the summary object from the analysis; `abstractive` requires a Transformer summariser (501 otherwise); `llm` requires `ANTHROPIC_API_KEY` (501 otherwise) and answers in Arabic for Arabic documents.

## `POST /api/compare`

`{"doc_a": "<id>", "doc_b": "<id>"}` — two *different* documents of the *same language*.

```jsonc
{
  "language": "ar",
  "doc_a": {"doc_id": "…", "name": "…", "risk": {"score": 0, "level": "Low"}},
  "doc_b": {…},
  "risk_delta": 96.5,
  "counts": {"modified": 14, "added": 3, "removed": 1, "unchanged": 1},
  "summary": "1 بند دون تغيير، 14 معدّل، 3 مضاف، 1 محذوف. …",
  "notable_changes": ["3 الأتعاب وشروط السداد: 30 يوم, 5% → 15 يوم, 2%؛ مخاطر جديدة: …"],
  "key_info_diff": {"governing_law": {"a": "القانون المصري", "b": "القانون الإنجليزي"}},
  "rule_names": {"ar_excessive_interest": {"name": "…", "name_en": "…"}},
  "changes": [{
     "status": "modified",            // added | removed | modified | unchanged
     "similarity": 0.61, "material": true, "risk_delta": 0.9,
     "a": {…clause brief…}, "b": {…},
     "segments": [{"t": "equal|ins|del", "text": "…"}],   // word-level diff
     "values_removed": ["30 يوم", "5%"], "values_added": ["15 يوم", "2%"],
     "new_risks": ["ar_excessive_interest"], "resolved_risks": []
  }]
}
```

## `POST /api/samples`

Loads every `data/sample_contracts/*.txt` (two English, three Arabic) and returns `{"loaded": [ids], "documents": [...]}`.

## `GET /`

The single-page UI.

---

## Example (curl)

```bash
curl -s -X POST localhost:8000/api/documents \
     -F "file=@data/sample_contracts/ar_service_v2.txt" | jq '.risk, .language'

curl -s -X POST localhost:8000/api/documents/<id>/ask \
     -H 'Content-Type: application/json' \
     -d '{"question":"هل يمكن تعديل الأتعاب؟"}' | jq -r .answer
```

## Python client sketch

```python
import requests
base = "http://localhost:8000"
doc = requests.post(f"{base}/api/documents", json={"name": "c.txt", "text": open("c.txt", encoding="utf-8").read()}).json()
for c in doc["clauses"]:
    for f in c["findings"]:
        print(c["clause"]["label"], f["severity"], f["name_en"] or f["name"], f["legal_reference"])
```


# 5. NLP and machine-learning details

This chapter explains each algorithm well enough to reproduce or change it. Arabic-specific behaviour is summarised here and detailed in chapter 6.

## 5.1 Ingestion

* **Formats:** `.txt/.md` (text), `.docx` (python-docx: paragraphs and tables), `.pdf` (pypdf text layer).
* **Encoding order for text files:** UTF-8 → UTF-8-BOM → UTF-16 (only if a BOM is present) → cp1256 (Windows Arabic) → latin-1 (never fails).
* **Clean-up:** bidirectional control marks (LRM, RLM, embeddings, isolates) are stripped; line endings normalised.
* **Arabic PDFs:** extraction often yields presentation-form glyphs and/or visually reversed lines. The repair step applies NFKC (folds `ﻻ`, `ﻷ`, … to base letters) and, if the text looks reversed (many words *ending* in `لا`, the reversed form of the article `ال`), reverses each line back while keeping Latin words and numbers readable. A warning is attached whenever this heuristic fires.
* **Scanned PDFs:** if no text layer exists the user gets an error explaining OCR (`ocrmypdf -l ara+eng`).
* **Language detection:** the share of Arabic-script letters among all letters; ≥ 0.30 → `ar` (so contracts with English company names or defined terms still count as Arabic).

## 5.2 Clause segmentation

**English** — a cascade of strategies, taking the first that yields ≥ 2 clauses: explicit `Article/Section` markers, decimal numbering (`1.`, `3.2`), run-in headings (`10.1 Governing Law. …`), and a blank-line paragraph fallback. Signature blocks are trimmed.

**Arabic** (`segmentation_ar.py`) works on a normalised view of each line:

* Marker forms: `المادة (3)`, `المادة 3`, `مادة ٣`, `البند الثاني`, ordinal words (`الأولى … العشرون` and compound forms generated programmatically), parenthesised or numeric lists, and `القسم/الباب` sections.
* Heading forms: `المادة (3) - الأتعاب`, `المادة (3): الأتعاب`, heading on its own line, heading on the next line, or run-in.
* **Cross-reference rejection:** a line that starts with `المادة 5 من هذا العقد` … or "وفقاً للمادة 5" is body text, not a new clause.
* Text before the first article becomes one clause headed **الديباجة** (preamble/recitals).
* Modes: *explicit* markers → *numbered* items → *paragraph* fallback.

Sub-numbering inside an article (`1-`, `2-`) stays within the clause, so a citation is to the article (`وفقاً للمادة 5`).

## 5.3 Clause classification

**Labels (15):** termination, confidentiality, indemnification, limitation_of_liability, governing_law, payment, intellectual_property, non_compete, renewal, warranty, force_majeure, dispute_resolution, assignment, scope_of_services, other.

**Model:** `FeatureUnion[ word TF-IDF (1–2-grams, sublinear tf) , char_wb TF-IDF (3–5-grams, sublinear tf) ] → LogisticRegression(C=100, class_weight="balanced", max_iter=5000)`.

* Character n-grams give robustness to morphology (liable/liability; شركة/الشركات).
* Arabic uses the same architecture with `ar_tokens` as the word analyser (normalise → tokenise → stop-words → light stemmer).
* **Explanations:** for the predicted class, the top contributing terms (feature value × coefficient) are returned in `top_terms`.

**Heading prior:** a table of regexes over the clause heading (English `HEADING_RULES`, Arabic `HEADING_RULES_AR`, normalised at import). If the heading's label equals the prediction, confidence is boosted by 0.25 (capped at 1). If it disagrees, the heading wins only when the model's confidence is < 0.6 (`source = "heading-prior"`). This is why well-structured contracts classify reliably even with a tiny training set.

**Training data:** `data/clause_training.csv` (105 English rows) and `data/clause_training_ar.csv` (124 Arabic rows, written for this project, Egyptian drafting style). Both are *seed* sets.

**Cross-validated quality (5-fold, stratified):**

| Language | Accuracy | Macro-F1 | Command |
|---|---|---|---|
| English | 0.667 | 0.664 | `python scripts/evaluate_classifier.py` |
| Arabic | 0.645 | 0.640 | `python scripts/evaluate_classifier.py --lang ar` |

These measure the text-only model on short synthetic snippets *without* the heading prior; they are a smoke test, not a benchmark.

**Transformer option:** `scripts/train_transformer.py` fine-tunes Legal-BERT (`--lang en`) or AraBERT (`--lang ar`, default `aubmindlab/bert-base-arabertv2`) on the same CSV format and saves a Hugging Face model; point `LDIS_CLASSIFIER_MODEL` / `LDIS_CLASSIFIER_MODEL_AR` at it. The heading prior still applies on top.

## 5.4 Risk detection

### Rules

A `Rule` has: `id`, `name`, `severity` (low/medium/high), a compiled `pattern`, `explanation`, `recommendation`, and optional guards:

| Field | Purpose |
|---|---|
| `requires` | an additional pattern that must also appear (e.g. the interest rule requires the word "interest") |
| `unless` | a pattern that suppresses the finding (e.g. a mutual right: "either party may terminate") |
| `predicate(match, text)` | arbitrary check (e.g. annualised interest > 7%, notice period ≥ 60 days, non-compete ≥ 2 years or worldwide) |
| `context` | characters around the match in which `requires`/`unless` are tested |
| `name_en`, `explanation_en`, `recommendation_en`, `legal_ref` | bilingual text and legal pointer (Arabic rules) |

Rules produce a `RiskFinding` with the matched span. `_dedupe` removes overlapping duplicates, preferring the higher severity and dropping generic "sole discretion" hits when a specific rule already covers the span.

### Scoring

* **Clause score** — noisy-OR over finding weights (`low 0.2`, `medium 0.5`, `high 0.8`): `1 − ∏(1 − wᵢ)`. Two medium findings → 0.75 (high); one high → 0.80.
* **Clause level** — high ≥ 0.75, medium ≥ 0.45, low > 0, none otherwise.
* **Document score** — `100 × (0.6·max + 0.4·mean(top 3)) + min(missing-clause penalty, 15)`, capped at 100; missing medium-importance core clause = 6, low = 3. **Level:** High ≥ 65, Medium ≥ 35, else Low.

The numbers are heuristics chosen for legibility, not a calibrated probability of harm.

### Why rules rather than a model?

Rules can show *exactly which words* triggered a finding and *why that matters*, they are auditable by lawyers, and they need no labelled risk data. A supervised risk model (e.g. trained on CUAD) could be added as a second opinion — see the roadmap.

## 5.5 Key-fact extraction

English uses anchored regexes (parties "between X (the "Client") and Y (the "Provider")", dates, "term of N years", "governed by the laws of …", "within N days of receipt", "N% per month", "N days' written notice"). Arabic (`keyinfo_ar.py`) parses party blocks (`أولاً: … ويشار إليها فيما بعد بـ "الطرف الأول"`), Gregorian dates, durations with Arabic number words and duals, governing-law sentences, court/arbitration forum, late interest and convenience notice, then formats values in Arabic (`سنتان`, `3 سنوات`, `15 يوماً`). Values are read from a normalised copy and mapped back to the original spelling, so `شركة` is not shown as `شركه`.

## 5.6 Summarisation

* **Extractive (always on):** TextRank over a sentence-similarity graph (hybrid word+char TF-IDF cosine, damping 0.85, ≤ 60 iterations), plus small boosts for legal cue words (*shall, terminate, liable, indemnify* / *يلتزم، فسخ، تعويض، سداد*), for numbers/percentages/durations, and a penalty for very short or very long sentences. Sentences are returned verbatim, in document order.
* **Overview:** a templated sentence from key facts ("This Master Services Agreement is between …" / "هذا المستند (عقد …) مبرم بين …").
* **Abstractive (optional):** BART (`facebook/bart-large-cnn`) for English, mT5-XLSum (`csebuetnlp/mT5_multilingual_XLSum`) for Arabic, loaded lazily; long text is chunked.
* **LLM (optional):** executive summary from the clauses plus the automated risk flags; prompted to answer in Arabic for Arabic contracts.

## 5.7 Question answering

1. **Intent hints.** The question is matched against topic patterns (English or Arabic) to guess clause types (termination, payment, …). A question about *changing* something (*change, modify, increase* / *تعديل، تغيير، زيادة*) turns routing off so lexical retrieval decides (otherwise "Can the provider change the fees?" would be routed to the payment clause rather than the amendment clause).
2. **Existence check.** If the question is about a clause type and no clause has that label or matches the presence pattern, answer "does not appear to contain …" (with a note about how absence is inferred).
3. **Retrieval.** Hybrid TF-IDF cosine (word + char) between question and clauses, plus synonym expansion at weight 0.4 (e.g. *cancel → terminate*; *يدفع → سداد أتعاب*), plus +0.12 for hinted clause types; optionally averaged with dense-embedding similarity (`0.5·lexical + 0.5·dense`).
4. **Type routing.** If hinted-type clauses exist and the best of them scores ≥ 75% of the overall best, return those.
5. **Off-topic guard.** At least one content word of the question (stemmed) must occur in the retrieved text; otherwise "not found".
6. **Answer.**
   * *Fact answers* (governing law, parties, dates, term) come directly from key facts, with supporting text.
   * *Extractive:* best sentence(s) from the top clause, prefixed `Per clause 5:` / `وفقاً للمادة 5:`.
   * *Generative (optional):* the LLM sees only the retrieved clauses, must cite clause numbers, must reply "Not found in the provided clauses." / "غير موجود في البنود المقدمة." when unsupported, and answers in the question's language. API failure falls back to extractive and reports it in `note`.

## 5.8 Comparison

1. **Alignment.** Similarity matrix between the clauses of A and B (hybrid TF-IDF cosine) plus bonuses: +0.10 same clause type, +0.05 same heading, +0.03 same number. Greedy one-to-one matching above 0.30 — so moved or renumbered clauses are still matched.
2. **Per pair.** *Unchanged* if the normalised texts are equal, else *modified*: word-level diff (`difflib`) → `equal/ins/del` segments; changed **values** (money, percentages, durations) via multiset difference; new and resolved rule ids; risk delta.
3. **Unmatched** clauses are *added* or *removed*.
4. **Materiality and order.** A change is *material* if values changed, the rule set changed, the risk moved ≥ 0.2 or the clause type changed. Output is sorted: material first, then by |risk delta|.
5. **Narrative.** Counts, overall risk movement and up to 20 notable changes, in the documents' language. Mixed-language pairs raise `ValueError` (HTTP 400): token overlap between Arabic and English is meaningless.

## 5.9 Deep Learning, Transformers and Generative AI — where they fit

| Component | Library / model | Role | Status in this repo |
|---|---|---|---|
| Fine-tuned clause classifier | Hugging Face + Legal-BERT / AraBERT | replaces the TF-IDF classifier | training script and inference wrapper written; **not executed** in the build environment |
| Dense retrieval | Sentence-Transformers (`all-MiniLM-L6-v2`; multilingual MiniLM for Arabic) | semantic search for Q&A | wrapper written; **not executed** |
| Abstractive summariser | BART / mT5 | fluent summary | wrapper written; **not executed** |
| Grounded generative Q&A and executive summary | Anthropic API | answers constrained to retrieved clauses | unit-tested with a fake client; real API **not executed** |

All four are imported lazily, selected by `LDIS_BACKEND`, and failures are recorded in `/api/health` → `notes` rather than crashing.


# 6. Arabic and Egyptian-law module

This chapter documents how LDIS handles Arabic contracts and how it ties findings to Egyptian law. Read LEGAL_BASIS.md alongside it: it states which legal references were checked against a source and which were not.

## 6.1 Scope

* Contracts written in Arabic under Egyptian law: service/consulting contracts, employment contracts, and similar commercial agreements.
* Modern Standard Arabic as used in Egyptian drafting (`المادة (1)`, `الطرف الأول`, `ويشار إليه فيما بعد بـ`).
* **Not covered:** Egyptian colloquial Arabic, other Arab legal systems (UAE, KSA, …), real-estate registration forms, court pleadings.

## 6.2 Text normalisation (`ldis/lang.py`)

Arabic spelling varies a lot (hamza forms, ya/alef-maqsura, ta-marbuta, diacritics). All matching therefore runs on a **normalised** copy:

| Rule | Example |
|---|---|
| `أ إ آ ٱ` → `ا` | `الأطراف` → `الاطراف` |
| `ى` → `ي` | `على` → `علي` |
| `ة` → `ه` | `شركة` → `شركه` |
| `ؤ` → `و`, `ئ` → `ي` | `مسؤولية` → `مسووليه`, `مسئولية` → `مسيوليه` |
| Arabic-Indic and Persian digits → ASCII | `٣٠` → `30` |
| tashkeel (diacritics) and tatweel removed | `الطَّرَفُ` → `الطرف` |
| `، ؛ ؟ ٪` → `, ; ? %` | |
| ASCII upper-case lowered | |

Every rule maps one character to one character or deletes it, so `normalize_ar_map(text)` returns `(normalised, idx)` where `idx[i]` is the original position of `normalised[i]`. Rule matches, key-fact values and spans are mapped back with `slice_original`, so users always see the **original** wording highlighted. (Deleted trailing diacritics are excluded from a span, which is intended.)

> `مسؤولية` and `مسئولية` normalise differently (`ؤ→و`, `ئ→ي`). Rule patterns therefore use an explicit variant group (`مس(?:ؤ|ئو|ؤو|وو)لي`) rather than relying on normalisation alone.

**Tokeniser / stemmer (`ar_tokens`):** normalise → tokens `[ء-ي]+ | [a-z]+ | numbers` → drop stop-words → strip a light prefix set (`ال، وال، بال، كال، فال، لل، و…`) and suffix set (`ات، ان، ين، ها، هم، هن، كم، نا، ه، ي`) while keeping ≥ 3 letters. The suffix `ون` is deliberately *not* stripped (it would turn `قانون` into `قان`). This is a deliberately simple stemmer for retrieval and classification features, not a morphological analyser.

## 6.3 Pattern authoring

Rules are written in natural spelling and compiled by `risk_ar._p()`:

1. `<MAS>` placeholders expand to the مسؤولية variant group;
2. literal spaces become `\s+` (so line breaks and double spaces don't matter);
3. the pattern is passed through `normalize_ar_pattern` (same character folding as the text, **including inside character classes**, without touching regex syntax).

Example:

```python
Rule("ar_one_sided_termination", "حق منفرد لأحد الطرفين في إنهاء العقد", "high",
     _p(r"(?:يحق|يجوز|من حق) (?:\S+ ){1,5}?(?:انهاء|فسخ|الغاء)\S*(?: \S+){0,14}? " + _TRIG),
     "…explanation…", "…recommendation…",
     unless=_MUTUAL,          # لكل من الطرفين / لأي من الطرفين …
     name_en="One-sided right to terminate", explanation_en="…", recommendation_en="…",
     legal_ref="civil_149")
```

## 6.4 Numbers, durations, money

* **Durations** (`iter_durations_ar`): digits (`30 يوماً`), number words (`ثلاثين`, `خمسة عشر`), duals (`سنتين/سنتان`, `شهرين`, `يومين`), singulars (`سنة واحدة`), attached prefixes (`وسنتين`, `بثلاثين`), and the Arabic-Indic digits. Unit and number are returned as `(30, "day")`.
* **Money:** `500,000 جنيه` / `٥٠٠٠٠٠ جنيهاً مصرياً`, also dollars/euros.
* **Percentages:** `2%`, `2 في المائة`, `2٪`.
* **Annualisation:** interest per day/week/month is converted to a yearly rate before testing the 7% cap.

## 6.5 The 28 Arabic risk rules

Severity: **H** high, **M** medium, **L** low. "Ref" is a key in `egypt_law.REFS`; every reference carries a verification status (see LEGAL_BASIS.md). Where no reference is shown the rule is a commercial-fairness flag with no specific statutory pointer.

| Rule id | Sev | What it flags | Ref |
|---|---|---|---|
| `ar_unlimited_liability` | H | liability described as unlimited / without cap | civil_217 |
| `ar_exemption_gross_fault` | H | exemption from liability "even in gross fault / fraud" | civil_217 |
| `ar_excessive_interest` | H | agreed delay interest > 7% a year (annualised) | civil_226_227 |
| `ar_one_sided_termination` | H | one party may terminate at any time / without reason (not mutual) | civil_149 |
| `ar_long_renewal_notice` | H | auto-renewal cancellable only with ≥ 60 days' notice | — |
| `ar_one_sided_modification` | H | one party may amend terms/fees unilaterally | civil_147_1 |
| `ar_broad_non_compete` | H | non-compete ≥ 2 years or worldwide / in and outside Egypt | — |
| `ar_advance_resignation` | H | signing resignation / Form 6 in advance | labour_14_2025 |
| `ar_trust_receipt` | H | trust receipt (إيصال أمانة) / blank cheque or note as security | penal_340_341 |
| `ar_sole_burden` | M | one party bears all damages and losses | civil_149 |
| `ar_penalty_clause` | M | penalty / delay-fine clause without a cap | civil_223_224 |
| `ar_compound_interest` | M | interest on interest | civil_interest_compound |
| `ar_rescission_without_notice` | M | automatic rescission without notice or court order | civil_157_158 |
| `ar_auto_renewal` | M | contract renews automatically | — |
| `ar_non_compete` | M | any non-competition undertaking | — |
| `ar_foreign_law_forum` | M | foreign governing law, court or arbitration seat | — |
| `ar_waiver_of_recourse` | M | waiver of the right to litigate / challenge | — |
| `ar_exceptional_circumstances_waiver` | M | waiver of the exceptional-circumstances doctrine | civil_147_2 |
| `ar_non_refundable` | M | non-refundable fees | — |
| `ar_remaining_term_payment` | M | payment of fees for the rest of the term on termination | civil_223_224 |
| `ar_perpetual_confidentiality` | M | confidentiality with no end date | — |
| `ar_perpetual_irrevocable_license` | M | perpetual, irrevocable licence | — |
| `ar_broad_ip_assignment` | M | assignment of all IP rights (not limited / no carve-out) | — |
| `ar_as_is_disclaimer` | M | warranties excluded ("كما هي") | — |
| `ar_unilateral_assignment` | M | one party may assign the contract without consent | — |
| `ar_arbitration` | L | arbitration clause (check seat, institution, costs) | arbitration_27_1994 |
| `ar_foreign_currency` | L | payment in foreign currency | — |
| `ar_sole_discretion` | L | decisions at one party's sole discretion | — |

Documents also get a *missing-provision* check for termination, governing law, dispute resolution and confidentiality (bilingual messages).

**How to read a legal reference.** A reference means "a lawyer should look at this provision of Egyptian law in connection with this clause", not "this clause is void". Several references are conditional. For example Civil Code Art. 149 applies only if the contract is an *adhesion contract* (عقد إذعان); Art. 217's bar on exempting from fraud/gross fault is the reason `ar_exemption_gross_fault` is high severity, but whether a given clause would be struck down is for a court.

## 6.6 Arabic Q&A

`qa_ar.py` provides: question patterns → clause types (e.g. `فسخ|انهاء|الغاء` → termination, `سداد|اتعاب|فائدة|غرامة` → payment, `نزاع|تحكيم|محكمة` → dispute resolution), a synonym map (`يدفع → سداد اتعاب فاتورة`, `نزاعات → منازعة خلاف تحكيم`), presence patterns for "is there a …?" questions, fact answers (`القانون الواجب التطبيق: القانون المصري.`, parties, date, term), and Arabic messages:

* answer prefix: `وفقاً للمادة 5: …`
* not found: `لم أجد في هذا المستند نصاً يجيب عن هذا السؤال.`
* absent clause: `لا يبدو أن هذا المستند يتضمن نصاً بشأن «عدم المنافسة».`

## 6.7 UI behaviour

* Interface toggle **English / عربي**; Arabic sets `dir="rtl"` and `lang="ar"` on the page, mirrors borders and lists, and persists the choice in `localStorage` (if available).
* Document text blocks use `dir="auto"` and `unicode-bidi: plaintext` so mixed Arabic/Latin lines render correctly.
* Findings and missing-provision messages are shown in the interface language (Arabic doc + English UI → `name_en`, `explanation_en`, …); the clause text itself is always the original.
* Compare offers only documents with the same language as the first selection.
* Layout uses CSS logical properties, so the document list, risk map, clause margins and notes mirror automatically; numbers and clause labels are isolated as left-to-right so `¶1` and `+96.5` read correctly inside Arabic text.

## 6.8 Sample documents

| File | Description | Result |
|---|---|---|
| `ar_service_v1.txt` | balanced data-analytics service contract, 15 articles, Egyptian law, Cairo Economic Court, 5% annual delay interest capped by law | 0 findings, risk 0 / Low |
| `ar_service_v2.txt` | the same deal rewritten one-sidedly, 17 articles | 21 findings, risk 96.5 / High |
| `ar_employment.txt` | employment contract with 1%/month late-salary interest, advance Form 6, blank trust receipt, 5-year worldwide non-compete | 7 findings, risk 93.2 / High |

All three are **synthetic**; company names are fictional.

## 6.9 Extending the Arabic module

* **Add a rule:** append a `Rule(...)` to `AR_RULES`, with Arabic and English text and, if relevant, a `legal_ref` key; add a test in `tests/test_arabic.py` that asserts it fires on a positive and not on a mutual/benign sentence.
* **Add a legal reference:** add a `LegalRef` to `egypt_law.REFS` with `status="background"` until someone has checked it against the current official text; update `LEGAL_BASIS.md`.
* **Improve classification:** add labelled Arabic clauses to `data/clause_training_ar.csv` (≥ 8 per class) and run `python scripts/evaluate_classifier.py --lang ar`; or fine-tune AraBERT with `scripts/train_transformer.py --lang ar`.
* **Add Gulf/Levant variants:** copy `risk_ar.py`, swap the references, and register a new `lang`/jurisdiction code in `pipeline.py` and `egypt_law.py`.


# Legal basis and verification status

**Read this before relying on any Egyptian-law reference shown by LDIS.**

LDIS attaches a *pointer* to Egyptian law to some Arabic risk findings (field `legal_reference`, shown in the UI as "السند القانوني (يُراجع مع محامٍ مرخص)"). A pointer means: *a lawyer should look at this provision in connection with this clause*. It does **not** mean the clause is void, unlawful or unenforceable, and the summaries below are short paraphrases, not quotations of the statutes.

The author of this module is not a lawyer. References were assembled in December 2026 from general knowledge plus a handful of web sources. Each reference in `ldis/egypt_law.py` carries a `status`:

* **source-checked** — the specific point was confirmed in a web source during development (listed below). A web article is not an official gazette; still confirm against the current official text.
* **background** — written from general knowledge of the Civil Code and **not re-verified**. Treat as unconfirmed.

Laws change. For example the Labour Law was replaced by **Law No. 14 of 2025**. Always check the *current* text and case law.

## Register of references

| Key | Reference (as shown) | Point relied on | Status |
|---|---|---|---|
| `civil_226_227` | Civil Code Arts. 226–227 (interest) | agreed delay interest may not exceed **7%**; a higher rate is reduced; legal interest 4% civil / 5% commercial; banking operations excluded | **source-checked** |
| `penal_340_341` | Penal Code Arts. 340–341 | misappropriating items entrusted under a trust contract = breach of trust (Art. 341); misuse of a blank-signed paper (Art. 340) | **source-checked** |
| `civil_217` | Civil Code Art. 217 | the last paragraph voids clauses exempting from liability for **unlawful acts (tort)**; the page consulted also states that exemption from *contractual* liability is generally permitted | **source-checked** for the tort point; the **fraud / gross-fault carve-out for contractual exemption is background** |
| `labour_14_2025` | Labour Law No. 14 of 2025 | the current labour law; non-competes are judged on proportionality (time, place, activity, legitimate interest) | **source-checked** for existence and general non-compete approach; article-level details **not verified** |
| `civil_147_1` | Civil Code Art. 147(1) | the contract binds the parties; changed only by agreement or as the law provides | background |
| `civil_147_2` | Civil Code Art. 147(2) | exceptional-circumstances (hardship) doctrine; contrary agreement void | background |
| `civil_149` | Civil Code Art. 149 | adhesion contracts: judge may modify or relieve arbitrary terms | background |
| `civil_157_158` | Civil Code Arts. 157–158 | rescission; formal notice and court order, express rescission clause | background |
| `civil_223_224` | Civil Code Arts. 223–224 | penalty clause; reduction when no harm or exaggerated | background |
| `civil_interest_compound` | Civil Code interest rules | restrictions on interest on interest | background |
| `arbitration_27_1994` | Arbitration Law No. 27 of 1994 | arbitration framework; CRCICA | background |

**Deliberately not cited:** the article on employee non-competes. The source consulted (Clyde & Co, *Non-competes in Egypt*, 2026) described the principle but gave no article number, so none is asserted.

## How references are used in the code

* `ldis/egypt_law.py` — `REFS`, `ref_label(key)`.
* `ldis/risk_ar.py` — each rule's `legal_ref` key.
* The finding's `legal_reference` string is `"<Arabic label> — <English label>"`; the *status* is in the registry and in this document, not in the string, because the UI line already tells the user to verify with a licensed lawyer.

### Relevance caveats per rule

| Rule | Caveat |
|---|---|
| `ar_one_sided_termination`, `ar_sole_burden` → Art. 149 | applies only if the contract is an adhesion contract (عقد إذعان); a negotiated B2B contract may not qualify |
| `ar_exemption_gross_fault` → Art. 217 | the rule is high-severity because contractual exemption for fraud / gross fault is widely treated as ineffective in Egyptian law (**background, unverified**) |
| `ar_excessive_interest` → Arts. 226–227 | cap applies to agreed *delay* interest; banking operations are excluded, so a bank loan at a higher rate would be a false positive |
| `ar_trust_receipt` → Arts. 340–341 | criminal exposure depends on how the paper is used; the rule flags the practice, not a violation |
| `ar_advance_resignation` → Law 14/2025 | the flag reflects the general principle that employee protections cannot be waived; verify the specific article in the current law |
| `ar_waiver_of_recourse` | no reference given: whether a waiver of court access is effective is for counsel |

## Process to verify or update a reference

1. Open the current official text (e.g. the Official Gazette / Ministry of Justice portal, or a reputable legal database) and read the article **and** recent Court of Cassation (محكمة النقض) rulings.
2. Check the article number, wording and effective date.
3. Edit `LegalRef.summary_en`/`ar`/`en` if needed and set `status="source-checked (<where, date>)"`.
4. Add the source below and a test if behaviour changes.

## Sources consulted (December 2026)

* Andersen Egypt — *Interest exceeding 7%* (7% cap on agreed delay interest; legal rates): https://eg.andersen.com/interest-exceeding-7-percentage/
* Mohamah.net — Penal Code Art. 341 (breach of trust) and Art. 340 (altering a signed blank document): https://www.mohamah.net/law/?p=160086
* Mohamah.net — Civil Code Art. 217 (exemption clauses; tort exemption void, contractual exemption permitted): https://www.mohamah.net/law/?p=116925
* Manshurat — the new Labour Law (Law 14 of 2025): https://manshurat.org/node/76602
* Clyde & Co — *Non-competes in Egypt* (2026): https://www.clydeco.com/en/insights/2026/09/non-competes-in-egypt

Two further pages (lawyeregypt.net, tamimi.com) could not be retrieved and nothing in LDIS relies on them.


# 7. Developer guide

## 7.1 Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                      # 85 tests, ~4 s
python -m ldis train           # (re)train both classifiers; also done automatically on first use
python -m ldis serve --debug
```

Python 3.12+ (developed on 3.13). The default install needs no network at run time.

## 7.2 Repository layout

```
ldis/            application package (see chapter 2)
  templates/index.html   single-file bilingual SPA (no build step)
data/
  clause_training.csv        105 English labelled clauses
  clause_training_ar.csv     124 Arabic labelled clauses
  sample_contracts/          msa_v1/v2 (EN), ar_service_v1/v2, ar_employment (AR)
scripts/
  evaluate_classifier.py [--lang ar]    cross-validation report
  train_transformer.py   [--lang ar]    fine-tune Legal-BERT / AraBERT
tests/                   pytest suite (EN, AR, API)
docs/                    this documentation
models/                  cached classifiers (generated, git-ignored)
store/                   persisted uploads (generated, git-ignored)
```

## 7.3 Testing

| File | Covers |
|---|---|
| `test_segmentation.py` | numbering styles, run-in headings, fallbacks, signature trimming |
| `test_classifier_and_risk.py` | classifier, heading prior, every English rule (positive and negative cases), scoring |
| `test_qa_summary_compare.py` | key facts, QA routing and refusals, LLM path (fake client), comparison |
| `test_arabic.py` | language detection, normalisation and index maps, Arabic durations/values, segmentation, classifier, 28 rules on the samples, span mapping, interest annualisation, key facts, Q&A, comparison, mixed-language refusal, encodings, PDF visual-order repair, Unicode file names, API, UI strings |
| `test_api.py` | endpoints, upload validation, error codes, samples |

Conventions: tests use the real pipeline and the bundled samples; session-scoped fixtures in `conftest.py` avoid retraining per test. The LLM path is tested with a fake client object; Transformer/embedding paths are not tested (no torch in CI by default).

## 7.4 Recipes

### Add an English risk rule

```python
# ldis/risk.py
Rule("exclusive_dealing", "Exclusive dealing", "medium",
     _c(r"\bexclusive(?:ly)?\s+(?:supplier|provider|distributor)\b"),
     "Locks you into one counterparty.", "Seek a termination right or minimum-volume escape.",
     unless=_c(r"\bmutual\b"))
```
Add a positive and a negative test; run `pytest -q tests/test_classifier_and_risk.py`.

### Add an Arabic risk rule

See chapter 6.9. Remember: patterns use normalised spelling rules (write naturally; `_p()` normalises), literal spaces mean `\s+`, and use `<MAS>` for مسؤولية variants.

### Add a clause type

1. Add ≥ 8 labelled rows per language to the CSVs.
2. Add the label to `LABELS` in `clause_classifier.py` and to the heading tables.
3. Add UI names (`CT_AR` in `index.html`, `TYPE_NAMES` in `qa_ar.py`) and Q&A hints/presence patterns in `qa.py`/`qa_ar.py`.
4. `python -m ldis train && python scripts/evaluate_classifier.py [--lang ar]`.

### Add a language

Create `segmentation_<xx>.py`, normaliser and tokeniser in `lang.py`, `risk_<xx>.py`, key-info module and Q&A pack; extend `detect_language`, the dispatch in `segmentation.py`, `risk.py`, `summarizer.py`, `qa.py`, `compare.py`, and `pipeline._classify`; add training CSV, samples and tests. Arabic is the template.

### Plug in a fine-tuned Transformer

```bash
pip install -r requirements-transformers.txt
python scripts/train_transformer.py --lang ar --epochs 8          # → models/arabert-clauses
export LDIS_CLASSIFIER_MODEL_AR=models/arabert-clauses LDIS_BACKEND=auto
python -m ldis capabilities
```

The model's label names must match the 15 labels. The training script holds out `--test-size` for a report; do not use it as a benchmark on seed data.

## 7.5 Code conventions

* Plain dataclasses and functions; no hidden global state besides compiled regexes and cached models.
* Lazy imports for anything heavy (`transformers`, `sentence_transformers`, `anthropic`, `risk_ar`).
* **Never match Arabic on raw text.** Normalise, match, then map spans back with the index map.
* Public output never contains tracebacks; the API returns `{"error": …}`.
* Keep rule messages short, concrete and neutral about which party benefits.

## 7.6 Design decisions worth knowing

| Decision | Reason |
|---|---|
| Rules + classical ML by default | auditable, offline, no labelled risk corpus needed |
| Heading prior over a bigger model | contracts are structured; headings are the strongest cheap signal |
| Normalise copy, keep original | users must see their own spelling; spans must be exact |
| Separate Arabic classifier, not a multilingual one | tiny data; script-specific tokenisation; keeps English results unchanged |
| Refuse cross-language comparison | alignment would be meaningless and misleading |
| Legal references carry a status | avoid presenting unverified law as fact |
| `ar_*` rule ids | prevents collisions and makes the language of a finding obvious in logs |

## 7.7 Known sharp edges

* `HybridVectorizer` picks Arabic vs English mode from the training texts at `fit`; mixed corpora should be split first.
* `normalize_ar` folds `ة→ه`, so `مدة` and `مده` are the same token (good) but also `ماده`/`مادة` (fine) and, rarely, unrelated words.
* English rules may fire on English defined terms inside Arabic contracts only if routed as English; Arabic documents use only Arabic rules.
* The PDF visual-order repair is a heuristic; DOCX or TXT input is far more reliable.


# 8. Deployment and operations

## 8.1 Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `LDIS_BACKEND` | `auto` | `classical` · `auto` · `transformer` (fail if models missing) |
| `LDIS_DATA_DIR` | `<repo>/data` | training CSVs and sample contracts |
| `LDIS_MODEL_DIR` | `<repo>/models` | classifier cache |
| `LDIS_STORE_DIR` | `<repo>/store` | persisted uploads (JSON) |
| `LDIS_MAX_UPLOAD_MB` | `20` | upload limit (HTTP 413 above it) |
| `LDIS_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | English dense retrieval |
| `LDIS_EMBED_MODEL_MULTILINGUAL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Arabic dense retrieval |
| `LDIS_CLASSIFIER_MODEL` | *(empty)* | fine-tuned English classifier (path / hub id) |
| `LDIS_CLASSIFIER_MODEL_AR` | *(empty)* | fine-tuned Arabic classifier (e.g. AraBERT) |
| `LDIS_SUMMARIZER_MODEL` | `facebook/bart-large-cnn` | English abstractive summariser |
| `LDIS_SUMMARIZER_MODEL_AR` | `csebuetnlp/mT5_multilingual_XLSum` | Arabic abstractive summariser |
| `LDIS_LLM_MODEL` | `claude-sonnet-5-5` | model used for grounded Q&A / executive summary |
| `ANTHROPIC_API_KEY` | *(unset)* | enables the LLM path (plus the `anthropic` package) |

## 8.2 Run modes

**Development:** `python -m ldis serve --debug` (Flask dev server).

**Production:**

```bash
gunicorn -b 0.0.0.0:8000 -w 2 --timeout 120 "ldis.api:create_app()"
```

**Docker:**

```bash
docker build -t ldis .
docker run -p 8000:8000 -v ldis-store:/app/store -e LDIS_BACKEND=classical ldis
```

The Dockerfile installs core requirements and runs `python -m ldis train` at build time (both languages). To bake in Transformer / LLM extras uncomment the `requirements-transformers.txt` lines (large image; pre-download Hugging Face models or mount a cache volume).

## 8.3 Resources

* Classical mode (measured on the build machine, CPU only): about 160 MB peak RSS; start-up ≈ 1.3 s when cached classifiers exist (a few seconds more when they must be trained); analysing a 4,500-character Arabic contract took ≈ 0.15 s and a synthetic 60-article, 14,000-character contract ≈ 0.23 s. Treat these as indicative, not a benchmark.
* Transformer mode: not measured here. As a rough expectation, base-size models need a few GB of RAM and make first requests slower (model download/load); a GPU is optional.

## 8.4 Security

LDIS is a prototype; harden before exposing it.

| Risk | Mitigation |
|---|---|
| **No authentication / authorisation** | put it behind a reverse proxy with SSO/basic auth, or add Flask auth; document ids are short random-looking hashes, not secrets |
| **Confidential contracts at rest** | `store/` holds raw text unencrypted; disable by running without a store, use an encrypted volume, add a retention job |
| **Transport** | terminate TLS at the proxy |
| **LLM data flow** | with `ANTHROPIC_API_KEY` set, retrieved clause text is sent to the Anthropic API; use `LDIS_BACKEND=classical` for fully offline operation |
| **Upload abuse** | size limit, extension allow-list, file names sanitised (Unicode kept, path separators and control characters removed), no file is executed |
| **Logs** | errors are logged server-side without document contents; keep it that way |
| **Multi-tenant use** | the registry is global; add per-user namespaces before sharing an instance |

## 8.5 Operations checklist

* `GET /api/health` for liveness and active backends; `notes` shows skipped optional components.
* Back up `store/` (and `models/` if you fine-tuned models).
* After editing training data the cached classifier is retrained automatically on the next start if the CSV is newer than `models/*.joblib`; `python -m ldis train` does it explicitly (useful in Docker builds).
* Pin library versions in your own lock file for reproducibility.
* Monitor memory when enabling Transformers; use `-w 1` if models are large.

## 8.6 Upgrading

1. Pull the new code. 2. `pip install -r requirements.txt`. 3. `python -m ldis train` (stale caches are also retrained automatically when the CSV is newer, but not when only the code or scikit-learn version changed; an unreadable cache is retrained). 4. Run `pytest -q`. 5. Restart workers.


# 9. Limitations, evaluation and roadmap

## 9.1 What has been validated

| Area | Evidence |
|---|---|
| Code correctness (classical pipeline, API, UI logic) | 85 automated tests passing; Arabic and English samples analysed end to end; UI loaded in headless Chromium with no JavaScript errors and screenshots reviewed (RTL layout, bilingual findings, compare view) |
| English clause classifier | 5-fold CV on 105 synthetic examples: 66.7% accuracy, 0.664 macro-F1 |
| Arabic clause classifier | 5-fold CV on 124 synthetic examples: 64.5% accuracy, 0.640 macro-F1 |
| Risk rules | positive/negative unit tests; behaviour on five synthetic contracts (balanced contracts → 0 findings; one-sided contracts → expected findings) |
| Q&A | regression tests on both languages (routing to the right clause, absence answers, off-topic refusal) |

## 9.2 What has **not** been validated

* **Real-world accuracy.** All training data and sample contracts are synthetic and written by the developer. No benchmark (e.g. CUAD, ContractNLI, or an Egyptian corpus) has been run. Expect false positives and false negatives on real contracts, especially unusual drafting.
* **Transformer, dense-embedding, abstractive and live-LLM code paths** were written against public library APIs but never executed (no torch or network in the build environment). Only the LLM path is unit-tested, with a fake client.
* **Egyptian-law references**: four are source-checked at a basic level, the rest are background knowledge and unverified (LEGAL_BASIS.md). No Egyptian lawyer has reviewed the rule set.
* **Arabic PDFs.** The visual-order repair is a heuristic tested on a simulated reversal, not on real extractor output from diverse PDFs.
* **Scale and concurrency.** Not load-tested (only single-request timings were measured, see Deployment); the registry is in-process.

## 9.3 Known limitations

1. **Rules are lexical.** Paraphrases that avoid the trigger words are missed; negations ("the provider shall *not* be entitled to terminate at any time") can be misread; some mutual-right phrasings may not be recognised and will be flagged anyway.
2. **No party awareness.** A clause is "risky" in the abstract; LDIS does not know which party you are.
3. **Single-clause view.** Cross-clause logic (a cap in clause 10 overridden in clause 14, defined terms, schedules, annexes) is not reasoned about.
4. **Extractive answers** return the best sentence(s) of one clause; multi-clause reasoning needs generative mode.
5. **Arabic dialect and drafting variety.** Egyptian colloquial text, heavy OCR noise, or atypical numbering will degrade segmentation and classification.
6. **Arabic stemmer is light**, so rare inflections may not match retrieval terms (character n-grams mitigate this).
7. **Interest and period parsing** handles common forms; unusual phrasing (e.g. interest "per quarter") may not be annualised.
8. **Dates** are extracted as written (Gregorian); Hijri dates are not converted.
9. **Comparison** needs two documents in the same language; translations of the same contract cannot be compared.
10. **Scores are heuristics**, not probabilities.

## 9.4 Responsible use

* The tool does not provide legal advice and must not be the sole basis for signing, declining or litigating anything.
* Always read the highlighted clause and the supporting text; check legal references with a qualified Egyptian lawyer.
* Contracts are confidential: review the security notes before uploading real documents, particularly with the LLM option on.

## 9.5 Roadmap

| Priority | Item |
|---|---|
| High | Evaluate on a public contract corpus (CUAD for English) and an annotated Arabic set built with Egyptian lawyers; report per-rule precision/recall |
| High | Lawyer review of the Arabic rules and verification of every `background` reference against the official text |
| High | Run and harden the Transformer paths (Legal-BERT, AraBERT, multilingual embeddings, mT5) in a GPU/CI environment |
| Medium | Party-aware risk ("I am the provider / the client") that flips severities |
| Medium | Cross-clause reasoning and defined-term resolution; schedules and annexes |
| Medium | Supervised risk model as a second opinion next to the rules |
| Medium | OCR pipeline for scanned Arabic PDFs (Tesseract `ara`) built in |
| Medium | Authentication, per-user workspaces, encrypted storage, audit log |
| Low | Export a review report (DOCX/PDF) with findings and legal pointers |
| Low | Additional jurisdictions (UAE, KSA) as separate rule packs; Hijri date handling |

## 9.6 Glossary

| Term | Meaning |
|---|---|
| Clause | one article / numbered provision of a contract |
| Risk finding | a rule hit: text span + reason + recommendation (+ legal pointer) |
| Noisy-OR | combines independent risks as `1 − ∏(1 − pᵢ)` |
| TextRank | graph-based extractive summarisation (PageRank over sentence similarity) |
| TF-IDF | term-frequency × inverse-document-frequency vector representation |
| Heading prior | label inferred from a clause heading, blended with the model |
| Adhesion contract (عقد إذعان) | standard-form contract whose terms one side must accept as drafted |
| Trust receipt (إيصال أمانة) | document acknowledging receipt of a thing/amount to be returned or used as agreed; misuse can be breach of trust |
| Express rescission clause (شرط فاسخ صريح) | clause under which the contract is rescinded on breach without a court order |
| CRCICA | Cairo Regional Centre for International Commercial Arbitration |
