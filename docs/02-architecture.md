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
