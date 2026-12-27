# Legal Document Intelligence System (LDIS)

**English + Arabic (Egyptian law).** Full documentation: [`docs/`](docs/README.md) · Arabic/Egyptian module: [`docs/06-arabic-egyptian-law.md`](docs/06-arabic-egyptian-law.md) · legal references and their verification status: [`docs/LEGAL_BASIS.md`](docs/LEGAL_BASIS.md)

An NLP application that reads contracts and legal documents and:

| Capability | How it works |
|---|---|
| **Clause extraction** | Rule-based segmenter for numbered / headed / run-in-heading contracts (`1.`, `3.2`, `Article IV`, `10.1 Governing Law. ...`), with a paragraph fallback. |
| **Clause classification** | 15 clause types. Default: TF-IDF (word + character n-grams) + logistic regression, blended with a section-heading prior. Optional: fine-tuned **Legal-BERT** (Transformer). |
| **Risk detection** | 22 transparent English rules + **28 Arabic rules with Egyptian-law pointers** (delay-interest cap, exemption from gross fault, trust receipts, advance resignation / Form 6, exceptional-circumstances waiver, …). Each finding returns the **exact text span**, a plain-language reason and a suggested mitigation. Clause score = noisy-OR of severities; document score also penalises missing core clauses. |
| **Summaries** | Key-fact extraction (parties, dates, term, payment, governing law, cap) + TextRank extractive summary (always available), optional abstractive (BART) and LLM summaries. |
| **Q&A** | Hybrid retrieval (TF-IDF, optionally fused with dense embeddings) → clause-type routing → answer with **clause citations**. Says "not found" / "no such clause" instead of guessing. Optional grounded LLM generation that only sees retrieved clauses. |
| **Comparison** | One-to-one clause alignment (moved/renumbered clauses are matched), word-level diff, changed money / % / durations, new and resolved risks, risk delta, key-term differences. |
| **Arabic (Egyptian legal)** | Auto-detected per document. Arabic normalisation with exact span mapping back to the original spelling, article segmentation (`المادة (n)`, ordinal words), Arabic classifier, key facts, Q&A and comparison in Arabic; right-to-left bilingual UI (EN / عربي). See [docs/06](docs/06-arabic-egyptian-law.md). |
| **Interfaces** | Web UI (English / Arabic, RTL), REST API, CLI. |

> **Not legal advice.** Output is automated decision support. Risk flags describe language that is *commonly* unfavourable to the party bound by it; whether it matters depends on which side you are on. Have a lawyer review anything important.

## English classifier trained on real contracts (CUAD)

The English clause classifier now ships pre-trained on **11,232 clauses from 510 real contracts** (`models/clause_clf_en_cuad.joblib`).
Full report: `models/metrics_en.json`.

| Held-out test (2,254 clauses from unseen contracts) | |
|---|---|
| Accuracy | **81.3%** (old seed model on the same test set: 54.4%) |
| Macro-F1 | 0.73 |
| Train accuracy / gap | 85.0% / 3.8 points |
| Expert-labelled clauses only | 88.1% |
| Heading-labelled clauses only | 73.7% |

Model: word + character TF-IDF, chi-square selection of 8,000 features, logistic regression (C=0.7).

```bash
git clone https://github.com/TheAtticusProject/cuad && unzip cuad/data.zip -d cuad
python scripts/build_dataset_en.py --cuad cuad/CUADv1.json
python scripts/train_en.py
```

Limits: `scope_of_services` has only 79 examples and is not learned by the model (it relies on the section-heading prior).
Part of the labels come from section headings and are noisy. The Arabic classifier is unchanged.
Set `LDIS_PASSWORD` to protect the web UI and API with a password (use HTTPS when deploying).

Data: CUAD v1 by The Atticus Project (https://www.atticusprojectai.org/cuad), CC BY 4.0. Clauses were extracted,
relabelled into this project's types and cleaned by `scripts/build_dataset_en.py`.

## OCR (scanned PDFs and images)

Scanned PDF pages and `.png .jpg .jpeg .tif .tiff .bmp` files are read automatically with Tesseract (Arabic + English).
Install the program first: Windows from https://github.com/UB-Mannheim/tesseract/wiki (tick **Arabic**),
Linux `apt install tesseract-ocr tesseract-ocr-ara`. Set `TESSERACT_CMD` if it is not found.
OCR text can contain mistakes, especially on photos or poor scans, so the app shows a warning. Limit: 30 pages.

## Quick start

```bash
pip install -r requirements.txt
python -m ldis serve            # http://127.0.0.1:8000  (click "Load samples")
```

```bash
python -m ldis analyze data/sample_contracts/msa_v2.txt
python -m ldis ask     data/sample_contracts/msa_v2.txt "Can the provider change the fees?"
python -m ldis compare data/sample_contracts/msa_v1.txt data/sample_contracts/msa_v2.txt
python -m ldis analyze data/sample_contracts/ar_service_v2.txt          # Arabic / Egyptian-law contract
python -m ldis ask     data/sample_contracts/ar_service_v2.txt "ما القانون الواجب التطبيق؟"
python -m ldis compare data/sample_contracts/ar_service_v1.txt data/sample_contracts/ar_service_v2.txt
python -m ldis capabilities     # which Transformer / LLM backends are active
pytest -q                       # 85 tests (27 Arabic)
```

Supported inputs: `.txt`, `.md`, `.docx`, `.pdf` (scanned pages are read with OCR) and images.

## Architecture

```
file / text ─► ingestion ─► segmentation ─► classification ─► risk rules ─► analysis (JSON)
                                                │                              │
                         heading prior ◄────────┘                ┌─────────────┼───────────────┐
                                                              summary        Q&A           comparison
                                                         (TextRank/BART/LLM) (retrieval+LLM) (align+diff)
```

```
ldis/
  ingestion.py        PDF/DOCX/TXT -> text           segmentation.py   text -> clauses
  clause_classifier.py  TF-IDF+LogReg + heading prior    risk.py       explainable rules + scoring
  summarizer.py       key facts + TextRank            qa.py           retrieval, routing, answers
  compare.py          alignment + diff                backends.py     Transformer / embeddings / LLM (lazy)
  pipeline.py         orchestration + registry        api.py, cli.py, templates/index.html
  lang.py, segmentation_ar.py, risk_ar.py, keyinfo_ar.py, qa_ar.py, egypt_law.py   Arabic / Egyptian-law support
scripts/  evaluate_classifier.py, train_transformer.py
data/     clause_training.csv, clause_training_ar.csv, sample_contracts/ (2 English, 3 Arabic)
tests/    85 tests (segmentation, classifier, risk, QA, summary, compare, API, Arabic)
docs/     full documentation (overview, architecture, user/API/developer guides, NLP, Arabic module, legal basis, deployment, limitations)
```

### REST API

| Method & path | Purpose |
|---|---|
| `POST /api/documents` | multipart `file` **or** JSON `{name, text}` → full analysis |
| `GET /api/documents`, `GET/DELETE /api/documents/<id>` | list / fetch / delete |
| `POST /api/documents/<id>/ask` | `{question, mode: auto\|extractive\|generative, top_k}` |
| `POST /api/documents/<id>/summary` | `{mode: extractive\|abstractive\|llm}` |
| `POST /api/compare` | `{doc_a, doc_b}` |
| `POST /api/samples`, `GET /api/health` | load samples / backend status |

## Deep Learning, Transformers and Generative AI

The system runs fully offline with classical NLP. The deep-learning components are **optional, lazily imported** and switched on automatically (`LDIS_BACKEND=auto`, the default) when installed:

```bash
pip install -r requirements-transformers.txt
```

| Component | Enabled by | Setting |
|---|---|---|
| Dense semantic retrieval (Sentence-Transformers) | package installed | `LDIS_EMBED_MODEL` |
| Fine-tuned Transformer clause classifier | `LDIS_CLASSIFIER_MODEL=<path or hub id>` | train with `scripts/train_transformer.py` (Legal-BERT) |
| Abstractive summary (BART) | package installed | `LDIS_SUMMARIZER_MODEL` |
| Grounded generative Q&A + executive summary (LLM) | `ANTHROPIC_API_KEY` + `anthropic` package | `LDIS_LLM_MODEL` |

`LDIS_BACKEND=classical` forces the lightweight path; `transformer` fails loudly if a model is unavailable. Generative answers are **grounded**: the LLM receives only the retrieved clauses, must cite clause numbers, and must reply "Not found" otherwise. If the LLM call fails, Q&A falls back to extractive mode and says so.

## Explainability

* Risk findings show the triggering span (highlighted in the UI), why it matters, and what to negotiate.
* Classifier predictions list the words that drove them; heading-based overrides are labelled `heading-prior`.
* Q&A returns the supporting clauses with relevance scores; summaries are extractive (verbatim sentences) by default.
* Missing-clause warnings state that absence is inferred from keyword/classification checks.

## Evaluation & honest limitations

* **Classifier**: see "English classifier trained on real contracts" above. Arabic is still a seed model: 5-fold CV on 124 synthetic examples gives 65% / 0.64 macro-F1.
* **Transformer / LLM / dense-embedding code paths were written against the public library APIs but not executed in the build environment** (no torch, no network there). The LLM path is unit-tested with a fake client; the others are not. Expect to debug first-run issues.
* **Egyptian-law references are pointers, not legal advice.** Four are source-checked at a basic level; the rest are unverified background knowledge and no Egyptian lawyer has reviewed the Arabic rules (see `docs/LEGAL_BASIS.md`). Arabic PDF extraction is best effort; DOCX/TXT are reliable.
* **Risk rules are heuristics** tuned on synthetic sample contracts and unit tests. They have not been validated against real-world contract sets; expect false positives/negatives and add rules in `ldis/risk.py`.
* The extractive Q&A returns the best matching sentence(s), not reasoning across several clauses; use generative mode for that.
* Sample contracts are synthetic. Documents are stored unencrypted as JSON in `store/` (disable by passing no store dir); don't deploy publicly without authentication, HTTPS and a retention policy.

## Docker

```bash
docker build -t ldis . && docker run -p 8000:8000 ldis
```

## Extending

* **New risk rule**: add a `Rule(...)` in `ldis/risk.py` and a test in `tests/test_classifier_and_risk.py`.
* **New clause type**: add labelled rows to `data/clause_training.csv`, add it to `LABELS` / `HEADING_RULES`, then `python -m ldis train`.
