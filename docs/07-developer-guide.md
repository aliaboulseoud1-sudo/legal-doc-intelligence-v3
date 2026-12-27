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

See [chapter 6.9](06-arabic-egyptian-law.md#69-extending-the-arabic-module). Remember: patterns use normalised spelling rules (write naturally; `_p()` normalises), literal spaces mean `\s+`, and use `<MAS>` for مسؤولية variants.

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
