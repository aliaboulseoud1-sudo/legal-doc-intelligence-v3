# 5. NLP and machine-learning details

This chapter explains each algorithm well enough to reproduce or change it. Arabic-specific behaviour is summarised here and detailed in [chapter 6](06-arabic-egyptian-law.md).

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

Rules can show *exactly which words* triggered a finding and *why that matters*, they are auditable by lawyers, and they need no labelled risk data. A supervised risk model (e.g. trained on CUAD) could be added as a second opinion — see the [roadmap](09-limitations-and-roadmap.md).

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
