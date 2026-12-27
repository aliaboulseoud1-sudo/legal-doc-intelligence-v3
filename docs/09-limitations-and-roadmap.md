# 9. Limitations, evaluation and roadmap

> Update: the English classifier is now trained on CUAD (see the project README). English figures below that mention 105 examples describe the old seed model.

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
* **Egyptian-law references**: four are source-checked at a basic level, the rest are background knowledge and unverified ([LEGAL_BASIS.md](LEGAL_BASIS.md)). No Egyptian lawyer has reviewed the rule set.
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
