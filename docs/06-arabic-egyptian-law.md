# 6. Arabic and Egyptian-law module

This chapter documents how LDIS handles Arabic contracts and how it ties findings to Egyptian law. Read [LEGAL_BASIS.md](LEGAL_BASIS.md) alongside it: it states which legal references were checked against a source and which were not.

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
