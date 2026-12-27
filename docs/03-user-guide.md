# 3. User guide

## 3.1 Install and run

```bash
cd legal-doc-intelligence
pip install -r requirements.txt
python -m ldis serve          # http://127.0.0.1:8000
```

Optional extras (Transformers, embeddings, LLM): `pip install -r requirements-transformers.txt` (see [Deployment](08-deployment.md)).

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
