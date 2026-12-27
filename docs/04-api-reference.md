# 4. REST API reference

Base URL: `http://<host>:8000`. All bodies are JSON (UTF-8) except file upload (`multipart/form-data`). Errors are always `{"error": "<message>"}` with the status codes below.

| Status | When |
|---|---|
| 400 | invalid input: empty text/question, unsupported file type, no analysable text, comparing a document with itself, **comparing documents of different languages**, unknown `mode` |
| 404 | unknown `doc_id` |
| 413 | upload larger than `LDIS_MAX_UPLOAD_MB` (default 20) |
| 501 | requested summary mode not available (no abstractive model / no LLM) |
| 500 | unexpected error (logged server-side; details are not leaked) |

There is **no authentication** built in; see [Deployment](08-deployment.md#security).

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
