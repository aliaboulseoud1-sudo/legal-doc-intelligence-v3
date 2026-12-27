"""Arabic / Egyptian-law support: normalisation, segmentation, classifier, risk rules, key info, Q&A, compare, API."""
import io

import pytest

from conftest import SAMPLES
from ldis.ingestion import load_bytes, load_document
from ldis.lang import detect_language, normalize_ar, normalize_ar_map, slice_original
from ldis.risk import detect_risks
from ldis.segmentation import segment
from ldis.textutils import extract_values, iter_durations_ar, split_sentences


@pytest.fixture(scope="session")
def ar1(analyzer):
    return analyzer.analyze(load_document(SAMPLES / "ar_service_v1.txt"))


@pytest.fixture(scope="session")
def ar2(analyzer):
    return analyzer.analyze(load_document(SAMPLES / "ar_service_v2.txt"))


@pytest.fixture(scope="session")
def aremp(analyzer):
    return analyzer.analyze(load_document(SAMPLES / "ar_employment.txt"))


def rule_ids(doc):
    return {f.rule_id for c in doc.clauses for f in c.findings}


# ------------------------------------------------------------------ language & normalisation
def test_language_detection():
    assert detect_language("هذا عقد خدمات") == "ar"
    assert detect_language("This is a services agreement") == "en"
    assert detect_language("عقد Master Services Agreement بين الطرفين والشركة") == "ar"


def test_normalisation_folds_variants_and_maps_back():
    assert normalize_ar("إِلْتِزَام الأطراف") == normalize_ar("التزام الاطراف")
    assert normalize_ar("مدرسة") == "مدرسه"
    assert normalize_ar("٣٠ يوماً") == "30 يوما"
    text = "يلتزم الطَّرَفُ الأوَّل بالسداد"
    norm, idx = normalize_ar_map(text)
    s = norm.index("الطرف")
    assert slice_original(text, idx, s, s + 5) == "الطَّرَف"


def test_arabic_durations_and_values():
    d = list(iter_durations_ar(normalize_ar("خلال ثلاثين (30) يوماً وسنتين وسنة واحدة و15 يوما")))
    assert (30, "day") in d and (2, "year") in d and (1, "year") in d and (15, "day") in d
    vals = extract_values("بفائدة 2% شهرياً ومبلغ 500000 جنيه")
    assert "2%" in vals or any("2" in v for v in vals)


def test_arabic_sentence_split():
    assert len(split_sentences("يلتزم الطرف الأول بالتسليم. ويلتزم الثاني بالسداد؛ وإلا فلا؟")) >= 2


# ------------------------------------------------------------------ segmentation
def test_arabic_segmentation_articles():
    c = segment(load_document(SAMPLES / "ar_service_v2.txt").text)
    assert len(c) == 18
    assert c[0].heading == "الديباجة"
    assert [x.number for x in c[1:4]] == ["1", "2", "3"]
    assert any("الأتعاب" in x.heading for x in c)
    assert len(segment(load_document(SAMPLES / "ar_employment.txt").text)) == 9


def test_arabic_ordinal_word_articles():
    body = " يلتزم الطرف الأول بتنفيذ الالتزامات المنصوص عليها في هذا العقد وفقاً للأصول المهنية المتعارف عليها."
    txt = ("المادة الأولى: التعريفات\n" + body + "\nالمادة الثانية عشرة: السرية\n" + body +
           "\nالمادة الحادية والعشرون: الفسخ\n" + body)
    assert [(c.number, c.heading) for c in segment(txt)] == [("1", "التعريفات"), ("12", "السرية"), ("21", "الفسخ")]


# ------------------------------------------------------------------ classifier
def test_arabic_classifier_types(ar2):
    by_num = {c.clause.number: c.clause_type.label for c in ar2.clauses}
    assert by_num["5"] == "termination"
    assert by_num["12"] == "governing_law"
    assert by_num["13"] == "dispute_resolution"
    assert by_num["10"] == "limitation_of_liability"
    assert {c.clause_type.source for c in ar2.clauses} <= {"tfidf-logreg-ar", "tfidf-logreg-ar+heading", "heading-prior"}


# ------------------------------------------------------------------ risk rules
def test_balanced_arabic_contract_is_clean(ar1):
    assert not rule_ids(ar1)
    assert ar1.risk.level == "Low" and ar1.risk.score < 10


EXPECTED_V2 = {
    "ar_excessive_interest", "ar_non_refundable", "ar_one_sided_termination", "ar_rescission_without_notice",
    "ar_unlimited_liability", "ar_exemption_gross_fault", "ar_exceptional_circumstances_waiver", "ar_foreign_law_forum",
    "ar_waiver_of_recourse", "ar_one_sided_modification", "ar_broad_non_compete", "ar_trust_receipt",
    "ar_perpetual_confidentiality", "ar_broad_ip_assignment", "ar_as_is_disclaimer", "ar_unilateral_assignment",
}


def test_risky_arabic_contract_hits_egyptian_rules(ar2):
    missing = EXPECTED_V2 - rule_ids(ar2)
    assert not missing, missing
    assert ar2.risk.level == "High"


def test_employment_rules(aremp):
    ids = rule_ids(aremp)
    assert {"ar_advance_resignation", "ar_trust_receipt", "ar_broad_non_compete", "ar_one_sided_termination"} <= ids
    ref = {f.rule_id: f.legal_reference for c in aremp.clauses for f in c.findings}
    assert "14" in ref["ar_advance_resignation"]


def test_evidence_spans_map_to_original_text(ar2):
    for c in ar2.clauses:
        for f in c.findings:
            assert c.clause.text[f.start:f.end].strip() == f.evidence and f.name_en and f.explanation_en


def test_interest_cap_is_annualised(analyzer):
    def hit(txt):
        return any(f.rule_id == "ar_excessive_interest" for c in segment(txt) for f in detect_risks(c, None, "ar"))
    assert hit("المادة 1 - السداد\nيستحق فائدة تأخيرية بواقع 2% شهرياً.")      # 24% a year
    assert hit("المادة 1 - السداد\nيستحق فائدة تأخيرية بواقع 12% سنوياً.")
    assert not hit("المادة 1 - السداد\nيستحق فائدة تأخيرية بواقع 5% سنوياً.")
    assert not hit("المادة 1 - السداد\nيستحق فائدة تأخيرية بواقع 0.5% شهرياً.")  # 6% a year


def test_missing_clauses_bilingual(analyzer):
    doc = analyzer.analyze(load_bytes("x.txt", "المادة (1) - الأتعاب\nيلتزم الطرف الثاني بسداد الأتعاب.".encode("utf-8")))
    msgs = doc.risk.missing_clauses
    assert msgs and all("message_en" in m for m in msgs)


# ------------------------------------------------------------------ key info / summary
def test_key_info_arabic(ar1, ar2):
    k = ar1.key_info
    assert k["parties"][0]["role"] == "الطرف الأول" and "شركة" in k["parties"][0]["name"]
    assert k["term"] == "سنتان" and "المصري" in k["governing_law"] and "القاهرة" in k["dispute_forum"]
    assert k["late_interest"] == "5% سنوياً"
    assert ar2.key_info["late_interest"] == "2% شهرياً" and ar2.key_info["auto_renewal"] is True
    assert ar1.language == "ar" and "الطرف" in ar1.summary["overview"]


# ------------------------------------------------------------------ Q&A
@pytest.mark.parametrize("q,label", [
    ("هل يجوز لمقدم الخدمة إنهاء العقد؟", "5"), ("ما هي الفائدة على التأخير في السداد؟", "3"),
    ("ما حدود المسؤولية؟", "10"), ("هل يمكن تعديل الأتعاب؟", "15"),
])
def test_arabic_qa_cites_right_clause(analyzer, ar2, q, label):
    a = analyzer.ask(ar2, q)
    assert a.supporting and a.supporting[0].label == label and a.answer.startswith("وفقاً للمادة")


def test_arabic_qa_facts_absence_and_off_topic(analyzer, ar1, ar2):
    assert "المصري" in analyzer.ask(ar1, "ما القانون الواجب التطبيق؟").answer
    assert "الإنجليزي" in analyzer.ask(ar2, "ما القانون الواجب التطبيق؟").answer
    assert "لا يبدو" in analyzer.ask(ar1, "هل يوجد شرط عدم منافسة؟").answer
    assert "لم أجد" in analyzer.ask(ar1, "ما حالة الطقس غدا في الإسكندرية؟").answer


# ------------------------------------------------------------------ compare
def test_arabic_compare(analyzer, ar1, ar2):
    r = analyzer.compare(ar1, ar2)
    assert r["language"] == "ar" and r["risk_delta"] > 50 and "مضاف" in " ".join(r["notable_changes"])
    assert r["rule_names"] and any(c["status"] == "added" for c in r["changes"])


def test_compare_rejects_mixed_languages(analyzer, ar1, v1):
    with pytest.raises(ValueError, match="different languages"):
        analyzer.compare(ar1, v1)


# ------------------------------------------------------------------ ingestion
def test_ingestion_handles_cp1256_and_utf16_bom():
    text = "المادة (1) - السرية\nيلتزم الطرفان بالسرية."
    assert load_bytes("a.txt", text.encode("cp1256")).language == "ar"
    assert load_bytes("b.txt", text.encode("utf-16")).text.startswith("المادة")


def test_pdf_visual_order_repair():
    """Simulate a PDF extractor that returns Arabic in visual order (reversed lines, digits kept readable)."""
    from ldis.ingestion import fix_arabic_pdf_text, looks_reversed, unreverse_line
    original = "\n".join([
        "المادة (3) - الأتعاب والسداد",
        "يلتزم الطرف الثاني بسداد الأتعاب المحددة خلال 15 يوماً من تاريخ استلام الفاتورة",
        "ويلتزم الطرف الأول بتقديم الخدمات المتفق عليها في العقد وفقاً للأصول المهنية",
        "وتخضع الأتعاب للتسوية السنوية، والالتزامات المتبادلة، والالتزام بالسرية التامة",
    ])
    visual = "\n".join(unreverse_line(l) for l in original.split("\n"))   # the transform is an involution
    assert looks_reversed(visual) and not looks_reversed(original)
    fixed, warns = fix_arabic_pdf_text(visual)
    assert fixed == original and warns
    same, none = fix_arabic_pdf_text(original)
    assert same == original and not none          # logical-order text is left untouched
    assert unreverse_line("English 15 text") == unreverse_line("English 15 text")  # never raises on Latin


# ------------------------------------------------------------------ API
def test_api_arabic_upload_and_ask(client):
    up = client.post("/api/documents", data={"file": (io.BytesIO((SAMPLES / "ar_service_v2.txt").read_bytes()), "عقد.txt")},
                     content_type="multipart/form-data")
    assert up.status_code == 201 and up.json["language"] == "ar" and up.json["risk"]["level"] == "High"
    docs = client.get("/api/documents").json["documents"]
    assert docs[0]["language"] == "ar"
    r = client.post(f"/api/documents/{up.json['doc_id']}/ask", json={"question": "ما القانون الواجب التطبيق؟"})
    assert r.status_code == 200 and "الإنجليزي" in r.json["answer"]


def test_api_compare_mixed_language_is_400(client):
    a = client.post("/api/documents", json={"name": "a.txt", "text": (SAMPLES / "ar_service_v1.txt").read_text(encoding="utf-8")}).json["doc_id"]
    b = client.post("/api/documents", json={"name": "b.txt", "text": (SAMPLES / "msa_v1.txt").read_text()}).json["doc_id"]
    r = client.post("/api/compare", json={"doc_a": a, "doc_b": b})
    assert r.status_code == 400 and "different languages" in r.json["error"]


def test_index_has_rtl_and_language_toggle(client):
    html = client.get("/").data.decode("utf-8")
    assert "lang-btn" in html and "rtl" in html and "نظام تحليل المستندات القانونية" in html


def test_unicode_filenames_are_kept():
    from ldis.api import safe_filename
    assert safe_filename("عقد خدمات.txt") == "عقد خدمات.txt"
    assert safe_filename("../../etc/passwd") == "passwd" and safe_filename("a:b*c.txt") == "a_b_c.txt"
