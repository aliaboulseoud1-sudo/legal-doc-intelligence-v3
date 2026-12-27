import pytest

from ldis.clause_classifier import ClauseClassifier, apply_heading_prior, heading_label
from ldis.models import Clause, ClauseType
from ldis.risk import clause_risk_score, detect_risks, level_from_score


def _clause(text, heading="", number="1.1"):
    return Clause("c1", number, heading, text, 0)


def _rules(text):
    return {f.rule_id for f in detect_risks(_clause(text))}


# ------------------------------------------------------------------ classifier
@pytest.mark.parametrize("text,expected", [
    ("Either party may terminate this Agreement upon thirty days written notice.", "termination"),
    ("This Agreement shall be governed by the laws of the State of Ohio.", "governing_law"),
    ("Neither party shall be liable for any indirect or consequential damages.", "limitation_of_liability"),
    ("The Receiving Party shall not disclose Confidential Information to any third party.", "confidentiality"),
])
def test_classifier_on_unseen_clauses(analyzer, text, expected):
    assert analyzer.classical.predict([text])[0].label == expected


def test_classifier_explains_itself(analyzer):
    pred = analyzer.classical.predict(["Either party may terminate this Agreement for convenience on sixty days notice."])[0]
    assert pred.top_terms and all(isinstance(t, str) and w > 0 for t, w in pred.top_terms)
    assert isinstance(pred.label, str) and type(pred.label) is str


def test_classifier_roundtrip(tmp_path, analyzer):
    p = tmp_path / "m.joblib"
    analyzer.classical.save(p)
    again = ClauseClassifier.load(p)
    t = ["This Agreement is governed by the laws of Texas."]
    assert again.predict(t)[0].label == analyzer.classical.predict(t)[0].label


def test_heading_prior():
    assert heading_label("LIMITATION OF LIABILITY") == "limitation_of_liability"
    weak = ClauseType("payment", 0.3)
    assert apply_heading_prior("Governing Law", weak).label == "governing_law"
    strong = ClauseType("payment", 0.9)
    assert apply_heading_prior("Governing Law", strong).label == "payment"
    assert apply_heading_prior("", weak) is weak


# ------------------------------------------------------------------------ risk
def test_balanced_contract_has_no_findings(v1):
    assert v1.risk.counts == {"high": 0, "medium": 0, "low": 0}
    assert v1.risk.level == "Low"


def test_risky_contract_is_flagged_high(v2):
    assert v2.risk.level == "High" and v2.risk.score >= 65
    found = {f.rule_id for c in v2.clauses for f in c.findings}
    assert {"unlimited_liability", "unilateral_termination", "unilateral_modification", "broad_non_compete",
            "high_late_interest", "as_is_disclaimer", "uncapped_indemnity", "perpetual_irrevocable_license"} <= found


def test_findings_carry_evidence_offsets_and_advice(v2):
    for c in v2.clauses:
        for f in c.findings:
            assert c.clause.text[f.start:f.end].strip() == f.evidence
            assert f.explanation and f.recommendation


def test_mutual_termination_is_not_flagged():
    assert "unilateral_termination" not in _rules("Either party may terminate this Agreement at any time for convenience on 30 days notice.")


def test_one_sided_termination_is_flagged():
    assert "unilateral_termination" in _rules("Provider may terminate this Agreement at any time, for any reason, upon ten (10) days' notice.")


def test_capped_indemnity_not_flagged():
    assert "uncapped_indemnity" not in _rules(
        "Client shall indemnify Provider against any and all claims, subject to the limitations in Section 8.")


def test_interest_threshold():
    assert "high_late_interest" not in _rules("Late payments accrue interest at 1% per month.")
    assert "high_late_interest" in _rules("Late payments accrue interest at 2% per month.")


def test_renewal_notice_window():
    short = "This Agreement automatically renews unless either party gives notice at least thirty (30) days before the term ends."
    long_ = "This Agreement automatically renews unless either party gives notice at least ninety (90) days before the term ends."
    assert "long_renewal_notice" not in _rules(short) and "auto_renewal" in _rules(short)
    assert "long_renewal_notice" in _rules(long_)


def test_cure_period_suppresses_immediate_termination_flag():
    assert "no_cure_termination" not in _rules(
        "Either party may terminate immediately if the other materially breaches and fails to cure within 30 days.")
    assert "no_cure_termination" in _rules("Provider may terminate this Agreement immediately upon any breach.")


def test_non_compete_severity_depends_on_scope():
    narrow = _rules("Employee shall not compete with the Company for six (6) months within the city.")
    broad = _rules("Client shall not, anywhere in the world, compete with Provider for three (3) years.")
    assert "non_compete" in narrow and "broad_non_compete" not in narrow
    assert "broad_non_compete" in broad


def test_score_math():
    assert clause_risk_score([]) == 0.0
    f = detect_risks(_clause("Client's liability under this Agreement is unlimited."))
    assert 0.79 < clause_risk_score(f) < 0.81
    assert level_from_score(0.8) == "high" and level_from_score(0.5) == "medium" and level_from_score(0.1) == "low"


def test_missing_clause_detection(analyzer):
    from ldis.ingestion import load_text

    doc = analyzer.analyze(load_text("tiny.txt", "1. Services\n1.1 Provider shall deliver the goods to Client by the agreed date.\n"
                                                 "1.2 Client shall pay the price on delivery of the goods."))
    missing = {m["clause_type"] for m in doc.risk.missing_clauses}
    assert {"termination", "governing_law", "limitation_of_liability"} <= missing


def test_paraphrased_one_sided_termination_is_flagged():
    from ldis.models import Clause
    from ldis.risk import detect_risks

    text = "Provider can walk away from this deal whenever it likes."
    clause = Clause(clause_id="c1", number="1", heading="", text=text, index=0)
    assert any(f.rule_id == "unilateral_termination" for f in detect_risks(clause, "termination", "en"))
