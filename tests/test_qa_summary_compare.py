import re

from ldis.summarizer import extractive_summary, extract_key_info
from ldis.textutils import extract_values, iter_durations, split_sentences


# --------------------------------------------------------------------- textutils
def test_sentence_splitter_keeps_abbreviations():
    s = split_sentences("Acme Inc. shall pay Beta Ltd. the fee. The term is two years.")
    assert len(s) == 2 and s[0].startswith("Acme Inc. shall")


def test_duration_parsing():
    assert set(iter_durations("within sixty (60) days and two (2) years")) == {(60, "day"), (2, "year")}
    assert (30, "day") in set(iter_durations("thirty days"))
    assert "5%" in extract_values("interest of 5% and $1,000")


# ---------------------------------------------------------------------- summary
def test_key_info_extraction(v1):
    k = v1.key_info
    assert k["document_type"] == "Master Services Agreement"
    assert [p["role"] for p in k["parties"]] == ["Provider", "Client"]
    assert k["parties"][0]["name"].startswith("Northwind Analytics")
    assert k["effective_date"] == "March 1, 2026"
    assert "two" in k["term"] and "State of New York" == k["governing_law"]
    assert "thirty" in k["payment_terms"] and k["late_interest"] == "1% per month"
    assert k["auto_renewal"] is False and "12" in k["liability_cap"]


def test_summary_is_extractive_and_grounded(v1):
    body = v1.summary["highlights"]
    assert 1 <= len(body) <= 5
    full = " ".join(c.clause.text for c in v1.clauses)
    assert all(h in full for h in body), "extractive highlights must be verbatim sentences"
    assert v1.summary["by_topic"]["termination"].startswith("[")


def test_extractive_summary_short_text_returned_whole():
    assert extractive_summary("One sentence only.", 3) == ["One sentence only."]


# --------------------------------------------------------------------------- QA
def ask(analyzer, doc, q):
    return analyzer.ask(doc, q)


def test_qa_cites_the_right_clause(analyzer, v1):
    cases = {
        "How long is the notice period for termination for convenience?": ("3.2", r"sixty"),
        "What is the late payment interest?": ("2.2", r"1%"),
        "What is the liability cap?": ("8.2", r"twelve"),
        "Who owns the intellectual property?": ("5.1", r"ownership"),
        "Can either party assign the contract?": ("10.3", r"consent"),
        "What happens in a natural disaster?": ("9.1", r"beyond"),
    }
    for q, (clause, pat) in cases.items():
        a = ask(analyzer, v1, q)
        assert a.supporting and a.supporting[0].label == clause, q
        assert re.search(pat, a.answer, re.I), (q, a.answer)


def test_qa_fact_questions(analyzer, v1):
    assert "New York" in ask(analyzer, v1, "Which law governs this agreement?").answer
    assert "two (2) years" in ask(analyzer, v1, "How long is the contract term?").answer
    assert "Northwind" in ask(analyzer, v1, "Who are the parties?").answer


def test_qa_says_absent_when_clause_missing(analyzer, v1):
    a = ask(analyzer, v1, "Is there a non-compete?")
    assert "does not appear to contain" in a.answer and a.supporting == []
    assert "renewal provision" in ask(analyzer, v1, "Does the contract renew automatically?").answer


def test_qa_finds_it_when_present(analyzer, v2):
    a = ask(analyzer, v2, "Is there a non-compete?")
    assert a.supporting[0].label == "11.1"
    assert ask(analyzer, v2, "Does the contract renew automatically?").supporting[0].label == "3.1"


def test_qa_refuses_off_topic(analyzer, v1):
    a = ask(analyzer, v1, "What is the dress code?")
    assert a.answer.startswith("I could not find") and a.confidence == 0.0


def test_qa_rejects_empty_question(analyzer, v1):
    import pytest

    with pytest.raises(ValueError):
        analyzer.ask(v1, "   ")


def test_generative_mode_without_llm_degrades_gracefully(analyzer, v1):
    a = analyzer.ask(v1, "How can I terminate the contract?", mode="generative")
    assert a.mode == "extractive" and a.note and "ANTHROPIC_API_KEY" in a.note


def test_llm_path_is_grounded_and_falls_back_on_error(v1):
    from ldis.qa import QAEngine

    class Fake:
        def __init__(self, fail=False):
            self.fail, self.prompt = fail, None

        def complete(self, system, user, max_tokens=0):
            if self.fail:
                raise RuntimeError("boom")
            self.prompt = user
            return "Sixty days' notice [3.2]."

    ok = Fake()
    a = QAEngine(v1.clauses, v1.key_info, llm=ok).ask("How much notice to terminate for convenience?")
    assert a.mode == "generative" and "[3.2]" in a.answer
    assert "[3.2]" in ok.prompt and "Clauses:" in ok.prompt  # only retrieved clauses are sent
    b = QAEngine(v1.clauses, v1.key_info, llm=Fake(fail=True)).ask("How much notice to terminate for convenience?")
    assert b.mode == "extractive" and "LLM call failed" in b.note


# ---------------------------------------------------------------------- compare
def test_compare_identical_documents(analyzer, v1):
    r = analyzer.compare(v1, v1)
    assert r["counts"] == {"unchanged": len(v1.clauses)} and r["risk_delta"] == 0 and r["notable_changes"] == []


def test_compare_detects_material_changes(analyzer, v1, v2):
    r = analyzer.compare(v1, v2)
    assert r["risk_delta"] > 50
    by_label = {(c["b"] or c["a"])["label"] + ":" + c["status"]: c for c in r["changes"]}
    late = by_label["2.2:modified"]
    assert late["values_removed"] == ["1%"] and late["values_added"] == ["2%"] and "high_late_interest" in late["new_risks"]
    assert any(s["t"] == "ins" for s in late["segments"]) and any(s["t"] == "del" for s in late["segments"])
    assert "11.1:added" in by_label and by_label["11.1:added"]["new_risks"] == ["broad_non_compete"]
    assert r["key_info_diff"]["governing_law"] == {"a": "State of New York", "b": "State of Delaware"}
    assert r["key_info_diff"]["auto_renewal"] == {"a": False, "b": True}


def test_compare_aligns_moved_clauses(analyzer, v1, v2):
    r = analyzer.compare(v1, v2)
    moved = [c for c in r["changes"] if c["a"] and c["b"] and c["a"]["label"] != c["b"]["label"]]
    assert any(c["b"]["label"] == "7.1" and c["a"]["label"] == "7.2" for c in moved)
    assert len({(c["a"] or {}).get("label") for c in r["changes"] if c["a"]}) == len([c for c in r["changes"] if c["a"]])


def test_qa_finds_unilateral_modification_clause(analyzer, v2):
    a = analyzer.ask(v2, "Can the provider change the fees?")
    assert a.supporting[0].label == "10.4" and "modify" in a.answer.lower()
