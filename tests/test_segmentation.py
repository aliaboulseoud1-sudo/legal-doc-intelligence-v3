from ldis.segmentation import segment


def test_numbered_contract_is_split_into_numbered_clauses(v1):
    labels = [c.clause.label for c in v1.clauses]
    assert "3.2" in labels and "8.2" in labels and "10.4" in labels
    assert len(labels) == len(set(labels)), "clause labels must be unique"


def test_run_in_headings_are_extracted():
    text = "10.1 Governing Law. This Agreement is governed by the laws of Texas.\n10.2 Assignment. Neither party may assign this Agreement."
    clauses = segment(text)
    assert [(c.number, c.heading) for c in clauses] == [("10.1", "Governing Law"), ("10.2", "Assignment")]
    assert clauses[0].text.startswith("This Agreement is governed")


def test_heading_lines_propagate_to_subclauses():
    text = "1. PAYMENT\n1.1 Client shall pay all invoices within thirty days.\n1.2 Late amounts bear interest at one percent."
    clauses = segment(text)
    assert [c.number for c in clauses] == ["1.1", "1.2"]
    assert all(c.heading == "PAYMENT" for c in clauses)


def test_unnumbered_text_falls_back_to_paragraphs():
    text = ("The supplier will deliver the goods within thirty days of the order date.\n\n"
            "The buyer will pay the invoice within sixty days of delivery of the goods.")
    clauses = segment(text)
    assert len(clauses) == 2 and all(c.number == "" for c in clauses)
    assert clauses[0].label == "¶1"


def test_multiline_clause_is_joined():
    text = "1.1 Provider shall perform the services\nin a professional manner and\ncomply with law.\n1.2 Client shall pay all fees when due."
    clauses = segment(text)
    assert clauses[0].text == "Provider shall perform the services in a professional manner and comply with law."
