import io

import pytest

from conftest import SAMPLES


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json["status"] == "ok" and "classifier" in r.json["backend"]


def test_index_page_renders(client):
    r = client.get("/")
    assert r.status_code == 200 and b"Legal Document Intelligence" in r.data


def test_upload_analyze_ask_delete_flow(client):
    up = client.post("/api/documents", data={"file": (io.BytesIO((SAMPLES / "msa_v2.txt").read_bytes()), "contract.txt")},
                     content_type="multipart/form-data")
    assert up.status_code == 201
    doc = up.json
    assert doc["risk"]["level"] == "High" and doc["clauses"]

    assert client.get("/api/documents").json["documents"][0]["doc_id"] == doc["doc_id"]
    assert client.get(f"/api/documents/{doc['doc_id']}").json["name"] == "contract.txt"

    ans = client.post(f"/api/documents/{doc['doc_id']}/ask", json={"question": "Is liability limited?"})
    assert ans.status_code == 200 and ans.json["supporting"][0]["label"] == "8.2"

    summ = client.post(f"/api/documents/{doc['doc_id']}/summary", json={"mode": "extractive"})
    assert summ.status_code == 200 and "overview" in summ.json["summary"]

    assert client.delete(f"/api/documents/{doc['doc_id']}").status_code == 200
    assert client.get(f"/api/documents/{doc['doc_id']}").status_code == 404


def test_paste_text_and_compare(client):
    ids = []
    for name in ("msa_v1.txt", "msa_v2.txt"):
        r = client.post("/api/documents", json={"name": name, "text": (SAMPLES / name).read_text()})
        assert r.status_code == 201
        ids.append(r.json["doc_id"])
    cmp = client.post("/api/compare", json={"doc_a": ids[0], "doc_b": ids[1]})
    assert cmp.status_code == 200 and cmp.json["risk_delta"] > 0 and cmp.json["notable_changes"]


def test_samples_endpoint(client):
    r = client.post("/api/samples")
    assert r.status_code == 200 and len(r.json["loaded"]) == 5


def test_documents_persist_across_restart(tmp_path, analyzer):
    from ldis.api import create_app

    store = tmp_path / "s"
    c1 = create_app(analyzer=analyzer, store_dir=store).test_client()
    doc_id = c1.post("/api/documents", json={"name": "a.txt", "text": (SAMPLES / "msa_v1.txt").read_text()}).json["doc_id"]
    c2 = create_app(analyzer=analyzer, store_dir=store).test_client()
    assert c2.get(f"/api/documents/{doc_id}").status_code == 200


@pytest.mark.parametrize("method,path,kwargs,status", [
    ("post", "/api/documents", {"json": {}}, 400),
    ("post", "/api/documents", {"json": {"text": "   "}}, 400),
    ("post", "/api/documents", {"data": {"file": (io.BytesIO(b"x"), "evil.exe")}, "content_type": "multipart/form-data"}, 400),
    ("post", "/api/documents", {"data": {"file": (io.BytesIO(b""), "empty.txt")}, "content_type": "multipart/form-data"}, 400),
    ("get", "/api/documents/nope", {}, 404),
    ("post", "/api/documents/nope/ask", {"json": {"question": "hi"}}, 404),
    ("post", "/api/compare", {"json": {"doc_a": "x"}}, 400),
    ("post", "/api/compare", {"json": {"doc_a": "x", "doc_b": "x"}}, 400),
    ("get", "/api/missing", {}, 404),
])
def test_error_handling(client, method, path, kwargs, status):
    r = getattr(client, method)(path, **kwargs)
    assert r.status_code == status and "error" in r.json


def test_ask_validation(client):
    doc_id = client.post("/api/documents", json={"name": "a.txt", "text": (SAMPLES / "msa_v1.txt").read_text()}).json["doc_id"]
    assert client.post(f"/api/documents/{doc_id}/ask", json={}).status_code == 400
    assert client.post(f"/api/documents/{doc_id}/ask", json={"question": "x?", "mode": "bad"}).status_code == 400
    assert client.post(f"/api/documents/{doc_id}/summary", json={"mode": "llm"}).status_code == 501


def test_docx_upload(client):
    import docx

    d = docx.Document()
    d.add_paragraph("SERVICES AGREEMENT")
    d.add_paragraph("1. Term")
    d.add_paragraph("1.1 Either party may terminate this Agreement on thirty (30) days written notice to the other party.")
    d.add_paragraph("1.2 This Agreement is governed by the laws of the State of Ohio, without regard to conflicts principles.")
    buf = io.BytesIO()
    d.save(buf)
    buf.seek(0)
    r = client.post("/api/documents", data={"file": (buf, "c.docx")}, content_type="multipart/form-data")
    assert r.status_code == 201 and {c["clause_type"]["label"] for c in r.json["clauses"]} >= {"termination", "governing_law"}


def test_clause_label_is_serialised(client):
    r = client.post("/api/documents", json={"name": "a.txt", "text": "1. Fees\nThe client shall pay all invoices within thirty (30) days.\n\n2. Term\nThis agreement lasts one year."})
    assert r.status_code == 201
    assert [c["clause"]["label"] for c in r.json["clauses"]] == ["1", "2"]


def test_password_protects_every_route(monkeypatch, tmp_path):
    import base64

    from ldis.api import create_app

    monkeypatch.setenv("LDIS_PASSWORD", "s3cret")
    client = create_app(store_dir=tmp_path).test_client()
    assert client.get("/api/health").status_code == 401
    token = base64.b64encode(b"user:s3cret").decode()
    assert client.get("/api/health", headers={"Authorization": f"Basic {token}"}).status_code == 200
