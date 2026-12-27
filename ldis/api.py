"""Flask REST API + single-page UI.

Run:   python -m ldis serve            (development)
       gunicorn "ldis.api:create_app()" (production)
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import hmac
import os

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from . import __version__, backends
from .config import get_settings
from .ingestion import SUPPORTED
from .pipeline import DocumentRegistry, LegalAnalyzer

log = logging.getLogger("ldis.api")

_BAD_CHARS = re.compile(r"[\\/:*?\"<>|\x00-\x1f]")


def safe_filename(name: str) -> str:
    """Sanitise an upload name but keep Unicode (Arabic) letters; werkzeug's secure_filename drops them."""
    name = _BAD_CHARS.sub("_", (name or "").replace("\\", "/").split("/")[-1]).strip(" .")
    return name[:120]


def create_app(analyzer: LegalAnalyzer | None = None, store_dir: str | Path | None = None) -> Flask:
    settings = get_settings()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
    analyzer = analyzer or LegalAnalyzer(settings)
    registry = DocumentRegistry(analyzer, Path(store_dir) if store_dir else settings.store_dir)
    app.extensions["ldis_registry"] = registry
    app.extensions["ldis_analyzer"] = analyzer

    # ------------------------------------------------------------ optional password
    password = os.environ.get("LDIS_PASSWORD", "")

    @app.before_request
    def _require_password():
        if not password:
            return None
        auth = request.authorization
        if auth and hmac.compare_digest((auth.password or "").encode(), password.encode()):
            return None
        return jsonify(error="Authentication required"), 401, {"WWW-Authenticate": 'Basic realm="LDIS"'}

    # ------------------------------------------------------------ errors
    @app.errorhandler(ValueError)
    def _bad(e):
        return jsonify(error=str(e)), 400

    @app.errorhandler(KeyError)
    def _missing(e):
        return jsonify(error=f"Unknown document id: {e.args[0]}"), 404

    @app.errorhandler(RequestEntityTooLarge)
    def _large(_e):
        return jsonify(error=f"File too large (limit {settings.max_upload_mb} MB)"), 413

    @app.errorhandler(HTTPException)
    def _http(e):
        return jsonify(error=e.description), e.code

    @app.errorhandler(Exception)
    def _unexpected(e):
        log.exception("Unhandled error")
        return jsonify(error="Internal error while processing the request"), 500

    # ------------------------------------------------------------ routes
    @app.get("/")
    def index():
        return render_template("index.html", version=__version__)

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", version=__version__, backend=analyzer.describe_backend(),
                       capabilities=backends.capabilities(), notes=analyzer.notes)

    @app.get("/api/documents")
    def list_docs():
        return jsonify(documents=registry.list())

    @app.post("/api/documents")
    def add_doc():
        if "file" in request.files:
            f = request.files["file"]
            name = safe_filename(f.filename or "") or "document.txt"
            if Path(name).suffix.lower() not in SUPPORTED:
                raise ValueError(f"Unsupported file type. Supported: {', '.join(sorted(SUPPORTED))}")
            analysis = registry.add_bytes(name, f.read())
        else:
            body = request.get_json(silent=True) or {}
            text = body.get("text", "")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Provide a 'file' upload or JSON {'name': ..., 'text': ...}")
            analysis = registry.add_text(str(body.get("name") or "pasted-text.txt")[:120], text)
        return jsonify(analysis.to_dict()), 201

    @app.post("/api/samples")
    def load_samples():
        folder = settings.data_dir / "sample_contracts"
        out = []
        for p in sorted(folder.glob("*.txt")):
            out.append(registry.add_bytes(p.name, p.read_bytes()).doc_id)
        return jsonify(loaded=out, documents=registry.list())

    @app.get("/api/documents/<doc_id>")
    def get_doc(doc_id):
        return jsonify(registry.get(doc_id).to_dict())

    @app.delete("/api/documents/<doc_id>")
    def delete_doc(doc_id):
        registry.delete(doc_id)
        return jsonify(deleted=doc_id)

    @app.post("/api/documents/<doc_id>/ask")
    def ask(doc_id):
        body = request.get_json(silent=True) or {}
        q = body.get("question", "")
        if not isinstance(q, str) or not q.strip():
            raise ValueError("'question' is required")
        mode = body.get("mode", "auto")
        if mode not in {"auto", "extractive", "generative"}:
            raise ValueError("mode must be auto, extractive or generative")
        k = max(1, min(int(body.get("top_k", 3)), 8))
        return jsonify(analyzer.ask(registry.get(doc_id), q, k=k, mode=mode).to_dict())

    @app.post("/api/documents/<doc_id>/summary")
    def summary(doc_id):
        body = request.get_json(silent=True) or {}
        mode = body.get("mode", "extractive")
        doc = registry.get(doc_id)
        if mode == "extractive":
            return jsonify(summary=doc.summary, mode=mode)
        if mode == "abstractive":
            if "abstractive" not in doc.summary:
                return jsonify(error="Abstractive summariser not available (install requirements-transformers.txt)"), 501
            return jsonify(summary=doc.summary["abstractive"], mode=mode)
        if mode == "llm":
            try:
                return jsonify(summary=analyzer.generative_summary(doc), mode=mode)
            except RuntimeError as exc:
                return jsonify(error=str(exc)), 501
        raise ValueError("mode must be extractive, abstractive or llm")

    @app.post("/api/compare")
    def compare():
        body = request.get_json(silent=True) or {}
        a, b = body.get("doc_a"), body.get("doc_b")
        if not a or not b:
            raise ValueError("'doc_a' and 'doc_b' are required")
        if a == b:
            raise ValueError("Choose two different documents")
        return jsonify(analyzer.compare(registry.get(a), registry.get(b)))

    return app
