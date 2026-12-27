# 8. Deployment and operations

## 8.1 Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `LDIS_BACKEND` | `auto` | `classical` · `auto` · `transformer` (fail if models missing) |
| `LDIS_DATA_DIR` | `<repo>/data` | training CSVs and sample contracts |
| `LDIS_MODEL_DIR` | `<repo>/models` | classifier cache |
| `LDIS_STORE_DIR` | `<repo>/store` | persisted uploads (JSON) |
| `LDIS_MAX_UPLOAD_MB` | `20` | upload limit (HTTP 413 above it) |
| `LDIS_EMBED_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | English dense retrieval |
| `LDIS_EMBED_MODEL_MULTILINGUAL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Arabic dense retrieval |
| `LDIS_CLASSIFIER_MODEL` | *(empty)* | fine-tuned English classifier (path / hub id) |
| `LDIS_CLASSIFIER_MODEL_AR` | *(empty)* | fine-tuned Arabic classifier (e.g. AraBERT) |
| `LDIS_SUMMARIZER_MODEL` | `facebook/bart-large-cnn` | English abstractive summariser |
| `LDIS_SUMMARIZER_MODEL_AR` | `csebuetnlp/mT5_multilingual_XLSum` | Arabic abstractive summariser |
| `LDIS_LLM_MODEL` | `claude-sonnet-5-5` | model used for grounded Q&A / executive summary |
| `ANTHROPIC_API_KEY` | *(unset)* | enables the LLM path (plus the `anthropic` package) |

## 8.2 Run modes

**Development:** `python -m ldis serve --debug` (Flask dev server).

**Production:**

```bash
gunicorn -b 0.0.0.0:8000 -w 2 --timeout 120 "ldis.api:create_app()"
```

**Docker:**

```bash
docker build -t ldis .
docker run -p 8000:8000 -v ldis-store:/app/store -e LDIS_BACKEND=classical ldis
```

The Dockerfile installs core requirements and runs `python -m ldis train` at build time (both languages). To bake in Transformer / LLM extras uncomment the `requirements-transformers.txt` lines (large image; pre-download Hugging Face models or mount a cache volume).

## 8.3 Resources

* Classical mode (measured on the build machine, CPU only): about 160 MB peak RSS; start-up ≈ 1.3 s when cached classifiers exist (a few seconds more when they must be trained); analysing a 4,500-character Arabic contract took ≈ 0.15 s and a synthetic 60-article, 14,000-character contract ≈ 0.23 s. Treat these as indicative, not a benchmark.
* Transformer mode: not measured here. As a rough expectation, base-size models need a few GB of RAM and make first requests slower (model download/load); a GPU is optional.

## 8.4 Security

LDIS is a prototype; harden before exposing it.

| Risk | Mitigation |
|---|---|
| **No authentication / authorisation** | put it behind a reverse proxy with SSO/basic auth, or add Flask auth; document ids are short random-looking hashes, not secrets |
| **Confidential contracts at rest** | `store/` holds raw text unencrypted; disable by running without a store, use an encrypted volume, add a retention job |
| **Transport** | terminate TLS at the proxy |
| **LLM data flow** | with `ANTHROPIC_API_KEY` set, retrieved clause text is sent to the Anthropic API; use `LDIS_BACKEND=classical` for fully offline operation |
| **Upload abuse** | size limit, extension allow-list, file names sanitised (Unicode kept, path separators and control characters removed), no file is executed |
| **Logs** | errors are logged server-side without document contents; keep it that way |
| **Multi-tenant use** | the registry is global; add per-user namespaces before sharing an instance |

## 8.5 Operations checklist

* `GET /api/health` for liveness and active backends; `notes` shows skipped optional components.
* Back up `store/` (and `models/` if you fine-tuned models).
* After editing training data the cached classifier is retrained automatically on the next start if the CSV is newer than `models/*.joblib`; `python -m ldis train` does it explicitly (useful in Docker builds).
* Pin library versions in your own lock file for reproducibility.
* Monitor memory when enabling Transformers; use `-w 1` if models are large.

## 8.6 Upgrading

1. Pull the new code. 2. `pip install -r requirements.txt`. 3. `python -m ldis train` (stale caches are also retrained automatically when the CSV is newer, but not when only the code or scikit-learn version changed; an unreadable cache is retrained). 4. Run `pytest -q`. 5. Restart workers.
