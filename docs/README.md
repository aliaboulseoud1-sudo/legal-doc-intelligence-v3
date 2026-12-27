# LDIS Documentation

**Legal Document Intelligence System (LDIS)**: an NLP application that analyses legal documents (English, and Arabic under Egyptian law), extracts and classifies clauses, flags risky language with explanations, summarises, answers questions with clause citations, and compares two versions of a contract.

> **Not legal advice.** LDIS is automated decision support. Egyptian-law references in the Arabic module are *pointers for a lawyer to verify*, not statements of current law. See [LEGAL_BASIS.md](LEGAL_BASIS.md).

## Reading guide

| # | Document | Read it if you want to… |
|---|---|---|
| 1 | [Project overview](01-overview.md) | understand what the system does, its scope and design principles |
| 2 | [Architecture](02-architecture.md) | see the pipeline, modules, data model and language routing |
| 3 | [User guide](03-user-guide.md) | use the web UI or the command line |
| 4 | [API reference](04-api-reference.md) | integrate over REST (endpoints, payloads, errors) |
| 5 | [NLP and ML details](05-nlp-and-ml.md) | know exactly how segmentation, classification, risk scoring, Q&A and comparison work, and where Transformers / generative AI plug in |
| 6 | [Arabic and Egyptian-law module](06-arabic-egyptian-law.md) | understand the Arabic pipeline, normalisation, the 28 Egyptian-aware rules and how to extend them |
| 7 | [Legal basis and verification status](LEGAL_BASIS.md) | see which legal references were checked against a source and which were not |
| 8 | [Developer guide](07-developer-guide.md) | set up, test, extend (new rules, clause types, languages, models) |
| 9 | [Deployment and operations](08-deployment.md) | run it in Docker / gunicorn, configure it, secure it |
| 10 | [Limitations, evaluation and roadmap](09-limitations-and-roadmap.md) | know what has and has not been validated |

`LDIS_Full_Documentation.md` (and `.docx`) in this folder is the same content in a single file.

## Project at a glance

* **Languages:** English and Arabic (Egyptian legal context). Language is detected per document.
* **Code:** ~3,700 lines of Python in `ldis/`, a single-page bilingual (EN/عربي, RTL-aware) web UI, REST API, CLI.
* **Tests:** 85 automated tests (`pytest -q`), 27 of them for Arabic.
* **Works offline:** the default pipeline needs only scikit-learn, NumPy and Flask. Transformer, dense-embedding and LLM components are optional add-ons that switch on automatically when installed.
* **Explainable by design:** every risk flag returns the exact text span, a plain-language reason, a suggested mitigation and (for Arabic) the Egyptian legal basis with its verification status.
