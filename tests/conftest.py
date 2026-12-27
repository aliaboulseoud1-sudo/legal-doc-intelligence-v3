import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLES = ROOT / "data" / "sample_contracts"


@pytest.fixture(scope="session")
def analyzer():
    from ldis.pipeline import LegalAnalyzer

    return LegalAnalyzer()


@pytest.fixture(scope="session")
def v1(analyzer):
    from ldis.ingestion import load_document

    return analyzer.analyze(load_document(SAMPLES / "msa_v1.txt"))


@pytest.fixture(scope="session")
def v2(analyzer):
    from ldis.ingestion import load_document

    return analyzer.analyze(load_document(SAMPLES / "msa_v2.txt"))


@pytest.fixture()
def client(tmp_path, analyzer):
    from ldis.api import create_app

    app = create_app(analyzer=analyzer, store_dir=tmp_path / "store")
    app.config["TESTING"] = True
    return app.test_client()
