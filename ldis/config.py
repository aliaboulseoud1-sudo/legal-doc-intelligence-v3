"""Runtime settings, read from environment variables (all optional)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # classical | transformer | auto
    #   classical   -> scikit-learn / TF-IDF only (no heavy dependencies)
    #   transformer -> require Transformer models; fail loudly if unavailable
    #   auto        -> use Transformer / LLM components when installed, else fall back
    backend: str
    data_dir: Path
    model_dir: Path
    store_dir: Path
    embed_model: str
    classifier_model: str  # path or hub name of a fine-tuned HF sequence classifier
    summarizer_model: str
    classifier_model_ar: str  # fine-tuned Arabic classifier (e.g. AraBERT) path / hub name
    summarizer_model_ar: str
    embed_model_multilingual: str
    llm_model: str
    max_upload_mb: int


def get_settings() -> Settings:
    env = os.environ.get
    return Settings(
        backend=env("LDIS_BACKEND", "auto").lower(),
        data_dir=Path(env("LDIS_DATA_DIR", str(ROOT / "data"))),
        model_dir=Path(env("LDIS_MODEL_DIR", str(ROOT / "models"))),
        store_dir=Path(env("LDIS_STORE_DIR", str(ROOT / "store"))),
        embed_model=env("LDIS_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        classifier_model=env("LDIS_CLASSIFIER_MODEL", ""),
        summarizer_model=env("LDIS_SUMMARIZER_MODEL", "facebook/bart-large-cnn"),
        classifier_model_ar=env("LDIS_CLASSIFIER_MODEL_AR", ""),
        summarizer_model_ar=env("LDIS_SUMMARIZER_MODEL_AR", "csebuetnlp/mT5_multilingual_XLSum"),
        embed_model_multilingual=env("LDIS_EMBED_MODEL_MULTILINGUAL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
        llm_model=env("LDIS_LLM_MODEL", "claude-sonnet-5-5"),
        max_upload_mb=int(env("LDIS_MAX_UPLOAD_MB", "20")),
    )
