"""Clause-type classification (TF-IDF + logistic regression) with term-level explanations.

One classifier per language ("en", "ar"), trained from ``data/clause_training.csv`` and
``data/clause_training_ar.csv``. A fine-tuned Transformer (Legal-BERT / AraBERT) can replace
either one via ``backends.TransformerClauseClassifier``; see ``scripts/train_transformer.py``.
"""
from __future__ import annotations

import csv
import logging
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from .config import get_settings
from .lang import ar_tokens, normalize_ar, normalize_ar_pattern
from .models import ClauseType

log = logging.getLogger("ldis.classifier")

LABELS = [
    "termination", "confidentiality", "indemnification", "limitation_of_liability",
    "governing_law", "payment", "intellectual_property", "non_compete", "renewal",
    "warranty", "force_majeure", "dispute_resolution", "assignment", "scope_of_services", "other",
]

# Section headings are a strong, cheap signal. They are blended with the model
# prediction (see ``apply_heading_prior``) and reported as such in the output.
HEADING_RULES: list[tuple[str, str]] = [
    (r"limitation\s+of\s+liab|liability\s+cap", "limitation_of_liability"),
    (r"indemn", "indemnification"),
    (r"confiden|non-?disclosure", "confidentiality"),
    (r"governing\s+law|applicable\s+law|choice\s+of\s+law", "governing_law"),
    (r"dispute|arbitrat|jurisdiction|venue", "dispute_resolution"),
    (r"force\s+majeure", "force_majeure"),
    (r"non-?compet|restrictive\s+covenant|non-?solicit|exclusiv", "non_compete"),
    (r"intellectual\s+property|ownership|licen[sc]e", "intellectual_property"),
    (r"renew", "renewal"),
    (r"terminat|term\b", "termination"),
    (r"warrant", "warranty"),
    (r"assign|subcontract", "assignment"),
    (r"fee|payment|invoice|pricing|compensation", "payment"),
    (r"services|scope|deliverable|statement\s+of\s+work", "scope_of_services"),
    (r"entire\s+agreement|notice|severab|waiver|counterpart|definition|modif|amend|miscellaneous|general|preamble", "other"),
]

# Arabic headings (written naturally; normalised at import so ة/ه, أ/ا, ى/ي variants all match)
HEADING_RULES_AR: list[tuple[str, str]] = [(normalize_ar_pattern(p), label) for p, label in [
    (r"حدود المسؤولية|حدود المسئولية|تحديد المسؤولية|سقف المسؤولية|الحد الأقصى للمسؤولية", "limitation_of_liability"),
    (r"التعويض|التعويضات|الإبراء", "indemnification"),
    (r"السرية|عدم الإفشاء|عدم الإفصاح|المعلومات السرية", "confidentiality"),
    (r"القانون الواجب|القانون الحاكم|القانون المطبق|القانون واجب", "governing_law"),
    (r"المنازعات|الاختصاص|التحكيم|حل الخلافات|تسوية الخلافات|الخلافات", "dispute_resolution"),
    (r"القوة القاهرة|الظروف الطارئة|الحوادث المفاجئة", "force_majeure"),
    (r"عدم المنافسة|المنافسة|الاستقطاب|الحصرية", "non_compete"),
    (r"الملكية الفكرية|حقوق الملكية|الترخيص|حقوق المؤلف", "intellectual_property"),
    (r"التجديد", "renewal"),
    (r"الفسخ|الإنهاء|انتهاء العقد|مدة العقد|المدة", "termination"),
    (r"الضمان|الضمانات|الكفالة", "warranty"),
    (r"التنازل|الحوالة|الباطن", "assignment"),
    (r"الأتعاب|الثمن|المقابل|السداد|الدفع|الأجر|الأجرة|المصروفات|الفواتير|القيمة|المستخلصات|الإيجار", "payment"),
    (r"نطاق|الخدمات|الوظيفة|التوريد|الأعمال|التزامات", "scope_of_services"),
    (r"أحكام ختامية|أحكام عامة|متفرقات|الإخطارات|الموطن|التمهيد|الديباجة|التعريفات|نسخ العقد|ختامية", "other"),
]]


def heading_label(heading: str, lang: str = "en") -> str | None:
    if lang == "ar":
        h = normalize_ar(heading or "")
        for pat, label in HEADING_RULES_AR:
            if re.search(pat, h):
                return label
        return None
    for pat, label in HEADING_RULES:
        if re.search(pat, heading or "", re.I):
            return label
    return None


def apply_heading_prior(heading: str, pred: ClauseType, lang: str = "en") -> ClauseType:
    """Blend a heading cue with the model prediction.

    * heading agrees with model  -> boost confidence
    * heading disagrees          -> trust heading only if model confidence < 0.6
    """
    hl = heading_label(heading, lang)
    if hl is None:
        return pred
    if hl == pred.label:
        return ClauseType(pred.label, round(min(1.0, pred.confidence + 0.25), 4), pred.top_terms, pred.source + "+heading")
    if pred.confidence < 0.6:
        return ClauseType(hl, max(pred.confidence, 0.6), [("heading: " + heading.strip().lower(), 1.0)], "heading-prior")
    return pred


def read_training_csv(path: str | Path) -> tuple[list[str], list[str]]:
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            texts.append(row["text"].strip())
            labels.append(row["label"].strip())
    return texts, labels


def training_paths(lang: str) -> tuple[Path, Path]:
    s = get_settings()
    if lang == "ar":
        return s.data_dir / "clause_training_ar.csv", s.model_dir / "clause_clf_ar.joblib"
    return s.data_dir / "clause_training.csv", s.model_dir / "clause_clf.joblib"


class ClauseClassifier:
    def __init__(self, lang: str = "en", k_best: int | None = None, c: float = 100.0) -> None:
        self.lang = lang
        self.k_best = k_best  # chi2 feature selection (large-corpus model only)
        self.c = c
        self.selector: SelectKBest | None = None
        self.vec: FeatureUnion | None = None
        self.clf: LogisticRegression | None = None
        self.labels: list[str] = []
        self._features: np.ndarray | None = None

    def _make_vectorizer(self) -> FeatureUnion:
        # word n-grams (interpretable) + character n-grams (robust to morphology: liable/liability, شركة/الشركات)
        if self.lang == "ar":
            word = TfidfVectorizer(tokenizer=ar_tokens, token_pattern=None, lowercase=False,
                                   ngram_range=(1, 2), sublinear_tf=True)
            char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                   preprocessor=normalize_ar, lowercase=False)
        elif self.k_best:
            # large corpus: keep stop words ("not", "no", "shall" matter in contracts), drop rare n-grams
            word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=5, max_features=20000)
            char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                   min_df=5, max_features=20000)
        else:
            word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
            char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        return FeatureUnion([("w", word), ("c", char)])

    # ------------------------------------------------------------------ fit
    def fit(self, texts: list[str], labels: list[str],
            reuse_vectorizer_from: "ClauseClassifier | None" = None) -> "ClauseClassifier":
        """Fit. ``reuse_vectorizer_from`` must have been fitted on the same texts (hyper-parameter search)."""
        if reuse_vectorizer_from is not None and reuse_vectorizer_from.vec is not None:
            self.vec = reuse_vectorizer_from.vec
            x = self.vec.transform(texts)
        else:
            self.vec = self._make_vectorizer()
            x = self.vec.fit_transform(texts)
        self._features = self.vec.get_feature_names_out()
        self.selector = None
        if self.k_best and self.k_best < x.shape[1]:
            self.selector = SelectKBest(chi2, k=self.k_best).fit(x, labels)
            x = self.selector.transform(x)
            self._features = self._features[self.selector.get_support()]
        self.clf = LogisticRegression(C=self.c, max_iter=5000, class_weight=None if self.k_best else "balanced")
        self.clf.fit(x, labels)
        self.labels = [str(cls) for cls in self.clf.classes_]
        return self

    def _transform(self, texts: list[str]):
        x = self.vec.transform(texts)
        return self.selector.transform(x) if self.selector is not None else x

    # -------------------------------------------------------------- predict
    def predict_labels(self, texts: list[str]) -> list[str]:
        return [str(v) for v in self.clf.predict(self._transform(texts))]

    def predict(self, texts: list[str], top_terms: int = 5) -> list[ClauseType]:
        if self.vec is None or self.clf is None:
            raise RuntimeError("Classifier is not trained")
        x = self._transform(texts)
        proba = self.clf.predict_proba(x)
        out: list[ClauseType] = []
        for i, p in enumerate(proba):
            j = int(np.argmax(p))
            out.append(
                ClauseType(
                    label=str(self.labels[j]),
                    confidence=round(float(p[j]), 4),
                    top_terms=self._explain(x[i], j, top_terms),
                    source=f"tfidf-logreg-{self.lang}",
                )
            )
        return out

    def _explain(self, row, class_idx: int, k: int) -> list[tuple[str, float]]:
        coef = self.clf.coef_[class_idx]
        coo = row.tocoo()
        # only word-level features are shown (character n-grams are not human-readable)
        contrib = [
            (str(self._features[c])[3:], float(v * coef[c]))
            for c, v in zip(coo.col, coo.data)
            if str(self._features[c]).startswith("w__")
        ]
        contrib.sort(key=lambda t: -t[1])
        return [(t, round(w, 3)) for t, w in contrib[:k] if w > 0]

    # ----------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vec": self.vec, "selector": self.selector, "clf": self.clf, "labels": self.labels,
                     "lang": self.lang, "k_best": self.k_best, "c": self.c}, path)

    @classmethod
    def load(cls, path: str | Path) -> "ClauseClassifier":
        blob = joblib.load(path)
        obj = cls(blob.get("lang", "en"), blob.get("k_best"), blob.get("c", 100.0))
        obj.selector = blob.get("selector")
        obj.vec, obj.clf, obj.labels = blob["vec"], blob["clf"], blob["labels"]
        obj._features = obj.vec.get_feature_names_out()
        if obj.selector is not None:
            obj._features = obj._features[obj.selector.get_support()]
        return obj

    @classmethod
    def load_or_train(cls, lang: str = "en") -> "ClauseClassifier":
        """Load the cached model, retraining if the training CSV is newer."""
        csv_path, model_path = training_paths(lang)
        pretrained = model_path.parent / "clause_clf_en_cuad.joblib"
        if lang == "en" and pretrained.exists():
            try:
                return cls.load(pretrained)
            except Exception as exc:  # e.g. different scikit-learn version
                log.warning("Cannot load %s (%s); falling back to the small seed model. "
                            "Re-run scripts/train_en.py.", pretrained, exc)
        if model_path.exists() and (not csv_path.exists() or model_path.stat().st_mtime >= csv_path.stat().st_mtime):
            try:
                return cls.load(model_path)
            except Exception:  # corrupt / incompatible pickle -> retrain
                pass
        texts, labels = read_training_csv(csv_path)
        obj = cls(lang).fit(texts, labels)
        try:
            obj.save(model_path)
        except OSError:
            pass
        return obj
