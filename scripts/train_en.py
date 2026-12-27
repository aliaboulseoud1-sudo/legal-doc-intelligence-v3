"""Train the English clause classifier on the CUAD-derived dataset.

    python scripts/train_en.py

Protocol
  * 20% of the CONTRACTS are held out as a test set (no contract is in both sides);
    training clauses that are near copies of a test clause are removed.
  * The model is chosen by 5-fold grouped cross-validation on the training part only,
    among candidates whose train-validation accuracy gap is <= MAX_GAP.
  * The test set is scored once, with the chosen model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.metrics.pairwise import linear_kernel
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ldis.clause_classifier import ClauseClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MAX_GAP = 0.05
CANDIDATES = [(k, c) for k in (8000, 12000) for c in (0.5, 0.7, 1.0, 1.5)]  # (chi2 features, LogReg C)


def split(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(data.text, data.label, data.doc))
    x = TfidfVectorizer(token_pattern=r"[a-z]{2,}").fit_transform(data.text)
    sim = np.concatenate([linear_kernel(x[tr[i:i + 1000]], x[te]).max(1) for i in range(0, len(tr), 1000)])
    return data.iloc[tr[sim < 0.9]].reset_index(drop=True), data.iloc[te].reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "cuad_clauses_en.csv"))
    args = ap.parse_args()
    train, test = split(pd.read_csv(args.csv))
    print(f"train {len(train)}  test {len(test)}", flush=True)

    results = {c: [] for c in CANDIDATES}
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=0).split(train.text, train.label, train.doc)
    for n, (a, b) in enumerate(folds, 1):
        x_tr, y_tr = list(train.text.iloc[a]), list(train.label.iloc[a])
        x_va, y_va = list(train.text.iloc[b]), list(train.label.iloc[b])
        base = ClauseClassifier("en")
        for k, c in CANDIDATES:
            clf = ClauseClassifier("en", k_best=k, c=c).fit(x_tr, y_tr, reuse_vectorizer_from=base)
            base = clf
            pred = clf.predict_labels(x_va)
            results[(k, c)].append((accuracy_score(y_tr, clf.predict_labels(x_tr)), accuracy_score(y_va, pred),
                                    f1_score(y_va, pred, average="macro")))
        print(f"fold {n} done", flush=True)

    summary = {c: np.mean(v, axis=0) for c, v in results.items()}
    for (k, c), (tr_acc, va_acc, f1) in summary.items():
        print(f"k={k:5} C={c:<4} train {tr_acc:.3f}  val {va_acc:.3f}  gap {tr_acc - va_acc:.3f}  macro-F1 {f1:.3f}")
    ok = [c for c, (t, v, _) in summary.items() if t - v <= MAX_GAP]
    if not ok:
        raise SystemExit("No candidate satisfies the gap limit; add smaller C values.")
    k, c = max(ok, key=lambda cand: summary[cand][1])
    print(f"chosen: k={k} C={c}")

    clf = ClauseClassifier("en", k_best=k, c=c).fit(list(train.text), list(train.label))
    pred = np.array(clf.predict_labels(list(test.text)))
    proba_conf = np.array([p.confidence for p in clf.predict(list(test.text), top_terms=0)])
    train_acc = accuracy_score(train.label, clf.predict_labels(list(train.text)))
    test_acc = accuracy_score(test.label, pred)
    report = {
        "n_train": len(train), "n_test": len(test), "k_best": k, "C": c,
        "cv_train_accuracy": float(summary[(k, c)][0]), "cv_val_accuracy": float(summary[(k, c)][1]),
        "train_accuracy": train_acc, "test_accuracy": test_acc, "gap": train_acc - test_acc,
        "test_macro_f1": f1_score(test.label, pred, average="macro"),
        "test_accuracy_by_label_source": {s: float(accuracy_score(g.label, pred[g.index]))
                                          for s, g in test.groupby("source")},
        "test_confidence_thresholds": {str(t): {"coverage": float((proba_conf >= t).mean()),
                                                "accuracy": float(accuracy_score(test.label[proba_conf >= t], pred[proba_conf >= t]))}
                                       for t in (0.3, 0.5, 0.7)},
        "per_class": classification_report(test.label, pred, output_dict=True, zero_division=0),
    }
    out = ROOT / "models"
    clf.save(out / "clause_clf_en_cuad.joblib")
    (out / "metrics_en.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k_: v for k_, v in report.items() if k_ != "per_class"}, indent=2))
    print(classification_report(test.label, pred, zero_division=0))


if __name__ == "__main__":
    main()
