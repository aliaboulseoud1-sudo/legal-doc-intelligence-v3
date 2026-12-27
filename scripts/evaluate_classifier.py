"""Cross-validate the clause classifier on data/clause_training.csv.

Usage:  python scripts/evaluate_classifier.py [--folds 5]

Reports accuracy and macro-F1 over stratified folds, plus the most confused
label pairs. The seed dataset is small (a few examples per class), so treat the
numbers as a smoke test, not a benchmark - replace/extend the CSV with your own
labelled clauses (e.g. CUAD) for real evaluation.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from ldis.clause_classifier import ClauseClassifier, read_training_csv, training_paths
from ldis.config import get_settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--lang", choices=["en", "ar"], default="en")
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()
    if args.csv is None:
        args.csv = str(training_paths(args.lang)[0])

    texts, labels = read_training_csv(args.csv)
    x, y = np.array(texts, dtype=object), np.array(labels)
    print(f"{len(y)} examples, {len(set(y))} classes, {Counter(y).most_common()[-1][1]}+ per class")

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=0)
    y_true, y_pred = [], []
    for tr, te in skf.split(x, y):
        clf = ClauseClassifier(args.lang).fit(list(x[tr]), list(y[tr]))
        y_pred += [p.label for p in clf.predict(list(x[te]))]
        y_true += list(y[te])

    print(f"accuracy : {accuracy_score(y_true, y_pred):.3f}")
    print(f"macro-F1 : {f1_score(y_true, y_pred, average='macro'):.3f}")
    confused = Counter((t, p) for t, p in zip(y_true, y_pred) if t != p)
    if confused:
        print("most confused (true -> predicted):")
        for (t, p), n in confused.most_common(6):
            print(f"  {t:24} -> {p:24} x{n}")


if __name__ == "__main__":
    main()
