"""Fine-tune a Transformer (default: Legal-BERT) for clause-type classification.

    pip install -r requirements-transformers.txt
    python scripts/train_transformer.py --out models/legalbert-clauses

Then point the system at it:

    export LDIS_BACKEND=auto
    export LDIS_CLASSIFIER_MODEL=models/legalbert-clauses

Input CSV: columns `text,label` (default data/clause_training.csv). The bundled
seed file is tiny (~15 examples/class); for good results train on a real corpus
such as CUAD (https://www.atticusprojectai.org/cuad) mapped to the same CSV format.

NOTE: this script has not been executed in the environment where the project was
generated (no torch/transformers and no network there). It follows the standard
Hugging Face Trainer recipe; expect to tune batch size / epochs for your GPU.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from ldis.clause_classifier import read_training_csv
from ldis.config import get_settings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "ar"], default="en",
                    help="ar: fine-tune AraBERT on data/clause_training_ar.csv (set LDIS_CLASSIFIER_MODEL_AR to the output)")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--base-model", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--test-size", type=float, default=0.25)
    args = ap.parse_args()

    import torch
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments)

    from ldis.clause_classifier import training_paths
    args.csv = args.csv or str(training_paths(args.lang)[0])
    args.base_model = args.base_model or ("aubmindlab/bert-base-arabertv2" if args.lang == "ar" else "nlpaueb/legal-bert-base-uncased")
    args.out = args.out or str(get_settings().model_dir / ("arabert-clauses" if args.lang == "ar" else "legalbert-clauses"))
    texts, labels = read_training_csv(args.csv)
    classes = sorted(set(labels))
    label2id = {c: i for i, c in enumerate(classes)}
    id2label = {i: c for c, i in label2id.items()}
    y = [label2id[l] for l in labels]
    x_tr, x_te, y_tr, y_te = train_test_split(texts, y, test_size=args.test_size, stratify=y, random_state=0)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=len(classes), id2label=id2label, label2id=label2id)

    class DS(torch.utils.data.Dataset):
        def __init__(self, xs, ys):
            self.enc = tok(xs, truncation=True, max_length=args.max_length, padding=True)
            self.ys = ys

        def __len__(self):
            return len(self.ys)

        def __getitem__(self, i):
            item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
            item["labels"] = torch.tensor(self.ys[i])
            return item

    def metrics(p):
        pred = np.argmax(p.predictions, axis=-1)
        return {"accuracy": accuracy_score(p.label_ids, pred), "macro_f1": f1_score(p.label_ids, pred, average="macro")}

    common = dict(output_dir=args.out, num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
                  per_device_eval_batch_size=args.batch_size, learning_rate=args.lr, weight_decay=0.01,
                  save_strategy="epoch", load_best_model_at_end=True, metric_for_best_model="macro_f1",
                  logging_steps=10, report_to="none")
    try:  # argument was renamed across transformers versions
        targs = TrainingArguments(eval_strategy="epoch", **common)
    except TypeError:
        targs = TrainingArguments(evaluation_strategy="epoch", **common)

    trainer = Trainer(model=model, args=targs, train_dataset=DS(x_tr, y_tr), eval_dataset=DS(x_te, y_te),
                      compute_metrics=metrics)
    trainer.train()
    print("final eval:", trainer.evaluate())
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"Saved to {args.out}. Use it with:  export LDIS_CLASSIFIER_MODEL={args.out}")


if __name__ == "__main__":
    main()
