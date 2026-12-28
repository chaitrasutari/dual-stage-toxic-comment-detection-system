"""Evaluate stage one on the Jigsaw test split, which it never saw in training.

Writes the threshold sweep to demo/holdout_metrics.csv and prints a summary.
The Jigsaw test ids do not appear in train.csv, so this is a genuine held-out
measurement rather than a score on training data.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw_data" / "jigsaw-toxic-comment-classification-challenge"
MODEL = ROOT / "models" / "toxic_comment_classifier_binary_metrics.joblib"
OUT = Path(__file__).resolve().parent / "holdout_metrics.csv"
LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


def load_holdout() -> pd.DataFrame:
    labels = pd.read_csv(RAW / "test_labels" / "test_labels.csv")
    labels = labels[labels["toxic"] != -1]  # Kaggle scored only these rows
    comments = pd.read_csv(RAW / "test" / "test.csv")
    data = comments.merge(labels, on="id")
    # Stage one predicts "any toxic label", which is how it was trained.
    data["any_toxic"] = (data[LABELS].sum(axis=1) > 0).astype(int)
    return data


def main() -> None:
    data = load_holdout()
    model = joblib.load(MODEL)
    probabilities = model.predict_proba(data["comment_text"].fillna(""))[:, 1]
    truth = data["any_toxic"].to_numpy()

    print(f"Held-out comments: {len(data):,} | toxic: {truth.mean():.2%}")
    print(f"ROC-AUC {roc_auc_score(truth, probabilities):.4f} | "
          f"average precision {average_precision_score(truth, probabilities):.4f}")

    precision, recall, cuts = precision_recall_curve(truth, probabilities)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(np.argmax(f1[:-1]))
    print(f"Best F1 {f1[best]:.4f} at threshold {cuts[best]:.3f} "
          f"(precision {precision[best]:.3f}, recall {recall[best]:.3f})")

    rows = []
    for cut in np.round(np.arange(0.05, 1.0, 0.05), 2):
        predicted = probabilities >= cut
        true_positive = int((predicted & (truth == 1)).sum())
        p = true_positive / max(int(predicted.sum()), 1)
        r = true_positive / max(int((truth == 1).sum()), 1)
        rows.append({"threshold": cut, "precision": round(p, 4),
                     "recall": round(r, 4),
                     "f1": round(2 * p * r / max(p + r, 1e-12), 4),
                     "flagged": int(predicted.sum())})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"Wrote {OUT}")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
