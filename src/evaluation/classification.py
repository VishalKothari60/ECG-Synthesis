"""Classification metrics for N/S/V beat classification."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

CLASS_NAMES = ("N", "S", "V")


def classification_report(y_true, y_pred) -> dict:
    """Macro-F1 plus per-class precision (+P), recall (Se) and F1, and the confusion matrix.

    Rows of the confusion matrix are true classes, columns predicted classes.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(CLASS_NAMES)))
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    report = {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    for i, name in enumerate(CLASS_NAMES):
        report[name] = {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(support[i]),
        }
    return report


def format_report(rep: dict) -> str:
    lines = [f"macro-F1 {rep['macro_f1']:.4f}   accuracy {rep['accuracy']:.4f}"]
    for name in CLASS_NAMES:
        c = rep[name]
        lines.append(f"  {name}: F1 {c['f1']:.4f}  Se {c['recall']:.4f}  +P {c['precision']:.4f}  (n={c['support']})")
    return "\n".join(lines)
