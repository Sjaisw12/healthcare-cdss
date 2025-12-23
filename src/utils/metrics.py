import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    classification_report
)

# -------------------------------------------------
# Compute confusion-matrix-based metrics
# -------------------------------------------------
def compute_confusion_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    recall = tp / (tp + fn) if (tp + fn) else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    specificity = tn / (tn + fp) if (tn + fp) else 0

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "recall": round(recall, 3),
        "precision": round(precision, 3),
        "specificity": round(specificity, 3),
    }

# -------------------------------------------------
# Evaluate probabilistic model with threshold
# -------------------------------------------------
def evaluate_model(y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)

    roc_auc = roc_auc_score(y_true, probs)
    metrics = compute_confusion_metrics(y_true, preds)

    return {
        "roc_auc": round(roc_auc, 3),
        **metrics,
        "report": classification_report(y_true, preds, output_dict=True)
    }
