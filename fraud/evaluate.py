"""Metrics that stay meaningful when only a few percent of rows are fraud."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def threshold_at_fpr(y, score, max_fpr=0.01) -> float:
    """Lowest cutoff that flags at most max_fpr of genuine transactions (score > cutoff)."""
    genuine = np.sort(np.asarray(score)[np.asarray(y) == 0])[::-1]
    return float(genuine[int(np.floor(max_fpr * len(genuine)))])


def report(y, score, threshold, amount) -> dict:
    y, score, amount = np.asarray(y), np.asarray(score), np.asarray(amount, dtype=float)
    flagged, fraud = score > threshold, y == 1
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "recall": float(flagged[fraud].mean()),
        "precision": float(fraud[flagged].mean()) if flagged.any() else 0.0,
        "false_positive_rate": float(flagged[~fraud].mean()),
        "fraud_amount_caught": float(amount[flagged & fraud].sum() / amount[fraud].sum()),
        "threshold": float(threshold),
    }
