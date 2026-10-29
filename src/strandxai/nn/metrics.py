"""Classification and reverse-complement consistency metrics.

Implemented directly on NumPy arrays rather than pulling in scikit-learn: the
quantities are simple, and keeping the dependency list short means the Step 1
benchmark and its checks stay installable anywhere.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    """Binary confusion matrix as named counts."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    return {
        "tn": int(np.sum((y_true == 0) & (y_pred == 0))),
        "fp": int(np.sum((y_true == 0) & (y_pred == 1))),
        "fn": int(np.sum((y_true == 1) & (y_pred == 0))),
        "tp": int(np.sum((y_true == 1) & (y_pred == 1))),
    }


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """ROC-AUC via the rank (Mann-Whitney U) identity, with tie correction.

    Returns NaN when one class is absent, where AUC is undefined.
    """
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # Average the ranks of tied scores so ties contribute 0.5, not 0 or 1.
    sorted_scores = scores[order]
    start = 0
    for end in range(1, len(sorted_scores) + 1):
        if end == len(sorted_scores) or sorted_scores[end] != sorted_scores[start]:
            if end - start > 1:
                ranks[order[start:end]] = ranks[order[start:end]].mean()
            start = end
    rank_sum = float(np.sum(ranks[y_true == 1]))
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def classification_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    """Accuracy, positive-class precision/recall, macro-F1, ROC-AUC, confusion."""
    y_true = np.asarray(y_true).astype(int)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    y_pred = (probabilities >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    precision, recall, f1_pos = _prf(cm["tp"], cm["fp"], cm["fn"])
    # Macro-F1 averages the two classes, so the negative class counts equally.
    _, _, f1_neg = _prf(cm["tn"], cm["fn"], cm["fp"])

    total = len(y_true)
    return {
        "n": total,
        "accuracy": float((cm["tp"] + cm["tn"]) / total) if total else float("nan"),
        "precision": float(precision),
        "recall": float(recall),
        "f1_positive": float(f1_pos),
        "f1_negative": float(f1_neg),
        "macro_f1": float((f1_pos + f1_neg) / 2),
        "roc_auc": float(roc_auc(y_true, probabilities)),
        "confusion_matrix": cm,
    }


def rc_consistency_metrics(
    y_true: np.ndarray,
    prob_forward: np.ndarray,
    prob_reverse: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """How far a model's predictions move under a label-preserving RC flip.

    The benchmark guarantees ``label(rc(s)) == label(s)``, so any disagreement
    here is the model's, not the data's. Prediction consistency is *not*
    explanation consistency; that is tested in a later step.
    """
    y_true = np.asarray(y_true).astype(int)
    prob_forward = np.asarray(prob_forward, dtype=np.float64)
    prob_reverse = np.asarray(prob_reverse, dtype=np.float64)
    if not (len(y_true) == len(prob_forward) == len(prob_reverse)):
        raise ValueError("forward, reverse and label arrays must align")

    pred_forward = (prob_forward >= threshold).astype(int)
    pred_reverse = (prob_reverse >= threshold).astype(int)
    agree = pred_forward == pred_reverse
    delta = np.abs(prob_forward - prob_reverse)

    forward_metrics = classification_metrics(y_true, prob_forward, threshold)
    reverse_metrics = classification_metrics(y_true, prob_reverse, threshold)

    correlation = float("nan")
    if np.std(prob_forward) > 0 and np.std(prob_reverse) > 0:
        correlation = float(np.corrcoef(prob_forward, prob_reverse)[0, 1])

    return {
        "n": int(len(y_true)),
        "agreement_rate": float(np.mean(agree)),
        "flip_fraction": float(np.mean(~agree)),
        "mean_abs_prob_diff": float(np.mean(delta)),
        "median_abs_prob_diff": float(np.median(delta)),
        "max_abs_prob_diff": float(np.max(delta)) if len(delta) else float("nan"),
        "prob_correlation": correlation,
        "accuracy_forward": forward_metrics["accuracy"],
        "accuracy_reverse": reverse_metrics["accuracy"],
        "accuracy_drop": float(
            forward_metrics["accuracy"] - reverse_metrics["accuracy"]
        ),
        "roc_auc_forward": forward_metrics["roc_auc"],
        "roc_auc_reverse": reverse_metrics["roc_auc"],
        "macro_f1_forward": forward_metrics["macro_f1"],
        "macro_f1_reverse": reverse_metrics["macro_f1"],
    }


def aggregate(values: list[float]) -> dict[str, float]:
    """Mean and population standard deviation across seeds, NaNs ignored."""
    array = np.asarray([v for v in values if v is not None], dtype=np.float64)
    array = array[~np.isnan(array)]
    if array.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
        "n": int(array.size),
    }
