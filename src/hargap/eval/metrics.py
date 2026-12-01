"""Evaluation metrics: per-subject macro-F1, balanced accuracy, recall, and confusion matrix."""

from typing import Dict, Any, List
import numpy as np
from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    recall_score,
    accuracy_score,
    confusion_matrix,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> Dict[str, Any]:
    """Computes full suite of classification metrics for an evaluation partition."""
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    
    # Per-class recall
    recalls = recall_score(y_true, y_pred, average=None, zero_division=0)
    per_class_recalls = {int(i): float(recalls[i]) for i in range(len(recalls))}
    
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))

    return {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": bal_acc,
        "accuracy": acc,
        "per_class_recall": per_class_recalls,
        "confusion_matrix": cm.tolist(),
        "n_samples": len(y_true),
    }


def assess_degeneracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> Dict[str, Any]:
    """
    Flags a model whose predictions cannot support any interpretation.

    A run is degenerate when it predicts fewer than two distinct classes, or when
    its balanced accuracy is not above chance (1 / number of classes present in
    y_true). Balanced accuracy is used because its chance level is exact for any
    class distribution, unlike macro-F1.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) == 0:
        return {
            "n_predicted_classes": 0, "n_true_classes": 0, "top_predicted_class": None,
            "top_predicted_share": 0.0, "chance_balanced_accuracy": 0.0,
            "balanced_accuracy": 0.0, "degenerate": True, "degenerate_reasons": ["empty_evaluation_set"],
        }
    pred_classes, pred_counts = np.unique(y_pred, return_counts=True)
    true_classes = np.unique(y_true)
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    chance = 1.0 / float(len(true_classes))
    reasons: List[str] = []
    if len(pred_classes) < 2:
        reasons.append("fewer_than_two_predicted_classes")
    if bal_acc <= chance:
        reasons.append("balanced_accuracy_not_above_chance")
    top = int(np.argmax(pred_counts))
    return {
        "n_predicted_classes": int(len(pred_classes)),
        "n_true_classes": int(len(true_classes)),
        "n_classes_total": int(n_classes),
        "top_predicted_class": int(pred_classes[top]),
        "top_predicted_share": float(pred_counts[top] / len(y_pred)),
        "chance_balanced_accuracy": chance,
        "balanced_accuracy": bal_acc,
        "degenerate": bool(reasons),
        "degenerate_reasons": reasons,
    }


def aggregate_per_subject_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subjects: np.ndarray
) -> Dict[int, float]:
    """
    Computes macro-F1 partitioned by subject ID.
    Used under P1 to measure per-subject performance on test windows,
    enabling paired statistical testing with P2 LOSO scores.
    """
    unique_subs = np.unique(subjects)
    scores = {}
    for s in unique_subs:
        mask = (subjects == s)
        s_true = y_true[mask]
        s_pred = y_pred[mask]
        if len(s_true) > 0:
            score = float(f1_score(s_true, s_pred, average="macro", zero_division=0))
            scores[int(s)] = score
    return scores
