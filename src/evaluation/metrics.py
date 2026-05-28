"""
Evaluation metrics for crisis tweet classification.

Supports:
  - Multi-class (humanitarian)
  - Binary (informativeness)
  - Critical-class recall
  - Per-class breakdown
"""

from typing import Dict, List, Optional, Any
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from collections import defaultdict

from ..datasets.schema import CRITICAL_CLASSES, is_critical_class


def compute_metrics(
    y_true: List[str],
    y_pred: List[str],
    labels: Optional[List[str]] = None,
    critical_classes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        labels: Ordered list of all class labels. If None, inferred from data.
        critical_classes: List of critical class names (canonical form). 
                          Defaults to CRITICAL_CLASSES from schema.

    Returns:
        Dict with keys:
            accuracy, macro_f1, weighted_f1,
            per_class_precision, per_class_recall, per_class_f1,
            critical_recall, critical_recall_detail,
            num_classes, num_samples, confusion_matrix (list-of-lists)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    if critical_classes is None:
        critical_classes = CRITICAL_CLASSES

    # Determine label set
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))

    # Per-class precision/recall/f1
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    per_class = {}
    for i, lbl in enumerate(labels):
        per_class[lbl] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }

    # Macro / weighted F1
    macro_f1 = float(np.mean(f1))
    weighted_support = np.sum(support)
    weighted_f1 = float(np.sum(f1 * support) / weighted_support) if weighted_support > 0 else 0.0

    # Accuracy
    acc = float(accuracy_score(y_true, y_pred))

    # Critical class recall
    critical_recall_scores = {}
    for lbl in labels:
        if is_critical_class(lbl):
            idx = list(labels).index(lbl)
            critical_recall_scores[lbl] = float(recall[idx])

    if critical_recall_scores:
        critical_recall_macro = float(np.mean(list(critical_recall_scores.values())))
        critical_recall_worst = float(min(critical_recall_scores.values()))
        # Support-weighted critical recall
        critical_support_total = sum(
            support[list(labels).index(lbl)]
            for lbl in critical_recall_scores
            if lbl in labels
        )
        if critical_support_total > 0:
            critical_recall_weighted = float(
                sum(
                    recall[list(labels).index(lbl)] * support[list(labels).index(lbl)]
                    for lbl in critical_recall_scores
                    if lbl in labels
                )
                / critical_support_total
            )
        else:
            critical_recall_weighted = 0.0
    else:
        critical_recall_macro = 0.0
        critical_recall_worst = 0.0
        critical_recall_weighted = 0.0

    # Confusion matrix as list-of-lists
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_list = cm.tolist()

    result = {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "critical_recall_macro": critical_recall_macro,
        "critical_recall_weighted": critical_recall_weighted,
        "critical_recall_worst": critical_recall_worst,
        "critical_recall_detail": critical_recall_scores,
        "num_classes": len(labels),
        "num_samples": len(y_true),
        "class_labels": labels,
        "confusion_matrix": cm_list,
    }
    return result


def compute_binary_metrics(
    y_true: List[str],
    y_pred: List[str],
    positive_label: str = "informative",
    y_score: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """
    Compute metrics for binary classification (informativeness).

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        positive_label: The positive class label.
        y_score: Prediction scores for AUC-PR (optional, for models that provide them).

    Returns:
        Dict with F1, precision, recall, AUC-PR, false negative rate.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Map to binary
    y_true_bin = (y_true == positive_label).astype(int)
    y_pred_bin = (y_pred == positive_label).astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_bin, y_pred_bin, average="binary", zero_division=0
    )

    # False negative rate
    fn_mask = (y_true_bin == 1) & (y_pred_bin == 0)
    fn = int(np.sum(fn_mask))
    tp_fn = int(np.sum(y_true_bin == 1))
    fnr = float(fn / tp_fn) if tp_fn > 0 else 0.0

    result = {
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "false_negative_rate": fnr,
        "false_negatives": fn,
        "total_positives": tp_fn,
        "accuracy": float(accuracy_score(y_true_bin, y_pred_bin)),
    }

    # AUC-PR if scores available
    if y_score is not None:
        y_score = np.array(y_score)
        try:
            from sklearn.metrics import average_precision_score
            result["auc_pr"] = float(average_precision_score(y_true_bin, y_score))
        except Exception:
            result["auc_pr"] = None
    else:
        result["auc_pr"] = None

    return result


def aggregate_seed_results(results_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate results across multiple seeds.
    
    Returns mean ± std for numerical metrics.
    """
    if not results_list:
        return {}

    # Find all numerical keys
    numerical_keys = set()
    for r in results_list:
        for k, v in r.items():
            if isinstance(v, (int, float)):
                numerical_keys.add(k)

    aggregated = {}
    for key in sorted(numerical_keys):
        values = [r[key] for r in results_list if key in r]
        if values:
            aggregated[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }

    # Also aggregate per-class if present
    if "per_class" in results_list[0]:
        per_class_agg = defaultdict(lambda: {"precision": [], "recall": [], "f1": []})
        for r in results_list:
            for lbl, metrics in r["per_class"].items():
                for m in ["precision", "recall", "f1"]:
                    per_class_agg[lbl][m].append(metrics[m])
        aggregated["per_class"] = {}
        for lbl, metrics in per_class_agg.items():
            aggregated["per_class"][lbl] = {
                m: {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
                for m, vals in metrics.items()
            }

    return aggregated
