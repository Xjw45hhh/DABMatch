"""Single-label classification metrics from integer labels and raw logits.

    accuracy, macro_precision, macro_recall, macro_f1, weighted_f1, mAP, tail-mAP

Per-class statistics use the fixed model class set. mAP averages AP only over
classes with a positive example in the evaluation split. AP uses continuous
softmax probabilities; decision metrics use exactly one argmax class per image.
"""
from numbers import Integral

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
)


# Match the project's fixed MUSeg tail classes, independently of label sampling.
MUSEG_TAIL_CLASS_NAMES = ("container", "door", "person", "rescue equipment")


def _as_numpy(value):
    """Accept NumPy inputs and detached PyTorch tensors, including CUDA tensors."""
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def predict(logits):
    """Return (class_ids[N], softmax_probabilities[N, C]).

    All finite score rows select exactly one class even when every logit is
    negative. Equal maximum logits select the first class ID. Argmax is taken
    from logits before softmax to preserve the winner under numerical saturation.
    """
    scores = np.asarray(_as_numpy(logits), dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
        raise ValueError("logits must be a nonempty [N, C] matrix")
    if not np.isfinite(scores).all():
        raise ValueError("logits contain NaN or infinity")
    predicted = scores.argmax(axis=1).astype(np.int64, copy=False)
    # Max subtraction avoids exp overflow. Extremely negative differences may
    # underflow to zero, which is valid; each row retains exp(0) == 1.
    with np.errstate(over="ignore", under="ignore"):
        probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return predicted, probabilities


def compute_metrics(targets, logits, class_names=None, tail_class_ids=None):
    """Compute flat single-label metric keys without an eval/test prefix.

    ``targets`` must contain one integer class ID per image, not one-hot labels.
    Macro metrics include every configured class, assigning zero to undefined
    precision/recall/F1. Per-class AP is zero for an absent class; aggregate mAP
    excludes such classes. tail-mAP follows the same positive-support rule, using
    the project's fixed MUSeg tail names by default, or explicit tail_class_ids.
    Values are proportions (0..1), support values are ints.
    """
    predicted, probabilities = predict(logits)
    labels = _as_numpy(targets)
    n_samples, n_classes = probabilities.shape
    if labels.ndim != 1 or labels.shape[0] != n_samples:
        raise ValueError("targets must have shape [N] matching the logits rows")
    if labels.dtype.kind not in "iu":
        raise ValueError("targets must contain integer class IDs")
    if (labels < 0).any() or (labels >= n_classes).any():
        raise ValueError(f"target class IDs must be in [0, {n_classes - 1}]")
    labels = labels.astype(np.int64, copy=False)
    if class_names is None:
        names = [f"Class_{c}" for c in range(n_classes)]
    elif isinstance(class_names, (str, bytes)):
        raise ValueError("class_names must be a sequence of distinct names")
    else:
        names = [str(name) for name in class_names]
    if len(names) != n_classes or len(set(names)) != n_classes or any(not name for name in names):
        raise ValueError("class_names must contain one distinct nonempty name per class")
    if tail_class_ids is None:
        tail_ids = {c for c, name in enumerate(names) if name in MUSEG_TAIL_CLASS_NAMES}
    else:
        tail_values = list(tail_class_ids)
        if any(isinstance(c, bool) or not isinstance(c, Integral) or not 0 <= c < n_classes
               for c in tail_values):
            raise ValueError("tail_class_ids must contain integer IDs within the class range")
        tail_ids = set(tail_values)

    class_ids = np.arange(n_classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=class_ids, average=None, zero_division=0,
    )
    metrics = {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(f1_score(
            labels, predicted, labels=class_ids, average="weighted", zero_division=0,
        )),
    }
    positive_aps, tail_aps = [], []
    for c, name in enumerate(names):
        ap = float(average_precision_score(labels == c, probabilities[:, c])) if support[c] else 0.0
        if support[c]:
            positive_aps.append(ap)
            if c in tail_ids:
                tail_aps.append(ap)
        prefix = f"per_class/{name}/"
        metrics[prefix + "precision"] = float(precision[c])
        metrics[prefix + "recall"] = float(recall[c])
        metrics[prefix + "f1"] = float(f1[c])
        metrics[prefix + "AP"] = ap
        metrics[prefix + "support"] = int(support[c])
        metrics[prefix + "is_tail"] = int(c in tail_ids)
    metrics["mAP"] = float(np.mean(positive_aps))
    metrics["tail-mAP"] = float(np.mean(tail_aps)) if tail_aps else 0.0
    metrics["tail_class_count"] = len(tail_ids)
    metrics["tail_evaluated_class_count"] = len(tail_aps)
    return metrics


def format_report(metrics, class_names):
    """Format all class APs and decision metrics in fixed class-ID order."""
    width = max(28, *(len(name) for name in class_names))
    header = (f"{'Class':<{width}} {'#Pos':>6} {'AP':>9} {'Precision':>9} "
              f"{'Recall':>9} {'F1':>9} {'Tail':>5}")
    lines = [
        f"Macro-P={metrics['macro_precision']:.4f} Macro-R={metrics['macro_recall']:.4f} "
        f"Weighted-F1={metrics['weighted_f1']:.4f}",
        "-" * len(header), header, "-" * len(header),
    ]
    tails = []
    for name in class_names:
        prefix = f"per_class/{name}/"
        is_tail = bool(metrics[prefix + "is_tail"])
        if is_tail:
            tails.append(name)
        lines.append(
            f"{name:<{width}} {metrics[prefix + 'support']:>6d} "
            f"{metrics[prefix + 'AP']:>9.4f} {metrics[prefix + 'precision']:>9.4f} "
            f"{metrics[prefix + 'recall']:>9.4f} {metrics[prefix + 'f1']:>9.4f} "
            f"{'yes' if is_tail else '-':>5}"
        )
    lines.extend([
        "-" * len(header),
        f"Tail classes: {', '.join(tails) if tails else '(none)'} "
        f"(evaluated {metrics['tail_evaluated_class_count']}/{metrics['tail_class_count']})",
        "AP uses softmax scores; mAP/tail-mAP exclude classes with #Pos=0.",
    ])
    return "\n".join(lines)
