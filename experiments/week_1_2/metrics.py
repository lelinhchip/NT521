"""Chỉ số đánh giá phân loại nhị phân bản vá Correct và Overfitting."""

from itertools import groupby
from math import isfinite
from operator import itemgetter


def evaluate(labels, scores, threshold=0.5, *, positive_label=1):
    """Đánh giá P(correct) với lớp dương là 0 (Overfitting) hoặc 1 (Correct).

    Ma trận nhầm lẫn luôn dùng thứ tự nhãn [0, 1] cho hàng nhãn thật và cột
    nhãn dự đoán. Điểm bằng ngưỡng được gán nhãn 1.
    """
    labels = list(labels)
    scores = [float(score) for score in scores]
    if len(labels) != len(scores) or not labels:
        raise ValueError("Expected equally sized, non-empty labels and scores")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Labels must be binary (0 or 1)")
    if positive_label not in (0, 1):
        raise ValueError("Positive label must be 0 or 1")
    if any(not isfinite(score) or not 0 <= score <= 1 for score in scores):
        raise ValueError("Scores must be finite probabilities in [0, 1]")
    if not isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be a finite number in [0, 1]")

    confusion = [[0, 0], [0, 0]]
    for label, score in zip(labels, scores):
        confusion[int(label)][int(score >= threshold)] += 1
    (tn, fp), (fn, tp) = confusion
    # Đảo cả nhãn và thứ tự điểm không làm thay đổi AUROC nhị phân.
    roc_auc = _roc_auc(labels, scores, tp + fn, tn + fp)
    if positive_label == 0:
        tn, fp, fn, tp = tp, fn, fp, tn

    return {
        "n": len(labels),
        "accuracy": (tn + tp) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "roc_auc": roc_auc,
        "confusion_matrix": confusion,
    }


def _roc_auc(labels, scores, positives, negatives):
    if not positives or not negatives:
        return None

    ordered = sorted(zip(scores, labels), key=itemgetter(0))
    lower_negatives = 0
    credit = 0.0
    for _, group in groupby(ordered, key=itemgetter(0)):
        group_labels = [int(label) for _, label in group]
        tied_positives = sum(group_labels)
        tied_negatives = len(group_labels) - tied_positives
        credit += tied_positives * (lower_negatives + 0.5 * tied_negatives)
        lower_negatives += tied_negatives
    return credit / (positives * negatives)
