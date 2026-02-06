"""
Binary classification F1 for analogy vs non-analogy decisions.

This metric is distinct from inference_f1 (which measures overlap of inference statements).
"""

from __future__ import annotations

from typing import Iterable


def classification_f1(preds: Iterable[bool], labels: Iterable[bool]) -> float:
    preds_list = list(preds)
    labels_list = list(labels)
    if len(preds_list) != len(labels_list) or not preds_list:
        return 0.0

    tp = sum(1 for p, l in zip(preds_list, labels_list) if p and l)
    fp = sum(1 for p, l in zip(preds_list, labels_list) if p and not l)
    fn = sum(1 for p, l in zip(preds_list, labels_list) if not p and l)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)

