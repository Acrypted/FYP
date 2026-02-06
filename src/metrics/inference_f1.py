"""
Inference overlap F1 between predicted and gold inference strings.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Set


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().strip().strip(".;,!?"))


def inference_f1(predicted: Iterable[str], gold: Iterable[str]) -> float:
    pred_set: Set[str] = {_normalize(p) for p in predicted if p}
    gold_set: Set[str] = {_normalize(g) for g in gold if g}
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
