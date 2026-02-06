"""
Analogy vs non-analogy AUC metric.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Optional


def _auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    # Mann-Whitney U based AUC
    positives = [(s, l) for s, l in zip(scores, labels) if l == 1]
    negatives = [(s, l) for s, l in zip(scores, labels) if l == 0]
    rank_pairs = sorted([(s, l) for s, l in zip(scores, labels)], key=lambda x: x[0])
    rank_sum_pos = 0.0
    tie_group = []
    for idx, (score, label) in enumerate(rank_pairs, start=1):
        tie_group.append((score, label, idx))
        if idx == len(rank_pairs) or score != rank_pairs[idx][0]:
            avg_rank = sum(t[2] for t in tie_group) / len(tie_group)
            for _, l, _ in tie_group:
                if l == 1:
                    rank_sum_pos += avg_rank
            tie_group = []
    n1 = len(positives)
    n0 = len(negatives)
    u = rank_sum_pos - n1 * (n1 + 1) / 2
    return u / (n1 * n0)


def analogy_auc(model_scores: Iterable[float], labels: Iterable[int]) -> Optional[float]:
    scores = list(model_scores)
    lbls = list(labels)
    if not scores or len(scores) != len(lbls):
        return None
    if any(l not in {0, 1} for l in lbls):
        return None
    positives = sum(1 for l in lbls if l == 1)
    negatives = sum(1 for l in lbls if l == 0)
    if positives == 0 or negatives == 0:
        return None
    return float(_auc(scores, lbls))
