"""
Structural Consistency Score (Version B) canonical wrapper.

Delegates to src.metrics.analogy_evaluator.structural_consistency_score so there is a single implementation.
"""

from __future__ import annotations

from typing import List, Mapping, Tuple

from .analogy_evaluator import structural_consistency_score as _structural_consistency_score


def structural_consistency_score(
    mapping: List[Tuple[str, str]], relation_mappings: List[Tuple[str, str, Mapping[str, str]]]
) -> float:
    return _structural_consistency_score(mapping, relation_mappings)

