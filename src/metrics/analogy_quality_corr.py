"""
Canonical Analogy Quality Correlation wrapper.
Delegates to correlation_metrics in analogy_evaluator to keep a single definition.
"""

from __future__ import annotations

from typing import Iterable, Optional, Dict

from .analogy_evaluator import correlation_metrics


def analogy_quality_correlation(model_scores: Iterable[float], human_scores: Iterable[float]) -> Optional[float]:
    metrics: Dict[str, Optional[float]] = correlation_metrics(list(model_scores), list(human_scores))
    return metrics.get("pearson_r")
