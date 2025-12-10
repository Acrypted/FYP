"""
Analogy Quality Correlation: Pearson r between model and human scores.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np


def analogy_quality_correlation(model_scores: Iterable[float], human_scores: Iterable[float]) -> Optional[float]:
    model_arr = np.array(list(model_scores), dtype=float)
    human_arr = np.array(list(human_scores), dtype=float)
    mask = ~np.isnan(model_arr) & ~np.isnan(human_arr)
    model_arr = model_arr[mask]
    human_arr = human_arr[mask]
    if model_arr.size < 2 or human_arr.size < 2:
        return None
    cov = np.cov(model_arr, human_arr, ddof=1)
    if cov.shape == (2, 2):
        denom = np.sqrt(cov[0, 0] * cov[1, 1])
        if denom == 0:
            return None
        return float(cov[0, 1] / denom)
    return None
