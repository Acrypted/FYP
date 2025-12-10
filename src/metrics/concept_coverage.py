"""
Concept coverage metric: proportion of unique concepts accounted for by the mapping.
"""

from __future__ import annotations

import re
from typing import Iterable


def _extract_candidate_concepts(text: str) -> set:
    return {tok.lower() for tok in re.findall(r"[A-Za-z]{3,}", text)}


def concept_coverage(mapped_concepts: Iterable[str], source_text: str, target_text: str) -> float:
    mapped_set = set()
    for entry in mapped_concepts:
        for tok in re.findall(r"[A-Za-z]{3,}", entry):
            mapped_set.add(tok.lower())
    all_concepts = _extract_candidate_concepts(source_text) | _extract_candidate_concepts(target_text)
    if not all_concepts:
        return 0.0
    return len(mapped_set) / len(all_concepts)
