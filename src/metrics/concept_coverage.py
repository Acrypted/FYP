"""
Concept coverage: proportion of key source concepts that were mapped.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Set


def _normalize_concept(c: str) -> str:
    return re.sub(r"\s+", " ", c.lower().strip())


def concept_coverage(mapped_concepts: Iterable[str], key_source_concepts: Optional[Iterable[str]] = None) -> Optional[float]:
    if key_source_concepts is None:
        return None
    gold: Set[str] = {_normalize_concept(c) for c in key_source_concepts if c}
    if not gold:
        return None
    mapped: Set[str] = {_normalize_concept(c) for c in mapped_concepts if c}
    return len(mapped & gold) / len(gold)
