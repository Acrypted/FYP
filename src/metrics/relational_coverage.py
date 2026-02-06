"""
Relational coverage: mapped_relations / available_relations.
Requires a real denominator; returns None if unavailable.
"""

from __future__ import annotations

from typing import Iterable, Optional


def relational_coverage(mapped_relations: Iterable[str], available_relations: Optional[int] = None) -> Optional[float]:
    mapped_count = sum(1 for _ in mapped_relations)
    if available_relations is None or available_relations <= 0:
        return None
    return mapped_count / available_relations
