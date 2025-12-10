"""
Relational coverage metric: proportion of relations mapped relative to available relations.
"""

from __future__ import annotations

from typing import Iterable


def relational_coverage(mapped_relations: Iterable[str], available_relations: int | None = None) -> float:
    mapped_count = sum(1 for _ in mapped_relations)
    denom = available_relations if available_relations is not None and available_relations > 0 else mapped_count
    if denom == 0:
        return 0.0
    return mapped_count / denom
