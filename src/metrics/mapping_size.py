"""
Mapping size metric: number of mapped elements across nouns, verbs, and relations.
"""

from __future__ import annotations

from typing import Iterable


def mapping_size(mapped_nouns: Iterable[str], mapped_verbs: Iterable[str], mapped_relations: Iterable[str]) -> int:
    return sum(1 for _ in mapped_nouns) + sum(1 for _ in mapped_verbs) + sum(1 for _ in mapped_relations)
