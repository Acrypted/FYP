"""
Mapping size metric: number of mapped elements across nouns, verbs, and relations.
"""

from __future__ import annotations

from typing import Iterable, Set


def mapping_size(mapped_nouns: Iterable[str], mapped_verbs: Iterable[str], mapped_relations: Iterable[str]) -> int:
    uniq: Set[str] = set()
    for seq in (mapped_nouns, mapped_verbs, mapped_relations):
        for item in seq:
            uniq.add(str(item).strip())
    return len(uniq)
