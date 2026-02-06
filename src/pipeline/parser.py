"""
Parsers for LLM mapping outputs.
"""

from __future__ import annotations

from typing import Dict, List, Tuple


def _dedup_pairs(pairs: List[str]) -> List[str]:
    """Remove duplicates and identity mappings like 'x -> x' (case-insensitive)."""
    seen = set()
    cleaned: List[str] = []
    for p in pairs:
        if "->" in p:
            left, right = [s.strip() for s in p.split("->", 1)]
            if left.casefold() == right.casefold():
                continue
        key = p.strip().casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(p)
    return cleaned


def normalize_mapping_output(raw: Dict) -> Dict[str, List[str]]:
    nouns = raw.get("mapped_nouns") or []
    verbs = raw.get("mapped_verbs") or []
    relations = raw.get("mapped_relations") or []
    # ensure all items are strings
    nouns = _dedup_pairs([str(n) for n in nouns])
    verbs = _dedup_pairs([str(v) for v in verbs])
    relations = _dedup_pairs([str(r) for r in relations])
    return {"mapped_nouns": nouns, "mapped_verbs": verbs, "mapped_relations": relations}
