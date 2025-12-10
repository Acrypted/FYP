"""
Parsers for LLM mapping outputs.
"""

from __future__ import annotations

from typing import Dict, List, Tuple


def normalize_mapping_output(raw: Dict) -> Dict[str, List[str]]:
    nouns = raw.get("mapped_nouns") or []
    verbs = raw.get("mapped_verbs") or []
    relations = raw.get("mapped_relations") or []
    # ensure all items are strings
    nouns = [str(n) for n in nouns]
    verbs = [str(v) for v in verbs]
    relations = [str(r) for r in relations]
    return {"mapped_nouns": nouns, "mapped_verbs": verbs, "mapped_relations": relations}
