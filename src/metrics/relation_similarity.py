"""
Average semantic similarity of mapped relations (predicate-only), robust to arrow formats.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Tuple

import numpy as np

from ..embeddings.encode import embed_texts, cosine_similarity_matrix


PAIR_SPLITTER = re.compile(r"\s*(?:->|→|to)\s*")


def _parse_pairs(entries: Iterable[str]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for entry in entries:
        parts = PAIR_SPLITTER.split(entry)
        if len(parts) == 2:
            left = parts[0].split("(")[0].strip()
            right = parts[1].split("(")[0].strip()
            if left and right:
                pairs.append((left, right))
    return pairs


def relation_similarity(mapped_relations: Iterable[str], model_name: str = "all-MiniLM-L6-v2") -> float:
    pairs = _parse_pairs(mapped_relations)
    if not pairs:
        return 0.0
    left = [p[0] for p in pairs]
    right = [p[1] for p in pairs]
    left_emb = embed_texts(left, model_name=model_name)
    right_emb = embed_texts(right, model_name=model_name)
    sims = np.diag(cosine_similarity_matrix(left_emb, right_emb))
    if sims.size == 0:
        return 0.0
    return float(np.mean(sims))
