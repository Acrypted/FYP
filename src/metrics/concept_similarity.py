"""
Concept Semantic Similarity using cosine similarity over mapped concept pairs.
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
            left, right = parts
            if left and right:
                pairs.append((left.strip(), right.strip()))
    return pairs


def concept_semantic_similarity(mapped_concepts: Iterable[str], model_name: str = "all-MiniLM-L6-v2") -> float:
    pairs = _parse_pairs(mapped_concepts)
    if not pairs:
        return 0.0
    left_texts = [p[0] for p in pairs]
    right_texts = [p[1] for p in pairs]
    left_emb = embed_texts(left_texts, model_name=model_name)
    right_emb = embed_texts(right_texts, model_name=model_name)
    sims = np.diag(cosine_similarity_matrix(left_emb, right_emb))
    if sims.size == 0:
        return 0.0
    return float(np.mean(sims))
