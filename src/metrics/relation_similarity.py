"""
Utility metric: average semantic similarity of mapped relations.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from ..embeddings.encode import embed_texts, cosine_similarity_matrix


def relation_similarity(mapped_relations: Iterable[str], model_name: str = "all-MiniLM-L6-v2") -> float:
    relations = list(mapped_relations)
    if not relations:
        return 0.0
    left = [rel.split("->")[0].strip() for rel in relations]
    right = [rel.split("->")[-1].strip() for rel in relations]
    left_emb = embed_texts(left, model_name=model_name)
    right_emb = embed_texts(right, model_name=model_name)
    sims = np.diag(cosine_similarity_matrix(left_emb, right_emb))
    if sims.size == 0:
        return 0.0
    return float(np.mean(sims))
