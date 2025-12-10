"""
Embedding utilities using sentence-transformers.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable, List

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - optional dependency
    SentenceTransformer = None


@lru_cache(maxsize=2)
def _load_model(model_name: str = "all-MiniLM-L6-v2"):
    if SentenceTransformer is None:
        raise ImportError("sentence-transformers package is required for embeddings")
    return SentenceTransformer(model_name)


def embed_texts(texts: Iterable[str], model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    model = _load_model(model_name)
    return np.asarray(model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False))


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True).clip(min=1e-12)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True).clip(min=1e-12)
    return a_norm @ b_norm.T
