"""
Analogy / metaphor evaluation metrics:
- Analogy Quality Correlation (Pearson, Spearman, MAE)
- Structural Consistency Score
- Mean Semantic Similarity of mapped concept pairs

The module accepts a list of analogy instances and returns per-instance and overall metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union, Any

import numpy as np
import scipy.stats as stats

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - optional dependency
    SentenceTransformer = None


Vector = np.ndarray
EmbeddingFn = Callable[[Sequence[str]], np.ndarray]


@dataclass
class AnalogyInstance:
    """
    Represents one analogy item.
    """

    mapping: List[Tuple[str, str]]
    relation_mappings: Optional[List[Tuple[str, str, Mapping[str, str]]]] = None
    model_score: Optional[float] = None
    human_score: Optional[float] = None


def _default_embedder(model_name: str = "all-MiniLM-L6-v2") -> EmbeddingFn:
    """
    Loads a sentence-transformers model lazily and returns a batch embed function.
    """

    model_cache: Dict[str, SentenceTransformer] = {}

    def _embed(texts: Sequence[str]) -> np.ndarray:
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers is required for default embeddings")
        if model_name not in model_cache:
            model_cache[model_name] = SentenceTransformer(model_name)
        return np.asarray(model_cache[model_name].encode(list(texts), convert_to_numpy=True, show_progress_bar=False))

    return _embed


def _as_batch_embedder(embedding_fn: Union[EmbeddingFn, Callable[[str], np.ndarray]]) -> EmbeddingFn:
    """
    Wraps a single-string embedder to act as a batch embedder if needed.
    """

    def _batch(texts: Sequence[str]) -> np.ndarray:
        try:
            vecs = embedding_fn(texts)  # type: ignore[arg-type]
            arr = np.asarray(vecs)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return arr
        except Exception:
            # Fallback: apply per item
            stacked: List[np.ndarray] = [np.asarray(embedding_fn(t)) for t in texts]  # type: ignore[call-arg]
            return np.vstack([v.reshape(1, -1) if v.ndim == 1 else v for v in stacked])

    return _batch


def cosine_similarity(vec1: Vector, vec2: Vector) -> float:
    """
    Compute cosine similarity between two vectors.
    """

    denom = float(np.linalg.norm(vec1) * np.linalg.norm(vec2))
    if denom == 0.0:
        return 0.0
    return float(np.dot(vec1, vec2) / denom)


def mean_semantic_similarity(mapping: List[Tuple[str, str]], embedding_fn: EmbeddingFn) -> float:
    """
    Mean cosine similarity across mapped concept pairs.
    """

    if not mapping:
        return 0.0
    left = [s for s, _ in mapping]
    right = [t for _, t in mapping]
    all_texts = left + right
    embeddings = embedding_fn(all_texts)
    if embeddings.size == 0:
        return 0.0
    dim = embeddings.shape[1]
    left_vecs = embeddings[: len(left)].reshape(len(left), dim)
    right_vecs = embeddings[len(left) :].reshape(len(right), dim)
    sims = [cosine_similarity(lv, rv) for lv, rv in zip(left_vecs, right_vecs)]
    if not sims:
        return 0.0
    return float(np.mean(sims))


def structural_consistency_score(
    mapping: List[Tuple[str, str]], relation_mappings: Optional[List[Tuple[str, str, Mapping[str, str]]]] = None
) -> float:
    """
    Structural Consistency Score (Version B): R_good / R_mapped.

    A relation is “good” if arguments align one-to-one with the concept mapping, with no cross-mapping violations.
    If no relations are provided, returns 1.0 when the base mapping is one-to-one, else 0.0.
    """

    # Base mapping consistency check
    src_to_tgt: Dict[str, str] = {}
    tgt_to_src: Dict[str, str] = {}
    for s, t in mapping:
        if s in src_to_tgt and src_to_tgt[s] != t:
            return 0.0
        if t in tgt_to_src and tgt_to_src[t] != s:
            return 0.0
        src_to_tgt[s] = t
        tgt_to_src[t] = s

    if not relation_mappings:
        return 1.0 if mapping else 0.0

    r_mapped = 0
    r_good = 0

    for _, _, arg_map in relation_mappings:
        if not arg_map:
            continue
        r_mapped += 1
        consistent = True
        for s_arg, t_arg in arg_map.items():
            mapped = src_to_tgt.get(s_arg)
            if mapped is not None and mapped != t_arg:
                consistent = False
                break
            reverse_mapped = tgt_to_src.get(t_arg)
            if reverse_mapped is not None and reverse_mapped != s_arg:
                consistent = False
                break
        if consistent:
            for s_arg, t_arg in arg_map.items():
                src_to_tgt[s_arg] = t_arg
                tgt_to_src[t_arg] = s_arg
            r_good += 1

    if r_mapped == 0:
        return 1.0
    return r_good / r_mapped


def correlation_metrics(model_scores: List[Optional[float]], human_scores: List[Optional[float]]) -> Dict[str, Optional[float]]:
    """
    Compute Pearson, Spearman correlations and MAE between model and human scores.
    """

    paired = [(m, h) for m, h in zip(model_scores, human_scores) if m is not None and h is not None]
    if len(paired) < 2:
        return {"pearson_r": None, "pearson_p": None, "spearman_r": None, "spearman_p": None, "mae": None}

    model = np.array([p[0] for p in paired], dtype=float)
    human = np.array([p[1] for p in paired], dtype=float)

    pearson_r, pearson_p = stats.pearsonr(model, human)
    spearman_r, spearman_p = stats.spearmanr(model, human)
    mae = float(np.mean(np.abs(model - human)))

    return {
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r),
        "spearman_p": float(spearman_p),
        "mae": mae,
    }


def evaluate_instances(
    instances: Iterable[AnalogyInstance],
    embedding_fn: Optional[Union[EmbeddingFn, Callable[[str], np.ndarray]]] = None,
    embedding_model: str = "all-MiniLM-L6-v2",
) -> Dict[str, Any]:
    """
    Evaluate a collection of analogy instances.
    """

    batch_embed = _as_batch_embedder(embedding_fn or _default_embedder(embedding_model))

    per_instance: List[Dict[str, Any]] = []
    model_scores: List[Optional[float]] = []
    human_scores: List[Optional[float]] = []

    for inst in instances:
        sem_sim = mean_semantic_similarity(inst.mapping, batch_embed)
        struct_cons = structural_consistency_score(inst.mapping, inst.relation_mappings)
        per_instance.append(
            {
                "semantic_similarity": sem_sim,
                "structural_consistency": struct_cons,
                "model_score": inst.model_score,
                "human_score": inst.human_score,
            }
        )
        model_scores.append(inst.model_score)
        human_scores.append(inst.human_score)

    overall = correlation_metrics(model_scores, human_scores)

    return {"per_instance": per_instance, "overall": overall}


if __name__ == "__main__":
    # Example usage with a toy embedder (random vectors for demonstration).
    rng = np.random.default_rng(0)

    def toy_embedder(texts: Sequence[str]) -> np.ndarray:
        return rng.normal(size=(len(texts), 8))

    sample_instances = [
        AnalogyInstance(
            mapping=[("army", "radiation"), ("fortress", "tumor"), ("commander", "doctor")],
            relation_mappings=[
                ("attack(commander, fortress)", "target(doctor, tumor)", {"commander": "doctor", "fortress": "tumor"})
            ],
            model_score=7.8,
            human_score=8.5,
        ),
        AnalogyInstance(
            mapping=[("sun", "bulb"), ("planet", "electron")],
            relation_mappings=None,
            model_score=3.2,
            human_score=2.9,
        ),
    ]

    evaluation = evaluate_instances(sample_instances, embedding_fn=toy_embedder)
    print("Per-instance metrics:", evaluation["per_instance"])
    print("Overall metrics:", evaluation["overall"])
