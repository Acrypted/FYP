"""
Evaluation runner that drives the full analogy pipeline.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from llm_clients import LLMClient, load_model

from .loader import AnalogyItem, load_corpus
from .parser import normalize_mapping_output
from .prompts import classification_prompt, mapping_prompt, quality_prompt, schema_prompt
from .export import export_results_csv, export_results_json
from ..metrics.analogy_auc import analogy_auc
from ..metrics.analogy_quality_corr import analogy_quality_correlation
from ..metrics.concept_coverage import concept_coverage
from ..metrics.concept_similarity import concept_semantic_similarity
from ..metrics.classification_f1 import classification_f1
from ..metrics.mapping_size import mapping_size
from ..metrics.relational_coverage import relational_coverage
from ..utils.json_utils import coerce_json


@dataclass
class LLMOutputs:
    quality: Optional[float]
    mapped_nouns: List[str]
    mapped_verbs: List[str]
    mapped_relations: List[str]
    schema: str
    is_analogy: Optional[bool]


def run_all_prompts(item: AnalogyItem, llm: LLMClient) -> LLMOutputs:
    quality_raw = coerce_json(llm.generate(_render_messages(quality_prompt(item))))
    mapping_raw = normalize_mapping_output(coerce_json(llm.generate(_render_messages(mapping_prompt(item)))))
    schema_raw = coerce_json(llm.generate(_render_messages(schema_prompt(item))))
    class_raw = coerce_json(llm.generate(_render_messages(classification_prompt(item))))

    quality = float(quality_raw.get("quality")) if "quality" in quality_raw else None
    schema = str(schema_raw.get("schema", ""))
    is_analogy = None
    if "is_analogy" in class_raw:
        is_analogy = bool(class_raw.get("is_analogy"))

    return LLMOutputs(
        quality=quality,
        mapped_nouns=mapping_raw["mapped_nouns"],
        mapped_verbs=mapping_raw["mapped_verbs"],
        mapped_relations=mapping_raw["mapped_relations"],
        schema=schema,
        is_analogy=is_analogy,
    )


def _compute_per_item_metrics(item: AnalogyItem, outputs: LLMOutputs, embedding_model: str = "all-MiniLM-L6-v2") -> Dict[str, Any]:
    mapped_concepts = outputs.mapped_nouns + outputs.mapped_verbs
    # Structural consistency requires structured relation mappings; the generic prompt emits strings, so skip.
    struct_score = None
    concept_sim = concept_semantic_similarity(mapped_concepts, model_name=embedding_model)
    map_size = mapping_size(outputs.mapped_nouns, outputs.mapped_verbs, outputs.mapped_relations)
    # Coverage metrics require gold denominators; undefined here.
    concept_cov = concept_coverage(mapped_concepts, key_source_concepts=None)
    rel_cov = relational_coverage(outputs.mapped_relations, available_relations=None)
    return {
        "structural_consistency": struct_score,
        "concept_semantic_similarity": concept_sim,
        "mapping_size": map_size,
        "concept_coverage": concept_cov,
        "relational_coverage": rel_cov,
    }


def _condition_label(condition: str) -> bool:
    cond = (condition or "").lower()
    if cond in {"distractor", "foil", "decoy"}:
        return False
    return True  # near/far/unknown treated as analogies


def _render_messages(messages: List[Dict[str, str]]) -> str:
    """
    Convert chat-style messages to a plain text prompt for LLM clients that expect a single string.
    """

    parts = []
    for m in messages:
        role = m.get("role", "user").upper()
        content = m.get("content", "")
        parts.append(f"{role}:\n{content}")
    return "\n\n".join(parts)


def run_evaluation(corpus: List[AnalogyItem], llm: LLMClient, embedding_model: str = "all-MiniLM-L6-v2") -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    model_scores: List[float] = []
    human_scores: List[float] = []
    class_preds: List[bool] = []
    class_labels: List[bool] = []

    for item in corpus:
        outputs = run_all_prompts(item, llm)
        metrics = _compute_per_item_metrics(item, outputs, embedding_model=embedding_model)
        print(f"Processed {item.id}", flush=True)

        row = {
            "id": item.id,
            "condition": item.condition,
            "human_rating": item.human_rating,
            "quality": outputs.quality,
            "is_analogy": outputs.is_analogy,
            "schema": outputs.schema,
            "mapped_nouns": outputs.mapped_nouns,
            "mapped_verbs": outputs.mapped_verbs,
            "mapped_relations": outputs.mapped_relations,
        }
        row.update(metrics)
        rows.append(row)

        if outputs.quality is not None and item.human_rating is not None:
            model_scores.append(outputs.quality)
            human_scores.append(item.human_rating)

        if outputs.is_analogy is not None:
            class_preds.append(outputs.is_analogy)
            class_labels.append(_condition_label(item.condition))

    dataset_metrics: Dict[str, Any] = {}
    if model_scores and human_scores:
        dataset_metrics["analogy_quality_correlation"] = analogy_quality_correlation(model_scores, human_scores)
    if class_preds and class_labels:
        dataset_metrics["analogy_auc"] = analogy_auc(
            [1.0 if p else 0.0 for p in class_preds], [1 if l else 0 for l in class_labels]
        )
        dataset_metrics["classification_f1"] = classification_f1(class_preds, class_labels)

    return {"rows": rows, "dataset_metrics": dataset_metrics}


def export_results(results: Dict[str, Any], csv_path: str, json_path: Optional[str] = None) -> None:
    csv_p = Path(csv_path)
    export_results_csv(csv_p, results["rows"])
    json_p = Path(json_path) if json_path else csv_p.with_suffix(".json")
    export_results_json(json_p, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run analogy evaluation pipeline.")
    parser.add_argument(
        "--corpus",
        type=str,
        default="./corpus/",
        help="Path to corpus root (defaults to ./corpus/).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
        help="LLM model name (default: Qwen2.5 1.5B Instruct).",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="local",
        choices=["local", "hf"],
        help="LLM provider (default: local for transformers/vLLM).",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="analogy_pipeline_output.csv",
        help="Path to write CSV results (default: analogy_pipeline_output.csv).",
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Optional path to write JSON results (default: same stem as CSV).",
    )
    args = parser.parse_args()

    corpus = load_corpus(args.corpus)
    llm = load_model(args.provider, args.model)
    results = run_evaluation(corpus, llm=llm)
    export_results(results, args.csv, json_path=args.json)
