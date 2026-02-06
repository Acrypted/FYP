from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.studies.holyoak83 import Holyoak83Study
from src.studies.config_family import load_study_config, GenericStudy
from src.studies.base import StudySpec
from llm_clients import load_model  # root-level client module
from src.metrics.mapping_size import mapping_size
from src.metrics.structural_consistency import structural_consistency_score
from src.metrics.concept_similarity import concept_semantic_similarity
from src.metrics.relational_coverage import relational_coverage
from src.metrics.concept_coverage import concept_coverage
from src.metrics.analogy_auc import analogy_auc

STUDIES: Dict[str, StudySpec] = {
    "holyoak83": Holyoak83Study(),
}


def run_study(study: StudySpec, corpus_root: str, model_name: str, provider: str, out_prefix: str):
    items = study.load_items(corpus_root)
    if not items:
        raise FileNotFoundError(
            f"No items loaded for study={study.name} under corpus={corpus_root}. "
            "Pass the study folder itself (e.g., data/raw/corpus/Holyoak83) or its parent."
        )
    if any(i.condition == "unknown" for i in items):
        raise ValueError("Condition cannot be 'unknown'")
    llm = load_model(provider, model_name)
    per_item: List[Dict] = []

    groups: Dict[str, Dict[str, Any]] = {}
    for item in items:
        prompt = study.build_prompt(item)
        raw = llm.generate(prompt)
        item.model_output_raw = raw
        parsed = study.parse_output(raw)
        item.parsed = parsed if not parsed.parse_error else None
        metrics: Dict[str, Any] = {}
        gates = study.metrics_applicable(item)
        if item.parsed:
            if gates.get("structural") and item.parsed.mapped_relations:
                mapping_pairs: List[Tuple[str, str]] = [(c["src"], c["tgt"]) for c in item.parsed.mapped_concepts]
                rels = [
                    (r["src_relation"], r["tgt_relation"], r["arg_map"]) for r in item.parsed.mapped_relations
                ]
                metrics["structural_consistency"] = structural_consistency_score(mapping_pairs, rels)
            if gates.get("similarity"):
                concept_pairs = [f"{c['src']} -> {c['tgt']}" for c in item.parsed.mapped_concepts]
                metrics["concept_semantic_similarity"] = concept_semantic_similarity(
                    concept_pairs, model_name="all-MiniLM-L6-v2"
                )
            metrics["mapping_size"] = mapping_size(
                [f"{c['src']}->{c['tgt']}" for c in (item.parsed.mapped_concepts or [])],
                [],
                [f"{r['src_relation']}->{r['tgt_relation']}" for r in (item.parsed.mapped_relations or [])],
            )
            metrics["quality_score"] = item.parsed.quality_score
            if gates.get("relational_coverage"):
                metrics["relational_coverage"] = relational_coverage(
                    item.parsed.mapped_relations, available_relations=len(item.gold_key_relations or [])
                )
            if gates.get("concept_coverage"):
                metrics["concept_coverage"] = concept_coverage(
                    [f"{c['src']}->{c['tgt']}" for c in item.parsed.mapped_concepts],
                    key_source_concepts=item.gold_key_concepts,
                )
        per_item.append(
            {
                "id": item.id,
                "study": item.study,
                "task_type": item.task_type,
                "condition": item.condition,
                "gold_is_analogy": item.gold_is_analogy,
                "model_output_raw": item.model_output_raw,
                "parse_error": parsed.parse_error,
                "parsed": item.parsed.__dict__ if item.parsed else None,
                "metrics": metrics,
            }
        )

        g = groups.setdefault(
            item.task_type,
            {
                "num_items": 0,
                "num_parsed": 0,
                "mapping_sizes": [],
                "struct_scores": [],
                "concept_sims": [],
                "quality_scores": [],
                "auc_scores": [],
                "auc_labels": [],
            },
        )
        g["num_items"] += 1
        if item.parsed:
            g["num_parsed"] += 1
            if metrics.get("mapping_size") is not None:
                g["mapping_sizes"].append(metrics["mapping_size"])
            if metrics.get("structural_consistency") is not None:
                g["struct_scores"].append(metrics["structural_consistency"])
            if metrics.get("concept_semantic_similarity") is not None:
                g["concept_sims"].append(metrics["concept_semantic_similarity"])
            if item.parsed.quality_score is not None:
                g["quality_scores"].append(item.parsed.quality_score)
            if item.gold_is_analogy is not None and gates.get("auc") and item.parsed.quality_score is not None:
                g["auc_scores"].append(item.parsed.quality_score)
                g["auc_labels"].append(item.gold_is_analogy)

    dataset_metrics: Dict[str, Any] = {"groups": {}}
    for task_type, g in groups.items():
        num_items = g["num_items"]
        num_parsed = g["num_parsed"]
        group_summary: Dict[str, Any] = {
            "num_items": num_items,
            "num_parsed": num_parsed,
            "parse_rate": (num_parsed / num_items) if num_items else None,
            "mean_mapping_size": (sum(g["mapping_sizes"]) / len(g["mapping_sizes"])) if g["mapping_sizes"] else None,
            "mean_structural_consistency": (sum(g["struct_scores"]) / len(g["struct_scores"])) if g["struct_scores"] else None,
            "mean_concept_similarity": (sum(g["concept_sims"]) / len(g["concept_sims"])) if g["concept_sims"] else None,
            "mean_quality_score": (sum(g["quality_scores"]) / len(g["quality_scores"])) if g["quality_scores"] else None,
            "auc": analogy_auc(g["auc_scores"], g["auc_labels"]) if g["auc_scores"] and g["auc_labels"] else None,
        }
        dataset_metrics["groups"][task_type] = group_summary

    out_jsonl = Path(f"{out_prefix}.jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in per_item:
            f.write(json.dumps(row) + "\n")

    out_summary = Path(f"{out_prefix}_summary.json")
    out_summary.write_text(json.dumps({"study": study.name, "dataset_metrics": dataset_metrics}, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", help="named study", choices=STUDIES.keys())
    parser.add_argument("--study-config", help="YAML config for generic study")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--provider", default="local")
    parser.add_argument("--out_prefix", default="outputs/holyoak83")
    args = parser.parse_args()
    if args.study_config:
        study = GenericStudy(load_study_config(args.study_config))
    else:
        if not args.study:
            raise ValueError("Either --study or --study-config must be provided")
        study = STUDIES[args.study]
    run_study(study, args.corpus, args.model, args.provider, args.out_prefix)


if __name__ == "__main__":
    main()
