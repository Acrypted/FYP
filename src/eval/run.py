from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.studies.holyoak83 import Holyoak83Study
from src.studies.markman97 import Markman97Study
from src.studies.config_family import load_study_config, GenericStudy
from src.studies.base import ParsedMappings, StudySpec
from llm_clients import load_model  # root-level client module
from src.metrics.mapping_size import mapping_size
from src.metrics.structural_consistency import structural_consistency_score
from src.metrics.concept_similarity import concept_semantic_similarity
from src.metrics.relational_coverage import relational_coverage
from src.metrics.concept_coverage import concept_coverage
from src.metrics.analogy_auc import analogy_auc
from src.utils.json_utils import coerce_json

STUDIES: Dict[str, StudySpec] = {
    "holyoak83": Holyoak83Study(),
    "markman97": Markman97Study(),
}

FULL_SCHEMA_HINT = (
    "{\n"
    '  "mapped_concepts": [{"src": "...", "tgt": "..."}, ...],\n'
    '  "mapped_relations": [{"src_relation":"...","tgt_relation":"...","arg_map":{"src":"tgt",...}}, ...],\n'
    '  "quality_score": <float between 0 and 1>,\n'
    '  "predicted_solution": "<short text>"\n'
    "}"
)

LIGHT_SCHEMA_HINT = '{ "quality_score": <float between 0 and 1> }'

QUALITY_A = 0.25
QUALITY_B = 1.0
QUALITY_C = 1.0

CSV_COLUMNS = [
    "id",
    "study",
    "task_type",
    "condition",
    "gold_is_analogy",
    "is_analogy",
    "confidence",
    "finish_reason",
    "output_tokens",
    "relational_schema",
    "parse_error",
    "valid_mapping",
    "mapping_size",
    "structural_consistency",
    "concept_semantic_similarity",
    "quality_score",
    "quality_score_model",
    "num_mapped_concepts",
    "num_mapped_relations",
    "predicted_solution",
    "zero_mapping_raw_excerpt",
]


def _build_light_prompt(item) -> str:
    return (
        "Return STRICT JSON only. Schema:\n"
        f"{LIGHT_SCHEMA_HINT}\n"
        f"Source:\n{item.source_text}\n\nTarget:\n{item.target_text}\n"
    )


def _build_repair_prompt(schema_hint: str, raw: str) -> str:
    return (
        "Your previous response was invalid JSON or did not match the required schema.\n"
        "Return valid JSON only; fix keys/types to match this schema exactly:\n"
        f"{schema_hint}\n"
        "Invalid response:\n"
        f"{raw}\n"
    )


def _parse_quality_only(raw: str) -> ParsedMappings:
    data = coerce_json(raw)
    if not isinstance(data, dict):
        return ParsedMappings([], [], None, "", parse_error=True)
    if "quality_score" in data:
        qs = data.get("quality_score")
    else:
        qs = data.get("quality")
    if qs is None:
        return ParsedMappings([], [], None, "", parse_error=True)
    try:
        qs_val = float(qs)
    except Exception:
        qs_val = None
    return ParsedMappings(
        mapped_concepts=[],
        mapped_relations=[],
        quality_score=qs_val,
        predicted_solution="",
        parse_error=False,
    )


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _normalize_text(text: str) -> str:
    lowered = (text or "").lower()
    cleaned = re.sub(r"[^a-z0-9]+", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def _is_grounded(text: str, needle: str) -> bool:
    if not needle:
        return False
    return _normalize_text(needle) in _normalize_text(text or "")


def _mapping_is_grounded(item, parsed: ParsedMappings) -> bool:
    if not parsed.mapped_concepts:
        return True
    for mapping in parsed.mapped_concepts:
        src = str(mapping.get("src", "")).strip()
        tgt = str(mapping.get("tgt", "")).strip()
        if not _is_grounded(item.source_text, src):
            return False
        if not _is_grounded(item.target_text, tgt):
            return False
    return True


def _compute_quality_score(
    mapping_size: Optional[float],
    structural_consistency: Optional[float],
    concept_similarity: Optional[float],
    model_quality: Optional[float] = None,
) -> float:
    def _coerce(val: Optional[float]) -> Optional[float]:
        try:
            return float(val) if val is not None else None
        except Exception:
            return None

    m_val = _coerce(mapping_size)
    s_val = _coerce(structural_consistency)
    c_val = _coerce(concept_similarity)

    if m_val is None and s_val is None and c_val is None:
        mq = _coerce(model_quality)
        return mq if mq is not None else 0.5

    m = m_val if m_val is not None else 0.0
    s = s_val if s_val is not None else 0.0
    c = c_val if c_val is not None else 0.0
    return _sigmoid(QUALITY_A * m + QUALITY_B * s + QUALITY_C * c)


def _parse_with_repair(
    initial_raw: str,
    initial_meta: Dict[str, Any],
    parse_fn: Callable[[str], ParsedMappings],
    llm,
    schema_hint: str,
) -> Tuple[
    ParsedMappings,
    str,
    Optional[str],
    bool,
    Dict[str, Any],
    Optional[Dict[str, Any]],
]:
    parsed = parse_fn(initial_raw)
    if not parsed.parse_error:
        return parsed, initial_raw, None, False, initial_meta, None
    repair_prompt = _build_repair_prompt(schema_hint, initial_raw)
    repaired, repaired_meta = _generate_with_meta(llm, repair_prompt)
    repaired_parsed = parse_fn(repaired)
    return repaired_parsed, repaired, initial_raw, True, repaired_meta, initial_meta


def _generate_with_meta(llm, prompt: str) -> Tuple[str, Dict[str, Any]]:
    generate_with_meta = getattr(llm, "generate_with_meta", None)
    if callable(generate_with_meta):
        try:
            raw, meta = generate_with_meta(prompt)
            if isinstance(meta, dict):
                return raw, meta
            return raw, {}
        except Exception:
            pass
    return llm.generate(prompt), {}


def _row_for_csv(row: Dict[str, Any]) -> Dict[str, Any]:
    metrics = row.get("metrics") or {}
    parsed = row.get("parsed") or {}
    mapped_concepts = parsed.get("mapped_concepts") or []
    mapped_relations = parsed.get("mapped_relations") or []
    return {
        "id": row.get("id"),
        "study": row.get("study"),
        "task_type": row.get("task_type"),
        "condition": row.get("condition"),
        "gold_is_analogy": row.get("gold_is_analogy"),
        "is_analogy": row.get("is_analogy"),
        "confidence": row.get("confidence"),
        "finish_reason": row.get("finish_reason"),
        "output_tokens": row.get("output_tokens"),
        "relational_schema": row.get("relational_schema"),
        "parse_error": row.get("parse_error"),
        "valid_mapping": metrics.get("valid_mapping"),
        "mapping_size": metrics.get("mapping_size"),
        "structural_consistency": metrics.get("structural_consistency"),
        "concept_semantic_similarity": metrics.get("concept_semantic_similarity"),
        "quality_score": metrics.get("quality_score"),
        "quality_score_model": metrics.get("quality_score_model"),
        "num_mapped_concepts": len(mapped_concepts),
        "num_mapped_relations": len(mapped_relations),
        "predicted_solution": parsed.get("predicted_solution"),
        "zero_mapping_raw_excerpt": row.get("zero_mapping_raw_excerpt"),
    }


def _write_csv_report(per_item: List[Dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in per_item:
            writer.writerow(_row_for_csv(row))


def _format_arg_map(arg_map: Optional[Dict[str, str]]) -> str:
    if not arg_map:
        return ""
    return ", ".join(f"{k}->{v}" for k, v in arg_map.items())


def _write_markdown_report(
    study_name: str,
    per_item: List[Dict[str, Any]],
    dataset_metrics: Dict[str, Any],
    out_path: Path,
) -> None:
    lines: List[str] = []
    lines.append(f"# {study_name} Evaluation Report")
    lines.append("")
    lines.append("## Dataset Summary")
    lines.append("")
    lines.append(
        "| task_type | num_items | num_parsed | parse_rate | mean_mapping_size | mean_structural_consistency | mean_concept_similarity | mean_quality_score | auc |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    groups = dataset_metrics.get("groups", {})
    for task_type, g in groups.items():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(task_type),
                    str(g.get("num_items")),
                    str(g.get("num_parsed")),
                    str(g.get("parse_rate")),
                    str(g.get("mean_mapping_size")),
                    str(g.get("mean_structural_consistency")),
                    str(g.get("mean_concept_similarity")),
                    str(g.get("mean_quality_score")),
                    str(g.get("auc")),
                ]
            )
            + " |"
        )

    lines.append("")
    lines.append("## Items")
    for row in per_item:
        metrics = row.get("metrics") or {}
        parsed = row.get("parsed") or {}
        mapped_concepts = parsed.get("mapped_concepts") or []
        mapped_relations = parsed.get("mapped_relations") or []

        lines.append("")
        lines.append(f"### {row.get('id')}")
        lines.append("")
        lines.append("| field | value |")
        lines.append("| --- | --- |")
        lines.append(f"| task_type | {row.get('task_type')} |")
        lines.append(f"| condition | {row.get('condition')} |")
        lines.append(f"| gold_is_analogy | {row.get('gold_is_analogy')} |")
        lines.append(f"| is_analogy | {row.get('is_analogy')} |")
        lines.append(f"| confidence | {row.get('confidence')} |")
        lines.append(f"| finish_reason | {row.get('finish_reason')} |")
        lines.append(f"| output_tokens | {row.get('output_tokens')} |")
        lines.append(f"| relational_schema | {row.get('relational_schema')} |")
        lines.append(f"| parse_error | {row.get('parse_error')} |")
        lines.append(f"| valid_mapping | {metrics.get('valid_mapping')} |")
        lines.append(f"| mapping_size | {metrics.get('mapping_size')} |")
        lines.append(f"| structural_consistency | {metrics.get('structural_consistency')} |")
        lines.append(f"| concept_semantic_similarity | {metrics.get('concept_semantic_similarity')} |")
        lines.append(f"| quality_score | {metrics.get('quality_score')} |")
        lines.append(f"| quality_score_model | {metrics.get('quality_score_model')} |")

        lines.append("")
        role_mapping = parsed.get("role_mapping") or []
        lines.append("Top role mappings (max 5)")
        lines.append("| # | source_role | target_role | evidence |")
        lines.append("| --- | --- | --- | --- |")
        if role_mapping:
            for idx, role in enumerate(role_mapping[:5], start=1):
                lines.append(
                    f"| {idx} | {role.get('source_role', '')} | {role.get('target_role', '')} | {role.get('evidence', '')} |"
                )
        elif mapped_concepts:
            for idx, c in enumerate(mapped_concepts[:5], start=1):
                lines.append(f"| {idx} | {c.get('src', '')} | {c.get('tgt', '')} |  |")
        else:
            lines.append("| - | - | - | - |")

        lines.append("")
        lines.append("Top relation mappings (max 5)")
        lines.append("| # | src_relation | tgt_relation | arg_map |")
        lines.append("| --- | --- | --- | --- |")
        if mapped_relations:
            for idx, r in enumerate(mapped_relations[:5], start=1):
                lines.append(
                    f"| {idx} | {r.get('src_relation', '')} | {r.get('tgt_relation', '')} | { _format_arg_map(r.get('arg_map')) } |"
                )
        else:
            lines.append("| - | - | - | - |")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_study(
    study: StudySpec,
    corpus_root: str,
    model_name: str,
    provider: str,
    out_prefix: str,
    prompt_mode: str = "full",
):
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

    prompt_mode = (prompt_mode or "full").lower()
    if prompt_mode not in {"full", "light"}:
        raise ValueError("prompt_mode must be 'full' or 'light'")

    groups: Dict[str, Dict[str, Any]] = {}
    for item in items:
        if prompt_mode == "light":
            build_light = getattr(study, "build_prompt_light", None)
            prompt = build_light(item) if callable(build_light) else _build_light_prompt(item)
            parse_fn = _parse_quality_only
            schema_hint = LIGHT_SCHEMA_HINT
        else:
            prompt = study.build_prompt(item)
            parse_fn = study.parse_output
            schema_hint = getattr(study, "repair_schema_hint_full", FULL_SCHEMA_HINT)

        initial_raw_generated, initial_meta_generated = _generate_with_meta(llm, prompt)
        (
            parsed,
            final_raw,
            initial_raw,
            repair_attempted,
            final_meta,
            initial_meta,
        ) = _parse_with_repair(initial_raw_generated, initial_meta_generated, parse_fn, llm, schema_hint)
        item.model_output_raw = final_raw
        item.parsed = parsed if not parsed.parse_error else None
        metrics: Dict[str, Any] = {}
        gates = study.metrics_applicable(item)
        if prompt_mode == "light":
            gates = {
                **gates,
                "structural": False,
                "similarity": False,
                "concept_coverage": False,
                "relational_coverage": False,
            }
        if item.parsed:
            valid_mapping = _mapping_is_grounded(item, item.parsed)
            metrics["valid_mapping"] = valid_mapping
            if not valid_mapping:
                gates = {**gates, "structural": False, "similarity": False}

            if gates.get("structural") and item.parsed.mapped_relations:
                mapping_pairs: List[Tuple[str, str]] = [(c["src"], c["tgt"]) for c in item.parsed.mapped_concepts]
                rels = [
                    (r["src_relation"], r["tgt_relation"], r["arg_map"]) for r in item.parsed.mapped_relations
                ]
                metrics["structural_consistency"] = structural_consistency_score(mapping_pairs, rels)
            else:
                metrics["structural_consistency"] = None

            if gates.get("similarity"):
                concept_pairs = [f"{c['src']} -> {c['tgt']}" for c in item.parsed.mapped_concepts]
                metrics["concept_semantic_similarity"] = concept_semantic_similarity(
                    concept_pairs, model_name="all-MiniLM-L6-v2"
                )
            else:
                metrics["concept_semantic_similarity"] = None

            if prompt_mode == "full":
                metrics["mapping_size"] = mapping_size(
                    [f"{c['src']}->{c['tgt']}" for c in (item.parsed.mapped_concepts or [])],
                    [],
                    [f"{r['src_relation']}->{r['tgt_relation']}" for r in (item.parsed.mapped_relations or [])],
                )
            else:
                metrics["mapping_size"] = None

            model_quality = item.parsed.quality_score
            metrics["quality_score_model"] = model_quality
            mapping_size_for_score = metrics["mapping_size"] if valid_mapping else 0.0
            metrics["quality_score"] = _compute_quality_score(
                mapping_size_for_score,
                metrics["structural_consistency"],
                metrics["concept_semantic_similarity"],
                model_quality=model_quality,
            )
            item.parsed.quality_score = metrics["quality_score"]
            if gates.get("relational_coverage"):
                metrics["relational_coverage"] = relational_coverage(
                    item.parsed.mapped_relations, available_relations=len(item.gold_key_relations or [])
                )
            if gates.get("concept_coverage"):
                metrics["concept_coverage"] = concept_coverage(
                    [f"{c['src']}->{c['tgt']}" for c in item.parsed.mapped_concepts],
                    key_source_concepts=item.gold_key_concepts,
                )
        else:
            metrics["valid_mapping"] = None
        zero_mapping_raw_excerpt: Optional[str] = None
        if metrics.get("mapping_size") == 0:
            zero_mapping_raw_excerpt = (item.model_output_raw or "")[:500]
            print(f"[diag][zero_mapping] id={item.id} raw={zero_mapping_raw_excerpt}")

        per_item.append(
            {
                "id": item.id,
                "study": item.study,
                "task_type": item.task_type,
                "condition": item.condition,
                "gold_is_analogy": item.gold_is_analogy,
                "is_analogy": item.parsed.is_analogy if item.parsed else None,
                "confidence": item.parsed.confidence if item.parsed else None,
                "finish_reason": final_meta.get("finish_reason"),
                "output_tokens": final_meta.get("output_tokens"),
                "finish_reason_initial": initial_meta.get("finish_reason") if initial_meta else None,
                "output_tokens_initial": initial_meta.get("output_tokens") if initial_meta else None,
                "relational_schema": item.parsed.relational_schema if item.parsed else None,
                "valid_mapping": metrics.get("valid_mapping"),
                "model_output_raw": item.model_output_raw,
                "model_output_raw_initial": initial_raw,
                "repair_attempted": repair_attempted,
                "parse_error": parsed.parse_error,
                "zero_mapping_raw_excerpt": zero_mapping_raw_excerpt,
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

    out_csv = Path(f"{out_prefix}.csv")
    _write_csv_report(per_item, out_csv)
    out_md = Path(f"{out_prefix}.md")
    _write_markdown_report(study.name, per_item, dataset_metrics, out_md)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", help="named study", choices=STUDIES.keys())
    parser.add_argument("--study-config", help="YAML config for generic study")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--provider", default="local")
    parser.add_argument("--out_prefix", default="outputs/holyoak83")
    parser.add_argument("--prompt-mode", default="full", choices=["full", "light"])
    args = parser.parse_args()
    if args.study_config:
        study = GenericStudy(load_study_config(args.study_config))
    else:
        if not args.study:
            raise ValueError("Either --study or --study-config must be provided")
        study = STUDIES[args.study]
    run_study(study, args.corpus, args.model, args.provider, args.out_prefix, prompt_mode=args.prompt_mode)


if __name__ == "__main__":
    main()
