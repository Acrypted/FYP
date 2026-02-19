from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Tuple


NUMERIC_GROUP_METRICS = [
    "parse_rate",
    "mean_mapping_size",
    "mean_structural_consistency",
    "mean_concept_similarity",
    "mean_alignment_quality",
    "mean_abstraction_quality",
    "mean_transfer_correctness",
    "mean_inference_f1",
    "relation_failure_rate",
    "mean_quality_score",
    "auc",
]

ITEM_METRICS = [
    "quality_score",
    "alignment_quality",
    "abstraction_quality",
    "transfer_correctness",
    "inference_f1",
    "mapping_size",
    "structural_consistency",
    "concept_semantic_similarity",
]


def _to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_mean(values: Iterable[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]
    return mean(clean) if clean else None


def _resolve_run_paths(run_ref: str) -> Tuple[Path, Path]:
    run_path = Path(run_ref)
    candidates: List[Tuple[Path, Path]] = []

    if run_path.suffix == ".jsonl":
        summary_path = run_path.with_name(run_path.stem + "_summary.json")
        candidates.append((summary_path, run_path))
    elif run_path.name.endswith("_summary.json"):
        jsonl_path = run_path.with_name(run_path.name.replace("_summary.json", ".jsonl"))
        candidates.append((run_path, jsonl_path))
    else:
        candidates.append((Path(f"{run_ref}_summary.json"), Path(f"{run_ref}.jsonl")))
        if run_path.exists() and run_path.is_dir():
            candidates.append((run_path / "summary.json", run_path / "items.jsonl"))

    for summary_path, jsonl_path in candidates:
        if summary_path.exists() and jsonl_path.exists():
            return summary_path, jsonl_path

    raise FileNotFoundError(
        f"Could not resolve run files for '{run_ref}'. "
        "Expected either '<prefix>_summary.json' and '<prefix>.jsonl', "
        "or direct paths to those files."
    )


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _compare_quality_corr(a: Any, b: Any) -> Dict[str, Optional[float]]:
    if not isinstance(a, dict) or not isinstance(b, dict):
        return {"pearson_delta": None, "spearman_delta": None, "mae_delta": None}
    pearson_a = _to_float(a.get("pearson_r"))
    pearson_b = _to_float(b.get("pearson_r"))
    spearman_a = _to_float(a.get("spearman_r"))
    spearman_b = _to_float(b.get("spearman_r"))
    mae_a = _to_float(a.get("mae"))
    mae_b = _to_float(b.get("mae"))
    return {
        "pearson_delta": (pearson_b - pearson_a) if pearson_a is not None and pearson_b is not None else None,
        "spearman_delta": (spearman_b - spearman_a) if spearman_a is not None and spearman_b is not None else None,
        "mae_delta": (mae_b - mae_a) if mae_a is not None and mae_b is not None else None,
    }


def _compare_group_metrics(
    groups_a: Dict[str, Any], groups_b: Dict[str, Any]
) -> Dict[str, Dict[str, Dict[str, Optional[float]]]]:
    out: Dict[str, Dict[str, Dict[str, Optional[float]]]] = {}
    for task_type in sorted(set(groups_a.keys()) | set(groups_b.keys())):
        ga = groups_a.get(task_type, {})
        gb = groups_b.get(task_type, {})
        metric_diffs: Dict[str, Dict[str, Optional[float]]] = {}
        for metric in NUMERIC_GROUP_METRICS:
            a_val = _to_float(ga.get(metric))
            b_val = _to_float(gb.get(metric))
            metric_diffs[metric] = {
                "run_a": a_val,
                "run_b": b_val,
                "delta_b_minus_a": (b_val - a_val) if a_val is not None and b_val is not None else None,
            }
        qc_a = ga.get("quality_correlation")
        qc_b = gb.get("quality_correlation")
        metric_diffs["quality_correlation"] = _compare_quality_corr(qc_a, qc_b)
        out[task_type] = metric_diffs
    return out


def _index_rows(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(r.get("id")): r for r in rows if r.get("id") is not None}


def _build_item_comparison(
    rows_a: List[Dict[str, Any]], rows_b: List[Dict[str, Any]], top_k: int
) -> Dict[str, Any]:
    idx_a = _index_rows(rows_a)
    idx_b = _index_rows(rows_b)
    shared_ids = sorted(set(idx_a.keys()) & set(idx_b.keys()))

    top_quality_deltas: List[Dict[str, Any]] = []
    per_metric_deltas: Dict[str, List[Optional[float]]] = {m: [] for m in ITEM_METRICS}
    parse_rate_a: List[float] = []
    parse_rate_b: List[float] = []

    for item_id in shared_ids:
        row_a = idx_a[item_id]
        row_b = idx_b[item_id]
        metrics_a = row_a.get("metrics", {}) or {}
        metrics_b = row_b.get("metrics", {}) or {}
        parse_ok_a = 0.0 if row_a.get("parse_error") else 1.0
        parse_ok_b = 0.0 if row_b.get("parse_error") else 1.0
        parse_rate_a.append(parse_ok_a)
        parse_rate_b.append(parse_ok_b)

        for metric in ITEM_METRICS:
            a_val = _to_float(metrics_a.get(metric))
            b_val = _to_float(metrics_b.get(metric))
            per_metric_deltas[metric].append(
                (b_val - a_val) if a_val is not None and b_val is not None else None
            )

        q_a = _to_float(metrics_a.get("quality_score"))
        q_b = _to_float(metrics_b.get("quality_score"))
        top_quality_deltas.append(
            {
                "id": item_id,
                "task_type": row_a.get("task_type") or row_b.get("task_type"),
                "quality_a": q_a,
                "quality_b": q_b,
                "delta_b_minus_a": (q_b - q_a) if q_a is not None and q_b is not None else None,
                "parse_error_a": bool(row_a.get("parse_error")),
                "parse_error_b": bool(row_b.get("parse_error")),
            }
        )

    sortable = [r for r in top_quality_deltas if r.get("delta_b_minus_a") is not None]
    sortable.sort(key=lambda x: abs(float(x["delta_b_minus_a"])), reverse=True)
    top_quality_deltas = sortable[:top_k]

    mean_metric_deltas = {m: _safe_mean(vs) for m, vs in per_metric_deltas.items()}
    return {
        "shared_item_count": len(shared_ids),
        "run_a_parse_rate_on_shared": _safe_mean(parse_rate_a),
        "run_b_parse_rate_on_shared": _safe_mean(parse_rate_b),
        "mean_item_metric_delta_b_minus_a": mean_metric_deltas,
        "top_quality_deltas": top_quality_deltas,
    }


def _render_markdown(report: Dict[str, Any], label_a: str, label_b: str) -> str:
    lines: List[str] = []
    lines.append("# Run Comparison")
    lines.append("")
    lines.append(f"- Run A: `{label_a}`")
    lines.append(f"- Run B: `{label_b}`")
    lines.append("")
    lines.append("## Group Metrics")
    lines.append("")
    for task_type, metrics in report.get("group_comparison", {}).items():
        lines.append(f"### {task_type}")
        lines.append("")
        lines.append("| Metric | A | B | Delta (B-A) |")
        lines.append("|---|---:|---:|---:|")
        for metric in NUMERIC_GROUP_METRICS:
            vals = metrics.get(metric, {})
            a_val = vals.get("run_a")
            b_val = vals.get("run_b")
            delta = vals.get("delta_b_minus_a")
            lines.append(f"| {metric} | {a_val} | {b_val} | {delta} |")
        qc = metrics.get("quality_correlation", {})
        lines.append("")
        lines.append(
            f"Quality correlation delta: pearson={qc.get('pearson_delta')}, "
            f"spearman={qc.get('spearman_delta')}, mae={qc.get('mae_delta')}"
        )
        lines.append("")

    lines.append("## Shared Items")
    lines.append("")
    item_cmp = report.get("item_comparison", {})
    lines.append(f"- Shared items: {item_cmp.get('shared_item_count')}")
    lines.append(f"- Parse rate A on shared: {item_cmp.get('run_a_parse_rate_on_shared')}")
    lines.append(f"- Parse rate B on shared: {item_cmp.get('run_b_parse_rate_on_shared')}")
    lines.append("")
    lines.append("### Mean Item Metric Delta (B-A)")
    lines.append("")
    lines.append("| Metric | Delta |")
    lines.append("|---|---:|")
    for metric, delta in (item_cmp.get("mean_item_metric_delta_b_minus_a") or {}).items():
        lines.append(f"| {metric} | {delta} |")
    lines.append("")
    lines.append("### Top Quality Deltas")
    lines.append("")
    lines.append("| Item ID | Task | Quality A | Quality B | Delta (B-A) |")
    lines.append("|---|---|---:|---:|---:|")
    for row in item_cmp.get("top_quality_deltas", []):
        lines.append(
            f"| {row.get('id')} | {row.get('task_type')} | {row.get('quality_a')} | "
            f"{row.get('quality_b')} | {row.get('delta_b_minus_a')} |"
        )
    lines.append("")
    return "\n".join(lines)


def compare_runs(run_a: str, run_b: str, label_a: str, label_b: str, out_prefix: str, top_k: int = 20) -> Dict[str, Any]:
    summary_a_path, jsonl_a_path = _resolve_run_paths(run_a)
    summary_b_path, jsonl_b_path = _resolve_run_paths(run_b)

    summary_a = _load_json(summary_a_path)
    summary_b = _load_json(summary_b_path)
    rows_a = _load_jsonl(jsonl_a_path)
    rows_b = _load_jsonl(jsonl_b_path)

    dataset_a = summary_a.get("dataset_metrics", {}) or {}
    dataset_b = summary_b.get("dataset_metrics", {}) or {}
    groups_a = dataset_a.get("groups", {}) or {}
    groups_b = dataset_b.get("groups", {}) or {}
    overall_a = dataset_a.get("overall", {}) or {}
    overall_b = dataset_b.get("overall", {}) or {}

    report: Dict[str, Any] = {
        "run_a": {
            "label": label_a,
            "summary_path": str(summary_a_path),
            "jsonl_path": str(jsonl_a_path),
            "study": summary_a.get("study"),
        },
        "run_b": {
            "label": label_b,
            "summary_path": str(summary_b_path),
            "jsonl_path": str(jsonl_b_path),
            "study": summary_b.get("study"),
        },
        "group_comparison": _compare_group_metrics(groups_a, groups_b),
        "overall_comparison": {
            "quality_correlation": _compare_quality_corr(
                overall_a.get("quality_correlation"), overall_b.get("quality_correlation")
            ),
            "mean_inference_f1": {
                "run_a": _to_float(overall_a.get("mean_inference_f1")),
                "run_b": _to_float(overall_b.get("mean_inference_f1")),
            },
        },
        "item_comparison": _build_item_comparison(rows_a, rows_b, top_k=top_k),
    }
    mean_inf_a = report["overall_comparison"]["mean_inference_f1"]["run_a"]
    mean_inf_b = report["overall_comparison"]["mean_inference_f1"]["run_b"]
    report["overall_comparison"]["mean_inference_f1"]["delta_b_minus_a"] = (
        (mean_inf_b - mean_inf_a) if mean_inf_a is not None and mean_inf_b is not None else None
    )

    out_path_json = Path(f"{out_prefix}.json")
    out_path_md = Path(f"{out_prefix}.md")
    out_path_json.parent.mkdir(parents=True, exist_ok=True)
    out_path_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    out_path_md.write_text(_render_markdown(report, label_a=label_a, label_b=label_b), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two evaluation runs.")
    parser.add_argument("--run-a", required=True, help="Run A prefix or path to summary/jsonl.")
    parser.add_argument("--run-b", required=True, help="Run B prefix or path to summary/jsonl.")
    parser.add_argument("--label-a", default="run_a")
    parser.add_argument("--label-b", default="run_b")
    parser.add_argument("--out-prefix", default="outputs/run_comparison")
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    report = compare_runs(
        run_a=args.run_a,
        run_b=args.run_b,
        label_a=args.label_a,
        label_b=args.label_b,
        out_prefix=args.out_prefix,
        top_k=args.top_k,
    )
    print(
        f"Comparison complete. Shared items={report['item_comparison']['shared_item_count']}. "
        f"Wrote {args.out_prefix}.json and {args.out_prefix}.md"
    )


if __name__ == "__main__":
    main()
