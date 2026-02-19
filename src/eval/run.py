from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from src.studies.holyoak83 import Holyoak83Study
from src.studies.markman97 import Markman97Study
from src.studies.config_family import load_study_config, GenericStudy
from src.studies.base import ParsedMappings, StudySpec
from src.metrics.mapping_size import mapping_size
from src.metrics.structural_consistency import structural_consistency_score
from src.metrics.concept_similarity import concept_semantic_similarity
from src.metrics.relational_coverage import relational_coverage
from src.metrics.concept_coverage import concept_coverage
from src.metrics.analogy_auc import analogy_auc
from src.metrics.analogy_evaluator import correlation_metrics
from src.metrics.inference_f1 import inference_f1
from src.utils.json_utils import coerce_json

BUILTIN_STUDIES: Dict[str, StudySpec] = {
    "holyoak83": Holyoak83Study(),
    "markman97": Markman97Study(),
}

STUDY_CONFIG_DIR = Path("src/studies/specs")


def _discover_study_config_files(config_dir: Path = STUDY_CONFIG_DIR) -> Dict[str, Path]:
    discovered: Dict[str, Path] = {}
    if not config_dir.exists():
        return discovered
    for path in sorted(config_dir.glob("*.y*ml")):
        try:
            cfg = load_study_config(str(path))
            discovered[cfg.name.lower()] = path
        except Exception:
            continue
    return discovered


CONFIG_STUDY_FILES: Dict[str, Path] = _discover_study_config_files()
ALL_STUDY_CHOICES = sorted(set(BUILTIN_STUDIES.keys()) | set(CONFIG_STUDY_FILES.keys()))


def _normalize_study_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def _study_name_index(names: List[str]) -> Dict[str, str]:
    # Allow hyphen/underscore/spacing variants in CLI input.
    return {_normalize_study_name(name): name for name in names}


STUDY_NAME_INDEX = _study_name_index(ALL_STUDY_CHOICES)

FULL_SCHEMA_HINT = (
    "{\n"
    '  "role_mapping": [{"src": "...", "tgt": "...", "evidence":"..."}, ...],\n'
    '  "relation_mappings": [{"src_relation":"...","tgt_relation":"...","arg_map":{"src":"tgt",...}}, ...],\n'
    '  "pair_inferences": [{"src":"...","tgt":"...","why_related":"..."}],\n'
    '  "shared_schema": "<short abstract principle>",\n'
    '  "projected_inference": "<one sentence target action>",\n'
    '  "novel_analogy": "<one fresh analogy sentence>",\n'
    '  "quality_score": <float between 0 and 1>,\n'
    '  "confidence": <float between 0 and 1>,\n'
    '  "is_analogy": true\n'
    "}"
)

LIGHT_SCHEMA_HINT = '{ "quality_score": <float between 0 and 1> }'
MAPPING_SCHEMA_HINT = (
    "{\n"
    '  "role_mapping": [{"src":"...","tgt":"...","evidence":"..."}],\n'
    '  "relation_mappings": [{"src_relation":"...","tgt_relation":"...","arg_map":{"src":"tgt"}}],\n'
    '  "pair_inferences": [{"src":"...","tgt":"...","why_related":"..."}]\n'
    "}"
)
SCHEMA_SCHEMA_HINT = '{"shared_schema":"<=15 words abstract relational principle"}'
TRANSFER_SCHEMA_HINT = '{"projected_inference":"one sentence target action","novel_analogy":"one fresh analogy sentence"}'

QUALITY_A = 0.25
QUALITY_B = 1.0
QUALITY_C = 1.0

MODEL_CONTEXT_HINTS: List[Tuple[str, int]] = [
    ("70b", 360_000),
    ("8b", 6_000),
]

DEFAULT_CONTEXT_WINDOW = 8_192
DEFAULT_INSTRUCTION_TOKENS = 700

CSV_COLUMNS = [
    "id",
    "study",
    "task_type",
    "condition",
    "human_rating",
    "gold_inferences_count",
    "gold_is_analogy",
    "is_analogy",
    "confidence",
    "finish_reason",
    "output_tokens",
    "relational_schema",
    "parse_error",
    "valid_mapping",
    "strict_valid_mapping",
    "mapping_failure_reason",
    "mapping_size",
    "structural_consistency",
    "concept_semantic_similarity",
    "quality_score",
    "quality_score_model",
    "alignment_quality",
    "abstraction_quality",
    "transfer_correctness",
    "relation_mapping_present",
    "mapped_pairs",
    "pair_inferences",
    "num_mapped_concepts",
    "num_mapped_relations",
    "shared_schema",
    "projected_inference",
    "novel_analogy",
    "predicted_solution",
    "inference_f1",
    "truncated_input",
    "source_tokens_est",
    "target_tokens_est",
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


ARG_ROLE_ALIASES: Dict[str, str] = {
    "arg0": "arg0",
    "a0": "arg0",
    "agent": "arg0",
    "actor": "arg0",
    "subject": "arg0",
    "arg1": "arg1",
    "a1": "arg1",
    "patient": "arg1",
    "object": "arg1",
    "recipient": "arg1",
    "target": "arg1",
    "arg2": "arg2",
    "a2": "arg2",
    "instrument": "arg2",
    "tool": "arg2",
    "arg3": "arg3",
    "a3": "arg3",
    "location": "arg3",
    "loc": "arg3",
    "place": "arg3",
    "arg4": "arg4",
    "a4": "arg4",
    "goal": "arg4",
    "destination": "arg4",
}

ENTITY_STOPWORDS = {
    "a",
    "an",
    "and",
    "at",
    "by",
    "for",
    "from",
    "in",
    "into",
    "of",
    "on",
    "onto",
    "the",
    "to",
    "with",
}

ENTITY_MODIFIERS = {
    "different",
    "high",
    "higher",
    "intensity",
    "large",
    "low",
    "lower",
    "many",
    "multiple",
    "several",
    "simultaneous",
    "small",
    "strong",
    "weak",
}


@dataclass
class MappingValidationResult:
    is_well_formed: bool
    is_strict_mapping_valid: bool
    mapping_failure_reason: Optional[str]
    normalized_mapping_pairs: List[Tuple[str, str]]
    normalized_relations: List[Tuple[str, str, Dict[str, str]]]
    rejection_reasons: List[str]


def _canonical_arg_key(name: str) -> Optional[str]:
    token = re.sub(r"\s+", "", _normalize_text(name))
    if not token:
        return None
    if token in ARG_ROLE_ALIASES:
        return ARG_ROLE_ALIASES[token]
    m = re.fullmatch(r"arg([0-9])", token)
    if m:
        return f"arg{m.group(1)}"
    return None


def _entity_tokens(text: str) -> List[str]:
    tokens: List[str] = []
    for token in _normalize_text(text).split():
        if token in ENTITY_STOPWORDS or token in ENTITY_MODIFIERS:
            continue
        if len(token) > 3 and token.endswith("s"):
            token = token[:-1]
        if token:
            tokens.append(token)
    return tokens


def _entity_alias_forms(text: str) -> List[str]:
    norm = _normalize_text(text)
    if not norm:
        return []
    tokens = _entity_tokens(norm)
    forms: List[str] = [norm]
    if tokens:
        canonical = " ".join(tokens)
        forms.append(canonical)
        forms.append(tokens[-1])
        forms.append(tokens[0])
        if len(tokens) >= 2:
            forms.append(" ".join(tokens[-2:]))
    deduped: List[str] = []
    seen = set()
    for form in forms:
        f = form.strip()
        if not f or f in seen:
            continue
        seen.add(f)
        deduped.append(f)
    return deduped


def _entity_match_score(value: str, candidate: str) -> float:
    value_forms = _entity_alias_forms(value)
    candidate_forms = _entity_alias_forms(candidate)
    if not value_forms or not candidate_forms:
        return 0.0
    value_set = set(value_forms)
    candidate_set = set(candidate_forms)
    overlap = value_set & candidate_set
    score = float(len(overlap))
    value_tokens_ordered = _entity_tokens(value)
    candidate_tokens_ordered = _entity_tokens(candidate)
    value_tokens = set(value_tokens_ordered)
    candidate_tokens = set(candidate_tokens_ordered)
    token_overlap = len(value_tokens & candidate_tokens)
    score += 0.6 * token_overlap
    if value_tokens_ordered and candidate_tokens_ordered:
        v_last = value_tokens_ordered[-1]
        c_last = candidate_tokens_ordered[-1]
        if v_last == c_last:
            score += 0.8
    norm_value = _normalize_text(value)
    norm_candidate = _normalize_text(candidate)
    if norm_value and norm_candidate:
        if norm_value in norm_candidate or norm_candidate in norm_value:
            score += 0.5
    return score


def _resolve_entity(value: str, candidates: Dict[str, str]) -> Optional[str]:
    norm = _normalize_text(value)
    if not norm:
        return None
    if norm in candidates:
        return norm

    query_forms = set(_entity_alias_forms(norm))
    form_hits: List[str] = []
    for key in candidates:
        key_forms = set(_entity_alias_forms(key))
        if query_forms & key_forms:
            form_hits.append(key)
    if len(form_hits) == 1:
        return form_hits[0]

    scored: List[Tuple[float, str]] = []
    for key in candidates:
        score = _entity_match_score(norm, key)
        if score > 0:
            scored.append((score, key))
    if scored:
        scored.sort(key=lambda x: x[0], reverse=True)
        best_score = scored[0][0]
        best = [k for s, k in scored if s == best_score]
        if len(best) == 1:
            return best[0]

    partial = [k for k in candidates if (norm in k or k in norm) and len(k) >= 3]
    if len(partial) == 1:
        return partial[0]
    return None


def _extract_arg_pairs(arg_map: Dict[str, Any]) -> List[Tuple[str, str]]:
    direct_pairs: List[Tuple[str, str]] = []
    src_side: Dict[str, str] = {}
    tgt_side: Dict[str, str] = {}

    for raw_key, raw_val in arg_map.items():
        key = str(raw_key)
        val = str(raw_val)
        key_norm = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
        if key_norm.startswith("src_"):
            src_side[key_norm[4:]] = val
            continue
        if key_norm.startswith("source_"):
            src_side[key_norm[7:]] = val
            continue
        if key_norm in {"src", "source"}:
            src_side["entity"] = val
            continue
        if key_norm.startswith("tgt_"):
            tgt_side[key_norm[4:]] = val
            continue
        if key_norm.startswith("target_"):
            tgt_side[key_norm[7:]] = val
            continue
        if key_norm in {"tgt", "target"}:
            tgt_side["entity"] = val
            continue
        direct_pairs.append((key, val))

    paired_suffixes = sorted(set(src_side.keys()) & set(tgt_side.keys()))
    wrapped_pairs = [(src_side[suffix], tgt_side[suffix]) for suffix in paired_suffixes]
    if wrapped_pairs:
        return wrapped_pairs + direct_pairs
    return direct_pairs


def _extract_role_pairs(parsed: ParsedMappings) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    role_mapping = parsed.role_mapping
    if isinstance(role_mapping, dict):
        for src, tgt in role_mapping.items():
            src_txt = str(src).strip()
            tgt_txt = str(tgt).strip()
            if src_txt and tgt_txt:
                pairs.append((src_txt, tgt_txt))
    elif isinstance(role_mapping, list):
        for entry in role_mapping:
            if not isinstance(entry, dict):
                continue
            src = str(entry.get("src", entry.get("source_role", ""))).strip()
            tgt = str(entry.get("tgt", entry.get("target_role", ""))).strip()
            if src and tgt:
                pairs.append((src, tgt))
    if not pairs:
        for mapping in parsed.mapped_concepts or []:
            if not isinstance(mapping, dict):
                continue
            src = str(mapping.get("src", "")).strip()
            tgt = str(mapping.get("tgt", "")).strip()
            if src and tgt:
                pairs.append((src, tgt))
    deduped: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    for src, tgt in pairs:
        key = (_normalize_text(src), _normalize_text(tgt))
        if not key[0] or not key[1] or key in seen:
            continue
        seen.add(key)
        deduped.append((src, tgt))
    return deduped


def _normalize_mapping_pairs(role_pairs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    normalized: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    for src, tgt in role_pairs:
        src_norm = _normalize_text(src)
        tgt_norm = _normalize_text(tgt)
        if not src_norm or not tgt_norm:
            continue
        key = (src_norm, tgt_norm)
        if key in seen:
            continue
        seen.add(key)
        normalized.append(key)
    return normalized


def _normalize_relation_triples(
    relations: List[Dict[str, Any]],
    src_candidates: Dict[str, str],
    tgt_candidates: Dict[str, str],
) -> Tuple[List[Tuple[str, str, Dict[str, str]]], List[str]]:
    normalized_relations: List[Tuple[str, str, Dict[str, str]]] = []
    rejections: List[str] = []
    for idx, relation in enumerate(relations):
        if not isinstance(relation, dict):
            rejections.append(f"relation[{idx}] is not an object")
            continue
        src_rel = _normalize_text(str(relation.get("src_relation", "")))
        tgt_rel = _normalize_text(str(relation.get("tgt_relation", "")))
        arg_map = relation.get("arg_map")
        if not src_rel or not tgt_rel:
            rejections.append(f"relation[{idx}] missing relation names")
            continue
        if not isinstance(arg_map, dict):
            rejections.append(f"relation[{idx}] arg_map missing or invalid")
            continue
        arg_pairs = _extract_arg_pairs(arg_map)
        if not arg_pairs:
            rejections.append(f"relation[{idx}] arg_map did not contain argument pairs")
            continue
        normalized_arg_map: Dict[str, str] = {}
        for src_arg_raw, tgt_arg_raw in arg_pairs:
            src_resolved = _resolve_entity(str(src_arg_raw), src_candidates)
            tgt_resolved = _resolve_entity(str(tgt_arg_raw), tgt_candidates)
            if src_resolved and tgt_resolved:
                normalized_arg_map[src_resolved] = tgt_resolved
                continue
            src_role = _canonical_arg_key(str(src_arg_raw))
            tgt_role = _canonical_arg_key(str(tgt_arg_raw))
            if src_role and tgt_role and src_role == tgt_role:
                role_key = f"__{src_role}__"
                normalized_arg_map[role_key] = role_key
        if not normalized_arg_map:
            rejections.append(f"relation[{idx}] args not resolvable to mapped entities")
            continue
        normalized_relations.append((src_rel, tgt_rel, normalized_arg_map))
    return normalized_relations, rejections


def assess_mapping_validation(parsed: Optional[ParsedMappings]) -> MappingValidationResult:
    if parsed is None or parsed.parse_error:
        return MappingValidationResult(
            is_well_formed=False,
            is_strict_mapping_valid=False,
            mapping_failure_reason="parse_error",
            normalized_mapping_pairs=[],
            normalized_relations=[],
            rejection_reasons=["parse_error"],
        )

    role_pairs = _extract_role_pairs(parsed)
    has_role_mapping = len(role_pairs) >= 1
    relation_mappings = parsed.mapped_relations if isinstance(parsed.mapped_relations, list) else None
    shared_schema = (parsed.shared_schema or parsed.relational_schema or "").strip()
    projected_inference = (parsed.projected_inference or parsed.predicted_solution or "").strip()
    if not has_role_mapping:
        return MappingValidationResult(
            is_well_formed=False,
            is_strict_mapping_valid=False,
            mapping_failure_reason="missing_role_mapping",
            normalized_mapping_pairs=[],
            normalized_relations=[],
            rejection_reasons=["missing_role_mapping"],
        )
    if relation_mappings is None:
        return MappingValidationResult(
            is_well_formed=False,
            is_strict_mapping_valid=False,
            mapping_failure_reason="missing_relation_mappings_field",
            normalized_mapping_pairs=[],
            normalized_relations=[],
            rejection_reasons=["missing_relation_mappings_field"],
        )
    if not shared_schema:
        return MappingValidationResult(
            is_well_formed=False,
            is_strict_mapping_valid=False,
            mapping_failure_reason="missing_shared_schema",
            normalized_mapping_pairs=[],
            normalized_relations=[],
            rejection_reasons=["missing_shared_schema"],
        )
    if not projected_inference:
        return MappingValidationResult(
            is_well_formed=False,
            is_strict_mapping_valid=False,
            mapping_failure_reason="missing_projected_inference",
            normalized_mapping_pairs=[],
            normalized_relations=[],
            rejection_reasons=["missing_projected_inference"],
        )

    normalized_mapping_pairs = _normalize_mapping_pairs(role_pairs)
    src_candidates = {src: src for src, _ in normalized_mapping_pairs}
    tgt_candidates = {tgt: tgt for _, tgt in normalized_mapping_pairs}
    normalized_relations, rejections = _normalize_relation_triples(relation_mappings, src_candidates, tgt_candidates)

    if len(normalized_mapping_pairs) < 2:
        return MappingValidationResult(
            is_well_formed=True,
            is_strict_mapping_valid=False,
            mapping_failure_reason="insufficient_role_mapping",
            normalized_mapping_pairs=normalized_mapping_pairs,
            normalized_relations=normalized_relations,
            rejection_reasons=rejections or ["insufficient_role_mapping"],
        )
    if len(relation_mappings) < 1:
        return MappingValidationResult(
            is_well_formed=True,
            is_strict_mapping_valid=False,
            mapping_failure_reason="no_relation_mappings",
            normalized_mapping_pairs=normalized_mapping_pairs,
            normalized_relations=[],
            rejection_reasons=rejections or ["no_relation_mappings"],
        )
    if len(normalized_relations) < len(relation_mappings):
        return MappingValidationResult(
            is_well_formed=True,
            is_strict_mapping_valid=False,
            mapping_failure_reason="unresolved_relation_arguments",
            normalized_mapping_pairs=normalized_mapping_pairs,
            normalized_relations=normalized_relations,
            rejection_reasons=rejections or ["unresolved_relation_arguments"],
        )
    return MappingValidationResult(
        is_well_formed=True,
        is_strict_mapping_valid=True,
        mapping_failure_reason=None,
        normalized_mapping_pairs=normalized_mapping_pairs,
        normalized_relations=normalized_relations,
        rejection_reasons=[],
    )


def compute_structural_consistency_checked(
    item_id: str,
    validation: MappingValidationResult,
) -> Optional[float]:
    if not validation.is_strict_mapping_valid:
        return None
    score = structural_consistency_score(validation.normalized_mapping_pairs, validation.normalized_relations)
    if score == 0.0 and validation.normalized_relations:
        sample = validation.normalized_relations[:2]
        reasons = validation.rejection_reasons or ["cross_mapping_or_one_to_one_violation"]
        print(
            "[diag][structural_zero] "
            f"id={item_id} sample_relations={sample} rejections={reasons}"
        )
    return score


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

    mq = _coerce(model_quality)
    if m_val is None and s_val is None and c_val is None:
        return mq if mq is not None else 0.5

    m = m_val if m_val is not None else 0.0
    s = s_val if s_val is not None else 0.0
    c = c_val if c_val is not None else 0.0
    derived = _sigmoid(QUALITY_A * m + QUALITY_B * s + QUALITY_C * c)
    if mq is None:
        return derived
    # Blend model self-assessed quality with derived structural/semantic quality.
    return 0.6 * derived + 0.4 * mq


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


def _parse_probe_with_repair(
    initial_raw: str,
    initial_meta: Dict[str, Any],
    parse_fn: Callable[[str], Optional[Dict[str, Any]]],
    llm,
    schema_hint: str,
) -> Tuple[
    Optional[Dict[str, Any]],
    str,
    Optional[str],
    bool,
    Dict[str, Any],
    Optional[Dict[str, Any]],
]:
    parsed = parse_fn(initial_raw)
    if parsed is not None:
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


def _contains_any(text: str, patterns: List[str]) -> bool:
    return any(p in text for p in patterns)


def _compute_abstraction_quality(item, shared_schema: str) -> Optional[float]:
    schema = _normalize_text(shared_schema)
    if not schema:
        return 0.0
    words = schema.split()
    wc = len(words)
    if wc == 0:
        return 0.0
    length_score = 1.0 if wc <= 15 else max(0.0, 1.0 - ((wc - 15) / 15.0))
    source_tokens = set(_normalize_text(item.source_text).split())
    target_tokens = set(_normalize_text(item.target_text).split())
    overlap = sum(1 for w in words if w in source_tokens or w in target_tokens) / wc
    score = length_score * (1.0 - 0.4 * overlap)
    return max(0.0, min(1.0, score))


def _compute_transfer_correctness(task_type: str, projected_inference: str) -> Optional[float]:
    txt = _normalize_text(projected_inference)
    if not txt:
        return 0.0
    if task_type == "convergence":
        groups = [
            ["multiple", "several", "many", "different", "simultaneous"],
            ["ray", "beam", "attack", "force", "group", "path"],
            ["converge", "from different directions", "all sides", "combine"],
            ["low", "small", "weak", "without harming", "avoid damage", "healthy tissue"],
        ]
    elif task_type == "swinging":
        groups = [
            ["tie", "attach", "bind", "anchor"],
            ["swing", "pendulum"],
            ["reach", "grab", "catch", "pull", "hold"],
        ]
    else:
        return None
    hits = sum(1 for g in groups if _contains_any(txt, g))
    return hits / len(groups) if groups else None


def _compute_alignment_quality(
    parsed: Optional[ParsedMappings],
    valid_mapping: Optional[bool],
    structural_consistency: Optional[float],
) -> Optional[float]:
    if parsed is None or parsed.parse_error:
        return 0.0
    if not parsed.mapped_relations:
        return 0.0
    mapping_count = len(parsed.mapped_concepts)
    relation_count = len(parsed.mapped_relations)
    if mapping_count == 0:
        return 0.0
    relation_density = min(1.0, relation_count / max(mapping_count, 1))
    valid = 1.0 if valid_mapping else 0.0
    structural = structural_consistency if structural_consistency is not None else 0.0
    score = 0.5 * valid + 0.3 * structural + 0.2 * relation_density
    return max(0.0, min(1.0, score))


def _estimate_tokens(text: str) -> int:
    # Practical approximation for mixed LLM tokenizers.
    return max(1, int(math.ceil(len(text or "") / 4.0)))


def _truncate_text_middle(text: str, target_tokens: int) -> str:
    if target_tokens <= 0:
        return ""
    current = _estimate_tokens(text)
    if current <= target_tokens:
        return text
    target_chars = max(64, target_tokens * 4)
    if len(text) <= target_chars:
        return text
    head = int(target_chars * 0.65)
    tail = target_chars - head
    return text[:head].rstrip() + "\n...\n" + text[-tail:].lstrip()


def _infer_context_window(model_name: str, override: Optional[int]) -> int:
    if override is not None and override > 0:
        return override
    lowered = (model_name or "").lower()
    for key, size in MODEL_CONTEXT_HINTS:
        if key in lowered:
            return size
    return DEFAULT_CONTEXT_WINDOW


def _prepare_item_for_model(item, context_window: int, output_tokens: int):
    src_tokens = _estimate_tokens(item.source_text)
    tgt_tokens = _estimate_tokens(item.target_text)
    budget_for_texts = max(256, context_window - output_tokens - DEFAULT_INSTRUCTION_TOKENS)
    if src_tokens + tgt_tokens <= budget_for_texts:
        return item, {"truncated_input": False, "source_tokens_est": src_tokens, "target_tokens_est": tgt_tokens}

    total = max(1, src_tokens + tgt_tokens)
    src_budget = max(128, int(budget_for_texts * (src_tokens / total)))
    tgt_budget = max(128, budget_for_texts - src_budget)
    src_trim = _truncate_text_middle(item.source_text, src_budget)
    tgt_trim = _truncate_text_middle(item.target_text, tgt_budget)
    prepared = replace(item, source_text=src_trim, target_text=tgt_trim)
    return prepared, {
        "truncated_input": True,
        "source_tokens_est": _estimate_tokens(src_trim),
        "target_tokens_est": _estimate_tokens(tgt_trim),
    }


def _predicted_inference_texts(parsed: ParsedMappings) -> List[str]:
    texts: List[str] = []
    if parsed.projected_inference:
        texts.append(parsed.projected_inference)
    if parsed.pair_inferences:
        texts.extend(str(p.get("why_related", "")).strip() for p in parsed.pair_inferences if isinstance(p, dict))
    if parsed.candidate_inferences:
        for c in parsed.candidate_inferences:
            if isinstance(c, dict):
                txt = str(c.get("inference", "")).strip()
                if txt:
                    texts.append(txt)
            elif c:
                texts.append(str(c).strip())
    deduped: List[str] = []
    seen = set()
    for t in texts:
        norm = _normalize_text(t)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        deduped.append(t)
    return deduped


def _row_for_csv(row: Dict[str, Any]) -> Dict[str, Any]:
    metrics = row.get("metrics") or {}
    parsed = row.get("parsed") or {}
    mapped_concepts = parsed.get("mapped_concepts") or []
    mapped_relations = parsed.get("mapped_relations") or []
    pair_inferences = parsed.get("pair_inferences") or []
    mapped_pairs = "; ".join(
        f"{c.get('src', '')} -> {c.get('tgt', '')}" for c in mapped_concepts if c.get("src") and c.get("tgt")
    )
    return {
        "id": row.get("id"),
        "study": row.get("study"),
        "task_type": row.get("task_type"),
        "condition": row.get("condition"),
        "human_rating": row.get("human_rating"),
        "gold_inferences_count": row.get("gold_inferences_count"),
        "gold_is_analogy": row.get("gold_is_analogy"),
        "is_analogy": row.get("is_analogy"),
        "confidence": row.get("confidence"),
        "finish_reason": row.get("finish_reason"),
        "output_tokens": row.get("output_tokens"),
        "relational_schema": row.get("relational_schema"),
        "parse_error": row.get("parse_error"),
        "valid_mapping": metrics.get("valid_mapping"),
        "strict_valid_mapping": metrics.get("strict_valid_mapping"),
        "mapping_failure_reason": metrics.get("mapping_failure_reason"),
        "mapping_size": metrics.get("mapping_size"),
        "structural_consistency": metrics.get("structural_consistency"),
        "concept_semantic_similarity": metrics.get("concept_semantic_similarity"),
        "quality_score": metrics.get("quality_score"),
        "quality_score_model": metrics.get("quality_score_model"),
        "alignment_quality": metrics.get("alignment_quality"),
        "abstraction_quality": metrics.get("abstraction_quality"),
        "transfer_correctness": metrics.get("transfer_correctness"),
        "relation_mapping_present": bool(mapped_relations),
        "mapped_pairs": mapped_pairs,
        "pair_inferences": json.dumps(pair_inferences, ensure_ascii=False),
        "num_mapped_concepts": len(mapped_concepts),
        "num_mapped_relations": len(mapped_relations),
        "shared_schema": parsed.get("shared_schema") or parsed.get("relational_schema"),
        "projected_inference": parsed.get("projected_inference") or parsed.get("predicted_solution"),
        "novel_analogy": parsed.get("novel_analogy"),
        "predicted_solution": parsed.get("predicted_solution"),
        "inference_f1": metrics.get("inference_f1"),
        "truncated_input": row.get("truncated_input"),
        "source_tokens_est": row.get("source_tokens_est"),
        "target_tokens_est": row.get("target_tokens_est"),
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
        "| task_type | num_items | num_parsed | parse_rate | well_formed_rate | strict_mapping_rate | mean_alignment_quality | mean_abstraction_quality | mean_transfer_correctness | relation_failure_rate | mean_quality_score | auc |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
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
                    str(g.get("well_formed_rate")),
                    str(g.get("strict_mapping_rate")),
                    str(g.get("mean_alignment_quality")),
                    str(g.get("mean_abstraction_quality")),
                    str(g.get("mean_transfer_correctness")),
                    str(g.get("relation_failure_rate")),
                    str(g.get("mean_quality_score")),
                    str(g.get("auc")),
                ]
            )
            + " |"
        )

    overall = dataset_metrics.get("overall", {})
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append(f"- quality_correlation: {overall.get('quality_correlation')}")
    lines.append(f"- mean_inference_f1: {overall.get('mean_inference_f1')}")
    lines.append(f"- well_formed_rate: {overall.get('well_formed_rate')}")
    lines.append(f"- strict_mapping_rate: {overall.get('strict_mapping_rate')}")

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
        lines.append(f"| strict_valid_mapping | {metrics.get('strict_valid_mapping')} |")
        lines.append(f"| mapping_failure_reason | {metrics.get('mapping_failure_reason')} |")
        lines.append(f"| mapping_size | {metrics.get('mapping_size')} |")
        lines.append(f"| structural_consistency | {metrics.get('structural_consistency')} |")
        lines.append(f"| concept_semantic_similarity | {metrics.get('concept_semantic_similarity')} |")
        lines.append(f"| alignment_quality | {metrics.get('alignment_quality')} |")
        lines.append(f"| abstraction_quality | {metrics.get('abstraction_quality')} |")
        lines.append(f"| transfer_correctness | {metrics.get('transfer_correctness')} |")
        lines.append(f"| inference_f1 | {metrics.get('inference_f1')} |")
        lines.append(f"| quality_score | {metrics.get('quality_score')} |")
        lines.append(f"| quality_score_model | {metrics.get('quality_score_model')} |")
        lines.append(f"| projected_inference | {parsed.get('projected_inference') or parsed.get('predicted_solution')} |")
        lines.append(f"| novel_analogy | {parsed.get('novel_analogy')} |")

        lines.append("")
        role_mapping = parsed.get("role_mapping") or []
        lines.append("Top role mappings (max 5)")
        lines.append("| # | source_role | target_role | evidence |")
        lines.append("| --- | --- | --- | --- |")
        if role_mapping:
            for idx, role in enumerate(role_mapping[:5], start=1):
                source_role = role.get("source_role", role.get("src", ""))
                target_role = role.get("target_role", role.get("tgt", ""))
                lines.append(
                    f"| {idx} | {source_role} | {target_role} | {role.get('evidence', '')} |"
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

        lines.append("")
        lines.append("Pair-level inference (max 5)")
        lines.append("| # | src | tgt | why_related |")
        lines.append("| --- | --- | --- | --- |")
        pair_inferences = parsed.get("pair_inferences") or []
        if pair_inferences:
            for idx, p in enumerate(pair_inferences[:5], start=1):
                lines.append(
                    f"| {idx} | {p.get('src', '')} | {p.get('tgt', '')} | {p.get('why_related', '')} |"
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
    context_window: Optional[int] = None,
    output_tokens: int = 700,
):
    items = study.load_items(corpus_root)
    if not items:
        raise FileNotFoundError(
            f"No items loaded for study={study.name} under corpus={corpus_root}. "
            "Pass the study folder itself (e.g., data/raw/corpus/Holyoak83) or its parent."
        )
    if any(i.condition == "unknown" for i in items):
        raise ValueError("Condition cannot be 'unknown'")
    from llm_clients import load_model  # Imported lazily to keep metric utilities testable without LLM deps.

    llm = load_model(provider, model_name)
    effective_context_window = _infer_context_window(model_name, context_window)
    effective_output_tokens = max(64, int(output_tokens))
    per_item: List[Dict] = []
    overall_quality_model_scores: List[float] = []
    overall_quality_human_scores: List[float] = []
    overall_inference_f1_scores: List[float] = []
    overall_well_formed_flags: List[float] = []
    overall_strict_mapping_flags: List[float] = []

    prompt_mode = (prompt_mode or "full").lower()
    if prompt_mode not in {"full", "light", "probes"}:
        raise ValueError("prompt_mode must be 'full', 'light', or 'probes'")

    groups: Dict[str, Dict[str, Any]] = {}
    for item in items:
        item_for_prompt, trunc_meta = _prepare_item_for_model(
            item, context_window=effective_context_window, output_tokens=effective_output_tokens
        )
        final_raw: str
        initial_raw: Optional[str]
        repair_attempted: bool
        final_meta: Dict[str, Any]
        initial_meta: Optional[Dict[str, Any]]
        parsed_result: ParsedMappings

        if prompt_mode == "probes":
            mapping_prompt = study.build_mapping_probe_prompt(item_for_prompt)
            schema_prompt = study.build_schema_probe_prompt(item_for_prompt)
            transfer_prompt = study.build_transfer_probe_prompt(item_for_prompt)

            map_raw, map_meta = _generate_with_meta(llm, mapping_prompt)
            sch_raw, sch_meta = _generate_with_meta(llm, schema_prompt)
            tr_raw, tr_meta = _generate_with_meta(llm, transfer_prompt)

            map_schema_hint = getattr(study, "repair_schema_hint_mapping", MAPPING_SCHEMA_HINT)
            sch_schema_hint = getattr(study, "repair_schema_hint_schema", SCHEMA_SCHEMA_HINT)
            tr_schema_hint = getattr(study, "repair_schema_hint_transfer", TRANSFER_SCHEMA_HINT)

            map_parsed, map_final_raw, map_initial_raw, map_repair, map_final_meta, map_initial_meta = _parse_probe_with_repair(
                map_raw, map_meta, study.parse_mapping_probe_output, llm, map_schema_hint
            )
            sch_parsed, sch_final_raw, sch_initial_raw, sch_repair, sch_final_meta, sch_initial_meta = _parse_probe_with_repair(
                sch_raw, sch_meta, study.parse_schema_probe_output, llm, sch_schema_hint
            )
            tr_parsed, tr_final_raw, tr_initial_raw, tr_repair, tr_final_meta, tr_initial_meta = _parse_probe_with_repair(
                tr_raw, tr_meta, study.parse_transfer_probe_output, llm, tr_schema_hint
            )

            parse_error = map_parsed is None or sch_parsed is None or tr_parsed is None
            final_raw = json.dumps(
                {
                    "mapping_probe": map_final_raw,
                    "schema_probe": sch_final_raw,
                    "transfer_probe": tr_final_raw,
                }
            )
            initial_raw = json.dumps(
                {
                    "mapping_probe": map_initial_raw,
                    "schema_probe": sch_initial_raw,
                    "transfer_probe": tr_initial_raw,
                }
            )
            repair_attempted = map_repair or sch_repair or tr_repair
            output_tokens = 0
            for meta in (map_final_meta, sch_final_meta, tr_final_meta):
                tok = meta.get("output_tokens")
                if isinstance(tok, int):
                    output_tokens += tok
            final_meta = {
                "finish_reason": f"mapping:{map_final_meta.get('finish_reason')}|schema:{sch_final_meta.get('finish_reason')}|transfer:{tr_final_meta.get('finish_reason')}",
                "output_tokens": output_tokens if output_tokens else None,
            }
            initial_meta = {
                "finish_reason": f"mapping:{(map_initial_meta or {}).get('finish_reason')}|schema:{(sch_initial_meta or {}).get('finish_reason')}|transfer:{(tr_initial_meta or {}).get('finish_reason')}",
                "output_tokens": sum(
                    tok
                    for tok in [
                        (map_initial_meta or {}).get("output_tokens"),
                        (sch_initial_meta or {}).get("output_tokens"),
                        (tr_initial_meta or {}).get("output_tokens"),
                    ]
                    if isinstance(tok, int)
                )
                or None,
            }

            if parse_error:
                parsed_result = ParsedMappings(
                    mapped_concepts=[],
                    mapped_relations=[],
                    quality_score=None,
                    predicted_solution="",
                    parse_error=True,
                    relation_mappings_required_missing=True,
                )
            else:
                assert map_parsed is not None and sch_parsed is not None and tr_parsed is not None
                role_mapping = list(map_parsed.get("role_mapping", []))
                relation_mappings = list(map_parsed.get("relation_mappings", []))
                pair_inferences = list(map_parsed.get("pair_inferences", []))
                shared_schema = str(sch_parsed.get("shared_schema", "")).strip()
                projected_inference = str(tr_parsed.get("projected_inference", "")).strip()
                novel_analogy = str(tr_parsed.get("novel_analogy", "")).strip()
                parsed_result = ParsedMappings(
                    mapped_concepts=[{"src": str(r.get("src", "")), "tgt": str(r.get("tgt", ""))} for r in role_mapping],
                    mapped_relations=relation_mappings,
                    quality_score=None,
                    predicted_solution=projected_inference,
                    parse_error=False,
                    is_analogy=True if relation_mappings else False,
                    confidence=None,
                    relational_schema=shared_schema,
                    shared_schema=shared_schema,
                    projected_inference=projected_inference,
                    novel_analogy=novel_analogy,
                    role_mapping=role_mapping,
                    pair_inferences=pair_inferences,
                    relation_mappings_required_missing=not bool(relation_mappings),
                )
        else:
            if prompt_mode == "light":
                build_light = getattr(study, "build_prompt_light", None)
                prompt = build_light(item_for_prompt) if callable(build_light) else _build_light_prompt(item_for_prompt)
                parse_fn = _parse_quality_only
                schema_hint = LIGHT_SCHEMA_HINT
            else:
                prompt = study.build_prompt(item_for_prompt)
                parse_fn = study.parse_output
                schema_hint = getattr(study, "repair_schema_hint_full", FULL_SCHEMA_HINT)

            initial_raw_generated, initial_meta_generated = _generate_with_meta(llm, prompt)
            (
                parsed_result,
                final_raw,
                initial_raw,
                repair_attempted,
                final_meta,
                initial_meta,
            ) = _parse_with_repair(initial_raw_generated, initial_meta_generated, parse_fn, llm, schema_hint)

        item.model_output_raw = final_raw
        item.parsed = parsed_result if not parsed_result.parse_error else None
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
            validation = assess_mapping_validation(item.parsed)
            metrics["valid_mapping"] = validation.is_well_formed
            metrics["strict_valid_mapping"] = validation.is_strict_mapping_valid
            metrics["mapping_failure_reason"] = validation.mapping_failure_reason
            item.parsed.is_well_formed = validation.is_well_formed
            item.parsed.is_strict_mapping_valid = validation.is_strict_mapping_valid
            item.parsed.mapping_failure_reason = validation.mapping_failure_reason
            metrics["relation_mapping_present"] = bool(item.parsed.mapped_relations)

            if gates.get("structural"):
                metrics["structural_consistency"] = compute_structural_consistency_checked(item.id, validation)
            else:
                metrics["structural_consistency"] = None

            if gates.get("similarity") and validation.is_strict_mapping_valid:
                concept_pairs = [f"{c['src']} -> {c['tgt']}" for c in item.parsed.mapped_concepts]
                metrics["concept_semantic_similarity"] = concept_semantic_similarity(
                    concept_pairs, model_name="all-MiniLM-L6-v2"
                )
            else:
                metrics["concept_semantic_similarity"] = None

            if prompt_mode != "light":
                metrics["mapping_size"] = mapping_size(
                    [f"{c['src']}->{c['tgt']}" for c in (item.parsed.mapped_concepts or [])],
                    [],
                    [f"{r['src_relation']}->{r['tgt_relation']}" for r in (item.parsed.mapped_relations or [])],
                )
            else:
                metrics["mapping_size"] = None

            model_quality = item.parsed.quality_score
            metrics["quality_score_model"] = model_quality
            mapping_size_for_score = metrics["mapping_size"] if validation.is_well_formed else None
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
            metrics["alignment_quality"] = _compute_alignment_quality(
                item.parsed,
                valid_mapping=metrics.get("valid_mapping"),
                structural_consistency=metrics.get("structural_consistency"),
            )
            metrics["abstraction_quality"] = _compute_abstraction_quality(
                item, item.parsed.shared_schema or item.parsed.relational_schema
            )
            metrics["transfer_correctness"] = _compute_transfer_correctness(
                item.task_type, item.parsed.projected_inference or item.parsed.predicted_solution
            )
            if item.gold_inferences:
                pred_inf = _predicted_inference_texts(item.parsed)
                metrics["inference_f1"] = inference_f1(pred_inf, item.gold_inferences)
            else:
                metrics["inference_f1"] = None
        else:
            metrics["valid_mapping"] = False
            metrics["strict_valid_mapping"] = False
            metrics["mapping_failure_reason"] = "parse_error"
            metrics["relation_mapping_present"] = False
            metrics["structural_consistency"] = None
            metrics["concept_semantic_similarity"] = None
            metrics["mapping_size"] = None
            metrics["quality_score_model"] = None
            metrics["quality_score"] = None
            metrics["alignment_quality"] = 0.0
            metrics["abstraction_quality"] = 0.0
            metrics["transfer_correctness"] = 0.0
            metrics["inference_f1"] = None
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
                "human_rating": item.human_rating,
                "gold_inferences_count": len(item.gold_inferences or []),
                "gold_is_analogy": item.gold_is_analogy,
                "is_analogy": item.parsed.is_analogy if item.parsed else None,
                "confidence": item.parsed.confidence if item.parsed else None,
                "finish_reason": final_meta.get("finish_reason"),
                "output_tokens": final_meta.get("output_tokens"),
                "finish_reason_initial": initial_meta.get("finish_reason") if initial_meta else None,
                "output_tokens_initial": initial_meta.get("output_tokens") if initial_meta else None,
                "relational_schema": item.parsed.relational_schema if item.parsed else None,
                "valid_mapping": metrics.get("valid_mapping"),
                "strict_valid_mapping": metrics.get("strict_valid_mapping"),
                "mapping_failure_reason": metrics.get("mapping_failure_reason"),
                "model_output_raw": item.model_output_raw,
                "model_output_raw_initial": initial_raw,
                "repair_attempted": repair_attempted,
                "parse_error": parsed_result.parse_error,
                "truncated_input": trunc_meta.get("truncated_input"),
                "source_tokens_est": trunc_meta.get("source_tokens_est"),
                "target_tokens_est": trunc_meta.get("target_tokens_est"),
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
                "alignment_scores": [],
                "abstraction_scores": [],
                "transfer_scores": [],
                "inference_f1_scores": [],
                "quality_model_scores": [],
                "quality_human_scores": [],
                "relation_failure_count": 0,
                "well_formed_count": 0,
                "strict_mapping_count": 0,
                "auc_scores": [],
                "auc_labels": [],
            },
        )
        g["num_items"] += 1
        if metrics.get("valid_mapping") is True:
            g["well_formed_count"] += 1
        if metrics.get("strict_valid_mapping") is True:
            g["strict_mapping_count"] += 1
        overall_well_formed_flags.append(1.0 if metrics.get("valid_mapping") is True else 0.0)
        overall_strict_mapping_flags.append(1.0 if metrics.get("strict_valid_mapping") is True else 0.0)
        if not item.parsed or not item.parsed.mapped_relations:
            g["relation_failure_count"] += 1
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
            if metrics.get("alignment_quality") is not None:
                g["alignment_scores"].append(metrics["alignment_quality"])
            if metrics.get("abstraction_quality") is not None:
                g["abstraction_scores"].append(metrics["abstraction_quality"])
            if metrics.get("transfer_correctness") is not None:
                g["transfer_scores"].append(metrics["transfer_correctness"])
            if metrics.get("inference_f1") is not None:
                g["inference_f1_scores"].append(metrics["inference_f1"])
            if item.gold_is_analogy is not None and gates.get("auc") and item.parsed.quality_score is not None:
                g["auc_scores"].append(item.parsed.quality_score)
                g["auc_labels"].append(item.gold_is_analogy)
            if item.human_rating is not None and item.parsed.quality_score is not None:
                g["quality_model_scores"].append(item.parsed.quality_score)
                g["quality_human_scores"].append(item.human_rating)
                overall_quality_model_scores.append(item.parsed.quality_score)
                overall_quality_human_scores.append(item.human_rating)
            if metrics.get("inference_f1") is not None:
                overall_inference_f1_scores.append(metrics["inference_f1"])

    dataset_metrics: Dict[str, Any] = {"groups": {}}
    for task_type, g in groups.items():
        num_items = g["num_items"]
        num_parsed = g["num_parsed"]
        quality_corr = correlation_metrics(g["quality_model_scores"], g["quality_human_scores"])
        group_summary: Dict[str, Any] = {
            "num_items": num_items,
            "num_parsed": num_parsed,
            "parse_rate": (num_parsed / num_items) if num_items else None,
            "well_formed_rate": (g["well_formed_count"] / num_items) if num_items else None,
            "strict_mapping_rate": (g["strict_mapping_count"] / num_items) if num_items else None,
            "mean_mapping_size": (sum(g["mapping_sizes"]) / len(g["mapping_sizes"])) if g["mapping_sizes"] else None,
            "mean_structural_consistency": (sum(g["struct_scores"]) / len(g["struct_scores"])) if g["struct_scores"] else None,
            "mean_concept_similarity": (sum(g["concept_sims"]) / len(g["concept_sims"])) if g["concept_sims"] else None,
            "mean_alignment_quality": (sum(g["alignment_scores"]) / len(g["alignment_scores"])) if g["alignment_scores"] else None,
            "mean_abstraction_quality": (sum(g["abstraction_scores"]) / len(g["abstraction_scores"])) if g["abstraction_scores"] else None,
            "mean_transfer_correctness": (sum(g["transfer_scores"]) / len(g["transfer_scores"])) if g["transfer_scores"] else None,
            "mean_inference_f1": (sum(g["inference_f1_scores"]) / len(g["inference_f1_scores"])) if g["inference_f1_scores"] else None,
            "relation_failure_rate": (g["relation_failure_count"] / num_items) if num_items else None,
            "mean_quality_score": (sum(g["quality_scores"]) / len(g["quality_scores"])) if g["quality_scores"] else None,
            "quality_correlation": quality_corr if quality_corr.get("pearson_r") is not None else None,
            "auc": analogy_auc(g["auc_scores"], g["auc_labels"]) if g["auc_scores"] and g["auc_labels"] else None,
        }
        dataset_metrics["groups"][task_type] = group_summary

    overall_quality_corr = correlation_metrics(overall_quality_model_scores, overall_quality_human_scores)
    dataset_metrics["overall"] = {
        "quality_correlation": overall_quality_corr if overall_quality_corr.get("pearson_r") is not None else None,
        "mean_inference_f1": (
            sum(overall_inference_f1_scores) / len(overall_inference_f1_scores)
            if overall_inference_f1_scores
            else None
        ),
        "well_formed_rate": (
            sum(overall_well_formed_flags) / len(overall_well_formed_flags)
            if overall_well_formed_flags
            else None
        ),
        "strict_mapping_rate": (
            sum(overall_strict_mapping_flags) / len(overall_strict_mapping_flags)
            if overall_strict_mapping_flags
            else None
        ),
    }

    out_jsonl = Path(f"{out_prefix}.jsonl")
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as f:
        for row in per_item:
            f.write(json.dumps(row) + "\n")
    out_json = Path(f"{out_prefix}.json")
    out_json.write_text(json.dumps(per_item, indent=2), encoding="utf-8")

    out_summary = Path(f"{out_prefix}_summary.json")
    out_summary.write_text(json.dumps({"study": study.name, "dataset_metrics": dataset_metrics}, indent=2), encoding="utf-8")

    out_csv = Path(f"{out_prefix}.csv")
    _write_csv_report(per_item, out_csv)
    out_md = Path(f"{out_prefix}.md")
    _write_markdown_report(study.name, per_item, dataset_metrics, out_md)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", help="named study", choices=ALL_STUDY_CHOICES)
    parser.add_argument("--study-config", help="YAML config for generic study")
    parser.add_argument("--corpus")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--provider", default="local")
    parser.add_argument("--out_prefix", default="outputs/holyoak83")
    parser.add_argument("--prompt-mode", default="probes", choices=["full", "light", "probes"])
    parser.add_argument("--context-window", type=int, default=None)
    parser.add_argument("--output-tokens", type=int, default=700)
    args = parser.parse_args()
    corpus_root: Optional[str] = args.corpus
    if args.study_config:
        cfg = load_study_config(args.study_config)
        study = GenericStudy(cfg)
        if corpus_root is None:
            corpus_root = cfg.root
    else:
        if not args.study:
            raise ValueError("Either --study or --study-config must be provided")
        normalized = _normalize_study_name(args.study)
        study_key = STUDY_NAME_INDEX.get(normalized, args.study.lower())
        if study_key in BUILTIN_STUDIES:
            study = BUILTIN_STUDIES[study_key]
        elif study_key in CONFIG_STUDY_FILES:
            cfg = load_study_config(str(CONFIG_STUDY_FILES[study_key]))
            study = GenericStudy(cfg)
            if corpus_root is None:
                corpus_root = cfg.root
        else:
            raise ValueError(f"Unknown study: {args.study}")
    if corpus_root is None:
        raise ValueError("Corpus path is required for built-in studies or when config root is missing.")
    run_study(
        study,
        corpus_root,
        args.model,
        args.provider,
        args.out_prefix,
        prompt_mode=args.prompt_mode,
        context_window=args.context_window,
        output_tokens=args.output_tokens,
    )


if __name__ == "__main__":
    main()
