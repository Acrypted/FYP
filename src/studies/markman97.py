from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

from .base import CanonicalItem, ParsedMappings, StudySpec
from src.utils.json_utils import coerce_json


class Markman97Study(StudySpec):
    name = "markman97"
    repair_schema_hint_full = (
        "{\n"
        '  "role_mapping": [{"src":"...","tgt":"...","evidence":"..."}],\n'
        '  "relation_mappings": [{"src_relation":"...","tgt_relation":"...","arg_map":{"src_entity":"tgt_entity"}}],\n'
        '  "pair_inferences": [{"src":"...","tgt":"...","why_related":"..."}],\n'
        '  "shared_schema": "<short abstract principle>",\n'
        '  "projected_inference": "<one sentence target action>",\n'
        '  "novel_analogy": "<one fresh analogy sentence>",\n'
        '  "quality_score": 0.0,\n'
        '  "confidence": 0.0,\n'
        '  "is_analogy": true\n'
        "}"
    )
    repair_schema_hint_mapping = (
        "{\n"
        '  "role_mapping": [{"src":"...","tgt":"...","evidence":"..."}],\n'
        '  "relation_mappings": [{"src_relation":"...","tgt_relation":"...","arg_map":{"src_entity":"tgt_entity"}}],\n'
        '  "pair_inferences": [{"src":"...","tgt":"...","why_related":"..."}]\n'
        "}"
    )
    repair_schema_hint_schema = '{"shared_schema":"<=15 words"}'
    repair_schema_hint_transfer = '{"projected_inference":"one sentence target action","novel_analogy":"one fresh analogy sentence"}'

    MK97_SOURCES = [
        "MK97_Fallsburg_AnthropologyDept_Source.txt",
        "MK97_Fallsburg_BiologyDept_Source.txt.txt",
        "MK97_Fallsburg_EnglishDept_Source.txt",
        "MK97_Fallsburg_PoliticalSciDept_Source.txt",
    ]
    MK97_TARGETS = [
        "MK97_Gordmont_CompSciDept_Target.txt",
        "MK97_Gordmont_MusicDept_Target.txt",
    ]

    LEGACY_SOURCES = [
        "Markman97_Source_b.S.txt",
        "Markman97_Source_Biology Dept.S.txt",
        "Markman97_Source_English Dept.S.txt",
        "Markman97_Source_Politic Sci Dept.S.txt",
    ]
    LEGACY_TARGETS = [
        "Markman97_Target_CompSci Dept.T.txt",
        "Markman97_Target_CompSci Dept 2.T.txt",
        "Markman97_Target_Music Dept.T.txt",
        "Markman97_Target_Music Dept 2.T.txt",
    ]

    SOURCE_LABELS = {
        "mk97_fallsburg_anthropologydept_source": "anthropology",
        "mk97_fallsburg_biologydept_source_txt": "biology",
        "mk97_fallsburg_englishdept_source": "english",
        "mk97_fallsburg_politicalscidept_source": "political_science",
        "markman97_source_b_s": "source_b",
        "markman97_source_biology_dept_s": "biology",
        "markman97_source_english_dept_s": "english",
        "markman97_source_politic_sci_dept_s": "political_science",
    }

    TARGET_LABELS = {
        "mk97_gordmont_compscidept_target": "computer_science",
        "mk97_gordmont_musicdept_target": "music",
        "markman97_target_compsci_dept_t": "computer_science",
        "markman97_target_compsci_dept_2_t": "computer_science_2",
        "markman97_target_music_dept_t": "music",
        "markman97_target_music_dept_2_t": "music_2",
    }

    def _normalize_key(self, name: str) -> str:
        stem = Path(name).stem
        stem = stem.replace(".txt", "")
        lowered = stem.lower()
        lowered = re.sub(r"[^a-z0-9]+", "_", lowered)
        return re.sub(r"_+", "_", lowered).strip("_")

    def _resolve_file(self, root: Path, fname: str) -> Path | None:
        direct = root / fname
        if direct.exists():
            return direct
        matches = list(root.rglob(fname))
        return matches[0] if matches else None

    def _read_named_files(self, root: Path, filenames: List[str]) -> Dict[str, str]:
        out: Dict[str, str] = {}
        for fname in filenames:
            path = self._resolve_file(root, fname)
            if path is None:
                continue
            out[path.name] = path.read_text(encoding="utf-8")
        return out

    def _infer_root(self, root: Path) -> Path:
        if (root / "Markman97").is_dir():
            return root / "Markman97"
        if root.name.lower() == "markman97":
            return root
        nested = next((p for p in root.iterdir() if p.is_dir() and p.name.lower() == "markman97"), None)
        return nested if nested is not None else root

    def _task_type_for_target(self, target_name: str) -> str:
        name = target_name.lower()
        if "compsci" in name:
            return "comp_sci_target"
        if "music" in name:
            return "music_target"
        return "markman97"

    def _source_label(self, source_name: str) -> str:
        key = self._normalize_key(source_name)
        if key in self.SOURCE_LABELS:
            return self.SOURCE_LABELS[key]
        return key

    def _target_label(self, target_name: str) -> str:
        key = self._normalize_key(target_name)
        if key in self.TARGET_LABELS:
            return self.TARGET_LABELS[key]
        return key

    def _load_variant(self, root: Path) -> Tuple[str, Dict[str, str], Dict[str, str]]:
        mk97_sources = self._read_named_files(root, self.MK97_SOURCES)
        mk97_targets = self._read_named_files(root, self.MK97_TARGETS)
        if mk97_sources and mk97_targets:
            return "mk97", mk97_sources, mk97_targets
        legacy_sources = self._read_named_files(root, self.LEGACY_SOURCES)
        legacy_targets = self._read_named_files(root, self.LEGACY_TARGETS)
        if legacy_sources and legacy_targets:
            return "legacy", legacy_sources, legacy_targets
        source_paths = sorted(root.rglob("*Source*.txt*"))
        target_paths = sorted(root.rglob("*Target*.txt*"))
        sources = {p.name: p.read_text(encoding="utf-8") for p in source_paths}
        targets = {p.name: p.read_text(encoding="utf-8") for p in target_paths}
        return "auto", sources, targets

    def load_items(self, root: str) -> List[CanonicalItem]:
        root_path = self._infer_root(Path(root))
        variant, sources, targets = self._load_variant(root_path)
        items: List[CanonicalItem] = []
        for source_name, source_text in sources.items():
            source_label = self._source_label(source_name)
            for target_name, target_text in targets.items():
                target_label = self._target_label(target_name)
                item_id = f"{self.name}_{variant}_{source_label}_to_{target_label}"
                items.append(
                    CanonicalItem(
                        id=item_id,
                        study=self.name,
                        task_type=self._task_type_for_target(target_name),
                        condition=source_label,
                        source_text=source_text,
                        target_text=target_text,
                        gold_is_analogy=None,
                        human_rating=None,
                        gold_key_concepts=None,
                        gold_key_relations=None,
                        gold_inferences=None,
                    )
                )
        return items

    def build_prompt(self, item: CanonicalItem) -> str:
        return (
            "Return STRICT JSON only.\n"
            f"Item id: {item.id}\n"
            "Task: evaluate analogical alignment using relational structure.\n"
            "Output schema:\n"
            "{\n"
            '  "role_mapping": [{"src":"...","tgt":"...","evidence":"..."}],\n'
            '  "relation_mappings": [{"src_relation":"...","tgt_relation":"...","arg_map":{"src_entity":"tgt_entity"}}],\n'
            '  "pair_inferences": [{"src":"...","tgt":"...","why_related":"..."}],\n'
            '  "shared_schema": "<abstract relation in <=15 words>",\n'
            '  "projected_inference": "<one sentence action for target>",\n'
            '  "novel_analogy": "<one fresh analogy sentence>",\n'
            '  "quality_score": <0..1>,\n'
            '  "confidence": <0..1>,\n'
            '  "is_analogy": true/false\n'
            "}\n"
            "Requirements:\n"
            "- `relation_mappings` is mandatory. If none, return an empty list.\n"
            "- Use one-to-one mappings. Do not use filenames/metadata as entities.\n"
            "SOURCE:\n<<<SOURCE>>>\n"
            f"{item.source_text}\n"
            "<<<END SOURCE>>>\n"
            "TARGET:\n<<<TARGET>>>\n"
            f"{item.target_text}\n"
            "<<<END TARGET>>>\n"
        )

    def build_prompt_light(self, item: CanonicalItem) -> str:
        return (
            "You are evaluating analogy quality for study markman97.\n"
            "Return STRICT JSON only, no prose.\n"
            "Do not use filenames, IDs, or other metadata.\n"
            "Schema:\n"
            '{ "quality_score": <float between 0 and 1> }\n'
            "SOURCE:\n<<<SOURCE>>>\n"
            f"{item.source_text}\n"
            "<<<END SOURCE>>>\n"
            "TARGET:\n<<<TARGET>>>\n"
            f"{item.target_text}\n"
            "<<<END TARGET>>>\n"
        )

    def build_mapping_probe_prompt(self, item: CanonicalItem) -> str:
        return (
            "Return STRICT JSON only.\n"
            f"Item id: {item.id}\n"
            "Mapping probe output schema:\n"
            "{\n"
            '  "role_mapping": [{"src":"...","tgt":"...","evidence":"..."}],\n'
            '  "relation_mappings": [{"src_relation":"...","tgt_relation":"...","arg_map":{"src_entity":"tgt_entity"}}],\n'
            '  "pair_inferences": [{"src":"...","tgt":"...","why_related":"..."}]\n'
            "}\n"
            f"Source:\n{item.source_text}\n\nTarget:\n{item.target_text}\n"
        )

    def build_schema_probe_prompt(self, item: CanonicalItem) -> str:
        return (
            "Return STRICT JSON only.\n"
            f"Item id: {item.id}\n"
            'Schema probe schema: {"shared_schema":"<=15 words abstract relational principle"}\n'
            f"Source:\n{item.source_text}\n\nTarget:\n{item.target_text}\n"
        )

    def build_transfer_probe_prompt(self, item: CanonicalItem) -> str:
        return (
            "Return STRICT JSON only.\n"
            f"Item id: {item.id}\n"
            'Transfer probe schema: {"projected_inference":"one sentence action to take in TARGET","novel_analogy":"one fresh analogy sentence"}\n'
            f"Source:\n{item.source_text}\n\nTarget:\n{item.target_text}\n"
        )

    def _parse_pair_inferences(self, data: object) -> List[Dict[str, str]]:
        if not isinstance(data, list):
            return []
        out: List[Dict[str, str]] = []
        for entry in data:
            if not isinstance(entry, dict):
                continue
            src = str(entry.get("src", "")).strip()
            tgt = str(entry.get("tgt", "")).strip()
            why_related = str(entry.get("why_related", "")).strip()
            if src and tgt and why_related:
                out.append({"src": src, "tgt": tgt, "why_related": why_related})
        return out

    def _parse_role_mapping(self, data: object) -> List[Dict[str, str]]:
        if not isinstance(data, list):
            return []
        out: List[Dict[str, str]] = []
        for role in data:
            if not isinstance(role, dict):
                continue
            src = str(role.get("src", role.get("source_role", ""))).strip()
            tgt = str(role.get("tgt", role.get("target_role", ""))).strip()
            evidence = str(role.get("evidence", "")).strip()
            if src and tgt:
                out.append({"src": src, "tgt": tgt, "evidence": evidence})
        return out

    def _parse_relation_mappings(self, data: object) -> List[Dict[str, object]]:
        if not isinstance(data, list):
            return []
        out: List[Dict[str, object]] = []
        for rel in data:
            if not isinstance(rel, dict):
                continue
            src_relation = str(rel.get("src_relation", "")).strip()
            tgt_relation = str(rel.get("tgt_relation", "")).strip()
            arg_map = rel.get("arg_map")
            if not src_relation or not tgt_relation or not isinstance(arg_map, dict):
                continue
            clean_arg_map = {
                str(k).strip(): str(v).strip()
                for k, v in arg_map.items()
                if str(k).strip() and str(v).strip()
            }
            out.append(
                {
                    "src_relation": src_relation,
                    "tgt_relation": tgt_relation,
                    "arg_map": clean_arg_map,
                }
            )
        return out

    def parse_mapping_probe_output(self, raw: str) -> Dict[str, object] | None:
        data = coerce_json(raw)
        if not isinstance(data, dict):
            return None
        if "role_mapping" not in data or "relation_mappings" not in data or "pair_inferences" not in data:
            return None
        roles = self._parse_role_mapping(data.get("role_mapping"))
        relations = self._parse_relation_mappings(data.get("relation_mappings"))
        pair_inferences = self._parse_pair_inferences(data.get("pair_inferences"))
        return {"role_mapping": roles, "relation_mappings": relations, "pair_inferences": pair_inferences}

    def parse_schema_probe_output(self, raw: str) -> Dict[str, object] | None:
        data = coerce_json(raw)
        if not isinstance(data, dict) or "shared_schema" not in data:
            return None
        shared_schema = str(data.get("shared_schema", "")).strip()
        if not shared_schema:
            return None
        return {"shared_schema": shared_schema}

    def parse_transfer_probe_output(self, raw: str) -> Dict[str, object] | None:
        data = coerce_json(raw)
        if not isinstance(data, dict) or "projected_inference" not in data or "novel_analogy" not in data:
            return None
        projected_inference = str(data.get("projected_inference", "")).strip()
        novel_analogy = str(data.get("novel_analogy", "")).strip()
        if not projected_inference or not novel_analogy:
            return None
        return {"projected_inference": projected_inference, "novel_analogy": novel_analogy}

    def parse_output(self, raw: str) -> ParsedMappings:
        data = coerce_json(raw)
        required_keys = {
            "role_mapping",
            "relation_mappings",
            "pair_inferences",
            "shared_schema",
            "projected_inference",
            "novel_analogy",
        }
        if not required_keys.issubset(data):
            return ParsedMappings([], [], None, "", parse_error=True)
        role_mapping = self._parse_role_mapping(data.get("role_mapping"))
        parsed_concepts = [{"src": r["src"], "tgt": r["tgt"]} for r in role_mapping]
        relation_mappings = self._parse_relation_mappings(data.get("relation_mappings"))
        pair_inferences = self._parse_pair_inferences(data.get("pair_inferences"))

        def _unit_float(value: object) -> float | None:
            try:
                parsed = float(value)
            except Exception:
                return None
            if parsed < 0.0:
                return 0.0
            if parsed > 1.0:
                return 1.0
            return parsed

        conf_val = _unit_float(data.get("confidence"))
        quality_val = _unit_float(data.get("quality_score"))
        if quality_val is None:
            quality_val = conf_val

        is_analogy_raw = data.get("is_analogy")
        if isinstance(is_analogy_raw, bool):
            is_analogy = is_analogy_raw
        else:
            is_analogy = True if relation_mappings else False

        shared_schema = str(data.get("shared_schema", "")).strip()
        projected_inference = str(data.get("projected_inference", "")).strip()
        novel_analogy = str(data.get("novel_analogy", "")).strip()
        return ParsedMappings(
            mapped_concepts=parsed_concepts,
            mapped_relations=relation_mappings,
            quality_score=quality_val,
            predicted_solution=projected_inference,
            parse_error=False,
            is_analogy=is_analogy,
            confidence=conf_val,
            relational_schema=shared_schema,
            shared_schema=shared_schema,
            projected_inference=projected_inference,
            novel_analogy=novel_analogy,
            role_mapping=role_mapping,
            pair_inferences=pair_inferences,
            relation_mappings_required_missing=not bool(relation_mappings),
        )

    def metrics_applicable(self, item: CanonicalItem) -> Mapping[str, bool]:
        return {
            "quality_corr": False,
            "concept_coverage": False,
            "relational_coverage": False,
            "auc": False,
            "structural": bool(item.parsed and item.parsed.mapped_relations),
            "similarity": bool(item.parsed and item.parsed.mapped_concepts),
        }

