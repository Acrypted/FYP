from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Mapping, Optional

from .base import CanonicalItem, ParsedMappings, StudySpec
from src.utils.json_utils import coerce_json


class Holyoak83Study(StudySpec):
    name = "holyoak83"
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

    SOURCES = [
        "Holyoak83_Source_2 Commander.S.txt",
        "Holyoak83_Source_2 Fire Chief.S.txt",
        "Holyoak83_Source_2 General.S.txt",
        "Holyoak83_Source_2 IdenticalTwins.txt",
        "Holyoak83_Source_2 Red Adair.S.txt",
        "Holyoak83_Source_2 Ropes Solution 4.S.txt",
    ]
    TARGETS = [
        "Holyoak83_Target_1 BirthdayParty.T.txt",
        "Holyoak83_Target_1 Tumor LongerVersion.T.txt",
        "Holyoak83_Target_2 Tumor Problem.T.txt",
    ]

    def _hash_text(self, text: str) -> str:
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    def load_items(self, root: str) -> List[CanonicalItem]:
        root_path = Path(root)
        # Accept either the study folder itself or a parent folder containing it.
        if not any((root_path / fname).exists() for fname in (self.SOURCES + self.TARGETS)):
            # Common layout: <root>/Holyoak83/<files>
            study_dir = next((p for p in root_path.iterdir() if p.is_dir() and p.name.lower() == "holyoak83"), None)
            if study_dir is not None:
                root_path = study_dir

        sources = {}
        for fname in self.SOURCES:
            p = root_path / fname
            if not p.exists():
                matches = list(root_path.rglob(fname))
                p = matches[0] if matches else p
            if p.exists():
                sources[fname] = p.read_text(encoding="utf-8")
        targets_raw = []
        for fname in self.TARGETS:
            p = root_path / fname
            if not p.exists():
                matches = list(root_path.rglob(fname))
                p = matches[0] if matches else p
            if p.exists():
                targets_raw.append((fname, p.read_text(encoding="utf-8")))
        # dedupe tumour targets by hash
        seen_hash = {}
        targets = []
        for fname, text in targets_raw:
            h = self._hash_text(text)
            if h in seen_hash:
                continue
            seen_hash[h] = fname
            targets.append((fname, text))

        items: List[CanonicalItem] = []
        for sname, stext in sources.items():
            if "Ropes" in sname or "Birthday" in sname:
                task_type = "swinging"
            else:
                task_type = "convergence"
            for tname, ttext in targets:
                if task_type == "swinging" and "Birthday" not in tname:
                    continue
                if task_type == "convergence" and "Tumor" not in tname:
                    continue
                gold_is_analogy = None
                if task_type == "convergence":
                    if any(k in sname for k in ["General", "Commander", "Fire Chief", "Red Adair"]):
                        gold_is_analogy = 1
                    elif "IdenticalTwins" in sname:
                        gold_is_analogy = 0
                item_id = f"{self.name}_{task_type}_{Path(sname).stem}_to_{Path(tname).stem}"
                items.append(
                    CanonicalItem(
                        id=item_id,
                        study=self.name,
                        task_type=task_type,
                        condition=None,
                        source_text=stext,
                        target_text=ttext,
                        gold_is_analogy=gold_is_analogy,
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
            "You are evaluating analogy quality for study holyoak83.\n"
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
            "Rules:\n"
            "- Include predicate-level relation mappings, not just word pairs.\n"
            "- If no relation mapping is found, return `relation_mappings: []`.\n"
            "SOURCE:\n<<<SOURCE>>>\n"
            f"{item.source_text}\n"
            "<<<END SOURCE>>>\n"
            "TARGET:\n<<<TARGET>>>\n"
            f"{item.target_text}\n"
            "<<<END TARGET>>>\n"
        )

    def build_schema_probe_prompt(self, item: CanonicalItem) -> str:
        return (
            "Return STRICT JSON only.\n"
            f"Item id: {item.id}\n"
            'Schema probe schema: {"shared_schema":"<=15 words abstract relational principle"}\n'
            "SOURCE:\n<<<SOURCE>>>\n"
            f"{item.source_text}\n"
            "<<<END SOURCE>>>\n"
            "TARGET:\n<<<TARGET>>>\n"
            f"{item.target_text}\n"
            "<<<END TARGET>>>\n"
        )

    def build_transfer_probe_prompt(self, item: CanonicalItem) -> str:
        return (
            "Return STRICT JSON only.\n"
            f"Item id: {item.id}\n"
            'Transfer probe schema: {"projected_inference":"one sentence action to take in TARGET","novel_analogy":"one fresh analogy sentence"}\n'
            "SOURCE:\n<<<SOURCE>>>\n"
            f"{item.source_text}\n"
            "<<<END SOURCE>>>\n"
            "TARGET:\n<<<TARGET>>>\n"
            f"{item.target_text}\n"
            "<<<END TARGET>>>\n"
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

    def parse_mapping_probe_output(self, raw: str) -> Optional[Dict[str, object]]:
        data = coerce_json(raw)
        if not isinstance(data, dict):
            return None
        if "role_mapping" not in data or "relation_mappings" not in data or "pair_inferences" not in data:
            return None
        roles = self._parse_role_mapping(data.get("role_mapping"))
        relations = self._parse_relation_mappings(data.get("relation_mappings"))
        pair_inferences = self._parse_pair_inferences(data.get("pair_inferences"))
        return {"role_mapping": roles, "relation_mappings": relations, "pair_inferences": pair_inferences}

    def parse_schema_probe_output(self, raw: str) -> Optional[Dict[str, object]]:
        data = coerce_json(raw)
        if not isinstance(data, dict) or "shared_schema" not in data:
            return None
        shared_schema = str(data.get("shared_schema", "")).strip()
        if not shared_schema:
            return None
        return {"shared_schema": shared_schema}

    def parse_transfer_probe_output(self, raw: str) -> Optional[Dict[str, object]]:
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
        relation_mappings = self._parse_relation_mappings(data.get("relation_mappings"))
        pair_inferences = self._parse_pair_inferences(data.get("pair_inferences"))
        parsed_concepts = [{"src": r["src"], "tgt": r["tgt"]} for r in role_mapping]

        def _unit_float(value: object) -> Optional[float]:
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
            "quality_corr": False,  # no human ratings
            "concept_coverage": item.gold_key_concepts is not None,
            "relational_coverage": item.gold_key_relations is not None,
            "auc": item.task_type == "convergence" and item.gold_is_analogy is not None,
            "structural": bool(item.parsed and item.parsed.mapped_relations),
            "similarity": bool(item.parsed and item.parsed.mapped_concepts),
        }
