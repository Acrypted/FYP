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
        '  "is_analogy": true,\n'
        '  "confidence": 0.0,\n'
        '  "relational_schema": "...",\n'
        '  "role_mapping": [\n'
        '    {"source_role":"...","target_role":"...","evidence":"..."}\n'
        "  ],\n"
        '  "surface_similarity_notes": ["..."],\n'
        '  "candidate_inferences": [\n'
        '    {"inference":"...","justification":"..."}\n'
        "  ]\n"
        "}"
    )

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
            "You are an evaluator of analogical reasoning, not an answer-key solver.\n\n"
            "Task: Given two texts (SOURCE and TARGET), do your best to interpret whether an analogy exists and, if so, describe it. "
            'Do NOT attempt to "match a known canonical solution" or optimise toward what you think the dataset expects. '
            "Use only information present in the texts.\n\n"
            "Output (JSON only):\n"
            "{\n"
            '  "is_analogy": true/false,\n'
            '  "confidence": 0.0-1.0,\n'
            '  "relational_schema": "one sentence abstract relation (no story details)",\n'
            '  "role_mapping": [{"source_role":"...", "target_role":"...", "evidence":"short quote/phrase from each text"}],\n'
            '  "surface_similarity_notes": ["briefly note any misleading surface matches you ignored"],\n'
            '  "candidate_inferences": [{"inference":"...", "justification":"how it follows from the mapping"}]\n'
            "}\n\n"
            "Constraints:\n"
            "- Prefer relational/causal structure over shared topics or keywords.\n"
            "- Enforce one-to-one role mapping; if uncertain, omit the mapping rather than guessing.\n"
            "- If no strong shared structure exists, set is_analogy=false and explain briefly in relational terms.\n"
            "- Do not use filenames, IDs, or metadata tokens as roles.\n"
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

    def parse_output(self, raw: str) -> ParsedMappings:
        data = coerce_json(raw)
        required_keys = {
            "is_analogy",
            "confidence",
            "relational_schema",
            "role_mapping",
            "surface_similarity_notes",
            "candidate_inferences",
        }
        if not required_keys.issubset(data):
            return ParsedMappings([], [], None, "", parse_error=True)

        role_mapping = data.get("role_mapping") or []
        parsed_concepts = []
        parsed_roles: List[Dict[str, str]] = []
        for role in role_mapping:
            if isinstance(role, dict) and {"source_role", "target_role", "evidence"}.issubset(role):
                src_role = str(role["source_role"]).strip()
                tgt_role = str(role["target_role"]).strip()
                evidence = str(role["evidence"]).strip()
                parsed_roles.append(
                    {"source_role": src_role, "target_role": tgt_role, "evidence": evidence}
                )
                if src_role and tgt_role:
                    parsed_concepts.append({"src": src_role, "tgt": tgt_role})

        conf = data.get("confidence")
        try:
            conf_val = float(conf)
        except Exception:
            conf_val = None

        is_analogy_raw = data.get("is_analogy")
        if isinstance(is_analogy_raw, bool):
            is_analogy = is_analogy_raw
        else:
            is_analogy = None

        notes_raw = data.get("surface_similarity_notes") or []
        notes = [str(n) for n in notes_raw if isinstance(n, (str, int, float)) and str(n).strip()]
        inferences_raw = data.get("candidate_inferences") or []
        inferences: List[Dict[str, str]] = []
        for inf in inferences_raw:
            if isinstance(inf, dict):
                inference_text = str(inf.get("inference", "")).strip()
                justification = str(inf.get("justification", "")).strip()
                if inference_text or justification:
                    inferences.append(
                        {"inference": inference_text, "justification": justification}
                    )

        relational_schema = str(data.get("relational_schema", "")).strip()
        return ParsedMappings(
            mapped_concepts=parsed_concepts,
            mapped_relations=[],
            quality_score=conf_val,
            predicted_solution=relational_schema,
            parse_error=False,
            is_analogy=is_analogy,
            confidence=conf_val,
            relational_schema=relational_schema,
            role_mapping=parsed_roles,
            surface_similarity_notes=notes,
            candidate_inferences=inferences,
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

