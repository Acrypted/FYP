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
        parsed_rels = []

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
            mapped_relations=parsed_rels,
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
            "quality_corr": False,  # no human ratings
            "concept_coverage": item.gold_key_concepts is not None,
            "relational_coverage": item.gold_key_relations is not None,
            "auc": item.task_type == "convergence" and item.gold_is_analogy is not None,
            "structural": bool(item.parsed and item.parsed.mapped_relations),
            "similarity": bool(item.parsed and item.parsed.mapped_concepts),
        }
