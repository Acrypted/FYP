from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Mapping, Optional

from .base import CanonicalItem, ParsedMappings, StudySpec
from src.utils.json_utils import coerce_json


class Holyoak83Study(StudySpec):
    name = "holyoak83"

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
            "You are analysing an analogy item from study holyoak83.\n"
            "Return STRICT JSON only, no prose.\n"
            "Mapped concepts must be verbatim substrings from the SOURCE and TARGET blocks.\n"
            "Do not use filenames, IDs, or other metadata.\n"
            "Schema:\n"
            '{\n'
            '  "mapped_concepts": [{"src": "...", "tgt": "..."}, ...],\n'
            '  "mapped_relations": [{"src_relation":"...","tgt_relation":"...","arg_map":{"src":"tgt",...}}, ...],\n'
            '  "quality_score": <float between 0 and 1>,\n'
            '  "predicted_solution": "<short text>"\n'
            '}\n'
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
        required_keys = {"mapped_concepts", "mapped_relations", "quality_score", "predicted_solution"}
        if not required_keys.issubset(data):
            return ParsedMappings([], [], None, "", parse_error=True)
        concepts = data.get("mapped_concepts") or []
        rels = data.get("mapped_relations") or []
        parsed_concepts = []
        for c in concepts:
            if isinstance(c, dict) and "src" in c and "tgt" in c:
                parsed_concepts.append({"src": str(c["src"]), "tgt": str(c["tgt"])})
        parsed_rels = []
        for r in rels:
            if isinstance(r, dict) and {"src_relation", "tgt_relation", "arg_map"}.issubset(r):
                arg_map = r.get("arg_map") or {}
                if isinstance(arg_map, dict):
                    parsed_rels.append(
                        {
                            "src_relation": str(r["src_relation"]),
                            "tgt_relation": str(r["tgt_relation"]),
                            "arg_map": {str(k): str(v) for k, v in arg_map.items()},
                        }
                    )
        qs = data.get("quality_score")
        try:
            qs_val = float(qs)
        except Exception:
            qs_val = None
        return ParsedMappings(
            mapped_concepts=parsed_concepts,
            mapped_relations=parsed_rels,
            quality_score=qs_val,
            predicted_solution=str(data.get("predicted_solution", "")),
            parse_error=False,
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
