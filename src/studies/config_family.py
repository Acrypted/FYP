from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import yaml

from .base import CanonicalItem, ParsedMappings, StudySpec
from src.utils.json_utils import coerce_json


ROLE_PATTERNS = {
    "source": re.compile(r"(source|src)", re.IGNORECASE),
    "target": re.compile(r"(target|tgt)", re.IGNORECASE),
}


def _strip_role_tokens(stem: str) -> str:
    s = ROLE_PATTERNS["source"].sub("", stem)
    s = ROLE_PATTERNS["target"].sub("", s)
    return re.sub(r"[_\-\s]+", "_", s).strip("_").lower()


@dataclass
class TaskRule:
    pattern: str
    task_type: str

    def matches(self, name: str) -> bool:
        return re.search(self.pattern, name, re.IGNORECASE) is not None


@dataclass
class GoldLabelRule:
    source_pattern: str
    target_pattern: Optional[str]
    gold_is_analogy: Optional[int]

    def matches(self, s: str, t: str) -> bool:
        if not re.search(self.source_pattern, s, re.IGNORECASE):
            return False
        if self.target_pattern and not re.search(self.target_pattern, t, re.IGNORECASE):
            return False
        return True


@dataclass
class CapabilityConfig:
    quality_corr: bool = False
    concept_coverage: bool = False
    relational_coverage: bool = False
    auc: bool = False
    structural: bool = True
    similarity: bool = True


@dataclass
class StudyFamilyConfig:
    name: str
    root: str
    source_glob: str
    target_glob: str
    pairing_strategy: str = "by_stem"  # by_stem | by_folder | cartesian
    task_rules: List[TaskRule] = field(default_factory=list)
    gold_label_rules: List[GoldLabelRule] = field(default_factory=list)
    capabilities: CapabilityConfig = field(default_factory=CapabilityConfig)


def load_study_config(path: str) -> StudyFamilyConfig:
    cfg = yaml.safe_load(Path(path).read_text())
    task_rules = [TaskRule(**r) for r in cfg.get("task_rules", [])]
    gold_rules = [GoldLabelRule(**r) for r in cfg.get("gold_label_rules", [])]
    caps = CapabilityConfig(**cfg.get("capabilities", {}))
    return StudyFamilyConfig(
        name=cfg["name"],
        root=cfg["root"],
        source_glob=cfg["source_glob"],
        target_glob=cfg["target_glob"],
        pairing_strategy=cfg.get("pairing_strategy", "by_stem"),
        task_rules=task_rules,
        gold_label_rules=gold_rules,
        capabilities=caps,
    )


class GenericStudy(StudySpec):
    def __init__(self, config: StudyFamilyConfig):
        self.config = config
        self.name = config.name

    def _role(self, name: str) -> Optional[str]:
        if ROLE_PATTERNS["source"].search(name):
            return "source"
        if ROLE_PATTERNS["target"].search(name):
            return "target"
        return None

    def _task_type(self, fname: str) -> Optional[str]:
        for r in self.config.task_rules:
            if r.matches(fname):
                return r.task_type
        return None

    def load_items(self, root: str) -> List[CanonicalItem]:
        root_path = Path(root)
        sources = list(root_path.glob(self.config.source_glob))
        targets = list(root_path.glob(self.config.target_glob))
        source_map: Dict[str, Path] = {}
        for s in sources:
            stem_key = _strip_role_tokens(s.stem)
            source_map.setdefault(stem_key, s)
        target_map: Dict[str, Path] = {}
        for t in targets:
            stem_key = _strip_role_tokens(t.stem)
            target_map.setdefault(stem_key, t)

        pairs: List[Tuple[Path, Path]] = []
        if self.config.pairing_strategy == "by_stem":
            for key, spath in source_map.items():
                if key in target_map:
                    pairs.append((spath, target_map[key]))
        elif self.config.pairing_strategy == "by_folder":
            for spath in sources:
                for tpath in targets:
                    if spath.parent == tpath.parent:
                        pairs.append((spath, tpath))
        else:  # cartesian
            for spath in sources:
                for tpath in targets:
                    pairs.append((spath, tpath))

        items: List[CanonicalItem] = []
        for spath, tpath in pairs:
            stext = spath.read_text(encoding="utf-8")
            ttext = tpath.read_text(encoding="utf-8")
            task_type = self._task_type(tpath.name) or self._task_type(spath.name) or "unspecified"
            gold = None
            for rule in self.config.gold_label_rules:
                if rule.matches(spath.name, tpath.name):
                    gold = rule.gold_is_analogy
                    break
            cid = f"{self.name}_{spath.stem}_to_{tpath.stem}"
            items.append(
                CanonicalItem(
                    id=cid,
                    study=self.name,
                    task_type=task_type,
                    condition=None,
                    source_text=stext,
                    target_text=ttext,
                    gold_is_analogy=gold,
                    human_rating=None,
                    gold_key_concepts=None,
                    gold_key_relations=None,
                    gold_inferences=None,
                )
            )
        return items

    def build_prompt(self, item: CanonicalItem) -> str:
        return (
            "Return STRICT JSON only. Schema:\n"
            '{\n'
            '  "mapped_concepts": [{"src": "...", "tgt": "..."}, ...],\n'
            '  "mapped_relations": [{"src_relation":"...","tgt_relation":"...","arg_map":{"src":"tgt",...}}, ...],\n'
            '  "quality_score": <float between 0 and 1>,\n'
            '  "predicted_solution": "<short text>"\n'
            '}\n'
            f"Source:\n{item.source_text}\n\nTarget:\n{item.target_text}\n"
        )

    def build_prompt_light(self, item: CanonicalItem) -> str:
        return (
            "Return STRICT JSON only. Schema:\n"
            '{ "quality_score": <float between 0 and 1> }\n'
            f"Source:\n{item.source_text}\n\nTarget:\n{item.target_text}\n"
        )

    def parse_output(self, raw: str) -> ParsedMappings:
        data = coerce_json(raw)
        required = {"mapped_concepts", "mapped_relations", "quality_score", "predicted_solution"}
        if not required.issubset(data):
            return ParsedMappings([], [], None, "", parse_error=True)
        concepts = []
        for c in data.get("mapped_concepts") or []:
            if isinstance(c, dict) and {"src", "tgt"}.issubset(c):
                concepts.append({"src": str(c["src"]), "tgt": str(c["tgt"])})
        relations = []
        for r in data.get("mapped_relations") or []:
            if isinstance(r, dict) and {"src_relation", "tgt_relation", "arg_map"}.issubset(r):
                arg_map = r.get("arg_map") or {}
                if isinstance(arg_map, dict):
                    relations.append(
                        {
                            "src_relation": str(r["src_relation"]),
                            "tgt_relation": str(r["tgt_relation"]),
                            "arg_map": {str(k): str(v) for k, v in arg_map.items()},
                        }
                    )
        try:
            qs = float(data.get("quality_score"))
        except Exception:
            qs = None
        return ParsedMappings(
            mapped_concepts=concepts,
            mapped_relations=relations,
            quality_score=qs,
            predicted_solution=str(data.get("predicted_solution", "")),
            parse_error=False,
        )

    def metrics_applicable(self, item: CanonicalItem) -> Mapping[str, bool]:
        caps = self.config.capabilities
        return {
            "quality_corr": caps.quality_corr and item.human_rating is not None,
            "concept_coverage": caps.concept_coverage and item.gold_key_concepts is not None,
            "relational_coverage": caps.relational_coverage and item.gold_key_relations is not None,
            "auc": caps.auc and item.gold_is_analogy is not None,
            "structural": caps.structural and item.parsed is not None and bool(item.parsed.mapped_relations),
            "similarity": caps.similarity and item.parsed is not None and bool(item.parsed.mapped_concepts),
        }
