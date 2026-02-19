from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple


@dataclass
class ParsedMappings:
    mapped_concepts: List[Dict[str, str]]  # {"src":..., "tgt":...}
    mapped_relations: List[Dict[str, object]]  # {"src_relation":..., "tgt_relation":..., "arg_map":{...}}
    quality_score: Optional[float]
    predicted_solution: str
    parse_error: bool = False
    is_analogy: Optional[bool] = None
    confidence: Optional[float] = None
    relational_schema: str = ""
    shared_schema: str = ""
    projected_inference: str = ""
    novel_analogy: str = ""
    relation_mappings_required_missing: bool = False
    is_well_formed: Optional[bool] = None
    is_strict_mapping_valid: Optional[bool] = None
    mapping_failure_reason: Optional[str] = None
    role_mapping: Optional[List[Dict[str, str]]] = None
    pair_inferences: Optional[List[Dict[str, str]]] = None
    surface_similarity_notes: Optional[List[str]] = None
    candidate_inferences: Optional[List[Dict[str, Any]]] = None


@dataclass
class CanonicalItem:
    id: str
    study: str
    task_type: str
    condition: Optional[str]
    source_text: str
    target_text: str
    gold_is_analogy: Optional[int]
    human_rating: Optional[float]
    gold_key_concepts: Optional[List[str]]
    gold_key_relations: Optional[List[str]]
    gold_inferences: Optional[List[str]]
    model_output_raw: Optional[str] = None
    parsed: Optional[ParsedMappings] = None


class StudySpec(Protocol):
    name: str

    def load_items(self, root: str) -> List[CanonicalItem]:
        ...

    def build_prompt(self, item: CanonicalItem) -> str:
        ...

    def build_prompt_light(self, item: CanonicalItem) -> str:
        ...

    def parse_output(self, raw: str) -> ParsedMappings:
        ...

    def metrics_applicable(self, item: CanonicalItem) -> Mapping[str, bool]:
        ...

    def build_mapping_probe_prompt(self, item: CanonicalItem) -> str:
        ...

    def parse_mapping_probe_output(self, raw: str) -> Optional[Dict[str, Any]]:
        ...

    def build_schema_probe_prompt(self, item: CanonicalItem) -> str:
        ...

    def parse_schema_probe_output(self, raw: str) -> Optional[Dict[str, Any]]:
        ...

    def build_transfer_probe_prompt(self, item: CanonicalItem) -> str:
        ...

    def parse_transfer_probe_output(self, raw: str) -> Optional[Dict[str, Any]]:
        ...
