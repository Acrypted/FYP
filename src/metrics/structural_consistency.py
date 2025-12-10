"""
Structural Consistency Score (Version B): ConsScore = R_good / R_mapped.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple


RELATION_PATTERN = re.compile(
    r"(?P<src_rel>\w+)\s*\((?P<src_args>[^)]*)\)\s*[-=]>?\s*(?P<tgt_rel>\w+)\s*\((?P<tgt_args>[^)]*)\)"
)


def _parse_relation_pair(rel: str) -> Tuple[List[str], List[str]]:
    match = RELATION_PATTERN.search(rel)
    if not match:
        return [], []
    src_args = [a.strip() for a in match.group("src_args").split(",") if a.strip()]
    tgt_args = [a.strip() for a in match.group("tgt_args").split(",") if a.strip()]
    return src_args, tgt_args


def structural_consistency_score(mapped_relations: List[str]) -> float:
    """
    Computes the proportion of mapped relations that respect one-to-one argument mapping.
    """

    if not mapped_relations:
        return 0.0

    arg_map: Dict[str, str] = {}
    reverse_map: Dict[str, str] = {}
    r_mapped = 0
    r_good = 0

    for rel in mapped_relations:
        src_args, tgt_args = _parse_relation_pair(rel)
        if not src_args or not tgt_args or len(src_args) != len(tgt_args):
            continue
        r_mapped += 1
        consistent = True
        for s_arg, t_arg in zip(src_args, tgt_args):
            if s_arg in arg_map and arg_map[s_arg] != t_arg:
                consistent = False
                break
            if t_arg in reverse_map and reverse_map[t_arg] != s_arg:
                consistent = False
                break
        if consistent:
            for s_arg, t_arg in zip(src_args, tgt_args):
                arg_map[s_arg] = t_arg
                reverse_map[t_arg] = s_arg
            r_good += 1

    if r_mapped == 0:
        return 0.0
    return r_good / r_mapped
