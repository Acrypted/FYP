"""
Prompt templates for the analogy evaluation pipeline.
"""

from __future__ import annotations

from typing import Dict, List

from .loader import AnalogyItem


def quality_prompt(item: AnalogyItem) -> List[Dict[str, str]]:
    system = (
        "You are an expert cognitive scientist evaluating analogies drawn from classic studies "
        "(Gentner, Holyoak, Kurtz, Markman, Olguin, Reeves, Bassok, Wharton, Chen, Maier, Clement & Gentner, "
        "Spellman, and related work). The corpus includes near, far, and distractor conditions plus explicit mapping tasks.\n"
        "Rate the overall analogy quality between the Source and Target from 0 to 10.\n"
        "Consider aptness, relational alignment, novelty, usefulness, and surprise.\n"
        'Return only a JSON object: {"quality": float}'
    )
    user = f"Source:\n{item.source_text}\n\nTarget:\n{item.target_text}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def mapping_prompt(item: AnalogyItem) -> List[Dict[str, str]]:
    system = (
        "Extract the explicit mapping between the Source and Target stories from a psychology analogy corpus "
        "containing near, far, and distractor pairs.\n"
        "Capture mapped nouns, mapped verbs, and mapped relations as pairs.\n"
        "Relations should be formatted as R(source_arg1, source_arg2) -> R(target_arg1, target_arg2).\n"
        "Avoid identity/self mappings (do not map the same word to itself) and avoid duplicates.\n"
        'Output JSON only:\n'
        '{\n  "mapped_nouns": ["source_noun -> target_noun", ...],\n'
        '  "mapped_verbs": ["source_verb -> target_verb", ...],\n'
        '  "mapped_relations": ["R(a,b) -> R(c,d)", ...]\n}'
    )
    user = f"Source:\n{item.source_text}\n\nTarget:\n{item.target_text}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def schema_prompt(item: AnalogyItem) -> List[Dict[str, str]]:
    system = (
        "Infer the shared relational schema or principle that links the two stories (classic analogy experiments "
        "often embed causal or structural patterns). Near/far/distractor variants may appear.\n"
        "Return only JSON: {\"schema\": \"...\"}"
    )
    user = f"Source:\n{item.source_text}\n\nTarget:\n{item.target_text}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def classification_prompt(item: AnalogyItem) -> List[Dict[str, str]]:
    system = (
        "Decide whether the Source and Target form a valid analogy (relational match beyond surface similarity) given "
        "psychology corpus conditions such as near, far, and distractor pairings.\n"
        'Respond strictly with JSON: {"is_analogy": true/false}'
    )
    user = f"Source:\n{item.source_text}\n\nTarget:\n{item.target_text}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
