"""
Corpus loader for psychology analogy datasets.

Heuristically pairs source/target stories, detects experimental condition,
and attaches optional human ratings embedded in filenames or headers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


ROLE_KEYWORDS = {
    "source": {"source", "src", "s"},
    "target": {"target", "tgt", "tar", "t"},
    "distractor": {"distractor", "foil", "decoy"},
}

CONDITION_KEYWORDS = {
    "near": {"near", "close"},
    "far": {"far", "distant", "remote"},
    "distractor": {"distractor", "foil", "decoy"},
}


@dataclass
class AnalogyItem:
    """
    Representation of a single analogy pair drawn from the corpus.
    """

    id: str
    source_text: str
    target_text: str
    condition: str
    human_rating: Optional[float] = None
    source_path: Optional[Path] = None
    target_path: Optional[Path] = None


def _tokenise_stem(name: str) -> List[str]:
    stem = Path(name).stem.lower()
    return [t for t in re.split(r"[_\-\s]+", stem) if t]


def _detect_role(tokens: List[str]) -> str:
    for role, keys in ROLE_KEYWORDS.items():
        if any(tok in keys for tok in tokens):
            return role
    return "unknown"


def _detect_condition(tokens: List[str]) -> str:
    for condition, keys in CONDITION_KEYWORDS.items():
        if any(tok in keys for tok in tokens):
            return condition
    return "unknown"


def _parse_human_rating(filename: str, text: str) -> Optional[float]:
    pattern = re.compile(r"(?:rating|score|human[_\-]?rating|qual)[^\d]?(\d+(?:\.\d+)?)", re.IGNORECASE)
    match = pattern.search(filename)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            pass

    header_match = re.search(r"^\s*(?:rating|human[_\-]?rating)\s*[:=]\s*(\d+(?:\.\d+)?)", text, re.IGNORECASE | re.MULTILINE)
    if header_match:
        try:
            return float(header_match.group(1))
        except ValueError:
            return None
    return None


def _derive_base_id(tokens: List[str], role: str, condition: str, path: Path) -> str:
    drop_tokens = set(ROLE_KEYWORDS.get(role, [])) | set(CONDITION_KEYWORDS.get(condition, []))
    if role != "unknown":
        # take tokens before the role marker when possible to align source/target variants
        try:
            role_idx = next(i for i, t in enumerate(tokens) if t in ROLE_KEYWORDS.get(role, []))
            candidate = [t for t in tokens[:role_idx] if t not in drop_tokens]
        except StopIteration:
            candidate = [t for t in tokens if t not in drop_tokens]
    else:
        candidate = [t for t in tokens if t not in drop_tokens]
    base_id = "_".join(candidate) or path.parent.name or "analogy"
    return base_id.lower()


def _read_story(path: Path) -> Tuple[str, Optional[float]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    rating = _parse_human_rating(path.name, text)
    return text.strip(), rating


def load_corpus(root: str) -> List[AnalogyItem]:
    """
    Recursively load all story files from the organised corpus directory.
    Files are grouped into source/target pairs by filename heuristics.
    """

    root_path = Path(root)
    if not root_path.exists():
        raise FileNotFoundError(f"Corpus root does not exist: {root}")

    story_files = [
        p for p in root_path.rglob("*")
        if p.is_file() and p.suffix.lower() in {".txt", ".md", ".story"}
    ]

    grouped: Dict[str, Dict[str, object]] = {}
    for path in story_files:
        tokens = _tokenise_stem(path.name)
        role = _detect_role(tokens)
        condition = _detect_condition(tokens)
        base_id = _derive_base_id(tokens, role, condition, path)
        group_key = f"{base_id}:{condition}"

        entry = grouped.setdefault(
            group_key,
            {"source": None, "target": None, "condition": condition, "human_rating": None},
        )
        text, rating = _read_story(path)
        if role == "target":
            entry["target"] = (text, path)
        elif role == "source" or role == "unknown":
            entry["source"] = (text, path)
        else:
            # Treat distractors as targets when no explicit target exists.
            if entry["target"] is None:
                entry["target"] = (text, path)
            entry["condition"] = "distractor"

        if rating is not None:
            entry["human_rating"] = rating

    items: List[AnalogyItem] = []
    for group_key, entry in grouped.items():
        source = entry.get("source")
        target = entry.get("target")
        if not source or not target:
            continue

        source_text, source_path = source
        target_text, target_path = target
        condition = entry.get("condition") or "unknown"
        rating = entry.get("human_rating")

        item_id = group_key.replace(":", "_")
        items.append(
            AnalogyItem(
                id=item_id,
                source_text=source_text,
                target_text=target_text,
                condition=condition,
                human_rating=rating,
                source_path=source_path,
                target_path=target_path,
            )
        )

    return items
