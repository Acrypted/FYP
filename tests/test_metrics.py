import pytest

from src.metrics.structural_consistency import structural_consistency_score
from src.metrics.relational_coverage import relational_coverage
from src.metrics.inference_f1 import inference_f1
from src.metrics.concept_coverage import concept_coverage
from src.metrics.analogy_auc import analogy_auc
from src.metrics.mapping_size import mapping_size


def test_structural_consistency_perfect():
    mapping = [("a", "x"), ("b", "y")]
    rels = [("r1", "r1", {"a": "x", "b": "y"})]
    assert structural_consistency_score(mapping, rels) == 1.0


def test_structural_consistency_cross():
    mapping = [("a", "x"), ("b", "y")]
    rels = [("r1", "r1", {"a": "y", "b": "x"})]
    assert structural_consistency_score(mapping, rels) == 0.0


def test_relational_coverage_requires_denominator():
    assert relational_coverage([], None) is None
    assert relational_coverage(["r"], 2) == 0.5


def test_inference_f1_overlap():
    pred = ["A beats B", "C defends D"]
    gold = ["a beats b"]
    assert inference_f1(pred, gold) == 0.5
    assert inference_f1([], []) == 1.0
    assert inference_f1([], ["x"]) == 0.0


def test_concept_coverage_key_concepts():
    mapped = ["heart", "artery"]
    gold = ["heart", "lung", "artery"]
    assert concept_coverage(mapped, gold) == 2 / 3
    assert concept_coverage(mapped, None) is None


def test_auc_one_class_none():
    assert analogy_auc([0.1, 0.2], [1, 1]) is None
    assert analogy_auc([0.1, 0.9], [0, 1]) is not None


def test_mapping_size_unique():
    assert mapping_size(["a -> b", "a -> b"], [], []) == 1
