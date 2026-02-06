from src.studies.holyoak83 import Holyoak83Study
from src.metrics.relational_coverage import relational_coverage
from src.metrics.analogy_auc import analogy_auc


def test_holyoak83_loader_creates_6_items_and_dedupes_tumour_target(tmp_path):
    study = Holyoak83Study()
    # create minimal files
    root = tmp_path
    for fname in study.SOURCES:
        (root / fname).write_text("S", encoding="utf-8")
    tumor = "TUMOR TEXT"
    (root / "Holyoak83_Target_1 Tumor LongerVersion.T.txt").write_text(tumor, encoding="utf-8")
    (root / "Holyoak83_Target_2 Tumor Problem.T.txt").write_text(tumor, encoding="utf-8")
    (root / "Holyoak83_Target_1 BirthdayParty.T.txt").write_text("B", encoding="utf-8")
    items = study.load_items(str(root))
    assert len(items) == 6  # 5 convergence + 1 swinging


def test_holyoak83_gold_labels_convergence_has_4_pos_1_neg(tmp_path):
    study = Holyoak83Study()
    root = tmp_path
    for fname in study.SOURCES:
        (root / fname).write_text("S", encoding="utf-8")
    tumor = "TUMOR TEXT"
    (root / "Holyoak83_Target_1 Tumor LongerVersion.T.txt").write_text(tumor, encoding="utf-8")
    (root / "Holyoak83_Target_2 Tumor Problem.T.txt").write_text(tumor, encoding="utf-8")
    (root / "Holyoak83_Target_1 BirthdayParty.T.txt").write_text("B", encoding="utf-8")
    items = study.load_items(str(root))
    conv = [i for i in items if i.task_type == "convergence"]
    positives = sum(1 for i in conv if i.gold_is_analogy == 1)
    negatives = sum(1 for i in conv if i.gold_is_analogy == 0)
    assert positives == 4 and negatives == 1


def test_relational_coverage_undefined_without_denominator():
    assert relational_coverage([], None) is None


def test_auc_undefined_with_one_class():
    assert analogy_auc([0.1, 0.2], [1, 1]) is None


def test_parser_rejects_non_json_output():
    study = Holyoak83Study()
    parsed = study.parse_output("not json")
    assert parsed.parse_error is True
