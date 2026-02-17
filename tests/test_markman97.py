from src.studies.markman97 import Markman97Study


def test_markman97_loader_prefers_mk97_when_both_variants_exist(tmp_path):
    study = Markman97Study()
    for fname in study.MK97_SOURCES + study.MK97_TARGETS:
        (tmp_path / fname).write_text("mk97", encoding="utf-8")
    for fname in study.LEGACY_SOURCES + study.LEGACY_TARGETS:
        (tmp_path / fname).write_text("legacy", encoding="utf-8")

    items = study.load_items(str(tmp_path))

    assert len(items) == len(study.MK97_SOURCES) * len(study.MK97_TARGETS)
    assert all(item.id.startswith("markman97_mk97_") for item in items)


def test_markman97_loader_falls_back_to_legacy_variant(tmp_path):
    study = Markman97Study()
    for fname in study.LEGACY_SOURCES + study.LEGACY_TARGETS:
        (tmp_path / fname).write_text("legacy", encoding="utf-8")

    items = study.load_items(str(tmp_path))

    assert len(items) == len(study.LEGACY_SOURCES) * len(study.LEGACY_TARGETS)
    assert all(item.id.startswith("markman97_legacy_") for item in items)


def test_markman97_task_type_is_inferred_from_target_name(tmp_path):
    study = Markman97Study()
    for fname in study.MK97_SOURCES + study.MK97_TARGETS:
        (tmp_path / fname).write_text("text", encoding="utf-8")

    items = study.load_items(str(tmp_path))
    comp = [i for i in items if i.task_type == "comp_sci_target"]
    music = [i for i in items if i.task_type == "music_target"]

    assert len(comp) == len(study.MK97_SOURCES)
    assert len(music) == len(study.MK97_SOURCES)


def test_markman97_parser_rejects_non_json_output():
    study = Markman97Study()
    parsed = study.parse_output("not json")
    assert parsed.parse_error is True

