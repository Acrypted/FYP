from src.eval.run import assess_mapping_validation, compute_structural_consistency_checked
from src.studies.base import ParsedMappings


def test_lenient_valid_but_not_strict_when_relations_unresolvable():
    parsed = ParsedMappings(
        mapped_concepts=[{"src": "general", "tgt": "doctor"}],
        mapped_relations=[
            {
                "src_relation": "attack",
                "tgt_relation": "treat",
                "arg_map": {"army_group": "ray_group"},
            }
        ],
        quality_score=None,
        predicted_solution="use multiple weak rays",
        parse_error=False,
        shared_schema="multiple weak forces converge on one point",
        projected_inference="use many weak rays from different directions",
        role_mapping={"general": "doctor"},
    )
    validation = assess_mapping_validation(parsed)

    assert validation.is_well_formed is True
    assert validation.is_strict_mapping_valid is False
    assert compute_structural_consistency_checked("item_case1", validation) is None


def test_strict_valid_and_structural_consistency_computed():
    parsed = ParsedMappings(
        mapped_concepts=[
            {"src": "general", "tgt": "doctor"},
            {"src": "army", "tgt": "rays"},
            {"src": "fortress", "tgt": "tumor"},
        ],
        mapped_relations=[
            {
                "src_relation": "attack",
                "tgt_relation": "treat",
                "arg_map": {"Army": "Rays", "Fortress": "Tumor"},
            }
        ],
        quality_score=None,
        predicted_solution="use multiple weak rays",
        parse_error=False,
        shared_schema="converging weaker forces preserve surrounding structure",
        projected_inference="apply many low-intensity rays from multiple directions",
        role_mapping={"General": "Doctor", "Army": "Rays", "Fortress": "Tumor"},
    )
    validation = assess_mapping_validation(parsed)
    score = compute_structural_consistency_checked("item_case2", validation)

    assert validation.is_well_formed is True
    assert validation.is_strict_mapping_valid is True
    assert score is not None
    assert score > 0


def test_strict_valid_with_entity_alias_and_wrapped_arg_pairs():
    parsed = ParsedMappings(
        mapped_concepts=[
            {"src": "army", "tgt": "rays at high intensity"},
            {"src": "fortress", "tgt": "tumor"},
            {"src": "general", "tgt": "doctor"},
        ],
        mapped_relations=[
            {
                "src_relation": "divide army",
                "tgt_relation": "use multiple rays at lower intensity",
                "arg_map": {"src_entity": "army", "tgt_entity": "rays"},
            }
        ],
        quality_score=None,
        predicted_solution="use multiple weak rays",
        parse_error=False,
        shared_schema="divide force and converge from multiple directions",
        projected_inference="use several low-intensity rays from many paths",
        role_mapping={
            "army": "rays at high intensity",
            "fortress": "tumor",
            "general": "doctor",
        },
    )
    validation = assess_mapping_validation(parsed)
    score = compute_structural_consistency_checked("item_case_alias", validation)

    assert validation.is_well_formed is True
    assert validation.is_strict_mapping_valid is True
    assert score is not None
    assert score > 0


def test_missing_shared_schema_is_not_well_formed():
    parsed = ParsedMappings(
        mapped_concepts=[{"src": "general", "tgt": "doctor"}],
        mapped_relations=[],
        quality_score=None,
        predicted_solution="use weak rays",
        parse_error=False,
        shared_schema="",
        projected_inference="use weak rays from different directions",
        role_mapping={"general": "doctor"},
    )
    validation = assess_mapping_validation(parsed)

    assert validation.is_well_formed is False
    assert validation.is_strict_mapping_valid is False
