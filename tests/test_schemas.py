"""Unit tests for Track 2 Pydantic v2 schemas (ParsedMission)."""
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

STARTER_DIR = Path(__file__).resolve().parent.parent / "round1" / "track2_decision" / "starter"
sys.path.insert(0, str(STARTER_DIR))

from schemas import (  # noqa: E402
    ACTION_ADAPTER,
    DecisionOutput,
    ExploreAction,
    InspectAction,
    LLMProposal,
    MoveAction,
    ParsedMission,
    ReturnAction,
    StopAndReportAction,
    TakePictureAction,
    validate_action,
    validate_decision_output,
    validate_llm_proposal,
    validate_parsed_mission,
)


EXAMPLE_MISSION = {
    "goal": "find cup next to saucer",
    "required_evidence": "photo",
    "constraints": ["do not enter kitchen"],
    "finish": "return to start",
    "missing_or_ambiguous": [],
}


def test_valid_spec_example_round_trip():
    mission = ParsedMission.model_validate(EXAMPLE_MISSION)
    assert mission.model_dump() == EXAMPLE_MISSION

    raw = json.dumps(EXAMPLE_MISSION)
    from_json = ParsedMission.model_validate_json(raw)
    assert from_json.model_dump() == EXAMPLE_MISSION


def test_valid_mission_with_missing_details_and_defaults():
    mission = ParsedMission(
        goal="find cup",
        required_evidence="photo",
        finish="unknown",
        missing_or_ambiguous=["which cup", "whether to return to start"],
    )
    assert mission.constraints == []
    assert mission.finish == "unknown"
    assert len(mission.missing_or_ambiguous) == 2


def test_whitespace_goal_rejected():
    bad = {**EXAMPLE_MISSION, "goal": "   "}
    with pytest.raises(ValidationError):
        ParsedMission.model_validate(bad)


def test_invalid_literal_values_rejected():
    bad_evidence = {**EXAMPLE_MISSION, "required_evidence": "video"}
    with pytest.raises(ValidationError):
        ParsedMission.model_validate(bad_evidence)

    bad_finish = {**EXAMPLE_MISSION, "finish": "go home whenever"}
    with pytest.raises(ValidationError):
        ParsedMission.model_validate(bad_finish)


def test_extra_field_forbidden():
    bad = {**EXAMPLE_MISSION, "priority": "high"}
    with pytest.raises(ValidationError):
        ParsedMission.model_validate(bad)


def test_strict_mode_rejects_wrong_types():
    wrong_goal_type = {**EXAMPLE_MISSION, "goal": 123}
    with pytest.raises(ValidationError):
        ParsedMission.model_validate(wrong_goal_type)

    wrong_constraints_type = {**EXAMPLE_MISSION, "constraints": "do not enter kitchen"}
    with pytest.raises(ValidationError):
        ParsedMission.model_validate(wrong_constraints_type)


def test_json_schema_has_enums_and_forbids_extra():
    schema = ParsedMission.model_json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"goal", "required_evidence", "finish"}
    assert schema["properties"]["required_evidence"]["enum"] == [
        "photo",
        "report",
        "unknown",
    ]
    assert schema["properties"]["finish"]["enum"] == [
        "return to start",
        "stop after evidence",
        "unknown",
    ]


def test_validate_parsed_mission_helper_formats_errors():
    ok_mission, ok_errors = validate_parsed_mission(json.dumps(EXAMPLE_MISSION))
    assert ok_mission is not None
    assert ok_errors == []

    bad_json = '{"goal": "", "required_evidence": "video", "finish": "now", "extra": 1}'
    bad_mission, bad_errors = validate_parsed_mission(bad_json)
    assert bad_mission is None
    assert len(bad_errors) >= 4
    joined = "\n".join(bad_errors)
    assert "goal:" in joined
    assert "required_evidence:" in joined
    assert "finish:" in joined
    assert "extra:" in joined

    broken_mission, broken_errors = validate_parsed_mission("not json at all")
    assert broken_mission is None
    assert len(broken_errors) == 1
    assert broken_errors[0].startswith("root:")

    wrong_input_mission, wrong_input_errors = validate_parsed_mission(42)  # type: ignore[arg-type]
    assert wrong_input_mission is None
    assert "expected JSON string or dict" in wrong_input_errors[0]


# ---------------------------------------------------------------------------
# Action schema tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("payload", "expected_cls"),
    [
        ({"action": "EXPLORE"}, ExploreAction),
        ({"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "E"}, MoveAction),
        ({"action": "INSPECT", "target": "d1"}, InspectAction),
        ({"action": "TAKE_PICTURE", "target": "d0"}, TakePictureAction),
        ({"action": "RETURN"}, ReturnAction),
        (
            {
                "action": "STOP_AND_REPORT",
                "report": {
                    "found": False,
                    "summary": "Ambiguous between d0 and d1.",
                    "candidates": ["d0", "d1"],
                },
            },
            StopAndReportAction,
        ),
    ],
)
def test_all_six_valid_actions(payload, expected_cls):
    parsed = ACTION_ADAPTER.validate_python(payload)
    assert isinstance(parsed, expected_cls)
    assert parsed.model_dump() == payload

    from_json = ACTION_ADAPTER.validate_json(json.dumps(payload))
    assert isinstance(from_json, expected_cls)
    assert from_json.model_dump() == payload


def test_action_forbids_cross_action_or_extra_args():
    # EXPLORE takes no args
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python({"action": "EXPLORE", "direction": "N"})

    # MOVE cannot include target
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python(
            {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "N", "target": "d0"}
        )

    # INSPECT requires target, not direction
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python({"action": "INSPECT", "direction": "E"})

    # RETURN takes no args
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python({"action": "RETURN", "target": "L0"})


def test_action_rejects_invalid_values_and_types():
    # Unknown action name
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python({"action": "ASK_USER", "question": "which cup?"})

    # Bad cardinal direction
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python(
            {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "NE"}
        )

    # Empty / whitespace target det_id
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python({"action": "INSPECT", "target": "   "})

    # STOP_AND_REPORT strict bool check (string "false" must NOT coerce to bool)
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python(
            {
                "action": "STOP_AND_REPORT",
                "report": {"found": "false", "summary": "Not found."},
            }
        )

    # STOP_AND_REPORT missing summary / empty summary
    with pytest.raises(ValidationError):
        ACTION_ADAPTER.validate_python(
            {"action": "STOP_AND_REPORT", "report": {"found": False, "summary": ""}}
        )


def test_action_json_schema_has_discriminator_and_six_variants():
    schema = ACTION_ADAPTER.json_schema()
    assert schema["discriminator"]["propertyName"] == "action"
    assert set(schema["discriminator"]["mapping"]) == {
        "EXPLORE",
        "MOVE_TO_ADJACENT_LOCATION",
        "INSPECT",
        "TAKE_PICTURE",
        "RETURN",
        "STOP_AND_REPORT",
    }
    assert len(schema["oneOf"]) == 6


def test_validate_action_helper_formats_errors():
    ok_action, ok_errors = validate_action('{"action": "INSPECT", "target": "d1"}')
    assert isinstance(ok_action, InspectAction)
    assert ok_errors == []

    bad_action, bad_errors = validate_action(
        '{"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "UP"}'
    )
    assert bad_action is None
    assert len(bad_errors) >= 1
    assert "direction" in bad_errors[0]

    wrong_type_action, wrong_type_errors = validate_action(123)  # type: ignore[arg-type]
    assert wrong_type_action is None
    assert "expected JSON string or dict" in wrong_type_errors[0]


# ---------------------------------------------------------------------------
# DecisionOutput schema tests
# ---------------------------------------------------------------------------


EXAMPLE_DECISION = {
    "action": {"action": "INSPECT", "target": "d1"},
    "reason": "The cup is partly hidden. Inspecting costs one step.",
    "confidence": 0.6,
    "unknowns": ["whether a saucer is next to d1"],
    "source": "rules",
}


def test_valid_decision_output_round_trip():
    decision = DecisionOutput.model_validate(EXAMPLE_DECISION)
    assert decision.model_dump() == EXAMPLE_DECISION

    from_json = DecisionOutput.model_validate_json(json.dumps(EXAMPLE_DECISION))
    assert from_json.model_dump() == EXAMPLE_DECISION


def test_decision_output_confidence_bounds_and_strict_types():
    # JSON integers 0 and 1 are valid confidence values in Pydantic v2 strict float
    assert DecisionOutput.model_validate({**EXAMPLE_DECISION, "confidence": 0}).confidence == 0.0
    assert DecisionOutput.model_validate({**EXAMPLE_DECISION, "confidence": 1}).confidence == 1.0

    for bad_conf in (-0.01, 1.01, float("nan"), float("inf"), "0.6", True):
        with pytest.raises(ValidationError):
            DecisionOutput.model_validate({**EXAMPLE_DECISION, "confidence": bad_conf})


def test_decision_output_rejects_bad_source_reason_and_extra():
    with pytest.raises(ValidationError):
        DecisionOutput.model_validate({**EXAMPLE_DECISION, "source": "mock"})

    with pytest.raises(ValidationError):
        DecisionOutput.model_validate({**EXAMPLE_DECISION, "reason": "   "})

    with pytest.raises(ValidationError):
        DecisionOutput.model_validate({**EXAMPLE_DECISION, "extra": "nope"})

    with pytest.raises(ValidationError):
        DecisionOutput.model_validate(
            {**EXAMPLE_DECISION, "action": {"action": "EXPLORE", "target": "d1"}}
        )


def test_decision_output_json_schema_is_top_level_object():
    schema = DecisionOutput.model_json_schema()
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"action", "reason", "confidence", "source"}
    assert schema["properties"]["source"]["enum"] == ["rules", "llm", "fallback"]
    assert schema["properties"]["confidence"]["minimum"] == 0.0
    assert schema["properties"]["confidence"]["maximum"] == 1.0


def test_validate_decision_output_helper_formats_errors():
    ok_dec, ok_errors = validate_decision_output(json.dumps(EXAMPLE_DECISION))
    assert isinstance(ok_dec, DecisionOutput)
    assert ok_errors == []

    bad_dec, bad_errors = validate_decision_output(
        '{"action": {"action": "EXPLORE"}, "reason": "", "confidence": 1.5, "source": "gpt"}'
    )
    assert bad_dec is None
    joined = "\n".join(bad_errors)
    assert "reason:" in joined
    assert "confidence:" in joined
    assert "source:" in joined

    wrong_dec, wrong_errors = validate_decision_output(["not", "a", "dict"])  # type: ignore[arg-type]
    assert wrong_dec is None
    assert "expected JSON string or dict" in wrong_errors[0]


# ---------------------------------------------------------------------------
# LLMProposal schema tests
# ---------------------------------------------------------------------------


EXAMPLE_LLM_PROPOSAL = {
    "action": {"action": "INSPECT", "target": "d1"},
    "reason": "The cup is partly hidden. Inspecting costs one step.",
    "confidence": 0.6,
    "unknowns": ["whether a saucer is next to d1"],
}


def test_valid_llm_proposal_round_trip_and_default_unknowns():
    proposal = LLMProposal.model_validate(EXAMPLE_LLM_PROPOSAL)
    assert proposal.model_dump() == EXAMPLE_LLM_PROPOSAL

    from_json = LLMProposal.model_validate_json(json.dumps(EXAMPLE_LLM_PROPOSAL))
    assert from_json.model_dump() == EXAMPLE_LLM_PROPOSAL

    minimal = {
        "action": {"action": "EXPLORE"},
        "reason": "No doorway glimpses yet.",
        "confidence": 0.8,
    }
    assert LLMProposal.model_validate(minimal).unknowns == []


def test_llm_proposal_rejects_source_spoofing_extra_and_bad_bounds():
    # LLM must not supply `source` (decide() assigns source="llm")
    with pytest.raises(ValidationError):
        LLMProposal.model_validate({**EXAMPLE_LLM_PROPOSAL, "source": "rules"})

    with pytest.raises(ValidationError):
        LLMProposal.model_validate({**EXAMPLE_LLM_PROPOSAL, "extra": 1})

    with pytest.raises(ValidationError):
        LLMProposal.model_validate({**EXAMPLE_LLM_PROPOSAL, "reason": "   "})

    for bad_conf in (-0.1, 1.1, "0.5", True, float("nan")):
        with pytest.raises(ValidationError):
            LLMProposal.model_validate({**EXAMPLE_LLM_PROPOSAL, "confidence": bad_conf})


def test_llm_proposal_json_schema_excludes_source():
    schema = LLMProposal.model_json_schema()
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"action", "reason", "confidence"}
    assert "source" not in schema["properties"]


def test_validate_llm_proposal_helper_formats_errors():
    ok_prop, ok_errors = validate_llm_proposal(json.dumps(EXAMPLE_LLM_PROPOSAL))
    assert isinstance(ok_prop, LLMProposal)
    assert ok_errors == []

    bad_prop, bad_errors = validate_llm_proposal(
        '{"action": {"action": "EXPLORE"}, "reason": "", "confidence": 1.2, "source": "rules"}'
    )
    assert bad_prop is None
    joined = "\n".join(bad_errors)
    assert "reason:" in joined
    assert "confidence:" in joined
    assert "source:" in joined

    wrong_prop, wrong_errors = validate_llm_proposal(42)  # type: ignore[arg-type]
    assert wrong_prop is None
    assert "expected JSON string or dict" in wrong_errors[0]
