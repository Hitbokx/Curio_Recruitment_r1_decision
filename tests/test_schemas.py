"""Unit tests for Track 2 Pydantic v2 schemas (ParsedMission)."""
import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

STARTER_DIR = Path(__file__).resolve().parent.parent / "round1" / "track2_decision" / "starter"
sys.path.insert(0, str(STARTER_DIR))

from schemas import ParsedMission, validate_parsed_mission  # noqa: E402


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
