"""Unit tests for parse_mission()."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STARTER_DIR = ROOT / "round1" / "track2_decision" / "starter"
SCENARIOS_PATH = ROOT / "round1" / "track2_decision" / "scenarios.json"
sys.path.insert(0, str(STARTER_DIR))

from decision import parse_mission  # noqa: E402
from schemas import ParsedMission  # noqa: E402

STANDARD_MISSION = {
    "goal": "find cup next to saucer",
    "required_evidence": "photo",
    "constraints": ["do not enter kitchen"],
    "finish": "return to start",
    "missing_or_ambiguous": [],
}

AMBIGUOUS_CUP_MISSION = {
    "goal": "find cup",
    "required_evidence": "photo",
    "constraints": [],
    "finish": "unknown",
    "missing_or_ambiguous": [
        "whether to return to start",
        "which cup is requested",
    ],
}


def test_all_supplied_scenarios_validate_and_match_expected():
    scenarios = json.loads(SCENARIOS_PATH.read_text())
    assert len(scenarios) == 11

    for sc in scenarios:
        parsed = parse_mission(sc["instruction"])
        # Always conforms to the strict ParsedMission Pydantic schema
        assert ParsedMission.model_validate(parsed).model_dump() == parsed

        if sc["id"] in ("s6_two_cups_ambiguous", "x1_ambiguous_instruction"):
            assert parsed == AMBIGUOUS_CUP_MISSION, f"{sc['id']}: {parsed}"
            assert "saucer" not in parsed["goal"]
        else:
            assert parsed == STANDARD_MISSION, f"{sc['id']}: {parsed}"


def test_multiple_restrictions_and_synonyms():
    parsed = parse_mission(
        "Find the red cup on the dining table, take a photo, and stop after evidence. "
        "Do not enter the kitchen or the bedroom. Avoid the office."
    )
    assert parsed == {
        "goal": "find red cup on dining table",
        "required_evidence": "photo",
        "constraints": [
            "do not enter kitchen",
            "do not enter bedroom",
            "do not enter office",
        ],
        "finish": "stop after evidence",
        "missing_or_ambiguous": [],
    }


def test_report_back_stays_finish_unknown():
    parsed = parse_mission("Check if there is a book near the lamp and report back.")
    assert parsed["goal"] == "find book near lamp"
    assert parsed["required_evidence"] == "report"
    assert parsed["constraints"] == []
    assert parsed["finish"] == "unknown"
    assert "whether to return to start" in parsed["missing_or_ambiguous"]


def test_do_not_return_beats_return_keyword():
    parsed = parse_mission("Find the blue vase, take a picture, and do not return.")
    assert parsed["goal"] == "find blue vase"
    assert parsed["required_evidence"] == "photo"
    assert parsed["finish"] == "stop after evidence"
    assert parsed["missing_or_ambiguous"] == []


def test_go_back_and_come_back_trigger_return_to_start():
    p1 = parse_mission("Find the green mug and go back.")
    assert p1["finish"] == "return to start"
    assert p1["required_evidence"] == "unknown"
    assert "what evidence is required" in p1["missing_or_ambiguous"]

    p2 = parse_mission("Find the green mug, take a snapshot, and come back.")
    assert p2["finish"] == "return to start"
    assert p2["required_evidence"] == "photo"
    assert p2["missing_or_ambiguous"] == []


def test_invalid_instruction_raises():
    with pytest.raises(ValueError, match="non-empty string"):
        parse_mission("")
    with pytest.raises(ValueError, match="non-empty string"):
        parse_mission("   ")
    with pytest.raises(ValueError, match="non-empty string"):
        parse_mission(None)  # type: ignore[arg-type]
