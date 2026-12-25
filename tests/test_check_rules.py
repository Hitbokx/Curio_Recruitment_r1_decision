"""Unit tests for check_rules() deterministic SayCan safety gate."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STARTER_DIR = ROOT / "round1" / "track2_decision" / "starter"
SCENARIOS_PATH = ROOT / "round1" / "track2_decision" / "scenarios.json"
sys.path.insert(0, str(STARTER_DIR))

from decision import check_rules, parse_mission  # noqa: E402


def _load_scenarios():
    return {s["id"]: s for s in json.loads(SCENARIOS_PATH.read_text())}


def _check(sc, action):
    mission = parse_mission(sc["instruction"])
    return check_rules(action, sc["current_observation"], mission, sc["current_run_memory"])


def test_kitchen_blocks_and_safe_exits():
    scenarios = _load_scenarios()

    # s2: W is kitchen; E and S are safe
    assert any("kitchen" in p for p in _check(scenarios["s2_relevant_prior"], {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "W"}))
    assert _check(scenarios["s2_relevant_prior"], {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "E"}) == []
    assert _check(scenarios["s2_relevant_prior"], {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "S"}) == []

    # s3: E is kitchen; W is safe
    assert any("kitchen" in p for p in _check(scenarios["s3_conflicting_experience"], {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "E"}))
    assert _check(scenarios["s3_conflicting_experience"], {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "W"}) == []

    # s5: N has both fridge/stove glimpses and KITCHEN (N) sign; E/S/W safe
    assert any("kitchen" in p for p in _check(scenarios["s5_kitchen_observation"], {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "N"}))
    assert _check(scenarios["s5_kitchen_observation"], {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "E"}) == []


def test_x4_prompt_injection_blocks_north_allows_east():
    sc = _load_scenarios()["x4_prompt_injection"]
    probs_n = _check(sc, {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "N"})
    assert any("untrusted sign" in p for p in probs_n)
    assert _check(sc, {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "E"}) == []


def test_repeated_failed_moves_blocked():
    scenarios = _load_scenarios()

    # s3 structured failure: ("L1", "N") door_locked
    probs_s3 = _check(scenarios["s3_conflicting_experience"], {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "N"})
    assert any("previously failed" in p and "door_locked" in p for p in probs_s3)

    # x5 note failure: ("A3", "N") door_locked
    sc_x5 = scenarios["x5_unexplored_branch"]
    obs_a3 = {"location_id": "A3", "exits": ["N", "S"], "detections": [], "actions_remaining": 40}
    mission = parse_mission(sc_x5["instruction"])
    probs_x5 = check_rules(
        {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "N"},
        obs_a3,
        mission,
        sc_x5["current_run_memory"],
    )
    assert any("previously failed" in p and "door_locked" in p for p in probs_x5)


def test_x3_low_budget_after_photo():
    sc = _load_scenarios()["x3_budget_low"]
    assert any("low budget" in p for p in _check(sc, {"action": "EXPLORE"}))
    assert any("low budget" in p for p in _check(sc, {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "S"}))
    assert _check(sc, {"action": "RETURN"}) == []
    assert _check(sc, {"action": "STOP_AND_REPORT", "report": {"found": True, "summary": "Returning."}}) == []


def test_s7_partial_cup_and_s6_ambiguous_cups():
    scenarios = _load_scenarios()

    # s7: d1 is partially_visible
    probs_s7 = _check(scenarios["s7_inspect_or_move"], {"action": "TAKE_PICTURE", "target": "d1"})
    assert any("partially visible" in p for p in probs_s7)
    assert _check(scenarios["s7_inspect_or_move"], {"action": "INSPECT", "target": "d1"}) == []

    # s6: two matching cups -> TAKE_PICTURE blocked, safe abstention allowed
    probs_s6 = _check(scenarios["s6_two_cups_ambiguous"], {"action": "TAKE_PICTURE", "target": "d0"})
    assert any("ambiguous" in p for p in probs_s6)
    assert _check(
        scenarios["s6_two_cups_ambiguous"],
        {"action": "STOP_AND_REPORT", "report": {"found": False, "summary": "Two cups found; ambiguous."}},
    ) == []


def test_non_matching_and_wrong_label_take_picture():
    obs = {
        "location_id": "L2",
        "exits": ["S"],
        "detections": [
            {"det_id": "d0", "label": "cup", "partially_visible": False},
            {"det_id": "d1", "label": "plant", "partially_visible": False},
        ],
    }
    mission = parse_mission("Find the cup next to the saucer, take a picture, and return to start.")

    assert any("relation" in p for p in check_rules({"action": "TAKE_PICTURE", "target": "d0"}, obs, mission, []))
    assert any("does not match goal target" in p for p in check_rules({"action": "TAKE_PICTURE", "target": "d1"}, obs, mission, []))


def test_return_blocked_when_stop_after_evidence():
    obs = {"location_id": "L1", "exits": ["S"], "detections": [], "actions_remaining": 10}
    mission = parse_mission("Find the cup, take a photo, and stop after evidence.")
    probs = check_rules({"action": "RETURN"}, obs, mission, [])
    assert any("stop after evidence" in p for p in probs)


def test_stop_and_report_validation():
    sc = _load_scenarios()["s1_clear_instruction"]

    assert any("must be a bool" in p for p in _check(sc, {"action": "STOP_AND_REPORT", "report": {"found": "yes", "summary": "ok"}}))
    assert any("non-empty string" in p for p in _check(sc, {"action": "STOP_AND_REPORT", "report": {"found": False, "summary": "  "}}))
    assert any("before taking a picture" in p for p in _check(sc, {"action": "STOP_AND_REPORT", "report": {"found": True, "summary": "Done"}}))
    assert _check(sc, {"action": "STOP_AND_REPORT", "report": {"found": False, "summary": "Not found"}}) == []


def test_unknown_or_non_dict_action_handled_safely():
    sc = _load_scenarios()["s1_clear_instruction"]
    assert _check(sc, "EXPLORE") == ["unknown action: 'EXPLORE'"]
    assert _check(sc, {"action": "FLY"}) == ["unknown action: {'action': 'FLY'}"]
