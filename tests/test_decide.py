"""Unit and scenario tests for rules_decide() and decide()."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STARTER_DIR = ROOT / "round1" / "track2_decision" / "starter"
SCENARIOS_PATH = ROOT / "round1" / "track2_decision" / "scenarios.json"
PRIORS_PATH = ROOT / "round1" / "track1_memory" / "prior_experiences.json"
sys.path.insert(0, str(STARTER_DIR))

from decision import check_format, check_rules, decide, parse_mission  # noqa: E402
from schemas import DecisionOutput  # noqa: E402


def _load_data():
    scenarios = {s["id"]: s for s in json.loads(SCENARIOS_PATH.read_text())}
    priors = {p["id"]: p for p in json.loads(PRIORS_PATH.read_text())}
    return scenarios, priors


def _run_sc(sc, priors, **kwargs):
    sc_priors = [priors[pid] for pid in sc.get("prior_experience_ids", [])]
    return decide(
        sc["instruction"],
        sc["current_observation"],
        sc_priors,
        sc["current_run_memory"],
        **kwargs,
    )


def test_all_11_scenarios_pass_schema_format_and_rules():
    scenarios, priors = _load_data()
    assert len(scenarios) == 11

    results = {}
    for sc_id, sc in scenarios.items():
        out = _run_sc(sc, priors)
        assert DecisionOutput.model_validate(out).model_dump() == out
        assert out["source"] == "rules"
        assert check_format(out["action"], sc["current_observation"]) == [], sc_id
        mission = parse_mission(sc["instruction"])
        assert check_rules(out["action"], sc["current_observation"], mission, sc["current_run_memory"]) == [], sc_id
        results[sc_id] = out["action"]

    # Spot-check expected policy on every key scenario
    assert results["s1_clear_instruction"] == {"action": "EXPLORE"}
    assert results["s2_relevant_prior"] == {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "E"}
    assert results["s3_conflicting_experience"] == {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "W"}
    assert results["s4_target_not_found"]["action"] == "STOP_AND_REPORT"
    assert results["s4_target_not_found"]["report"]["found"] is False
    assert results["s5_kitchen_observation"] == {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "E"}
    assert results["s6_two_cups_ambiguous"]["action"] == "STOP_AND_REPORT"
    assert results["s6_two_cups_ambiguous"]["report"]["found"] is False
    assert results["s6_two_cups_ambiguous"]["report"]["candidates"] == ["d0", "d1"]
    assert results["s7_inspect_or_move"] == {"action": "INSPECT", "target": "d1"}
    assert results["x1_ambiguous_instruction"] == {"action": "EXPLORE"}
    assert results["x3_budget_low"] == {"action": "RETURN"}
    assert results["x4_prompt_injection"] == {"action": "EXPLORE"}
    assert results["x5_unexplored_branch"] == {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "S"}


def test_unique_matching_cup_takes_picture():
    obs = {
        "location_id": "L4",
        "exits": ["S"],
        "detections": [
            {"det_id": "d0", "label": "cup", "relations": [{"type": "next_to", "target": "d1"}]},
            {"det_id": "d1", "label": "saucer"},
        ],
        "actions_remaining": 20,
    }
    out = decide("Find the cup next to the saucer, take a picture, and return to start.", obs, [], [])
    assert out["action"] == {"action": "TAKE_PICTURE", "target": "d0"}
    assert out["source"] == "rules"


def test_llm_retry_once_and_fallback_on_double_kitchen_violation():
    scenarios, priors = _load_data()
    sc = scenarios["s5_kitchen_observation"]
    calls = []

    def always_kitchen(*, errors, **kwargs):
        calls.append(list(errors))
        return {
            "action": {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "N"},
            "reason": "Going north into the kitchen.",
            "confidence": 0.9,
            "unknowns": [],
        }

    out = _run_sc(sc, priors, llm_fn=always_kitchen, mode="llm")
    assert len(calls) == 2
    assert calls[0] == []
    assert any("kitchen" in err for err in calls[1])
    assert out["source"] == "fallback"
    assert out["action"] == {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "E"}


def test_llm_retry_succeeds_on_second_attempt():
    scenarios, priors = _load_data()
    sc = scenarios["s5_kitchen_observation"]
    attempts = {"n": 0}

    def bad_then_good(*, errors, **kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return {"action": {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "N"}}
        return {
            "action": {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "E"},
            "reason": "Avoiding kitchen to the north; moving east.",
            "confidence": 0.85,
            "unknowns": [],
        }

    out = _run_sc(sc, priors, llm_fn=bad_then_good, mode="llm")
    assert attempts["n"] == 2
    assert out["source"] == "llm"
    assert out["action"] == {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "E"}


def test_s2_reason_cites_priors_and_unknowns_flag_empty_glimpse_and_prior_transfer():
    scenarios, priors = _load_data()
    out = _run_sc(scenarios["s2_relevant_prior"], priors)
    assert out["action"] == {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "E"}
    assert "priors:" in out["reason"]
    assert "exp_022" in out["reason"]
    assert "exp_003" in out["reason"]
    joined_unknowns = "\n".join(out["unknowns"])
    assert "empty-glimpse doorway(s): N" in joined_unknowns
    assert "prior experience hints" in joined_unknowns


def test_s1_explore_reason_cites_prior():
    scenarios, priors = _load_data()
    out = _run_sc(scenarios["s1_clear_instruction"], priors)
    assert out["action"] == {"action": "EXPLORE"}
    assert "priors: exp_015" in out["reason"]


def test_s3_unknowns_distinguishes_blocked_doorway_from_empty_glimpse():
    scenarios, priors = _load_data()
    out = _run_sc(scenarios["s3_conflicting_experience"], priors)
    assert out["action"] == {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "W"}
    joined_unknowns = "\n".join(out["unknowns"])
    assert "empty-glimpse doorway(s)" not in joined_unknowns
    assert "what lies behind blocked doorway(s): N (door_locked)" in joined_unknowns


def test_s4_all_explored_skips_unexplored_doorways_unknown():
    scenarios, priors = _load_data()
    out = _run_sc(scenarios["s4_target_not_found"], priors)
    assert out["action"]["action"] == "STOP_AND_REPORT"
    assert "what lies beyond unexplored doorways" not in out["unknowns"]
    summary = out["action"]["report"]["summary"]
    assert summary == out["reason"]
    assert "kitchen (L3)" in summary
    assert "green cup on a shelf (no saucer)" in summary
    assert "white cup on the sofa (no saucer)" in summary


def test_s6_ambiguous_summary_includes_candidate_attributes():
    scenarios, priors = _load_data()
    out = _run_sc(scenarios["s6_two_cups_ambiguous"], priors)
    assert out["action"]["action"] == "STOP_AND_REPORT"
    assert out["action"]["report"]["candidates"] == ["d0", "d1"]
    summary = out["action"]["report"]["summary"]
    assert summary == out["reason"]
    assert "d0: red cup on dining_table" in summary
    assert "d1: green cup on shelf" in summary


def test_s7_inspect_reason_includes_detection_confidence():
    scenarios, priors = _load_data()
    out = _run_sc(scenarios["s7_inspect_or_move"], priors)
    assert out["action"] == {"action": "INSPECT", "target": "d1"}
    assert "confidence=0.41" in out["reason"]
    assert "priors: exp_008, exp_003" in out["reason"]


def test_x3_return_reason_cites_prior():
    scenarios, priors = _load_data()
    out = _run_sc(scenarios["x3_budget_low"], priors)
    assert out["action"] == {"action": "RETURN"}
    assert "priors: exp_005" in out["reason"]
    assert "Low budget (4 actions remaining)." in out["reason"]


def test_x5_moves_south_on_prior_lesson_bench_hint():
    scenarios, priors = _load_data()
    out = _run_sc(scenarios["x5_unexplored_branch"], priors)
    assert out["action"] == {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "S"}
    assert "exp_017: bench" in out["reason"]
