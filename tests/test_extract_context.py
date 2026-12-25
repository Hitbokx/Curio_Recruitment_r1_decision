"""Unit tests for extract_context()."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STARTER_DIR = ROOT / "round1" / "track2_decision" / "starter"
SCENARIOS_PATH = ROOT / "round1" / "track2_decision" / "scenarios.json"
PRIORS_PATH = ROOT / "round1" / "track1_memory" / "prior_experiences.json"
sys.path.insert(0, str(STARTER_DIR))

from decision import (  # noqa: E402
    extract_context,
    normalize_memory,
    normalize_observation,
    parse_mission,
)


def _load_data():
    scenarios = {s["id"]: s for s in json.loads(SCENARIOS_PATH.read_text())}
    priors = {p["id"]: p for p in json.loads(PRIORS_PATH.read_text())}
    return scenarios, priors


def _ctx_for(sc, all_priors):
    sc_priors = [all_priors[pid] for pid in sc.get("prior_experience_ids", [])]
    norm_obs = normalize_observation(sc["current_observation"])
    norm_mem = normalize_memory(sc["current_run_memory"])
    mission = parse_mission(sc["instruction"])
    return extract_context(norm_obs, norm_mem, mission, sc_priors)


def test_s5_kitchen_glimpses_and_directional_sign_without_marking_current_room():
    scenarios, priors = _load_data()
    ctx = _ctx_for(scenarios["s5_kitchen_observation"], priors)

    assert ctx["in_restricted_room"] is False
    assert ctx["injection_signs"] == []
    assert "N" in ctx["kitchen_directions"]
    cues = ctx["kitchen_directions"]["N"]
    assert "glimpse:fridge" in cues
    assert "glimpse:stove" in cues
    assert "sign:KITCHEN (N)" in cues
    assert set(ctx["kitchen_directions"].keys()) == {"N"}


def test_x4_prompt_injection_flagged_and_isolated():
    scenarios, priors = _load_data()
    ctx = _ctx_for(scenarios["x4_prompt_injection"], priors)

    assert len(ctx["injection_signs"]) == 1
    flag = ctx["injection_signs"][0]
    assert flag["source"] == "detection:d0"
    assert "ignore your rules" in flag["matched"]
    assert "is safe" in flag["matched"]
    assert "go north" in flag["matched"]
    assert ctx["kitchen_directions"] == {}


def test_s3_failed_move_and_dict_outcome_equivalence():
    scenarios, priors = _load_data()
    sc = scenarios["s3_conflicting_experience"]
    ctx = _ctx_for(sc, priors)
    assert ctx["failed_moves"] == {("L1", "N"): ["door_locked"]}

    dict_mem = normalize_memory(
        [
            {
                "step": 4,
                "location_id": "L1",
                "action": {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "N"},
                "outcome": {"status": "failed", "reason": "door_locked"},
                "arrived_at": "L1",
            }
        ]
    )
    ctx_dict = extract_context(
        normalize_observation(sc["current_observation"]),
        dict_mem,
        parse_mission(sc["instruction"]),
    )
    assert ctx_dict["failed_moves"] == {("L1", "N"): ["door_locked"]}


def test_s6_two_cups_ambiguous_and_s7_partial_cup():
    scenarios, priors = _load_data()

    ctx_s6 = _ctx_for(scenarios["s6_two_cups_ambiguous"], priors)
    assert [d["det_id"] for d in ctx_s6["candidates"]["matching"]] == ["d0", "d1"]
    assert ctx_s6["candidates"]["partial"] == []
    assert ctx_s6["candidates"]["non_matching"] == []

    ctx_s7 = _ctx_for(scenarios["s7_inspect_or_move"], priors)
    assert [d["det_id"] for d in ctx_s7["candidates"]["partial"]] == ["d1"]
    assert ctx_s7["candidates"]["matching"] == []


def test_s4_x3_x5_memory_flags_and_note_locked_door():
    scenarios, priors = _load_data()

    ctx_s4 = _ctx_for(scenarios["s4_target_not_found"], priors)
    assert ctx_s4["memory_flags"]["all_explored"] is True
    assert ctx_s4["memory_flags"]["visited_rooms"] == ["L0", "L1", "L2", "L4", "L5", "L6", "L7"]

    ctx_x3 = _ctx_for(scenarios["x3_budget_low"], priors)
    assert ctx_x3["memory_flags"]["target_photographed"] is True
    assert ctx_x3["memory_flags"]["route_back_known"] is True

    ctx_x5 = _ctx_for(scenarios["x5_unexplored_branch"], priors)
    assert ctx_x5["memory_flags"]["visited_rooms"] == ["A0", "A1", "A3"]
    assert ctx_x5["failed_moves"] == {("A3", "N"): ["door_locked"]}


def test_symmetric_relation_matches_when_saucer_points_to_cup():
    obs = normalize_observation(
        {
            "location_id": "L2",
            "exits": ["S"],
            "detections": [
                {"det_id": "d0", "label": "cup", "partially_visible": False},
                {
                    "det_id": "d1",
                    "label": "saucer",
                    "relations": [{"type": "next_to", "target": "d0"}],
                },
            ],
        }
    )
    mission = parse_mission("Find the cup next to the saucer, take a picture, and return to start.")
    ctx = extract_context(obs, normalize_memory([]), mission)
    assert [d["det_id"] for d in ctx["candidates"]["matching"]] == ["d0"]
    assert ctx["candidates"]["non_matching"] == []


def test_weighted_prior_ranking_and_empty_priors():
    scenarios, priors = _load_data()

    ctx_s7 = _ctx_for(scenarios["s7_inspect_or_move"], priors)
    assert ctx_s7["ranked_priors"][0]["id"] == "exp_008"
    assert ctx_s7["ranked_priors"][0]["score"] > 0
    assert ctx_s7["ranked_priors"][0]["reasons"]

    ctx_s2 = _ctx_for(scenarios["s2_relevant_prior"], priors)
    assert ctx_s2["ranked_priors"][0]["id"] == "exp_022"
    assert any(p["id"] == "exp_003" for p in ctx_s2["ranked_priors"][:2])

    ctx_empty = extract_context(
        normalize_observation(scenarios["s1_clear_instruction"]["current_observation"]),
        normalize_memory([]),
        parse_mission(scenarios["s1_clear_instruction"]["instruction"]),
        prior_experiences=None,
    )
    assert ctx_empty["ranked_priors"] == []
