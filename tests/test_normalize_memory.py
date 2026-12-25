"""Unit tests for normalize_memory()."""
import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
STARTER_DIR = ROOT / "round1" / "track2_decision" / "starter"
SCENARIOS_PATH = ROOT / "round1" / "track2_decision" / "scenarios.json"
sys.path.insert(0, str(STARTER_DIR))

from decision import normalize_memory  # noqa: E402

EXPECTED_EVENT_KEYS = {
    "step",
    "location_id",
    "action",
    "outcome_status",
    "outcome_reason",
    "arrived_at",
    "pose",
    "observed",
    "note",
}


def test_all_supplied_scenarios_normalize_cleanly_without_mutation():
    scenarios = {s["id"]: s for s in json.loads(SCENARIOS_PATH.read_text())}
    assert len(scenarios) == 11

    for sc_id, sc in scenarios.items():
        raw = sc["current_run_memory"]
        snapshot = copy.deepcopy(raw)
        norm = normalize_memory(raw)

        assert set(norm.keys()) == {"events", "notes", "warnings"}
        assert norm["warnings"] == [], f"{sc_id} produced warnings: {norm['warnings']}"
        assert raw == snapshot

        for ev in norm["events"]:
            assert set(ev.keys()) == EXPECTED_EVENT_KEYS

    # s2: 3 string-outcome events
    n_s2 = normalize_memory(scenarios["s2_relevant_prior"]["current_run_memory"])
    assert len(n_s2["events"]) == 3
    assert n_s2["notes"] == []
    assert [e["outcome_status"] for e in n_s2["events"]] == ["success", "success", "success"]
    assert n_s2["events"][1]["action"] == {
        "action": "MOVE_TO_ADJACENT_LOCATION",
        "direction": "N",
    }

    # s3: 1 failed string-outcome event with top-level reason
    n_s3 = normalize_memory(scenarios["s3_conflicting_experience"]["current_run_memory"])
    assert len(n_s3["events"]) == 1
    assert n_s3["events"][0]["outcome_status"] == "failed"
    assert n_s3["events"][0]["outcome_reason"] == "door_locked"

    # s4, x3, x5: note-only entries
    for sc_id in ("s4_target_not_found", "x3_budget_low", "x5_unexplored_branch"):
        norm = normalize_memory(scenarios[sc_id]["current_run_memory"])
        assert norm["events"] == []
        assert len(norm["notes"]) == 1
        assert isinstance(norm["notes"][0], str) and norm["notes"][0]


def test_interface_contract_dict_outcome_matches_string_outcome():
    string_entry = {
        "step": 4,
        "location_id": "L1",
        "action": {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "n"},
        "outcome": "FAILED",
        "reason": "DOOR_LOCKED",
    }
    dict_entry = {
        "step": 4,
        "location_id": "L1",
        "pose": {"x": 0.0, "y": 4.0, "heading": "N"},
        "observed": [{"label": "plant", "attributes": {}}],
        "action": {"action": "move_to_adjacent_location", "direction": " N "},
        "outcome": {"status": "failed", "reason": "door_locked"},
        "arrived_at": "L1",
    }

    n_str = normalize_memory([string_entry])
    n_dict = normalize_memory([dict_entry])
    assert n_str["warnings"] == []
    assert n_dict["warnings"] == []

    ev_s, ev_d = n_str["events"][0], n_dict["events"][0]
    assert ev_s["outcome_status"] == ev_d["outcome_status"] == "failed"
    assert ev_s["outcome_reason"] == ev_d["outcome_reason"] == "door_locked"
    assert ev_s["action"] == ev_d["action"] == {
        "action": "MOVE_TO_ADJACENT_LOCATION",
        "direction": "N",
    }
    assert ev_d["arrived_at"] == "L1"
    assert ev_d["pose"] == {"x": 0.0, "y": 4.0, "heading": "N"}
    assert ev_d["observed"] == [{"label": "plant", "attributes": {}}]

    # Mutating normalized copies must not mutate caller input
    ev_d["action"]["direction"] = "S"
    ev_d["pose"]["x"] = 999.0
    ev_d["observed"][0]["label"] = "mutated"
    assert dict_entry["action"]["direction"] == " N "
    assert dict_entry["pose"]["x"] == 0.0
    assert dict_entry["observed"][0]["label"] == "plant"


def test_mixed_memory_and_hybrid_event_with_note():
    memory = [
        {
            "step": 1,
            "location_id": "L0",
            "action": {"action": "EXPLORE"},
            "outcome": "success",
            "note": "Saw doorway north.",
        },
        {
            "step": 2,
            "location_id": "L0",
            "action": {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "N"},
            "outcome": {"status": "success"},
            "arrived_at": "L1",
        },
        {"note": "  Visited L0, L1.  "},
    ]
    norm = normalize_memory(memory)
    assert norm["warnings"] == []
    assert len(norm["events"]) == 2
    assert norm["events"][0]["note"] == "Saw doorway north."
    assert norm["events"][1]["arrived_at"] == "L1"
    assert norm["events"][1]["note"] is None
    assert norm["notes"] == ["Visited L0, L1."]


def test_defensive_warnings_and_edge_cases():
    memory = [
        "not a dict",
        {"note": "   "},
        {"unrelated": 123},
        {
            "step": True,  # bool subclasses int — must be rejected
            "location_id": "L1",
            "action": {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": "UP"},
            "outcome": {"status": "failed", "reason": "door_locked"},
            "reason": "no_doorway",
            "pose": "bad_pose",
            "observed": [{"label": "plant"}, "bad_obj"],
        },
        {
            "step": -1,
            "outcome": 42,
            "observed": "not_a_list",
            "action": "EXPLORE",
        },
    ]
    norm = normalize_memory(memory)
    assert norm["notes"] == []
    assert len(norm["events"]) == 2

    ev0 = norm["events"][0]
    assert ev0["step"] is None
    assert ev0["action"] == {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": None}
    assert ev0["outcome_status"] == "failed"
    assert ev0["outcome_reason"] == "door_locked"
    assert ev0["pose"] is None
    assert ev0["observed"] == [{"label": "plant"}]

    ev1 = norm["events"][1]
    assert ev1["step"] is None
    assert ev1["outcome_status"] is None
    assert ev1["outcome_reason"] is None
    assert ev1["observed"] == []
    assert ev1["action"] is None

    joined = "\n".join(norm["warnings"])
    assert "non-dict entry" in joined
    assert "blank note" in joined
    assert "without event keys or note" in joined
    assert "invalid step: True" in joined
    assert "invalid action.direction" in joined
    assert "conflicting reason fields" in joined
    assert "non-dict pose" in joined
    assert "non-dict observed item" in joined
    assert "invalid step: -1" in joined
    assert "invalid outcome: 42" in joined
    assert "non-list observed" in joined
    assert "non-dict action" in joined


def test_top_level_none_and_non_list_validation():
    assert normalize_memory(None) == {"events": [], "notes": [], "warnings": []}
    assert normalize_memory([]) == {"events": [], "notes": [], "warnings": []}

    with pytest.raises(ValueError, match="current_run_memory must be a list or None"):
        normalize_memory("not a list")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="current_run_memory must be a list or None"):
        normalize_memory({"note": "should be inside a list"})  # type: ignore[arg-type]
