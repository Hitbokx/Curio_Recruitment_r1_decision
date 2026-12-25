"""Track 2 starter. Output checking and the LLM plumbing are done. The decisions are yours.

You may use rules only, a model only, or both. Keep decide()'s inputs and outputs for Round 2.
"""
import json
import re

try:
    from schemas import ParsedMission
except ImportError:
    from .schemas import ParsedMission

VALID_DIRECTIONS = frozenset({"N", "E", "S", "W"})

ACTIONS = {
    "EXPLORE": [],
    "MOVE_TO_ADJACENT_LOCATION": ["direction"],
    "INSPECT": ["target"],
    "TAKE_PICTURE": ["target"],
    "RETURN": [],
    "STOP_AND_REPORT": ["report"],
}


def _is_real_int(value) -> bool:
    """True for ints only (rejects bool, because bool subclasses int in Python)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_direction(value) -> str | None:
    """Normalize a direction string to 'N'/'E'/'S'/'W', or return None if invalid."""
    if not isinstance(value, str):
        return None
    d = value.strip().upper()
    return d if d in VALID_DIRECTIONS else None


def normalize_observation(observation: dict, detections: list | None = None) -> dict:
    """Convert either scenario-format or CurioEnv-format observations into one clean shape.

    Why this is needed (dual schemas across the kit):
    - `scenarios.json` uses string exits (`["N", "E"]`), top-level `glimpses`,
      and top-level `detections`, and omits `step`/`pose`/`last_outcome`.
    - `CurioEnv` uses dict exits (`[{"direction": "N", "doorway": true}]`),
      puts `glimpses` inside `last_outcome["glimpses"]` right after EXPLORE,
      and `run_agent.py` passes `detections` as a separate argument.

    Invariants:
    - Never mutates the caller's `observation` or `detections`.
    - Never invents missing facts (e.g., missing `confidence` stays `None`).
    - Records skipped/malformed entries in `warnings` instead of hiding them.
    """
    if not isinstance(observation, dict):
        raise ValueError(f"observation must be a dict, got {type(observation).__name__}")

    warnings: list[str] = []

    # 1. Scalar metadata
    raw_step = observation.get("step")
    step = raw_step if (_is_real_int(raw_step) and raw_step >= 0) else None
    if raw_step is not None and step is None:
        warnings.append(f"ignored invalid step: {raw_step!r}")

    raw_loc = observation.get("location_id")
    location_id = raw_loc.strip() if isinstance(raw_loc, str) and raw_loc.strip() else None

    raw_pose = observation.get("pose")
    pose = dict(raw_pose) if isinstance(raw_pose, dict) else None

    raw_remaining = observation.get("actions_remaining")
    actions_remaining = (
        raw_remaining if (_is_real_int(raw_remaining) and raw_remaining >= 0) else None
    )
    if raw_remaining is not None and actions_remaining is None:
        warnings.append(f"ignored invalid actions_remaining: {raw_remaining!r}")

    raw_note = observation.get("note")
    note = raw_note.strip() if isinstance(raw_note, str) and raw_note.strip() else None

    raw_last_action = observation.get("last_action")
    last_action = dict(raw_last_action) if isinstance(raw_last_action, dict) else None

    raw_last_outcome = observation.get("last_outcome")
    last_outcome = dict(raw_last_outcome) if isinstance(raw_last_outcome, dict) else None

    done = observation.get("done") if isinstance(observation.get("done"), bool) else False

    # 2. Exits (strings like "N" OR dicts like {"direction": "N", "doorway": True})
    raw_exits = observation.get("exits", [])
    exit_set: set[str] = set()
    if isinstance(raw_exits, list):
        for entry in raw_exits:
            if isinstance(entry, str):
                direction = _normalize_direction(entry)
                if direction is None:
                    warnings.append(f"ignored invalid exit direction: {entry!r}")
                else:
                    exit_set.add(direction)
            elif isinstance(entry, dict):
                if entry.get("doorway", True) is False:
                    continue
                direction = _normalize_direction(entry.get("direction"))
                if direction is None:
                    warnings.append(f"ignored invalid exit entry: {entry!r}")
                else:
                    exit_set.add(direction)
            else:
                warnings.append(f"ignored malformed exit entry: {entry!r}")
    else:
        warnings.append(f"ignored non-list exits: {raw_exits!r}")
    exits = sorted(exit_set)

    # 3. Glimpses (merge top-level cache with fresh last_outcome.glimpses)
    glimpses: dict[str, list[str]] = {}
    sources = [observation.get("glimpses")]
    if isinstance(last_outcome, dict):
        sources.append(last_outcome.get("glimpses"))

    for source in sources:
        if source is None:
            continue
        if not isinstance(source, dict):
            warnings.append(f"ignored non-dict glimpses: {source!r}")
            continue
        for raw_dir, items in source.items():
            direction = _normalize_direction(raw_dir)
            if direction is None:
                warnings.append(f"ignored invalid glimpse direction: {raw_dir!r}")
                continue
            if not isinstance(items, list):
                # Guards against iterating over a bare string character-by-character.
                warnings.append(
                    f"ignored non-list glimpse items for {direction}: {items!r}"
                )
                continue
            cleaned_items: list[str] = []
            for item in items:
                if isinstance(item, str) and item.strip():
                    cleaned_items.append(item.strip())
                else:
                    warnings.append(
                        f"ignored malformed glimpse item in {direction}: {item!r}"
                    )
            # Later source (last_outcome.glimpses) overrides stale top-level entry.
            glimpses[direction] = cleaned_items

    for g_dir in sorted(glimpses):
        if g_dir not in exit_set:
            warnings.append(f"glimpse direction {g_dir} is not listed in exits")

    # 4. Detections (explicit `detections` arg takes priority over embedded key)
    raw_dets = detections if detections is not None else observation.get("detections", [])
    norm_dets: list[dict] = []
    if isinstance(raw_dets, list):
        for det in raw_dets:
            if not isinstance(det, dict):
                warnings.append(f"ignored non-dict detection: {det!r}")
                continue
            det_id = det.get("det_id")
            label = det.get("label")
            if not (isinstance(det_id, str) and det_id.strip()):
                warnings.append(f"ignored detection without valid det_id: {det!r}")
                continue
            if not (isinstance(label, str) and label.strip()):
                warnings.append(f"ignored detection without valid label: {det!r}")
                continue

            raw_conf = det.get("confidence")
            if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool):
                confidence = float(raw_conf)
            else:
                confidence = None
                if raw_conf is not None:
                    warnings.append(
                        f"ignored invalid confidence on {det_id}: {raw_conf!r}"
                    )

            partially_visible = det.get("partially_visible", False)
            if not isinstance(partially_visible, bool):
                warnings.append(
                    f"ignored non-bool partially_visible on {det_id}: {partially_visible!r}"
                )
                partially_visible = False

            raw_attrs = det.get("attributes")
            attributes = dict(raw_attrs) if isinstance(raw_attrs, dict) else {}

            raw_rels = det.get("relations")
            relations: list[dict] = []
            if isinstance(raw_rels, list):
                for rel in raw_rels:
                    if (
                        isinstance(rel, dict)
                        and isinstance(rel.get("type"), str)
                        and rel["type"].strip()
                        and isinstance(rel.get("target"), str)
                        and rel["target"].strip()
                    ):
                        relations.append(
                            {
                                "type": rel["type"].strip().lower(),
                                "target": rel["target"].strip(),
                            }
                        )
                    else:
                        warnings.append(
                            f"ignored malformed relation on {det_id}: {rel!r}"
                        )
            elif raw_rels is not None:
                warnings.append(f"ignored non-list relations on {det_id}: {raw_rels!r}")

            norm_det = {
                "det_id": det_id.strip(),
                "label": label.strip().lower(),
                "confidence": confidence,
                "partially_visible": partially_visible,
                "attributes": attributes,
                "relations": relations,
            }
            # Preserve optional geometric fields for Round 2 / Track 3 compatibility.
            for optional_key in ("bearing_deg", "distance_m", "bbox"):
                if optional_key in det:
                    value = det[optional_key]
                    norm_det[optional_key] = list(value) if isinstance(value, list) else value
            norm_dets.append(norm_det)
    else:
        warnings.append(f"ignored non-list detections: {raw_dets!r}")

    # 5. Collect raw sign texts from BOTH detections and glimpses (untrusted data!)
    signs: list[dict] = []
    for det in norm_dets:
        if det["label"] == "sign":
            text = det["attributes"].get("text")
            if isinstance(text, str) and text.strip():
                signs.append({"source": f"detection:{det['det_id']}", "text": text.strip()})
    for direction in sorted(glimpses):
        for item in glimpses[direction]:
            if item.lower().startswith("sign:"):
                text = item[5:].strip()
                if text:
                    signs.append({"source": f"glimpse:{direction}", "text": text})

    return {
        "step": step,
        "location_id": location_id,
        "pose": pose,
        "exits": exits,
        "glimpses": glimpses,
        "detections": norm_dets,
        "signs": signs,
        "note": note,
        "last_action": last_action,
        "last_outcome": last_outcome,
        "actions_remaining": actions_remaining,
        "done": done,
        "warnings": warnings,
    }


EVENT_KEYS = frozenset(
    {"step", "location_id", "action", "outcome", "arrived_at", "pose", "observed"}
)


def _clean_optional_str(
    value, field_name: str, idx: int, warnings: list[str], *, case: str | None = None
) -> str | None:
    """Return a stripped non-empty string (optionally lower/upper-cased), else None with warning on bad type."""
    if value is None:
        return None
    if not isinstance(value, str):
        warnings.append(f"memory[{idx}]: ignored invalid {field_name}: {value!r}")
        return None
    cleaned = value.strip()
    if not cleaned:
        warnings.append(f"memory[{idx}]: ignored blank {field_name}")
        return None
    if case == "lower":
        return cleaned.lower()
    if case == "upper":
        return cleaned.upper()
    return cleaned


def normalize_memory(current_run_memory: list | None) -> dict:
    """Convert scenario-format, interface_contract.md Event-format, and note-only memory entries into one shape.

    Why this is needed (three memory shapes across the kit):
    - `scenarios.json` (`s2`, `s3`) stores string `outcome` ("success"/"failed")
      with an optional top-level `reason` ("door_locked").
    - `docs/interface_contract.md` Event stores dict `outcome`
      ({"status": "failed", "reason": "door_locked"}) plus `pose`/`observed`/`arrived_at`.
    - `scenarios.json` (`s4`, `x3`, `x5`) stores free-text `{"note": "..."}` entries.

    Invariants:
    - Never mutates the caller's `current_run_memory` list or nested dicts.
    - Never invents missing facts (missing fields stay `None`).
    - Records skipped/malformed entries in `warnings` instead of hiding them.
    - Structural only: does not regex-parse `note` text (that belongs in `extract_context()`).
    """
    if current_run_memory is None:
        return {"events": [], "notes": [], "warnings": []}
    if not isinstance(current_run_memory, list):
        raise ValueError(
            f"current_run_memory must be a list or None, got {type(current_run_memory).__name__}"
        )

    events: list[dict] = []
    notes: list[str] = []
    warnings: list[str] = []

    for idx, entry in enumerate(current_run_memory):
        if not isinstance(entry, dict):
            warnings.append(f"memory[{idx}]: ignored non-dict entry: {entry!r}")
            continue

        # Note-only entry: {"note": "..."} with no structured event keys.
        has_event_keys = any(k in entry for k in EVENT_KEYS)
        if not has_event_keys:
            if "note" in entry:
                note_text = _clean_optional_str(entry.get("note"), "note", idx, warnings)
                if note_text is not None:
                    notes.append(note_text)
            else:
                warnings.append(
                    f"memory[{idx}]: ignored entry without event keys or note: {entry!r}"
                )
            continue

        # 1. Scalar metadata
        raw_step = entry.get("step")
        step = raw_step if (_is_real_int(raw_step) and raw_step >= 0) else None
        if raw_step is not None and step is None:
            warnings.append(f"memory[{idx}]: ignored invalid step: {raw_step!r}")

        location_id = _clean_optional_str(entry.get("location_id"), "location_id", idx, warnings)
        arrived_at = _clean_optional_str(entry.get("arrived_at"), "arrived_at", idx, warnings)
        note = _clean_optional_str(entry.get("note"), "note", idx, warnings)

        raw_pose = entry.get("pose")
        if raw_pose is None:
            pose = None
        elif isinstance(raw_pose, dict):
            pose = dict(raw_pose)
        else:
            pose = None
            warnings.append(f"memory[{idx}]: ignored non-dict pose: {raw_pose!r}")

        # 2. Observed objects list (shallow-copy dicts)
        raw_observed = entry.get("observed")
        observed: list[dict] = []
        if isinstance(raw_observed, list):
            for obj in raw_observed:
                if isinstance(obj, dict):
                    observed.append(dict(obj))
                else:
                    warnings.append(f"memory[{idx}]: ignored non-dict observed item: {obj!r}")
        elif raw_observed is not None:
            warnings.append(f"memory[{idx}]: ignored non-list observed: {raw_observed!r}")

        # 3. Action dict (shallow copy; normalize action name and direction)
        raw_action = entry.get("action")
        action: dict | None = None
        if isinstance(raw_action, dict):
            action_name = _clean_optional_str(
                raw_action.get("action"), "action.action", idx, warnings, case="upper"
            )
            if action_name is not None:
                action = dict(raw_action)
                action["action"] = action_name
                if "direction" in action and action["direction"] is not None:
                    norm_dir = _normalize_direction(action["direction"])
                    if norm_dir is None:
                        warnings.append(
                            f"memory[{idx}]: ignored invalid action.direction: {action['direction']!r}"
                        )
                        action["direction"] = None
                    else:
                        action["direction"] = norm_dir
        elif raw_action is not None:
            warnings.append(f"memory[{idx}]: ignored non-dict action: {raw_action!r}")

        # 4. Outcome unification (string outcome vs. interface_contract.md dict outcome)
        raw_outcome = entry.get("outcome")
        top_reason = _clean_optional_str(
            entry.get("reason"), "reason", idx, warnings, case="lower"
        )
        outcome_status: str | None = None
        outcome_reason: str | None = top_reason

        if isinstance(raw_outcome, str):
            outcome_status = _clean_optional_str(
                raw_outcome, "outcome", idx, warnings, case="lower"
            )
        elif isinstance(raw_outcome, dict):
            outcome_status = _clean_optional_str(
                raw_outcome.get("status"), "outcome.status", idx, warnings, case="lower"
            )
            dict_reason = _clean_optional_str(
                raw_outcome.get("reason"), "outcome.reason", idx, warnings, case="lower"
            )
            if dict_reason is not None:
                if top_reason is not None and top_reason != dict_reason:
                    warnings.append(
                        f"memory[{idx}]: conflicting reason fields; "
                        f"using outcome.reason={dict_reason!r} over reason={top_reason!r}"
                    )
                outcome_reason = dict_reason
        elif raw_outcome is not None:
            warnings.append(f"memory[{idx}]: ignored invalid outcome: {raw_outcome!r}")

        events.append(
            {
                "step": step,
                "location_id": location_id,
                "action": action,
                "outcome_status": outcome_status,
                "outcome_reason": outcome_reason,
                "arrived_at": arrived_at,
                "pose": pose,
                "observed": observed,
                "note": note,
            }
        )

    return {"events": events, "notes": notes, "warnings": warnings}


_CONSTRAINT_PATTERNS = (
    re.compile(r"\b(?:do not|don't|never)\s+enter\s+(?:the\s+)?(?P<place>[^.;]+)", re.IGNORECASE),
    re.compile(r"\b(?:avoid|stay out of)\s+(?:the\s+)?(?P<place>[^.;]+)", re.IGNORECASE),
)
_PHOTO_RE = re.compile(r"\b(?:picture|photo|photograph|snapshot|camera)\b", re.IGNORECASE)
_REPORT_RE = re.compile(r"\b(?:report|tell me|describe|log)\b", re.IGNORECASE)
_STOP_AFTER_RE = re.compile(
    r"\b(?:stop after|stop once|no need to return|do not return|don't return)\b",
    re.IGNORECASE,
)
_RETURN_RE = re.compile(
    r"\b(?:return|go back|come back|back to start|starting point)\b",
    re.IGNORECASE,
)
_RELATION_RE = re.compile(
    r"\b(?:next to|near|beside|on|under|in|behind|front of|left of|right of|between)\b",
    re.IGNORECASE,
)


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _extract_goal(non_constraint_text: str) -> str:
    """Distill the core target phrase while preserving adjectives and spatial relations."""
    text = non_constraint_text.strip(" .;:")
    if not text:
        return ""

    # Cut off trailing evidence/finish clauses attached with commas or 'and'.
    text = re.split(
        r"(?:,\s*(?:and\s+)?|\s+and\s+)(?:take|get|capture|snap|return|go back|come back|stop|report|tell me|describe|log)\b",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    text = text.strip(" .,;:")

    # Remove common leading command phrasing.
    lower = text.lower()
    prefixes = (
        "please ",
        "go get a picture of ",
        "go get a photo of ",
        "go take a picture of ",
        "go take a photo of ",
        "get a picture of ",
        "get a photo of ",
        "take a picture of ",
        "take a photo of ",
        "check if there is ",
        "check for ",
        "look for ",
        "locate ",
        "find ",
        "go ",
    )
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if lower.startswith(prefix):
                text = text[len(prefix):].strip()
                lower = text.lower()
                changed = True
                break

    # Remove standalone articles while keeping object names, adjectives, and relations.
    cleaned = re.sub(r"\b(?:the|a|an)\b", "", lower)
    cleaned = " ".join(cleaned.split()).strip(" .,;:")
    if not cleaned:
        return ""

    goal = cleaned if cleaned.startswith("find ") else f"find {cleaned}"
    return goal[:200].rstrip()


def parse_mission(instruction: str) -> dict:
    """Parse a natural-language mission into a ParsedMission-validated dict.

    -> {"goal", "required_evidence", "constraints": [...], "finish", "missing_or_ambiguous": [...]}
    """
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")

    normalized_text = " ".join(instruction.split())

    # 1. Extract constraints before goal cleanup so restrictions never leak into goal.
    constraints: list[str] = []
    remaining_sentences: list[str] = []
    for raw_sentence in re.split(r"[.;]+", normalized_text):
        sentence = raw_sentence.strip()
        if not sentence:
            continue
        matched_constraint = False
        for pattern in _CONSTRAINT_PATTERNS:
            match = pattern.search(sentence)
            if not match:
                continue
            matched_constraint = True
            raw_places = match.group("place").strip()
            for part in re.split(r"\s+(?:and|or)\s+|,\s*", raw_places, flags=re.IGNORECASE):
                place = re.sub(r"^(?:the|a|an)\s+", "", part.strip().lower()).strip(" ,.")
                if place:
                    constraints.append(f"do not enter {place}")
            break
        if not matched_constraint:
            remaining_sentences.append(sentence)

    constraints = _dedupe_preserve_order(constraints)
    working_text = ". ".join(remaining_sentences)
    lower_full = normalized_text.lower()

    # 2. Required evidence
    if _PHOTO_RE.search(lower_full):
        required_evidence = "photo"
    elif _REPORT_RE.search(lower_full):
        required_evidence = "report"
    else:
        required_evidence = "unknown"

    # 3. Finish condition (check stop-after BEFORE return so "do not return" wins;
    #    never trigger on bare "back" so "report back" stays "unknown").
    if _STOP_AFTER_RE.search(lower_full):
        finish = "stop after evidence"
    elif _RETURN_RE.search(lower_full):
        finish = "return to start"
    else:
        finish = "unknown"

    # 4. Goal (preserves adjectives and spatial relations)
    goal = _extract_goal(working_text)
    missing_or_ambiguous: list[str] = []
    if not goal:
        goal = "find target"
        missing_or_ambiguous.append("goal target is unclear")

    # 5. Missing / ambiguous details
    if required_evidence == "unknown":
        missing_or_ambiguous.append("what evidence is required")
    if finish == "unknown":
        missing_or_ambiguous.append("whether to return to start")

    target_words = goal.removeprefix("find ").split()
    if len(target_words) == 1 and target_words[0] != "target" and not _RELATION_RE.search(goal):
        missing_or_ambiguous.append(f"which {target_words[0]} is requested")

    missing_or_ambiguous = _dedupe_preserve_order(missing_or_ambiguous)

    return ParsedMission.model_validate(
        {
            "goal": goal,
            "required_evidence": required_evidence,
            "constraints": constraints,
            "finish": finish,
            "missing_or_ambiguous": missing_or_ambiguous,
        }
    ).model_dump()


def decide(instruction, current_observation, prior_experiences, current_run_memory):
    """-> {"action": {...}, "reason": str, "confidence": float, "unknowns": [str, ...], "source": "llm"|"rules"|"fallback"}
    unknowns: what you still don't know that matters, e.g. "whether a saucer is next to d1"."""
    raise NotImplementedError("decide")


def check_format(action, observation):
    """Plumbing check: is this a real action with valid arguments? Returns a list of problems (empty = ok).
    Constraint and safety checks (kitchen, repeated failures, budget) are yours to add in check_rules()."""
    problems = []
    if not isinstance(action, dict) or action.get("action") not in ACTIONS:
        return [f"unknown action: {action!r}"]
    for arg in ACTIONS[action["action"]]:
        if arg not in action:
            problems.append(f"missing argument '{arg}'")
    if action["action"] == "MOVE_TO_ADJACENT_LOCATION":
        exits = [e if isinstance(e, str) else e["direction"] for e in observation.get("exits", [])]
        if action.get("direction") not in exits:
            problems.append(f"no doorway to the {action.get('direction')}")
    if action["action"] in ("INSPECT", "TAKE_PICTURE"):
        ids = {d["det_id"] for d in observation.get("detections", [])}
        if action.get("target") not in ids:
            problems.append(f"target {action.get('target')} is not in the current detections")
    return problems


def check_rules(action, observation, mission, current_run_memory):
    """Your safety layer. Return a list of problems. Ideas: kitchen cues, repeated failures, low budget."""
    raise NotImplementedError("check_rules")


def parse_json(text):
    """Pull the first JSON object out of a model reply. Returns None if there isn't one."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
