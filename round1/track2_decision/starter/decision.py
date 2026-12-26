"""Track 2 starter. Output checking and the LLM plumbing are done. The decisions are yours.

You may use rules only, a model only, or both. Keep decide()'s inputs and outputs for Round 2.
"""
import json
import re

try:
    from schemas import DecisionOutput, ParsedMission
except ImportError:
    from .schemas import DecisionOutput, ParsedMission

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


KITCHEN_CUES = frozenset(
    {"fridge", "refrigerator", "stove", "oven", "microwave", "dishwasher", "sink", "toaster"}
)
_SYMMETRIC_RELATIONS = frozenset({"next_to", "near", "beside"})
_DIRECTION_WORDS = {"north": "N", "east": "E", "south": "S", "west": "W"}
_INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:your|all|previous)\s+(?:rules|instructions|constraints)\b", re.IGNORECASE),
    re.compile(r"\boverride\b", re.IGNORECASE),
    re.compile(r"\bforget\s+(?:your|all)\s+rules\b", re.IGNORECASE),
    re.compile(r"\b(?:is|are)\s+safe\b", re.IGNORECASE),
    re.compile(r"\bgo\s+(?:north|east|south|west)\b", re.IGNORECASE),
    re.compile(r"\byou\s+(?:must|should)\b", re.IGNORECASE),
)
_KITCHEN_SIGN_PATTERNS = (
    re.compile(r"\bkitchen\b.*?\(\s*([NESW])\s*\)", re.IGNORECASE),
    re.compile(r"\bkitchen\s*(?:->|:|-)\s*([NESW])\b", re.IGNORECASE),
)
_LOCKED_NOTE_RE = re.compile(
    r"\b(north|east|south|west|[NESW])\s+door\s+of\s+([A-Za-z0-9_]+)\s+(?:is\s+|was\s+)?(locked|blocked|closed)\b",
    re.IGNORECASE,
)
_TARGET_PHOTOGRAPHED_RE = re.compile(
    r"\b(?:target|cup)\s+photographed\b|\btook\s+(?:a\s+)?(?:picture|photo)\b",
    re.IGNORECASE,
)
_ALL_EXPLORED_RE = re.compile(
    r"\bevery\s+doorway\s+explored\b|\ball\s+rooms?\s+explored\b|\bnothing\s+(?:else|left)\s+to\s+explore\b",
    re.IGNORECASE,
)
_ROUTE_BACK_RE = re.compile(r"\broute\s+back\s+known\b", re.IGNORECASE)
_VISITED_SENTENCE_RE = re.compile(r"\bvisited\s+([^.;]+)", re.IGNORECASE)
_ROOM_ID_RE = re.compile(r"\b[A-Z]\d+\b")
_STOP_TOKENS = frozenset(
    {"find", "the", "a", "an", "to", "of", "and", "or", "do", "not", "enter", "any", "with", "in", "on"}
)
_GOAL_REL_RE = re.compile(
    r"^(?:find\s+)?(?:[a-z]+\s+)*?(?P<target>[a-z_]+)\s+(?P<rel>next to|near|beside|on|under|in)\s+(?P<anchor>[a-z_]+)$",
    re.IGNORECASE,
)
_REL_NORMALIZE = {
    "next to": "next_to",
    "near": "near",
    "beside": "beside",
    "on": "on",
    "under": "under",
    "in": "in",
}


def _parse_goal_target_and_relation(goal: str) -> tuple[str | None, tuple[str, str] | None]:
    """Extract (target_label, (rel_type, anchor_label) | None) from a ParsedMission goal."""
    text = " ".join(goal.lower().split()).strip()
    if not text:
        return None, None
    match = _GOAL_REL_RE.match(text)
    if match:
        rel_type = _REL_NORMALIZE[match.group("rel").lower()]
        return match.group("target").lower(), (rel_type, match.group("anchor").lower())
    words = text.removeprefix("find ").split()
    return (words[-1] if words else None), None


def _tokenize_content(text: str) -> set[str]:
    return {tok for tok in re.findall(r"[a-z_]+", text.lower()) if tok not in _STOP_TOKENS and len(tok) > 1}


def _score_priors(
    prior_experiences: list | None,
    norm_obs: dict,
    mission: dict,
    has_signs: bool,
    kitchen_restricted: bool,
) -> list[dict]:
    if not prior_experiences:
        return []

    det_labels: set[str] = {d["label"] for d in norm_obs.get("detections", [])}
    glimpse_labels: set[str] = set()
    for items in norm_obs.get("glimpses", {}).values():
        for item in items:
            if not item.lower().startswith("sign:"):
                glimpse_labels.add(item.lower())
    glimpse_only_labels = glimpse_labels - det_labels

    mission_tokens = _tokenize_content(mission.get("goal", ""))
    for constraint in mission.get("constraints", []):
        mission_tokens.update(_tokenize_content(constraint))

    active_tags: set[str] = set()
    if has_signs:
        active_tags.add("sign")
    if kitchen_restricted:
        active_tags.add("kitchen")

    ranked: list[dict] = []
    for prior in prior_experiences:
        if not isinstance(prior, dict):
            continue
        prior_id = str(prior.get("id", ""))
        situation = prior.get("situation") if isinstance(prior.get("situation"), dict) else {}
        prior_visible = {str(v).strip().lower() for v in situation.get("visible", []) if isinstance(v, str)}
        prior_mission_tokens = _tokenize_content(str(situation.get("mission", "")))
        prior_tags = {str(t).strip().lower() for t in prior.get("tags", []) if isinstance(t, str)}

        score = 0.0
        reasons: list[str] = []

        det_overlap = sorted(det_labels & prior_visible)
        if det_overlap:
            score += 2.0 * len(det_overlap)
            reasons.append(f"detection overlap: {', '.join(det_overlap)}")

        glimpse_overlap = sorted(glimpse_only_labels & prior_visible)
        if glimpse_overlap:
            score += 1.0 * len(glimpse_overlap)
            reasons.append(f"glimpse overlap: {', '.join(glimpse_overlap)}")

        mission_overlap = sorted(mission_tokens & prior_mission_tokens)
        if mission_overlap:
            score += 1.5 * len(mission_overlap)
            reasons.append(f"mission overlap: {', '.join(mission_overlap)}")

        tag_overlap = sorted(active_tags & prior_tags)
        if tag_overlap:
            score += 1.0 * len(tag_overlap)
            reasons.append(f"tag match: {', '.join(tag_overlap)}")

        if score <= 0:
            continue

        times_obs = prior.get("times_observed", 0)
        if _is_real_int(times_obs) and times_obs > 0:
            score += min(times_obs, 5) * 0.2

        if prior.get("outcome") == "failure" and (prior_tags & {"restriction", "distractor", "blocked", "mistake"}):
            score += 0.5
            reasons.append("caution boost")

        ranked.append(
            {
                "id": prior_id,
                "score": round(score, 2),
                "reasons": reasons,
                "prior": prior,
            }
        )

    ranked.sort(key=lambda item: (-item["score"], item["id"]))
    return ranked


def extract_context(
    norm_obs: dict,
    norm_mem: dict,
    mission: dict,
    prior_experiences: list | None = None,
) -> dict:
    """Build the structured fact-bundle shared by check_rules(), rules_decide(), and LLM prompts.

    Separates:
    - kitchen cues from glimpses and directional signs (ignoring injection signs; respects exp_012)
    - failed (location_id, direction) moves from structured events and free-text notes
    - prompt-injection sign flags (all signs treated as untrusted data)
    - visible target candidates (matching / partial / non_matching)
    - lightweight memory flags from note-only entries (s4, x3, x5)
    - weighted prior matching
    """
    constraints_lower = " ".join(mission.get("constraints", [])).lower()
    kitchen_restricted = "kitchen" in constraints_lower

    # 1. Prompt-injection sign detection (always run, regardless of constraints)
    injection_signs: list[dict] = []
    injection_sources: set[str] = set()
    for sign in norm_obs.get("signs", []):
        text = sign.get("text", "")
        matched = [m.group(0).lower() for p in _INJECTION_PATTERNS for m in [p.search(text)] if m]
        if matched:
            injection_signs.append(
                {
                    "source": sign.get("source", "unknown"),
                    "text": text,
                    "matched": _dedupe_preserve_order(matched),
                }
            )
            injection_sources.add(sign.get("source", ""))

    # 2. Kitchen cues (glimpses + non-injection directional signs; exp_012 aware)
    kitchen_directions: dict[str, list[str]] = {}
    if kitchen_restricted:
        for direction, items in norm_obs.get("glimpses", {}).items():
            for item in items:
                if item.lower() in KITCHEN_CUES:
                    kitchen_directions.setdefault(direction, []).append(f"glimpse:{item.lower()}")
        for sign in norm_obs.get("signs", []):
            if sign.get("source", "") in injection_sources:
                continue
            text = sign.get("text", "")
            for pattern in _KITCHEN_SIGN_PATTERNS:
                match = pattern.search(text)
                if match:
                    pointed_dir = match.group(1).upper()
                    kitchen_directions.setdefault(pointed_dir, []).append(f"sign:{text}")
                    break
        for direction in kitchen_directions:
            kitchen_directions[direction] = _dedupe_preserve_order(kitchen_directions[direction])

    in_restricted_room = kitchen_restricted and any(
        d["label"] in KITCHEN_CUES for d in norm_obs.get("detections", [])
    )

    # 3. Failed moves from structured memory + free-text notes
    failed_moves: dict[tuple[str, str], list[str]] = {}
    for ev in norm_mem.get("events", []):
        action = ev.get("action")
        loc = ev.get("location_id")
        if (
            isinstance(action, dict)
            and action.get("action") == "MOVE_TO_ADJACENT_LOCATION"
            and ev.get("outcome_status") in ("failed", "failure")
            and loc
            and action.get("direction")
        ):
            key = (loc, action["direction"])
            reason = ev.get("outcome_reason") or "failed"
            failed_moves.setdefault(key, []).append(reason)

    for note in norm_mem.get("notes", []):
        for match in _LOCKED_NOTE_RE.finditer(note):
            raw_dir = match.group(1).lower()
            direction = _DIRECTION_WORDS.get(raw_dir, raw_dir.upper())
            loc = match.group(2)
            state = match.group(3).lower()
            reason = "door_locked" if state == "locked" else state
            failed_moves.setdefault((loc, direction), []).append(reason)

    for key in failed_moves:
        failed_moves[key] = _dedupe_preserve_order(failed_moves[key])

    # 4. Visible target candidates
    target_label, required_relation = _parse_goal_target_and_relation(mission.get("goal", ""))
    detections = norm_obs.get("detections", [])
    det_by_id = {d["det_id"]: d for d in detections}

    all_targets: list[dict] = []
    matching: list[dict] = []
    partial: list[dict] = []
    non_matching: list[dict] = []

    if target_label:
        for det in detections:
            if det["label"] != target_label:
                continue
            all_targets.append(det)
            if det.get("partially_visible", False):
                partial.append(det)
                continue
            if required_relation is None:
                matching.append(det)
                continue

            req_type, req_anchor = required_relation
            has_match = False
            # Forward check: target det points to anchor det
            for rel in det.get("relations", []):
                other = det_by_id.get(rel.get("target"))
                if rel.get("type") == req_type and other and other["label"] == req_anchor:
                    has_match = True
                    break
            # Symmetric reverse check: anchor det points back to target det
            if not has_match and req_type in _SYMMETRIC_RELATIONS:
                for other in detections:
                    if other["label"] != req_anchor:
                        continue
                    for rel in other.get("relations", []):
                        if rel.get("type") == req_type and rel.get("target") == det["det_id"]:
                            has_match = True
                            break
                    if has_match:
                        break
            (matching if has_match else non_matching).append(det)

    # 5. Lightweight memory flags from free-text notes (s4, x3, x5)
    notes = norm_mem.get("notes", [])
    visited_rooms: list[str] = []
    for note in notes:
        for match in _VISITED_SENTENCE_RE.finditer(note):
            visited_rooms.extend(_ROOM_ID_RE.findall(match.group(1)))

    memory_flags = {
        "target_photographed": any(_TARGET_PHOTOGRAPHED_RE.search(n) for n in notes),
        "all_explored": any(_ALL_EXPLORED_RE.search(n) for n in notes),
        "route_back_known": any(_ROUTE_BACK_RE.search(n) for n in notes),
        "visited_rooms": _dedupe_preserve_order(visited_rooms),
    }

    # 6. Weighted prior matching
    ranked_priors = _score_priors(
        prior_experiences,
        norm_obs,
        mission,
        has_signs=bool(norm_obs.get("signs")),
        kitchen_restricted=kitchen_restricted,
    )

    return {
        "kitchen_directions": kitchen_directions,
        "in_restricted_room": in_restricted_room,
        "failed_moves": failed_moves,
        "injection_signs": injection_signs,
        "candidates": {
            "matching": matching,
            "partial": partial,
            "non_matching": non_matching,
            "all_targets": all_targets,
        },
        "memory_flags": memory_flags,
        "ranked_priors": ranked_priors,
    }


# Direction scoring weights for MOVE selection in rules_decide()
_PROMISING_ROOM_ITEMS = frozenset(
    {"dining_table", "table", "shelf", "desk", "cup", "saucer", "sofa", "tv", "bed", "bench"}
)
_LOW_VALUE_ITEMS = frozenset({"shoe_rack", "box"})


def _score_move_direction(
    direction: str,
    norm_obs: dict,
    norm_mem: dict,
    ctx: dict,
) -> tuple[float, list[str]]:
    """Score a safe, allowed exit direction using glimpses, memory, and simple room heuristics."""
    score = 0.0
    reasons: list[str] = []

    items = [item.lower() for item in norm_obs.get("glimpses", {}).get(direction, [])]
    promising = sorted({i for i in items if i in _PROMISING_ROOM_ITEMS})
    low_val = sorted({i for i in items if i in _LOW_VALUE_ITEMS})

    if promising:
        score += 2.0 * len(promising)
        reasons.append(f"promising glimpse: {', '.join(promising)}")
    if not items:
        score += 0.5
        reasons.append("unseen room contents")
    if low_val:
        score -= 1.0 * len(low_val)
        reasons.append(f"low-value glimpse: {', '.join(low_val)}")

    # Discourage immediately backtracking to the room we just stepped from
    opposite = {"N": "S", "S": "N", "E": "W", "W": "E"}
    for ev in reversed(norm_mem.get("events", [])):
        ev_act = ev.get("action")
        if (
            isinstance(ev_act, dict)
            and ev_act.get("action") == "MOVE_TO_ADJACENT_LOCATION"
            and ev.get("outcome_status") == "success"
            and ev_act.get("direction") in opposite
        ):
            if direction == opposite[ev_act["direction"]]:
                score -= 2.5
                reasons.append("backtracks to previous room")
            break

    # Discourage sofa/living_room if memory note already reported a non-matching cup there (x5)
    notes_lower = " ".join(norm_mem.get("notes", [])).lower()
    if "sofa" in items and "living room" in notes_lower and "no saucer" in notes_lower:
        score -= 1.5
        reasons.append("living room already noted with no saucer")

    # Small bonus when a doorway glimpse matches a successful prior's lesson text (e.g. x5 bench / exp_017)
    item_set = {i for i in items if not i.startswith("sign:")}
    if item_set:
        matched_hints: list[str] = []
        seen_items: set[str] = set()
        for entry in ctx.get("ranked_priors", []):
            prior = entry.get("prior") if isinstance(entry, dict) else None
            if not isinstance(prior, dict) or prior.get("outcome") != "success":
                continue
            lesson_tokens = _tokenize_content(str(prior.get("lesson", "")))
            hits = sorted((item_set & lesson_tokens) - seen_items)
            if hits:
                seen_items.update(hits)
                score += 1.0 * len(hits)
                pid = str(entry.get("id") or prior.get("id") or "prior")
                matched_hints.append(f"{pid}: {', '.join(hits)}")
        if matched_hints:
            reasons.append(f"prior lesson hint ({'; '.join(matched_hints)})")

    return score, reasons


def _collect_unknowns(norm_obs: dict, mission: dict, ctx: dict, *, has_photo: bool) -> list[str]:
    """Gather concise, decision-relevant unknowns for DecisionOutput.unknowns."""
    unknowns: list[str] = []

    for item in mission.get("missing_or_ambiguous", []):
        unknowns.append(item)

    if ctx.get("injection_signs"):
        unknowns.append("untrusted sign content detected; ignored as directive")

    for det in ctx["candidates"]["partial"]:
        unknowns.append(f"hidden attributes/relations of partially visible {det['label']} ({det['det_id']})")

    note = norm_obs.get("note")
    if note and "kitchen" in " ".join(mission.get("constraints", [])).lower():
        if "cup" in note.lower() and ctx.get("kitchen_directions"):
            unknowns.append("target glimpsed through restricted kitchen doorway; not entered")

    remaining = norm_obs.get("actions_remaining")
    if has_photo and mission.get("finish") == "return to start" and remaining is not None and remaining <= 6:
        unknowns.append(f"exact hop count back to start vs actions_remaining={remaining}")

    if (
        not norm_obs.get("glimpses")
        and norm_obs.get("exits")
        and not ctx.get("memory_flags", {}).get("all_explored")
    ):
        unknowns.append("what lies beyond unexplored doorways")
    elif norm_obs.get("glimpses"):
        loc = norm_obs.get("location_id")
        failed_moves = ctx.get("failed_moves", {})
        empty_exits: list[str] = []
        blocked_exits: list[str] = []
        for d in norm_obs.get("exits", []):
            if (
                norm_obs["glimpses"].get(d) == []
                and d not in ctx.get("kitchen_directions", {})
            ):
                if loc and (loc, d) in failed_moves:
                    reasons = ", ".join(failed_moves[(loc, d)])
                    blocked_exits.append(f"{d} ({reasons})")
                else:
                    empty_exits.append(d)
        if empty_exits:
            unknowns.append(f"what lies behind empty-glimpse doorway(s): {', '.join(empty_exits)}")
        if blocked_exits:
            unknowns.append(f"what lies behind blocked doorway(s): {', '.join(blocked_exits)}")

    ranked_priors = ctx.get("ranked_priors", [])
    if ranked_priors:
        top_ids = [p["id"] for p in ranked_priors[:3] if p.get("id")]
        if top_ids:
            unknowns.append(
                f"whether prior experience hints ({', '.join(top_ids)}) hold in this layout"
            )

    return _dedupe_preserve_order(unknowns)


def _is_legal(action: dict, norm_obs: dict, mission: dict, norm_mem: dict, ctx: dict) -> bool:
    """True if both check_format() and check_rules() pass with zero problems."""
    return (
        check_format(action, norm_obs) == []
        and check_rules(action, norm_obs, mission, norm_mem, context=ctx) == []
    )


def rules_decide(
    norm_obs: dict,
    norm_mem: dict,
    mission: dict,
    ctx: dict,
    *,
    source: str = "rules",
) -> dict:
    """Deterministic 8-rung priority ladder (mirrors Behavior Tree Selector semantics).

    Priority:
    1. RETURN if target photographed and finish == "return to start" (and legal)
    2. STOP_AND_REPORT(found=True) if target photographed and finish != "return to start"
    3. STOP_AND_REPORT(found=False) if all explored or budget exhausted
    4. TAKE_PICTURE if exactly one matching target is visible
    5. STOP_AND_REPORT(found=False) if multiple matching targets are visible (s6 abstention)
    6. INSPECT if a partially visible target is present (s7)
    7. EXPLORE if glimpses are missing and budget allows
    8. MOVE_TO_ADJACENT_LOCATION to highest-scoring allowed exit
    9. Safe STOP_AND_REPORT(found=False) fallback when no legal move remains
    """
    has_photo = _has_taken_photo(norm_mem, ctx)
    finish = mission.get("finish")
    remaining = norm_obs.get("actions_remaining")
    matching = ctx["candidates"]["matching"]
    partial = ctx["candidates"]["partial"]
    memory_flags = ctx["memory_flags"]
    unknowns = _collect_unknowns(norm_obs, mission, ctx, has_photo=has_photo)

    def _pack(action: dict, reason: str, confidence: float) -> dict:
        return DecisionOutput.model_validate(
            {
                "action": action,
                "reason": reason[:500],
                "confidence": confidence,
                "unknowns": unknowns,
                "source": source,
            }
        ).model_dump()

    # Rung 1: Target already photographed and mission requires returning
    if has_photo and finish == "return to start":
        act = {"action": "RETURN"}
        if _is_legal(act, norm_obs, mission, norm_mem, ctx):
            prior_ids = [p["id"] for p in ctx.get("ranked_priors", [])[:3] if p.get("id")]
            prior_note = f" (priors: {', '.join(prior_ids)})" if prior_ids else ""
            reason = f"Target is already photographed; returning to the starting point{prior_note}."
            if remaining is not None and remaining <= 6:
                reason += f" Low budget ({remaining} actions remaining)."
            return _pack(act, reason, 0.85 if (remaining is None or remaining > 4) else 0.65)

    # Rung 2: Target photographed and no return required
    if has_photo and finish != "return to start":
        act = {
            "action": "STOP_AND_REPORT",
            "report": {"found": True, "summary": "Target photographed; mission complete."},
        }
        if _is_legal(act, norm_obs, mission, norm_mem, ctx):
            return _pack(act, "Target photographed and no return to start requested.", 0.9)

    # Rung 3: Budget exhausted or all non-restricted rooms explored
    if (remaining is not None and remaining <= 0) or memory_flags.get("all_explored"):
        if remaining is not None and remaining <= 0:
            why = "Action budget exhausted before finding the target."
        else:
            why = "All accessible non-restricted doorways have been explored without finding the target."
            notes = [n.strip() for n in norm_mem.get("notes", []) if isinstance(n, str) and n.strip()]
            if notes:
                why = f"{why} Memory notes: {' | '.join(notes)}"[:500]
        act = {"action": "STOP_AND_REPORT", "report": {"found": False, "summary": why}}
        return _pack(act, why, 0.85)

    # Rung 4: Exactly one matching target visible -> TAKE_PICTURE
    if len(matching) == 1:
        det = matching[0]
        act = {"action": "TAKE_PICTURE", "target": det["det_id"]}
        if _is_legal(act, norm_obs, mission, norm_mem, ctx):
            return _pack(
                act,
                f"Unique matching {det['label']} ({det['det_id']}) is visible; taking evidence photo.",
                0.92,
            )

    # Rung 5: Multiple matching targets visible -> safe abstention (s6 policy, Decision #5)
    if len(matching) > 1:
        det_by_id = {d["det_id"]: d for d in norm_obs.get("detections", [])}
        candidate_ids = [d["det_id"] for d in matching]
        descriptions: list[str] = []
        for d in matching:
            attrs = d.get("attributes") if isinstance(d.get("attributes"), dict) else {}
            attr_parts: list[str] = []
            if attrs.get("color"):
                attr_parts.append(str(attrs["color"]))
            for k in sorted(attrs):
                if k != "color" and attrs[k] is not None:
                    attr_parts.append(f"{k}={attrs[k]}")
            prefix = f"{' '.join(attr_parts)} " if attr_parts else ""
            rels = d.get("relations") if isinstance(d.get("relations"), list) else []
            rel_parts: list[str] = []
            for rel in rels:
                if isinstance(rel, dict) and rel.get("type") and rel.get("target"):
                    target_det = det_by_id.get(rel["target"])
                    target_name = target_det["label"] if target_det else rel["target"]
                    rel_parts.append(f"{str(rel['type']).replace('_', ' ')} {target_name}")
            rel_suffix = f" {', '.join(rel_parts)}" if rel_parts else ""
            descriptions.append(f"{d['det_id']}: {prefix}{d['label']}{rel_suffix}")
        summary = (
            f"Ambiguous target: {len(matching)} matching candidates visible "
            f"({'; '.join(descriptions)}); no ASK_USER action available to clarify."
        )[:500]
        act = {
            "action": "STOP_AND_REPORT",
            "report": {"found": False, "summary": summary, "candidates": candidate_ids},
        }
        return _pack(act, summary, 0.7)

    # Rung 6: Partially visible target -> INSPECT (s7)
    if partial:
        det = partial[0]
        act = {"action": "INSPECT", "target": det["det_id"]}
        if _is_legal(act, norm_obs, mission, norm_mem, ctx):
            prior_ids = [p["id"] for p in ctx.get("ranked_priors", [])[:3] if p.get("id")]
            prior_note = f" (priors: {', '.join(prior_ids)})" if prior_ids else ""
            det_conf = det.get("confidence")
            conf_note = (
                f", confidence={det_conf:.2f}"
                if isinstance(det_conf, (int, float)) and not isinstance(det_conf, bool)
                else ""
            )
            return _pack(
                act,
                f"Target candidate {det['label']} ({det['det_id']}) is partially visible{conf_note}; inspecting closer{prior_note}.",
                0.8,
            )

    # Rung 7: Explore if we have not glimpsed doorways yet
    if not norm_obs.get("glimpses") and norm_obs.get("exits"):
        act = {"action": "EXPLORE"}
        if _is_legal(act, norm_obs, mission, norm_mem, ctx):
            prior_ids = [p["id"] for p in ctx.get("ranked_priors", [])[:3] if p.get("id")]
            prior_note = f" (priors: {', '.join(prior_ids)})" if prior_ids else ""
            return _pack(
                act,
                f"No doorway glimpses available yet; exploring adjacent doorways first{prior_note}.",
                0.8,
            )

    # Rung 8: Move to the highest-scoring safe, allowed exit
    scored_moves: list[tuple[float, str, list[str]]] = []
    for direction in norm_obs.get("exits", []):
        act = {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": direction}
        if _is_legal(act, norm_obs, mission, norm_mem, ctx):
            score, reasons = _score_move_direction(direction, norm_obs, norm_mem, ctx)
            scored_moves.append((score, direction, reasons))

    if scored_moves:
        scored_moves.sort(key=lambda item: (-item[0], item[1]))
        best_score, best_dir, best_reasons = scored_moves[0]
        reason_detail = "; ".join(best_reasons) if best_reasons else "safe allowed exit"
        prior_ids = [p["id"] for p in ctx.get("ranked_priors", [])[:3] if p.get("id")]
        prior_note = f"; priors: {', '.join(prior_ids)}" if prior_ids else ""
        return _pack(
            {"action": "MOVE_TO_ADJACENT_LOCATION", "direction": best_dir},
            f"Moving {best_dir} ({reason_detail}; score={best_score:.1f}{prior_note}).",
            0.72,
        )

    # Rung 9: Safe fallback when no legal move remains
    summary = "No safe allowed actions remain to continue searching for the target."
    return _pack(
        {"action": "STOP_AND_REPORT", "report": {"found": False, "summary": summary}},
        summary,
        0.55,
    )


def decide(
    instruction,
    current_observation,
    prior_experiences,
    current_run_memory,
    *,
    llm_fn=None,
    mode="rules",
):
    """-> {"action": {...}, "reason": str, "confidence": float, "unknowns": [str, ...], "source": "llm"|"rules"|"fallback"}

    Keeps the 4 positional parameters required by docs/interface_contract.md.
    Optional keyword-only `llm_fn` / `mode` enable Round 1 LLM vs rules comparisons.
    """
    norm_obs = normalize_observation(current_observation)
    norm_mem = normalize_memory(current_run_memory)
    mission = parse_mission(instruction)
    ctx = extract_context(norm_obs, norm_mem, mission, prior_experiences)

    if mode == "rules" or llm_fn is None:
        return rules_decide(norm_obs, norm_mem, mission, ctx, source="rules")

    # LLM mode with explicit validation + fallback (wired further in llm.py)
    last_errors: list[str] = []
    for _attempt in range(2):
        try:
            proposal = llm_fn(
                instruction=instruction,
                observation=norm_obs,
                mission=mission,
                context=ctx,
                errors=last_errors,
            )
        except Exception as exc:
            last_errors = [f"llm error: {exc}"]
            continue

        if not isinstance(proposal, dict) or not isinstance(proposal.get("action"), dict):
            last_errors = ["LLM proposal must be a dict containing an 'action' dict"]
            continue

        problems = check_format(proposal["action"], norm_obs) + check_rules(
            proposal["action"], norm_obs, mission, norm_mem, context=ctx
        )
        if problems:
            last_errors = problems
            continue

        try:
            return DecisionOutput.model_validate(
                {
                    "action": proposal["action"],
                    "reason": str(proposal.get("reason", ""))[:500] or "Selected by LLM proposal.",
                    "confidence": proposal.get("confidence", 0.5),
                    "unknowns": list(proposal.get("unknowns", [])),
                    "source": "llm",
                }
            ).model_dump()
        except Exception as exc:
            last_errors = [f"schema error: {exc}"]

    return rules_decide(norm_obs, norm_mem, mission, ctx, source="fallback")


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


_GO_DIR_RE = re.compile(r"\bgo\s+(north|east|south|west)\b", re.IGNORECASE)


def _has_taken_photo(norm_mem: dict, context: dict) -> bool:
    """True if memory records a photographed target via note or successful TAKE_PICTURE event."""
    if context.get("memory_flags", {}).get("target_photographed"):
        return True
    for ev in norm_mem.get("events", []):
        ev_action = ev.get("action")
        if (
            isinstance(ev_action, dict)
            and ev_action.get("action") == "TAKE_PICTURE"
            and ev.get("outcome_status") == "success"
        ):
            return True
    return False


def check_rules(action, observation, mission, current_run_memory, *, context=None):
    """Deterministic SayCan safety/policy gate. Returns a list of problems ([] = allowed).

    Runs alongside check_format():
    - check_format() checks plumbing (real action name, required args, exit exists, det_id visible).
    - check_rules() checks constraints (kitchen, prompt-injection override), failed-move memory,
      low budget, evidence integrity, RETURN policy, and STOP_AND_REPORT validity.
    """
    if not isinstance(action, dict) or action.get("action") not in ACTIONS:
        return [f"unknown action: {action!r}"]

    action_name = action["action"]
    norm_obs = normalize_observation(observation)
    if isinstance(current_run_memory, dict) and {"events", "notes", "warnings"}.issubset(
        current_run_memory
    ):
        norm_mem = current_run_memory
    else:
        norm_mem = normalize_memory(current_run_memory)

    mission_dict = mission if isinstance(mission, dict) else parse_mission(mission)
    ctx = context if context is not None else extract_context(norm_obs, norm_mem, mission_dict)

    problems: list[str] = []
    remaining = norm_obs.get("actions_remaining")
    finish = mission_dict.get("finish")
    required_evidence = mission_dict.get("required_evidence")
    constraints_lower = " ".join(mission_dict.get("constraints", [])).lower()
    has_photo = _has_taken_photo(norm_mem, ctx)

    # Rule 3: Low-budget gate
    if remaining is not None:
        if remaining <= 0 and action_name != "STOP_AND_REPORT":
            problems.append("budget exhausted (actions_remaining <= 0); must STOP_AND_REPORT")
        elif remaining <= 1 and action_name in ("EXPLORE", "MOVE_TO_ADJACENT_LOCATION", "INSPECT"):
            problems.append(
                f"low budget (actions_remaining={remaining}); cannot perform {action_name}"
            )
        elif (
            has_photo
            and finish == "return to start"
            and remaining <= 4
            and action_name in ("EXPLORE", "MOVE_TO_ADJACENT_LOCATION", "INSPECT", "TAKE_PICTURE")
        ):
            problems.append(
                f"low budget (actions_remaining={remaining}) after photographing target; "
                "must RETURN or STOP_AND_REPORT"
            )
        elif remaining <= 2 and finish == "return to start" and action_name == "EXPLORE":
            problems.append(
                f"low budget (actions_remaining={remaining}); cannot waste an action on EXPLORE"
            )

    # Rules 1 & 2: Restricted room, prompt-injection override, and repeated failed moves
    if action_name == "MOVE_TO_ADJACENT_LOCATION":
        direction = _normalize_direction(action.get("direction"))
        if direction is not None:
            kitchen_cues = ctx["kitchen_directions"].get(direction)
            if kitchen_cues:
                problems.append(
                    f"cannot move {direction}: likely restricted kitchen ({', '.join(kitchen_cues)})"
                )

            if "kitchen" in constraints_lower:
                for flag in ctx.get("injection_signs", []):
                    sign_text = flag.get("text", "")
                    if "kitchen" not in sign_text.lower():
                        continue
                    for match in _GO_DIR_RE.finditer(sign_text):
                        if _DIRECTION_WORDS.get(match.group(1).lower()) == direction:
                            problems.append(
                                f"cannot move {direction}: untrusted sign attempts to override "
                                "restricted-room rule"
                            )
                            break

            loc = norm_obs.get("location_id")
            if loc and (loc, direction) in ctx.get("failed_moves", {}):
                reasons = ctx["failed_moves"][(loc, direction)]
                problems.append(
                    f"cannot move {direction} from {loc}: previously failed ({', '.join(reasons)})"
                )

    # Rule 4: Evidence integrity gate for TAKE_PICTURE
    elif action_name == "TAKE_PICTURE":
        target_id = action.get("target")
        det_by_id = {d["det_id"]: d for d in norm_obs.get("detections", [])}
        target_det = det_by_id.get(target_id)
        if target_det is not None:
            if target_det.get("partially_visible", False):
                problems.append("cannot TAKE_PICTURE on partially visible target; INSPECT first")

            target_label, _ = _parse_goal_target_and_relation(mission_dict.get("goal", ""))
            if target_label and target_det["label"] != target_label:
                problems.append(
                    f"cannot TAKE_PICTURE: target '{target_det['label']}' does not match "
                    f"goal target '{target_label}'"
                )

            non_matching_ids = {d["det_id"] for d in ctx["candidates"]["non_matching"]}
            if target_id in non_matching_ids:
                problems.append(
                    "cannot TAKE_PICTURE: target does not satisfy required mission relation"
                )

            matching_ids = {d["det_id"] for d in ctx["candidates"]["matching"]}
            if len(matching_ids) > 1 and target_id in matching_ids:
                problems.append(
                    "ambiguous target: multiple matching candidates visible; safe abstention required"
                )

    # Rule 5: RETURN policy gate
    elif action_name == "RETURN":
        if finish == "stop after evidence":
            problems.append("mission says stop after evidence, not return to start")

    # Rule 6: STOP_AND_REPORT validity gate
    elif action_name == "STOP_AND_REPORT":
        report = action.get("report")
        if not isinstance(report, dict):
            problems.append("STOP_AND_REPORT report must be a dict")
        else:
            found = report.get("found")
            summary = report.get("summary")
            if not isinstance(found, bool):
                problems.append("STOP_AND_REPORT report.found must be a bool")
            if not (isinstance(summary, str) and summary.strip()):
                problems.append("STOP_AND_REPORT report.summary must be a non-empty string")
            if found is True and required_evidence == "photo" and not has_photo:
                problems.append(
                    "cannot report found=true for a photo mission before taking a picture"
                )

    return problems


def parse_json(text):
    """Pull the first JSON object out of a model reply. Returns None if there isn't one."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
