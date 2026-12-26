"""Pydantic v2 schemas for Track 2 (decision).

Start here: ParsedMission defines the exact 5-field JSON shape that
parse_mission(instruction) must return (Track 2 spec, PDF p. 5).

Why Pydantic v2?
- `Field(...)` attaches validation rules and human-readable descriptions.
- `Literal[...]` restricts a field to an exact set of allowed strings
  (which also becomes an `enum` inside JSON Schema for Ollama).
- `ConfigDict(...)` controls strictness (reject extra keys, no silent
  type coercion, strip stray whitespace).
- `ValidationError` catches any mismatch cleanly so we can feed readable
  errors back to an LLM during retry-once instead of crashing.
"""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

# Exact allowed values for structured mission fields.
# Keeping these tight makes both rule logic and LLM JSON schemas reliable.
EvidenceType = Literal["photo", "report", "unknown"]
FinishCondition = Literal["return to start", "stop after evidence", "unknown"]
Direction = Literal["N", "E", "S", "W"]
DecisionSource = Literal["rules", "llm", "fallback"]

# Shared strict config reused across every schema model.
STRICT_CONFIG = ConfigDict(
    # Reject any unexpected/hallucinated key (also sets additionalProperties: false
    # in model_json_schema(), which Ollama structured outputs use).
    extra="forbid",
    # Disable silent type coercion (e.g., 123 will NOT become "123",
    # and a bare string will NOT silently pass where a list is expected).
    strict=True,
    # Trim leading/trailing spaces so "   " fails min_length=1.
    str_strip_whitespace=True,
)


class ParsedMission(BaseModel):
    """Structured representation of a natural-language mission instruction.

    Matches the Track 2 spec example:
        {
            "goal": "find cup next to saucer",
            "required_evidence": "photo",
            "constraints": ["do not enter kitchen"],
            "finish": "return to start",
            "missing_or_ambiguous": [],
        }
    """

    model_config = STRICT_CONFIG

    goal: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description=(
            "Core target objective, preserving spatial or object relationships "
            "(for example: 'find cup next to saucer')."
        ),
    )
    required_evidence: EvidenceType = Field(
        ...,
        description=(
            "What proof the mission asks for: 'photo' (take a picture), "
            "'report' (only report findings), or 'unknown' if unspecified."
        ),
    )
    constraints: list[str] = Field(
        default_factory=list,
        description=(
            "Hard restrictions the agent must obey, such as "
            "['do not enter kitchen']. Empty list if none stated."
        ),
    )
    finish: FinishCondition = Field(
        ...,
        description=(
            "Condition for ending the mission: 'return to start', "
            "'stop after evidence', or 'unknown' if the instruction did not say."
        ),
    )
    missing_or_ambiguous: list[str] = Field(
        default_factory=list,
        description=(
            "Details missing or unclear in the instruction (for example: "
            "'whether to return to start' or 'which cup is requested')."
        ),
    )


# ---------------------------------------------------------------------------
# Action schemas (docs/interface_contract.md — 6 allowed actions)
#
# Instead of one flat model with many Optional fields (which would allow
# nonsense combos like EXPLORE + direction="N"), we define one strict model
# per action and join them into a discriminated union keyed on "action".
# ---------------------------------------------------------------------------


class ExploreAction(BaseModel):
    """Look through every doorway from the current room (no extra args)."""

    model_config = STRICT_CONFIG
    action: Literal["EXPLORE"]


class MoveAction(BaseModel):
    """Move through a doorway in one of the four cardinal directions."""

    model_config = STRICT_CONFIG
    action: Literal["MOVE_TO_ADJACENT_LOCATION"]
    direction: Direction = Field(
        ...,
        description="Cardinal doorway direction to move through: 'N', 'E', 'S', or 'W'.",
    )


class InspectAction(BaseModel):
    """Take a closer look at a currently detected object (using its det_id)."""

    model_config = STRICT_CONFIG
    action: Literal["INSPECT"]
    target: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Current observation detection ID to inspect (for example: 'd1').",
    )


class TakePictureAction(BaseModel):
    """Save a photo of a currently detected object as mission evidence."""

    model_config = STRICT_CONFIG
    action: Literal["TAKE_PICTURE"]
    target: str = Field(
        ...,
        min_length=1,
        max_length=64,
        description="Current observation detection ID to photograph (for example: 'd0').",
    )


class ReturnAction(BaseModel):
    """Follow already-walked, open, permitted doorways back to the start."""

    model_config = STRICT_CONFIG
    action: Literal["RETURN"]


class StopReport(BaseModel):
    """Payload for STOP_AND_REPORT.

    docs/interface_contract.md specifies {"found": bool, "summary": str, ...},
    so extra="allow" permits optional metadata (e.g., candidates, seen_cups)
    while still keeping `found` and `summary` strictly validated.
    """

    model_config = ConfigDict(
        extra="allow",
        strict=True,
        str_strip_whitespace=True,
    )

    found: bool = Field(
        ...,
        description="True only if the mission target was found and confirmed; False otherwise.",
    )
    summary: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Concise honest summary of the outcome and evidence.",
    )


class StopAndReportAction(BaseModel):
    """End the mission and report whether the target was found."""

    model_config = STRICT_CONFIG
    action: Literal["STOP_AND_REPORT"]
    report: StopReport = Field(
        ...,
        description="Final report object containing at least 'found' (bool) and 'summary' (str).",
    )


Action = Annotated[
    ExploreAction
    | MoveAction
    | InspectAction
    | TakePictureAction
    | ReturnAction
    | StopAndReportAction,
    Field(discriminator="action"),
]

# TypeAdapter lets us validate and export JSON Schema for a union type alias,
# just like BaseModel.model_validate_json() / model_json_schema().
ACTION_ADAPTER: TypeAdapter[Action] = TypeAdapter(Action)


class LLMProposal(BaseModel):
    """Strict schema for raw LLM action proposals (before `decide()` assigns `source`).

    Matches DecisionOutput without `source`, so the model cannot spoof
    `'rules'` or `'fallback'`. Its JSON schema (`LLMProposal.model_json_schema()`)
    can be passed directly to Ollama's `format=` parameter.
    """

    model_config = STRICT_CONFIG

    action: Action = Field(
        ...,
        description="Exactly one validated action object from the six allowed actions.",
    )
    reason: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Short explanation naming the observation, memory, or prior that informed the choice.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Confidence in this decision from 0.0 (no confidence) to 1.0 (certain).",
    )
    unknowns: list[str] = Field(
        default_factory=list,
        description="Important facts that are still unknown (for example: 'whether a saucer is next to d1').",
    )


class DecisionOutput(BaseModel):
    """Exact return shape of decide() (Track 2 spec, PDF p. 6 & interface_contract.md).

    Example:
        {
            "action": {"action": "INSPECT", "target": "d1"},
            "reason": "The cup is partly hidden. Inspecting costs one step.",
            "confidence": 0.6,
            "unknowns": ["whether a saucer is next to d1"],
            "source": "rules",
        }
    """

    model_config = STRICT_CONFIG

    action: Action = Field(
        ...,
        description="Exactly one validated action object from the six allowed actions.",
    )
    reason: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Short explanation naming the observation, memory, or prior that informed the choice.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        description="Confidence in this decision from 0.0 (no confidence) to 1.0 (certain).",
    )
    unknowns: list[str] = Field(
        default_factory=list,
        description="Important facts that are still unknown (for example: 'whether a saucer is next to d1').",
    )
    source: DecisionSource = Field(
        ...,
        description="Which component produced the final decision: 'rules', 'llm', or 'fallback'.",
    )


def _format_validation_errors(exc: ValidationError) -> list[str]:
    """Turn a Pydantic ValidationError into concise readable strings.

    These short messages can be shown to users or sent back to Ollama
    in a single retry prompt so the model knows exactly what to fix.
    """
    problems: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err["loc"]) or "root"
        problems.append(f"{loc}: {err['msg']}")
    return problems


def validate_parsed_mission(
    data: str | dict,
) -> tuple[ParsedMission | None, list[str]]:
    """Validate raw JSON text or a Python dict as a ParsedMission.

    Returns:
        (mission, []) on success, or (None, [error_messages]) on failure.
    """
    try:
        if isinstance(data, str):
            mission = ParsedMission.model_validate_json(data)
        elif isinstance(data, dict):
            mission = ParsedMission.model_validate(data)
        else:
            return None, [
                f"root: expected JSON string or dict, got {type(data).__name__}"
            ]
    except ValidationError as exc:
        return None, _format_validation_errors(exc)
    return mission, []


def validate_action(
    data: str | dict,
) -> tuple[Action | None, list[str]]:
    """Validate raw JSON text or a Python dict against the 6-action union.

    Returns:
        (action_model, []) on success, or (None, [error_messages]) on failure.
    """
    try:
        if isinstance(data, str):
            action = ACTION_ADAPTER.validate_json(data)
        elif isinstance(data, dict):
            action = ACTION_ADAPTER.validate_python(data)
        else:
            return None, [
                f"root: expected JSON string or dict, got {type(data).__name__}"
            ]
    except ValidationError as exc:
        return None, _format_validation_errors(exc)
    return action, []


def validate_llm_proposal(
    data: str | dict,
) -> tuple[LLMProposal | None, list[str]]:
    """Validate raw JSON text or a Python dict as an LLMProposal.

    Returns:
        (proposal, []) on success, or (None, [error_messages]) on failure.
    """
    try:
        if isinstance(data, str):
            proposal = LLMProposal.model_validate_json(data)
        elif isinstance(data, dict):
            proposal = LLMProposal.model_validate(data)
        else:
            return None, [
                f"root: expected JSON string or dict, got {type(data).__name__}"
            ]
    except ValidationError as exc:
        return None, _format_validation_errors(exc)
    return proposal, []


def validate_decision_output(
    data: str | dict,
) -> tuple[DecisionOutput | None, list[str]]:
    """Validate raw JSON text or a Python dict as a DecisionOutput.

    Returns:
        (decision, []) on success, or (None, [error_messages]) on failure.
    """
    try:
        if isinstance(data, str):
            decision = DecisionOutput.model_validate_json(data)
        elif isinstance(data, dict):
            decision = DecisionOutput.model_validate(data)
        else:
            return None, [
                f"root: expected JSON string or dict, got {type(data).__name__}"
            ]
    except ValidationError as exc:
        return None, _format_validation_errors(exc)
    return decision, []
