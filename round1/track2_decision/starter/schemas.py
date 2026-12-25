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

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

# Exact allowed values for structured mission fields.
# Keeping these tight makes both rule logic and LLM JSON schemas reliable.
EvidenceType = Literal["photo", "report", "unknown"]
FinishCondition = Literal["return to start", "stop after evidence", "unknown"]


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

    model_config = ConfigDict(
        # Reject any unexpected/hallucinated key (also sets additionalProperties: false
        # in model_json_schema(), which Ollama structured outputs use).
        extra="forbid",
        # Disable silent type coercion (e.g., 123 will NOT become "123",
        # and a bare string will NOT silently pass where a list is expected).
        strict=True,
        # Trim leading/trailing spaces so "   " fails min_length=1.
        str_strip_whitespace=True,
    )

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
