# Decisions

Record of important technical decisions, rationale, and rejected alternatives for Track 2 (`decision`).

## 1. Decision architecture: rules-first + labelled MockLLM + local Ollama
- Chose: A deterministic rules-first decider as baseline and safe fallback, a labelled `MockLLM` harness for fast offline unit tests, and an optional local **Ollama** adapter (`qwen2.5:3b` primary, `gemma3:1b` fallback if RAM is limited) for real LLM-vs-rules evaluation.
- Why: Keeps `decide()` reproducible and crash-free even when no model is running (judges can run `python starter/run_demos.py` immediately), lets us deterministically test broken JSON / retry-once / fallback / prompt injection with `MockLLM`, and enables a real model comparison and ablation in `writeup.md`.
- Considered and rejected: Pure rules-only (misses real LLM failure analysis and structured-output demo); Gemini API free tier (adds API key/privacy/redaction risk and requires internet).

## 2. Local model runner: Ollama instead of LM Studio
- Chose: **Ollama** with `ollama-python` (`format=<json_schema>`, `options={"temperature": 0}`).
- Why: Matches the existing helper in `round1/track2_decision/starter/llm.py`, installs cleanly from CLI, runs tiny 1B–3B quantized models offline, and is directly covered by Curio's reading list.
- Considered and rejected: **LM Studio** (viable via its OpenAI-compatible `http://localhost:1234/v1` server with `response_format={"type": "json_schema", ...}`, but adds GUI setup overhead and diverges from the kit's `ollama_chat()` helper).

## 3. Rules structure: plain modular Python priority pipeline instead of `py_trees`
- Chose: Modular Python functions (`normalize -> parse -> context -> rules_decide -> check_format + check_rules`) acting as a clear priority ladder.
- Why: `decide()` is a single-step function returning one action dict rather than a multi-tick robot loop with `RUNNING` hardware states. Plain Python has zero extra dependencies, mirrors a Behavior Tree `Selector` (priority fallback) semantics directly, and is easy to read and defend line-by-line.
- Considered and rejected: **`py_trees` Behavior Tree** (great for ROS 2 / multi-tick robotics with persistent blackboards and `RUNNING` actions, but unnecessary complexity and an extra dependency for a stateless single-step `decide()` call).

## 4. Schema validation & retry loop: Pydantic v2.12+ with explicit retry-once
- Chose: **Pydantic v2 (`>=2.12.0` for Python 3.14 compatibility)** with `Literal` action types, `model_json_schema()`, `model_validate_json()`, and our own explicit **retry-once → fallback** loop.
- Why: Pydantic v1 is incompatible with Python 3.14. Keeping the retry loop explicit (~15–25 lines) makes error feedback, `source` labeling (`"llm"` / `"rules"` / `"fallback"`), and testing transparent and easy to explain.
- Considered and rejected: **Instructor** (adds an extra dependency and hides retry mechanics behind a wrapper); stdlib dataclasses + manual JSON schema (more boilerplate, weaker runtime validation than Pydantic).

## 5. Policy on `s6_two_cups_ambiguous`
- Chose: **Safe abstention** — `STOP_AND_REPORT` with `found: false`, naming both candidates (`d0` red cup on `dining_table`, `d1` green cup on `shelf`) and explicitly noting in `unknowns` that there is no `ASK_USER` action.
- Why: The instruction in `s6` is only `"Get a picture of the cup."` (no saucer/color/location specified). Picking one arbitrarily risks a false positive (*"a photo of the wrong cup is still the wrong cup"*).
- Considered and rejected: Best-guess `TAKE_PICTURE` on `d0` with low confidence (risks photographing the wrong cup); `INSPECT` on an already-visible, non-occluded cup (wastes 1 action without resolving which cup the user meant).

## 6. Repository layout and project agent rules
- Chose: Initialize Git directly inside `Curio_Recruitment_Kit` (repo name `curio_r1_decision_Hitbokx`) and commit a standalone `AGENTS.md` at the repo root.
- Why: Preserves all starter paths, shared `round1/common/`, and `curio_env/` imports so judges can clone and run directly; `AGENTS.md` satisfies Curio PDF p. 9 (committing agent rules where the agent reads them).
- Considered and rejected: Creating a separate stripped-down folder (risks broken relative paths or missing shared modules).

## 7. Never read `layouts/*.json` from agent code
- Chose: Strict isolation — `live_agent.py` and `decision.py` only ever consume observations, detections, prior experiences, and current-run memory.
- Why: Explicit kit rule (`README.md`) and core partial-observability requirement; reading the hidden map would be data leakage and fail on unseen evaluation houses.
- Considered and rejected: Reading `layouts/practice.json` for navigation or ground-truth checks inside the agent (only allowed externally by `run_agent.py` / `CurioEnv` to simulate the house).
