# AI use

AI use is required in Round 1. Build your track with an AI coding agent. We judge how well you
directed and checked it, not whether it wrote the code. Your raw logs, agent instructions and
setup go in `agent/` (see `agent/SETUP.md`). This page is the short summary.

| agent and model | what you used it for | which files / parts |
|---|---|---|
| Antigravity (coding agent — record exact model shown in UI) | Deep research on Track 2 papers/tools, workspace audit, Q&A design interview, planning, creating `AGENTS.md` and Day 1 templates | `AGENTS.md`, `DEVLOG.md`, `DECISIONS.md`, `AI_USE.md`, `agent/SETUP.md`, `.gitignore`, `requirements.txt` (update as more files are built) |

How you split the work before handing it to the agent:
- Completed a guided design interview first to lock architecture (rules-first + labelled `MockLLM` + local Ollama), schema library (Pydantic v2.12+), `s6` safe abstention policy, live `CurioEnv` simulator scope, and repo layout before writing implementation code.
- Splitting implementation day-by-day (Dec 22–28): Day 1 setup & repo → Day 2 schemas/normalizers/parser/`check_rules` → Day 3 `rules_decide` & 11 demos → Day 4 `MockLLM` + Ollama retry/fallback → Day 5 custom tests, ablations, live agent → Day 6 write-up, log redaction, screen recording.

One thing the agent got wrong, and how you caught it:
- *(To fill honestly as you catch issues during coding/testing — e.g., any rule edge case, hallucinated citation, or test bug you spot.)*

One part you wrote or rewrote fully yourself, and why:
- *(To fill honestly once you write or rewrite a function/test/section yourself.)*

If you used a mock instead of a real model (Decision track), say which behaviour you tested without one:
- `MockLLM` is used in `tests/` to deterministically test: malformed JSON recovery via retry-once, double illegal/kitchen-violating proposals triggering fallback (`source: "fallback"`), hallucinated `det_id`/invalid exit rejection via `check_format()`, and prompt-injection resistance (`x4`). Real local Ollama (`qwen2.5:3b` or `gemma3:1b`) is evaluated separately and never mixed with mock metrics.
