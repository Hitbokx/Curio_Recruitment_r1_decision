# Development log

One dated entry for every day worked.

## 2026-12-21
- Did: Read both Curio PDFs (`Curio_Reading_List.pdf`, `Curio_Recruitment_Tasks.pdf`) and S. Keshav's *How to Read a Paper* (`paper.dvi.pdf`). Explored the kit codebase (`docs/interface_contract.md`, `round1/track2_decision/`, `curio_env/env.py`) and verified `smoke_test.py` passes on Python 3.14.4.
- Broke / got stuck on: `git`, `ollama`, and `pydantic` were not yet installed (`git` not in `PATH`). Also noticed dual observation/memory schemas between `scenarios.json` and `curio_env/env.py`, plus `s6`/`x1` using non-default instructions.
- Next: Lock architecture decisions and start Day 1 setup.

## 2026-12-22
- Did: Finalized Track 2 architecture via Q&A interview (rules-first modular Python pipeline + labelled `MockLLM` + local Ollama + Pydantic v2.12+, safe abstention on `s6`, live `CurioEnv` agent without reading `layouts/*.json`). Added project `AGENTS.md` for repo `curio_r1_decision_Hitbokx`, initialized `DEVLOG.md`, `DECISIONS.md`, `AI_USE.md`, `agent/SETUP.md`, `.gitignore`, and updated `requirements.txt`.
- Broke / got stuck on: (Update after tool installs / `keyboard_agent.py` run.)
- Next: Install Git for Windows, Ollama (`qwen2.5:3b` or `gemma3:1b`), `pydantic>=2.12.0` + `ollama`, initialize Git repo with initial commit, play `keyboard_agent.py`, then start Day 2 (`parse_mission`, Pydantic schemas, `normalize_*`, `check_rules`).

## 2026-12-23
- Did: Installed Git for Windows (`2.56.1.windows.2`) and Ollama (`0.40.25`, verified binary). Initialized Git repository on `main` inside `Curio_Recruitment_Kit` and created initial Day 1 baseline commit.
- Broke / got stuck on: `ollama list` failed inside agent sandbox (cannot access `AppData\Local\Ollama\app.log`), so model pull/check will be run directly in a regular terminal.
- Next: Start Day 2 implementation — Pydantic v2 schemas, `normalize_observation()` / `normalize_memory()`, `parse_mission()`, `check_rules()`, and `pytest` unit tests.
