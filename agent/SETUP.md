# Agent setup

## Tools
- Agent and model: Antigravity (note exact displayed model name before final submission)
- Editor and extensions: Antigravity IDE
- Python version: 3.14.4 (`C:\Program Files\Python314`)
- Local LLM runner (optional for `mode="llm"`): Ollama (`qwen2.5:3b` primary, `gemma3:1b` fallback for 8 GB RAM)

## Recreate the environment
Exact commands, from a fresh clone:

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

Optional, to run the live local LLM comparison against Ollama:

```bash
# Install Ollama from https://ollama.com/download, then:
ollama pull qwen2.5:3b    # ~1.9 GB (or: ollama pull gemma3:1b for 8 GB RAM laptops)
python -m pip install "ollama>=0.4"
```

Run Track 2 demos and tests:

```bash
cd round1/track2_decision
python starter/run_demos.py
```

## Agent instructions and config
List every system instruction, rules file and config file the agent used, with its path.
Keep each file where the agent reads it.

| file | what it tells the agent |
|---|---|
| `AGENTS.md` | Track 2 scope, no-layout-reading rule, interface compatibility contract, Pydantic v2.12+ / Python 3.14 rules, dual-schema normalization, policy invariants (`x4`, `s3`, `s5`/`exp_012`, `s6`), verification & Git/log hygiene |

## Logs
Export the raw, unedited chat logs or execution traces from every session into `agent/logs/`.
Keep failed attempts. Replace API keys, tokens and personal details with `[REDACTED]`.

## Screen recording
Link (about 5-10 minutes, fast-forwarded or highlighted, briefly narrated): *(to add on Day 6)*
