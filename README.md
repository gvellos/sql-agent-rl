# SQL Agent RL

Training a **small open LLM with reinforcement learning (GRPO)** to be a multi-step text-to-SQL agent, aiming to match a frontier model at a fraction of the cost, and serving it on **Kubernetes** with eval-gated deployment.

> Status: **Phase 1, environment, agent loop & baselines** 🚧

## How it works

```
 Question: "Which customers spent the most in 2025?"
        │
        ▼
 ┌──────────────────────── Agent loop (multi-turn) ───────────────────────┐
 │ LLM ──► list_tables / describe_table / run_sql / submit_answer         │
 │  ▲                                    │                                │
 │  └──────── tool results / errors ◄────┘     (read-only SQLite sandbox) │
 └────────────────────────────────────────────────────────────────────────┘
        │
        ▼
 Reward = submitted query returns the same result as the gold query (BIRD execution accuracy)
        │
        ▼
 GRPO: sample several episodes per question, reinforce the better ones
```

The **same environment, tools and turn limit** are used for baselines, evaluation and RL rollouts, so every model is compared under identical conditions.

## Results so far

### BIRD dev (fixed random sample of 200 questions, seed 42)

| Model | Execution accuracy | Simple / Moderate / Challenging | Submit rate | Turns | Tokens / question |
|---|---|---|---|---|---|
| **Qwen3-4B** (untrained; vLLM on DTU HPC, A100) | **44.0% ± 7** | 54.9% / 27.9% / 23.5% | 85% | 5.3 | 9.4k |

Where the untrained 4B agent loses points (share of all 200 questions):

| Failure | Share |
|---|---|
| right shape, wrong values (logic, misused hint) | 19.0% |
| answered in text, never submitted | 13.5% |
| ran out of turns (10) | 1.5% |
| wrong number of rows (filter / join / LIMIT) | 9.0% |
| right answer plus extra columns | 6.5% |
| different columns | 6.5% |

About a third of the errors (not submitting, extra columns) are about following the agent protocol, not about SQL knowledge. RL should fix those cheaply first.

### Toy database (12 questions, pipeline check only, ≈ ±25%)

| Model | Execution accuracy | Last working query correct | Submit rate |
|---|---|---|---|
| Llama 3.2 3B (untrained, via Ollama) | 0.0% | 25.0% | 0% |
| Qwen3-32B-AWQ (vLLM on DTU HPC, A40) | 83.3% | 83.3% | 100% |

Llama can sometimes write the right query but never follows the agent protocol. Qwen3-32B's two misses returned the right answer plus an extra column, which strict execution match counts as wrong.

## Roadmap

- [x] **Phase 1a**: read-only SQL environment, tools, execution-match reward, agent loop, eval harness
- [ ] **Phase 1b** (W1–2): BIRD dev baselines: ✅ Qwen3-4B (44.0%), next: Qwen3-32B on the same 200 questions
- [ ] **Phase 2** (W3–6): GRPO training on DTU HPC (TRL / verl + vLLM), optional SFT warm-start, reward ablations
- [ ] **Phase 3** (W7–8): Kubernetes: model serving, agent API, sandboxed SQL executors, chat UI
- [ ] **Phase 4** (W9–10): eval jobs + MLflow registry with promotion gate, small/large model router, Grafana
- [ ] **Phase 5** (W11): safety: prompt-injection tests (malicious text in DB rows), guardrails
- [ ] **Phase 6** (W12): write-up, demo video

## Quickstart

```bash
python3.12 -m venv .venv && source .venv/bin/activate
make setup
make test           # unit tests, no LLM needed

# small local model as agent (needs Ollama with `ollama pull llama3.2`)
make eval-local

# BIRD benchmark + frontier baseline (needs Anthropic credentials)
make bird
python -m eval.run_eval --backend claude --model claude-opus-5-5 --data bird --limit 100

# any OpenAI-compatible server, e.g. vLLM serving your trained checkpoint
OPENAI_BASE_URL=http://localhost:8000/v1 python -m eval.run_eval --backend openai --model <name> --data bird
```

### Large open model on DTU HPC (free, repo stays on the laptop)

The model runs on an HPC GPU with vLLM; the agent and evaluation run locally through an SSH tunnel.
vLLM and the model weights live on the GPU node's temporary disk and are deleted when the job ends,
so no HPC storage quota is used.

```bash
bash scripts/hpc.sh login     # once: SSH key passphrase + DTU password (reused for 8 h)
bash scripts/hpc.sh serve     # batch GPU job (default: Qwen3-8B on gpuv100; QUEUE=gpua40 for Qwen3-32B)
bash scripts/hpc.sh serve-i   # and/or interactive GPU: no queue, shared A100; keep it running
bash scripts/hpc.sh race      # use the first job that answers, cancel the others
bash scripts/hpc.sh tunnel    # localhost:8000 -> that GPU node
make eval-hpc DATA=bird SAMPLE=200
bash scripts/hpc.sh stop      # free the GPU(s) and close the tunnel
```

Example (the Qwen3-4B baseline above): `MODEL=Qwen/Qwen3-4B SERVED_NAME=qwen3-4b bash scripts/hpc.sh serve-i`.

### Looking at results

```bash
make report                                   # compare all models (latest run each), with 95% CIs
python -m eval.report failures qwen3          # wrong answers: gold vs agent SQL, stop reason
python -m eval.report trace qwen3 0           # full agent conversation for question #0
python -m eval.report compare llama3.2 qwen3  # which questions each model gets right
```

Each eval run writes `runs/eval/<run>/traces.jsonl` (full agent traces) and `summary.json`.

## Repo layout

| Path | Purpose |
|---|---|
| `sql_agent/env.py` | read-only SQLite sandbox + tool definitions |
| `sql_agent/reward.py` | execution-match reward + shaped RL reward |
| `sql_agent/agent.py` | provider-agnostic multi-turn agent loop |
| `sql_agent/backends/` | Claude (Anthropic SDK) and OpenAI-compatible (vLLM / Ollama) backends |
| `eval/run_eval.py` | benchmark runner: accuracy, turns, tokens, failure modes |
| `training/` | GRPO training (Phase 2) |
| `deploy/k8s/` | Kubernetes manifests (Phase 3) |
| `data/toy/` | small deterministic test database |

## Data

- **BIRD** dev set (CC BY-SA 4.0), downloaded with `make bird`
- **Toy shop DB**: generated by `scripts/make_toy_db.py` for tests and quick local runs
