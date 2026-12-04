# SQL Agent RL

Training a **small open LLM with reinforcement learning (GRPO)** to be a multi-step text-to-SQL agent, aiming to match a frontier model at a fraction of the cost, and serving it on **Kubernetes** with eval-gated deployment.

> Status: **Phase 2: GRPO lifts Qwen3-4B from 31.4% to 46.9% on the full BIRD dev set, tying an untrained Qwen3-32B (47.1%) in the same mode** (thinking off, 11 databases never seen in training) 🚧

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

## Results

### GRPO training: full BIRD dev (1,533 questions scored, thinking off)

| Model | Execution accuracy | Simple / Moderate / Challenging | Submit rate | Turns | Generated tokens / question |
|---|---|---|---|---|---|
| Qwen3-4B, untrained | 31.4% ± 2.3 | 39.2% / 20.7% / 15.9% | 79% | 6.7 | 322 |
| **Qwen3-4B + GRPO (grpo-v3, step 110)** | **46.9% ± 2.5** | 55.1% / 36.0% / 29.0% | 88% | 6.0 | 639 |
| grpo-v3, step 130 | 46.3% | 55.2% / 33.6% / 29.7% | | | |
| grpo-v3, step 170 (last) | 46.3% | 54.8% / 33.6% / 32.4% | | | |

- **+15.5 points.** Paired with the untrained model, step 110 fixes 314 questions and breaks 77 (sign test p ≈ 10⁻³⁴).
- **Generalises to unseen databases.** BIRD dev uses 11 databases, none of them in the ~70 training
  databases, and all 11 improve (below). The model learns how to explore a schema and test queries,
  not one schema.
- **Stable plateau.** Steps 110, 130 and 170 are within noise of each other (p ≥ 0.6), so step 110 is the
  released checkpoint. Thinking off, it also beats the untrained 4B *with* thinking on the 200-question
  sample (51–53% vs 44%) while writing ~7× fewer tokens.

| Dev database (unseen) | Questions | 4B untrained | **4B + GRPO** | 32B, thinking off | 32B, thinking on |
|---|---|---|---|---|---|
| superhero | 129 | 45.7% | **69.8%** | 67.4% | 79.1% |
| student_club | 158 | 40.5% | **60.8%** | 59.5% | 69.6% |
| codebase_community | 186 | 43.5% | **58.1%** | 52.2% | 63.4% |
| european_football_2 | 129 | 34.9% | **53.5%** | 50.4% | 62.8% |
| debit_card_specializing | 64 | 31.2% | **45.3%** | 29.7% | 40.6% |
| thrombosis_prediction | 163 | 25.8% | **42.3%** | 48.5% | 40.5% |
| toxicology | 145 | 26.9% | **42.1%** | 44.8% | 50.3% |
| formula_1 | 174 | 24.7% | **40.2%** | 37.4% | 44.8% |
| card_games | 191 | 25.1% | **37.7%** | 41.9% | 48.2% |
| financial | 106 | 26.4% | **34.0%** | 40.6% | 46.2% |
| california_schools | 89 | 14.6% | **21.3%** | 32.6% | 41.6% |

The smallest gains are on schemas with cryptic column names and codes (`california_schools`,
`financial`), where the answer depends on domain knowledge more than on agent behaviour; that is
also where the 8× larger model keeps its lead.

### Against an 8× larger model: Qwen3-32B on the same 1,533 questions

| Model | Execution accuracy | Simple / Moderate / Challenging | Submit rate | Turns | Generated tokens / question |
|---|---|---|---|---|---|
| **Qwen3-4B + GRPO, thinking off** | **46.9% ± 2.5** | 55.1% / 36.0% / 29.0% | 88% | 6.0 | 639 |
| Qwen3-32B-AWQ, untrained, thinking off | 47.1% ± 2.5 | 52.6% / 40.3% / 33.8% | 98% | 5.4 | 208 |
| Qwen3-32B-AWQ, untrained, thinking on | 54.2% ± 2.5 | 61.9% / 45.7% / 32.4% | 96% | 4.2 | 2,730 |

- **In the same fast mode, the trained 4B ties the 32B**: 198 questions only ours solves, 202 only the
  32B solves (p = 0.88). Before training the 4B was 15.7 points behind.
- **With long reasoning, the 32B leads by 7.3 points** (p ≈ 10⁻⁸), at 4.3× the generated tokens of our
  model and with an 8× larger model computing each token.
- **The models fail on different questions.** Picking whichever of ours and the thinking 32B is right
  would reach 63.4%, the motivation for the small/large router in Phase 4.

### What RL fixed, and what it didn't

Every question of each full-dev run, by outcome (`python -m eval.report breakdown <runs>`; wrong
answers are classified by running the submitted and the reference query again):

| Outcome (share of all 1,533 questions) | 4B untrained | **4B + GRPO** | 32B, thinking off | 32B, thinking on |
|---|---|---|---|---|
| correct | 31.4% | **46.9%** | 47.2% | 54.3% |
| ran out of turns (10) | 18.2% | 10.0% | 1.7% | 0.6% |
| answered in text, never submitted | 2.4% | 2.5% | 0.6% | 3.8% |
| right answer plus extra columns | 7.9% | 2.7% | 10.2% | 5.2% |
| different columns | 11.7% | 6.3% | 12.2% | 6.7% |
| wrong number of rows (filter / join / LIMIT) | 10.4% | 11.9% | 9.4% | 10.3% |
| right shape, wrong values (logic, misused hint) | 17.9% | 19.8% | 18.7% | 19.1% |

- **RL fixed the agent behaviour.** Running out of turns, extra columns and wrong columns fell from
  37.8% to 19.0% of all questions: the model learned to finish, to return only what was asked, and
  it now returns extra columns less often than the 32B.
- **RL did not fix SQL reasoning.** Wrong rows and wrong values stay at ~30% for every model, the
  thinking 32B included: these are mistakes in the question's logic (a filter, a join, a misread
  hint), and neither more parameters nor longer reasoning removes them.
- **What is left for the 4B:** it still runs out of turns on 10% of questions (the 32B on <2%),
  the clearest target for further training.

### How training got there: grpo-v1 collapsed, grpo-v3 is stable

![grpo-v3 training curves and dev accuracy per checkpoint](docs/training-grpo-v3.svg)

**grpo-v1** (constant lr 2e-5, no KL penalty, original GRPO advantages) improved dev accuracy from 29% to 43.5% by step 80, then
collapsed in a few steps: gradient-norm spikes at every step from 81, generated tokens per episode
from ~240 to ~2,900, and reward to zero as the model produced gibberish
([chart](docs/training-grpo-v1.svg)).

**grpo-v3** adds guards in [`training/stability.py`](training/stability.py) and the trainer:

| Change | What it prevents |
|---|---|
| lr warmup + cosine decay (1e-5) | large steps late in the run, when the policy is already far from the base |
| adaptive KL penalty (target 0.02, floor 0.01) | slow drift away from the base model |
| Dr. GRPO advantages (no per-group std division) | over-weighting groups that are almost all right or all wrong |
| dynamic sampling (DAPO): 48 questions sampled, 16 mixed groups trained | steps with no learning signal (all 8 attempts equal) |
| overlong penalty | rambling episodes that end at the token limit |
| gradient/entropy alarms → roll back to the last checkpoint, halve the lr | the collapse itself, if it starts anyway |

It trained for 171 steps (~12.5 h on one L40S); one alarm fired (step 151, gradient norm 5× normal)
and the rollback recovered. On the same 200 dev questions, grpo-v3 step 110 beats grpo-v1's best
checkpoint by 10 points (32 questions fixed, 12 broken, p = 0.004).

| Dev accuracy, 200 questions | step 0 | 20 | 40 | 60 | 80 | 110 | 140 | 170 |
|---|---|---|---|---|---|---|---|---|
| grpo-v1 | 29.0% | 39.5% | 41.0% | 40.5% | 43.5% | collapsed | | |
| grpo-v3 | 29.0% | 44.5% | 45.5% | 46.5% | 49.0% | 53.5% | 49.0% | 51.0% |

Step 110 was picked as the best of 17 trained checkpoints on these 200 questions, so its 53.5% is optimistic;
the full-dev 46.9% above is the number to quote.

### Ablations: which parts of grpo-v3 matter

Two more runs, each changing one thing, evaluated on the same 200 dev questions (thinking off):

| Run | What changed | Outcome |
|---|---|---|
| grpo-v1 | constant lr 2e-5, no KL, original GRPO advantages | collapsed after step 80 |
| **grpo-v1-kl** | grpo-v1 + adaptive KL penalty + rollback | rollbacks at steps 45, 75, 79, 80; stopped at 80 as unstable |
| grpo-v3 | all the guards above, shaped reward | stable for 171 steps |
| **grpo-v3-binary** | grpo-v3 with a plain correct / wrong reward | stable for 200 steps, no rollbacks |

| Dev accuracy, 200 questions | step 10 | 20 | 30 | 40 | 50 | 60 | 70 | 90 | 110 | 130 | 170 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| grpo-v1 | 38.5% | 39.5% | 37.0% | 41.0% | 37.0% | 40.5% | 43.0% | | | | |
| grpo-v1-kl | 44.5% | 44.0% | 45.5% | 41.5% | 45.0% | 36.5% | 37.5% | | | | |
| grpo-v3 | 39.0% | 44.5% | 48.0% | 45.5% | 49.5% | 46.5% | 51.0% | 49.0% | 53.5% | 52.0% | 51.0% |
| grpo-v3-binary | 37.5% | 41.0% | 45.0% | 46.0% | 47.0% | 47.5% | 50.5% | 51.0% | 56.0% | 54.5% | 52.0% |

**A KL penalty alone does not stabilise training.** grpo-v1-kl learns fastest at first (44.5% at
step 10), but with the constant, higher lr it still degrades: the rollback alarm fired four times,
policy entropy fell from 0.10 to 0.02 and episodes shrank from ~500 to ~200 tokens, and dev accuracy
dropped to 37% by step 70. The lr schedule and the other grpo-v3 changes are what made the long run
possible.

**Reward shaping is not needed.** grpo-v3's reward is `correct + 0.1 × submitted − 0.01 × turns`;
grpo-v3-binary drops both extra terms. The bonus helps early (at step 10 the binary run submits
only 78% of the time, against 86%), but the binary run catches up by step 70. On the full dev set:

| Full BIRD dev (1,533 questions, thinking off) | Execution accuracy | Simple / Moderate / Challenging | Submit rate | Turns |
|---|---|---|---|---|
| grpo-v3, step 110 (shaped reward) | 46.9% ± 2.5 | 55.1% / 36.0% / 29.0% | 88% | 6.0 |
| **grpo-v3-binary, step 110** | **47.9% ± 2.5** | 55.6% / 36.6% / 34.7% | 89% | 6.1 |
| grpo-v3-binary, step 130 | 47.1% | 55.6% / 36.0% / 28.5% | 88% | 6.1 |

- **Same accuracy.** Binary step 110 fixes 130 of grpo-v3's questions and breaks 114 (p = 0.34);
  against the untrained 4B it fixes 330 and breaks 78 (p ≈ 10⁻³⁷), and it ties the 32B with thinking
  off (205 vs 194, p = 0.62).
- **The per-turn penalty did not make the agent shorter**: both runs average ~6 turns.
- **Conclusion:** the simple execution reward is enough; the gains come from the optimisation
  guards, not from shaping the reward. grpo-v3 stays the released checkpoint, since the two are
  statistically equal.

### Untrained baselines: BIRD dev (fixed random sample of 200 questions, seed 42)

| Model | Execution accuracy | Simple / Moderate / Challenging | Submit rate | Turns | Tokens / question |
|---|---|---|---|---|---|
| **Qwen3-4B** (untrained; vLLM on DTU HPC, A100) | **44.0% ± 7** | 54.9% / 27.9% / 23.5% | 85% | 5.3 | 9.4k |
| Qwen3-32B-AWQ (untrained, 8× larger; A40 / L40S) | 54.0% ± 7 | 60.7% / 45.9% / 35.3% | 97% | 4.3 | 6.7k |
| Qwen3-4B, thinking off (the RL starting point) | 32.5% ± 6 | 41.0% / 16.4% / 29.4% | 74% | 7.0 | 8.5k (326 generated) |

The 32B model gets 31 questions right that the 4B misses, and the 4B gets 11 that the 32B misses;
81 of the 200 neither solves. **Target for RL: close the 10-point gap with the 4B model.**

RL trains with Qwen3's thinking turned off: the model then writes ~13× fewer tokens per question
(326 vs ~4,200) and answers ~9× faster, which makes rollouts affordable, but it scores 11.5
points lower, mostly because it runs out of turns (24% of questions) instead of submitting.
**The trained model is compared with this 32.5%, and the stretch goal is to pass the thinking
4B (44%) without thinking.**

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
- [x] **Phase 1b** (W1–2): BIRD dev baselines on the same 200 questions: Qwen3-4B 44.0%, Qwen3-32B 54.0%
- [x] **Phase 2** (W3–6): GRPO training on DTU HPC (own GRPO loop: vLLM rollouts + LoRA on one GPU): stable run 31.4% → 46.9% on full dev, ties Qwen3-32B (thinking off); ablations: KL alone does not stabilise, reward shaping not needed
- [x] **Phase 3** (W7–8): agent API with streaming, chat UI, SQL sandbox service; Kubernetes (local kind cluster: network policies, restricted pods, read-only data; model on DTU HPC, GPU manifest for in-cluster vLLM)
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

### Agent API

```bash
make api            # http://localhost:8080; models and databases: see api/config.py
curl -N localhost:8080/api/ask/stream -H 'Content-Type: application/json' \
  -d '{"question": "How many customers are from Denmark?", "db_id": "shop", "model": "grpo-v3"}'
```

The API runs the same agent loop, tools and read-only sandbox as the evaluation, streams every
model turn and tool result, then the submitted SQL and its result table (first 200 rows).
Open http://localhost:8080 for the chat UI (`ui/`, plain HTML/JS, no build step): pick a model and
a database, try an example question or type your own, and watch each step of the agent; example
questions are also checked against their reference SQL.

With the SQL sandbox as a separate service (as in the Kubernetes deployment), the API holds no
database files and sends every query to the sandbox; the agent's tools return exactly the same
text either way (tested):

```bash
make sandbox                                                  # :8090, the databases
SQL_AGENT_SANDBOX_URL=http://localhost:8090 make api          # :8080, no database access of its own
```

The sandbox only accepts one `SELECT`/`WITH` statement, opens the files read-only, lets the query
perform read operations only (SQLite authorizer: no `PRAGMA` functions, no extensions), and limits
time per query, SQLite memory, rows returned, SQL length and concurrent queries.

To use the trained model, serve it on DTU HPC and tunnel it to `localhost:8000`:

```bash
LORA=grpo-v3/adapters/step_110 WALLTIME=08:00 bash scripts/hpc.sh serve   # grpo-v3 + base Qwen3-4B
bash scripts/hpc.sh race && bash scripts/hpc.sh tunnel
make api
```

### Kubernetes (local, free: kind in Colima)

```
 Mac :8080 ──► agent-api ×2 ──────────► sandbox ×2 ──► BIRD databases (read-only volume)
               (no database files)  │    (no network access at all)
                                    └──► model:8000 ──► vLLM on DTU HPC (SSH tunnel)
                                                        or gpu/vllm.yaml on a GPU cluster
```

```bash
brew install colima docker docker-buildx kind kubectl
bash scripts/k8s.sh up       # VM + cluster, build and load both images, deploy: http://localhost:8080
bash scripts/k8s.sh check    # the security checks below
bash scripts/k8s.sh down     # delete the cluster (STOP_VM=1 also stops the VM)
```

[`deploy/k8s/`](deploy/k8s): two Deployments with probes and CPU/memory limits, a ConfigMap with
the models, a read-only volume with the data, and the model as a Service, which points at the
HPC tunnel on the laptop (no GPU) and at an in-cluster vLLM ([`gpu/vllm.yaml`](deploy/k8s/gpu/vllm.yaml))
on a GPU cluster, without changing anything else. The images ([`deploy/docker/Dockerfile`](deploy/docker/Dockerfile))
hold only code, with every dependency pinned.

The model's SQL is contained by several layers, each checked by `scripts/k8s.sh check` on the
running cluster:

| Layer | Check on the cluster |
|---|---|
| network policy: deny all, then only agent-api → sandbox:8090 and → model | the sandbox reaches nothing (not the model, not the internet); other pods cannot reach the sandbox; the API cannot reach the internet |
| Pod Security `restricted` on the namespace | pods run as uid 10001, no privilege escalation, all capabilities dropped |
| read-only root filesystem, data volume mounted read-only | writing to the databases or the image fails |
| sandbox service: one SELECT/WITH, SQLite authorizer, time/memory/row limits | `DELETE FROM superhero` → "Only SELECT / WITH queries are allowed." |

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
| `sql_agent/env.py` | the agent's tools; their SQL runs on an executor (`sql_agent/executor.py`): a local file, or the sandbox service |
| `sql_agent/reward.py` | execution-match reward + shaped RL reward |
| `sql_agent/agent.py` | provider-agnostic multi-turn agent loop |
| `sql_agent/backends/` | Claude (Anthropic SDK) and OpenAI-compatible (vLLM / Ollama) backends |
| `eval/run_eval.py` | benchmark runner: accuracy, turns, tokens, failure modes |
| `ui/` | chat UI served by the API: model and database pickers, live step timeline, final SQL and result table |
| `sandbox/` | SQL sandbox service: the only component with the databases; runs the model's SQL read-only, with time, memory, row and concurrency limits |
| `api/` | agent API (FastAPI): models, databases, `/api/ask` and `/api/ask/stream` (each agent step as a Server-Sent Event) |
| `training/` | GRPO: token-level rollouts with the same agent loop, group advantages, LoRA trainer |
| `deploy/k8s/`, `deploy/docker/` | Kubernetes manifests and the two container images (`scripts/k8s.sh` runs them locally) |
| `data/toy/` | small deterministic test database |

## Data

- **BIRD** dev set (CC BY-SA 4.0), downloaded with `make bird`
- **Toy shop DB**: generated by `scripts/make_toy_db.py` for tests and quick local runs
