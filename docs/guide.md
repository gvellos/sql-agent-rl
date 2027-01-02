# Guide: running, evaluating, serving

## Setup and evaluation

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

## Ask questions about your own files

```bash
make api            # then open http://localhost:8080
```

1. **Add a file**: drop a CSV, Excel or SQLite file on the page. It is copied into a database in
   `data/workspace/` (not in git). Dates, decimal commas (`1.249,50`) and codes with leading zeros are
   handled; anything ambiguous, like `03/04/2025` or `1,234`, stays as text, and the page says so. Tables
   laid out for reading, as statistics offices export them (title lines, a label written once per group,
   `..` for missing), are read too.
2. **Write notes** on what names and codes mean ("amount is in DKK; status 3 = cancelled"), or click
   **Suggest from the data** for a draft (totals mixed in with the rows, codes, one column per month) and
   add what the data can't tell, such as units. The model gets the notes with every question.
3. **Ask**, with 1, 3 or 5 attempts. The page shows the result, how many attempts agree, and the SQL, which
   you can correct and run again. Results download as CSV.
4. **Save as correct** when the SQL answers the question, yours or the model's. With every later question, the
   three saved ones most like it go to the model as examples ([`sql_agent/saved.py`](../sql_agent/saved.py)), and the
   page says which. Saved queries are listed next to the notes, where you can remove them.

Queries are read-only. Your files stay on your machine, but the model sees your question, notes, saved queries,
table and column names and the rows it looks up, so **with the model on the HPC, those go there**. This needs
a running model: see "Which model the app uses" below.

## Agent API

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

### Which model the app uses

The app uses **Qwen3.5-4B** (Apache 2.0, thinking off), not our own trained model. Released in March 2026,
after this project chose Qwen3-4B, it matches or beats our GRPO-trained model without any training of ours
(55.3% against 47.9% on BIRD dev, 58.3% against 51.4% with the schema shown, 63.9% against 56.0% with
5 attempts; 24 against 22 of the 34
real-world questions, 28 against 24 with notes). The app works with any OpenAI-compatible server, so the best free small model can be
swapped in as new ones appear; the training and evaluation code stay as the record of how to measure that.

Serve it on DTU HPC and tunnel it to `localhost:8000`:

```bash
bash scripts/hpc.sh login
bash scripts/hpc.sh serve-app                   # Qwen3.5-4B, first of three GPU queues to start
bash scripts/hpc.sh race && bash scripts/hpc.sh tunnel
make api
```

Our trained model instead (a LoRA adapter on Qwen3-4B, its own server):

```bash
LORA=grpo-v3-binary/adapters/step_110 WALLTIME=08:00 bash scripts/hpc.sh serve
SQL_AGENT_MODELS='{"grpo-v3": {"model": "grpo-v3-binary"}}' make api
```

## Kubernetes (local, free: kind in Colima)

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

[`deploy/k8s/`](../deploy/k8s): two Deployments with probes and CPU/memory limits, a ConfigMap with
the models, a read-only volume with the data, and the model as a Service, which points at the
HPC tunnel on the laptop (no GPU) and at an in-cluster vLLM ([`gpu/vllm.yaml`](../deploy/k8s/gpu/vllm.yaml))
on a GPU cluster, without changing anything else. The images ([`deploy/docker/Dockerfile`](../deploy/docker/Dockerfile))
hold only code, with every dependency pinned.

The model's SQL is contained by several layers, each checked by `scripts/k8s.sh check` on the
running cluster:

| Layer | Check on the cluster |
|---|---|
| network policy: deny all, then only agent-api → sandbox:8090 and → model | the sandbox reaches nothing (not the model, not the internet); other pods cannot reach the sandbox; the API cannot reach the internet |
| Pod Security `restricted` on the namespace | pods run as uid 10001, no privilege escalation, all capabilities dropped |
| read-only root filesystem, data volume mounted read-only | writing to the databases or the image fails |
| sandbox service: one SELECT/WITH, SQLite authorizer, time/memory/row limits | `DELETE FROM superhero` → "Only SELECT / WITH queries are allowed." |

## Looking at results

```bash
make report                                   # compare all models (latest run each), with 95% CIs
python -m eval.report failures qwen3          # wrong answers: gold vs agent SQL, stop reason
python -m eval.report trace qwen3 0           # full agent conversation for question #0
python -m eval.report compare llama3.2 qwen3  # which questions each model gets right
```

Each eval run writes `runs/eval/<run>/traces.jsonl` (full agent traces) and `summary.json`.

## Repo layout, file by file

| Path | Purpose |
|---|---|
| `sql_agent/env.py` | the agent's tools; their SQL runs on an executor (`sql_agent/executor.py`): a local file, or the sandbox service |
| `sql_agent/importer.py`, `sql_agent/workspace.py` | your own files: CSV / Excel / SQLite to a database, and the notes for the model |
| `sql_agent/profile.py`, `sql_agent/saved.py` | notes suggested from the data, and saved queries chosen as examples for a question |
| `sql_agent/vote.py` | several attempts, and the vote on their results |
| `sql_agent/reward.py` | execution-match reward + shaped RL reward |
| `sql_agent/agent.py` | provider-agnostic multi-turn agent loop |
| `sql_agent/backends/` | Claude (Anthropic SDK) and OpenAI-compatible (vLLM / Ollama) backends |
| `eval/run_eval.py` | benchmark runner: accuracy, turns, tokens, failure modes |
| `eval/vote_runs.py` | what voting would give, computed from finished runs |
| `ui/` | chat UI served by the API: model and database pickers, live step timeline, final SQL and result table |
| `sandbox/` | SQL sandbox service: the only component with the databases; runs the model's SQL read-only, with time, memory, row and concurrency limits |
| `api/` | agent API (FastAPI): models, databases, `/api/ask` and `/api/ask/stream` (each agent step as a Server-Sent Event) |
| `training/` | GRPO: token-level rollouts with the same agent loop, group advantages, LoRA trainer |
| `deploy/k8s/`, `deploy/docker/` | Kubernetes manifests and the two container images (`scripts/k8s.sh` runs them locally) |
| `data/toy/` | small deterministic test database |
| `scripts/make_realworld.py`, `scripts/make_fresh.py` | the real-world tests: public files imported like your own, questions and answers |
| `docs/report.md`, `scripts/make_report_charts.py` | the write-up, and the script that draws its charts |

## Data

- **BIRD** dev set (CC BY-SA 4.0), downloaded with `make bird`
- **Toy shop DB**: generated by `scripts/make_toy_db.py` for tests and quick local runs
