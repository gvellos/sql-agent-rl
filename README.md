# SQL Agent RL

**A small open language model that answers questions about your data by exploring the tables and writing and
testing SQL: trained with reinforcement learning on one GPU, evaluated on 1,500+ benchmark questions, and shipped as
an app with a sandboxed Kubernetes deployment.**

[![tests](https://github.com/gvellos/sql-agent-rl/actions/workflows/tests.yml/badge.svg)](https://github.com/gvellos/sql-agent-rl/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Model: Qwen3.5-4B](https://img.shields.io/badge/model-Qwen3.5--4B-green)
![RL: GRPO](https://img.shields.io/badge/RL-GRPO-orange)

**[Report](docs/report.md)** · [Detailed results](docs/results.md) · [Guide](docs/guide.md)

<p align="center"><img src="docs/app.png" alt="The app answering a question about Statistics Denmark's population file" width="880"></p>
<p align="center"><sub>Statistics Denmark's population file, imported as exported. The user fixed an earlier answer and saved it as
correct; this similar question gets it as an example and comes out right. 2 of 3 attempts agree, so the app asks to check the SQL.</sub></p>

## Highlights

- **Reinforcement learning from scratch.** An own GRPO training loop (vLLM rollouts, LoRA, one GPU) takes Qwen3-4B
  from **31.4% to 46.9%** on the BIRD benchmark's 11 unseen databases, level with the 8× larger Qwen3-32B.
- **Stable training.** Diagnosed a collapsing first run and fixed it with a KL penalty, Dr. GRPO advantages,
  dynamic sampling and automatic rollback on gradient alarms.
- **Evaluation you can trust.** Full dev set (1,533 questions), paired sign tests, a classification of every
  failure, BIRD's revised dev set, and a fresh test written before the features saw its data.
- **Model-agnostic by design.** When a newer base model (Qwen3.5-4B) beat the trained one, the same evaluation
  measured it in an afternoon and the app switched: **63.9%** with the schema and 5 voting attempts.
- **Built for real files.** Import CSV, Excel or SQLite; notes drafted from the data and queries saved as correct
  raise accuracy from **67% to 90%** on public files (**47% → 76%** on the fresh test).
- **Production concerns.** Streaming API, read-only SQL sandbox, network policies, non-root pods, CI on every push.

## Results

| BIRD dev, 1,533 questions | Accuracy |
|---|---|
| Qwen3-4B, untrained | 31.4% |
| **Qwen3-4B + GRPO (this project)** | **46.9%** |
| Qwen3-32B, untrained (8× larger), same mode | 47.2% |
| Qwen3-4B + GRPO, schema shown + 5 attempts voting | 56.0% |
| **Qwen3.5-4B, schema shown + 5 attempts voting (the app's setup)** | **63.9%** |

<p align="center"><img src="docs/real-files.svg" alt="Accuracy on real files with suggested notes and saved queries" width="760"></p>

On your own files, **context matters more than the model**: the two lines are 97 questions on 7 public datasets,
and 38 fresh questions on 4 new files. When 5 attempts agree, the answer is right **85%** of the time, so the app
shows how far they agree, along with the SQL. More in the [report](docs/report.md) and the
[detailed results](docs/results.md).

## How it works

```
 Question ─► LLM agent ─► list_tables · describe_table · run_sql · submit_answer
                 ▲                          │
                 └─── results / errors ◄────┘     read-only SQL sandbox, 10 turns

 Training: 8 attempts per question ─► reward: same rows as the reference ─► GRPO
 App:      notes + similar saved queries with each question; 1-5 attempts vote
```

The same environment, tools and turn limit are used for baselines, evaluation and RL rollouts, so every model
is compared under identical conditions.

## Quickstart

```bash
python3.12 -m venv .venv && source .venv/bin/activate
make setup && make test     # 121 tests, no model needed
make api                    # the app on http://localhost:8080
```

The app needs an OpenAI-compatible model server: Qwen3.5-4B on a GPU with vLLM (DTU HPC:
`bash scripts/hpc.sh serve-app`), or a local model with Ollama. See the [guide](docs/guide.md) for the
evaluation, training, API and Kubernetes commands.

## Tech stack

**ML:** PyTorch, Transformers, PEFT (LoRA), vLLM, own GRPO trainer · **Models:** Qwen3-4B, Qwen3.5-4B, Qwen3-32B ·
**Backend:** Python 3.12, FastAPI, Server-Sent Events, SQLite · **Frontend:** plain HTML, CSS and JavaScript ·
**Infrastructure:** Docker, Kubernetes (kind), network policies, DTU HPC (LSF batch jobs), GitHub Actions

## Project structure

```
sql_agent/   agent loop, tools, reward, voting, import, suggested notes, saved queries
training/    GRPO: rollouts, advantages, stability guards, LoRA trainer
eval/        benchmark runner, reports, failure analysis
api/, ui/    FastAPI service and web app
sandbox/     SQL sandbox service (in Kubernetes, the only part with database access)
deploy/      Dockerfiles and Kubernetes manifests
scripts/     HPC jobs, test-set builders, charts
docs/        report, detailed results, guide
```

## Roadmap

- [x] Agent, evaluation, GRPO training, ablations
- [x] App: own files, suggested notes, saved queries, voting; sandboxed Kubernetes deployment
- [x] Real-world and fresh test sets; write-up
- [ ] Train again from Qwen3.5-4B, with a reward that rejects typed-in answers
- [ ] Promotion gate: a new model replaces the served one only if it is significantly better (MLflow)
- [ ] Ask a clarifying question when the attempts disagree; route hard questions to a larger model

## Data and licences

BIRD dev set (CC BY-SA 4.0); the real-world tests are rebuilt from public sources (Statistics Denmark, Eurostat,
Our World in Data, USGS, Nobel Prize, and others) by the scripts in `scripts/`, with their licences listed there.

Made by [George Vellos](https://github.com/gvellos) at DTU.
