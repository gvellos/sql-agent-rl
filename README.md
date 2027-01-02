# SQL Agent RL

A **small open LLM trained with reinforcement learning (GRPO)** to answer questions about a database:
it explores the tables, tests its queries and submits SQL. With an app to ask questions about your
own CSV, Excel or SQLite files, and a **Kubernetes** deployment.

**[Read the report](docs/report.md)**: what worked, what didn't, and why the app ended up using a newer
untrained model.

| | Result |
|---|---|
| **GRPO on one GPU** | Qwen3-4B from 31.4% to **46.9%** on the full BIRD dev set (11 databases never seen in training), level with Qwen3-32B in the same mode. [Details](#grpo-training-full-bird-dev-1533-questions-scored-thinking-off) |
| **No more training** | Every table shown up front and 5 attempts voting: **56.0%**, level with the 32B thinking at length (54.3%). [Details](#gains-without-training) |
| **A newer base model** | Qwen3.5-4B, untrained: 55.3%, and **63.9%** with the schema and 5 attempts, ahead of everything trained here. **The app uses it.** [Details](#a-newer-base-model-qwen35-4b) |
| **Your own files** | Notes drafted from the data and queries the user saved as correct: **67% → 90%** on 97 questions about public files, **47% → 76%** on a fresh test written before the features saw its files. [Details](#notes-suggested-from-the-data-97-questions) |
| **When to trust it** | When 5 attempts agree, the answer is right **85%** of the time; the app shows the SQL and how far attempts agree. [Details](#when-to-trust-it) |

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
| *For reference: Qwen3.5-4B, untrained (newer base model, March 2026)* | *55.3% ± 2.5* | *63.2% / 44.0% / 41.0%* | *81%* | *6.7* | *600* |

- **A newer base model scores higher without training.** Qwen3.5-4B came out after this training and the app
  now uses it ([details](#a-newer-base-model-qwen35-4b)); the rows above measure what training adds to the
  same base model.
- **+15.5 points.** Paired with the untrained model, step 110 fixes 314 questions and breaks 77 (sign test p ≈ 10⁻³⁴).
- **About one point of that is selection.** Step 110 was chosen on 200 of these questions. On the other
  1,333 it scores 45.9%, against 31.2% untrained (+14.7) and 47.1% for the 32B (p = 0.42).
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
| Qwen3-32B-AWQ, untrained, thinking off | 47.2% ± 2.5 | 52.6% / 40.3% / 33.8% | 98% | 5.4 | 208 |
| Qwen3-32B-AWQ, untrained, thinking on | 54.3% ± 2.5 | 61.9% / 45.7% / 32.4% | 96% | 4.2 | 2,730 |

- **In the same fast mode, the trained 4B ties the 32B**: 198 questions only ours solves, 202 only the
  32B solves (p = 0.88). Before training the 4B was 15.7 points behind.
- **With long reasoning, the 32B leads by 7.4 points** (p ≈ 10⁻⁸), at 4.3× the generated tokens of our
  model and with an 8× larger model computing each token.
- **The models fail on different questions.** Picking whichever of ours and the thinking 32B is right
  would reach 63.4%, so sending hard questions to a larger model could pay off.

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
  hint), and neither more parameters nor longer reasoning removes them
  (some are also errors in BIRD's own reference answers, see below).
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

Two more runs, evaluated on the same 200 dev questions (thinking off). There is one run per setting, so
these show what happened in each run, not how often it would happen again:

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

**A KL penalty and rollback did not keep grpo-v1 stable.** grpo-v1-kl learns fastest at first (44.5% at
step 10), but with the constant, higher lr it still degrades: the rollback alarm fired four times,
policy entropy fell from 0.10 to 0.02 and episodes shrank from ~500 to ~200 tokens, and dev accuracy
dropped to 37% by step 70. grpo-v3, with the lower lr, its schedule and the other changes, ran to the
end; which of those changes matters most is not tested.

**The plain reward did as well as the shaped one.** grpo-v3's reward is `correct + 0.1 × submitted − 0.01 × turns`;
grpo-v3-binary drops both extra terms. The bonus helps early (at step 10 the binary run submits
only 78% of the time, against 86%), but the binary run catches up by step 70. On the full dev set:

| Full BIRD dev (1,533 questions, thinking off) | Execution accuracy | Simple / Moderate / Challenging | Submit rate | Turns |
|---|---|---|---|---|
| grpo-v3, step 110 (shaped reward) | 46.9% ± 2.5 | 55.1% / 36.0% / 29.0% | 88% | 6.0 |
| **grpo-v3-binary, step 110** | **47.9% ± 2.5** | 55.6% / 36.6% / 34.7% | 89% | 6.1 |
| grpo-v3-binary, step 130 | 47.1% | 55.6% / 36.0% / 28.5% | 88% | 6.1 |

- **No measurable difference.** Binary step 110 fixes 130 of grpo-v3's questions and breaks 114 (p = 0.34);
  against the untrained 4B it fixes 330 and breaks 78 (p ≈ 10⁻³⁷), and it ties the 32B with thinking
  off (205 vs 194, p = 0.62).
- **The per-turn penalty did not make the agent shorter**: both runs average ~6 turns.
- **Conclusion:** no sign that the two extra reward terms are needed. The difference is +1.0 point, and
  with one run each a real difference of a few points either way can't be ruled out. grpo-v3 stays
  the released checkpoint.

### Gains without training

The same trained model (grpo-v3-binary, step 110), full BIRD dev, thinking off. The untrained 4B shows how
much of each gain needs no training at all:

| Setup | 4B untrained | **4B + GRPO** | Generated tokens / question (ours) |
|---|---|---|---|
| as trained (10 turns, looks up the schema itself) | 31.4% | 47.9% | 597 |
| every table already listed and described (`--preload`) | 41.1% | 51.4% | 415 |
| + BIRD's column descriptions (`--describe`) | 41.5% | 49.0% | 374 |
| 15 turns instead of 10 | 33.6% | 48.9% | 647 |
| 5 attempts, vote on the result (`--attempts 5`) | | 52.9% | 2,959 |
| **every table + 5 attempts** | | **56.0%** | 2,047 |

- **Training taught more than looking up the schema.** Given the schema, the untrained model gains 10
  points, but the trained one stays 10 points ahead (51.4% vs 41.1%; 217 questions fixed, 59 broken).
- **Schema plus voting is the best setup**: +8.1 points over one attempt (p ≈ 10⁻¹¹), and 56.0% also on the
  1,333 questions not used to choose the checkpoint. It is above the 32B with thinking (54.3%; 185 vs 159,
  p = 0.18, so a tie), with a model 8× smaller and fewer generated tokens (2,047 vs 2,730).
- **Did not help:** column descriptions (lower than the schema alone) and more turns (+1.0, p = 0.29).
- **The app now uses the schema preload**, and voting with 3 or 5 attempts is one click.
- **Typed-in answers grow with the schema shown**: 26 in the best setup, 13 of them scored as correct
  (0.8 points), a reason to reject them in the reward of the next training run.

### On BIRD's revised dev set

BIRD's authors published a [revised dev set](https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106)
(2025-11-06): the same databases and question ids, with 182 questions, 378 hints and 451 reference queries
changed (`--data bird-1106`; 2 reference queries fail and are left out):

| | Original dev | Revised dev | Unchanged questions (919) | Changed questions (613) |
|---|---|---|---|---|
| 4B untrained | 31.5% | 30.4% | 35.4% → 35.7% | 25.6% → 22.3% |
| 4B + GRPO, one attempt | 47.9% | 46.1% | 53.6% → 52.7% | 39.3% → 36.2% |
| 4B + GRPO, schema + 5 attempts | 56.0% | 54.0% | 61.7% → 61.3% | 47.5% → 43.1% |

- **The conclusions hold**: training adds 15.7 points (325 questions fixed, 84 broken), schema + voting
  another 7.9 (p ≈ 10⁻¹¹), and 5 agreeing attempts are right 80% of the time.
- **Scores drop by about 2 points, all on the changed questions**, which were often rewritten to be harder.
  Fixing the reference answers did not reveal answers of ours that had been marked wrong unfairly.
- For orientation, BIRD's own baselines on this set range from 36.7% (Llama-3.1-8B) and 49.2%
  (Qwen2.5-Coder-7B) to 69.0% (Gemini 3 Pro). Their setup is not described there and probably shows the
  full schema in the prompt, so these are not like-for-like comparisons.

### On public data imported like your own files

34 questions on three public datasets, imported with the app's importer and asked with **no hints**, as a
person would ask them (`python scripts/make_realworld.py`, then `--data realworld`):
Our World in Data CO2 emissions (one table, 79 columns), the Chinook music shop (11 tables) and Danish hourly
electricity prices for 2024 (Energinet). Each question is ~3 points, so only large differences count.
(The test has since grown to 97 questions on 7 datasets: [below](#notes-suggested-from-the-data-97-questions).)

| | Exact answer | Right answer, extra columns allowed |
|---|---|---|
| 4B untrained | 41% (14) | 59% (20) |
| **4B + GRPO, one attempt** | **65% (22)** | **74% (25)** |
| 4B + GRPO, schema shown | 59% (20) | 68% (23) |
| 4B + GRPO, schema + 5 attempts | 56% (19) | 65% (22) |

- **Training carries over to new kinds of data**: 22 against 14 questions (music shop 9/12, electricity 8/10).
- **Schema and voting did not help here**, unlike on BIRD; with 34 questions that is within noise.
- **The main failure is data the model can't know about.** The CO2 table mixes countries with rows such as
  "World" and "High-income countries"; the model sums or ranks all of them (5 of its 12 misses), and it
  takes "30 billion tonnes" literally where the column is in million tonnes. A note in the app
  ("rows without iso_code are regions; co2 is in million tonnes") is exactly what these questions lack.
- **Agreement means less on unfamiliar data**: 5 of 5 attempts agreed on 76% of the questions but were right
  only 65% of the time (80% on BIRD), because the same misunderstanding repeats in every attempt.
- **Notes help.** With one short note per dataset, as its owner would write it in the app, the trained model
  answers 24 instead of 22, and 9 instead of 5 of the 12 CO2 questions ([next section](#a-newer-base-model-qwen35-4b)).

### A newer base model: Qwen3.5-4B

[Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) came out in March 2026 (Apache 2.0), after this project
chose Qwen3-4B. Untrained, in exactly the same setup (tools only, thinking off, 10 turns; served with vLLM 0.34,
`--tool-call-parser qwen3_coder --language-model-only`):

| Full BIRD dev (1,533 questions) | Qwen3-4B untrained | Qwen3-4B + our GRPO | **Qwen3.5-4B untrained** |
|---|---|---|---|
| looks up the schema itself | 31.4% | 47.9% | **55.3%** |
| every table shown (`--preload`) | 41.1% | 51.4% | **58.3%** |
| every table + 5 attempts (`--attempts 5`) | | 56.0% | **63.9%** |

- **It beats everything trained here.** +7.4 points over our model (244 questions won, 130 lost, p ≈ 10⁻⁸),
  +6.9 with the schema shown. With the schema and one attempt it is also ahead of our best setup with
  5 attempts (58.3% vs 56.0%; 191 vs 155, p = 0.06) at a third of the generated tokens (646 vs 2,047), and ahead
  of Qwen3-32B thinking (54.3%, p < 0.001). It leads at every difficulty (simple 65.4%, moderate 49.4%,
  challenging 41.7%, against 58.9%, 40.3% and 38.9%; schema shown).
- **Five attempts add 5.6 points**: 63.9% against 58.3% with one (118 questions won, 32 lost, p < 10⁻¹²), and
  8 points over our best setup (228 won, 106 lost). Simple 69.1%, moderate 56.3%, challenging 55.6%. It costs
  five times the work: 3,378 generated tokens per question instead of 646. That is close to what
  [sqrl-4b](https://huggingface.co/feyninc/sqrl-4b), a trained Qwen3.5-4B, reports in one attempt (64.6%).
- **It barely types in answers**: 2 with the schema shown, against 30 for our trained model.
- **The real-world questions agree.** With and without one note per dataset, the facts its owner would write in
  the app's notes (`NOTES` in [`scripts/make_realworld.py`](scripts/make_realworld.py), `--data realworld-notes`),
  such as "rows with an empty iso_code are regions; co2 is in million tonnes":

  | 34 questions on public data | Exact answer | With the owner's notes |
  |---|---|---|
  | Qwen3-4B untrained | 14 | 13 |
  | Qwen3-4B + our GRPO | 22 | 24 |
  | **Qwen3.5-4B untrained** | **24** | **28** |

  The notes were written after seeing the failures above, so they flatter a little; and with 34 questions
  none of these differences is significant on its own (p = 0.3–0.7). They point the same way as BIRD.
- **What it means:** better base models arrive faster than one GPU can train. What carries over is the
  evaluation: the same jobs measured the new model in an afternoon. A next training run would start from
  Qwen3.5-4B: [sqrl-4b](https://huggingface.co/feyninc/sqrl-4b), Qwen3.5-4B trained on a larger model's
  episodes and then with RL, reports 64.6% in one attempt and 68.8% with 8 votes (schema in the prompt).

### Notes suggested from the data (97 questions)

Most misses on real files come from things only the data shows: rows that are totals of the others, codes, one
column per month. So the app now drafts notes from the data itself ([`sql_agent/profile.py`](sql_agent/profile.py),
the **Suggest from the data** button): values that hold totals or groups, checked against the numbers (a "total"
row must be larger than the others), code columns that are empty for group rows, the values of short code lists,
one column per period, numbers kept as text (`'45 år'`), mostly empty columns, and title lines the importer skipped.
It states only what the data shows; units and the meaning of codes are left for the user to add.

To measure it, the real-world test grew from 34 to **97 questions on 7 datasets**, adding files as people get
them: Statistics Denmark's population table as exported (CSV, Danish labels, totals mixed in with the rows), its
new-car registrations as exported (Excel with title lines, labels written once per group, one column per month),
the Titanic passenger list (codes) and the WRI Global Power Plant Database (country codes, units, one column per
year). 6 questions are in Danish. Qwen3.5-4B, the app's model, schema shown as in the app, one attempt:

| 97 questions | Exact answer | Extra columns allowed | Statistics Denmark (31 questions) |
|---|---|---|---|
| No notes | 67% (65) | 70% (68) | 12 |
| **Notes suggested from the data** | **80% (78)** | 82% (80) | **20** |
| Notes written by the data's owner | 77% (75) | 84% (81) | 19 |
| **Both, as in the app after accepting the suggestions and adding your own** | **85% (82)** | **87% (84)** | **21** |

- **Suggested notes help as much as hand-written ones**: +13 questions over no notes (14 won, 1 lost, p = 0.001);
  the owner's notes +10 (p = 0.04); the two are level (p = 0.58). They help most where the layout is unusual:
  the Statistics Denmark files go from 12 to 20 of 31.
- **Together they do best**: 82 of 97, +17 over no notes (18 won, 1 lost, p < 0.001), and all 12 CO2 questions
  (the owner's notes add the unit, the suggestions which rows are groups). Over suggested notes alone that is
  +4 (7 won, 3 lost), too few to be sure (p = 0.34).
- **What is left**: totals in a second column (the model handles "all areas" but forgets that `KØN` has an
  "I alt" row too, so it counts everyone twice), running out of turns on the 191-column Excel table, integer
  division, and units, which only the user can add ("30 billion tonnes" where the column is in million tonnes).
- **Caveats.** The suggester was written while looking at these files, and its rules were tightened against
  false alarms on them and on BIRD; the rules are general (totals, groups, codes, periods), but a fresh set of
  files would be a fairer test. The owner's notes for the four new datasets were written before any model was run
  on them, and the questions before the suggester existed.
- **The test found three bugs in the importer**, now fixed: Statistics Denmark's Excel exports were refused (title
  lines above the header), Excel files could not be uploaded through the app at all (the upload is saved without
  `.xlsx`, which openpyxl refuses), and a title line with a comma could make a `;`-separated CSV be read with `,`.

### Saved queries as examples

When an answer is right, or the user has corrected it, **Save as correct** keeps the question and its SQL. With
every later question, the three saved ones that share the most (rare) words with it go into the hint as examples
([`sql_agent/saved.py`](sql_agent/saved.py)); no embedding model, just word overlap within one database.

Measured on the same 97 questions, as if the user had saved the right SQL of every *other* question on the same
database (about a dozen each; `--data realworld-saved`, `-autosaved`, `-bothsaved`). Qwen3.5-4B, schema shown,
one attempt:

| 97 questions | Without saved queries | **With saved queries** | Statistics Denmark (31), with |
|---|---|---|---|
| No notes | 65 | **75** (19 won, 9 lost, p = 0.09) | 19 |
| Suggested notes | 78 | **87** (11 won, 2 lost, p = 0.02) | 25 |
| Both kinds of notes | 82 | **87** (9 won, 4 lost, p = 0.27) | 25 |

- **Saved queries and suggested notes add up**: 87 of 97 (90%), against 65 with neither (24 won, 2 lost,
  p < 0.001), and 25 of the 31 Statistics Denmark questions against 12. With suggested notes, the owner's
  notes add nothing more here: saved queries already show the unit and which rows to leave out.
- **The model learns from them, it doesn't copy them**: run as they are, the closest saved query is never the right
  answer, and one of the three shown is right for only 1 of the 97 questions. They show how this data is asked:
  which rows are totals, how to turn month columns into a sum, how dates are written. The model also runs out of
  turns less often (4 of 97 instead of 6–8) and writes a little less (about 630 tokens per question, not 650–815).
- **Caveats.** Here the saved questions were written by the same person as the test questions, about the same
  tables, and about a dozen are saved per database; with fewer, or less similar ones, expect less. A wrong query
  saved as correct would be repeated, so the app lists saved queries where they can be removed.

### A fresh test (38 questions, written first)

The two results above were measured on files the features were built around. So a fresh test
([`scripts/make_fresh.py`](scripts/make_fresh.py), `--data fresh*`): four new files from four new publishers, each
awkward in its own way. Statistics Denmark's deaths by cause, age and sex (totals in all three columns), Eurostat's
tourist nights as downloaded (five codes in one column, a column per month, estimates written as `16736709 e`),
the USGS list of 2025 earthquakes (UTC times as text, a landslide among them) and the Nobel laureates (one row per
prize, not per person; `0000-00-00` for still alive). **In this order:** the questions and their answers, the
owner's notes, and 16 saved queries written as a user's own earlier questions (not the test questions, and none of
them right if copied as it is) were all written first; then the suggester ran on these files for the first time,
unchanged, and then the model. Qwen3.5-4B, schema shown, one attempt:

| 38 questions | Without saved queries | With saved queries |
|---|---|---|
| No notes | 18 (47%) | **27 (71%)**: 11 won, 2 lost, p = 0.02 |
| Notes suggested from the data | 24 (63%): 8 won, 2 lost, p = 0.11 | **29 (76%)**: against no help, 13 won, 2 lost, p = 0.007 |
| Notes written by the data's owner | 21 (55%) | |
| Both kinds of notes | 22 (58%) | 25 (66%) |

- **The direction holds on data nobody tuned for**: suggested notes and saved queries together go from 18 to 29
  of 38, and the two Statistics Denmark/Eurostat files from 4 to 13 of 19. The test is harder than the 97
  questions (47% with no help, against 67%), and with 38 questions only the larger gains are clearly real.
- **Saved queries help most**, as before (+9, p = 0.02): the model copies how earlier questions were asked of
  this table, such as which rows are totals and how to add up month columns.
- **The suggester has gaps on new layouts**: it found the totals in all three columns of the deaths table, the text
  timestamps and the landslide, but said nothing about the Eurostat file: its month columns are written
  `_2025_07`, which it doesn't know (only `2025M07`), and the estimates (`16736709 e`) are 3 of 27 values in their
  columns, too few to be noted. It was left unchanged for this test.
- **Longer notes are not always better here**: with the owner's notes the model explored more and ran out of turns
  on 9 of 38 questions (5 with none), so it gained less than on the 97 questions.
- **What still fails** is mostly totals in several columns: told in a note that `ÅRSAG`, `ALDER` and `KØN` each
  have a total row, the model still sums over all of them, or takes `I ALT` when asked about one cause without
  looking up the cause names. Only the deaths table stays low (4–5 of 10 at best).

### When to trust it

Ask several times, run every submitted query, and keep the result most attempts agree on
([`sql_agent/vote.py`](sql_agent/vote.py)). How many agree says a lot about whether the answer is right.
Measured as in the app: Qwen3.5-4B, schema shown, asked 5 times (`--attempts 5`), full BIRD dev:

| Attempts that agree | Share of questions | Answer is right |
|---|---|---|
| 5 of 5 | 47% | **85%** |
| 4 of 5 | 16% | 67% |
| 3 of 5 | 15% | 46% |
| 2 of 5 | 11% | 38% |
| 1 of 5 | 9% | 27% |
| no answer | 2% | 0% |

- **Voting helps:** 63.9%, against 58.3% with one attempt.
- **The same pattern held for our trained model**, a little weaker: asked 5 times, 5 of 5 agreed on 46% of
  questions and were then right 79% of the time; 4 of 5: 56%; 3: 41%; 2: 22%; 1: 5%. Five trained
  checkpoints voting (`python -m eval.vote_runs`): 52.4% against 47.9% for the best one alone, and 76% right
  when all five agree.
- **Even full agreement is wrong about one time in seven**, and more often on unfamiliar data
  ([above](#on-public-data-imported-like-your-own-files)). Read the SQL before relying on a number.

### Compared with published work

The closest published system is [TRUST-SQL](https://arxiv.org/abs/2603.16448): also Qwen3-4B, and also no
schema in the prompt, only tools to look it up. BIRD dev, one attempt per question:

| | Untrained | RL only | Supervised training, then RL |
|---|---|---|---|
| TRUST-SQL-4B | 29.3% | 59.9% | **64.9%** |
| This project | 31.4% | 46.9% | not tried |

Both start from about the same place, and **this project is well behind: 13 points with RL only, 18 against
their full method.** Their RL stage used 8 GPUs for 60 hours (here: one GPU, ~12.5 hours), after a
supervised stage on 16 GPUs, and answers with up to 15 turns instead of 10. The authors also warn
that their RL-only model mostly reads the whole schema in its first turn. That suggests the cheapest
thing to try here: show the model the schema from the start.

### Known weaknesses of these numbers

- **Typed-in answers.** The reward only compares results, so a query like `SELECT 83.0 / 150`, with numbers
  the model read earlier, can count as correct. Training made this more common: 2 answers before, 24 after
  (grpo-v3 step 110), 9 of them scored as correct (0.6 points). The app sends such an answer back once and
  marks it if it stays; the evaluation now counts them.
- **BIRD has errors.** [One audit](https://arxiv.org/abs/2601.08778) found mistakes in 52.8% of BIRD Mini-Dev. The
  authors of BIRD have published a [revised dev set](https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106);
  these results use the original one.
- **Your data is not BIRD.** BIRD questions come with a hint that explains codes and formulas. In the app,
  that is what the notes are for.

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

Done:

- [x] **Agent and evaluation**: read-only SQL environment, tools, execution-match reward, agent loop, baselines
- [x] **GRPO training** on DTU HPC with an own training loop (vLLM rollouts + LoRA on one GPU), ablations
- [x] **Serving**: agent API with streaming, chat UI, SQL sandbox service, local Kubernetes cluster
- [x] **Your own data**: CSV / Excel / SQLite import, notes for the model, several attempts with a vote, editable SQL
- [x] **The best free small model in the app**: Qwen3.5-4B, untrained, beats our trained model
  ([details](#a-newer-base-model-qwen35-4b))

Next, in this order:

- [x] **1. Cheap gains** (no training): schema from the start and voting, 47.9% → 56.0%
  ([details](#gains-without-training))
- [x] **2. A fairer test**: the revised BIRD dev set ([54.0%](#on-birds-revised-dev-set)) and 34 questions on
  public data ([65%](#on-public-data-imported-like-your-own-files))
- [ ] **3. Help the user give context and judge answers**, what decides accuracy on real data:
  - [x] notes suggested from the data: 67% → 80% on 97 questions about public files, 85% with the user's own
    ([details](#notes-suggested-from-the-data-97-questions))
  - [x] saved queries as examples for similar questions: 78 → 87 of 97 with suggested notes
    ([details](#saved-queries-as-examples))
  - [x] a fresh test written before the features saw its files: 47% → 76% with both
    ([details](#a-fresh-test-38-questions-written-first))
  - [ ] ask a clarifying question when the attempts disagree
- [ ] **4. Model registry with a promotion gate**: every new model gets the same evaluation jobs, and replaces
  the served one only if it is significantly better (MLflow), as Qwen3.5-4B replaced our model by hand
- [ ] **5. Train again, from Qwen3.5-4B** (not grpo-v4 on Qwen3-4B, which a newer untrained model beats):
  supervised training first, then RL with a reward that rejects typed-in answers, aimed at what the base
  model lacks, such as asking when unsure or data without hints
- [ ] **6. Small/large router**: answer with the 4B; when its attempts disagree, ask a larger model
  (with our trained 4B, picking whichever of it and the thinking 32B is right would reach 63.4%)
- [ ] **7. Daily use**: saved questions, follow-up questions, simple charts; optionally run on a laptop (GGUF)
- [ ] **8. Safety**: prompt-injection tests (malicious text in database rows), guardrails
- [ ] **9. Write-up and demo video**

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

### Ask questions about your own files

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
   three saved ones most like it go to the model as examples ([`sql_agent/saved.py`](sql_agent/saved.py)), and the
   page says which. Saved queries are listed next to the notes, where you can remove them.

Queries are read-only. Your files stay on your machine, but the model sees your question, notes, saved queries,
table and column names and the rows it looks up, so **with the model on the HPC, those go there**. This needs
a running model: see "Which model the app uses" below.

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

#### Which model the app uses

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
