# Teaching a small model to query databases, and what made it useful

*George Vellos · January 2027 · code and every number: [github.com/gvellos/sql-agent-rl](https://github.com/gvellos/sql-agent-rl)*

This project set out to train a small open language model, with reinforcement learning on one GPU, to answer
questions about a database: look at the tables, write and test SQL, and submit an answer. Training worked. But
the largest gains came from elsewhere: a newer base model beat everything trained here, and on real files,
context the app gathers from the data and from the user mattered more than the model.

## Summary

- **Training works on one GPU.** GRPO lifts Qwen3-4B from **31.4% to 46.9%** on the full BIRD dev set
  (1,533 questions, 11 databases never seen in training), level with the 8× larger Qwen3-32B in the same mode.
- **Cheap changes add as much again.** Showing the model every table up front and voting over 5 attempts raise the
  trained model to **56.0%**, level with the 32B thinking at length.
- **A newer base model beat it, untrained.** Qwen3.5-4B, released after the training, gets 55.3% in the same setup
  and **63.9%** with the schema and 5 attempts. The app uses it, and the evaluation made that switch an
  afternoon's work.
- **On real files, context beats the model.** Notes the app drafts from the data, plus queries the user saved as
  correct, raise accuracy from **67% to 90%** on 97 questions about public files, and from **47% to 76%** on a
  fresh test written before either feature saw its files.
- **Agreement is a usable trust signal.** When 5 attempts agree, the answer is right 85% of the time; when they
  split, less than half the time.

## 1. The task and how it is measured

The model works as an agent with four tools: `list_tables`, `describe_table`, `run_sql` (read-only, with time and
row limits) and `submit_answer`, for up to 10 turns. It gets no schema in its prompt unless noted; it has to look.

**BIRD** ([Li et al., 2023](https://bird-bench.github.io/)) is the benchmark: questions over real databases with a
reference SQL query each. A question counts as right when the submitted query returns the same set of rows as
the reference (*execution accuracy*). Training uses the ~70 training databases; all results are on the 11 dev
databases, which training never sees. Models are compared on the same questions with a paired sign test, because
two models at 47% can still solve quite different questions.

Everything ran on DTU's HPC cluster as batch jobs: vLLM serves the model on the GPU node and the evaluation runs
next to it, so a run keeps going when the laptop disconnects, and a new model can be measured the same day.

## 2. Training with GRPO

GRPO (group relative policy optimisation) asks the model 8 times per question, runs each attempt against the
database, and pushes the model towards the attempts that scored above their group's average. There is no value
network and no human labels: the reward is whether the answer was right.

![grpo-v3 training curves and dev accuracy per checkpoint](training-grpo-v3.svg)

**The first run collapsed.** grpo-v1 (constant learning rate 2e-5, no KL penalty) improved from 29% to 43.5% on
200 dev questions by step 80, then fell apart within a few steps: gradient spikes, episodes growing from ~240 to
~2,900 tokens, and reward dropping to zero as the model produced gibberish. **grpo-v3 added guards** and ran 171
steps (~12.5 hours on one L40S) without collapsing:

- a lower learning rate with warmup and cosine decay, and an adaptive KL penalty towards the base model;
- Dr. GRPO advantages (no division by the group's spread) and dynamic sampling: of 48 questions, train on the 16
  where the 8 attempts disagree, since the others carry no signal;
- an alarm on gradient norm and entropy that rolls back to the last checkpoint and halves the learning rate. It
  fired once (step 151) and the run recovered.

On the full dev set, grpo-v3 step 110 scores **46.9%** against 31.4% untrained: 314 questions fixed, 77 broken
(p ≈ 10⁻³⁴). It was picked on 200 of those questions; on the other 1,333 it gains 14.7 points, so selection
accounts for about one point. All 11 unseen databases improve, the least on those with cryptic codes
(`california_schools`, `financial`), where the answer depends on domain knowledge.

**Two ablations**, one run each, so they show what happened rather than how often it would:

- A KL penalty and rollback alone did not save the original recipe: grpo-v1-kl rolled back four times and still
  degraded. The lower, scheduled learning rate and the other changes of grpo-v3 mattered together.
- A plain right/wrong reward did as well as the shaped one (`correct + 0.1 × submitted − 0.01 × turns`): 47.9%
  against 46.9%, no measurable difference (p = 0.34).

**What RL fixed, and what it didn't.** Sorting every wrong answer by cause: running out of turns, extra columns and
wrong columns fell from 37.8% to 19.0% of all questions. The model learned to finish and to return only what was
asked. Wrong rows and wrong values stayed at about 30%, for every model including the thinking 32B: these are
mistakes in the question's logic (a filter, a join, a misread hint), and neither training nor size removed them.

## 3. Gains without training, and a newer model

![BIRD dev accuracy by model and setup](bird-accuracy.svg)

**Two changes need no training.** Listing and describing every table before the model starts (it saves turns) and
asking 5 times, keeping the result most attempts agree on, take the trained model from 47.9% to **56.0%**
(p ≈ 10⁻¹¹). That is level with Qwen3-32B thinking at length (54.3%, p = 0.18), with a model 8× smaller and fewer
generated tokens. Training still mattered: given the schema, the untrained model stays 10 points behind the
trained one.

**Then a newer base model arrived.** Qwen3.5-4B (March 2026) scores **55.3%** untrained in exactly the same setup,
+7.4 points over our trained model (244 questions won, 130 lost, p ≈ 10⁻⁸), **58.3%** with the schema shown and
**63.9%** with 5 attempts. For comparison, [TRUST-SQL](https://arxiv.org/abs/2603.16448), also a 4B model with tools
only, reports 64.9% after supervised training and RL on 8–16 GPUs.

The lesson I take from this: **on one GPU, better base models arrive faster than I can train**. What carried over
was the evaluation. The same jobs measured the new model in an afternoon, with paired tests against everything
before it, and the app switched to it. A next training run would start from Qwen3.5-4B.

## 4. Real files: context matters more than the model

BIRD gives a hint with every question. Someone's own spreadsheet comes with none, and files look like this:
statistics exported with title lines above the header, labels written once per group, a column per month, total
rows mixed in with the rows they add up, and codes only the owner knows. So the app imports CSV, Excel and SQLite
files into a database (reading decimal commas, dates and Statistics Denmark's layouts), and the project built a
second test from public files imported exactly that way: **97 questions on 7 datasets**, including Statistics
Denmark's population and car registrations, CO2 data, electricity prices, the Titanic list and a power plant
database. Six questions are in Danish.

The main failures were things only the data shows. Two features followed:

- **Notes suggested from the data** ([`profile.py`](../sql_agent/profile.py)): which rows hold totals or groups
  (checked against the numbers: a total row must be larger than the others), short code lists, columns that are one
  per period, numbers kept as text (`'45 år'`), mostly empty columns. It states only what the data shows; units
  and the meaning of codes are left for the user.
- **Saved queries** ([`saved.py`](../sql_agent/saved.py)): when an answer is right, or the user corrects it, *Save as
  correct* keeps it. With each new question, the three saved ones that share the most rare words with it go to the
  model as examples.

![Accuracy on real files with suggested notes and saved queries](real-files.svg)

On the 97 questions (Qwen3.5-4B, schema shown, one attempt), suggested notes raise accuracy from 67% to 80%
(14 won, 1 lost), as much as notes written by the data's owner, and saved queries take it to 90%. To simulate a
user who has checked a dozen questions, each question gets the right SQL of the *other* questions on its
database; run as they are, those would never have been the right answer.

**The fresh test.** The 97 questions were used while building both features, so they flatter them. So I wrote a
second test on four new files from four new publishers: Statistics Denmark's deaths by cause, age and sex (totals
in all three columns), Eurostat tourism nights as downloaded (five codes in one column, estimates written
`16736709 e`), the USGS 2025 earthquake list, and the Nobel laureates (one row per prize, not per person). The
questions, the owner's notes and 16 saved queries (a user's own earlier questions, not the test questions) were
written first; then the suggester ran on these files for the first time, unchanged.

The direction holds: **47% with no help, 63% with suggested notes, 76% with saved queries added** (against no help,
13 won, 2 lost, p = 0.007). The test is harder, and it exposed real gaps: the suggester said nothing about the
Eurostat file, and totals in several columns still defeat the model. Told that each of three columns has a total
row, it still sums over all of them.

A check for exactly that failure followed: when a query's result changes once the total rows are hidden, the model
is warned while it explores and sent back once when it submits. With no notes it takes the fresh test from 18 to
24–25 of 38 (no question lost, p ≈ 0.02); with notes or saved queries, which already say the same, it adds nothing
measurable ([details](results.md#a-check-on-total-rows)).

## 5. Knowing when to trust an answer

A single answer is wrong often enough that the app always shows the SQL. Voting gives a second signal:

![Share of right answers by how many of 5 attempts agree](agreement.svg)

When all 5 attempts return the same rows (47% of questions), the answer is right 85% of the time; when only 2 or
3 agree, less than half the time. The app shows this as "All 5 attempts agree" or "The attempts disagree: don't
rely on this answer". Agreement is weaker on unfamiliar data, because the same misunderstanding repeats in every
attempt: with the trained model on the first 34 real-world questions, full agreement was right 65% of the time,
against 80% on BIRD.

## 6. The app and its deployment

The app is a FastAPI service with a small web page: add a file, write or suggest notes, ask with 1, 3 or 5 attempts,
see the agent's steps stream in, correct and re-run the SQL, save it, download the result. Queries are read-only
at several levels.

A Kubernetes version (kind on a laptop) separates the agent API from a SQL sandbox service, and
`scripts/k8s.sh check` verifies on the running cluster that the layers hold: a network policy under which the
sandbox reaches nothing, pods running as a non-root user with no privileges, read-only filesystems and data, and a
sandbox that accepts one SELECT with time, memory and row limits. The model is a service pointing either at the HPC
or at an in-cluster vLLM on a GPU cluster.

## 7. Limitations

- **One run per training setting.** The ablations show what happened, not how reliably; differences of a few
  points could go either way.
- **BIRD has noise.** Some reference answers are wrong or ambiguous; the revised dev set (2025-11) changed 451
  reference queries, and scores there are about 2 points lower with the same conclusions.
- **The real-world tests are small and written by one person.** 97 and 38 questions; only the larger gains are
  clearly beyond chance. The saved queries in them are about the same tables as the questions, with about a dozen per
  database in the 97-question test and four in the fresh one.
- **The app is for one user on their own machine.** The Kubernetes version serves only the built-in databases, and
  with the model on the HPC, the user's questions, notes and the rows the model looks up leave the laptop.

## 8. What I would do next

1. **Train again, from Qwen3.5-4B**, with a reward that rejects answers typed in as constants, and aimed at what the
   base model lacks, such as totals in several columns and data without hints.
2. **A promotion gate:** every new model gets the same evaluation jobs and replaces the served one only if it is
   significantly better, instead of by hand.
3. **Ask when unsure:** when the attempts disagree, show the different readings and let the user choose.
4. **Route hard questions:** the trained 4B and the thinking 32B fail on different questions; choosing whichever is
   right would reach 63.4%, so disagreement could decide when to ask a larger model.

## Reproduce

```bash
make test                                             # 121 tests
bash scripts/hpc.sh login                             # DTU HPC; then, for example:
MODEL=Qwen/Qwen3.5-4B SERVED_NAME=qwen3.5-4b TOOL_PARSER=qwen3_coder VLLM_EXTRA=--language-model-only \
  DATA=fresh-autosaved NO_THINK=1 EXTRA=--preload bash scripts/hpc.sh eval
python scripts/make_realworld.py && python scripts/make_fresh.py   # rebuild the real-world tests
python scripts/make_report_charts.py                                # the charts in this report
```

Every table is in the [detailed results](results.md), and the commands for each number in the [guide](guide.md).
