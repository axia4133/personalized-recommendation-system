# Milestone 8: systematic experiments and a reserved holdout

This workflow separates development experiments on calendar 2020 validation
from one frozen confirmation on calendar 2022. The already observed 2021 test
is not rescored. The original baseline/tower code and experiment records remain
intact; new modules implement retrained ablations and the confirmatory dataset.

## Six steps and experiment plan

**Complete: Milestone 8 of 10, Step 6 of 6, final Substep 3 of 3.**

1. **3/3 substeps:** grid, estimands/segments, holdout protocol.
2. **3/3 substeps:** matched removals, paired seeds, fixed training budget.
3. **3/3 substeps:** one-factor sweeps, seed42-only selection, full control replay.
4. **3/3 substeps:** freeze, pre-2022 snapshot, isolated validated cohort.
5. **3/3 substeps:** exact scoring, primary paired interval, secondary error analysis.
6. **3/3 substeps:** artifact/source audit, full tests, documentation/evidence.

The [executed evidence and failures](../experiments/research/README.md) and
[comparison table](../experiments/research/2026-11-28-v1/comparison.csv) contain
actual results. The reserved 2022 window has now been consumed once.

`configs/research.json` defines the grid. Before fitting, `plan.json` records all
23 resolved configurations, dependency hashes, source identities/counts, the
primary comparison, interval method, and secondary/exploratory status of other
findings. There is no holdout-dependent grid expansion or model refitting.

## Matched retrained feature ablations

The full, 32-dimensional, one-epoch model is the fixed control. Each of five
recipes runs with seeds **42, 43, and 44**, giving 15 fits:

- `full`: original explicit historical and genre inputs plus learned IDs.
- `no_genres`: zero both genre vectors, user known-genre history fraction, and
  movie known-genre flag. No explicit genre signal remains in the active inputs.
- `no_user_history`: zero every user numerical/history/genre feature, retaining
  the learned user-ID branch.
- `no_item_statistics`: zero seven movie rating/activity/recency statistics,
  retaining movie IDs, genre membership, and the known-genre flag.
- `no_ids`: set **all** user/movie ID embeddings to zero and freeze them,
  retaining the history/genre route for every entity.

These are retrained experiments, not inference-time masking of a fitted model.
`ResearchTower` masks post-standardization during both fitting and encoding.
All variants retain the same vocabulary, scaler rules, input widths, and network
shapes; seeds align initial weights/shuffles/dropout where possible. No-ID
freezing intentionally reduces effective trainable capacity despite matching
nominal shapes. Removing explicit genre inputs cannot remove genre information
implicitly learned through ID interactions. The common source metadata vocabulary
is retained for matched widths; no-genre masks certify removal of explicit
signals, not historically versioned metadata or a metadata-free data lineage.

The base recipe uses output dimension 32, hidden width 64, ID width 16, one
epoch, learning rate 0.001, Adam coupled L2 0.0001, batch size 4096, feature
dropout 0.1, ID dropout 0.2, seed as specified, and gradient clipping at 5.
All preprocessing still fits once on unique supervised pre-2019 entities;
training remains the 532,480 positive/sampled-unknown contrast pairs.

Reports retain each run, three-seed means/sample standard deviations, and
**same-seed ablation-minus-full differences**. Three seeds give a limited view
of training variation, not a reliable training-population confidence interval
or each feature group's best contribution after separate tuning.

## One-factor configuration sweeps and selection

Eight additional seed-42, full-feature fits change one factor from the control:

- Output dimension: 16 or 64.
- Learning rate: 0.0003 or 0.003.
- Coupled L2 weight decay: 0 or 0.001.
- Batch size: 1024.
- Whole-ID dropout: 0.4.

All still train for one epoch. Batch 1024 has about four times as many optimizer
updates and decay applications as batch 4096; this compares one-epoch recipes,
not batch sizes at matched optimization effort. Likewise the fixed epoch budget
does not establish convergence for every learning rate or dimension.

Selection maximizes validation NDCG@20, then Recall@20, then lexical model ID,
among **seed-42 runs only**. Seeds 43/44 measure paired ablation variation and
cannot become a lucky final seed. Both feature-removal and configuration recipes
may be selected. A selected sweep may have only one training seed; the report
must not imply that its variability was tested with all three seeds.

The full seed-42 control must reproduce the archived M7 epoch-1 checkpoint's
validation metrics and population/target hashes. This checks that new experiment
machinery did not silently change the original recipe.

## Freeze and one-access confirmation

After all validation fits, `selection.json` preserves the winner, full original
comparator specifications, source identity/counts, dependency/configuration
hashes, and selected/checkpoint hashes. Comparators are the already selected
popularity, item cosine (40 neighbors, weight 0.9), and logistic MF (16 dimensions,
weight 0.8 plus its fixed intercept/backoff). Their parameters/ID maps/cosine
reference vocabulary remain frozen from the original initial fitting budget.

The separate `confirm` command rechecks all selection links, winner choice,
resolved configuration source, comparator recipes, and weights. Before creating
features or accessing 2022 labels, it writes the workspace-wide exclusive
`experiments/holdout_2022_access.json` and the run's confirmation-start record.
The global marker blocks a second attempt or new tuning cycle under another run
name. Existing reserved snapshot/dataset schemas also prevent calling a reused
benchmark unexamined. This is an engineering guard under repository control,
not a security boundary against manual deletion or deliberate script bypass.

The new pre-2022 snapshot uses the existing SQL feature builder and identical
90-day recency/smoothing/genre rules. It is built only after freezing, in its
own atomic transaction. A second atomic transaction creates
`datasets_confirmatory_2022` from existing `clean.ratings`, with:

- Features/history strictly before **2022-01-01 UTC**.
- Label window **[2022-01-01, 2023-01-01)**, retaining every observed event/status.
- Relevance = observed rating **>=4.0**; at least **five prior ratings** per user.
- At least **one eligible positive** per ranking user, not four positive items.
- Entire historically observed catalog minus each user's previously rated items.

Separate tables hold metadata, catalog, label events, positive truth, and ranking
users; history views refer to the frozen snapshot. No new training pairs or
negatives are generated. All status/count/cohort/candidate checks run before
publication; failed dataset transactions roll back. Completed feature snapshots
survive a later dataset failure, and the access marker survives any failed
attempt. Do not delete those records to pretend a retry is a fresh test.

The four selected models share the exact cohort, candidates, relevance, metrics,
and tie rule. Only permitted historical inputs refresh to pre-2022: counts,
profiles, seen masks, and SQL tower features. No embedding/similarity fitting,
scaler refitting, new vocabulary fitting, or post-validation optimization occurs.
Numerical preprocessing remains the original fitted transformation; unknown
IDs remain in the cohort with the recipe's declared inference route.

## Primary endpoint and uncertainty

The **single primary comparison** is selected tower minus fixed cosine in
macro NDCG@20 on the reserved 2022 cohort. The prespecified criterion is a
**positive lower endpoint** of its two-sided 95% user-paired percentile bootstrap
interval: 1,000 resamples with replacement, seed 42. Users and their two model
scores are sampled jointly; the statistic is the mean paired user difference.

This quantifies variation conditional on the selected fixed checkpoints and
historical outcome-conditioned cohort, under a user-resampling interpretation.
It excludes training-seed/model-selection and future-period uncertainty; it is
not a causal effect, all-user guarantee, or online impact estimate. Other metrics,
model comparisons, and all segment findings are secondary/exploratory without
multiplicity-adjusted confirmatory claims. No result triggers reselection.

## Error-analysis estimands

User groups use pre-cutoff features only:

- Prior history: 5–19, 20–99, 100–499, 500+ ratings.
- Last rating within 90 days versus over 90 days before cutoff.
- Membership in the selected tower's **frozen fitting vocabulary**.

Item groups use pre-cutoff total rating counts (1–19, 20–199, 200+) and frozen
training ID/positive-support status. These counts include all ratings, unlike
the baseline popularity scorer's **positive-rating counts**. Vocabulary
membership is independent of whether a no-ID ablation disables embeddings.
Positive support distinguishes observed-positive training items from
sampled-only items and IDs absent from supervised training.

User groups report macro metrics, users, truth labels, top-20 hits, and zero-hit
users. Item groups keep **the original full ranked list and rank positions** and
restrict each user's truth to the category. They average only users with at
least one relevant item in that category; IDCG uses that category's truth count.
These conditional NDCGs are not additive contributions to overall NDCG. Counts,
explicit micro recall, recommendation exposure, and catalog support accompany
them. Empty-truth categories are omitted rather than assigned fake zero recall.
All model/segment comparisons retain their denominators and cohort limitations.

## Reproduce and preserve evidence

Start PostgreSQL, activate the existing Python 3.13 environment, and reproduce
M5–M7 plus local ignored model artifacts first. Current archive hashes bind the
supplied configuration to the recorded original baseline/tower runs. On a fresh
setup, explicitly adapt copied configuration/archive paths to locally reproduced
runs; do not overwrite historical evidence. Raw/snapshot sources must remain
immutable during the workflow. OIDs/counts detect replacements/population changes,
not arbitrary in-place value edits by concurrent writers.

For an **unconsumed reservation** and a fresh run directory:

```bash
VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  python -m src.evaluation.run_research validate \
  --output experiments/research/YOUR_NEW_RUN

VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  python -m src.evaluation.run_research confirm \
  --output experiments/research/YOUR_NEW_RUN

python -m src.evaluation.summarize_research --run experiments/research/YOUR_NEW_RUN
RECSYS_TEST_DATABASE=1 python -m pytest -q
```

The original 2022 reservation is single-use. After the recorded confirmation,
these commands deliberately refuse another tuning/confirmation cycle; a new
study requires an explicit new held-out policy. Model/checkpoint/per-user files
remain in ignored `artifacts/research/RUN/`. Versioned experiment directories
contain only aggregates, plans, selection, feature/dataset audits, and results.
There is no production API, ANN retrieval, or online experiment in this milestone.

## Verification and review checkpoint

The full executed suite passed **342 tests**: 236 prior tests plus 34 holdout
construction cases, 29 ablation-model cases, 27 analysis/uncertainty cases,
and 16 workflow/protocol cases. Synthetic PostgreSQL fixtures exercise all 23
fits and confirmation without touching the real reserved benchmark. Tests
verify retraining masks, zero frozen IDs, exact comparator estimator agreement,
selection tampering, global cross-run access protection, and no model fitting
on the confirmation path.

The final live audit reconciled all 23 validation and four confirmation macro
reports with saved per-user values, all item truth/exposure and user partitions,
selected model/feature/truth hashes, source counts, unchanged frozen weights,
and six real known/unfitted-vocabulary user top-20 lists against brute force.
It independently regenerated the selected model's full segment report. See
`experiments/research/2026-11-28-v1/verification.json`.

All 58 changed/new files in this increment:

- Configuration/ignore: `configs/research.json`, `.gitignore` (only aggregate
  research comparison CSVs are excepted; datasets/weights/predictions stay ignored).
- SQL: `sql/holdout/001_tables.sql`, `002_catalog.sql`, `003_label_events.sql`,
  `004_derived.sql`, `005_summary.sql`, `006_integrity.sql`.
- Code: `src/models/research_tower.py`, `src/data/build_confirmatory_holdout.py`,
  `src/evaluation/research_analysis.py`, `src/evaluation/run_research.py`,
  `src/evaluation/summarize_research.py`.
- Tests: `tests/test_research_tower.py`, `tests/test_confirmatory_holdout.py`,
  `tests/test_research_analysis.py`, `tests/test_research_workflow.py`.
- Documentation: `README.md`, `data/README.md`, `docs/architecture.md`,
  `docs/schema.md`, `docs/problem_formulation.md`, `docs/two_tower.md`, and this
  `docs/research.md`.
- Evidence: `experiments/research/README.md`,
  `experiments/holdout_2022_access.json`, and the run directory
  `experiments/research/2026-11-28-v1/` containing `plan.json`, `validation.json`,
  `selection.json`, `confirmation_started.json`, `holdout_features.json`,
  `holdout_dataset.json`, `confirmation.json`, `comparison.csv`, `verification.json`.
- The same run directory contains 23 per-cell reports: for each of `full`,
  `no_genres`, `no_user_history`, `no_item_statistics`, `no_ids`, the files
  `<recipe>_seed42.json`, `<recipe>_seed43.json`, `<recipe>_seed44.json`; plus
  `dim16_seed42.json`, `dim64_seed42.json`, `lr0003_seed42.json`,
  `lr003_seed42.json`, `decay0_seed42.json`, `decay001_seed42.json`,
  `batch1024_seed42.json`, and `id_dropout04_seed42.json`.

To test without another real benchmark attempt:
`RECSYS_TEST_DATABASE=1 python -m pytest -q`.
These tests use disposable synthetic data. The recorded 2022 confirmation is
complete; rebuilding it or tuning from its scores is not a fresh evaluation.

Suggested commit after review:
`feat(experiments): add paired ablations and frozen 2022 confirmation`.
Next is Milestone 9: export/package the **frozen** selected recipe for local
retrieval/API inference, with reproducible performance/integration checks.
