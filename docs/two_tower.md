# Milestone 7: independent neural user and movie towers

Subsequent status: [Milestone 8](research.md) has completed the reserved 2022
confirmation. The reservation described below records M7's policy at that time;
it is no longer an unexamined window. Original M7 configs/reports remain intact.

The implementation trains PyTorch towers and evaluates their rankings on the
fixed **2020 development-validation** cohort. It uses no new test scores.
The [executed experiment](../experiments/two_tower/README.md) records actual
results; synthetic examples in the tests only establish implementation behavior.

## Progress and scope

**Complete: Milestone 7 of 10, Step 6 of 6, final Substep 3 of 3.**

All six steps are complete:

1. **3/3 substeps:** objective, fixed grid, holdout reservation.
2. **3/3 substeps:** independent SQL inputs, feature contract, cutoff validation.
3. **3/3 substeps:** towers/loss, unknown-ID backoff, serialization/tests.
4. **3/3 substeps:** supervised pairs, deterministic optimization, six checkpoints.
5. **3/3 substeps:** exhaustive candidates, baseline replay, validation-only selection.
6. **3/3 substeps:** live audit, full tests, reproduction and limitations.

This is the neural-model milestone. Ablations, wider tuning, multiple seeds,
confirmatory holdout construction, serving, ANN retrieval, and API packaging
belong to later milestones and are not silently claimed as implemented here.

## Evaluation policy before training

Milestone 6 already exposed the 2021 test results. We therefore do not call any
new 2021 scores blind or independent. This runner has **no test phase or split
option**: both configuration and evaluation reject test scoring. It selects a
checkpoint on the existing 2020 validation cohort, which is development evidence
and has already supported earlier baseline selection.

Before fitting, `plan.json` preserves the complete grid, code/source identities,
and a reservation of the **unexamined historical 2022 holdout**:
`2022-01-01 <= timestamp < 2023-01-01`, with features strictly before 2022-01-01.
That window is **reserved, not built or scored**. Its future cohort will follow
the same five-prior-ratings, >=4.0 relevance, historically observed catalog, and
unseen-item rules. No assumption is made about its eventual coverage or model
scores. Before accessing it in Milestone 8, freeze the final recipe/comparators,
primary endpoint (NDCG@20), candidate/cohort rules, and permitted history refresh.
Learned parameters and preprocessing must stay frozen; no post-validation refit
is part of this reservation. This milestone's checkpoint is a development
selection, not a requirement that future validation experiments stop.

## SQL feature contract

`configs/two_tower_features.json` freezes feature names, order, units, transformations,
missing rules, genre ordering, and exclusions. This is an explicitly separate
tower feature group, not a silent extension of the baseline pair whitelist.

Both training towers use snapshots strictly before 2019-01-01. Validation uses
only the snapshots strictly before 2020-01-01. SQL files under `sql/two_tower/`
export requested entities once; PostgreSQL remains responsible for the actual
historical statistics and genre preferences.

User inputs:

- `log1p(rating_count)`, mean stars, population rating standard deviation.
- `log1p(recent_rating_count)`, `log1p(days_since_last_rating)`.
- `log1p(ratings_per_active_day)`, known-genre history fraction.
- Historical centered genre-affinity vector in a frozen genre order.

Movie inputs:

- `log1p(rating_count)`, mean stars, shrunk mean stars.
- `log1p(recent_rating_count)`, `log1p(days_since_last_rating)`.
- `log1p(days_since_first_observed_rating)`, recent-rating share, known-genre flag.
- Genre multi-hot vector in that same frozen genre order.

Days are UTC days, logs are natural `log(1+x)`, and first observation is not
release date. There are no candidate-dependent user/item affinity scalars,
relative-popularity ratios, rating-bias gaps, seen masks, outcome flags, or
complete-source diagnostic counts inside either tower.

**Metadata assumption:** MovieLens genres are unversioned. This experiment
explicitly enables `static_unversioned_assumption`; their historical availability
cannot be certified. Genre vocabulary comes only from the pre-2019 features of
supervised training items. Missing affinity/genre membership maps to zero;
previously unseen genre labels are ignored and counted. Baseline comparisons
therefore compare complete recipes and do not isolate architecture or genre
contribution. A matched genre ablation remains unrun.

## Train-only preprocessing and unknown IDs

Fit numeric medians, means, and population standard deviations once on **unique
supervised training entities**, not pair-frequency-weighted rows or all snapshot
users/items. Replace missing values with training medians (all-missing columns
use zero); replace near-zero scales with one; clip standardized features at
+/-8. Validation transforms reuse these exact fitted values. Reports retain
clipped/missing counts and standardized feature tails.

User/movie ID vocabularies also come solely from supervised training pairs.
Unknown IDs map to embedding index zero, which is fixed at zero. Their own
historical features still feed the neural tower; they do not inherit a random
existing ID or disappear from evaluation. During training, 20% whole-ID dropout
independently masks user and item IDs while retaining their features, giving the
model examples of this route. This does not establish that unseen users are
statistically identical to the selected training users. Reports separate their
validation metrics, truth/hit support, and representation norms.

## Architecture and objective

Each tower independently concatenates a 16-dimensional learned ID embedding
with its numeric and genre features, then applies:

```text
Linear(input, 64) -> ReLU -> Dropout(0.1) -> Linear(64, D)
```

D is 32 or 64 in the predeclared grid. The matching score is
`dot(user_vector, movie_vector) / sqrt(D) + intercept`. The fixed intercept is
the log-odds of the sampled training positive fraction. It helps optimization
but, being shared by all candidates, cannot change their ordering.

Fit mean binary cross-entropy **with logits** on the existing 2019 supervised
pairs: genuine observed positives versus sampled unobserved contrasts. The
sampling remains the audited Milestone 5 procedure, not new in-batch negatives.
A zero target is not an observed dislike. Neither sigmoid scores nor the
intercept correct the sampled task into calibrated deployment probabilities.
Pair-weighted training and equal-user macro evaluation also have different
weighting, which is retained rather than hidden.

Adam uses learning rate 0.001 and coupled L2 weight decay 0.0001, batches of
4096, gradient-norm clipping at 5, seed 42, and four CPU threads. Embeddings
start as normal(0, 0.05), with padding row explicitly reset to zero; linear
layers use PyTorch defaults. CPU shuffling has its own seeded generator and
Torch deterministic algorithms are enabled. Callback work preserves CPU RNG
so loading/evaluating a checkpoint cannot change the next epoch's dropout.

Train all five epochs for both sizes. Evaluate only epochs 1, 3, and 5: six
predeclared checkpoints. Select maximum validation NDCG@20, then Recall@20,
then lexical model ID. Validation never modifies gradients, preprocessing,
training duration, or the fixed grid. This is not a convergence or training
variability study; only one seed is run.

## Exhaustive ranking and auditability

Encode every requested user and historical movie once per checkpoint in eval
mode (dropout disabled). Cache item representations in memory, then score
64-user batches against the complete catalog. Apply the same seen masks and
exact score-descending/movie-ID-ascending top-K implementation as the baselines.
No full user/catalog cross product is stored and no evaluation negatives are
sampled. These are exact batched scores, not ANN retrieval.

Numeric clipping does not bound learned representation norms. The dot products
are intentionally unnormalized; reports monitor known/unknown user norms, movie
norms, and the complete pre-mask logit distribution. The `sqrt(D)` factor is a
scale convention, not a guarantee against learned norm/popularity effects.

Before fitting, replay the archived validation-selected baselines on the
**current same truth** and require their macro metrics to match the archived
reports. The older candidate/input fingerprint alone omitted truth IDs and
would not suffice. New reports retain target, feature, pair, code, and checkpoint
hashes, plus source identity and baseline lineage. Source identity detects
replaced local relations; it still assumes no concurrent in-place source edits.

Model `.npz` files include weights, vocabularies, scalers, genre order, config,
and epoch; they load with `allow_pickle=False`. They and per-user metrics stay
in ignored `artifacts/two_tower/RUN/`. Aggregate evidence is versioned in
`experiments/two_tower/`. Loading these local artifacts is not an API, a model
registry, or a production feature service.

## Reproduce

Start the existing Docker database and activate the Python 3.13 `.venv` with the
pinned project requirements. The Milestone 5 snapshots/datasets and Milestone 6
checkpoint files are prerequisites. A cloned repository without local data or
ignored baseline weights must reproduce those earlier steps first; the hash
checks bind this run to the actual archived baseline execution.

If reproducing baselines into a new run directory on a fresh setup, copy the
tower configuration and point `baseline_validation_report` to that new completed
baseline `validation.json`; pass the copy using `--config`. This binds the new
tower run to its locally reproduced baseline artifacts/source identities without
overwriting archived evidence or requiring old checkpoints to be in Git.

Use a fresh run name:

```bash
VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  python -m src.evaluation.run_two_tower \
  --output experiments/two_tower/YOUR_NEW_RUN

python -m src.evaluation.summarize_two_tower \
  --run experiments/two_tower/YOUR_NEW_RUN

RECSYS_TEST_DATABASE=1 python -m pytest -q
```

Output directories/reports refuse silent overwrites. A failure leaves a failure
report and any completed checkpoints for inspection; there is no partial-run
resume. PostgreSQL transactions are repeatable-read/read-only and do not create
or modify tables, snapshots, labels, or raw observations.

Reference APIs: [PyTorch embeddings](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html),
[BCE with logits](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html),
and [dropout](https://docs.pytorch.org/docs/stable/generated/torch.nn.Dropout.html).

## Validation and Git checkpoint

The executed full suite passed **236 tests**, including 34 new model tests and
20 new SQL/workflow/policy cases. Final live checks in the experiment's
`verification.json` reconcile macro metrics and frozen feature/checkpoint
hashes, preserve raw counts, compare six real known/unfitted-user top-K lists
with brute-force sorting, and compare 64 direct versus cached logits.

All 27 changed/new files in this increment:

- Configuration/contracts: `configs/two_tower.json`,
  `configs/two_tower_features.json`.
- SQL: `sql/two_tower/001_user_features.sql`, `002_item_features.sql`.
- Code: `src/models/two_tower.py`, `src/evaluation/run_two_tower.py`,
  `src/evaluation/summarize_two_tower.py`.
- Tests: `tests/test_two_tower_model.py`, `tests/test_two_tower_evaluation.py`.
- Documentation: `README.md`, `data/README.md`, `docs/architecture.md`,
  `docs/problem_formulation.md`, this `docs/two_tower.md`.
- Ignore rules: `.gitignore`, permitting only the aggregate comparison CSV in
  tower experiment directories; data/checkpoints/per-user outputs stay ignored.
- Evidence: `experiments/two_tower/README.md` and
  `experiments/two_tower/2026-11-27-v1/` containing `plan.json`,
  `validation.json`, `selection.json`, `verification.json`, `comparison.csv`,
  `tower_d32_e1.json`, `tower_d32_e3.json`, `tower_d32_e5.json`,
  `tower_d64_e1.json`, `tower_d64_e3.json`, and `tower_d64_e5.json`.

Focused tests:
`python -m pytest -q tests/test_two_tower_model.py tests/test_two_tower_evaluation.py`.
Set `RECSYS_TEST_DATABASE=1` to include PostgreSQL fixtures, or run the complete
suite with `RECSYS_TEST_DATABASE=1 python -m pytest -q`.

Suggested commit after review:
`feat(ml): train and validate SQL-feature two-tower recommender`.
The next milestone is systematic experimentation, ablations, and error analysis.
No unexecuted ablation or confirmatory score should be added to this run's record.
