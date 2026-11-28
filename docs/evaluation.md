# Milestone 6: baseline evaluation

**Complete: Milestone 6 of 10, all 6 steps, final Substep 3 of 3.**

The six completed steps are:

1. **3/3 substeps:** metric definitions, implementation/tests, verification/documentation.
2. **3/3 substeps:** SQL popularity counts, exhaustive candidate ranking, validation run.
3. **3/3 substeps:** training-only cosine, reference/fallback policy, validation run.
4. **3/3 substeps:** MF objective/sampling, deterministic fitting, validation run.
5. **4/4 substeps:** common inputs, frozen selection, final test, paired uncertainty.
6. **3/3 substeps:** measured reports, reproduction/limitations, final verification.

Actual fits and held-out evaluation are recorded in
[the executed baseline results](../experiments/baselines/README.md) and
[the comparison table](../experiments/baselines/2026-11-17-v1/comparison.csv).
The hand-calculated examples below remain synthetic mathematical checks.

## Step 1: metric contract

**Goal:** correctly score an already ordered recommendation list using binary
observed-positive relevance and macro-average over the fixed evaluation cohort.
This makes later comparisons interpretable; incorrect denominators or omitted
users can inflate a model's apparent performance.

The implementation in `src/evaluation/metrics.py` follows
[the frozen dataset protocol](problem_formulation.md). Concepts include binary
relevance, rank discounting, ideal ranking normalization, fixed denominators,
and user-level rather than interaction-level averaging.

For one user, with K requested positions and R eligible relevant items:

- Recall@K = hits / R.
- Precision@K = hits / K, even if fewer than K predictions are returned.
- Hit Rate@K = 1 if there is any hit, otherwise 0.
- DCG@K = sum of `1 / log2(rank + 1)` at relevant ranks, starting at rank 1.
- NDCG@K = DCG@K / ideal DCG for `min(K, R)` relevant items.

`binary_metrics_at_k()` returns an immutable `RankingMetrics` record.
`evaluate_rankings()` returns one record per K, equally averaged over users.
Its recommendation and relevance mapping keys must match exactly: a missing
prediction list is an error, whereas an explicitly empty list contributes zeros.
Truth must be nonempty for every supplied user. The caller must load **all**
users from the fixed `ranking_users` table; this helper cannot discover omitted
users if both input mappings were filtered before being passed in.

Movie and user IDs must be positive integers. Duplicate recommendations and
truth IDs are rejected rather than silently deduplicated. Recommendations
must have a defined order (for example a list or tuple), not a set. K values
must be positive, unique integers. Nonrelevant items receive zero binary gain;
they are not thereby proven dislikes.

## Hand-calculated example

For recommendations `[11, 12, 13]`, truth `{11, 13}`, and K=3:

- Hits = 2; Recall = 1; Precision = 2/3; Hit Rate = 1.
- DCG = `1 + 1/log2(4) = 1.5`.
- Ideal DCG = `1 + 1/log2(3)`.
- NDCG = `1.5 / (1 + 1/log2(3))`.

```python
from src.evaluation.metrics import binary_metrics_at_k, evaluate_rankings

one_user = binary_metrics_at_k([11, 12, 13], {11, 13}, k=3)

# Synthetic users: the empty list must stay in the denominator.
averages = evaluate_rankings(
    recommendations={101: [11, 12, 13], 102: []},
    relevance={101: {11, 13}, 102: {21}},
    ks=(10, 20),
)
```

For understanding, work out the same single-user example at K=2 before reading
the tests. Compare the Recall and NDCG changes: they measure different aspects
of the ranking.

## Integration boundary

The evaluator accepts already ranked IDs. It does not score candidates, sort
score ties, read SQL, generate negatives, or select a cohort. The baseline
runner enforces candidate membership, excludes seen items using the correct
snapshot, sorts by descending score then ascending movie ID, and requests the
same complete historical candidate pool for every model.

Dataset exclusions and coverage must accompany later metrics. An exhaustive
historical-catalog evaluation is not complete preference ground truth and does
not cover all source users or every movie. Test labels remain reserved for the
final frozen comparison; metric unit tests use synthetic IDs only.

## Verification and Git checkpoint

```bash
python -m pytest -q tests/test_ranking_metrics.py
python -m pytest -q
# With Docker/PostgreSQL available:
RECSYS_TEST_DATABASE=1 python -m pytest -q
```

The metric module has **35 passing tests** covering hand-calculated examples,
rank discounting, ideal normalization, short/empty predictions, macro averaging,
invalid inputs, and all complete rankings/nonempty truth subsets of four items.
The latter checks metric bounds and monotone recall without incorrectly assuming
that NDCG must be monotone in K. The metric module itself has no added dependency;
the baseline models use the pinned NumPy, SciPy, and PyTorch environment.

The completed milestone's full regression suite, including opt-in PostgreSQL
integration, passed **182 tests** on 2026-11-17. Whitespace checks also passed.

Files in the earlier metric increment (`82900c8`):

- `src/evaluation/metrics.py`: binary metrics and strict fixed-cohort macro evaluator.
- `tests/test_ranking_metrics.py`: mathematical and evaluator-contract tests.
- `docs/evaluation.md`: progress, formulas, example, validation, and integration boundary.
- `docs/problem_formulation.md`: links the implemented metrics to the frozen protocol.
- `README.md`: current Milestone 6 progress.

The metric increment was committed/pushed as `82900c8`. The remaining baseline
implementation and actual experiments form the next reviewable increment.

## Baseline score definitions

The implemented runner is `src/evaluation/run_baselines.py`; fitting/scoring is
in `src/models/baselines.py`. SQL exports in `sql/evaluation/` produce catalogs,
positive support, historical profiles, training contrasts, and separate truth.
No full user/catalog cross product is stored in PostgreSQL or memory.

**Popularity.** At each prediction cutoff, SQL counts prior ratings meeting the
frozen positive threshold. For item i, `p_i = log1p(positive_count_i) /
max(1, max_j log1p(positive_count_j))`. This preserves count ordering with movie
ID ascending for ties. Zero-positive historical items stay in the catalog with
zero score. The normalization is a declared deterministic snapshot statistic,
not a fitted scaler; both counts and normalization refresh at the test cutoff.

**Item-based collaborative filtering.** Build a sparse binary user/item matrix
from positive pre-2020 `training_observations`, including 2019 history. Compute
item cosine `s_ij = positive_cooccurrence(i,j) / sqrt(support_i * support_j)`
only against the 256 most positively rated reference items (support ties use
movie ID). Remove self-edges and retain the top 10 or 40 reference neighbors per
candidate. Zero-support columns get zero similarity. This is a restricted
reference approximation, not exhaustive all-item nearest-neighbor fitting.

For each user, average retained similarities over their positive reference
history; the denominator counts reference items, not all positive history.
Zero-reference users get zero personalized scores. Final score is
`alpha * cosine_score + (1-alpha) * p_i`, with alpha in `{0.5, 0.9}`. Similarities
and reference IDs stay frozen after fitting; positive reference profiles refresh
using each cutoff's history. Newly historical items without fitted similarities
receive only the popularity component. This restricts modeling support, not the
exhaustive evaluation candidate set. Reports quantify reference-event coverage,
users without reference positives, and nonzero personalized candidate scores.

**Matrix factorization.** Fit the existing 2019 `training_examples` with
`z_ui = dot(user_vector_u, item_vector_i) + user_bias_u + item_bias_i + intercept`.
Minimize mean binary cross-entropy with logits, using target one for genuine
positives and zero for sampled unobserved contrasts. This is logistic matrix
factorization, not star-rating regression; sigmoid scores are not calibrated
preference probabilities. Inputs are IDs only, not the later neural two-tower
architecture or optional unversioned genres.

The fixed grid has dimensions 16/32, three epochs, Adam learning rate 0.005,
weight decay 0.00001, batch size 8192, seed 42, and four CPU Torch threads.
Embeddings start at independent normal standard deviation 0.05, biases at zero,
and the fixed intercept at log-odds of the training positive fraction. Adam's
weight decay applies coupled L2 to trainable parameters. Training shuffles via
a separately seeded CPU generator; deterministic Torch algorithms are enabled.
All three-epoch loss histories are retained; this short fixed budget is not a
convergence claim or an exhaustive hyperparameter search.

ID vocabularies come only from these supervised pairs. Items appearing only as
sampled unknowns have learned parameters but no positive support; reports
separate that support from mere vocabulary presence. A pair with either unknown
ID uses the fixed training intercept, followed by the **same** score mixture as
known pairs: `0.8 * sigmoid(z_ui) + 0.2 * p_i`. Thus an entirely unknown user's
ranking follows popularity, while every candidate remains on the same mixture
scale. No user or item is dropped per model to improve apparent coverage.

The cosine and MF recipes use different training formats within the same allowed
pre-2020 information budget. Comparisons describe complete baseline recipes;
they do not isolate architecture as the only cause of score differences.

## Reproduce fitting, selection, and test

Use the tested Python 3.13 environment, activate `.venv`, and start the existing
Docker database. Install direct dependencies with `pip install -r requirements.txt`
or the captured complete environment with `pip install -r requirements-lock.txt`.
The lock records the actual local versions; exact cross-platform floating-point
identity is not promised. An initial prepared database from Milestone 5 is
required. Do not rebuild or modify source/snapshot relations during these runs.

Use a fresh run directory and run the commands **in order**:

```bash
VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  python -m src.evaluation.run_baselines validate \
  --output experiments/baselines/YOUR_NEW_RUN

VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  python -m src.evaluation.run_baselines test \
  --output experiments/baselines/YOUR_NEW_RUN
```

Validation fits one similarity model and two MF models, evaluates seven fixed
configurations, and selects each family's highest NDCG@20 (then Recall@20,
then lexical model ID). It writes `validation.json` and an exclusive
`selection.json` **before any test truth is loaded**. No manual grid change or
model refitting occurs between validation and test. The test command verifies
configuration/code hashes, model hashes, selection against the actual validation
winners, and local database/relation identity plus snapshot contexts. It writes
an exclusive `test_started.json` before accessing test truth and refuses repeated
test attempts for that run. Failed attempts are recorded rather than overwritten.

Relation OIDs detect replaced relations, not arbitrary in-place source edits;
source immutability is an explicit prerequisite. Database identity is local;
rerunning on a newly rebuilt database requires fresh validation/artifacts rather
than silently reusing the old selection record.

Only selected configurations reach test. Fitted weights, similarities, and ID
maps stay frozen. Historical counts/profiles/seen masks refresh at pre-2021 as
authorized by the protocol. Score batches contain at most 64 users and the
complete historical catalog; partitioning plus explicit boundary tie handling
gives the exact same top-K as sorting all eligible items by score and movie ID.

Ignored local `artifacts/baselines/RUN/` contains fitted `.npz` arrays and
per-user metric JSON. Model files load with `allow_pickle=False`. Reports in
`experiments/baselines/` contain configurations, actual metrics, fit/evaluation
times, source identity, candidate/input fingerprints, coverage, and checkpoint
hashes. Local checkpoint files are reproducible outputs, not repository data.

Test comparisons additionally report 1,000 user-paired bootstrap replicates
(seed 42) for Recall@20/NDCG@20 differences versus popularity. Percentile 95%
intervals are conditional on this fixed offline cohort; they do not remove
selection bias, establish causality, or imply generalization to all users.
No bootstrap result changes the frozen model selection.

Reference APIs: [PyTorch BCE with logits](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
and [SciPy CSR sparse matrices](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html).

## Completed baseline increment: files and review

The final full suite passed **182 tests**. Additional live verification reconciled
all reported macro scores with saved per-user records, matched nine real-user/model
top-K lists to brute-force ordering, matched three historical candidate pools,
verified unchanged checkpoint hashes, and recounted the complete raw source.
See `experiments/baselines/2026-11-17-v1/verification.json`.

Changed/new files in this baseline increment (26 total):

- Configuration/dependencies: `configs/baselines.json`, `requirements.txt`,
  `requirements-lock.txt`, and `.gitignore` (permits only the aggregate comparison
  CSV under experiment run directories; datasets/checkpoints remain ignored).
- SQL: `sql/evaluation/001_catalog.sql`, `002_cohort_history.sql`,
  `003_training_positives.sql`, `004_training_pairs.sql`, `005_ground_truth.sql`.
- Code: `src/models/baselines.py`, `src/evaluation/run_baselines.py`,
  `src/evaluation/summarize_baselines.py`.
- Tests: `tests/test_baseline_models.py`, `tests/test_baseline_evaluation.py`.
- Evidence: `experiments/baselines/README.md` and the run directory
  `experiments/baselines/2026-11-17-v1/` containing `validation.json`,
  `selection.json`, `test_started.json`, `test.json`, `verification.json`,
  and `comparison.csv`.
- Documentation: root `README.md`, `data/README.md`, `docs/architecture.md`,
  `docs/problem_formulation.md`, and this `docs/evaluation.md`.

For a focused check use
`python -m pytest -q tests/test_ranking_metrics.py tests/test_baseline_models.py`;
for required full validation use `RECSYS_TEST_DATABASE=1 python -m pytest -q`.
No real experiment needs to be rerun to test the implementation; integration
fixtures build and discard tiny synthetic databases.

Suggested commit after review:
`feat(ml): evaluate recommendation baselines with frozen temporal protocol`.
The next milestone is the neural two-tower. Before it starts, preserve this
completed benchmark and decide an explicit held-out policy for later model work;
do not tune the next model using these already observed test results.
