# Executed Milestone 6 baseline comparison

The first full run is [`2026-11-17-v1/`](2026-11-17-v1/). It ran on
**2026-11-17 America/Los_Angeles**; machine-readable timestamps are UTC on
2026-11-18. These are actual executed results, not planned measurements.

The [comparison table](2026-11-17-v1/comparison.csv) contains **20 measured rows**:
seven validation configurations and three frozen test configurations, each at
K=10/20, with Recall, Precision, NDCG, Hit Rate, and population counts. It can be
opened as a table in VS Code or a spreadsheet. It contains aggregate experiment
results, not MovieLens records. Full-precision values remain in the JSON reports.

Evidence:

- [`validation.json`](2026-11-17-v1/validation.json): every predeclared configuration,
  fit/loss history, timings, input fingerprints, source lineage, and coverage.
- [`selection.json`](2026-11-17-v1/selection.json): validation winners, code and
  checkpoint hashes, and freeze time before test truth access.
- [`test_started.json`](2026-11-17-v1/test_started.json): exclusive frozen test attempt.
- [`test.json`](2026-11-17-v1/test.json): selected test metrics and paired intervals.
- [`verification.json`](2026-11-17-v1/verification.json): final read-only checks.

## What was compared

All models use the same historical candidate catalog, user-specific seen masks,
binary relevance, fixed evaluable users, and macro averaging within a partition.
No evaluation negatives are sampled. Definitions and reproduction commands are
in [the evaluation guide](../../docs/evaluation.md); model choices are in
[`configs/baselines.json`](../../configs/baselines.json).

Validation: **5,716 users**, **137,217 eligible positives**, **59,952 historical
movies**, and **339,752,118 eligible user/movie candidates per configuration**.
Test: **6,082 users**, **126,540 eligible positives**, **66,750 historical movies**,
and **402,862,169 eligible user/movie candidates per selected model**.
These candidate totals are evaluated in bounded batches, not stored as a full
user/item matrix. Every model within a partition has the same input fingerprint.

SQL popularity counts prior positive ratings. Restricted-reference cosine fits
**13,644,889 positive observations** from the pre-2020 history against 256 popular
reference items. Logistic matrix factorization fits **532,480 supervised pairs**
(106,496 positives and 425,984 sampled unknowns), with **5,150 fitted users**,
**52,577 fitted items**, and **13,131 positive-supported items**. It does not
train on all 32 million ratings. The recipes share the permitted temporal budget
but consume different training formats; this is not an architecture-only ablation.

## Validation selection

Selection maximized NDCG@20, then Recall@20, then lexical model ID. The complete
seven-configuration grid was fixed before the run. Winners and validation scores:

- **Popularity:** Recall@20 **0.044400**, NDCG@20 **0.064963**.
- **Cosine, 40 neighbors, weight 0.9:** Recall@20 **0.068340**, NDCG@20 **0.095422**.
- **MF, 16 dimensions:** Recall@20 **0.057542**, NDCG@20 **0.075301**.

The 32-dimensional MF's training contrast BCE declined from 0.483256 to 0.268493,
lower than the 16-dimensional model's final 0.287493. Nevertheless its validation
NDCG@20 was **0.075104**, slightly below 16 dimensions. Lower training loss did
not establish better ranking generalization. Three epochs are a fixed initial
budget, not demonstrated convergence or a comprehensive tuning study.

## Frozen test results

No test score informed configuration selection. Saved learned checkpoints were
unchanged, and test used the permitted pre-2021 historical-input refresh.

- **Popularity:** Recall@20 **0.048106**, Precision@20 **0.043768**,
  NDCG@20 **0.060832**, Hit Rate@20 **0.352351**.
- **Cosine:** Recall@20 **0.072999**, Precision@20 **0.063293**,
  NDCG@20 **0.090664**, Hit Rate@20 **0.448701**.
- **Matrix factorization:** Recall@20 **0.054010**, Precision@20 **0.046490**,
  NDCG@20 **0.064004**, Hit Rate@20 **0.392798**.

Against popularity on this same test cohort, cosine's NDCG@20 difference is
**+0.029831**, or **49.04% relative**; Recall@20 differs by **+0.024894**, or
**51.75% relative**. MF's NDCG@20 difference is **+0.003171**, or **5.21% relative**.
These calculations use unrounded report values. They describe these complete
recipes on this offline cohort, not causal or universal performance gains.
Do not compare a model's validation score to another model's test score as an
improvement: the years and populations differ.

With 1,000 user-paired bootstrap replicates (seed 42), percentile 95% intervals
for model-minus-popularity NDCG@20 are **[0.027168, 0.032921]** for cosine and
**[0.001644, 0.004630]** for MF. Recall@20 difference intervals are
**[0.021664, 0.028228]** and **[0.003933, 0.007924]**, respectively. These intervals
reflect user resampling conditional on fitted models and the selected cohort;
they exclude training/model-selection uncertainty and do not remove source bias.

## Coverage and limitations

Milestone 5's primary cohort retains only **15.88% of all validation observed
positives** and **20.58% of all test observed positives**, largely because of
cold users at the prediction cutoff. The benchmark is explicitly **exhaustive
historical-catalog, warm-history, observed-positive ranking**, not all-user or
full-preference evaluation. Unobserved items are not established dislikes.

Cosine reference histories cover **25.89%** of validation positive history and
**25.51%** of test positive history. There are **37** validation and **26** test
users with no positive reference history. With the chosen 40-neighbor model,
**56.79%** of test candidates receive nonzero personalized cosine support;
popularity still participates for all candidates. **6,798** test-catalog items
are absent from the frozen fitted similarity vocabulary. We did not evaluate
approximation error against full all-item cosine; the reference restriction
is a known modeling limitation, not a claim of equivalent quality.

MF lacks fitted IDs for **2,713/5,716 validation users** and **3,650/6,082 test
users (60.01%)**. Unknown catalog items number **7,375** and **14,173**. Of the
126,540 test positives, only **31,107** have both a fitted user and item, and
**28,514** additionally have positive item support in MF training. The common
cohort is retained and the declared intercept/popularity fallback handles these
cases. The short 2019 supervised slice limits this model; its results are not
an upper bound on matrix factorization using a richer training recipe.

## Execution, checks, and research notes

The recorded validation duration was **65.211 seconds**, including training
exports, fitting, and seven evaluations. The recorded test duration through
scoring/checkpoint checks was **23.426 seconds**; bootstrap/report serialization
happen afterward. These are single local CPU measurements, not a latency SLA or
controlled speed comparison. The maximum score batch was **64 × 66,750** on
test; intermediate arrays add memory beyond that one matrix.

What worked: PostgreSQL supplied full historical summaries and bounded exports;
all model comparisons retained identical candidates; validation selection and
test were separate commands with frozen hashes. Review strengthened selection
verification and database-lineage binding before the actual run. Fitted model
arrays and per-user records remain under ignored `artifacts/`, not Git.

What failed and changed: an initial synthetic integration test opened a named
PostgreSQL cursor outside a transaction. The test was corrected to use the same
transaction context as the actual read-only runner. This occurred before the
full experiment; no failed full-model run or hidden test-driven retry is omitted.

What was learned: personalized cosine improved this fixed benchmark, while a
lower MF training loss did not ensure higher validation NDCG. ID coverage and
different data recipes materially qualify the comparisons.

Remaining questions belong to later experiments: broader chronological MF
training, exact-versus-reference cosine, multiple seeds, more training epochs,
and deeper segment analysis. They have not been run and must not be selected
using this completed test set. A new tuning cycle requires validation and an
explicit held-out-test policy; this test is now a completed benchmark.

The final suite contains **182 passing tests**, including model math,
roundtrips, unknown IDs, exhaustive top-K versus brute force, temporal SQL,
selection/tamper barriers, paired bootstrap alignment, and report-table creation.
Final live audits reconcile all saved per-user means with published metrics,
verify unchanged checkpoints and source counts, and match nine real-user/model
top-20 lists to brute-force sorting plus three candidate pools to the dataset
helper. Raw counts remain 32,000,204 ratings, 87,585 movies, 2,000,072 tags,
and 87,585 links.

To regenerate a portable comparison table for a completed new run:

```bash
python -m src.evaluation.summarize_baselines --run experiments/baselines/YOUR_NEW_RUN
```

The command refuses to overwrite an existing table and needs only linked JSON
reports, not local model files. For model reruns, follow the evaluation guide
with fresh run/artifact paths. The recorded checkpoint hashes identify this
actual execution; local weights are not distributed in the repository.
