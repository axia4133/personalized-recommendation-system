# Executed Milestone 7 two-tower experiment

Run [`2026-11-27-v1/`](2026-11-27-v1/) completed on 2026-11-27
America/Los_Angeles; UTC timestamps are on 2026-11-28. All scores below are
**development-validation results**, not a new blind test evaluation.

Evidence:

- [`plan.json`](2026-11-27-v1/plan.json): grid, feature/code identities, source
  identity, and reserved 2022 holdout policy recorded before fitting.
- [`validation.json`](2026-11-27-v1/validation.json): all six checkpoints,
  training curves, coverage, numeric/norm diagnostics, and replayed references.
- [`selection.json`](2026-11-27-v1/selection.json): selected development checkpoint,
  report hashes, and hashes of ignored local model files.
- [`comparison.csv`](2026-11-27-v1/comparison.csv): 18 aggregate comparison rows
  for six tower checkpoints plus three replayed baselines at K=10/20.
- [`verification.json`](2026-11-27-v1/verification.json): final live audit evidence.
- `tower_d32_e1.json`, `tower_d32_e3.json`, `tower_d32_e5.json`,
  `tower_d64_e1.json`, `tower_d64_e3.json`, and `tower_d64_e5.json` in that run
  directory preserve each completed checkpoint's evaluation and losses so far.

## Executed recipe and populations

User/movie ID embeddings and independent two-layer MLPs consume the explicit
SQL tower feature contract in `configs/two_tower_features.json`. Training
behavioral features are strictly pre-2019; validation features are strictly
pre-2020. Genre inputs use the documented **static unversioned metadata
assumption**, not a claim of historically certified metadata.

Training contains **532,480 pairs**, **106,496 observed positives** and **425,984
sampled unobserved contrasts**, with **5,150 unique users**, **52,577 unique
items**, and **13,131 positive-supported items**. This model is not trained on
all 32 million source ratings. Unique training entities determine preprocessing
and ID maps; the training item genre vocabulary contains **19 genres**.

The fixed grid uses 32/64 output dimensions, five epochs each, and validation
at epochs 1/3/5. ID dimensions are 16, hidden width 64, feature dropout 0.1,
whole-ID dropout 0.2, Adam learning rate 0.001, coupled L2 decay 0.0001, batch
size 4096, seed 42, and four CPU threads. No grid expansion followed the results.

Every checkpoint evaluates **5,716 users**, **137,217 eligible positives**, the
**59,952-movie historical catalog**, and **339,752,118 eligible candidates**.
No evaluation negative sampling occurs. Each user receives the exact top-K
under score descending/movie ID ascending, with all previously rated items
excluded. These are macro metrics over the fixed ranking cohort.

All three archived validation-selected baselines were replayed on the current
validation truth before tower fitting. Their metrics matched archived values,
and input/target fingerprints are identical across all compared models. Baseline
checkpoints and their original test reports were not changed.

## Actual validation results

Selection chose **`tower_d32_e1`**, the 32-dimensional checkpoint after epoch 1:

- Recall@10 **0.117889**; Precision@10 **0.140500**;
  NDCG@10 **0.189255**; Hit Rate@10 **0.638558**.
- Recall@20 **0.155389**; Precision@20 **0.104234**;
  NDCG@20 **0.181179**; Hit Rate@20 **0.707488**.

On the identical validation cohort, archived winners score:

- Popularity: Recall@20 **0.044400**, NDCG@20 **0.064963**.
- Restricted-reference cosine: Recall@20 **0.068340**, NDCG@20 **0.095422**.
- Logistic matrix factorization: Recall@20 **0.057542**, NDCG@20 **0.075301**.

These compare complete recipes. The tower adds behavior statistics, a different
unknown-ID mechanism, and genre information; it does not isolate neural
architecture as the cause. Validation has now been used for both baseline and
neural development, and the chosen checkpoint is selected from six evaluations.
No independent holdout confirmation or architecture/genre ablation is claimed.

The 32-dimensional tower's training contrast BCE fell from **0.272186** at
epoch 1 to **0.175577** at epoch 5, while NDCG@20 changed from **0.181179** to
**0.144173**. The 64-dimensional tower's BCE fell from **0.273271** to **0.174482**,
while NDCG@20 changed from **0.172825** to **0.142829**. Lower sampled training
loss did not produce better exhaustive validation ranking. Selecting epoch 1
was allowed by the predeclared checkpoint grid; all five epochs still ran.
This pattern warrants later overfitting/objective analysis, not an unsupported
claim about its single cause or a hidden retuning pass.

## Unknown IDs, feature support, and scale diagnostics

There are **2,713 users** and **7,375 catalog items** absent from fitted ID maps.
They still have historical features; they are not zero-history cold users/items.
They use a zero ID embedding plus their own features and remain in the common
cohort. Whole-ID dropout does not by itself establish generalization to arbitrary
new-user populations.

For the selected checkpoint:

- Fitted-ID users: **3,003**, Recall@20 **0.159102**, NDCG@20 **0.182070**.
- Unfitted-ID users: **2,713**, Recall@20 **0.151278**, NDCG@20 **0.180194**.

Truth pairs by user/item ID support are 51,425 known/known, 11,829 known/unknown,
67,022 unknown/known, and 6,941 unknown/unknown. Their corresponding top-20 hit
counts are 2,027, 3,800, 3,514, and 2,575. These are raw support/hit counts, not
substitutes for macro metrics or a complete segment study. Learned IDs appearing
only as unknown training contrasts also lack positive training support.

No numeric values were missing in the actual validation export. Frozen
standardization/clipping affected **15 user genre-history fractions** and
**3 item shrunk means**; all entities were retained. No validation item genre
label fell outside the fitted vocabulary. These observations do not certify
historical metadata availability.

Selected user representation norms have medians **4.343831** for fitted IDs and
**4.939124** for unfitted IDs; item median norm is **3.477581**. The complete
pre-seen-mask logit grid has minimum **-13.736676**, maximum **11.457043**, mean
**-3.625622**, and standard deviation **1.654508**. This diagnostic grid includes
seen pairs; eligible-candidate counts above exclude them. Unnormalized dot
products can reflect activity/norm effects; calibrated preference probabilities
and norm-independent compatibility are not established.

## Test policy and remaining limitations

The 2021 test was already observed in Milestone 6. It was **not rescored** here.
The new model's 2020 validation scores must not be presented beside 2021 test
scores as a directly comparable improvement.

Calendar-year **2022** is reserved as an **unexamined historical confirmatory
holdout**, with a pre-2022 feature cutoff. It is **not built or scored** in this
milestone. Before access in Milestone 8, freeze final recipes/comparators, primary
NDCG@20 endpoint, cohort/candidate rules, and allowed historical refreshes.
This experiment has no confirmatory test result.

The original warm-history benchmark covers only **15.88%** of all validation
observed positives, due largely to cold users at the cutoff. It is exhaustive
only within the historical catalog and not all-user/full-preference evaluation.
No exposure logs, historical metadata revisions, calibrated outcomes, seed
variability, or causal effects are recovered by this experiment.

## What happened and what was learned

What worked: separate tower encodings support exact batched scoring; historical
SQL features provide a defined route for unknown fitted IDs; all checkpoints
and baselines retained the same candidates/targets. Review strengthened target
fingerprinting and archived-winner verification before the real run.

What did not work as an improvement: more epochs reduced training loss but
worsened validation ranking. Neither larger output size nor longer training
was automatically better. The actual full run completed without a failed or
hidden replacement run; unsuccessful checkpoint comparisons remain in reports.

What was learned: the training contrast objective, entity coverage, explicit
feature contract, and validation selection matter as much as adding neural
layers. Attribution requires future matched ablations. The reserved 2022 window
must remain untouched during those development choices.

The recorded full phase took **49.481 seconds**, including data export,
baseline replay, both training runs, and six validation evaluations. This is one
local CPU observation, not a throughput/SLA claim. The maximum score batch was
**64 × 59,952**; intermediate arrays use additional memory. The configured
preclip norm bound was 5; observed maximum preclip gradients were below 0.181.
No observed clipping benefit is claimed.

The complete suite passed **236 tests**, including 34 new model tests and 20
SQL/workflow integration and policy cases. Final live verification reconciled
all six per-user macro reports, checkpoint hashes, feature and truth hashes,
and unchanged raw counts. Six actual known/unfitted-user top-20 lists match
brute-force sorting, and 64 direct forward logits match cached vector scores.
Both zero-ID embedding rows remain zero after training and checkpoint reload.
No pre-2022 feature schema was created.

Raw counts remain **32,000,204 ratings**, **87,585 movies**, **2,000,072 tags**,
and **87,585 links**. Weights, fitted preprocessing, ID maps, and per-user records
remain under ignored `artifacts/two_tower/2026-11-27-v1/`, not in Git. Reports
contain aggregate evidence. Reproduction and the precise model/feature contract
are documented in [the two-tower guide](../../docs/two_tower.md).
