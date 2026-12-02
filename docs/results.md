# Reading the results

This guide summarizes executed evidence, without fitting or evaluating another
model. Every quality value below belongs to a specific calendar window and
cohort. Do not compare validation and confirmation scores as if the only change
were the algorithm.

## Model comparison on the reserved 2022 window

The [README results table](../README.md#evaluation-and-actual-results) and
[aggregate CSV](../experiments/research/2026-11-28-v1/comparison.csv) show all four
metrics for the four frozen recipes. All share 5,576 users, 105,760 eligible
positive labels, and 406,686,137 candidate pairs from a 73,483-item historical
catalog. Relevance is a future observed rating >=4; previous ratings of any
value are excluded from recommendations.

The selected feature-only tower achieved NDCG@20 0.144706 versus cosine
0.084598. The relative point difference is 71.05%, calculated from unrounded
values. The primary endpoint is the **absolute paired difference**, +0.060108,
with 95% user-bootstrap interval [0.054138, 0.065633]. Resampling pairs the same
user's two scores (1,000 replicates, seed 42). This interval is conditional on
fixed fitted models and this cohort; it omits training/selection uncertainty.
Other metrics, models, and segment findings are secondary/exploratory.

Source: [confirmation report](../experiments/research/2026-11-28-v1/confirmation.json).
The 2022 window has been consumed once. Reading records and drawing figures
is not another quality evaluation; using them to tune would invalidate a claim
of fresh confirmation.

## What validation ablations show

![Three-seed validation ablations with individual seed points](figures/ablations.png)

The plot uses 2020 validation only: 5,716 users and 137,217 positives. Points are
individual fits with seeds 42/43/44; bars are means, not confidence intervals.
The five recipes are retrained with fixed one-epoch budgets and nominal shapes.
Removing IDs reduces effective trainable capacity; comparisons do not control
for separately optimized capacity or convergence.

Mean NDCG@20 is 0.179999 for full inputs, 0.183717 without explicit genres,
0.178226 without user-history inputs, 0.064122 without movie statistics, and
0.187173 without IDs. The large drop without movie statistics is evidence of
feature dependence, not proof that the architecture itself explains the gain.
The small user-history-removal difference does not isolate personalization in
the final no-ID variant: a combined no-ID/no-user-history ablation was not run.

The eight additional seed-42 fits vary dimension, learning rate, regularization,
batch size, or ID dropout. Selection considers seed 42 only; replicate seeds
cannot become lucky winners. The winner is `no_ids_seed42` (validation NDCG@20
0.189601), with 32-dimensional vectors and frozen zero ID embeddings.
See [all actual ablations, sweeps, and interpretation](../experiments/research/README.md).

## Coverage and errors accompany the headline

The primary cohort retains 105,760 of 427,119 observed positive 2022 labels:
**24.76%**. Excluded positives comprise 310,703 cold-user, 1,146 sparse-user,
and 9,510 items without prior history. Of 5,921 warm window users, 345 have no
eligible positive; their undefined Recall/NDCG is not replaced with zero.
Serving eligibility (193,570 historical users) is distinct from measured
quality in the 5,576-user outcome-conditioned cohort.

The tower has 2,294 zero-hit users (41.14%). Among the 91 users with 5–19 prior
ratings, cosine NDCG@20 is 0.198568 versus tower 0.151062; this small descriptive
slice is not a validated routing policy. All models have zero exposure/hits for
items with 1–19 prior ratings, despite 5,859 positive labels there. The tower
allocates 93.90% of top-20 placements to items with 200+ prior ratings.
Missing exposure logs, static unversioned genres, lifetime-selected source
users, and differing model training support limit broader interpretations.
See [error analysis and denominators](../experiments/research/README.md#error-analysis-wins-and-material-failures).

## Earlier stages have different roles

- **2021 baseline test:** 6,082 users; NDCG@20 0.060832 popularity, 0.090664
  cosine, 0.064004 MF. These are the original frozen baseline comparisons,
  not the neural model's 2022 comparator scores. [Evidence](../experiments/baselines/README.md).
- **2020 tower development:** selected M7 checkpoint NDCG@20 0.181179 on 5,716
  validation users. M8 reproduces its full seed-42 control, then selects the
  no-ID recipe on validation. [Evidence](../experiments/two_tower/README.md).
- **Ingestion:** the full raw load verifies every canonical source value.
  The COPY/INSERT speed comparison is only on 15,424 development ratings;
  full-load timing uses a different index strategy. [Evidence](../experiments/ingestion/full-load.md).

## Serving performance is an engineering measurement

Final pinned-container HTTP p95 is **3.105771 ms**, over 300 warmed K=20 requests,
100 uniformly sampled eligible historical users, three repeats, concurrency one,
with a reused client connection. The tested container is Linux/aarch64. IDs
match exhaustive full sorting at the serving precision; this is retrieval
fidelity, not Recall@K against preferences. Float64 accumulation of unchanged
float32 vectors agrees with sampled frozen Torch scores within 1e-5 tolerance.

Exact retrieval met the 100 ms local budget, so ANN is unimplemented. Host
selection timings in benchmark reports do not measure the container's internal
kernel time. Native and Docker timings are not a controlled speed comparison.
No cold-start, concurrent-load, production throughput, or online-quality claim
is made. [Full workload, attempts, and measurements](../experiments/serving/README.md).
