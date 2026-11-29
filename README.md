# Personalized Movie Recommendation System

Portfolio project: a personalized movie recommendation and ranking pipeline using PostgreSQL, SQL, Python, and PyTorch.

## Problem

With thousands of available movies, identifying relevant recommendations for individual users is challenging. This project explores how historical user ratings can be used to predict preferences and rank unseen movies.

## Objective

Build a personalized movie recommendation pipeline that emphasizes:

- SQL-based data processing and feature engineering
- Reproducible machine learning
- Systematic model evaluation with ranking metrics

The goal is a functioning, documented system—not an unreproduced notebook dump.

## Dataset

The project uses the GroupLens [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/) dataset.

**Verified full ingestion:** `movielens_full` contains **32,000,204 ratings from 200,948 users**, **87,585 movies**, **2,000,072 tags**, and **87,585 links**. All four source checksums, complete streamed value comparisons, SQL summaries, and relational constraints passed. The separate `movielens` development database retains its 15,424-rating sample and also contains the full movies/tags/links metadata.

See `data/README.md` for download instructions and usage conditions. Raw data files are not committed to git.

## Planned tech stack

| Layer | Tools |
|---|---|
| Database | PostgreSQL (Docker) |
| Processing | SQL, Python, Pandas, NumPy |
| Machine learning | PyTorch matrix factorization and neural two-tower |
| Evaluation | Custom ranking metrics (Recall@K, NDCG@K, and related) |
| API | FastAPI (late milestone only) |
| Infrastructure | Docker, Git/GitHub |
| Testing | pytest and SQL/data validation |

## Planned approach

1. Design a relational schema for movies, ratings, and related metadata.
2. Ingest a development sample first, then the full dataset when the pipeline is validated.
3. Validate and prepare interaction data in SQL.
4. Engineer user and movie features in SQL without using future (held-out) interactions.
5. Define a ranking objective and chronological train/validation/test splits.
6. Compare recommendation algorithms against simple baselines using ranking metrics such as Recall@K and NDCG@K.
7. Only then train a neural two-tower model and a local prototype API.

MovieLens provides **explicit ratings**, not complete exposure or watch logs. Unrated movies are not treated as dislikes.

## Current status

**Milestone 2 complete — all 7 steps finished.** Relational schemas, constraints, development sampling, ingestion-method comparison, metadata, full ingestion, indexes, and reproducible verification are implemented. See the [ingestion runbook](docs/ingestion.md), [schema decisions](docs/schema.md), [current architecture](docs/architecture.md), and [actual full-load results](experiments/ingestion/full-load.md).

**Milestone 3 complete — all 6 steps finished.** Full-data SQL quality checks,
activity/sparsity distributions, timestamp investigation, and non-destructive
`clean` views are implemented. The reviewed audit preserves all 32,000,204
ratings and excludes zero rows. See the [quality findings and cleaning
decisions](docs/data_quality.md) and [executed reports](experiments/quality/README.md).

Findings include 7,080 movies with no genre labels, 124 missing TMDb mappings,
198 repeated-title groups, 36 reused TMDb-ID groups, and 108 ratings beyond a
UTC interpretation of the publisher's final calendar date. These are documented
and retained rather than silently removed or merged.

**Milestone 4 complete — all 6 steps finished.** SQL feature snapshots now include
normalized genres, historical user/movie summaries, weighted genre affinity,
relative-popularity signals, and bounded user-item lookups. The exploratory
pre-2020 snapshot uses **27,364,974 ratings**, **179,419 users**, and **59,952 movies**;
all behavioral events strictly precede its cutoff. Static genre metadata is
unversioned and requires a separate documented assumption.

See the [feature formulas and contract](docs/features.md),
[actual builds and query plans](experiments/features/README.md), and
`configs/feature_contract.json`. A shared-memory failure and successful
session-scoped retry are recorded honestly. No global server/container resource
settings were changed.

**Milestone 5 complete — all 6 steps finished.** Version-one observed-positive
ranking datasets use 2019/2020/2021 train/validation/test label windows, each
bound to its own strictly earlier feature snapshot. Training contains **106,496
observed positives** and **425,984 sampled unobserved contrasts**; unknowns are
not treated as observed dislikes. Evaluation candidates are the exhaustive
historical catalog minus pre-cutoff seen items, with no sampled evaluation negatives.

This is a warm-history benchmark, not an all-user claim: it retains **15.88%** of
all validation positive labels and **20.58%** of test positives. Exclusion reasons
and full denominators are recorded. See the [problem definition](docs/problem_formulation.md),
[dataset runbook](docs/temporal_datasets.md), and [actual coverage evidence](experiments/datasets/README.md).

**Milestone 6 complete — all 6 steps finished, final Substep 3/3.** Popularity,
restricted-reference item cosine, and logistic matrix factorization have been
fitted and evaluated. Seven configurations used validation only; frozen winners
were evaluated once on the same **6,082 test users** and exhaustive historical
candidate pools. Test NDCG@20 is **0.060832** (popularity), **0.090664** (cosine),
and **0.064004** (MF). Cosine's relative NDCG@20 gain over popularity is **49.04%**
on this conditional offline cohort. These are model-recipe comparisons, not
causal or all-user quality claims.

Cosine fits 13,644,889 positive pre-2020 observations with 256 reference items.
MF fits the 532,480 supervised pairs and falls back for **60.01%** of test users
without fitted user IDs. Its training coverage differs from cosine's. All models
retain the common cohort; none silently removes unknown IDs. See the
[evaluation formulas and reproduction](docs/evaluation.md),
[actual results and limitations](experiments/baselines/README.md), and
[complete comparison table](experiments/baselines/2026-11-17-v1/comparison.csv).

Behavioral inputs remain cutoff-bound; complete-source audit counts never become
features. Learned parameters stay frozen between validation and test, with only
declared historical inputs refreshed. This test is now a completed benchmark;
later tuning must use validation with an explicit held-out-test policy.

**Milestone 7 complete — all 6 steps finished, final Substep 3/3.** Independent
PyTorch user/movie towers consume learned IDs, historical SQL statistics, and
genres under an explicit static-metadata assumption. Train-only scaling and
zero-ID feature backoff retain users/items absent from fitted ID maps. The
model trains on **532,480 positive/unknown contrasts**, not all source ratings.

The selected **32-dimensional, epoch-1 checkpoint** scores validation
Recall@20 **0.155389** and NDCG@20 **0.181179** on all **5,716 validation users**.
Replayed cosine validation NDCG@20 is **0.095422** on identical targets and
candidates. This is development evidence for different recipes/features,
including unversioned genres; it does not isolate architecture as the cause.
These 2020 validation scores must not be compared directly to the 2021 test
scores above as a held-out improvement.

At Milestone 7's close, no old test was rescored and calendar-year **2022** was
reserved as an unexamined historical confirmatory holdout. See the
[two-tower contract and reproduction](docs/two_tower.md),
[actual experiment and limitations](experiments/two_tower/README.md), and
[validation comparison table](experiments/two_tower/2026-11-27-v1/comparison.csv).
Those historical M7 reports remain intact; M8's confirmation is recorded separately below.

**Milestone 8 complete — all 6 steps finished, final Substep 3/3.** A fixed
23-fit validation study compared four retrained feature ablations across three
seeds plus eight one-factor sweeps. Seed-42 selection chose the **feature-only
two-tower with all ID embeddings frozen at zero**. Movie statistics carried much
of the measured benefit; learned IDs did not improve this recipe's NDCG.

After freezing all choices, the single reserved **2022 confirmation** evaluated
four fixed models on **5,576 users**, **105,760 positives**, and identical
exhaustive historical candidates. NDCG@20 was **0.144706** for the selected
tower, **0.084598** for cosine, **0.059706** for MF, and **0.059166** for popularity.
The primary tower-minus-cosine paired difference was **+0.060108**, with 95%
user-bootstrap interval **[0.054138, 0.065633]**, meeting the prespecified criterion
conditional on these fitted models and this cohort. Only **24.76%** of all
observed 2022 positives enter the warm-history benchmark.

The final tower gave **zero top-20 exposure/hits to movies with fewer than 20
prior ratings**, and cosine did better in the small sparse-user segment. These
limitations accompany the aggregate gain. See [research methods/reproduction](docs/research.md),
[actual results and failure analysis](experiments/research/README.md), and
[all validation/confirmation comparisons](experiments/research/2026-11-28-v1/comparison.csv).
The 2022 holdout is now **consumed**, not a tuning set or a reusable fresh test.

**Milestone 9 complete — Step 6/6, final Substep 3/3.** The frozen model now
serves exact top-K recommendations through a Docker-packaged FastAPI prototype.
The exported pre-2022 snapshot covers **73,483 movies** and **193,570 eligible
historical users**, with previously rated movies excluded. The runtime uses
NumPy and exported artifacts without a database or PyTorch dependency.

The final local container measured **3.11 ms HTTP p95** across 300 warmed K=20
requests (100 users, three repeats, concurrency one). Returned IDs matched the
full-sort reference; this is a local measurement, not a production capacity
claim. Exact retrieval met the declared latency budget, so ANN remains deferred.
See the [API runbook](docs/serving.md) and [executed serving evidence](experiments/serving/README.md).
The API is a fixed **2022-01-01** historical snapshot, with no live histories or
new-user onboarding. Next is Milestone 10: final documentation and portfolio presentation.

The ingestion-method benchmark is complete: on the 15,424-rating development
sample, median load times across three measured runs were 0.2052 seconds for
batched INSERT and 0.0671 seconds for COPY. These are local sample measurements,
not full-dataset throughput. See [configuration, actual results, tests, and
limitations](experiments/ingestion/README.md). This engineering benchmark is
separate from the executed recommendation comparisons.

## Local setup

Requirements: Python 3.13 (tested: 3.13.13), Git, Docker Desktop (daemon running).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For returning sessions, start Docker Desktop, then run from the repository root:

```bash
source .venv/bin/activate
docker compose up -d
docker compose exec -T postgres pg_isready -U recsys -d movielens
```

Existing tables and rows persist in the Docker volume. See [data/README.md](data/README.md) for download, verification, and first-time ingestion steps. Do not repeat ingestion on populated tables.

When finished, run `docker compose stop` and `deactivate`. Do not use `docker compose down -v` unless you intend to delete the database volume.

Run unit tests with `python -m pytest -q`. With Docker running and the documented database/artifact prerequisites available, run the full opt-in suite with `RECSYS_TEST_DATABASE=1 RECSYS_TEST_HTTP=1 python -m pytest -q`. The executed suite passed 594 tests. See the [serving runbook](docs/serving.md) for API startup and integration prerequisites. The captured full dependency environment is in `requirements-lock.txt`.

## License and data usage

Code in this repository is for portfolio and learning use. MovieLens data remains subject to [GroupLens dataset terms](https://grouplens.org/datasets/movielens/).
