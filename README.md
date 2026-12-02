# Personalized Movie Recommendation System

An end-to-end movie ranking project built with **PostgreSQL, SQL, Python,
PyTorch, and Docker**. It ingests MovieLens 32M, constructs historical features
in SQL, compares recommendation recipes under global chronological cutoffs,
and serves the selected frozen model through a local FastAPI prototype.

**Status:** all ten planned milestones are complete, including documentation.
This is a measured local research prototype; online impact and production
capacity have not been evaluated.

## What the system does

Given an eligible user's rating history at a fixed cutoff, rank movies they
have not previously rated. The offline objective is to recover **observed
ratings >=4.0 during the following calendar year**. MovieLens has explicit
ratings, not complete exposure or viewing logs. Unrated movies are unknowns,
not observed dislikes; scores are not predicted stars or probabilities.

- **Verified ingestion:** 32,000,204 ratings from 200,948 users, 87,585 movies,
  2,000,072 tags, and 87,585 external-ID mappings. Source checksums, full
  canonical-value comparisons, constraints, and SQL summaries passed.
- **Substantial SQL pipeline:** quality diagnostics, normalized genres,
  cutoff-bound user/movie features, genre affinities, chronological labels,
  candidate catalogs, and integrity checks.
- **Experiments:** popularity, restricted-reference item cosine, logistic matrix
  factorization, and two-tower recipes; 23 validation fits with retrained
  ablations and one reserved 2022 confirmation.
- **Local serving:** exact retrieval over 73,483 historical movies for 193,570
  eligible historical users, with seen-item exclusions and deterministic ties.

Start with the [reproduction guide](docs/reproduction.md),
[results and their limits](docs/results.md), or [API runbook](docs/serving.md).

## Architecture

```mermaid
flowchart LR
    A[Official MovieLens CSVs] --> B[Streaming COPY and full value checks]
    B --> C[PostgreSQL raw tables and validated views]
    C --> D[SQL historical snapshots and chronological datasets]
    D --> E[Baselines and PyTorch towers]
    E --> F[Validation selection and frozen confirmation]
    F --> G[Versioned offline vector and seen-history export]
    G --> H[NumPy exact top-K]
    H --> I[Local FastAPI container]
```

PostgreSQL performs the main relational processing. Python streams CSVs and
bounded SQL exports, trains models, and evaluates rankings. The API uses exported
vectors and complete seen histories without a database or PyTorch dependency.
The detailed [architecture](docs/architecture.md) separates data construction,
model selection, confirmation, and serving.

## Database and SQL engineering

`movies.movie_id` identifies a movie; `ratings` has composite primary key
`(user_id, movie_id)` and a movie foreign key. Ratings use exact numeric storage
with range and half-star constraints; timestamps use Unix seconds in `BIGINT`.
Tag events receive generated IDs to preserve repetitions. IMDb IDs remain text
to preserve leading zeros. No artificial user profile table is required.

Raw source tables remain unchanged. Technical-validity checks currently retain
all rows in `clean` views. Snapshot schemas materialize only events strictly
before their cutoff and normalize the raw pipe-separated genre strings.

For example, [user features](sql/features/004_user_features.sql) use a CTE and
window function to calculate gaps without mixing users' histories:

```sql
SELECT user_id, rating_timestamp,
       LAG(rating_timestamp) OVER (
           PARTITION BY user_id ORDER BY rating_timestamp, movie_id
       ) AS previous_timestamp
FROM history_ratings;
```

This excerpt operates on an already cutoff-filtered history table. Equal-time
events have zero gap; movie ID provides deterministic ordering, not evidence of
which event occurred first. [Genre affinity SQL](sql/features/006_user_genre_features.sql)
uses joins, fractional membership, centered ratings, shrinkage, and `ROW_NUMBER`.
Feature builds and bounded lookups have recorded query-plan evidence.

See [schema decisions](docs/schema.md), [quality findings](docs/data_quality.md),
[feature formulas](docs/features.md), and [actual query plans](experiments/features/README.md).
A full interaction dataframe is never required. PostgreSQL remains a local
single-machine system: multiple snapshots, indexes, WAL, and temporary sorts
need substantially more disk than the source archive; streaming Python does
not eliminate database memory or I/O costs.

## Evaluation and actual results

Features precede a shared UTC cutoff. Supervised labels use 2019; development
validation uses 2020; the original baseline test uses 2021. After validation-only
research selection, one reserved confirmation uses 2022. Learned parameters and
preprocessing remain frozen; permitted historical inputs refresh at each cutoff.

Candidates are the **entire historically rated catalog minus all prior rated
items**, including low-rated items. Evaluation negatives are not sampled.
Training uses 106,496 observed positives and 425,984 sampled unknown contrasts
(**532,480 pairs**, not 32 million model-training examples). Metrics are macro
averages across users with eligible positives; ties break by ascending movie ID.

The final 2022 comparison uses **5,576 users**, **105,760 positive labels**, and
**406,686,137 eligible user/movie candidates per model**:

<!-- confirmation-table:start -->
<table>
<thead><tr><th>Frozen recipe</th><th>Recall@20</th><th>Precision@20</th><th>NDCG@20</th><th>Hit Rate@20</th></tr></thead>
<tbody>
<tr><td>Feature-only two-tower</td><td>0.136807</td><td>0.069414</td><td>0.144706</td><td>0.588594</td></tr>
<tr><td>Restricted-reference cosine</td><td>0.071704</td><td>0.056985</td><td>0.084598</td><td>0.429519</td></tr>
<tr><td>Logistic matrix factorization</td><td>0.053008</td><td>0.041024</td><td>0.059706</td><td>0.359756</td></tr>
<tr><td>Positive-count popularity</td><td>0.050173</td><td>0.039571</td><td>0.059166</td><td>0.336621</td></tr>
</tbody>
</table>
<!-- confirmation-table:end -->

![2022 confirmation NDCG@20 for four frozen recipes](docs/figures/confirmation.png)

Source: [recorded comparison](experiments/research/2026-11-28-v1/comparison.csv).
The primary tower-minus-cosine paired NDCG@20 difference is **+0.060108**, with
95% user-bootstrap interval **[0.054138, 0.065633]** (1,000 resamples).
The relative point gain is **71.05%**, conditional on these fitted models and
this cohort. This does not isolate architecture, include model-selection or
training uncertainty, or establish causal/online impact.

The selected 32-dimensional tower freezes all ID embeddings at zero and uses
historical numerical/genre features. Three-seed retrained ablations indicate
that movie statistics carry much of the measured benefit. Strong aggregate
ranking does not alone establish strong personalization.

**Material limitations:** only **24.76%** of all observed 2022 positives enter
this warm-history benchmark. The tower gives **zero top-20 exposure to movies
with fewer than 20 prior ratings**, and cosine wins in the small 5–19-history
slice (91 users). Static genres/titles lack historical revision logs. Publisher
selection of users with at least 20 lifetime ratings also limits generalization.
Both 2021 and 2022 tests are consumed, not reusable fresh tuning sets.

The [results guide](docs/results.md) separates validation, tests, ablations,
coverage, and serving measurements. Full [research evidence](experiments/research/README.md)
retains failed hypotheses and configurations that did not win.

## Local setup and API

Tested development environment: **Python 3.13.13, PostgreSQL 16, Docker Desktop**,
Git, NumPy/SciPy, Psycopg, PyTorch, FastAPI, and pytest. Actual packages are in
[the full environment lock](requirements-lock.txt); the lean API has its own
[runtime lock](requirements-api-lock.txt). Pandas and scikit-learn were proposed
initially; the implemented pipeline does not require them.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

**A fresh clone contains neither data nor weights nor the exported serving
bundle.** Installation alone cannot start the real recommender. Follow the
[reproduction guide](docs/reproduction.md) for source download, build order,
artifact prerequisites, and the existing study's replay restrictions.

For a returning session with the existing local bundle and Docker running:

```bash
source .venv/bin/activate
docker compose --profile api up -d --build api
curl --fail http://127.0.0.1:8000/health
curl --fail 'http://127.0.0.1:8000/recommendations/1?k=10'
```

Open [interactive API docs](http://127.0.0.1:8000/docs). PostgreSQL is needed for
data work/export, not inference; start it with `docker compose up -d postgres`
when needed. API startup validates bundle integrity. Unknown users return 404;
users with fewer than five historical ratings and invalid inputs return 422.

The API is a fixed **2022-01-01 UTC** snapshot, not live histories or new-user
onboarding. It scores float32 cached vectors with float64 accumulation and
resolves ties deterministically. The final local Docker benchmark measured
**3.11 ms HTTP p95** over 300 warmed K=20 requests (100 users, three repeats,
concurrency one). Exact IDs matched full sorting at the same serving precision.
ANN was deferred because exact retrieval met the declared 100 ms local budget.
No concurrent-load, SLA, production, or ANN speedup claim follows.
See [measured serving evidence](experiments/serving/README.md).

To stop the session without deleting the database:

```bash
docker compose --profile api stop
deactivate
```

## Verification and project map

```bash
python -m pytest -q
# Optional disposable PostgreSQL and localhost HTTP integration tests:
RECSYS_TEST_DATABASE=1 RECSYS_TEST_HTTP=1 python -m pytest -q
```

The full suite passed **594 tests** at M9 and again in the December 2
[final project review](docs/final_review.json). Tests cover SQL
integrity/time boundaries, ranking metrics, feature masks, holdout guards,
artifact corruption, seen exclusions, cutoff ties, and API contracts.
Synthetic tests do not consume the real holdout. M10's documentation checks and
figure reproduction are described in [the completion record](docs/milestone10.md).

- `sql/`: schema, ingestion, validation, cleaning, features, splits, holdout, serving.
- `src/`: streaming data workflows, SQL orchestration, models, evaluation, serving.
- `configs/`: explicit data/feature/training/evaluation/serving contracts.
- `tests/`: unit and opt-in integration checks.
- `experiments/`: versioned aggregate results, configurations, audits, interpretation.
- `docs/`: runbooks, architecture, figures, results, and [portfolio notes](docs/portfolio.md).
- `data/` and `artifacts/`: ignored local sources, datasets, weights, predictions, bundles.

## Dataset attribution and usage

Dataset: GroupLens [MovieLens 32M](https://grouplens.org/datasets/movielens/32m/).
Research use requires acknowledgment; commercial/revenue-bearing use requires
permission, redistribution must retain the terms, and endorsement must not be
implied. See the [publisher's README and usage conditions](https://files.grouplens.org/datasets/movielens/ml-32m-README.html)
and [download/citation instructions](data/README.md). No dataset is redistributed
by this repository. No separate code license has been added.

F. Maxwell Harper and Joseph A. Konstan (2015), *The MovieLens Datasets: History
and Context*, ACM TiiS 5(4). [DOI: 10.1145/2827872](https://doi.org/10.1145/2827872).
