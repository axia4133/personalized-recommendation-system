# Milestone 9: frozen historical recommendation API

The local prototype serves the M8-selected **`no_ids_seed42`** model without
retraining, new recommendation-quality evaluation, or changes to consumed test
protocols. It ranks the complete historical catalog exactly from exported
float32 user/movie representations. The API runtime needs NumPy/FastAPI, **not
PyTorch, PostgreSQL, or network access to other services**.

## Serving contract

The snapshot is fixed at **2022-01-01 UTC**. It contains 193,618 historical users,
including 48 with insufficient history; **193,570 users with at least five prior
ratings** are eligible for recommendations. Eligibility is not proof of measured
quality for all those users: M8's outcome-conditioned confirmation cohort had
5,576 users. Export uses all historical users, never future ranking-user labels.

The catalog contains **73,483 historically rated movies**, not all 87,585 source
movies or a current catalog. Exclude every movie previously rated by the user,
including low ratings. Return up to K unique movies by descending score, with
movie ID ascending to resolve ties. Fewer than K available movies yields a
short list; an empty candidate pool yields an empty list.

Supported HTTP routes:

- `GET /health`: readiness, model version, snapshot time, catalog/supported-user
  counts, and exact retrieval mode. Ready means the entire bundle passed checks.
- `GET /recommendations/{user_id}?k=10`: user ID must be a positive PostgreSQL
  integer; K is 1–100 (default 10). Unknown historical ID: 404. Known user with
  fewer than five ratings: 422. Invalid ID/K: 422. Invalid/unready serving data:
  generic 503; invalid startup bundles fail before readiness.
- `/docs`: standard FastAPI schema/explorer for the local API.

Recommendation JSON contains `user_id`, `as_of_utc`, `model_version`, and a list
of `movie_id`, source `title`, and raw `score`. Scores are **not stars or
probabilities**. No route accepts new ratings, new-user onboarding, custom
histories, training requests, schema changes, or live updates. This is a fixed
historical-data prototype, not a current production recommendation service.

## Export and provenance

The existing local database, M8 frozen checkpoint, and recorded selection/source
builds must be available for export. With Docker/PostgreSQL running and `.venv`
active, run once from the repository root:

```bash
VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  python -m src.serving.export_bundle \
  --report experiments/serving/YOUR_NEW_RUN/export.json
```

The default output is ignored `artifacts/serving/pre20220101-v1/`. It already
exists for the recorded execution. Existing version paths/reports are refused;
for another export use `--output artifacts/serving/YOUR_NEW_VERSION` and a new
report path. Do not rerun M8 confirmation to export or serve this model.

Selection, original weights, feature schema/date, snapshot context/relation
identities, and record links must match. All DB lineage checks and feature/history
reads share **one repeatable-read/read-only transaction**. Queries only read frozen
feature/history tables and display metadata; no future target rows are loaded.
Source immutability remains required—relation identities/counts do not detect
arbitrary external in-place value edits.

`sql/serving/` selects all source users, historical movies/titles, and sorted seen
pairs. Entity features are fetched/encoded in 4096-row batches through the frozen
M7/M8 encoder, scalers, genre order, clipping, and zero-ID behavior. A named
cursor streams the 30,293,045 historical pairs in 100,000-row batches into a
preallocated CSR representation. No Python set/dict of the complete interaction
log or dense user/catalog grid is built.

The bundle contains individual `.npy` arrays for IDs, cached user/movie vectors,
counts, seen pointers, and int32 catalog positions, plus `movies.json` and
`manifest.json`. Component checksums, expected dimensions/dtypes, source feature
batch hashes, selection/weight/code lineage, cutoff, and metadata assumptions
are preserved. The code checks int32 capacity before casting catalog positions.

Before publication, the staging bundle is fully validated. Publication exclusively
creates the version directory, links validated components on the same filesystem,
and atomically links **the manifest last** as its commit marker. A directory
without a complete manifest cannot become ready. Existing paths—including empty
directories—are never replaced. Failed staged exports are cleaned up. The final
bundle is immutable/versioned, with no automatic latest-version swapping.

At startup, NumPy loads arrays with `allow_pickle=False` and read-only memory
maps. Validation streams checksums/array checks rather than copying the entire
history, and verifies sorted unique IDs, finite vectors, pointer/count alignment,
strictly ordered per-user seen positions, complete titles, and API policy.
Memory mapping is not zero-RAM serving: resident mapped pages contribute to RSS.
The manifest is an integrity record under local repository control, not a
signature/authentication boundary for arbitrary user-supplied bundles.

Display titles and genre inputs retain the project's static unversioned metadata
limitations. The exported cutoff does not establish historical revision logs.
The selected model's long-tail and sparse-user limitations remain unchanged.

## Exact retrieval and numerical precision

For a request, look up the cached user vector, score all movie vectors, remove
seen positions, and select the top K. The score remains
`dot(user_vector, movie_vector)/sqrt(32)+intercept`; vectors are not normalized
into cosine similarity. Runtime uses **float64 accumulation of unchanged
float32 vectors** to reduce BLAS-backend-dependent float32 boundary ties.
Frozen Torch inference is checked at an explicit 1e-5 score tolerance; exact
bitwise identity with earlier float32 hardware kernels is not claimed.

Partition selection finds the K-th score threshold, includes all strictly
better scores, fills boundary ties by ascending movie ID, and sorts only those
selected entries. It does not sort arbitrary partition winners and lose ties.
Its outputs are checked against full sorting at the same serving precision.
These checks concern **retrieval fidelity**, not Recall@K against positive labels.

For this 73,483-item, 32-dimensional catalog, exact scoring meets the predeclared
local warmed p95 budget of 100 ms at K=20/concurrency 1. ANN/FAISS is therefore
**not implemented**: it would add approximation and index operations without a
measured need for this prototype. No ANN quality, scale, or speedup is claimed.
This remains O(catalog size × dimensions) per request, not sublinear retrieval.

## Start the Docker API

The default bundle must exist first. Build/start **only API**:

```bash
docker compose --profile api up -d --build api
curl --fail http://127.0.0.1:8000/health
curl --fail 'http://127.0.0.1:8000/recommendations/1?k=10'
```

The service has no database dependency and mounts the bundle read-only. The
host port binds to loopback only. The container runs one worker as UID 10001,
with a read-only root filesystem and no PyTorch/SciPy/PostgreSQL client. Build
context excludes data, artifacts, experiments, and environment files. The
Python 3.13.13 official multi-platform base image and all runtime dependencies
are pinned. The tested image is Linux/aarch64; other architectures are not
verified by the recorded run.

**Explicitly name `api`** in the startup command. Bare
`docker compose --profile api up` also includes the project's unprofiled default
PostgreSQL service. We retain that existing default so earlier returning-session
commands keep working. The recorded no-network test used a separate temporary
container with networking disabled; PostgreSQL was left unchanged.

For another existing bundle version:

```bash
RECSYS_BUNDLE_PATH=/absolute/path/to/bundle \
  docker compose --profile api up -d --no-build --force-recreate api
```

Stop just API with `docker compose stop api`. Do not delete database volumes.
Native alternative (stop Docker API first if it owns port 8000):

```bash
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m uvicorn src.serving.api:app --host 127.0.0.1 --port 8000 --workers 1
```

A fresh clone does not contain the ignored model/bundle/data artifacts. Reproduce
prior data/model steps with explicit local source/archive bindings, or provide
the already exported immutable bundle to run the portable API. Source export
is tied to the recorded local snapshot lineage; merely installing packages is
not a complete from-scratch model reproduction. Synthetic tests need no real
bundle; their PostgreSQL/HTTP integrations are separately opt-in.

## Verify and measure

```bash
RECSYS_TEST_DATABASE=1 RECSYS_TEST_HTTP=1 python -m pytest -q

VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m src.serving.benchmark --output experiments/serving/YOUR_NEW_RUN/native.json

VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -m src.serving.benchmark --url http://127.0.0.1:8000 --label docker \
  --output experiments/serving/YOUR_NEW_RUN/container.json
```

The native benchmark starts/stops its own temporary server. The URL benchmark
uses the already running container. Both sample 100 eligible historical users
uniformly without future labels (seed 42), repeat three times at K=20, warm up
HTTP requests, reuse a client connection, and report mean/p50/p95/p99.

Pure exact-selection/full-sort timings in either JSON run **on the host client**;
only HTTP end-to-end timing targets the indicated server. Startup and warm RSS
are separate observations, not peaks. Native startup follows a client bundle
validation that warms filesystem caches. These single local measurements are
not production capacity, concurrent-load testing, cold-start guarantees, or an
SLA. The initial native run overlapped image preparation; no controlled
native-versus-container speedup is asserted. All earlier attempts remain recorded.

The [executed evidence](../experiments/serving/README.md) records actual bundle
counts, latency, offline operation, model-score parity, and limitations.
Reference APIs: [FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/),
[container deployment](https://fastapi.tiangolo.com/deployment/docker/), and
[testing](https://fastapi.tiangolo.com/tutorial/testing/).


## Milestone checkpoint

**Milestone 9/10 complete: Step 6/6, Substep 3/3.** Completed steps:

1. Define the frozen historical inference contract and eligibility policy.
2. Export vectors, complete seen histories, titles, and checked provenance.
3. Implement exact retrieval, seen exclusions, and deterministic cutoff ties.
4. Add API lifecycle, response contracts, and error handling.
5. Package Docker runtime and measure offline operation and local latency.
6. Validate correctness, preserve measured evidence, and document reproduction.

Changes are confined to serving source/SQL/configuration, four serving test
modules, API dependencies/container configuration, recorded serving evidence,
and the README/architecture/runbook documentation. Existing training and
consumed holdout protocols are unchanged. No new recommendation-quality result
is claimed. See [executed checks and limitations](../experiments/serving/README.md).

This increment was committed as `5163bcf`. Milestone 10 now provides the final
[reproduction guide](reproduction.md), [results summary](results.md), and
[portfolio notes](portfolio.md); the recorded serving evidence remains unchanged.
