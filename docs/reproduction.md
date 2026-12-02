# Reproduction and returning sessions

Run commands from the repository root. This guide distinguishes the supported
local workflows from a fresh-clone replay that is **not currently turnkey**.
Archived reports are evidence, not substitutes for missing data or checkpoints.

## Prerequisites and resources

The recorded environment uses Python 3.13.13, PostgreSQL 16 in Docker Desktop,
Git, and a Python virtual environment. The API image was tested on Linux/aarch64;
model work ran locally on CPU. A GPU, cloud account, Spark, and FAISS are not
required. Python locks capture tested packages, not bitwise reproducibility
across all operating systems or numerical backends.

Allow disk space for extracted CSVs, the archive, the database, multiple historical
snapshots, indexes, WAL, temporary sorts, and ignored model/prediction artifacts.
The initial ingested database measured 2,855,525,399 bytes; the pre-2022 feature
snapshot tables/indexes alone measured 3,981,860,864 bytes. Neither is total
project storage or a minimum disk requirement. The serving bundle measured
165,016,611 bytes, and the API image 311,471,432 bytes excluding the bundle.
These are recorded observations; no minimum-RAM requirement was benchmarked.

```bash
git clone https://github.com/axia4133/personalized-recommendation-system.git
cd personalized-recommendation-system
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

Docker Compose supplies development-only local credentials in its configuration.
It exposes PostgreSQL on host port 5432 and the API only on loopback port 8000.
The API is a local prototype without authentication; production exposure is
outside its contract.

## Returning to this existing workspace

Start Docker Desktop. Inspect your repository before changing it:

```bash
cd ~/repos/personalized-recommendation-system
git status -sb
source .venv/bin/activate
```

For database work/export:

```bash
docker compose up -d postgres
docker compose exec -T postgres pg_isready -U recsys -d movielens_full
```

For inference with the existing bundle (no database required):

```bash
docker compose --profile api up -d --build api
curl --fail http://127.0.0.1:8000/health
curl --fail 'http://127.0.0.1:8000/recommendations/1?k=10'
```

Then open <http://127.0.0.1:8000/docs>. The expected health response identifies
`no_ids_seed42`, cutoff `2022-01-01T00:00:00+00:00`, 73,483 movies, 193,570
supported users, and exact retrieval. These counts describe the saved bundle,
not a new check of the live database. API startup checks the bundle components.

At session end:

```bash
docker compose --profile api stop
deactivate
```

Do not use `docker compose down -v` to pause: it deletes the persistent database.
Ignored `data/` and `artifacts/` contents are local-only and are **not backed up
by Git push**. Preserve them separately if moving machines.

## Fresh clone: data construction order

Use new report names and build schemas. Existing populated targets and completed
reports are deliberately refused. Do not run ingestion merely to resume a
session. The following are instructions for reproduction, not a claim that a
fresh-machine end-to-end replay was executed in Milestone 10.

1. [Download and verify](../data/README.md#download-and-verify) the official
   archive; review the publisher terms. Source CSVs stay in `data/raw/ml-32m/`.
2. Start PostgreSQL. For the small development load follow
   [the sample workflow](../data/README.md#reproduce-the-development-load).
   For the full pipeline use the [separate full database loader](ingestion.md#full-load-into-a-new-database):
   `python src/data/ingest_movielens.py --scope full --database movielens_full --output experiments/ingestion/YOUR_NEW_RUN.json`.
   The sample and sample-method benchmark are learning/engineering artifacts,
   not a prerequisite training population for full-data modeling.
3. Run the [quality audit and validated-view workflow](data_quality.md#reproduction-and-outputs)
   before temporal processing. Preserve findings rather than silently dropping
   missing genres, sparse entities, or ambiguous dates.
4. Build [cutoff-bound SQL features](features.md#build-and-reproduce), then
   [chronological datasets](temporal_datasets.md#reproduce). Builders can create
   missing matching feature snapshots and refuse mismatched reuse. Expect
   separate pre-2019/pre-2020/pre-2021 snapshots and calendar datasets.
5. Follow [baseline fitting and selection](evaluation.md#reproduce-fitting-selection-and-test)
   in order, using new run names. Test windows are historical replay evidence,
   not fresh generalization evidence just because this is a new clone.
6. [Tower development](two_tower.md#reproduce) needs the locally reproduced
   baseline reports/checkpoints. Copy configurations and bind them to the new
   local report paths; do not overwrite the committed archival evidence.
7. The **recorded M8 selected-model replay is guarded**, as described below.
   Installation and rerunning the earlier builders alone do not create the
   selected checkpoint expected by the default serving exporter.

Follow individual runbooks for every argument, prerequisite, and validation.
Default model configurations reference archived run paths and local relation
identities. New paths/source builds need explicit compatible bindings; matching
row counts alone do not establish the same lineage.

## The consumed-study boundary and artifact restoration

`experiments/holdout_2022_access.json` is committed and records the consumed 2022
reservation. The research validation/confirmation commands intentionally refuse
another cycle while that marker exists. A new directory or clone is not a new
unexamined test. **Do not delete markers, replace reports, bypass hash checks,
or rerun confirmation to make the API start.**

On the original workspace, frozen selected weights are at
`artifacts/research/2026-11-28-v1/no_ids_seed42.npz`; the portable bundle is at
`artifacts/serving/pre20220101-v1/`. Both are ignored. To run elsewhere, restore
the existing immutable bundle from your own backup and follow the API runbook;
serving does not need the original database/checkpoint once exported. Treat
movie titles and all derived artifacts according to the dataset terms.

To export anew, the [export runbook](serving.md#export-and-provenance) requires
the frozen checkpoint, recorded selection, and original compatible SQL snapshot
lineage. It accepts a new output version/report and refuses existing paths.
A recreated database has different relation identities and cannot automatically
satisfy archival provenance. No automatic migration or complete fresh-clone
retraining/rebinding workflow for the final selected recipe is supplied.
That is a documented reproducibility limitation, not a completed capability.
Further modeling needs an explicitly revised study and held-out policy;
M10 makes no such model or protocol change.

## Tests without real held-out evaluation

```bash
python -m pytest -q
# Start PostgreSQL first, then opt into disposable DB and localhost HTTP tests:
RECSYS_TEST_DATABASE=1 RECSYS_TEST_HTTP=1 python -m pytest -q
```

The default suite skips opt-in integrations. Database tests create disposable
synthetic fixtures; HTTP integrations start temporary local servers. They do
not need the real MovieLens bundle or consume the recorded holdout. Run tests
sequentially with data/model jobs. The M9 full-suite record is 594 passes;
M10 separately validates documentation/figure data and unchanged evidence.

Documentation figures use an optional separate plotting environment, not the
frozen ML runtime. See [figure reproduction](figures/README.md). To check local
Markdown links, reported table values, and archived source/evidence hashes:

```bash
python docs/verify_documentation.py
```

## Common startup failures

- **Docker cannot connect:** start Docker Desktop and wait for the daemon.
- **Bundle mount missing:** restore the actual ignored bundle; a new empty
  directory or pip install cannot supply model data.
- **API startup rejects hashes/shapes:** inspect the bundle version and source
  provenance; do not disable validation or edit manifest hashes to force readiness.
- **Report/table already exists:** reuse verified artifacts or choose a new
  explicit build/report path. Do not truncate or overwrite a completed study.
- **Port already allocated:** stop the other local service before binding 8000;
  the native and container API cannot both own the same port.
