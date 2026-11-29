# Executed Milestone 9 serving prototype

[`2026-11-28-v1/`](2026-11-28-v1/) records the actual local export, native API,
Docker API, offline proof, timing, and frozen-inference audit. No model was
retrained and no new recommendation-quality evaluation was performed.
The [runbook](../../docs/serving.md) describes the precise HTTP/export contract.

## Export and populations

[`export.json`](2026-11-28-v1/export.json) records a **165,016,611-byte** serving
bundle produced in **22.357 seconds** from the frozen pre-2022 snapshot. It
contains **193,618 historical user vectors**, **73,483 movie vectors**, and a
CSR seen-item index covering **30,293,045 prior observed ratings**. All vectors
have 32 dimensions. The selected model is **`no_ids_seed42`**, with ID embeddings
fixed at zero; these are learned historical-feature representations, not learned
ID lookup vectors. No cosine normalization is applied.

**193,570 users** meet the fixed five-rating eligibility threshold. The other
**48 known sparse users** remain in the bundle and receive 422, rather than
being mislabeled unknown. IDs absent from the historical snapshot receive 404.
These supported-user counts describe technical coverage, not measured quality
for all users. The M8 confirmation evaluated only its outcome-conditioned 5,576
users. The 2022 holdout remains consumed and is not used for new model choices.

SQL selected every historical user from feature tables, without future ranking
cohort membership. Metadata checks and all streamed reads shared one explicit
repeatable-read/read-only transaction. Entity encoding batches were 4096 and
history fetch batches 100,000. Original weights, source identities, cutoff,
feature-batch/code hashes, and component checksums are preserved in the manifest.

The bundle is ignored at `artifacts/serving/pre20220101-v1/`, not stored in Git or
baked into the image. Only aggregate/provenance evidence is versioned. Component
validation plus a manifest-last commit prevents partial readiness; exclusive
version creation refuses existing destinations, including empty directories.

## Actual timings and exact retrieval

The deterministic workload samples **100 eligible historical users**, uniformly
without replacement, seed 42, without future labels. Each is requested three
times at **K=20/concurrency 1**, giving **300 timed HTTP requests** per run after
warmup. Pure retrieval compares exact partition selection with full sorting;
method order alternates to reduce fixed order bias. No ANN index is created.

[`native.json`](2026-11-28-v1/native.json):

- Host exact score/exclude/partition: mean **1.563 ms**, p50 **1.407 ms**,
  p95 **2.423 ms**.
- Host full-sort reference: mean **7.130 ms**, p50 **6.796 ms**,
  p95 **9.507 ms**.
- Real native HTTP end-to-end: mean **2.425 ms**, p50 **2.378 ms**,
  p95 **2.941 ms**, p99 **3.328 ms**.
- Native startup-to-ready observation: **571.110 ms**, after client bundle
  validation had warmed filesystem caches; not a cold-cache guarantee.
- Current warmed native-process RSS: **314,933,248 bytes**, not a peak.

[`container_pinned.json`](2026-11-28-v1/container_pinned.json), using the final
digest-pinned image after explicit recreation:

- Real Docker HTTP end-to-end: mean **2.592 ms**, p50 **2.535 ms**,
  p95 **3.106 ms**, p99 **3.366 ms**.
- All 300 HTTP rankings agreed with the portable exact oracle, with **zero
  observed HTTP score difference** in this sampled workload.
- HTTP validation checks returned the expected 422/404/422 for invalid user,
  unknown user, and invalid K.

Pure retrieval fields inside the Docker-labelled benchmark are still **host
reference timings**; they are not in-container kernel measurements. Only the
HTTP field targets the indicated server. The earlier
[`container.json`](2026-11-28-v1/container.json) measurement (HTTP p95 **3.100 ms**)
is retained; the final image was explicitly recreated after digest pinning and
remeasured, rather than selecting the faster number. The native measurement
overlapped image preparation. No controlled native-versus-Docker speedup or
production capacity/SLA is claimed.

Exact full-catalog retrieval met the predeclared local warmed **100 ms p95**
budget at K=20/concurrency 1. ANN/FAISS therefore remains deliberately unimplemented
for this 73,483-item prototype; no approximate-index quality or sublinear scale
is claimed. Full-sort agreement is a retrieval-fidelity check, **not** Recall@K
against user-positive labels. The model's M8 long-tail failure is unchanged.

## Docker and offline operation

[`docker_verification.json`](2026-11-28-v1/docker_verification.json) proves the
actual image served health and 20 recommendations for a real historical user
with **network mode `none`**, a read-only bundle/root filesystem, and **UID 10001**.
It contained **no Torch, SciPy, or PostgreSQL client**. The separate temporary
verification container was removed; the main loopback API remains available.
No PostgreSQL service restart or daemon configuration edit was required.

The Python 3.13.13 official multi-platform base index is pinned to digest
`sha256:aa938a849bcb82dce8f49480f056ab82bf5c1c3ebc294f0430f37b6820e7f286`.
The tested image is Linux/aarch64 with NumPy 2.5.5, FastAPI 0.165.0, and a fully
pinned lightweight runtime lock. The recorded image size is **311,471,432 bytes**,
excluding the mounted bundle, source database, other images, and build cache.
Only Linux/aarch64 was actually exercised.

[`pinned_runtime.json`](2026-11-28-v1/pinned_runtime.json) verifies final in-container
runtime source/lock hashes and confirms the image matches the no-network probe.
Its current warmed RSS sample is **257,134,592 bytes**, not peak memory.
An earlier [`server_runtime.json`](2026-11-28-v1/server_runtime.json) sample is
retained too. RSS depends on page residency, allocator, OS, and workload; mmap
is not zero-RAM serving, and these observations are not a controlled memory
reduction claim or proof that every request has identical resource use.

## Verification and authentic engineering notes

[`verification.json`](2026-11-28-v1/verification.json) checks frozen checkpoint and
bundle checksums, exact histories for ten sampled users, HTTP responses for ten
users, and **320 score pairs against direct frozen PyTorch inference**. Maximum
absolute score difference was **6.699484e-7**, within the declared 1e-5 tolerance;
maximum re-encoded vector difference was **3.576279e-7**. Weights/vectors remain
unchanged float32 values; serving uses explicit float64 dot accumulation to
reduce backend-dependent float32 boundary ties. Prior float32 benchmark rankings
are not claimed bitwise identical on all hardware, and no recommendation-quality
metric was rerun to tune this numerical implementation.

[`final_verification.json`](2026-11-28-v1/final_verification.json) binds all final
records, the pinned running image, runtime files/lock, and the last container
measurement. Original source counts remain **32,000,204 ratings**, **87,585 movies**,
**2,000,072 tags**, and **87,585 links**. The existing M8 experiment remains frozen.

What worked: compact exported vectors/CSR decoupled inference from training and
SQL at request time; exact selection passed exhaustive small examples and the
real full-sort oracle; offline image serving and read-only lifecycle worked.
Review strengthened source-snapshot binding, single-transaction checks, HTTP
policy enforcement, and exclusive manifest publication before the actual export.

What failed and changed: the first Docker build hit HTTP403 at the configured
Docker Hub mirror. Explicit official-registry access succeeded without changing
daemon settings; the tested base digest is now pinned. The first offline probe
used an OCI index ID that Docker could not run; it was retried using the running
service image reference. Initial new API-policy regression tests had a factory
namespace error, corrected before actual export. These were engineering/test
harness failures, not hidden model reruns or changed statistical results.

What was learned: fixed historical serving can be fast without ANN at this
catalog size, but that does not create live updates or solve cold-start quality,
long-tail exposure, metadata versioning, or production reliability. Supported
user IDs and low latency do not establish recommendation quality for every
served user. Concurrent load, online impact, dynamic histories/new users,
production deployment, and ANN experiments remain unimplemented.

The executed full suite passed **594 tests**, including PostgreSQL export and
real localhost HTTP integration. TestClient emitted an upstream httpx deprecation
warning; the actual HTTP/runtime checks passed. Synthetic tests cover component
corruption, dtype/shape/CSR errors, atomic/no-overwrite publication, cutoff ties,
seen exclusions, empty/short pools, source lineage, route bounds, and startup/
shutdown behavior. Running the suite does not require another consumed holdout
attempt. See [the runbook](../../docs/serving.md) for commands and artifact prerequisites.
