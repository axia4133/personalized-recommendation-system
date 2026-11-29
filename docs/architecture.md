# Current local architecture

```mermaid
flowchart TD
    A[Official MovieLens 32M archive] --> B[Ignored local CSV files]
    B --> C[Checksum, CSV profile, canonical source digest]
    B --> D[100-user sample extraction]
    D --> E[Development ratings sample]
    C --> F[Python streaming COPY loader]
    E --> G[Original sample COPY scripts]
    F --> H[PostgreSQL 16: movielens_full]
    F --> I[PostgreSQL 16: movielens metadata]
    G --> I
    H --> J[SQL constraints, indexes, summary]
    I --> J
    J --> K[Streaming source-value verification]
    K --> L[Committed configurations and actual JSON results]
    H --> M[SQL quality diagnostics: complete history]
    M --> N[Measured findings and versioned cleaning decisions]
    H --> O[clean schema: validated source views]
    N --> O
    O --> P[Strictly pre-cutoff frozen history in features schemas]
    P --> Q[SQL user, movie, genre-affinity, and history tables]
    Q --> R[Bounded user-item feature query]
    P --> S[Validation and actual query-plan reports]
    O --> T[2019, 2020, 2021 label windows with cutoff-bound features]
    P --> T
    T --> U[Observed positives, historical catalogs, and ranking cohorts]
    U --> V[Train-only sampled unknown contrasts and bounded training batches]
    P --> W[SQL positive popularity and cutoff-bound inference profiles]
    V --> X[Logistic matrix factorization on fixed supervised pairs]
    T --> Y[Pre-2020 positive sparse matrix and restricted-reference item cosine]
    W --> Z[Exhaustive batched scoring and tested binary ranking metrics]
    X --> Z
    Y --> Z
    Z --> AA[Validation-only selection and frozen checkpoint hashes]
    AA --> AB[One frozen test evaluation and aggregate comparison reports]
    P --> AC[SQL independent user and movie feature exports]
    V --> AD[Two PyTorch towers with train-only preprocessing and ID backoff]
    AC --> AD
    AD --> AE[Six development-validation checkpoints and selected model]
    AE -.-> AF[2022 holdout reservation at M7 close]
    AE --> AG[23 validation fits: paired ablations and one-factor sweeps]
    AG --> AH[Frozen seed42 selection, recipes, source and weight hashes]
    AH --> AI[Global single-access record before pre-2022 feature build]
    AI --> AJ[Isolated 2022 cohort, four fixed models, exact scoring]
    AJ --> AK[Primary paired interval and secondary segment/failure reports]
    AH --> AL[Frozen selected checkpoint and preprocessing]
    P --> AM[Read-only pre-2022 serving SQL: all historical users and seen items]
    AL --> AN[Offline bounded PyTorch vector export and provenance checks]
    AM --> AN
    AN --> AO[Ignored versioned bundle: vectors, seen CSR, titles, manifest]
    AO --> AP[NumPy exact top-K with seen exclusions and deterministic ties]
    AP --> AQ[Local FastAPI container: no database or PyTorch dependency]
```

The two databases share one Docker PostgreSQL service and persistent named
volume. PostgreSQL owns relational storage, integrity constraints, indexing, and
the SQL validation summary. Python handles streaming files and value digests;
SQL also owns quality checks, validated views, chronological datasets,
feature computation, and historical baseline summaries.

The COPY/INSERT benchmark is a separate ordinary table created and removed in
`movielens`; it does not mutate the real ratings. The full loader uses its own
database to preserve the functioning development sample.

SQL quality diagnostics and validated source views are implemented in the full
database. The quality runner profiles a repeatable-read snapshot and installs
views separately; the current rules exclude zero rows. Full-history activity
statistics are report diagnostics, not train-time features.

SQL feature tables and bounded pair lookups are implemented in separate
snapshot schemas in `movielens_full`. The main exploratory snapshot cuts history
strictly before 2020-01-01 UTC; it is not a training split. Static genre labels
are not historically versioned. Context's source-wide counts are diagnostic
metadata and do not enter the pair feature vector.

Chronological train/validation/test datasets are now implemented in
`datasets_calendar_v1`, using pre-2019/pre-2020/pre-2021 features respectively.
Training rows, held-out truth, and candidate rules are separate. Candidate item
sets use history only; outcome-conditioned ranking users and exclusions are
reported explicitly. Only initial training data feeds the sampler and training
batch helper. No dense evaluation user/catalog matrix is stored.

Popularity, restricted-reference item cosine, and logistic matrix factorization
are implemented with executed validation/test comparisons. Python uses bounded
sparse exports, CPU fitting, and 64-user exhaustive scoring batches; raw source
and snapshot tables stay unchanged. Checkpoints/per-user outputs are ignored
local artifacts, while aggregate reports/configurations are versioned. Learned
weights and similarities stay frozen for test; only declared history inputs
refresh. The test has been used and cannot become a new tuning set.

The neural two-tower is now trained and evaluated on development validation.
SQL provides pre-cutoff entity features; each tower encodes independently, with
movie representations cached before exact batched scoring. Genres carry an
explicit static unversioned metadata assumption. Train-only preprocessing and
zero ID embeddings support feature-based inference for unfitted IDs without
changing the common cohort. The observed 2021 test is not rescored; calendar
2022 was reserved at M7's close. M8 subsequently built/scored it once after
freezing a validation-only selection; the earlier reservation/report is historical.

M8 adds one new SQL feature snapshot and one isolated confirmatory schema.
The feature-only selected tower has ID embeddings fixed at zero and uses its
historical numerical/genre inputs. Three-seed retrained removals and fixed sweeps
precede the selection freeze. The global access record prevents repeated fresh
test claims under new run names. All four confirmatory models keep learned
weights/preprocessing frozen and share the same candidates/truth. Paired
uncertainty and segment/exposure failures are reported with explicit denominators.
The 2022 window is now consumed; M9 packages the frozen recipe without retuning.

M9 exports all historical users, independent of held-out outcome eligibility,
from a read-only repeatable-read transaction over the frozen pre-2022 snapshot.
A validated versioned bundle caches user/item vectors, titles, and complete seen
histories. Runtime exact dot-product scoring masks all previously rated movies
and resolves score ties by movie ID. The loopback-bound FastAPI container uses
NumPy without a database connection or PyTorch. Exported data stays ignored;
configuration, source, tests, and measured aggregate reports are versioned.

The API serves a fixed 2022-01-01 snapshot, not dynamic histories or new users.
Exact retrieval met the local latency budget; ANN remains deferred. Offline
quality and local sequential latency do not establish online impact or production
capacity. See [the serving contract and reproduction guide](serving.md).
