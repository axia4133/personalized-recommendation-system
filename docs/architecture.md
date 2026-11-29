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
    AE -.-> AF[Reserved 2022 confirmatory holdout: not built or scored]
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
2022 is reserved and remains unbuilt/unscored pending later frozen experiments.

An API and ANN retrieval remain planned. Offline results do not establish online
impact or production-scale serving.
