# Portfolio presentation and interview notes

These are drafts based on executed records, not new experiments. Choose two or
three bullets to fit the role and retain the qualifiers when discussing them.
The README is the technical entry point; this document helps explain the work.

## Resume bullets

- Built a PostgreSQL/Python recommendation pipeline ingesting and validating
  **32.0M MovieLens ratings**, with relational constraints, full source-value
  verification, and SQL features constructed under global chronological cutoffs.
- Compared recommendation recipes through **23 validation fits** and a frozen
  2022 evaluation on **5,576 users**; achieved **0.1447 NDCG@20** with a feature-only
  PyTorch two-tower versus **0.0846** for item cosine, while documenting cohort
  exclusions and zero long-tail exposure.
- Packaged a frozen recommender in Docker/FastAPI with exact retrieval over
  **73,483 historical movies**; measured **3.11 ms warmed HTTP p95** across 300
  local sequential K=20 requests and validated serving as part of a **594-test**
  project suite.

The second bullet's 71.05% relative point difference is valid only for the same
fixed 2022 cohort/recipes. Prefer absolute metrics when space permits. The third
bullet describes a local prototype, not a deployed production service or an
online recommendation-quality gain. The 594-test count is the executed M9 full
suite, not 594 independent model experiments. Phrase personal ownership honestly:
review the actual code/history and explain which portions you wrote, reviewed,
or developed with AI assistance. Do not imply solo authorship of assisted code.

## Evidence behind the claims

- Ingestion: [full-load report](../experiments/ingestion/full-load.md), including
  32,000,204 ratings, checksums, canonical comparisons, and exact scope.
- SQL: [feature definitions and time contract](features.md), reusable files in
  `sql/features/`, and [actual execution plans](../experiments/features/README.md).
- Study/model: [frozen confirmation](../experiments/research/2026-11-28-v1/confirmation.json),
  [comparison CSV](../experiments/research/2026-11-28-v1/comparison.csv), and
  [ablations/failure analysis](../experiments/research/README.md).
- Serving/test count: [final verification](../experiments/serving/2026-11-28-v1/final_verification.json)
  and [pinned-container benchmark](../experiments/serving/2026-11-28-v1/container_pinned.json).

## A short project walkthrough

Start with the ranking question: predict future observed positive ratings among
historically known, unseen movies. Explain that exposure is missing. Then show
how PostgreSQL owns integrity, as-of histories, feature tables, and split logic.
Describe a baseline before the tower, and why global rather than random or
inconsistent per-user time boundaries protect shared statistics.

Explain the selected model precisely: independent user/movie towers with
historical numerical and genre inputs, 32-dimensional representations, a scaled
dot-product score, and ID embeddings frozen at zero. Training used 532,480
positive/sampled-unknown pairs; the raw ingestion size is not the training-pair
count. Describe why sampled unknowns are contrasts rather than genuine dislikes.

Present the 2022 comparison, its user-paired interval, and its limited cohort.
Then show the uncomfortable result: movie statistics dominate the tested recipe,
all models miss the rarest historical items, and cosine is better for the small
sparse-history slice. Explain that a new intervention would need validation and
a new explicit held-out policy rather than tuning away the observed test result.

Finish with the portable inference bundle: checksummed vectors, complete seen
CSR, read-only startup validation, exact ranking and deterministic ties. Exact
retrieval meets the local budget; adding ANN has no demonstrated need here.

## Questions to be ready to answer in your own words

1. Why is `(user_id, movie_id)` the ratings key, while tags need event identity?
2. Which rows can enter a feature at cutoff T, and what happens exactly at T?
3. How do fractional genre support and shrinkage avoid overcounting/sparse noise?
4. What makes an item a candidate, and what portion of positives is excluded?
5. Why can a lower contrast loss still produce worse NDCG?
6. What does the paired bootstrap interval capture and omit?
7. What do the no-ID and no-movie-statistics ablations actually establish?
8. Why doesn't 193,570-user API eligibility establish quality for all those users?
9. How does top-K threshold selection resolve boundary ties without full sorting?
10. Which files/artifacts does a fresh clone lack, and why does the guard refuse
    another confirmation?

If you cannot explain a part, use its tests and small examples as the next
learning task rather than claiming mastery based on completion alone.

## Unrun follow-up ideas

A combined no-ID/no-user-history control could better test marginal historical
personalization. Alternative sampling/objectives could investigate tail exposure.
More seeds and optimization budgets could probe training variability. Concurrent
load and dynamic-history support would extend serving. These are hypotheses or
engineering ideas, not completed improvements, and require a new scoped plan.
