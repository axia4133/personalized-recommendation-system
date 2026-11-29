# Executed Milestone 8 research

The run [`2026-11-28-v1/`](2026-11-28-v1/) uses a predeclared 23-fit development
study, then one reserved calendar-2022 confirmation. No 2021 test score was
recomputed or used to select the new recipe. Raw records, original datasets,
M6/M7 code, and archived experiment evidence remain intact.

## Evidence and reproducibility

- [`plan.json`](2026-11-28-v1/plan.json): all resolved cell configurations, 15
  matched ablation/seed fits, eight one-factor sweeps, source/code identities,
  primary comparison/criterion, and secondary-analysis status before fitting.
- [`validation.json`](2026-11-28-v1/validation.json): all 23 actual runs, losses,
  matched-control check, three-seed statistics, and paired ablation differences.
- [`selection.json`](2026-11-28-v1/selection.json): seed-42 validation winner,
  complete frozen comparator recipes/weights, preprocessing/config identities,
  and primary endpoint/uncertainty method before 2022 access.
- Per-cell JSON files in the run directory preserve completed evaluations,
  including configurations that did not win.
- [`holdout_2022_access.json`](../holdout_2022_access.json): one workspace-wide
  access record, created before pre-2022 feature construction or label access.
- [`confirmation_started.json`](2026-11-28-v1/confirmation_started.json),
  [`holdout_features.json`](2026-11-28-v1/holdout_features.json),
  [`holdout_dataset.json`](2026-11-28-v1/holdout_dataset.json), and
  [`confirmation.json`](2026-11-28-v1/confirmation.json) preserve construction,
  cohort/coverage integrity, scores, segment findings, and paired intervals.
- [`comparison.csv`](2026-11-28-v1/comparison.csv) is the aggregate comparison
  table; [`verification.json`](2026-11-28-v1/verification.json) records final checks.

The [research runbook](../../docs/research.md) defines all estimands, features,
masking, source assumptions, holdout guards, and reproduction constraints.
Local learned arrays, predictions, and per-user metrics remain in ignored
`artifacts/research/2026-11-28-v1/`, not in the repository.

## Actual validation ablations

All 23 models fit the same **532,480 supervised positive/unknown pairs**, with
pre-2019 historical features. Every validation run uses the same **5,716 users**,
**137,217 eligible positives**, **59,952 historical movies**, and
**339,752,118 eligible candidates**. The full seed-42 control exactly reproduced
M7's selected checkpoint/population/target metrics before other findings were
accepted. No evaluation negatives were sampled.

The five matched 32-dimensional, one-epoch recipes use seeds 42/43/44, with
fixed widths, preprocessing, and initialization rules. Mean validation NDCG@20
and sample standard deviation across those three seeds:

- Full: **0.179999 ± 0.003871**.
- No explicit genres: **0.183717 ± 0.006242**.
- No user-history inputs: **0.178226 ± 0.002791**.
- No movie rating/activity statistics: **0.064122 ± 0.000780**.
- No learned IDs: **0.187173 ± 0.002745**.

Paired ablation-minus-full mean NDCG@20 differences are **+0.003719** without
genres, **-0.001773** without user history, **-0.115876** without movie
statistics, and **+0.007175** without IDs. The paired no-ID difference is
positive for all three tested seeds, but this is still a fixed small-budget
recipe study, not every group's best achievable performance after tuning.
No feature contribution or causal/online effect is certified by three seeds.

This is a material qualification of M7's validation gain: **movie statistics
carry much of this recipe's measured benefit**. User-history removal has a
smaller change, and learned IDs/explicit genres do not establish gains here.
The selected no-ID model still uses user-history features; these results do not
prove either zero personalization or strong personalization from architecture
alone. Removing IDs intentionally freezes some parameters, so nominal network
shape matching does not imply equal effective trainable capacity.

Each removal compares against the full control. A combined no-ID/no-user-history
cell was not run, so these experiments do not isolate the marginal personalization
benefit of user history inside the finally selected no-ID variant.

## Configuration sweeps and selection

Eight seed-42, full-feature runs vary output size (16/64), learning rate
(0.0003/0.003), coupled L2 (0/0.001), batch size (1024), or ID dropout (0.4),
one factor at a time. All run for one epoch; batch size changes optimizer-update
and decay-application counts, so these are fixed-epoch recipe comparisons.
Complete values are preserved in the per-cell reports and comparison table.

Validation NDCG@20 for the eight sweeps was **0.174636** (D16), **0.172825**
(D64), **0.127201** (LR 0.0003), **0.154132** (LR 0.003), **0.175567** (zero
L2), **0.189389** (L2 0.001), **0.151924** (batch 1024), and **0.187988**
(ID dropout 0.4). Lower contrast training loss did not consistently yield a
higher ranking metric. No post-result grid expansion occurred.

Selection considered **only seed 42** and chose **`no_ids_seed42`**:
validation NDCG@20 **0.189601**, Recall@20 **0.154255**, Precision@20 **0.103639**,
and Hit Rate@20 **0.702239**. The stronger no-genre seed-43 score **0.190701**
was deliberately ineligible; replicate seeds cannot become a lucky final seed.
The no-ID recipe kept 32 output dimensions, one epoch, and the original other
hyperparameters. Its scalers/vocabularies were not refit after selection.

The recorded validation phase took **107.599 seconds** including exports,
23 fits/evaluations, reports, and freezing. This single local CPU observation
is not a throughput claim or an optimized-budget comparison.

## Reserved 2022 cohort and coverage

After freezing, the existing feature builder created `features_20220101` with
**30,293,045 pre-2022 historical ratings**, **193,618 historical users**, and
**73,483 historically observed movies**. The maximum history timestamp is
**1640995194**, strictly before cutoff **1640995200**. Feature validation returned
zero violations. Recorded feature tables/indexes occupy **3,981,860,864 bytes**;
this excludes WAL, source tables, other snapshots, and temporary storage.

The isolated `datasets_confirmatory_2022` retains **913,105 observed 2022 ratings**
from **9,862 window users**, including **427,119 ratings >=4.0**. Primary ground
truth retains **105,760 positives** for **5,576 ranking users**. The fixed catalog
contains **73,483 movies**, giving **406,686,137 eligible user/movie candidates
per model**. All four models use the same candidate/input and target hashes.

Coverage is **24.76% of all observed 2022 positives**. Positive exclusion counts
are **310,703 cold-user**, **1,146 sparse-user**, and **9,510 no-prior-item-history**
ratings; **485,986 lower ratings** remain recorded as nonpositive labels. There
are **3,911 cold**, **30 sparse**, and **5,921 warm window users**; **345** warm
users have no eligible positives and do not receive undefined Recall/NDCG.
All **193,570 warm historical users** remain counted separately from the
outcome-conditioned ranking cohort. Nothing is deleted from the raw source.

The complete source timeline reconciles **30,293,045 pre-cutoff + 913,105 window
+ 794,054 at/after 2023 = 32,000,204 ratings**. Every holdout integrity/count,
cohort, duplicate, truth, and candidate check returned zero errors. This is an
exhaustive **historical-catalog, warm-history, observed-positive** benchmark,
not all-user quality, complete-preference recall, exposure prediction, or a
claim that historically unrated movies were unavailable or disliked.

## Frozen confirmatory results

All learned weights, scalers, ID maps, cosine references/similarities, mixture
weights, and fallback rules stayed frozen. Only pre-2022 historical inputs and
seen masks refreshed. No model was refit or reselected after access.

- **Selected feature-only tower (`no_ids_seed42`):** Recall@20 **0.136807**,
  Precision@20 **0.069414**, NDCG@20 **0.144706**, Hit Rate@20 **0.588594**.
- **Restricted-reference cosine:** Recall@20 **0.071704**, Precision@20
  **0.056985**, NDCG@20 **0.084598**, Hit Rate@20 **0.429519**.
- **Logistic matrix factorization:** Recall@20 **0.053008**, Precision@20
  **0.041024**, NDCG@20 **0.059706**, Hit Rate@20 **0.359756**.
- **Positive-count popularity:** Recall@20 **0.050173**, Precision@20
  **0.039571**, NDCG@20 **0.059166**, Hit Rate@20 **0.336621**.

The single primary tower-minus-cosine mean paired NDCG@20 difference is
**+0.060108**, with user-paired percentile 95% interval **[0.054138, 0.065633]**
(1,000 resamples, seed 42). Its lower endpoint is positive, so the prespecified
criterion was met **conditional on these fitted models and this cohort**.
The relative point gain is **71.05%**, calculated from unrounded values on the
same window/users. This does not isolate neural architecture as the cause,
include training/model-selection uncertainty, establish online/causal impact,
or guarantee future-period/all-user performance. Other comparisons, Recall,
and all segment findings are secondary/exploratory without multiplicity-adjusted
confirmatory claims. Validation-to-confirmation score differences involve
changed years/populations and are not controlled within-cohort improvements.

## Error analysis: wins and material failures

The tower had **2,294 zero-hit users out of 5,576 (41.14%)** despite every ranking
user having at least one relevant movie. Aggregate improvement is not universal
success. User-history segments show:

- **5–19 prior ratings:** only **91 users**; tower NDCG@20 **0.151062**, cosine
  **0.198568**. Cosine was better in this small sparse-history slice.
- **20–99:** **852 users**; tower **0.124879**, cosine **0.122418**.
- **100–499:** **2,687 users**; tower **0.141087**, cosine **0.081570**.
- **500+:** **1,946 users**; tower **0.158088**, cosine **0.066890**.

Do not infer a production routing rule from this observed test pattern; no gated
model was selected or fitted. The sparse slice has limited support and its
segment result is descriptive. Segment definitions were fixed before access.

The selected tower's training-vocabulary-known users number **2,067** (NDCG@20
**0.145579**); **3,509 unknown-ID users** score **0.144193**. The selected recipe
uses no ID embeddings for either group: these labels indicate supervised-fitting
support, not a live ID branch or zero-history cold start. Their history features
remain available. Recent-within-90-day users number **3,278** and score
**0.128704**, versus **2,298** less-recent users at **0.167534**. These cohorts have
different outcomes/history and do not establish that inactivity improves quality.

**The long-tail failure is substantial.** Movies with **1–19 prior ratings**
number **51,971 catalog items**, with **5,859 relevant labels across 1,789 users**.
The tower recommended **none** of them in top-20: zero exposure, zero hits, zero
conditional Recall/NDCG. The three baselines also had zero exposure/hits there.

For **20–199 prior ratings**, the tower made **6,806 recommendation placements**,
with **329 hits among 10,973 relevant labels** (micro recall **0.029983**).
For **200+ ratings**, it made **104,714 placements**, or **93.90% of all 111,520
placements**, with **7,412 hits among 88,928 labels** (micro recall **0.083348**).
These groups use **all prior rating counts**, whereas baseline popularity scores
use prior **positive** counts. The model is strongly head-focused; its overall
NDCG gain does not solve sparse-item discovery or diversity.

Items absent from the frozen supervised ID vocabulary contain **19,959 relevant
labels**. The feature-only tower produced **4,026 hits** there (micro recall
**0.201714**), while frozen cosine produced zero hits in that common group.
But items appearing **only as sampled unknown training contrasts** contain
**4,888 relevant labels**, with zero tower recommendation exposure/hits.
These are evidence of limited transfer and exposure concentration, not proof
that such items are disliked. This also illustrates why sampled unknown targets
must not be described as genuine negatives.

Item-conditional metrics keep original full-ranking positions and use
category-specific truth/IDCG, averaging only users with relevant truth in that
category. They cannot be added or casually compared as if they shared all
macro denominators. Full user counts, truth/hit counts, exposure counts, catalog
support, and micro recall remain in the machine-readable segment reports.

## Execution, verification, and remaining questions

The confirmation phase recorded **279.147 seconds**, including the new full
historical snapshot, cohort construction/integrity, four exhaustive evaluations,
segments, and paired intervals. This is one local CPU workflow observation,
not serving latency, controlled throughput, or a general speedup claim. The
largest score batch is **64 × 73,483**; additional arrays require memory.

What worked: retrained same-seed removals clarified the feature dependence,
no-ID inference transferred through historical features, and one explicit
reserved confirmation preserved a meaningful temporal evaluation. The original
M7 control reproduced exactly and all 23 validation configurations remain
visible. Source data/model artifacts were not secretly changed to improve scores.

What did not work: learned IDs did not improve this recipe's NDCG; more updates
or alternative learning rates did not automatically improve validation; the
final model still misses the tail completely and loses to cosine on the sparse
user slice. These findings are retained instead of tuned away after confirmation.
No failed or hidden replacement full-data run occurred.

What was learned: the main measured signal is movie statistics, not evidence
that extra embedding complexity alone improves personalization. Item support,
training selection, recency, metadata assumptions, missing exposure logs, and
published-cohort lifetime selection continue to limit interpretation. Three
seeds do not settle optimization variability, and the fixed-epoch sweeps do not
establish converged optima.

Remaining ideas include stronger personalization controls, better long-tail
objectives, balanced sampling, additional seed budgets, and sparse-user routing.
They are **unrun hypotheses**, not promised gains. The 2022 holdout is now
**consumed** and cannot become a tuning set or a fresh test under another run
name. Any new modeling study needs a new explicit held-out policy. Milestone 9
should package the frozen selected model without test-driven model changes.

The immutable global marker retains its initial `access_started_once` record;
completion is evidenced by the linked `confirmation.json`. Ignored artifacts
include weights, scalers, vocabularies, predictions, and per-user metrics. Only
aggregate results/plans/audits are versioned. The original raw source remains
**32,000,204 ratings, 87,585 movies, 2,000,072 tags, and 87,585 links**.

The full suite passed **342 tests**. Final live checks reconciled every macro
score from 23 validation fits and four confirmation models, all user/item
segment denominators and exposures, checkpoint/code/source identities, and
selected-model exact rankings. Six actual known/unfitted-vocabulary users match
brute-force top-20 ordering, and the selected model's complete segment report
was reproduced from saved rankings plus current immutable history/truth. The
primary interval method and access/selection links remain frozen and verified.
