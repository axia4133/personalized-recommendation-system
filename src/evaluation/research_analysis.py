"""Pure, fixed-cohort research summaries; no fitting, selection, or data access.

All returned metric cutoffs are string keys, matching runner JSON artifacts.
Segment rows contain ``users``, ``positive_labels``, ``hits_at_20``,
``micro_recall_at_20``, ``zero_hit_users_at_20``, and ``metrics``. Empty item
categories (including catalog-only categories) are omitted.
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from numbers import Integral, Real

import numpy as np

from src.evaluation.metrics import evaluate_rankings


def _name(value, context):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a nonempty string")


def _id(value, context):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{context} must be a positive integer")


def _number(value, context):
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{context} must be a finite number")
    return float(value)


def _segment_row(predictions, truth, ks):
    metrics = evaluate_rankings(predictions, truth, ks)
    hits = [len(set(predictions[u][:20]) & truth[u]) for u in sorted(truth)]
    positives = sum(len(items) for items in truth.values())
    return {
        "users": len(truth),
        "positive_labels": positives,
        "hits_at_20": sum(hits),
        "micro_recall_at_20": sum(hits) / positives,
        "zero_hit_users_at_20": sum(h == 0 for h in hits),
        "metrics": {str(k): asdict(value) for k, value in metrics.items()},
    }


def summarize_segments(
    predictions: Mapping[int, list[int]],
    truth: Mapping[int, set[int]],
    user_groups: Mapping[str, Mapping[int, str]],
    item_groups: Mapping[str, Mapping[int, str]],
    ks: Sequence[int] = (10, 20),
) -> dict:
    """Macro-score user slices and category-specific truth at original ranks.

    Each user label mapping must cover exactly the truth cohort. Each item
    mapping must cover every truth item; extra catalog items are allowed and
    predictions need not have category labels. Item slices average only users
    with a nonempty category truth. Overall counts retain every cohort user,
    including empty predictions. The explicitly named count fields always use
    cutoff 20, even when ``ks`` requests other metric cutoffs. Item rows also
    report ``recommendation_count_at_20`` across ALL cohort users (counting
    mapped recommendations only) and ``catalog_items`` from the supplied map.
    Labels are authoritative, including frozen vocabulary support labels;
    membership never depends on which model produced the predictions.
    """
    overall = _segment_row(predictions, truth, ks)
    users = set(truth)
    items = set().union(*truth.values())
    for groups, required, exact, context in (
        (user_groups, users, True, "User"),
        (item_groups, items, False, "Item"),
    ):
        for group, labels in groups.items():
            _name(group, "Group name")
            if (exact and set(labels) != required) or not required <= set(labels):
                raise ValueError(f"{context} group {group!r} must cover "
                                 + ("exactly the cohort users" if exact else "all truth items"))
            for identifier, category in labels.items():
                _id(identifier, f"{context} ID")
                _name(category, "Category")

    user_segments = {}
    for group, labels in sorted(user_groups.items()):
        rows = {}
        for category in sorted(set(labels.values())):
            selected = {u: truth[u] for u in sorted(truth) if labels[u] == category}
            rows[category] = _segment_row({u: predictions[u] for u in selected}, selected, ks)
        user_segments[group] = rows

    item_segments = {}
    for group, labels in sorted(item_groups.items()):
        rows = {}
        for category in sorted({labels[i] for i in items}):
            selected = {}
            for user in sorted(truth):
                relevant = {i for i in truth[user] if labels[i] == category}
                if relevant:
                    selected[user] = relevant
            rows[category] = _segment_row({u: predictions[u] for u in selected}, selected, ks)
            rows[category]["recommendation_count_at_20"] = sum(
                labels.get(item) == category
                for user in sorted(truth) for item in predictions[user][:20]
            )
            rows[category]["catalog_items"] = sum(c == category for c in labels.values())
        item_segments[group] = rows
    return {"overall": overall, "user_segments": user_segments, "item_segments": item_segments}


def paired_bootstrap(per_user, comparator, seed=42, replicates=1000):
    """Paired-user percentile 95% intervals for other models minus comparator.

    Uses NDCG and recall at ``'20'``. Users and models are sorted, and each
    comparison uses identical seeded resamples, independent of mapping order.
    Inference is conditional on fitted models and the supplied fixed cohort;
    this does not estimate fitting uncertainty or population/causal effects.
    """
    if comparator not in per_user:
        raise ValueError("Comparator must be present")
    if isinstance(replicates, bool) or not isinstance(replicates, Integral) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    baseline = per_user[comparator]
    if not baseline:
        raise ValueError("Bootstrap cohort must not be empty")
    for user in baseline:
        _id(user, "User ID")
    users = sorted(baseline)
    metrics = ("ndcg", "recall")
    arrays = {}
    for model, rows in per_user.items():
        _name(model, "Model ID")
        if set(rows) != set(baseline):
            raise ValueError("Paired bootstrap users must exactly match")
        for user in rows:
            _id(user, "User ID")
        try:
            arrays[model] = np.array([
                [_number(rows[u]["20"][m], f"{model}/{u}/{m}") for m in metrics]
                for u in users
            ])
        except (KeyError, TypeError) as exc:
            raise ValueError("Every user requires ndcg and recall at '20'") from exc
    differences = {}
    for model in sorted(arrays):
        if model == comparator:
            continue
        values = arrays[model] - arrays[comparator]
        rng = np.random.default_rng(seed)
        distribution = np.empty((replicates, len(metrics)))
        for start in range(0, replicates, 64):
            stop = min(start + 64, replicates)
            indices = rng.integers(0, len(users), size=(stop - start, len(users)))
            distribution[start:stop] = values[indices].mean(axis=1)
        limits = np.quantile(distribution, [0.025, 0.975], axis=0)
        differences[model] = {
            metric: {"mean_difference": float(values[:, col].mean()),
                     "percentile_95_interval": limits[:, col].tolist(),
                     "lower_bound_gt_zero": bool(limits[0, col] > 0)}
            for col, metric in enumerate(metrics)
        }
    return {
        "comparator": comparator, "k": 20, "users": len(users),
        "seed": int(seed), "replicates": int(replicates),
        "method": "paired_user_percentile_bootstrap",
        "scope": "conditional_on_fitted_models_and_fixed_cohort",
        "differences": differences,
    }


def _stats(values):
    return {"count": len(values), "mean": float(np.mean(values)),
            "sample_sd": float(np.std(values, ddof=1))}


def ablation_summary(results):
    """Summarize four named masks and full control on seeds 42, 43, 44.

    Records with kind ``sweep`` are excluded entirely. Ablation records use a
    unique recipe_id per mask and a nonempty ``ablation`` label consistent
    across seeds. ``full`` is the control recipe_id. Metric sets at ``'20'``
    must match across all included records. Each recipe reports per-metric
    count/mean/sample_sd for values and same-seed differences (recipe - full).
    """
    recipes = {}
    metric_names = None
    sweep_count = 0
    for result in results:
        if result.get("kind") == "sweep":
            sweep_count += 1
            continue
        if result.get("kind") != "ablation":
            raise ValueError("Result kind must be ablation or sweep")
        try:
            recipe, seed, label = result["recipe_id"], result["seed"], result["ablation"]
            _name(recipe, "Recipe ID")
            _name(label, "Ablation name")
            if isinstance(seed, bool) or not isinstance(seed, Integral) or seed not in (42, 43, 44):
                raise ValueError("Ablation seeds must be 42, 43, 44")
            metrics = result["metrics"]["20"]
            if not metrics or not {"ndcg", "recall"} <= set(metrics):
                raise ValueError("Ablation metrics require ndcg and recall at '20'")
            for metric in metrics:
                _name(metric, "Metric name")
            if metric_names is None:
                metric_names = set(metrics)
            if set(metrics) != metric_names:
                raise ValueError("Ablation metric keys must match")
            values = {m: _number(v, m) for m, v in metrics.items()}
        except (KeyError, TypeError) as exc:
            raise ValueError("Incomplete ablation record") from exc
        entry = recipes.setdefault(recipe, {"ablation": label, "runs": {}})
        if label != entry["ablation"]:
            raise ValueError("Ablation name must be consistent for each recipe")
        if seed in entry["runs"]:
            raise ValueError("Duplicate recipe/seed")
        entry["runs"][seed] = values
    if "full" not in recipes or len(recipes) != 5:
        raise ValueError("Require full control and four named ablation masks")
    if len({r["ablation"] for key, r in recipes.items() if key != "full"}) != 4:
        raise ValueError("Require four distinct ablation names")
    seeds = [42, 43, 44]
    for entry in recipes.values():
        if set(entry["runs"]) != set(seeds):
            raise ValueError("All ablation recipes must have equal seeds 42, 43, 44")
    control = recipes["full"]["runs"]
    summaries = {}
    for recipe, entry in sorted(recipes.items()):
        runs = entry["runs"]
        summaries[recipe] = {
            "ablation": entry["ablation"], "count": len(runs),
            "metrics": {"20": {m: _stats([runs[s][m] for s in seeds])
                                for m in sorted(metric_names)}},
            "paired_differences": {"20": {
                m: _stats([runs[s][m] - control[s][m] for s in seeds])
                for m in sorted(metric_names)}},
        }
    return {"control": "full", "seeds": seeds, "k": 20,
            "ablation_run_count": sum(len(r["runs"]) for r in recipes.values()),
            "omitted_sweep_count": sweep_count, "recipes": summaries}
