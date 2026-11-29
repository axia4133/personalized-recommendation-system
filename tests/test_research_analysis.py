"""Synthetic, hand-computed fixed-cohort research analysis examples."""

from copy import deepcopy
from math import log2

import numpy as np
import pytest

from src.evaluation.research_analysis import (
    ablation_summary,
    paired_bootstrap,
    summarize_segments,
)


def segment_inputs():
    return (
        {1: [99, 10, 20], 2: [10], 3: []},
        {1: {10, 20}, 2: {20, 21}, 3: {10}},
        {"activity": {1: "high", 2: "low", 3: "low"}},
        {"popularity": {10: "head", 20: "tail", 21: "tail", 30: "catalog_only", 40: "head"}},
    )


def test_segments_keep_original_positions_and_macro_denominators():
    result = summarize_segments(*segment_inputs())
    overall = result["overall"]
    assert overall["users"] == 3
    assert overall["positive_labels"] == 5
    assert overall["hits_at_20"] == 2
    assert overall["zero_hit_users_at_20"] == 2
    assert overall["micro_recall_at_20"] == pytest.approx(2 / 5)
    assert overall["metrics"]["20"]["recall"] == pytest.approx(1 / 3)
    assert result["user_segments"]["activity"]["low"]["users"] == 2
    assert result["user_segments"]["activity"]["high"]["metrics"]["10"]["recall"] == 1
    head = result["item_segments"]["popularity"]["head"]
    assert head["users"] == 2  # User 2 has no head truth, despite head exposure.
    assert head["positive_labels"] == 2
    assert head["hits_at_20"] == 1
    assert head["metrics"]["20"]["recall"] == 0.5
    assert head["metrics"]["20"]["ndcg"] == pytest.approx(1 / log2(3) / 2)
    assert head["metrics"]["10"]["precision"] == 0.05
    assert head["recommendation_count_at_20"] == 2
    assert head["catalog_items"] == 2
    tail = result["item_segments"]["popularity"]["tail"]
    assert tail["users"] == 2
    assert tail["positive_labels"] == 3
    assert tail["micro_recall_at_20"] == pytest.approx(1 / 3)
    assert tail["metrics"]["20"]["recall"] == 0.5
    assert tail["metrics"]["20"]["ndcg"] == 0.25  # Hit at rank 3, not rank 1.
    assert "catalog_only" not in result["item_segments"]["popularity"]


def test_item_exposure_retains_top20_cutoff_and_frozen_membership():
    ranked = list(range(100, 119)) + [10, 20]
    result = summarize_segments(
        {1: ranked}, {1: {10, 20}}, {},
        {"frozen_id_support": {10: "unknown", 20: "known"}},
    )["item_segments"]["frozen_id_support"]
    assert result["unknown"]["recommendation_count_at_20"] == 1
    assert result["unknown"]["metrics"]["10"]["recall"] == 0
    assert result["unknown"]["metrics"]["20"]["ndcg"] == pytest.approx(1 / log2(21))
    assert result["known"]["recommendation_count_at_20"] == 0
    assert result["known"]["hits_at_20"] == 0


@pytest.mark.parametrize("change", ["prediction_missing", "prediction_extra", "user_missing", "user_extra", "truth_unmapped", "empty_label"])
def test_segment_missing_or_unknown_keys_rejected(change):
    predictions, truth, user_groups, item_groups = segment_inputs()
    if change == "prediction_missing":
        del predictions[3]
    elif change == "prediction_extra":
        predictions[4] = []
    elif change == "user_missing":
        del user_groups["activity"][3]
    elif change == "user_extra":
        user_groups["activity"][4] = "low"
    elif change == "truth_unmapped":
        del item_groups["popularity"][21]
    else:
        item_groups["popularity"][10] = ""
    with pytest.raises(ValueError):
        summarize_segments(predictions, truth, user_groups, item_groups)


def test_segment_empty_truth_duplicates_and_invalid_ks_rejected():
    for predictions, truth, ks in [({}, {}, (10, 20)), ({1: []}, {1: set()}, (10,)),
                                    ({1: [1, 1]}, {1: {1}}, (20,)),
                                    ({1: [1]}, {1: {1}}, (10, 10))]:
        with pytest.raises(ValueError):
            summarize_segments(predictions, truth, {}, {}, ks)


def per_user_fixture():
    def row(ndcg, recall):
        return {"20": {"ndcg": ndcg, "recall": recall}}
    return {
        "cosine": {3: row(0.8, 0.1), 1: row(0.1, 0.3), 2: row(0.4, 0.6)},
        "tower": {2: row(0.5, 0.2), 3: row(0.6, 0.9), 1: row(0.9, 0.5)},
        "other": {1: row(0.1, 0.3), 3: row(0.8, 0.1), 2: row(0.4, 0.6)},
    }


def test_bootstrap_aligns_heterogeneous_users_and_matches_seeded_percentiles():
    data = per_user_fixture()
    result = paired_bootstrap(data, "cosine", replicates=111)
    differences = np.array([[0.8, 0.2], [0.1, -0.4], [-0.2, 0.8]])
    indices = np.random.default_rng(42).integers(0, 3, size=(111, 3))
    expected = np.quantile(differences[indices].mean(axis=1), [0.025, 0.975], axis=0)
    for col, metric in enumerate(("ndcg", "recall")):
        row = result["differences"]["tower"][metric]
        assert row["mean_difference"] == pytest.approx(differences[:, col].mean())
        assert row["percentile_95_interval"] == pytest.approx(expected[:, col])
        assert row["lower_bound_gt_zero"] == bool(expected[0, col] > 0)
    reordered = {m: dict(reversed(list(rows.items()))) for m, rows in reversed(list(data.items()))}
    assert paired_bootstrap(reordered, "cosine", replicates=111) == result
    assert result["scope"] == "conditional_on_fitted_models_and_fixed_cohort"
    assert result["users"] == 3
    assert result["differences"]["other"]["ndcg"]["percentile_95_interval"] == [0, 0]


def test_bootstrap_strict_positive_lower_bound():
    data = per_user_fixture()
    for rows in data.values():
        for row in rows.values():
            row["20"] = {"ndcg": 0, "recall": 0}
    for row in data["tower"].values():
        row["20"] = {"ndcg": 0.25, "recall": 0.5}
    result = paired_bootstrap(data, "cosine")
    assert result["differences"]["tower"]["ndcg"]["lower_bound_gt_zero"] is True
    assert result["differences"]["other"]["ndcg"]["lower_bound_gt_zero"] is False


@pytest.mark.parametrize("change", ["missing_user", "extra_user", "missing_metric", "nan", "missing_comparator", "zero_replicates", "empty"])
def test_bootstrap_rejects_invalid_input(change):
    data = per_user_fixture()
    kwargs = {}
    comparator = "cosine"
    if change == "missing_user":
        del data["tower"][1]
    elif change == "extra_user":
        data["tower"][4] = data["tower"][1]
    elif change == "missing_metric":
        del data["tower"][1]["20"]["ndcg"]
    elif change == "nan":
        data["cosine"][1]["20"]["ndcg"] = float("nan")
    elif change == "missing_comparator":
        comparator = "absent"
    elif change == "zero_replicates":
        kwargs["replicates"] = 0
    else:
        data = {"cosine": {}}
    with pytest.raises(ValueError):
        paired_bootstrap(data, comparator, **kwargs)


def ablation_fixture():
    records = []
    for recipe in ("full", "no_user_id", "no_item_id", "no_genres", "no_history"):
        for index, seed in enumerate((42, 43, 44)):
            control = (0.2, 0.4, 0.6)[index]
            delta = 0 if recipe == "full" else (-0.05, -0.1, -0.15)[index]
            records.append({"recipe_id": recipe, "seed": seed, "ablation": recipe,
                            "kind": "ablation", "metrics": {"20": {
                                "ndcg": control + delta, "recall": control + delta}}})
    return records


def test_three_seed_summary_uses_paired_full_control_and_sample_sd():
    records = ablation_fixture()
    records.append({"kind": "sweep", "recipe_id": "full", "seed": 42})
    result = ablation_summary(records)
    assert result["seeds"] == [42, 43, 44]
    assert result["ablation_run_count"] == 15
    assert result["omitted_sweep_count"] == 1
    full = result["recipes"]["full"]
    assert full["metrics"]["20"]["ndcg"] == pytest.approx({"count": 3, "mean": 0.4, "sample_sd": 0.2})
    mask = result["recipes"]["no_user_id"]
    assert mask["count"] == 3
    assert mask["metrics"]["20"]["ndcg"] == pytest.approx({"count": 3, "mean": 0.3, "sample_sd": 0.15})
    assert mask["paired_differences"]["20"]["ndcg"] == pytest.approx({"count": 3, "mean": -0.1, "sample_sd": 0.05})
    assert full["paired_differences"]["20"]["ndcg"]["sample_sd"] == 0
    assert ablation_summary(list(reversed(records))) == result


@pytest.mark.parametrize("change", ["unequal_seeds", "duplicate", "missing_control", "missing_mask", "bad_seed", "metric_keys", "name", "nan"])
def test_ablation_rejects_unpaired_or_invalid_records(change):
    records = deepcopy(ablation_fixture())
    if change == "unequal_seeds":
        records.pop()
    elif change == "duplicate":
        records.append(deepcopy(records[-1]))
    elif change == "missing_control":
        records = [r for r in records if r["recipe_id"] != "full"]
    elif change == "missing_mask":
        records = [r for r in records if r["recipe_id"] != "no_genres"]
    elif change == "bad_seed":
        records[-1]["seed"] = 45
    elif change == "metric_keys":
        records[-1]["metrics"]["20"]["precision"] = 0.1
    elif change == "name":
        records[-1]["ablation"] = "different"
    else:
        records[-1]["metrics"]["20"]["ndcg"] = float("nan")
    with pytest.raises(ValueError):
        ablation_summary(records)
