"""Small, independent numerical checks for the local baseline model APIs."""

from itertools import product

import numpy as np
import pytest
import torch

from src.models.baselines import FittedMF, ItemCosine, lookup_ids, popularity_scores, top_k


def brute_force_top_k(scores, movie_ids, seen, k):
    excluded = set(seen)
    candidates = [(int(movie), float(score)) for movie, score in zip(movie_ids, scores)
                  if movie not in excluded]
    return [movie for movie, _ in sorted(candidates, key=lambda pair: (-pair[1], pair[0]))[:k]]


def test_top_k_matches_brute_force_for_every_small_score_and_seen_pattern():
    catalog = np.array([2, 7, 11, 30])
    for scores in product([-1.0, 0.0, 1.0], repeat=len(catalog)):
        for mask in product([False, True], repeat=len(catalog)):
            seen = catalog[np.array(mask)]
            for k in (1, 2, 4, 6):
                assert top_k(scores, catalog, seen, k) == brute_force_top_k(scores, catalog, seen, k)


def test_top_k_large_boundary_tie_and_duplicate_seen_ids():
    catalog = np.arange(1, 258) * 3
    scores = np.zeros(len(catalog))
    scores[-3:] = [2, 3, 2]
    seen = [3, 3, 9, int(catalog[-2])]
    expected = [int(catalog[-3]), int(catalog[-1]), 6, 12, 15, 18, 21]
    assert top_k(scores, catalog, seen, 7) == expected
    assert top_k(scores, catalog, seen, 7) == brute_force_top_k(scores, catalog, seen, 7)


def test_top_k_empty_catalog_and_all_seen():
    assert top_k([], [], [], 3) == []
    assert top_k([1, 2], [10, 20], [20, 10], 3) == []


@pytest.mark.parametrize("k", [0, -1, True, 1.5, "2", None, np.int64(2)])
def test_top_k_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="K must be positive"):
        top_k([1, 2], [10, 20], [], k)


@pytest.mark.parametrize("bad_score", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("seen", [[], [10]])
def test_top_k_rejects_nonfinite_scores_even_for_seen_items(bad_score, seen):
    with pytest.raises(ValueError, match="Scores must be finite"):
        top_k([bad_score, 1], [10, 20], seen, 1)


@pytest.mark.parametrize("scores,catalog", [([1], [10, 20]), ([[1, 2]], [[10, 20]])])
def test_top_k_rejects_nonmatching_or_nonvector_inputs(scores, catalog):
    with pytest.raises(ValueError, match="matching vectors"):
        top_k(scores, catalog, [], 1)


@pytest.mark.parametrize("catalog", [[0, 10], [-1, 10], [10, 10], [20, 10]])
def test_top_k_rejects_invalid_catalog_order_or_ids(catalog):
    with pytest.raises(ValueError, match="positive and strictly ascending"):
        top_k([1, 2], catalog, [], 1)


@pytest.mark.parametrize("seen", [[1], [15], [30], [10, 30]])
def test_top_k_rejects_incomplete_historical_catalog(seen):
    with pytest.raises(ValueError, match="outside the historical catalog"):
        top_k([1, 2], [10, 20], seen, 1)


def test_lookup_ids_masks_unknowns_below_between_and_above_vocabulary():
    vocabulary = np.array([10, 30, 70])
    indices, known = lookup_ids([100, 10, 0, 30, 20, 70, 10], vocabulary)
    np.testing.assert_array_equal(known, [False, True, False, True, False, True, True])
    assert np.all((0 <= indices) & (indices < len(vocabulary)))
    np.testing.assert_array_equal(vocabulary[indices[known]], [10, 30, 70, 10])
    empty_indices, empty_known = lookup_ids([], vocabulary)
    assert empty_indices.size == empty_known.size == 0
    with pytest.raises(ValueError, match="vocabulary is empty"):
        lookup_ids([1], [])


def test_popularity_is_log_count_normalized_with_zero_and_empty_support():
    result = popularity_scores([0, 1, 3, 7])
    np.testing.assert_allclose(result, [0, 1 / 3, 2 / 3, 1], rtol=1e-6)
    assert result.dtype == np.float32
    # The denominator is floored at one, even when max log-count is smaller.
    np.testing.assert_allclose(popularity_scores([0, 1]), [0, np.log(2)], rtol=1e-6)
    np.testing.assert_array_equal(popularity_scores([0, 0]), [0, 0])
    assert popularity_scores([]).size == 0


@pytest.mark.parametrize("bad_count", [-1, np.nan, np.inf, -np.inf])
def test_popularity_rejects_invalid_counts(bad_count):
    with pytest.raises(ValueError, match="finite and nonnegative"):
        popularity_scores([0, bad_count, 2])


@pytest.fixture
def cosine():
    # Binary columns: 10={1,2}, 20={1,3}, 30={1,2,3}, 40={4}, 50={}.
    pairs = np.array([(1, 10), (1, 20), (1, 30), (2, 10), (2, 30),
                      (3, 20), (3, 30), (4, 40)])
    return ItemCosine.fit(pairs, np.array([10, 20, 30, 40, 50]),
                          reference_items=10, max_neighbors=10)


def test_binary_cosine_matches_hand_computed_matrix_with_zero_self_edges(cosine):
    shared = 2 / np.sqrt(6)
    expected = [[0, 0.5, shared, 0], [0.5, 0, shared, 0],
                [shared, shared, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    np.testing.assert_array_equal(cosine.anchor_ids, [10, 20, 30, 40])
    assert cosine.training_positive_rows == 8
    actual = cosine.weights_for_catalog(cosine.item_ids, neighbors=4).toarray()
    np.testing.assert_allclose(actual, expected, atol=1e-7)
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(np.diag(actual[:4]), np.zeros(4))


def test_cosine_truncation_breaks_neighbor_ties_by_item_id(cosine):
    matrix = cosine.weights_for_catalog([30, 20, 10], neighbors=1).toarray()
    shared = 2 / np.sqrt(6)
    np.testing.assert_allclose(matrix, [[shared, 0, 0, 0], [0, 0, shared, 0],
                                       [0, 0, shared, 0]], atol=1e-7)
    pairs = np.array([(1, 30), (2, 20), (3, 10)])
    limited = ItemCosine.fit(pairs, np.array([10, 20, 30, 40]), 2, 1)
    np.testing.assert_array_equal(limited.anchor_ids, [10, 20])
    np.testing.assert_array_equal(limited.neighbor_indices, np.zeros((4, 1), dtype=int))


def test_cosine_catalog_alignment_gives_new_items_zero_weights(cosine):
    matrix = cosine.weights_for_catalog([99, 30, 5, 50, 25, 10], 4).toarray()
    shared = 2 / np.sqrt(6)
    np.testing.assert_allclose(matrix, [[0, 0, 0, 0], [shared, shared, 0, 0],
                                       [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0],
                                       [0, 0.5, shared, 0]], atol=1e-7)


@pytest.mark.parametrize("neighbors", [0, 5])
def test_cosine_rejects_neighbor_counts_outside_fitted_support(cosine, neighbors):
    with pytest.raises(ValueError, match="exceeds fitted support"):
        cosine.weights_for_catalog([10], neighbors)


@pytest.mark.parametrize("pairs,message", [([(1, 10), (1, 10)], "unique"),
                                           ([(1, 10), (2, 99)], "inside the fitting catalog")])
def test_cosine_rejects_duplicate_pairs_and_items_outside_fitting_catalog(pairs, message):
    with pytest.raises(ValueError, match=message):
        ItemCosine.fit(pairs, np.array([10, 20]), 2, 2)


def test_cosine_selects_reference_items_by_support_then_id_and_ignores_pair_order():
    pairs = np.array([(1, 10), (1, 20), (1, 30), (2, 10), (2, 30), (3, 20), (3, 30)])
    catalog = np.array([10, 20, 30, 40])
    fitted = ItemCosine.fit(pairs, catalog, reference_items=2, max_neighbors=2)
    reordered = ItemCosine.fit(pairs[::-1], catalog, reference_items=2, max_neighbors=2)
    np.testing.assert_array_equal(fitted.anchor_ids, [10, 30])
    shared = 2 / np.sqrt(6)
    np.testing.assert_allclose(fitted.weights_for_catalog(catalog, 2).toarray(),
                               [[0, shared], [0.5, shared], [shared, 0], [0, 0]], atol=1e-7)
    for key, value in vars(fitted).items():
        np.testing.assert_array_equal(getattr(reordered, key), value)


def test_cosine_rejects_no_positive_observations():
    with pytest.raises(ValueError, match="needs positive observations"):
        ItemCosine.fit(np.empty((0, 2), dtype=int), np.array([10, 20]), 2, 2)


def test_cosine_profiles_refresh_scores_without_changing_fitted_state(cosine):
    state = {key: value.copy() if isinstance(value, np.ndarray) else value
             for key, value in vars(cosine).items()}
    weights = cosine.weights_for_catalog([10, 20, 30, 40, 50, 99], 4)
    before = cosine.profiles([[10, 10, 50, 99], [], [5]])
    after = cosine.profiles([[10, 20, 50, 99], [], [5]])
    np.testing.assert_array_equal(before, [[1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    np.testing.assert_array_equal(after, [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    shared = 2 / np.sqrt(6)
    np.testing.assert_allclose(weights @ before[0], [0, 0.5, shared, 0, 0, 0], atol=1e-7)
    np.testing.assert_allclose(weights @ after[0], [0.5, 0.5, 2 * shared, 0, 0, 0], atol=1e-7)
    np.testing.assert_array_equal(cosine.profiles([[10]]), before[:1])
    for key, value in state.items():
        np.testing.assert_array_equal(getattr(cosine, key), value)


def test_cosine_npz_roundtrip_preserves_weights_and_profiles(cosine, tmp_path):
    path = tmp_path / "cosine.npz"
    cosine.save(path)
    restored = ItemCosine.load(path)
    for key, value in vars(cosine).items():
        np.testing.assert_array_equal(getattr(restored, key), value)
    np.testing.assert_array_equal(restored.weights_for_catalog([99, 30, 10], 2).toarray(),
                                  cosine.weights_for_catalog([99, 30, 10], 2).toarray())
    np.testing.assert_array_equal(restored.profiles([[20, 99], []]),
                                  cosine.profiles([[20, 99], []]))


@pytest.fixture
def mf_config():
    return dict(seed=17, torch_threads=1, mf_learning_rate=0.08, mf_weight_decay=0.0,
                mf_epochs=60, mf_batch_size=5)


@pytest.fixture
def torch_state():
    # fit changes global Torch settings; keep these local to our tests.
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    with torch.random.fork_rng(devices=[]):
        try:
            yield
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def test_mf_seeded_cpu_training_is_reproducible_and_learns_tiny_fixed_data(
    mf_config, torch_state, tmp_path,
):
    pairs = np.array([(user, item, int(column == row))
                      for row, user in enumerate([7, 19, 42])
                      for column, item in enumerate([10, 30, 80, 90])])
    first, losses = FittedMF.fit(pairs, dimensions=3, config=mf_config)
    second, repeated_losses = FittedMF.fit(pairs, dimensions=3, config=mf_config)
    assert len(losses) == mf_config["mf_epochs"]
    assert np.isfinite(losses).all()
    assert losses[-1] < 0.25 * losses[0]
    np.testing.assert_array_equal(losses, repeated_losses)
    for key, value in vars(first).items():
        np.testing.assert_array_equal(getattr(second, key), value)
    np.testing.assert_array_equal(first.user_ids, [7, 19, 42])
    np.testing.assert_array_equal(first.item_ids, [10, 30, 80, 90])
    np.testing.assert_array_equal(first.positive_item_ids, [10, 30, 80])
    assert first.intercept == pytest.approx(np.log(1 / 3), abs=1e-6)
    scores = first.score(first.user_ids, first.item_ids, np.zeros(4), weight=1)
    labels = pairs[:, 2].reshape(3, 4).astype(bool)
    assert scores[labels].min() > 0.9
    assert scores[~labels].max() < 0.1

    path = tmp_path / "mf.npz"
    first.save(path)
    restored = FittedMF.load(path)
    for key, value in vars(first).items():
        np.testing.assert_array_equal(getattr(restored, key), value)
    users, items = [100, 19, 1, 7], [90, 5, 30, 100]
    popularity = np.array([0.1, 0.8, 0.4, 1.0], dtype=np.float32)
    np.testing.assert_array_equal(restored.score(users, items, popularity, 0.7),
                                  first.score(users, items, popularity, 0.7))


@pytest.mark.parametrize("weight", [0.0, 0.65, 1.0])
def test_mf_unknown_ids_use_fixed_intercept_and_same_popularity_mixture(weight):
    model = FittedMF(np.array([10, 30]), np.array([20, 40]),
                     np.array([[1., 2.], [-1., 1.]]), np.array([[2., 0.], [0., 1.]]),
                     np.array([0.3, -0.2]), np.array([-0.4, 0.5]), np.log(0.2 / 0.8),
                     np.array([20]))
    users, items = [30, 1, 10, 99, 25], [40, 1, 20, 99, 25]
    popularity = np.array([0.1, 0.9, 0.6, 0.3, 0.8])
    # Known-pair dot products + both biases, in the requested (reordered) axes.
    logits = np.full((5, 5), model.intercept)
    logits[0, 0] += 1 - 0.2 + 0.5
    logits[0, 2] += -2 - 0.2 - 0.4
    logits[2, 0] += 2 + 0.3 + 0.5
    logits[2, 2] += 2 + 0.3 - 0.4
    expected = weight / (1 + np.exp(-logits)) + (1 - weight) * popularity[None, :]
    actual = model.score(users, items, popularity, weight)
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)
    fallback = weight * 0.2 + (1 - weight) * popularity
    np.testing.assert_allclose(actual[[1, 3, 4]], np.tile(fallback, (3, 1)))
    np.testing.assert_allclose(actual[:, [1, 3, 4]], np.tile(fallback[[1, 3, 4]], (5, 1)))


@pytest.mark.parametrize("pairs", [[], [(1, 10, 2)], [(1, 10, 1)], [(1, 10, 0)]])
def test_mf_rejects_empty_nonbinary_and_single_class_training(pairs, mf_config):
    with pytest.raises(ValueError, match="Training requires"):
        FittedMF.fit(pairs, dimensions=2, config=mf_config)
