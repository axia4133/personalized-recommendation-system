"""Synthetic CPU checks for two-tower preprocessing, scoring, and training."""

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models.two_tower import (
    ITEM_FEATURES, USER_FEATURES, FeatureRows, FittedTwoTower, NumericScaler,
    Tower, TwoTower, embedding_indices, genre_matrix, train_epochs,
)


@pytest.fixture(autouse=True)
def isolated_torch_state():
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        torch.set_num_threads(1)
        try:
            yield
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


@pytest.fixture
def config():
    path = Path(__file__).resolve().parents[1] / "configs" / "two_tower.json"
    cfg = json.loads(path.read_text())
    cfg.update(seed=17, torch_threads=1, dimensions=[3, 5],
               id_embedding_dimensions=4, hidden_dimensions=12, epochs=4,
               validation_epochs=[1, 3, 4], batch_size=5, encoding_batch_size=2,
               learning_rate=0.03, weight_decay=0.001, dropout=0.25,
               id_dropout=0.3, standardized_feature_clip=3.0)
    return cfg


@pytest.fixture
def training_data():
    users = FeatureRows(
        [7, 19, 42],
        [[0, 1, np.nan, 3, 4, 5, 0],
         [2, 1, 2, 3, 6, 7, 0.5],
         [8, 1, 4, 3, 10, 9, 1]],
        [{"Drama": 0.2, "UserOnly": 0.8}, {"Comedy": 1}, {}],
    )
    items = FeatureRows(
        [10, 30, 80, 90],
        [[0, 2, 1, 0, 2, np.nan, 0, 1],
         [2, 2, 2, 1, 4, 3, 0.2, 1],
         [4, 2, 3, 2, 6, 5, 0.5, 1],
         [10, 2, 4, 3, 8, 7, 1, 0]],
        [["Drama"], ["Comedy", "Drama"], ["Comedy"], []],
    )
    pairs = np.array([(u, i, int(row == col))
                      for row, u in enumerate(users.ids)
                      for col, i in enumerate(items.ids)], dtype=np.int64)
    return pairs, users, items


@pytest.fixture
def fitted(config, training_data):
    pairs, users, items = training_data
    return FittedTwoTower.initialize(pairs, users, items, config, config["dimensions"][0])


def scaler_state(scaler):
    return {key: np.asarray(getattr(scaler, key)).copy()
            for key in ("median", "mean", "scale", "clip")}


def assert_scaler_state(scaler, expected):
    for key, value in expected.items():
        np.testing.assert_array_equal(getattr(scaler, key), value)


def test_scaler_uses_training_medians_then_population_mean_and_std():
    numeric = np.array([[0, 1, 7, np.nan], [2, np.nan, 7, np.nan],
                        [10, 9, 7, np.nan], [np.nan, 5, 7, np.nan]])
    original = numeric.copy()
    scaler = NumericScaler.fit(numeric, clip=2)
    imputed = np.array([[0, 1, 7, 0], [2, 5, 7, 0],
                        [10, 9, 7, 0], [2, 5, 7, 0]])
    np.testing.assert_array_equal(scaler.median, [2, 5, 7, 0])
    np.testing.assert_array_equal(scaler.mean, [3.5, 5, 7, 0])
    np.testing.assert_allclose(scaler.scale, [np.sqrt(14.75), np.sqrt(8), 1, 1])
    result = scaler.transform(numeric)
    np.testing.assert_allclose(result, (imputed - scaler.mean) / scaler.scale, atol=1e-7)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result[:, 2:], np.zeros((4, 2)))
    np.testing.assert_array_equal(numeric, original)


def test_scaler_inference_is_frozen_and_clips_extreme_validation_rows():
    scaler = NumericScaler.fit([[0, 7, np.nan], [2, 7, np.nan]], clip=2.5)
    before = scaler_state(scaler)
    validation = [[1000, -1000, np.nan], [-1000, 1000, 1000], [np.nan, 7, np.nan]]
    np.testing.assert_array_equal(scaler.transform(validation),
                                  [[2.5, -2.5, 0], [-2.5, 2.5, 2.5], [0, 0, 0]])
    assert_scaler_state(scaler, before)
    np.testing.assert_array_equal(scaler.transform([[0, 7, np.nan]]), [[-1, 0, 0]])


@pytest.mark.parametrize("kind,rows,expected", [
    ("user", [{"Drama": 0.75, "Comedy": 0.25, "Unknown": 100}, {}],
     [[0.25, 0.75], [0, 0]]),
    ("item", [["Drama", "Drama", "Unknown"], ["Comedy"]], [[0, 1], [1, 0]]),
])
def test_genres_match_vocabulary_order_and_ignore_unknowns(kind, rows, expected):
    matrix = genre_matrix(rows, ["Comedy", "Drama"], kind)
    np.testing.assert_array_equal(matrix, expected)
    assert matrix.dtype == np.float32
    assert genre_matrix(rows, [], kind).shape == (2, 0)


def test_embedding_indices_reserves_zero_for_every_unknown_id():
    indices, known = embedding_indices([100, 7, 0, 19, 18, 42, 7, -1], [7, 19, 42])
    np.testing.assert_array_equal(indices, [0, 1, 0, 2, 0, 3, 1, 0])
    np.testing.assert_array_equal(known, [False, True, False, True, False, True, True, False])
    assert indices.dtype == np.int64
    assert known.dtype == np.bool_
    empty, mask = embedding_indices([], [7, 19, 42])
    assert empty.size == mask.size == 0


@pytest.mark.parametrize("ids", [[], [0], [-1], [7, 7], [19, 7], [[7, 19]]])
def test_feature_rows_rejects_invalid_id_grains(ids):
    with pytest.raises(ValueError, match="Feature IDs"):
        FeatureRows(ids, np.zeros((len(ids), 2)), [{} for _ in ids])


@pytest.mark.parametrize("numeric,genres", [
    ([1, 2], [{}, {}]), ([[1]], [{}, {}]), ([[1], [2]], [{}]),
    ([[np.inf], [1]], [{}, {}]), ([[-np.inf], [1]], [{}, {}]),
])
def test_feature_rows_rejects_shape_mismatch_and_infinities(numeric, genres):
    with pytest.raises(ValueError, match="shapes disagree|cannot be infinite"):
        FeatureRows([7, 19], numeric, genres)


def test_feature_rows_accepts_nan_and_normalizes_array_types():
    rows = FeatureRows([7, 19], [[np.nan, 1], [2, 3]], [{}, {}])
    assert rows.ids.dtype == np.int64
    assert rows.numeric.dtype == np.float64
    assert np.isnan(rows.numeric[0, 0])


@pytest.mark.parametrize("dimensions", [3, 5])
def test_forward_matches_separately_encoded_dot_products_and_prior(config, dimensions):
    model = TwoTower(3, 4, 2, 3, config, dimensions, prior=0.25).eval()
    u, i = torch.tensor([1, 0, 3]), torch.tensor([4, 2, 0])
    uf = torch.tensor([[1., -2.], [0., 3.], [4., 5.]])
    itf = torch.tensor([[1., 2., 3.], [4., 0., 1.], [-1., 3., 2.]])
    with torch.no_grad():
        users = model.user_tower(u, uf).numpy()
        items = model.item_tower(i, itf).numpy()
        expected = np.einsum("ij,ij->i", users, items) / np.sqrt(dimensions) + np.log(1 / 3)
        np.testing.assert_allclose(model(u, i, uf, itf).numpy(), expected, atol=1e-7)
    assert model.intercept.item() == pytest.approx(np.log(1 / 3))
    assert "intercept" not in dict(model.named_parameters())


def route_id_and_numeric(tower, embedding_dimensions):
    """Expose embedding sum in output 0 and numeric column 0 in output 1."""
    with torch.no_grad():
        tower.embedding.weight.fill_(2)
        tower.embedding.weight[0].zero_()
        first, last = tower.network[0], tower.network[3]
        first.weight.zero_()
        first.bias.zero_()
        first.weight[0, :embedding_dimensions] = 1
        first.weight[1, embedding_dimensions] = 1
        last.weight.zero_()
        last.bias.zero_()
        last.weight[0, 0] = 1
        last.weight[1, 1] = 1


def test_id_dropout_one_zeros_entire_ids_but_preserves_numeric_features(config):
    cfg = dict(config, id_dropout=1.0, dropout=0.0)
    tower = Tower(3, 2, cfg, dimensions=2)
    route_id_and_numeric(tower, cfg["id_embedding_dimensions"])
    ids = torch.tensor([1, 2, 3])
    features = torch.tensor([[1., 9.], [3., 8.], [5., 7.]])
    tower.train()
    torch.testing.assert_close(tower(ids, features), torch.tensor([[0., 1.], [0., 3.], [0., 5.]]))
    torch.testing.assert_close(tower(ids, features), tower(torch.zeros_like(ids), features))
    tower.eval()
    expected = torch.tensor([[8., 1.], [8., 3.], [8., 5.]])
    torch.testing.assert_close(tower(ids, features), expected)
    torch.testing.assert_close(features, torch.tensor([[1., 9.], [3., 8.], [5., 7.]]))


@pytest.mark.parametrize("kind", ["user", "item"])
@pytest.mark.parametrize("change", ["extra", "missing", "substituted"])
def test_initialize_requires_exact_unique_supervised_id_rows(config, training_data, kind, change):
    pairs, users, items = training_data
    rows = users if kind == "user" else items
    ids, numeric, genres = rows.ids.copy(), rows.numeric.copy(), list(rows.genres)
    if change == "extra":
        ids = np.append(ids, 999)
        numeric = np.vstack([numeric, numeric[-1]])
        genres.append(genres[-1])
    elif change == "missing":
        ids, numeric, genres = ids[:-1], numeric[:-1], genres[:-1]
    else:
        ids[-1] = 999
    changed = FeatureRows(ids, numeric, genres)
    with pytest.raises(ValueError, match="exactly unique supervised training IDs"):
        FittedTwoTower.initialize(pairs, changed if kind == "user" else users,
                                 changed if kind == "item" else items, config, 3)


def test_initialize_scalers_count_each_id_once_and_genres_use_training_items(config, training_data):
    pairs, users, items = training_data
    # Uneven repetition changes pair frequencies, but never preprocessing statistics.
    repeated = np.vstack([pairs, np.repeat(pairs[:1], 25, axis=0)])
    fitted = FittedTwoTower.initialize(repeated, users, items, config, 3)
    baseline = FittedTwoTower.initialize(pairs, users, items, config, 3)
    np.testing.assert_array_equal(fitted.user_ids, [7, 19, 42])
    np.testing.assert_array_equal(fitted.item_ids, [10, 30, 80, 90])
    assert fitted.genres == ["Comedy", "Drama"]
    for kind, rows in [("user", users), ("item", items)]:
        scaler = getattr(fitted, f"{kind}_scaler")
        assert_scaler_state(scaler, scaler_state(getattr(baseline, f"{kind}_scaler")))
        np.testing.assert_allclose(scaler.mean[0], rows.numeric[:, 0].mean())
        np.testing.assert_allclose(scaler.scale[0], rows.numeric[:, 0].std(ddof=0))
        weighted = rows.numeric[embedding_indices(repeated[:, 0 if kind == "user" else 1], rows.ids)[0] - 1, 0]
        assert not np.isclose(scaler.mean[0], weighted.mean())


@pytest.mark.parametrize("kind", ["user", "item"])
def test_encode_is_chunk_invariant_disables_dropout_and_never_refits(fitted, training_data, kind):
    rows = training_data[1 if kind == "user" else 2]
    width = rows.numeric.shape[1]
    validation = FeatureRows(np.append(rows.ids, 999),
                             np.vstack([rows.numeric, np.full(width, 1e9)]),
                             list(rows.genres) + ([{"ValidationOnly": 1}] if kind == "user"
                                                 else [["ValidationOnly"]]))
    scalers = [scaler_state(fitted.user_scaler), scaler_state(fitted.item_scaler)]
    vocab = (fitted.user_ids.copy(), fitted.item_ids.copy(), list(fitted.genres))
    model_state = {key: value.clone() for key, value in fitted.model.state_dict().items()}
    fitted.model.train()
    rng = torch.get_rng_state().clone()
    whole, known = fitted.encode(validation, kind, batch_size=100)
    assert not fitted.model.training
    assert not any(module.training for module in fitted.model.modules())
    for size in (1, 2, 3, None):
        actual, actual_known = fitted.encode(validation, kind, batch_size=size)
        np.testing.assert_allclose(actual, whole, rtol=1e-6, atol=1e-7)
        np.testing.assert_array_equal(actual_known, known)
    np.testing.assert_array_equal(known, [True] * len(rows.ids) + [False])
    assert np.isfinite(whole).all()
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
    assert_scaler_state(fitted.user_scaler, scalers[0])
    assert_scaler_state(fitted.item_scaler, scalers[1])
    np.testing.assert_array_equal(fitted.user_ids, vocab[0])
    np.testing.assert_array_equal(fitted.item_ids, vocab[1])
    assert fitted.genres == vocab[2]
    for key, value in fitted.model.state_dict().items():
        torch.testing.assert_close(value, model_state[key], rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["user", "item"])
def test_unknown_ids_back_off_to_own_features_and_remain_finite(fitted, kind):
    tower = getattr(fitted.model, f"{kind}_tower")
    route_id_and_numeric(tower, fitted.config["id_embedding_dimensions"])
    width = len(USER_FEATURES if kind == "user" else ITEM_FEATURES)
    scaler = getattr(fitted, f"{kind}_scaler")
    numeric = np.tile(scaler.mean, (3, 1))
    numeric[:, 0] += scaler.scale[0] * np.array([1, 1, 2])
    numeric[:, -1] = np.nan
    assert numeric.shape == (3, width)
    genres = [{}, {}, {}] if kind == "user" else [[], [], []]
    rows = FeatureRows([100, 200, 300], numeric, genres)
    vectors, known = fitted.encode(rows, kind)
    np.testing.assert_array_equal(known, [False, False, False])
    assert np.isfinite(vectors).all()
    np.testing.assert_allclose(vectors[:, :2], [[0, 1], [0, 1], [0, 2]], atol=1e-6)
    np.testing.assert_array_equal(vectors[0], vectors[1])
    assert not np.array_equal(vectors[0], vectors[2])


def test_npz_roundtrip_is_pickle_free_and_preserves_full_fitted_state(fitted, training_data, tmp_path):
    fitted.epoch = 3
    path = tmp_path / "two_tower.npz"
    fitted.save(path)
    with np.load(path, allow_pickle=False) as archive:
        for key in archive.files:
            assert not archive[key].dtype.hasobject, key
    loaded = FittedTwoTower.load(path)
    assert loaded.config == fitted.config
    assert loaded.config["dimensions"] == [3, 5]
    assert loaded.config["validation_epochs"] == [1, 3, 4]
    assert loaded.dimensions == fitted.dimensions
    assert loaded.epoch == 3
    assert loaded.genres == fitted.genres
    assert not loaded.model.training
    for kind, rows in [("user", training_data[1]), ("item", training_data[2])]:
        np.testing.assert_array_equal(getattr(loaded, f"{kind}_ids"), getattr(fitted, f"{kind}_ids"))
        assert_scaler_state(getattr(loaded, f"{kind}_scaler"),
                            scaler_state(getattr(fitted, f"{kind}_scaler")))
        for actual, expected in zip(loaded.encode(rows, kind), fitted.encode(rows, kind)):
            np.testing.assert_array_equal(actual, expected)
    assert loaded.model.state_dict().keys() == fitted.model.state_dict().keys()
    for key, value in fitted.model.state_dict().items():
        torch.testing.assert_close(loaded.model.state_dict()[key], value, rtol=0, atol=0)


def test_train_epochs_is_reproducible_finite_and_learns_tiny_pairs(config, training_data):
    pairs, users, items = training_data
    cfg = dict(config, epochs=80, validation_epochs=[], dropout=0.0, id_dropout=0.0,
               batch_size=len(pairs), weight_decay=0.0)
    first = FittedTwoTower.initialize(pairs, users, items, cfg, 3)
    initial = first.model.user_tower.embedding.weight.detach().clone()
    losses = train_epochs(first, pairs, users, items, lambda *_: pytest.fail("unexpected checkpoint"))
    second = FittedTwoTower.initialize(pairs, users, items, cfg, 3)
    repeated = train_epochs(second, pairs, users, items, lambda *_: None)
    assert losses == repeated
    assert [entry["epoch"] for entry in losses] == list(range(1, 81))
    assert first.epoch == second.epoch == 80
    assert losses[-1]["contrast_bce"] < 0.2 * losses[0]["contrast_bce"]
    assert all(np.isfinite(entry["contrast_bce"]) and entry["contrast_bce"] >= 0
               and np.isfinite(entry["maximum_preclip_gradient_norm"])
               and entry["maximum_preclip_gradient_norm"] > 0 for entry in losses)
    assert not torch.equal(initial[1:], first.model.user_tower.embedding.weight[1:])
    for key, value in first.model.state_dict().items():
        assert value.device.type == "cpu"
        assert torch.isfinite(value).all()
        torch.testing.assert_close(value, second.model.state_dict()[key], rtol=0, atol=0)
    for tower in (first.model.user_tower, first.model.item_tower):
        torch.testing.assert_close(tower.embedding.weight[0], torch.zeros_like(tower.embedding.weight[0]),
                                   rtol=0, atol=0)
        torch.testing.assert_close(tower.embedding.weight.grad[0], torch.zeros_like(tower.embedding.weight[0]),
                                   rtol=0, atol=0)
    u, _ = first.encode(users, "user")
    i, _ = first.encode(items, "item")
    logits = u @ i.T / np.sqrt(first.dimensions) + first.model.intercept.item()
    labels = pairs[:, 2].reshape(len(users.ids), len(items.ids)).astype(bool)
    assert logits[labels].min() > 2
    assert logits[~labels].max() < -2


def test_checkpoint_load_and_encode_preserve_rng_and_subsequent_training(config, training_data, tmp_path):
    pairs, users, items = training_data
    cfg = deepcopy(config)
    cfg.update(epochs=6, validation_epochs=[1, 3, 6])
    baseline = FittedTwoTower.initialize(pairs, users, items, cfg, 3)
    plain_checkpoints = []

    def plain_callback(model, history):
        plain_checkpoints.append((model.epoch, torch.get_rng_state().clone(), deepcopy(history)))

    expected_losses = train_epochs(baseline, pairs, users, items, plain_callback)
    expected_rng = torch.get_rng_state().clone()
    actual = FittedTwoTower.initialize(pairs, users, items, cfg, 3)
    observed = []

    def evaluating_callback(model, history):
        index = len(observed)
        epoch, rng, expected_history = plain_checkpoints[index]
        assert model.epoch == epoch
        assert history == expected_history
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        path = tmp_path / f"epoch-{epoch}.npz"
        model.save(path)
        loaded = FittedTwoTower.load(path)  # Model construction consumes CPU RNG.
        for kind, rows in [("user", users), ("item", items)]:
            expected, _ = model.encode(rows, kind, batch_size=1)
            encoded, _ = loaded.encode(rows, kind, batch_size=2)
            np.testing.assert_allclose(encoded, expected, atol=1e-7, rtol=1e-6)
        torch.rand(19)  # Arbitrary validation RNG consumption must also be isolated.
        observed.append(epoch)

    actual_losses = train_epochs(actual, pairs, users, items, evaluating_callback)
    assert observed == cfg["validation_epochs"]
    assert actual_losses == expected_losses
    assert actual.epoch == cfg["epochs"]
    torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
    for key, value in baseline.model.state_dict().items():
        torch.testing.assert_close(actual.model.state_dict()[key], value, rtol=0, atol=0)
    # Nonzero weight decay and repeated optimizer steps must leave padding fixed.
    for tower in (actual.model.user_tower, actual.model.item_tower):
        torch.testing.assert_close(tower.embedding.weight[0], torch.zeros_like(tower.embedding.weight[0]),
                                   rtol=0, atol=0)
