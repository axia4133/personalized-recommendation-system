"""Synthetic, database-free checks for matched-capacity research ablations."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from src.models.research_tower import ResearchTower
from src.models.two_tower import FeatureRows, FittedTwoTower, train_epochs


ABLATIONS = ("full", "no_genres", "no_user_history", "no_item_statistics", "no_ids")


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
    return dict(seed=17, torch_threads=1, id_embedding_dimensions=4,
                hidden_dimensions=12, epochs=4, validation_epochs=[1, 3, 4],
                batch_size=2, encoding_batch_size=2, learning_rate=0.03,
                weight_decay=0.01, dropout=0.25, id_dropout=0.3,
                standardized_feature_clip=3.0, gradient_clip_norm=5.0)


@pytest.fixture
def training_data():
    # Every numeric column varies and has a nonzero mean, including both genre
    # indicators. Masking raw zeros before scaling therefore cannot pass.
    users = FeatureRows(
        [7, 19], [[2, 3, 4, 5, 6, 7, 0.25], [8, 9, 10, 11, 12, 13, 1]],
        [{"Comedy": 0.25, "Drama": 0.75}, {"Drama": 1}],
    )
    items = FeatureRows(
        [10, 30, 80],
        [[2, 3, 4, 5, 6, 7, 0.2, 0], [4, 6, 8, 10, 12, 14, 0.4, 1],
         [12, 15, 18, 21, 24, np.nan, 0.9, 1]],
        [[], ["Comedy"], ["Comedy", "Drama"]],
    )
    pairs = np.array([[7, 10, 1], [7, 30, 0], [7, 80, 0],
                      [19, 10, 0], [19, 30, 1], [19, 80, 0]], dtype=np.int64)
    return pairs, users, items


def initialize(cls, config, data, ablation="full"):
    return cls.initialize(*data, dict(config, ablation=ablation), 3)


def expected_features(full, ablation, kind):
    """Specify the retained columns independently of ResearchTower.features."""
    if ablation == "no_user_history" and kind == "user":
        retained = []
    elif ablation == "no_genres":
        retained = list(range(6 if kind == "user" else 7))
    elif ablation == "no_item_statistics" and kind == "item":
        retained = list(range(7, full.shape[1]))
    else:
        retained = list(range(full.shape[1]))
    expected = np.zeros_like(full)
    expected[:, retained] = full[:, retained]
    return expected


def inference_rows(rows, kind):
    # Include known IDs and two unseen IDs with distinct, nonempty metadata.
    width = rows.numeric.shape[1]
    numeric = np.vstack([rows.numeric, np.full(width, 1e6), np.full(width, -1e6)])
    genres = ([{"Comedy": 0.6, "Drama": 0.4, "Unseen": 1}, {"Drama": 1}]
              if kind == "user" else [["Comedy", "Unseen"], ["Drama"]])
    return FeatureRows(np.append(rows.ids, [900, 901]), numeric, list(rows.genres) + genres)


def assert_same_state(actual, expected):
    assert actual.model.state_dict().keys() == expected.model.state_dict().keys()
    for key, value in expected.model.state_dict().items():
        torch.testing.assert_close(actual.model.state_dict()[key], value, rtol=0, atol=0)


def assert_no_ids(fitted):
    for tower in (fitted.model.user_tower, fitted.model.item_tower):
        weight = tower.embedding.weight
        assert not weight.requires_grad
        assert weight.grad is None
        torch.testing.assert_close(weight, torch.zeros_like(weight), rtol=0, atol=0)


def cached_scores(fitted, users, items):
    u, _ = fitted.encode(users, "user", batch_size=1)
    i, _ = fitted.encode(items, "item", batch_size=2)
    return u @ i.T / np.sqrt(fitted.dimensions) + fitted.model.intercept.item()


@pytest.mark.parametrize("ablation", ABLATIONS)
@pytest.mark.parametrize("genre_count", [2, 19])
def test_masks_preserve_width_capacity_and_only_remove_requested_features(
        config, training_data, ablation, genre_count):
    pairs, users, items = training_data
    if genre_count == 19:
        genres = [f"Genre{i:02}" for i in range(19)]
        users = FeatureRows(users.ids, users.numeric,
                            [{genre: (j + 1) / 190 for j, genre in enumerate(genres)}] * 2)
        items = FeatureRows(items.ids, items.numeric, [genres, genres[::2], genres[1::2]])
    data = pairs, users, items
    full = initialize(FittedTwoTower, config, data)
    fitted = initialize(ResearchTower, config, data, ablation)
    assert len(fitted.genres) == genre_count
    assert fitted.genres == full.genres
    assert sum(p.numel() for p in fitted.model.parameters()) == sum(
        p.numel() for p in full.model.parameters())
    for kind, rows, numeric_width in (("user", users, 7), ("item", items, 8)):
        baseline = full.features(rows, kind)
        actual = fitted.features(rows, kind)
        assert actual.shape == (len(rows.ids), numeric_width + genre_count)
        assert actual.dtype == np.float32
        assert np.isfinite(actual).all()
        # All columns must carry signal in the full control; zero masks cannot
        # pass merely because a fixture's target columns were already zero.
        assert np.any(baseline != 0, axis=0).all()
        np.testing.assert_array_equal(actual, expected_features(baseline, ablation, kind))
        for key in ("median", "mean", "scale", "clip"):
            np.testing.assert_array_equal(getattr(getattr(fitted, f"{kind}_scaler"), key),
                                          getattr(getattr(full, f"{kind}_scaler"), key))
        assert getattr(fitted.model, f"{kind}_tower").network[0].in_features == (
            config["id_embedding_dimensions"] + numeric_width + genre_count)


@pytest.mark.parametrize("ablation", ABLATIONS)
def test_training_and_inference_receive_identical_post_scaling_masks(
        config, training_data, ablation):
    pairs, users, items = training_data
    full = initialize(FittedTwoTower, config, training_data)
    fitted = initialize(ResearchTower, config, training_data, ablation)
    original = [(rows.numeric.copy(), deepcopy(rows.genres)) for rows in (users, items)]
    scalers = {kind: deepcopy(getattr(fitted, f"{kind}_scaler")) for kind in ("user", "item")}
    expected = {kind: expected_features(full.features(rows, kind), ablation, kind)
                for kind, rows in (("user", users), ("item", items))}
    seen = {"user": 0, "item": 0}

    def capture_training(kind):
        def check(module, args):
            ids, features = args
            assert module.training
            np.testing.assert_array_equal(features.detach().numpy(), expected[kind][ids.numpy() - 1])
            seen[kind] += 1
        return check

    handles = [getattr(fitted.model, f"{kind}_tower").register_forward_pre_hook(capture_training(kind))
               for kind in ("user", "item")]
    try:
        losses = train_epochs(fitted, pairs, users, items, lambda *_: None)
    finally:
        for handle in handles:
            handle.remove()
    assert all(count == config["epochs"] * 3 for count in seen.values())
    assert all(np.isfinite(entry["contrast_bce"]) for entry in losses)

    for kind, rows in (("user", users), ("item", items)):
        validation = inference_rows(rows, kind)
        baseline = full.features(validation, kind)
        masked = expected_features(baseline, ablation, kind)
        # Extreme unseen values exercise frozen scaling and clipping.
        width = rows.numeric.shape[1]
        np.testing.assert_array_equal(baseline[-2, :width], np.full(width, 3))
        np.testing.assert_array_equal(baseline[-1, :width], np.full(width, -3))
        np.testing.assert_array_equal(fitted.features(validation, kind), masked)
        captured = []

        def capture_inference(module, args):
            assert not module.training
            captured.append((args[0].clone(), args[1].clone()))

        handle = getattr(fitted.model, f"{kind}_tower").register_forward_pre_hook(capture_inference)
        rng = torch.get_rng_state().clone()
        try:
            vectors, known = fitted.encode(validation, kind, batch_size=1)
        finally:
            handle.remove()
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        np.testing.assert_array_equal(known, [True] * len(rows.ids) + [False, False])
        np.testing.assert_array_equal(torch.cat([x[0] for x in captured]).numpy(),
                                      list(range(1, len(rows.ids) + 1)) + [0, 0])
        np.testing.assert_array_equal(torch.cat([x[1] for x in captured]).numpy(), masked)
        assert np.isfinite(vectors).all()
        whole, _ = fitted.encode(validation, kind, batch_size=100)
        np.testing.assert_allclose(whole, vectors, rtol=1e-6, atol=1e-7)
        for key in ("median", "mean", "scale", "clip"):
            np.testing.assert_array_equal(getattr(getattr(fitted, f"{kind}_scaler"), key),
                                          getattr(scalers[kind], key))
    for rows, (numeric, genres) in zip((users, items), original):
        np.testing.assert_array_equal(rows.numeric, numeric)
        assert rows.genres == genres


@pytest.mark.parametrize("ablation", ABLATIONS)
def test_save_load_persists_masks_features_scores_and_frozen_ids(
        config, training_data, tmp_path, ablation):
    pairs, users, items = training_data
    fitted = initialize(ResearchTower, config, training_data, ablation)
    full = initialize(FittedTwoTower, config, training_data)
    if ablation == "no_ids":
        assert_no_ids(fitted)
    before = fitted.model.user_tower.network[0].weight.detach().clone()
    train_epochs(fitted, pairs, users, items, lambda *_: None)
    assert not torch.equal(before, fitted.model.user_tower.network[0].weight)
    if ablation == "no_ids":
        assert_no_ids(fitted)
    path = tmp_path / f"{ablation}.npz"
    fitted.save(path)
    with np.load(path, allow_pickle=False) as archive:
        assert all(not archive[key].dtype.hasobject for key in archive.files)
    loaded = ResearchTower.load(path)
    assert isinstance(loaded, ResearchTower)
    assert loaded.config == fitted.config
    assert loaded.config["ablation"] == ablation
    assert loaded.epoch == fitted.epoch == config["epochs"]
    assert loaded.dimensions == fitted.dimensions
    assert loaded.genres == fitted.genres
    assert not loaded.model.training
    assert_same_state(loaded, fitted)
    for kind, rows in (("user", users), ("item", items)):
        np.testing.assert_array_equal(getattr(loaded, f"{kind}_ids"), rows.ids)
        validation = inference_rows(rows, kind)
        np.testing.assert_array_equal(loaded.features(validation, kind),
                                      expected_features(full.features(validation, kind), ablation, kind))
        for actual, expected in zip(loaded.encode(validation, kind), fitted.encode(validation, kind)):
            np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(cached_scores(loaded, users, items), cached_scores(fitted, users, items),
                               rtol=1e-6, atol=1e-7)
    if ablation == "no_ids":
        assert_no_ids(loaded)
        train_epochs(loaded, pairs, users, items, lambda *_: assert_no_ids(loaded))
        assert_no_ids(loaded)


def test_no_ids_rejects_checkpoint_with_nonzero_id_embedding(config, training_data, tmp_path):
    fitted = initialize(ResearchTower, config, training_data, "no_ids")
    for tower in (fitted.model.user_tower, fitted.model.item_tower):
        with torch.no_grad():
            tower.embedding.weight[-1, -1] = 1
        path = tmp_path / "invalid.npz"
        fitted.save(path)
        with pytest.raises(ValueError, match="nonzero ID embeddings"):
            ResearchTower.load(path)
        with torch.no_grad():
            tower.embedding.weight.zero_()


@pytest.mark.parametrize("explicit_full", [False, True])
def test_full_control_matches_original_initialization_training_and_cached_scores(
        config, training_data, explicit_full):
    pairs, users, items = training_data
    cfg = dict(config, ablation="full") if explicit_full else config
    original = FittedTwoTower.initialize(pairs, users, items, cfg, 3)
    initial_rng = torch.get_rng_state().clone()
    initial_state = deepcopy(original.model.state_dict())
    losses = train_epochs(original, pairs, users, items, lambda *_: None)
    trained_rng = torch.get_rng_state().clone()
    research = ResearchTower.initialize(pairs, users, items, cfg, 3)
    torch.testing.assert_close(torch.get_rng_state(), initial_rng, rtol=0, atol=0)
    for key, expected in initial_state.items():
        torch.testing.assert_close(research.model.state_dict()[key], expected, rtol=0, atol=0)
    actual_losses = train_epochs(research, pairs, users, items, lambda *_: None)
    assert actual_losses == losses
    torch.testing.assert_close(torch.get_rng_state(), trained_rng, rtol=0, atol=0)
    assert_same_state(research, original)
    urows, irows = inference_rows(users, "user"), inference_rows(items, "item")
    np.testing.assert_allclose(cached_scores(research, urows, irows),
                               cached_scores(original, urows, irows), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("ablation", ABLATIONS)
def test_checkpoint_evaluation_preserves_rng_and_subsequent_training(
        config, training_data, tmp_path, ablation):
    pairs, users, items = training_data
    baseline = initialize(ResearchTower, config, training_data, ablation)
    checkpoints = []

    def plain_callback(model, history):
        checkpoints.append((model.epoch, torch.get_rng_state().clone(), deepcopy(history)))

    expected_losses = train_epochs(baseline, pairs, users, items, plain_callback)
    expected_rng = torch.get_rng_state().clone()
    fitted = initialize(ResearchTower, config, training_data, ablation)
    observed = []

    def evaluating_callback(model, history):
        epoch, rng, expected_history = checkpoints[len(observed)]
        assert model.epoch == epoch
        assert history == expected_history
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        path = tmp_path / f"{ablation}-{epoch}.npz"
        model.save(path)
        loaded = ResearchTower.load(path)
        for kind, rows in (("user", users), ("item", items)):
            validation = inference_rows(rows, kind)
            before_encode = torch.get_rng_state().clone()
            actual, known = loaded.encode(validation, kind, batch_size=1)
            expected, expected_known = model.encode(validation, kind, batch_size=2)
            torch.testing.assert_close(torch.get_rng_state(), before_encode, rtol=0, atol=0)
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
            np.testing.assert_array_equal(known, expected_known)
        torch.rand(19)  # Callback work must not alter later dropout or ID dropout.
        observed.append(epoch)

    actual_losses = train_epochs(fitted, pairs, users, items, evaluating_callback)
    assert observed == config["validation_epochs"]
    assert actual_losses == expected_losses
    torch.testing.assert_close(torch.get_rng_state(), expected_rng, rtol=0, atol=0)
    assert_same_state(fitted, baseline)


def test_unknown_ablation_is_rejected(config, training_data):
    with pytest.raises(ValueError, match="Unknown feature ablation"):
        initialize(ResearchTower, config, training_data, "no_such_group")
