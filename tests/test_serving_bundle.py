"""Serving contracts using only disposable, synthetic bundles (no DB/history)."""

import hashlib
import json
from itertools import product
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from src.serving.bundle import Bundle, BundleError
from src.serving.retrieval import (
    InsufficientHistoryError,
    Recommender,
    UnknownUserError,
    top_k_positions,
)


# Deliberately independent of the implementation's ARRAYS/FILES constants.
DTYPES = {
    "user_ids": "int64", "movie_ids": "int64", "user_vectors": "float32",
    "item_vectors": "float32", "history_counts": "int64",
    "seen_indptr": "int64", "seen_indices": "int32",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mutate_bundle(path, *, arrays=None, metadata=None, movies=None, rehash=True):
    """Rewrite components and rehash by default, isolating structural validation."""
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name, value in (arrays or {}).items():
        np.save(path / f"{name}.npy", value, allow_pickle=True)
    if movies is not None:
        (path / "movies.json").write_text(json.dumps(movies))
    if rehash:
        manifest["files"] = {name: digest(path / name) for name in manifest["files"]}
    manifest.update(metadata or {})
    manifest_path.write_text(json.dumps(manifest))


@pytest.fixture
def bundle_factory(tmp_path):
    created = []
    loaded = []

    def make(*, histories=None, items=8, dimensions=4, load=False):
        histories = histories if histories is not None else [list(range(5)), [0, 2, 4, 6], []]
        path = tmp_path / f"bundle-{len(created)}"
        path.mkdir()
        created.append(path)
        users = len(histories)
        counts = np.array([len(row) for row in histories], dtype=np.int64)
        arrays = {
            "user_ids": np.arange(1, users + 1, dtype=np.int64) * 10,
            "movie_ids": np.arange(1, items + 1, dtype=np.int64) * 7,
            "user_vectors": (np.arange(users * dimensions, dtype=np.float32)
                             .reshape(users, dimensions) - 3) / 4,
            "item_vectors": (np.arange(items * dimensions, dtype=np.float32)
                             .reshape(items, dimensions) % 11 - 5) / 2,
            "history_counts": counts,
            "seen_indptr": np.concatenate((np.array([0], dtype=np.int64), counts.cumsum())),
            "seen_indices": np.array([pos for row in histories for pos in row], dtype=np.int32),
        }
        for name, value in arrays.items():
            np.save(path / f"{name}.npy", value, allow_pickle=False)
        movies = [{"movie_id": int(mid), "title": f"Synthetic film {mid} — 雪"}
                  for mid in arrays["movie_ids"]]
        (path / "movies.json").write_text(json.dumps(movies))
        manifest = {
            "format_version": 1, "status": "complete", "model_id": "synthetic-v1",
            "score_rule": "dot/sqrt(dimensions)+intercept", "intercept": -1.25,
            "dimensions": dimensions, "minimum_history": 5, "maximum_k": 20,
            "users": users, "catalog_movies": items,
            "supported_users": int(np.count_nonzero(counts >= 5)),
            "history_rows": int(counts.sum()), "cutoff_epoch": 1704067200,
            "as_of_utc": "2024-01-01T00:00:00+00:00",
            "files": {name: digest(path / name) for name in
                      [*(f"{key}.npy" for key in DTYPES), "movies.json"]},
        }
        (path / "manifest.json").write_text(json.dumps(manifest))
        if load:
            bundle = Bundle.load(path)
            loaded.append(bundle)
            return bundle
        return path

    yield make
    for bundle in loaded:
        bundle.close()


def reject(path, match=None):
    # Close even an unexpectedly accepted bundle, keeping failure cleanup safe.
    with pytest.raises(BundleError, match=match):
        bundle = Bundle.load(path)
        bundle.close()


def brute_positions(scores, movie_ids, seen, k):
    excluded = set(seen)
    return sorted((pos for pos in range(len(scores)) if pos not in excluded),
                  key=lambda pos: (-float(scores[pos]), int(movie_ids[pos])))[:k]


def test_load_readonly_mmaps_and_explicit_no_pickle(bundle_factory, monkeypatch):
    path = bundle_factory()
    original_load = np.load
    calls = []

    def tracked_load(filename, *args, **kwargs):
        calls.append((Path(filename).name, kwargs.copy()))
        return original_load(filename, *args, **kwargs)

    monkeypatch.setattr(np, "load", tracked_load)
    bundle = Bundle.load(path)
    mappings = []
    try:
        assert {name for name, _ in calls} == {f"{name}.npy" for name in DTYPES}
        assert len(calls) == len(DTYPES)
        assert all(kw == {"mmap_mode": "r", "allow_pickle": False} for _, kw in calls)
        for name, dtype in DTYPES.items():
            array = getattr(bundle, name)
            assert isinstance(array, np.memmap)
            assert array.dtype == np.dtype(dtype)
            assert array.mode == "r" and not array.flags.writeable
            mappings.append(array._mmap)
            with pytest.raises(ValueError):
                array.flat[0] = 999
        np.testing.assert_array_equal(bundle.supported_users, [10])
        for row, expected in enumerate(([0, 1, 2, 3, 4], [0, 2, 4, 6], [])):
            np.testing.assert_array_equal(bundle.seen(row), expected)
        assert bundle.titles[0] == "Synthetic film 7 — 雪"
    finally:
        bundle.close()
    assert all(mapping.closed for mapping in mappings)


@pytest.mark.parametrize("component", [*(f"{name}.npy" for name in DTYPES), "movies.json"])
def test_checksum_each_component(bundle_factory, component):
    path = bundle_factory()
    with (path / component).open("ab") as stream:
        stream.write(b"corrupted")
    reject(path, "checksum mismatch")


@pytest.mark.parametrize("component", ["user_ids.npy", "movies.json", "manifest.json"])
def test_missing_components_are_bundle_errors(bundle_factory, component):
    path = bundle_factory()
    (path / component).unlink()
    reject(path)


@pytest.mark.parametrize("field,value", [
    ("format_version", 2), ("status", "writing"), ("score_rule", "dot"),
    ("model_id", ""), ("model_id", 12), ("intercept", True),
    ("intercept", "1"), ("intercept", np.nan), ("intercept", np.inf),
    ("intercept", -np.inf), ("users", 4), ("catalog_movies", 9),
    ("supported_users", 2), ("history_rows", 8),
])
def test_manifest_contract(bundle_factory, field, value):
    path = bundle_factory()
    mutate_bundle(path, metadata={field: value})
    reject(path)


@pytest.mark.parametrize("field", ["dimensions", "minimum_history", "maximum_k", "users", "catalog_movies"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "1"])
def test_positive_integer_manifest_fields(bundle_factory, field, value):
    path = bundle_factory()
    mutate_bundle(path, metadata={field: value})
    reject(path)


@pytest.mark.parametrize("field", ["supported_users", "history_rows", "cutoff_epoch"])
@pytest.mark.parametrize("value", [-1, True, 1.5, "0"])
def test_nonnegative_integer_manifest_counts(bundle_factory, field, value):
    path = bundle_factory()
    mutate_bundle(path, metadata={field: value})
    reject(path)


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_fixed_component_allowlist(bundle_factory, change):
    path = bundle_factory()
    manifest = json.loads((path / "manifest.json").read_text())
    files = manifest["files"]
    if change == "missing":
        del files["movies.json"]
    else:
        files["unexpected.npy"] = "0" * 64
    mutate_bundle(path, metadata={"files": files})
    reject(path, "component list")


@pytest.mark.parametrize("stamp", ["2024-01-01T00:00:00", "2024-01-01T01:00:00+01:00",
                                    "2024-01-01T00:00:01+00:00", "not-a-date"])
def test_cutoff_requires_explicit_utc_and_exact_epoch(bundle_factory, stamp):
    path = bundle_factory()
    mutate_bundle(path, metadata={"as_of_utc": stamp})
    reject(path)


@pytest.mark.parametrize("stamp", ["2024-01-01T00:00:00Z", "2024-01-01T00:00:00+00:00"])
def test_valid_utc_spellings(bundle_factory, stamp):
    path = bundle_factory()
    mutate_bundle(path, metadata={"as_of_utc": stamp})
    bundle = Bundle.load(path)
    bundle.close()


@pytest.mark.parametrize("name", DTYPES)
def test_rehashed_wrong_array_dtypes(bundle_factory, name):
    path = bundle_factory()
    original = np.load(path / f"{name}.npy", allow_pickle=False)
    dtype = np.float64 if original.dtype.kind == "f" else np.int16
    mutate_bundle(path, arrays={name: original.astype(dtype)})
    reject(path, "dtype")


def test_object_npy_rejected_without_unpickling(bundle_factory):
    path = bundle_factory()
    mutate_bundle(path, arrays={"user_vectors": np.array([["not a vector"]], dtype=object)})
    reject(path)


@pytest.mark.parametrize("name", ["user_ids", "movie_ids"])
@pytest.mark.parametrize("kind", ["zero", "negative", "duplicate", "unsorted", "matrix", "empty"])
def test_entity_ids_are_positive_sorted_unique_vectors(bundle_factory, name, kind):
    path = bundle_factory()
    ids = np.load(path / f"{name}.npy", allow_pickle=False)
    if kind == "zero":
        ids[0] = 0
    elif kind == "negative":
        ids[0] = -1
    elif kind == "duplicate":
        ids[1] = ids[0]
    elif kind == "unsorted":
        ids[:2] = ids[1::-1]
    elif kind == "matrix":
        ids = ids[None, :]
    else:
        ids = ids[:0]
    mutate_bundle(path, arrays={name: ids})
    reject(path)


@pytest.mark.parametrize("name", DTYPES)
def test_array_shapes_agree_with_entities_and_csr(bundle_factory, name):
    path = bundle_factory()
    array = np.load(path / f"{name}.npy", allow_pickle=False)
    bad = array.ravel() if array.ndim == 2 else array[:, None]
    mutate_bundle(path, arrays={name: bad})
    reject(path)


@pytest.mark.parametrize("name", ["user_vectors", "item_vectors"])
def test_vector_dimension_mismatch(bundle_factory, name):
    path = bundle_factory()
    array = np.load(path / f"{name}.npy", allow_pickle=False)
    mutate_bundle(path, arrays={name: array[:, :-1]})
    reject(path, "shapes")


@pytest.mark.parametrize("name", ["user_vectors", "item_vectors"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_vectors_in_later_validation_chunk(bundle_factory, name, value):
    # Exercise the 4096-row boundary, including the final partial chunk.
    path = bundle_factory(histories=[[] for _ in range(4097)], items=4097, dimensions=1)
    array = np.load(path / f"{name}.npy", allow_pickle=False)
    array[4096, 0] = value
    mutate_bundle(path, arrays={name: array})
    reject(path, "finite")


@pytest.mark.parametrize("name,value", [
    ("history_counts", [-1, 4, 0]), ("history_counts", [9, 4, 0]),
    ("history_counts", [4, 5, 0]),
    ("seen_indptr", [1, 5, 9, 9]), ("seen_indptr", [0, 5, 9, 8]),
    ("seen_indptr", [0, 6, 5, 9]), ("seen_indptr", [0, 4, 9, 9]),
    ("seen_indices", [-1, 1, 2, 3, 4, 0, 2, 4, 6]),
    ("seen_indices", [0, 1, 2, 3, 8, 0, 2, 4, 6]),
    ("seen_indices", [0, 1, 1, 3, 4, 0, 2, 4, 6]),
    ("seen_indices", [0, 2, 1, 3, 4, 0, 2, 4, 6]),
])
def test_csr_counts_pointers_bounds_and_order(bundle_factory, name, value):
    path = bundle_factory()
    mutate_bundle(path, arrays={name: np.array(value, dtype=DTYPES[name])})
    reject(path)


def test_csr_empty_users_and_equal_indices_at_user_boundaries_are_valid(bundle_factory):
    bundle = bundle_factory(histories=[[], [0, 1], [], [], [1, 2], []], load=True)
    np.testing.assert_array_equal(bundle.seen_indptr, [0, 0, 2, 2, 2, 4, 4])
    assert bundle.supported_users.size == 0
    for row in (0, 2, 3, 5):
        assert bundle.seen(row).size == 0


@pytest.mark.parametrize("case", ["inside-valid", "boundary-valid", "duplicate", "descending", "out-of-bounds"])
def test_csr_million_entry_chunk_boundary(bundle_factory, case):
    if case == "boundary-valid":
        histories = [range(500000), range(500000), [], range(2)]
    else:
        histories = [range(500001), range(500001)]
    path = bundle_factory(histories=histories, items=500002, dimensions=1)
    if case in {"duplicate", "descending", "out-of-bounds"}:
        indices = np.load(path / "seen_indices.npy", allow_pickle=False)
        indices[1000000] = {
            "duplicate": int(indices[999999]),
            "descending": int(indices[999999]) - 1,
            "out-of-bounds": 500002,
        }[case]
        mutate_bundle(path, arrays={"seen_indices": indices})
        reject(path)
    else:
        bundle = Bundle.load(path)
        try:
            assert len(bundle.seen_indices) == 1000002
        finally:
            bundle.close()


@pytest.mark.parametrize("case", ["short", "reordered", "wrong-id", "numeric-title", "missing-title"])
def test_movie_metadata_alignment_and_titles(bundle_factory, case):
    path = bundle_factory()
    movies = json.loads((path / "movies.json").read_text())
    if case == "short":
        movies.pop()
    elif case == "reordered":
        movies[:2] = movies[1::-1]
    elif case == "wrong-id":
        movies[0]["movie_id"] = 999
    elif case == "numeric-title":
        movies[0]["title"] = 123
    else:
        del movies[0]["title"]
    mutate_bundle(path, movies=movies)
    reject(path)


def test_recommender_supported_user_scores_metadata_and_no_mutation(bundle_factory):
    bundle = bundle_factory(load=True)
    recommender = Recommender(bundle)
    snapshots = {name: getattr(bundle, name).copy() for name in DTYPES}
    assert recommender.user_row(10) == 0
    # Independent scalar calculation checks both sqrt(dimensions) and intercept.
    expected = [sum(float(a) * float(b) for a, b in zip(item, bundle.user_vectors[0]))
                / 2 - 1.25 for item in bundle.item_vectors]
    np.testing.assert_allclose(recommender.scores(0), expected, rtol=1e-6)
    positions = brute_positions(expected, bundle.movie_ids, range(5), 20)
    for _ in range(2):
        result = recommender.recommend(10, 20)
        assert result == {
            "user_id": 10, "as_of_utc": "2024-01-01T00:00:00+00:00",
            "model_version": "synthetic-v1",
            "recommendations": [
                {"movie_id": int(bundle.movie_ids[pos]), "title": bundle.titles[pos],
                 "score": pytest.approx(expected[pos])} for pos in positions],
        }
    assert len(result["recommendations"]) == 3  # K exceeds available unseen items.
    for name, before in snapshots.items():
        np.testing.assert_array_equal(getattr(bundle, name), before)


@pytest.mark.parametrize("user", [20, 30])
def test_known_user_with_insufficient_history(bundle_factory, user):
    with pytest.raises(InsufficientHistoryError):
        Recommender(bundle_factory(load=True)).recommend(user, 1)


@pytest.mark.parametrize("user", [1, 15, 31, 2147483647])
def test_unknown_user_below_between_above_ids(bundle_factory, user):
    with pytest.raises(UnknownUserError):
        Recommender(bundle_factory(load=True)).recommend(user, 1)


@pytest.mark.parametrize("user", [0, -1, 2147483648, True, 10.0, "10", None, np.int64(10)])
def test_recommender_invalid_user_ids(bundle_factory, user):
    with pytest.raises(ValueError, match="User ID"):
        Recommender(bundle_factory(load=True)).recommend(user, 1)


@pytest.mark.parametrize("k", [0, -1, 21, True, 1.5, "2", None, np.int64(2)])
def test_recommender_invalid_k(bundle_factory, k):
    with pytest.raises(ValueError, match="K"):
        Recommender(bundle_factory(load=True)).recommend(10, k)


def test_recommender_all_seen_is_empty_list(bundle_factory):
    bundle = bundle_factory(histories=[range(8)], load=True)
    assert Recommender(bundle).recommend(10)["recommendations"] == []


@pytest.mark.parametrize("history_count", [5, 6, 8])
def test_recommender_accepts_at_least_five_ratings(bundle_factory, history_count):
    bundle = bundle_factory(histories=[range(history_count)], items=10, load=True)
    recommender = Recommender(bundle)
    assert recommender.user_row(10) == 0
    result = recommender.recommend(10, 20)["recommendations"]
    assert len(result) == 10 - history_count
    assert {row["movie_id"] for row in result} == set(bundle.movie_ids[history_count:])


@pytest.mark.parametrize("dimensions", [1, 3, 9])
@pytest.mark.parametrize("intercept", [-2.5, 0, 3.25])
def test_score_scaling_across_dimensions_and_intercepts(bundle_factory, dimensions, intercept):
    path = bundle_factory(dimensions=dimensions)
    mutate_bundle(path, metadata={"intercept": intercept})
    bundle = Bundle.load(path)
    try:
        recommender = Recommender(bundle)
        expected = [sum(float(a) * float(b) for a, b in zip(item, bundle.user_vectors[0]))
                    / dimensions ** 0.5 + intercept for item in bundle.item_vectors]
        scores = recommender.scores(0)
        np.testing.assert_allclose(scores, expected, rtol=1e-6, atol=1e-6)
        assert not np.shares_memory(scores, bundle.item_vectors)
        assert not np.shares_memory(scores, bundle.user_vectors)
        positions = brute_positions(expected, bundle.movie_ids, range(5), 2)
        result = recommender.recommend(10, 2)["recommendations"]
        assert [row["movie_id"] for row in result] == bundle.movie_ids[positions].tolist()
        np.testing.assert_allclose([row["score"] for row in result],
                                   np.asarray(expected)[positions], rtol=1e-6, atol=1e-6)
    finally:
        bundle.close()


def test_top_k_exhaustive_small_patterns_all_seen_subsets():
    ids = np.array([2, 7, 11, 30], dtype=np.int64)
    for pattern in product([-1.0, 0.0, 1.0], repeat=4):
        scores = np.array(pattern, dtype=np.float32)
        for mask in product([False, True], repeat=4):
            seen = np.flatnonzero(mask)
            for k in (1, 2, 4, 6):
                actual = top_k_positions(scores, ids, seen, k)
                np.testing.assert_array_equal(actual, brute_positions(scores, ids, seen, k))
                assert actual.ndim == 1 and actual.dtype.kind in "iu"
                assert len(np.unique(actual)) == len(actual)


def test_top_k_zero_and_large_boundary_ties_preserve_inputs():
    ids = np.arange(1, 258, dtype=np.int64) * 3
    for scores in (np.zeros(257, dtype=np.float32),
                   np.array([0.] * 254 + [2., 3., 2.], dtype=np.float32)):
        seen = np.array([0, 0, 2, 255], dtype=np.int32)
        snapshots = [value.copy() for value in (scores, ids, seen)]
        result = top_k_positions(scores, ids, seen, 7)
        np.testing.assert_array_equal(result, brute_positions(scores, ids, seen, 7))
        for after, before in zip((scores, ids, seen), snapshots):
            np.testing.assert_array_equal(after, before)


@pytest.mark.parametrize("seen", [[], np.array([]), np.array([], dtype=np.float32)])
def test_top_k_accepts_explicit_empty_float_seen(seen):
    np.testing.assert_array_equal(top_k_positions([0, 0], [7, 14], seen, 5), [0, 1])
    assert top_k_positions([], [], seen, 1).size == 0


@pytest.mark.parametrize("seen", [[0.0], [True], ["0"], [-1], [2], [[0]], np.array([0], dtype=object)])
def test_top_k_rejects_nonempty_bad_seen_dtype_shape_or_bounds(seen):
    with pytest.raises(BundleError):
        top_k_positions([1, 2], [7, 14], seen, 1)


@pytest.mark.parametrize("k", [0, -1, True, 1.5, "2", None, np.int64(2)])
def test_top_k_invalid_k(k):
    with pytest.raises(ValueError):
        top_k_positions([1, 2], [7, 14], [], k)


@pytest.mark.parametrize("ids", [[0, 7], [-1, 7], [7, 7], [14, 7]])
def test_top_k_invalid_catalog_ids(ids):
    with pytest.raises(BundleError):
        top_k_positions([1, 2], ids, [], 1)


@pytest.mark.parametrize("scores,ids", [([1], [7, 14]), ([[1, 2]], [[7, 14]]),
                                        ([1, 2], [[7, 14]])])
def test_top_k_invalid_shapes(scores, ids):
    with pytest.raises(BundleError):
        top_k_positions(scores, ids, [], 1)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("seen", [[], [0]])
def test_top_k_nonfinite_scores_even_if_seen(value, seen):
    with pytest.raises(BundleError):
        top_k_positions([value, 1], [7, 14], seen, 1)


def test_top_k_legacy_parity_without_training_or_persistent_torch_changes():
    import torch

    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    with torch.random.fork_rng(devices=[]):
        try:
            from src.models.baselines import top_k

            ids = np.array([2, 7, 11, 30], dtype=np.int64)
            for pattern in product([-1., 0., 1.], repeat=4):
                for mask in product([False, True], repeat=4):
                    seen = np.flatnonzero(mask)
                    for k in (1, 2, 4, 6):
                        positions = top_k_positions(pattern, ids, seen, k)
                        assert ids[positions].tolist() == top_k(pattern, ids, ids[seen], k)
        finally:
            torch.set_num_threads(threads)
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def test_serving_runtime_needs_only_numpy_and_stdlib(bundle_factory):
    path = bundle_factory()
    script = """
import importlib.abc
import sys
class BlockExternal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'scipy', 'psycopg', 'psycopg2'}:
            raise AssertionError('Serving imported forbidden dependency: ' + fullname)
sys.meta_path.insert(0, BlockExternal())
from src.serving.bundle import Bundle
from src.serving.retrieval import Recommender
bundle = Bundle.load(sys.argv[1])
try:
    assert len(Recommender(bundle).recommend(10, 20)['recommendations']) == 3
finally:
    bundle.close()
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)],
                            cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
