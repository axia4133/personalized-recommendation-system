"""HTTP contract tests using only a tiny, fully validated NumPy snapshot."""

import hashlib
import importlib
import inspect
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.serving import api
from src.serving.bundle import Bundle, BundleError


def create_bundle(tmp_path):
    """Write the fixed bundle format without training, network, or a database."""
    arrays = {
        "user_ids": np.array([1, 2, 3], dtype=np.int64),
        "movie_ids": np.arange(10, 110, 10, dtype=np.int64),
        "user_vectors": np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32),
        "item_vectors": np.array(
            [[0, 1], [1, 0], [2, 0], [3, 0], [4, 0],
             [8, 1], [8, 2], [-8, 3], [0, 4], [2, 5]], dtype=np.float32
        ),
        "history_counts": np.array([5, 1, 6], dtype=np.int64),
        "seen_indptr": np.array([0, 5, 6, 12], dtype=np.int64),
        "seen_indices": np.array([0, 1, 2, 3, 4, 0, 0, 1, 2, 3, 4, 5], dtype=np.int32),
    }
    for name, array in arrays.items():
        np.save(tmp_path / f"{name}.npy", array, allow_pickle=False)
    titles = [f"Movie {i} (2000)" for i in range(10)]
    titles[5] = "Amélie, Le Fabuleux Destin (2001)"
    titles[6] = "千と千尋の神隠し (2001)"
    (tmp_path / "movies.json").write_text(json.dumps([
        {"movie_id": int(movie_id), "title": title}
        for movie_id, title in zip(arrays["movie_ids"], titles)
    ], ensure_ascii=False), encoding="utf-8")
    filenames = [
        "user_ids.npy", "movie_ids.npy", "user_vectors.npy", "item_vectors.npy",
        "history_counts.npy", "seen_indptr.npy", "seen_indices.npy", "movies.json",
    ]
    manifest = {
        "format_version": 1, "status": "complete", "dimensions": 2,
        "minimum_history": 5, "maximum_k": 100, "users": 3,
        "catalog_movies": 10, "supported_users": 2, "history_rows": 12,
        "cutoff_epoch": 1640995200, "as_of_utc": "2022-01-01T00:00:00+00:00",
        "model_id": "synthetic-v1", "intercept": 0.25,
        "score_rule": "dot/sqrt(dimensions)+intercept",
        "files": {name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
                  for name in filenames},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


@pytest.fixture
def bundle_path(tmp_path):
    return create_bundle(tmp_path)


@pytest.fixture
def client(bundle_path):
    with TestClient(api.create_app(bundle_path)) as client:
        yield client


def test_health_ready(client):
    assert client.get("/health").json() == {
        "status": "ok", "model_version": "synthetic-v1",
        "as_of_utc": "2022-01-01T00:00:00+00:00", "catalog_movies": 10,
        "supported_users": 2, "retrieval": "exact",
    }
    assert client.get("/health").status_code == 200


def test_default_exact_raw_scores_titles_and_tie_break(client):
    response = client.get("/recommendations/1")
    assert response.status_code == 200
    result = response.json()
    assert result["user_id"] == 1
    assert result["model_version"] == "synthetic-v1"
    assert result["as_of_utc"] == "2022-01-01T00:00:00+00:00"
    items = result["recommendations"]
    assert [item["movie_id"] for item in items] == [60, 70, 100, 90, 80]
    assert items[0]["title"] == "Amélie, Le Fabuleux Destin (2001)"
    assert items[1]["title"] == "千と千尋の神隠し (2001)"
    assert all(math.isfinite(item["score"]) for item in items)
    assert [item["score"] for item in items] == pytest.approx(
        np.array([8, 8, 2, 0, -8], dtype=np.float32) / np.sqrt(2) + 0.25
    )
    assert items[0]["score"] > 1 and items[-1]["score"] < 0
    assert result == client.get("/recommendations/1?k=10").json()


@pytest.mark.parametrize("user_id,seen", [(1, {10, 20, 30, 40, 50}),
                                         (3, {10, 20, 30, 40, 50, 60})])
@pytest.mark.parametrize("k", [1, 10, 100])
def test_bounds_exclude_seen_and_are_deterministic(client, user_id, seen, k):
    url = f"/recommendations/{user_id}?k={k}"
    response = client.get(url)
    assert response.status_code == 200
    assert response.json() == client.get(url).json()
    items = response.json()["recommendations"]
    assert len(items) == min(k, 10 - len(seen))
    assert not seen.intersection(item["movie_id"] for item in items)


@pytest.mark.parametrize("user_id", [4, 2147483647])
def test_unknown_user(client, user_id):
    assert client.get(f"/recommendations/{user_id}").status_code == 404


def test_insufficient_history(client):
    response = client.get("/recommendations/2")
    assert response.status_code == 422
    assert "five" in response.json()["detail"]


@pytest.mark.parametrize("user_id", ["0", "-1", "2147483648", "abc", "1.5"])
def test_invalid_user_id(client, user_id):
    assert client.get(f"/recommendations/{user_id}").status_code == 422


@pytest.mark.parametrize("k", ["0", "-1", "101", "1.5", "abc", ""])
def test_invalid_k(client, k):
    assert client.get(f"/recommendations/1?k={k}").status_code == 422


def test_default_k_forwarded_and_http_max_independent(client, monkeypatch):
    recommender = client.app.state.recommender
    original = recommender.recommend
    calls = []

    def record(user_id, k):
        calls.append(k)
        return original(user_id, k)

    monkeypatch.setattr(recommender, "recommend", record)
    # Raising the bundle limit must never raise the HTTP limit.
    recommender.bundle.manifest["maximum_k"] = 200
    assert client.get("/recommendations/1").status_code == 200
    assert client.get("/recommendations/1?k=100").status_code == 200
    assert client.get("/recommendations/1?k=101").status_code == 422
    assert calls == [10, 100]


def test_static_snapshot_and_no_history_updates(client, bundle_path):
    before = {path.name: path.read_bytes() for path in bundle_path.iterdir()}
    bundle = client.app.state.recommender.bundle
    counts = bundle.history_counts.copy()
    seen = bundle.seen_indices.copy()
    first = client.get("/recommendations/1").json()
    for _ in range(3):
        assert client.get("/recommendations/1").json() == first
        assert client.get("/recommendations/2").status_code == 422
    np.testing.assert_array_equal(bundle.history_counts, counts)
    np.testing.assert_array_equal(bundle.seen_indices, seen)
    assert {path.name: path.read_bytes() for path in bundle_path.iterdir()} == before
    assert first["as_of_utc"] == client.get("/health").json()["as_of_utc"]
    assert client.post("/recommendations/1", json={"movie_id": 60}).status_code == 405


def test_readiness_and_shutdown_close(bundle_path, monkeypatch):
    application = api.create_app(bundle_path)
    original = Bundle.close
    closed = []

    def close(bundle):
        closed.append(bundle)
        original(bundle)

    monkeypatch.setattr(Bundle, "close", close)
    with TestClient(application) as client:
        bundle = application.state.recommender.bundle
        assert client.get("/health").status_code == 200
        assert not closed
    assert closed == [bundle]
    assert application.state.recommender is None
    assert bundle.user_vectors._mmap.closed
    with TestClient(application) as client:
        assert client.get("/health").status_code == 200


def test_no_lifespan_means_not_ready(bundle_path):
    client = TestClient(api.create_app(bundle_path))
    assert client.get("/health").status_code == 503
    assert client.get("/recommendations/1").status_code == 503


@pytest.mark.parametrize("component", ["user_vectors.npy", "manifest.json"])
def test_corrupt_startup_fails(bundle_path, component):
    (bundle_path / component).write_bytes(b"corrupt")
    application = api.create_app(bundle_path)
    with pytest.raises(BundleError):
        with TestClient(application):
            pytest.fail("Corrupt bundle became ready")
    assert application.state.recommender is None


def test_validation_failure_prevents_readiness(bundle_path):
    path = bundle_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["supported_users"] = 3
    path.write_text(json.dumps(manifest))
    application = api.create_app(bundle_path)
    with pytest.raises(BundleError, match="totals disagree"):
        with TestClient(application):
            pytest.fail("Invalid bundle became ready")
    assert application.state.recommender is None


def test_unavailable_startup_fails(tmp_path):
    application = api.create_app(tmp_path / "missing")
    with pytest.raises(BundleError):
        with TestClient(application):
            pytest.fail("Missing bundle became ready")
    assert application.state.recommender is None


def test_recommender_construction_failure_closes_bundle(bundle_path, monkeypatch):
    loaded = Bundle.load(bundle_path)
    monkeypatch.setattr(Bundle, "load", lambda path: loaded)

    def fail(bundle):
        raise BundleError("Cannot initialize retrieval")

    monkeypatch.setattr(api, "Recommender", fail)
    application = api.create_app(bundle_path)
    with pytest.raises(BundleError):
        with TestClient(application):
            pass
    assert application.state.recommender is None
    assert loaded.user_vectors._mmap.closed


def test_bundle_error_is_generic(client, monkeypatch):
    def fail(*args):
        raise BundleError("secret /private/model/broken.npy")

    monkeypatch.setattr(client.app.state.recommender, "recommend", fail)
    response = client.get("/recommendations/1")
    assert response.status_code == 503
    assert response.json() == {"detail": "Recommendation service unavailable"}


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_response_scores_are_unavailable(client, monkeypatch, score):
    recommender = client.app.state.recommender
    result = recommender.recommend(1, 1)
    result["recommendations"][0]["score"] = score
    monkeypatch.setattr(recommender, "recommend", lambda *args: result)
    assert client.get("/recommendations/1").status_code == 503


def test_environment_path_and_explicit_precedence(bundle_path, monkeypatch):
    monkeypatch.setenv("RECSYS_BUNDLE_PATH", str(bundle_path))
    with TestClient(api.create_app()) as client:
        assert client.get("/health").status_code == 200
    monkeypatch.setenv("RECSYS_BUNDLE_PATH", str(bundle_path / "missing"))
    with TestClient(api.create_app(bundle_path)) as client:
        assert client.get("/health").status_code == 200


def test_default_path_is_loaded_only_at_startup(monkeypatch):
    monkeypatch.delenv("RECSYS_BUNDLE_PATH", raising=False)
    paths = []

    def fail(path):
        paths.append(path)
        raise BundleError("Missing")

    monkeypatch.setattr(Bundle, "load", fail)
    importlib.reload(api)
    application = api.create_app()
    assert paths == []
    with pytest.raises(BundleError):
        with TestClient(application):
            pass
    assert paths == ["artifacts/serving/pre20220101-v1"]


def test_import_has_no_heavy_runtime_dependencies_or_bundle_load():
    code = """
import sys
from importlib.abc import MetaPathFinder
class BlockHeavy(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'scipy', 'psycopg', 'psycopg2'}:
            raise AssertionError('Forbidden runtime import: ' + fullname)
sys.meta_path.insert(0, BlockHeavy())
from src.serving.bundle import Bundle
def fail(*args, **kwargs):
    raise AssertionError('Import attempted bundle loading')
Bundle.load = fail
from src.serving.api import app, create_app
assert app.state.recommender is None
assert create_app().state.recommender is None
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                            cwd=Path(__file__).resolve().parents[1])
    assert result.returncode == 0, result.stderr


def test_openapi_typed_contract_docs_and_sync_routes(client):
    schema = client.get("/openapi.json").json()
    description = schema["info"]["description"]
    assert "static as-of" in description
    assert "existing user IDs only" in description
    assert "new history writes" in description
    assert "not probabilities" in description
    params = schema["paths"]["/recommendations/{user_id}"]["get"]["parameters"]
    assert params[0]["schema"]["maximum"] == 2147483647
    assert params[1]["schema"]["maximum"] == 100
    assert params[1]["schema"]["default"] == 10
    fields = schema["components"]["schemas"]["Recommendation"]["properties"]
    assert fields["score"]["type"] == "number"
    assert fields["movie_id"]["type"] == "integer"
    for route in client.app.routes:
        if route.path in {"/health", "/recommendations/{user_id}"}:
            assert not inspect.iscoroutinefunction(route.endpoint)


@pytest.mark.parametrize('field,value', [('minimum_history',1),('maximum_k',20)])
def test_startup_refuses_bundle_policy_that_disagrees_with_http_contract(bundle_path,field,value):
    import json
    path=bundle_path/'manifest.json'
    manifest=json.loads(path.read_text());manifest[field]=value
    if field=='minimum_history':manifest['supported_users']=3
    path.write_text(json.dumps(manifest))
    with pytest.raises(BundleError,match='HTTP contract'):
        with TestClient(api.create_app(bundle_path)):
            pass
