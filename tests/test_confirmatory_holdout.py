"""Confirmatory-only construction; every database here is a disposable fixture."""

from datetime import datetime, timezone
import json
from types import SimpleNamespace

import pytest
from psycopg import sql
from psycopg.pq import TransactionStatus

from test_temporal_datasets import database  # noqa: F401 -- synthetic database fixture
from src.data import build_confirmatory_holdout as holdout
from src.evaluation import run_baselines as baseline
from src.features import build_sql_features as features


CUTOFF = 1640995200
END = 1672531200
FEATURES = "features_confirmatory_fixture"
SCHEMA = "datasets_confirmatory_fixture"


@pytest.fixture
def snapshot(database):
    conn, _ = database
    # Replace the synthetic ratings before freezing the confirmatory snapshot.
    # The earlier fixture snapshots are irrelevant to this benchmark.
    conn.execute("DELETE FROM public.ratings")
    history = [(1, 1, 5, CUTOFF-2), (1, 2, 2, CUTOFF-1),
               (2, 1, 3, CUTOFF-3), (3, 1, 3, CUTOFF-4), (3, 2, 3, CUTOFF-3)]
    history += [(50, i, 3, CUTOFF-100-i) for i in range(1, 13)]
    window = [(1, 3, 5, CUTOFF), (1, 4, 2, CUTOFF+1),
              (1, 13, 5, CUTOFF+2), (2, 3, 5, CUTOFF+3),
              (9, 3, 5, CUTOFF+4), (3, 5, 2, END-1)]
    future = [(1, 5, 5, END), (2, 6, 5, END+1)]
    with conn.cursor() as cur:
        cur.executemany("INSERT INTO public.ratings VALUES (%s,%s,%s,%s)", history+window+future)
    config = json.loads((features.ROOT / "configs/features.json").read_text())
    config.update(snapshot_schema=FEATURES, cutoff_utc=datetime.fromtimestamp(CUTOFF, timezone.utc).isoformat(),
                  inspect_query_plans=False)
    features.build_snapshot(conn, FEATURES, config)
    return conn


def build(conn, **kwargs):
    return holdout.build_holdout(conn, SCHEMA, FEATURES, minimum_history=2, **kwargs)


def fingerprint(conn):
    relations = [f"{FEATURES}.{name}" for name in features.TABLES]
    relations += ["public.ratings", "clean.ratings", "public.movies", "clean.movies"]
    result = {}
    for relation in relations:
        schema, name = relation.split(".")
        rows = conn.execute(sql.SQL("SELECT to_jsonb(t)::text FROM {}.{} t ORDER BY to_jsonb(t)::text").format(
            sql.Identifier(schema), sql.Identifier(name))).fetchall()
        oid = conn.execute("SELECT %s::regclass::oid", (relation,)).fetchone()[0]
        result[relation] = (oid, rows)
    return result


def test_boundaries_coverage_and_frozen_sources(snapshot):
    before = fingerprint(snapshot)
    report = build(snapshot)
    assert fingerprint(snapshot) == before
    json.dumps(report, allow_nan=False)
    counts = report["counts"]
    assert counts["window_ratings"] == 6
    assert counts["window_users"] == 4
    assert counts["observed_positive_labels"] == 4
    assert counts["eligible_positive_labels"] == 1
    assert counts["status_counts"] == {"eligible_positive": 1, "below_positive_threshold": 2,
        "no_item_history": 1, "sparse_user": 1, "cold_user": 1}
    assert (counts["window_cold_users"], counts["window_sparse_users"], counts["window_warm_users"]) == (1, 1, 2)
    assert counts["ranking_users"] == 1
    assert counts["all_warm_history_users"] == 3
    assert counts["window_warm_users_without_eligible_positive"] == 1
    assert counts["catalog_items"] == 12
    assert counts["source_timeline"] == dict(total=25, before_cutoff=17, label_window=6,
        label_window_users=4, label_window_positives=4, at_or_after_label_end=2, at_cutoff=1, at_label_end=1)
    assert report["coverage"]["retained_positive_fraction"] == 0.25
    assert report["coverage"]["retained_window_user_fraction"] == 0.25
    assert report["coverage"]["retained_all_warm_history_user_fraction"] == 1/3
    assert report["validations"] and set(report["validations"].values()) == {0}
    assert report["feature_snapshot"]["max_history_timestamp"] == CUTOFF-1
    assert report["execution_settings"] == {"work_mem": "64MB", "max_parallel_workers_per_gather": "0"}
    assert len(report["sql_sha256"]) == 6
    assert all(len(value) == 64 for value in report["sql_sha256"].values())
    rows = snapshot.execute(f"SELECT user_id,movie_id,rating_timestamp FROM {SCHEMA}.label_events ORDER BY rating_timestamp").fetchall()
    assert rows[0] == (1, 3, CUTOFF)
    assert rows[-1] == (3, 5, END-1)
    assert snapshot.execute(f"SELECT COUNT(*) FROM {SCHEMA}.historical_pairs").fetchone()[0] == 17
    assert snapshot.execute(f"SELECT DISTINCT split FROM {SCHEMA}.history_user_counts").fetchall() == [(holdout.SPLIT,)]
    tables = snapshot.execute("SELECT tablename FROM pg_tables WHERE schemaname=%s", (SCHEMA,)).fetchall()
    assert {r[0] for r in tables} == set(holdout.TABLES)
    label_columns = snapshot.execute("SELECT column_name FROM information_schema.columns WHERE table_schema=%s AND table_name='label_events' ORDER BY ordinal_position", (SCHEMA,)).fetchall()
    assert [c[0] for c in label_columns] == ["split", "user_id", "movie_id", "rating", "rating_timestamp",
        "is_positive", "history_count", "has_movie_history", "seen_before", "label_status"]


def test_baseline_candidates_use_only_history(snapshot):
    report = build(snapshot)
    inputs = baseline.load_inputs(snapshot, SCHEMA, report["configuration"])
    truth = baseline.load_truth(snapshot, SCHEMA, holdout.SPLIT, inputs)
    assert inputs.users.tolist() == [1]
    assert inputs.movie_ids.tolist() == list(range(1, 13))
    assert inputs.seen[0].tolist() == [1, 2]
    assert inputs.candidate_counts.tolist() == [10]
    candidates = set(inputs.movie_ids) - set(inputs.seen[0])
    assert candidates == set(range(3, 13))
    assert 3 in candidates and 4 in candidates  # Future positive and future low rating.
    assert 5 in candidates  # Even the exact-end label cannot affect candidates.
    assert 13 not in candidates  # Future-only item has no historical catalog entry.
    assert truth == {1: {3}}


def test_existing_schema_refused(snapshot):
    build(snapshot)
    before = fingerprint(snapshot)
    with pytest.raises(ValueError, match="already exists"):
        build(snapshot)
    assert fingerprint(snapshot) == before
    assert snapshot.execute(f"SELECT COUNT(*) FROM {SCHEMA}.positive_truth").fetchone()[0] == 1


def test_wrong_cutoff_refused(snapshot):
    with pytest.raises(ValueError, match="matching cutoff"):
        build(snapshot, cutoff=CUTOFF+1)
    assert snapshot.execute("SELECT 1 FROM pg_namespace WHERE nspname=%s", (SCHEMA,)).fetchone() is None


@pytest.mark.parametrize("change", [
    "UPDATE {f}.snapshot_context SET max_history_timestamp=cutoff_epoch",
    "UPDATE {f}.history_ratings SET rating_timestamp={cutoff} WHERE user_id=1 AND movie_id=1",
    "ALTER TABLE {f}.snapshot_context DROP CONSTRAINT snapshot_context_pkey; "
    "INSERT INTO {f}.snapshot_context SELECT * FROM {f}.snapshot_context",
    "DELETE FROM {f}.snapshot_context",
])
def test_invalid_snapshot_history_and_context_refused(snapshot, change):
    snapshot.execute(change.format(f=FEATURES, cutoff=CUTOFF))
    with pytest.raises(ValueError, match="snapshot_context|history count/max"):
        build(snapshot)
    assert snapshot.execute("SELECT 1 FROM pg_namespace WHERE nspname=%s", (SCHEMA,)).fetchone() is None


def test_failure_after_ddl_rolls_back_everything(snapshot, monkeypatch):
    before = fingerprint(snapshot)
    def fail(*args):
        raise ValueError("Injected validation failure")
    monkeypatch.setattr(holdout, "_validate_result", fail)
    with pytest.raises(ValueError, match="Injected"):
        build(snapshot)
    assert snapshot.execute("SELECT 1 FROM pg_namespace WHERE nspname=%s", (SCHEMA,)).fetchone() is None
    assert fingerprint(snapshot) == before


def test_zero_truth_rolls_back(snapshot):
    before = fingerprint(snapshot)
    with pytest.raises(ValueError, match="empty benchmark"):
        holdout.build_holdout(snapshot, SCHEMA, FEATURES, minimum_history=100)
    assert snapshot.execute("SELECT 1 FROM pg_namespace WHERE nspname=%s", (SCHEMA,)).fetchone() is None
    assert fingerprint(snapshot) == before


@pytest.mark.parametrize("kwargs", [
    {"schema": "public"}, {"schema": "datasets_Upper"}, {"feature_schema": "features_Upper"},
    {"feature_schema": "public"}, {"cutoff": True}, {"cutoff": -1}, {"cutoff": 2**63},
    {"label_end": CUTOFF}, {"label_end": 1.5}, {"positive_threshold": float("nan")},
    {"positive_threshold": float("inf")}, {"positive_threshold": True}, {"positive_threshold": 3.7},
    {"positive_threshold": 0}, {"minimum_history": True}, {"minimum_history": 0},
    {"minimum_history": 2**63},
])
def test_bad_parameters_rejected_without_queries(kwargs):
    params = dict(schema=SCHEMA, feature_schema=FEATURES)
    params.update(kwargs)
    with pytest.raises(ValueError):
        holdout.build_holdout(None, **params)


def test_explicit_autocommit_required():
    with pytest.raises(ValueError, match="autocommit"):
        holdout.build_holdout(SimpleNamespace(autocommit=False), SCHEMA, FEATURES)


def test_label_template_preserves_temporal_split_contract():
    assert (holdout.SQL_DIR / "003_label_events.sql").read_text() == (
        features.ROOT / "sql/splits/003_label_events.sql").read_text()


@pytest.mark.parametrize("table", ["user_features", "movie_features"])
def test_integrity_rejects_future_feature_timestamps(snapshot, table):
    snapshot.execute(sql.SQL("UPDATE {}.{} SET last_rating_timestamp=%s").format(
        sql.Identifier(FEATURES), sql.Identifier(table)), (CUTOFF,))
    before = fingerprint(snapshot)
    with pytest.raises(ValueError, match="future_.*_features"):
        build(snapshot)
    assert snapshot.execute("SELECT 1 FROM pg_namespace WHERE nspname=%s", (SCHEMA,)).fetchone() is None
    assert fingerprint(snapshot) == before


def test_source_population_change_refused(snapshot):
    snapshot.execute("INSERT INTO public.ratings VALUES (99,1,5,%s)", (END+2,))
    with pytest.raises(ValueError, match="Source population changed"):
        build(snapshot)
    assert snapshot.execute("SELECT 1 FROM pg_namespace WHERE nspname=%s", (SCHEMA,)).fetchone() is None


def test_missing_snapshot_is_never_built(database):
    conn, _ = database
    with pytest.raises(ValueError, match="must already exist"):
        holdout.build_holdout(conn, SCHEMA, "features_missing")
    assert conn.execute("SELECT 1 FROM pg_namespace WHERE nspname IN (%s,%s)",
                        (SCHEMA, "features_missing")).fetchone() is None


def test_active_transaction_refused():
    conn = SimpleNamespace(autocommit=True, info=SimpleNamespace(transaction_status=TransactionStatus.INTRANS))
    with pytest.raises(ValueError, match="idle autocommit"):
        holdout.build_holdout(conn, SCHEMA, FEATURES)
