"""Build a confirmatory benchmark from an already frozen feature snapshot.

The Milestone 8 caller must freeze model selection before invoking this helper.
This module neither creates features nor samples, fits, or selects models.
"""

import hashlib
import math
from pathlib import Path

from psycopg import sql
from psycopg.pq import TransactionStatus

from src.data.build_temporal_datasets import validate_schema
from src.features import build_sql_features as features


SQL_DIR = Path(__file__).resolve().parents[2] / "sql/holdout"
SPLIT = "confirmatory_2022"
TABLES = ("partition_metadata", "candidate_catalog", "label_events", "positive_truth", "ranking_users")


def _validate_parameters(schema, feature_schema, cutoff, label_end, positive_threshold, minimum_history):
    validate_schema(schema)
    features.validate_schema(feature_schema)
    for name, value in (("cutoff", cutoff), ("label_end", label_end)):
        if type(value) is not int or not 0 <= value < 2**63:
            raise ValueError(f"{name} must be a nonnegative bigint epoch")
    if cutoff >= label_end:
        raise ValueError("Label window must have positive duration")
    if (type(positive_threshold) not in (int, float) or not math.isfinite(positive_threshold)
            or not 0.5 <= positive_threshold <= 5 or positive_threshold * 2 % 1):
        raise ValueError("Positive threshold must be a finite half-star value in range")
    if type(minimum_history) is not int or not 1 <= minimum_history < 2**63:
        raise ValueError("minimum_history must be a positive bigint")


def _relation_oids(conn, schema, names):
    return {name: conn.execute("SELECT %s::regclass::oid", (f"{schema}.{name}",)).fetchone()[0]
            for name in names}


def _validate_result(conn, parameters, context, summary, integrity_sql):
    """All integrity checks must pass inside the publication transaction."""
    checks = conn.execute(sql.SQL(integrity_sql).format(
        feature_schema=sql.Identifier(parameters["feature_schema"])), parameters).fetchone()[0]
    source = summary["source_timeline"]
    checks.update(
        source_count_mismatch=int(source["total"] != context["source_rating_rows"]),
        history_count_mismatch=int(source["before_cutoff"] != context["history_rows"]),
        window_count_mismatch=int(summary["window_ratings"] != source["label_window"]),
        window_user_mismatch=int(summary["window_users"] != source["label_window_users"]),
        window_positive_mismatch=int(summary["observed_positive_labels"] != source["label_window_positives"]),
        status_count_mismatch=int(sum(summary["status_counts"].values()) != summary["window_ratings"]),
        source_timeline_mismatch=int(source["total"] != source["before_cutoff"] + source["label_window"] + source["at_or_after_label_end"]),
        cohort_count_mismatch=int(summary["window_users"] != sum(summary[f"window_{c}_users"] for c in ("cold", "sparse", "warm"))),
        warm_cohort_mismatch=int(summary["window_warm_users"] != summary["ranking_users"] + summary["window_warm_users_without_eligible_positive"]),
        eligible_status_mismatch=int(summary["eligible_positive_labels"] != summary["status_counts"].get("eligible_positive", 0)),
    )
    for name, failures in checks.items():
        if failures != 0:
            raise ValueError(f"Holdout integrity failed: {name} ({failures})")
    if summary["eligible_positive_labels"] == 0:
        raise ValueError("No eligible positive ground truth; do not publish an empty benchmark")
    return checks


def build_holdout(conn, schema, feature_schema, cutoff=1640995200, label_end=1672531200,
                  positive_threshold=4.0, minimum_history=5):
    """Atomically create a fresh, baseline-compatible confirmatory dataset.

    Requires an idle autocommit connection and exactly one matching snapshot
    context. Returns a JSON-serializable audit only after the transaction commits.
    Candidate membership uses the entire historical catalog minus seen pairs;
    future low ratings never remove candidates. No raw/clean data is modified.
    """
    _validate_parameters(schema, feature_schema, cutoff, label_end, positive_threshold, minimum_history)
    if not conn.autocommit or conn.info.transaction_status != TransactionStatus.IDLE:
        raise ValueError("Holdout requires an idle autocommit=True connection with explicit transactions")
    parameters = dict(split=SPLIT, feature_schema=feature_schema, cutoff=cutoff, label_end=label_end,
                      positive_threshold=float(positive_threshold), minimum_history=minimum_history)
    scripts = {p.name: p.read_text() for p in sorted(SQL_DIR.glob("*.sql"))}
    report = {"schema": schema, "configuration": parameters,
              "sql_sha256": {name: hashlib.sha256(body.encode()).hexdigest() for name, body in scripts.items()}}
    with conn.transaction():
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        conn.execute("SET LOCAL TIME ZONE 'UTC'")
        conn.execute("SET LOCAL work_mem='64MB'")
        conn.execute("SET LOCAL max_parallel_workers_per_gather=0")
        if conn.execute("SELECT 1 FROM pg_namespace WHERE nspname=%s", (schema,)).fetchone():
            raise ValueError("Dataset schema already exists; choose a fresh schema")
        if not conn.execute("SELECT 1 FROM pg_namespace WHERE nspname=%s", (feature_schema,)).fetchone():
            raise ValueError("Feature snapshot must already exist; the parent builds it after selection freeze")
        contexts = conn.execute(sql.SQL("SELECT to_jsonb(c) FROM {}.snapshot_context c").format(
            sql.Identifier(feature_schema))).fetchall()
        if len(contexts) != 1 or contexts[0][0]["cutoff_epoch"] != cutoff:
            raise ValueError("Exactly one feature snapshot_context with matching cutoff is required")
        context = contexts[0][0]
        history = conn.execute(sql.SQL("SELECT COUNT(*), MAX(rating_timestamp) FROM {}.history_ratings").format(
            sql.Identifier(feature_schema))).fetchone()
        if (not history[0] or history[1] >= cutoff or context["max_history_timestamp"] != history[1]
                or context["history_rows"] != history[0]):
            raise ValueError("Feature snapshot history count/max timestamp violates the cutoff contract")
        if context["source_database"] != conn.info.dbname:
            raise ValueError("Feature snapshot belongs to a different source database")
        source_count = conn.execute("SELECT COUNT(*) FROM clean.ratings").fetchone()[0]
        if context["source_rating_rows"] != source_count:
            raise ValueError("Source population changed since the frozen feature snapshot")
        feature_relations = ("snapshot_context", "history_ratings", "user_features", "movie_features")
        report["feature_snapshot"] = {"context": context, "max_history_timestamp": history[1],
                                      "relation_oids": _relation_oids(conn, feature_schema, feature_relations)}
        conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        conn.execute(sql.SQL("SET LOCAL search_path TO {}, pg_catalog").format(sql.Identifier(schema)))
        conn.execute(scripts["001_tables.sql"])
        conn.execute("INSERT INTO partition_metadata VALUES (%s,%s,%s,%s,%s,%s)",
                     (SPLIT, feature_schema, cutoff, label_end, positive_threshold, minimum_history))
        for name in ("002_catalog.sql", "003_label_events.sql", "004_derived.sql"):
            query = sql.SQL(scripts[name]).format(feature_schema=sql.Identifier(feature_schema))
            conn.execute(query, parameters if "%(" in scripts[name] else None)
        for table in TABLES:
            conn.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(table)))
        summary = conn.execute(sql.SQL(scripts["005_summary.sql"]).format(), parameters).fetchone()[0]
        report["validations"] = _validate_result(conn, parameters, context, summary, scripts["006_integrity.sql"])
        report["counts"] = summary
        def fraction(numerator, denominator):
            return numerator / denominator if denominator else None
        report["coverage"] = {
            "retained_positive_fraction": fraction(summary["eligible_positive_labels"], summary["observed_positive_labels"]),
            "retained_window_user_fraction": fraction(summary["ranking_users"], summary["window_users"]),
            "retained_warm_window_user_fraction": fraction(summary["ranking_users"], summary["window_warm_users"]),
            "retained_all_warm_history_user_fraction": fraction(summary["ranking_users"], summary["all_warm_history_users"]),
        }
        report["relation_oids"] = _relation_oids(conn, schema, (*TABLES, "historical_pairs", "history_user_counts"))
        report["execution_settings"] = {name: conn.execute("SELECT current_setting(%s)", (name,)).fetchone()[0]
                                        for name in ("work_mem", "max_parallel_workers_per_gather")}
        report["source_snapshot_utc"] = conn.execute("SELECT transaction_timestamp()::text").fetchone()[0]
    return report
