"""
Basic sanity tests. Run with: pytest tests/ -v

These are deliberately lightweight — the goal is to demonstrate test
discipline and catch obvious regressions (schema drift, retrieval
returning nothing, model artifact loading), not to be an exhaustive
test suite for a demo project.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from rag_retriever import PolicyRetriever, build_query_from_case  # noqa: E402

DATA_DIR = ROOT / "data"


def test_synthetic_data_exists():
    assert (DATA_DIR / "entities.parquet").exists(), "Run data/generate_synthetic_data.py first"
    assert (DATA_DIR / "transactions.parquet").exists()


def test_transactions_schema():
    df = pd.read_parquet(DATA_DIR / "transactions.parquet")
    required_cols = {
        "transaction_id", "sender_entity_id", "receiver_entity_id",
        "amount_usd", "narrative_text", "is_suspicious",
    }
    assert required_cols.issubset(df.columns)
    assert len(df) > 0
    assert df["amount_usd"].min() > 0


def test_engineered_features_exist():
    feat_path = DATA_DIR / "transaction_features.parquet"
    if not feat_path.exists():
        pytest.skip("Run src/features_spark.py first")
    df = pd.read_parquet(feat_path)
    assert "sender_txn_count_30d" in df.columns
    assert "log_amount" in df.columns


def test_retriever_returns_relevant_docs():
    retriever = PolicyRetriever()
    assert len(retriever.docs) >= 3

    query = build_query_from_case({"near_round_threshold_flag": 1})
    results = retriever.retrieve(query, top_k=1)
    assert len(results) == 1
    top_doc, score = results[0]
    assert "structuring" in top_doc.doc_id.lower()
    assert score > 0


def test_retriever_shell_entity_query():
    retriever = PolicyRetriever()
    query = build_query_from_case({"sender_high_risk_country": 1, "sender_opacity_flag": 1})
    results = retriever.retrieve(query, top_k=1)
    top_doc, score = results[0]
    assert "shell" in top_doc.doc_id.lower()


def test_experiment_log_is_valid_jsonl():
    log_path = ROOT / "docs" / "experiment_log.jsonl"
    if not log_path.exists():
        pytest.skip("Run src/train_baseline.py first")
    lines = log_path.read_text().strip().splitlines()
    assert len(lines) > 0
    for line in lines:
        entry = json.loads(line)  # must not raise
        assert "precision" in entry and "recall" in entry


def test_model_artifacts_exist():
    for fname in ["xgb_model.joblib", "test_holdout.parquet", "feature_cols.json"]:
        path = DATA_DIR / fname
        if not path.exists():
            pytest.skip(f"Run src/train_baseline.py first ({fname} missing)")
        assert path.exists()
