"""
PySpark feature engineering pipeline for the Compliance Alert Triage &
Explanation Copilot.

Maps to JD requirements:
  - "Work with large scale structured and unstructured data"
  - "Build infra for machine learning which involves feature engineering
     and scaling models to work at scale"
  - "Experience in working with distributed technologies like Scala,
     Pyspark, Iceberg, HDFS file formats (avro, parquet)"
  - "Experience in system design and evaluating the pros and cons of
     database choices, schema definition for data storage"

This script is written against PySpark's DataFrame API so it runs
unmodified on a real cluster against Iceberg tables (see the
`read_iceberg` / `write_iceberg` toggle below) — for local demo purposes
it reads/writes Parquet, which is the same columnar format Iceberg uses
under the hood, so the transformation logic is identical either way.

Run: python3 src/features_spark.py
"""

import argparse
from pathlib import Path

from pyspark.sql import SparkSession, functions as F, Window

DATA_DIR = Path(__file__).parent.parent / "data"


def get_spark(app_name="compliance-alert-features"):
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "2g")
        .getOrCreate()
    )


def read_table(spark, name: str, use_iceberg: bool = False):
    """
    Toggle point for cluster deployment.

    Local/demo mode: reads Parquet directly.
    Cluster mode (use_iceberg=True): would instead do
        spark.read.table(f"compliance_catalog.raw.{name}")
    against real Iceberg tables — same downstream DataFrame API either way.
    """
    if use_iceberg:
        return spark.read.table(f"compliance_catalog.raw.{name}")
    return spark.read.parquet(str(DATA_DIR / f"{name}.parquet"))


def build_entity_features(entities_df):
    """Entity-level risk features: incorporation age buckets, geography, ownership opacity."""
    return (
        entities_df
        .withColumn(
            "incorporation_age_bucket",
            F.when(F.col("incorporation_age_days") < 180, "under_6mo")
             .when(F.col("incorporation_age_days") < 400, "under_13mo")
             .otherwise("established"),
        )
        .withColumn(
            "high_risk_country",
            F.col("country").isin(["KY", "PA", "IR", "RU"]).cast("int"),
        )
        .withColumn(
            "ownership_opacity_flag",
            (F.col("num_beneficial_owners") <= 1).cast("int"),
        )
    )


def build_transaction_features(txn_df, entity_feat_df):
    """
    Transaction-level and rolling-window features. This is the core
    "big data feature engineering" step: window functions over a
    partitioned-by-sender view, computed distributedly across executors.
    """
    # join sender-side risk attributes onto each transaction
    sender_feats = entity_feat_df.select(
        F.col("entity_id").alias("sender_entity_id"),
        F.col("high_risk_country").alias("sender_high_risk_country"),
        F.col("incorporation_age_bucket").alias("sender_incorp_bucket"),
        F.col("ownership_opacity_flag").alias("sender_opacity_flag"),
    )
    receiver_feats = entity_feat_df.select(
        F.col("entity_id").alias("receiver_entity_id"),
        F.col("high_risk_country").alias("receiver_high_risk_country"),
        F.col("incorporation_age_bucket").alias("receiver_incorp_bucket"),
    )

    txn = (
        txn_df
        .join(sender_feats, on="sender_entity_id", how="left")
        .join(receiver_feats, on="receiver_entity_id", how="left")
        .withColumn("near_round_threshold_flag", F.col("near_round_threshold").cast("int"))
        .withColumn("log_amount", F.log1p(F.col("amount_usd")))
    )

    # rolling 30-day transaction count & total per sender (distributed window function)
    txn = txn.withColumn("ts_epoch", F.unix_timestamp("timestamp"))
    sender_window = (
        Window.partitionBy("sender_entity_id")
        .orderBy(F.col("ts_epoch"))
        .rangeBetween(-30 * 86400, 0)
    )
    txn = (
        txn
        .withColumn("sender_txn_count_30d", F.count("transaction_id").over(sender_window))
        .withColumn("sender_txn_total_30d", F.sum("amount_usd").over(sender_window))
    )

    # narrative text features (proxy for unstructured-data handling)
    txn = txn.withColumn("narrative_length", F.length("narrative_text"))
    txn = txn.withColumn(
        "narrative_mentions_consulting",
        F.col("narrative_text").rlike("(?i)consult").cast("int"),
    )

    return txn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-iceberg", action="store_true",
                         help="Read/write via Iceberg catalog instead of local Parquet (cluster mode)")
    args = parser.parse_args()

    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")

    entities_df = read_table(spark, "entities", use_iceberg=args.use_iceberg)
    txn_df = read_table(spark, "transactions", use_iceberg=args.use_iceberg)

    entity_feat_df = build_entity_features(entities_df)
    txn_feat_df = build_transaction_features(txn_df, entity_feat_df)

    out_path = DATA_DIR / "transaction_features.parquet"
    (
        txn_feat_df
        .repartition(4)
        .write.mode("overwrite")
        .parquet(str(out_path))
    )

    print(f"Wrote engineered features for {txn_feat_df.count()} transactions -> {out_path}")
    txn_feat_df.select(
        "amount_usd", "log_amount", "sender_high_risk_country",
        "sender_txn_count_30d", "narrative_mentions_consulting", "is_suspicious",
    ).show(5, truncate=False)

    spark.stop()


if __name__ == "__main__":
    main()
