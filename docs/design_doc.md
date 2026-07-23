# Design Notes: Schema, Storage, and Architecture Tradeoffs

This note exists to make the system-design reasoning behind the project
explicit rather than implicit in the code — mirroring the JD's call for
"experience in system design and evaluating the pros and cons of database
choices, schema definition for data storage."

## Storage format: Parquet (Iceberg-compatible) vs. alternatives

**Chosen: columnar Parquet, with an Iceberg-catalog toggle for cluster
deployment.**

- Transaction and feature tables are append-heavy, read-mostly, and
  queried by a mix of full scans (model training) and selective
  predicate filters (analyst lookups by entity/date) — a columnar format
  gives better compression and scan performance than row-oriented
  storage (e.g., Avro) for this access pattern.
- Iceberg specifically (vs. raw Parquet on a filesystem) adds schema
  evolution, time travel, and partition pruning without rewriting data —
  valuable here because feature definitions in a real compliance system
  change constantly as typologies evolve, and being able to add/rename a
  column without a full table rewrite matters operationally.
- Avro remains a better fit for the raw ingestion/streaming layer
  upstream of this pipeline (e.g., Kafka topics carrying individual
  transaction events) since it's optimized for row-at-a-time
  serialization — this project assumes that layer already exists and
  starts from batched Parquet snapshots.

## Schema definition choices

- **Entity and transaction tables are kept separate** (star-schema-like,
  not fully denormalized) so entity risk attributes can be updated
  independently of historical transactions and joined in at feature-build
  time — avoids the update-anomaly problem of storing entity attributes
  redundantly on every transaction row.
- **The synthetic ground-truth label (`is_suspicious`) is kept out of the
  feature-engineering step's *input* schema** and only attached at the
  end — this mirrors a real constraint: label leakage from
  downstream investigation outcomes back into upstream features is a
  common and dangerous bug in compliance ML pipelines.
- **Rolling-window features are computed via Spark window functions
  rather than a separate feature store round-trip** for this demo's
  scale; at real production scale (the JD's "big data" implies far more
  than 40K rows) this would move to a proper feature store (e.g.
  Feast) so training/serving skew is controlled and the same
  rolling-window logic isn't reimplemented in a low-latency serving path.

## Why classical ML + LLM-for-explanation, not an LLM-based classifier

An LLM could in principle be asked to classify transactions directly
from a text description. This project deliberately does not do that,
for reasons directly relevant to a compliance context:

1. **Auditability.** A regulator or internal auditor can ask "why was
   this flagged?" and get a deterministic, feature-level answer (SHAP
   values against a fixed model) rather than a non-deterministic
   generation from an LLM.
2. **Precision/recall control.** The JD explicitly frames the hiring need
   as "improve the precision/recall of the Compliance models portfolio"
   — that's a classical-ML tuning problem (threshold selection, feature
   engineering, class-imbalance handling), not a prompt-engineering
   problem.
3. **Cost and latency at scale.** Scoring every transaction with an LLM
   call is far more expensive and slower than a tree-based model scoring
   the same volume; using the LLM only for the (much smaller) set of
   already-flagged cases that need a human-readable summary is a more
   defensible cost/latency tradeoff at "large scale" data volumes.

This is the same design stance taken in the author's separate
[cloud-capacity LangGraph project](https://github.com/ShaileshPatil/cloud-gaming-capacity-ai):
classical, auditable models own the decision; the LLM's role is strictly
communication/translation.
