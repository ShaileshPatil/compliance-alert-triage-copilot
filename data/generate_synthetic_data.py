"""
Synthetic data generator for the Compliance Alert Triage & Explanation Copilot.

IMPORTANT: All data here is fully synthetic and randomly generated. No real
customer, account, or transaction data is used or referenced anywhere in this
project. Entity names, account numbers, and narratives are fabricated for
demonstration purposes only.

Generates two datasets:
  1. transactions.parquet   - synthetic wire/transaction-level records
  2. entities.parquet       - synthetic entity/customer profile records

These feed the feature engineering and modeling pipeline.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta

RNG = np.random.default_rng(seed=42)
OUT_DIR = Path(__file__).parent

N_ENTITIES = 2000
N_TRANSACTIONS = 40000

COUNTRIES = ["US", "UK", "DE", "SG", "AE", "KY", "PA", "LU", "CH", "CN", "RU", "IR"]
HIGH_RISK_COUNTRIES = {"KY", "PA", "IR", "RU"}  # synthetic risk labeling only
INDUSTRIES = ["retail", "tech", "shell_registered_agent", "consulting",
              "real_estate", "import_export", "manufacturing", "finance"]

NARRATIVE_TEMPLATES = [
    "Payment for {industry} services rendered Q{q} {year}.",
    "Invoice settlement - {industry} contract #{inv}.",
    "Transfer per client instruction, ref {ref}.",
    "Reimbursement of expenses - {industry} project.",
    "Loan repayment installment {inv}.",
    "Consulting retainer - {industry} advisory.",
]


def make_entities(n=N_ENTITIES):
    entity_ids = [f"ENT{100000+i}" for i in range(n)]
    industries = RNG.choice(INDUSTRIES, size=n, p=[.22, .16, .05, .14, .12, .11, .12, .08])
    countries = RNG.choice(COUNTRIES, size=n)
    incorporation_age_days = RNG.integers(30, 365 * 20, size=n)
    # a small synthetic subset is deliberately shell-like: new, high-risk-country, registered_agent industry
    shell_like = (
        (industries == "shell_registered_agent")
        & (incorporation_age_days < 400)
        & (np.isin(countries, list(HIGH_RISK_COUNTRIES)))
    )
    df = pd.DataFrame({
        "entity_id": entity_ids,
        "industry": industries,
        "country": countries,
        "incorporation_age_days": incorporation_age_days,
        "num_beneficial_owners": RNG.integers(1, 6, size=n),
        "is_pep_adjacent": RNG.random(n) < 0.03,
        "synthetic_shell_like_flag": shell_like,  # ground-truth for eval only, not a model input
    })
    return df


def make_transactions(entities: pd.DataFrame, n=N_TRANSACTIONS):
    ids = entities["entity_id"].values
    n_entities = len(ids)

    sender_idx = RNG.integers(0, n_entities, size=n)
    receiver_idx = RNG.integers(0, n_entities, size=n)

    base_date = datetime(2025, 1, 1)
    dates = [base_date + timedelta(days=int(d), seconds=int(s))
             for d, s in zip(RNG.integers(0, 545, size=n), RNG.integers(0, 86400, size=n))]

    # amount distribution: mostly modest, long tail of large transfers
    amounts = np.round(RNG.lognormal(mean=8.5, sigma=1.3, size=n), 2)

    shell_like_sender = entities.set_index("entity_id").loc[ids[sender_idx], "synthetic_shell_like_flag"].values
    shell_like_receiver = entities.set_index("entity_id").loc[ids[receiver_idx], "synthetic_shell_like_flag"].values

    # inject a synthetic "structuring-like" pattern: amounts just under a round threshold
    structuring_mask = RNG.random(n) < 0.04
    amounts[structuring_mask] = RNG.uniform(9000, 9999, size=structuring_mask.sum())

    narratives = []
    for i in range(n):
        tmpl = RNG.choice(NARRATIVE_TEMPLATES)
        narratives.append(tmpl.format(
            industry=RNG.choice(INDUSTRIES),
            q=RNG.integers(1, 5),
            year=RNG.choice([2025, 2026]),
            inv=RNG.integers(1000, 9999),
            ref=f"{RNG.integers(100000,999999)}",
        ))

    df = pd.DataFrame({
        "transaction_id": [f"TXN{500000+i}" for i in range(n)],
        "timestamp": dates,
        "sender_entity_id": ids[sender_idx],
        "receiver_entity_id": ids[receiver_idx],
        "amount_usd": amounts,
        "narrative_text": narratives,
        "sender_shell_like": shell_like_sender,
        "receiver_shell_like": shell_like_receiver,
        "near_round_threshold": structuring_mask,
    })

    # synthetic ground-truth label for a "suspicious alert" combining several weak signals
    # (used only to train/evaluate the demo model — not a real typology definition)
    risk_score = (
        0.5 * df["sender_shell_like"].astype(int)
        + 0.5 * df["receiver_shell_like"].astype(int)
        + 0.4 * df["near_round_threshold"].astype(int)
        + 0.2 * (df["amount_usd"] > 500_000).astype(int)
    )
    df["is_suspicious"] = (risk_score + RNG.normal(0, 0.15, size=n)) > 0.55

    return df


def main():
    entities = make_entities()
    transactions = make_transactions(entities)

    entities.to_parquet(OUT_DIR / "entities.parquet", index=False)
    transactions.to_parquet(OUT_DIR / "transactions.parquet", index=False)

    print(f"Wrote {len(entities)} synthetic entities -> entities.parquet")
    print(f"Wrote {len(transactions)} synthetic transactions -> transactions.parquet")
    print(f"Base rate of synthetic 'is_suspicious' label: {transactions['is_suspicious'].mean():.3%}")


if __name__ == "__main__":
    main()
