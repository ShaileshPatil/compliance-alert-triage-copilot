"""
Explanation & investigation-briefing layer for the Compliance Alert Triage
& Explanation Copilot.

This module is the LLM/prompt-engineering piece of the pipeline: it
takes a flagged transaction, explains it with SHAP, grounds that
explanation in retrieved policy context via RAG, and only then has an
LLM turn all of that into a short, readable investigation briefing.

Design philosophy (same principle used in the author's cloud-capacity
LangGraph project): the classical, auditable XGBoost model makes the
suspicious/not-suspicious determination. SHAP explains *why* the model
flagged a case in terms of the actual features. The RAG layer retrieves
the most relevant internal (synthetic) policy. The LLM's only job is to
turn that structured evidence into a clear, human-readable investigation
briefing for an analyst — it never sees raw case data without the
feature/SHAP/policy context, and it never makes or overrides the
detection decision.

Two LLM backends are supported:
  - "template": a deterministic, no-API-key fallback that composes the
    briefing from a prompt template + the structured inputs (used by
    default so this repo runs fully offline).
  - "api": drops in a real LLM call (OpenAI/Anthropic/etc.) using the
    exact same prompt — swap ANTHROPIC_API_KEY / OPENAI_API_KEY env var
    and flip --backend api to use it.
"""

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from rag_retriever import PolicyRetriever, build_query_from_case

DATA_DIR = Path(__file__).parent.parent / "data"

PROMPT_TEMPLATE = """You are a compliance analyst assistant. You do NOT make the
escalation decision — a classical ML model has already flagged this case as
suspicious. Your job is only to summarize WHY, in plain English, using the
model's feature attributions and the retrieved internal policy context below.
Be concise, factual, and cite the policy IDs you relied on. Do not speculate
beyond the evidence provided.

CASE FEATURES:
{features}

TOP CONTRIBUTING FACTORS (SHAP values, higher = pushed toward "suspicious"):
{shap_summary}

RETRIEVED POLICY CONTEXT:
{policy_context}

Write a 3-5 sentence investigation briefing an analyst could paste into a
case file, ending with a cited policy reference.
"""


def template_llm_call(prompt: str, features: dict, shap_top: list, policies: list) -> str:
    """
    Deterministic stand-in for an LLM call so this repo runs with zero
    external dependencies/API keys. Structured exactly the way a real
    LLM response to `prompt` would be composed, just template-driven.
    """
    factor_phrases = []
    for feat_name, shap_val in shap_top:
        label = feat_name.replace("_", " ")
        factor_phrases.append(f"{label} (impact {shap_val:+.3f})")

    policy_ids = ", ".join(p.doc_id for p, _ in policies)
    top_policy = policies[0][0] if policies else None
    policy_line = ""
    if top_policy and "Illustrative Recommended Action" in top_policy.text:
        # grab the full paragraph following the "## Illustrative Recommended Action" heading
        after = top_policy.text.split("Illustrative Recommended Action", 1)[-1]
        # take every non-empty line up to the next blank-line gap (i.e. the full paragraph)
        paragraph_lines = []
        for ln in after.splitlines():
            if ln.strip():
                paragraph_lines.append(ln.strip())
            elif paragraph_lines:
                break
        policy_line = " ".join(paragraph_lines)

    briefing = (
        f"This transaction (amount ${features.get('amount_usd', 0):,.2f}) was flagged as "
        f"suspicious primarily due to {factor_phrases[0]} and {factor_phrases[1] if len(factor_phrases) > 1 else 'related signals'}. "
        f"These attributes are consistent with the risk patterns described in {policy_ids}. "
        f"Recommended next step per policy: {policy_line or 'escalate for analyst review and request supporting documentation.'} "
        f"This summary was generated from model feature attributions and retrieved policy text only; "
        f"the underlying detection decision was made by the classical XGBoost model, not this summarization step."
    )
    return briefing


def api_llm_call(prompt: str, **kwargs) -> str:
    """
    Placeholder for a real LLM API call. Left unimplemented intentionally —
    wire up your provider of choice here (Anthropic, OpenAI, etc.) using the
    `prompt` string built above. Kept separate from template_llm_call so the
    prompt-engineering surface is identical regardless of backend.
    """
    raise NotImplementedError(
        "Wire up a real LLM API call here (e.g. Anthropic/OpenAI SDK). "
        "The `prompt` variable already contains the fully composed prompt."
    )


def explain_case(case_row: pd.Series, model, feature_cols, explainer, retriever, backend="template"):
    X_case = case_row[feature_cols].astype(float).values.reshape(1, -1)
    shap_values = explainer.shap_values(X_case)
    shap_row = shap_values[0] if isinstance(shap_values, np.ndarray) else shap_values.values[0]

    top_idx = np.argsort(-np.abs(shap_row))[:5]
    shap_top = [(feature_cols[i], float(shap_row[i])) for i in top_idx]

    query = build_query_from_case(case_row.to_dict())
    policies = retriever.retrieve(query, top_k=2)

    prompt = PROMPT_TEMPLATE.format(
        features=json.dumps({c: case_row[c] for c in feature_cols}, default=str, indent=2),
        shap_summary="\n".join(f"  - {f}: {v:+.4f}" for f, v in shap_top),
        policy_context="\n\n".join(f"[{p.doc_id}]\n{p.text}" for p, _ in policies),
    )

    if backend == "api":
        briefing = api_llm_call(prompt)
    else:
        briefing = template_llm_call(prompt, case_row.to_dict(), shap_top, policies)

    return {
        "transaction_id": case_row.get("transaction_id", "N/A"),
        "shap_top_factors": shap_top,
        "retrieved_policies": [p.doc_id for p, _ in policies],
        "prompt": prompt,
        "briefing": briefing,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["template", "api"], default="template")
    parser.add_argument("--n-cases", type=int, default=3)
    args = parser.parse_args()

    model = joblib.load(DATA_DIR / "xgb_model.joblib")
    with open(DATA_DIR / "feature_cols.json") as f:
        feature_cols = json.load(f)

    holdout = pd.read_parquet(DATA_DIR / "test_holdout.parquet")
    proba = model.predict_proba(holdout[feature_cols].fillna(0).astype(float))[:, 1]
    holdout = holdout.assign(model_score=proba)

    flagged = holdout.sort_values("model_score", ascending=False).head(args.n_cases)

    explainer = shap.TreeExplainer(model)
    retriever = PolicyRetriever()

    results = []
    for _, row in flagged.iterrows():
        result = explain_case(row, model, feature_cols, explainer, retriever, backend=args.backend)
        results.append(result)
        print("=" * 80)
        print(f"Transaction: {result['transaction_id']}  (model score: {row['model_score']:.3f})")
        print(f"Top SHAP factors: {result['shap_top_factors']}")
        print(f"Retrieved policies: {result['retrieved_policies']}")
        print(f"\nBRIEFING:\n{result['briefing']}\n")

    out_path = Path(__file__).parent.parent / "docs" / "sample_briefings.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved {len(results)} sample briefings -> {out_path}")


if __name__ == "__main__":
    main()
