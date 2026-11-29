"""scoring.py -- one function that turns a raw member file into scores. No cutoffs, no Yes/No."""
import joblib
import numpy as np
import pandas as pd

import config
import features


def load_bundles():
    bundles = {}
    for seg in config.SEGMENTS:
        p = config.MODEL_DIR / f"{seg}_model.joblib"
        bundles[seg] = joblib.load(p) if p.exists() else None
    return bundles


def score_members(raw_df: pd.DataFrame, bundles: dict) -> pd.DataFrame:
    """Adds: segment, renewal_score, upsell_score, renewal_percentile,
    the four priority components, call_priority_score (0-100) and call_priority_rank. Scores are probabilities (0-1); rank/filter them however you like."""
    df = features.clean(raw_df)
    df["segment"] = features.assign_segment(df)
    parts = []
    for seg in config.SEGMENTS:
        sub = df[df["segment"] == seg].copy()
        b = bundles.get(seg)
        if sub.empty or b is None:
            continue
        X, _ = features.build_features(sub, category_maps=b["category_maps"])
        X = X[b["feature_columns"]]
        sub["renewal_score"] = b["renewal_model"].predict_proba(X)[:, 1]
        # upsell_score = P(upgrade | member renews)
        sub["upsell_score"] = b["upsell_model"].predict_proba(X)[:, 1]
        parts.append(sub)
    out = pd.concat(parts).sort_index()
    price = out["plan_price_inr"]
    out["renewal_percentile"] = (out["renewal_score"].rank(pct=True) * 100).round(1)

    # ---- call priority: risk + urgency + value + upsell (weights in config.PRIORITY_WEIGHTS) ----
    w = config.PRIORITY_WEIGHTS
    days = pd.to_numeric(out["days_to_renewal"], errors="coerce") if "days_to_renewal" in out.columns \
        else pd.Series(np.nan, index=out.index)
    out["days_to_renewal"] = days
    out["risk_component"] = 1 - out["renewal_score"]
    out["urgency_component"] = (1 - days / config.URGENCY_WINDOW_DAYS).clip(0, 1).fillna(0.5)  # unknown -> neutral
    out["value_component"] = price.rank(pct=True).fillna(0.5)
    out["upsell_component"] = out["renewal_score"] * out["upsell_score"]
    out["call_priority_score"] = 100 * (
        w["risk"] * out["risk_component"] + w["urgency"] * out["urgency_component"]
        + w["value"] * out["value_component"] + w["upsell"] * out["upsell_component"]
    )
    out["call_priority_rank"] = out["call_priority_score"].rank(ascending=False, method="first").astype(int)

    for c in ["renewal_score", "upsell_score", "risk_component", "urgency_component",
              "value_component", "upsell_component"]:
        out[c] = out[c].round(4)
    out["call_priority_score"] = out["call_priority_score"].round(1)
    return out


OUTPUT_SCORE_COLUMNS = ["renewal_score", "upsell_score", "call_priority_score", "call_priority_rank"]


def attach_scores(raw_df: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """Uploaded file exactly as given (same rows, same order, same columns) + 4 score columns."""
    result = raw_df.copy().reset_index(drop=True)
    for c in OUTPUT_SCORE_COLUMNS:
        result[c] = scored[c].reindex(result.index).values
    return result
