"""backtest.py -- score the PRIVATE labeled recruiter file and compare to actual outcomes.
Run:  python backtest.py        (needs data/sf_recruiter_1200_labeled_PRIVATE.csv)
"""
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
import scoring

PRIVATE = config.DATA_DIR / "sf_recruiter_1200_labeled_PRIVATE.csv"

raw = pd.read_csv(PRIVATE)
scored = scoring.score_members(raw.drop(columns=["renewed", "upgraded"]), scoring.load_bundles())
scored["renewed"] = raw["renewed"].values
scored["upgraded"] = raw["upgraded"].values

print(f"Renewal AUC : {roc_auc_score(scored['renewed'], scored['renewal_score']):.3f}")
ren = scored[scored["renewed"] == 1]
print(f"Upsell AUC  : {roc_auc_score(ren['upgraded'], ren['upsell_score']):.3f}  (renewers only)")

scored["score_decile"] = pd.qcut(scored["renewal_score"].rank(method="first"), 10, labels=range(1, 11))
tbl = scored.groupby("score_decile", observed=True).agg(
    members=("renewed", "size"), avg_score=("renewal_score", "mean"), actual_renewal_rate=("renewed", "mean"),
).round(3)
print("\nDecile 1 = lowest renewal scores, 10 = highest\n", tbl)
tbl.to_csv("backtest_deciles.csv")
