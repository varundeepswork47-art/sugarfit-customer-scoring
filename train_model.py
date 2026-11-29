"""train_model.py -- trains renewal + upsell XGBoost models per segment.

Honest validation: older renewals train, newest 25% validate (time-based split).
Then each model is refit on ALL labeled data and saved to models/<segment>_model.joblib.
Run:  python train_model.py
"""
import json
import joblib
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

import config
import features


def auc_safe(y, p):
    return float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan")


def main():
    config.MODEL_DIR.mkdir(exist_ok=True)
    raw = pd.read_csv(config.DEV_FILE)
    df = features.clean(raw)
    df["segment"] = features.assign_segment(df)
    df = df.sort_values("renewal_due_date").reset_index(drop=True)
    report = {}

    for seg in config.SEGMENTS:
        sdf = df[df["segment"] == seg].reset_index(drop=True)
        X, maps = features.build_features(sdf)
        cut = int(len(sdf) * 0.75)
        report[seg] = {"n_members": len(sdf)}

        # ---- renewal model ----
        y = sdf[config.TARGET_RENEW].astype(int)
        m = xgb.XGBClassifier(**config.XGB_PARAMS).fit(X[:cut], y[:cut])
        report[seg]["renewal_auc_holdout"] = round(auc_safe(y[cut:], m.predict_proba(X[cut:])[:, 1]), 3)
        renewal_model = xgb.XGBClassifier(**config.XGB_PARAMS).fit(X, y)

        # ---- upsell model (renewers only: you can't upgrade if you didn't renew) ----
        ren = sdf[sdf[config.TARGET_RENEW] == 1].reset_index(drop=True)
        Xu, _ = features.build_features(ren, category_maps=maps)
        yu = ren[config.TARGET_UPSELL].astype(int)
        cu = int(len(ren) * 0.75)
        mu = xgb.XGBClassifier(**config.UPSELL_XGB_PARAMS).fit(Xu[:cu], yu[:cu])
        report[seg]["upsell_auc_holdout"] = round(auc_safe(yu[cu:], mu.predict_proba(Xu[cu:])[:, 1]), 3)
        upsell_model = xgb.XGBClassifier(**config.UPSELL_XGB_PARAMS).fit(Xu, yu)

        joblib.dump({
            "renewal_model": renewal_model, "upsell_model": upsell_model,
            "feature_columns": list(X.columns), "category_maps": maps,
        }, config.MODEL_DIR / f"{seg}_model.joblib")
        print(seg, report[seg])

    (config.MODEL_DIR / "training_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
