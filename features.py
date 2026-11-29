"""features.py -- cleaning, segment routing and feature engineering (shared by training, app, backtest)."""
import numpy as np
import pandas as pd
import config


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix messy values. Missing values are KEPT as NaN (XGBoost handles them natively)."""
    df = df.copy().reset_index(drop=True)

    for c in ["signup_date", "renewal_due_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce", format="mixed", dayfirst=True)

    for c in config.NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan

    for c in config.CATEGORICAL_COLS:
        if c not in df.columns:
            df[c] = np.nan

    # impossible values -> missing
    df.loc[(df["age"] < 18) | (df["age"] > 90), "age"] = np.nan
    df.loc[(df["bmi"] < 14) | (df["bmi"] > 60), "bmi"] = np.nan

    # inconsistent city spellings
    city = df["city"].astype("string").str.strip()
    fixed = city.str.lower().map(config.CITY_FIXES)
    df["city"] = fixed.fillna(city.str.title()).astype(object)
    df["city"] = df["city"].where(df["city"].notna(), np.nan)
    return df


def assign_segment(df: pd.DataFrame) -> pd.Series:
    """Route each row by program_code prefix (T2D-6M -> diabetes_t2). Fallback uses baseline HbA1c."""
    code = df["program_code"].astype("string").str.upper().str[:3] if "program_code" in df.columns \
        else pd.Series(pd.NA, index=df.index, dtype="string")
    seg = code.map(config.PROGRAM_PREFIX_TO_SEGMENT)
    fallback = np.where(df["baseline_hba1c"] >= 6.5, "diabetes_t2", "prediabetes")
    return pd.Series(np.where(seg.isna(), fallback, seg), index=df.index)


def build_features(df: pd.DataFrame, category_maps=None):
    """Return (X, category_maps). Pass the training category_maps at scoring time."""
    X = pd.DataFrame(index=df.index)
    for c in config.NUMERIC_COLS:
        X[c] = df[c]

    with np.errstate(divide="ignore", invalid="ignore"):
        s30 = df["consults_scheduled_first30"].replace(0, np.nan)
        st = df["consults_scheduled_total"].replace(0, np.nan)
        X["att_rate_first30"] = df["consults_attended_first30"] / s30
        X["att_rate_total"] = df["consults_attended_total"] / st
    X["missed_total"] = df["consults_scheduled_total"] - df["consults_attended_total"]
    X["hba1c_improvement"] = df["baseline_hba1c"] - df["latest_hba1c"]

    if category_maps is None:
        category_maps = {c: sorted(df[c].dropna().astype(str).unique().tolist()) for c in config.CATEGORICAL_COLS}
    for c in config.CATEGORICAL_COLS:
        X[c] = pd.Categorical(df[c].astype("object").where(df[c].notna(), None).map(
            lambda v: str(v) if v is not None else None), categories=category_maps[c])

    return X[config.FEATURE_COLUMNS], category_maps
