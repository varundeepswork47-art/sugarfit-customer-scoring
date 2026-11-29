"""
generate_data.py  --  SYNTHETIC data for a renewal + upsell propensity demo.
All members, values and prices are fictional/illustrative. NOT real SugarFit data.

Outputs (in ./data):
  sf_dev_5000_labeled.csv              model development (renewed, upgraded labels)
  sf_recruiter_1200_unlabeled.csv      what the recruiter uploads (no outcomes)
  sf_recruiter_1200_labeled_PRIVATE.csv  same members + outcomes, for backtest only
  sf_sample_50.csv                     quick-try file (unlabeled)

Run: python generate_data.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path("data"); OUT.mkdir(exist_ok=True)
AS_OF = pd.Timestamp("2026-11-29")


def sigmoid(x): return 1 / (1 + np.exp(-x))


def calibrate(z, target):
    """Shift intercept so mean(sigmoid(z+b)) == target."""
    lo, hi = -10, 10
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(z + mid).mean() > target: hi = mid
        else: lo = mid
    return (lo + hi) / 2


CITY_VARIANTS = {
    "Delhi": ["Delhi", "Delhi", "Delhi", "New Delhi", "DELHI", "delhi "],
    "Mumbai": ["Mumbai", "Mumbai", "Mumbai", "Bombay", "mumbai"],
    "Bengaluru": ["Bengaluru", "Bengaluru", "Bangalore", "bangalore", "Bengaluru "],
    "Hyderabad": ["Hyderabad", "Hyderabad", "hyderabad", "Hyd"],
    "Chennai": ["Chennai", "Chennai", "Madras", "chennai"],
    "Pune": ["Pune", "Pune", "pune"],
    "Kolkata": ["Kolkata", "Kolkata", "Calcutta", "kolkata"],
    "Chandigarh": ["Chandigarh", "Chandigarh", "chandigarh", "Mohali"],
    "Ahmedabad": ["Ahmedabad", "Ahmedabad", "ahmedabad"],
    "Jaipur": ["Jaipur", "jaipur"],
    "Lucknow": ["Lucknow", "lucknow"],
    "Gurugram": ["Gurugram", "Gurgaon", "gurgaon"],
}
CITIES = list(CITY_VARIANTS)
CITY_P = np.array([.17, .14, .13, .09, .08, .07, .05, .05, .05, .03, .03, .11]); CITY_P /= CITY_P.sum()
CHANNELS = ["Doctor referral", "Instagram ads", "Google ads", "Corporate wellness", "Member referral", "Organic"]
CHANNEL_P = [.15, .22, .20, .12, .13, .18]
CHANNEL_EFFECT = {"Doctor referral": .35, "Instagram ads": -.30, "Google ads": -.10,
                  "Corporate wellness": .30, "Member referral": .40, "Organic": 0.0}


def calibrate_masked(z, mask, target):
    return calibrate(z[mask], target)


def build(n, kind, seed):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"member_id": [f"SYN-{kind}-{i:05d}" for i in range(1, n + 1)]})

    # ---- plan / renewal timing -------------------------------------------
    t2d = rng.random(n) < 0.60
    d["plan_months"] = rng.choice([3, 6, 12], n, p=[.25, .50, .25])
    if kind == "D":   # development: renewals spread across ~19 months
        due = pd.Timestamp("2025-04-01") + pd.to_timedelta(rng.integers(0, 580, n), unit="D")
    else:             # recruiter file: members due in next 30 days
        due = AS_OF + pd.to_timedelta(rng.integers(1, 31, n), unit="D")
    d["renewal_due_date"] = due
    d["signup_date"] = due - pd.to_timedelta(d["plan_months"] * 30, unit="D")
    d["days_to_renewal"] = (due - AS_OF).days if kind == "R" else rng.integers(3, 31, n)
    d["program_code"] = np.where(t2d, "T2D-", "PRE-") + d["plan_months"].astype(str) + "M"

    # ---- hidden motivation (NOT in file) -----------------------------------
    m = rng.normal(0, 1, n)

    # ---- demographics -----------------------------------------------------
    d["city"] = rng.choice(CITIES, n, p=CITY_P)
    d["age"] = np.where(t2d, rng.normal(52, 10, n), rng.normal(41, 9, n)).clip(21, 80).round()
    d["gender"] = rng.choice(["Male", "Female"], n, p=[.55, .45])
    d["bmi"] = np.where(t2d, rng.normal(29.5, 4.2, n), rng.normal(27.5, 3.8, n)).clip(18, 48).round(1)
    d["acquisition_channel"] = rng.choice(CHANNELS, n, p=CHANNEL_P)
    d["is_returning_customer"] = (rng.random(n) < .12).astype(int)
    d["family_member_enrolled"] = (rng.random(n) < .12).astype(int)
    d["discount_pct"] = rng.choice([0, 10, 20, 30], n, p=[.40, .30, .20, .10])
    d["payment_mode"] = rng.choice(["UPI", "Credit card", "EMI", "Net banking"], n, p=[.45, .25, .20, .10])
    monthly = np.where(t2d, 1500, 1000)  # illustrative INR
    d["plan_price_inr"] = (monthly * d["plan_months"] * (1 - d["discount_pct"] / 100)).round(-1).astype(int)

    # ---- behaviour (loosely tied to motivation, with plenty of independent noise)
    e = 0.55 * m + 0.85 * rng.normal(0, 1, n)  # engagement latent
    ch_eff = d["acquisition_channel"].map(CHANNEL_EFFECT).values

    d["days_to_first_consult"] = np.clip(rng.gamma(2.0, 2.4, n) - 0.6 * e, 0, 30).round()
    d["device_connected"] = (rng.random(n) < sigmoid(0.4 + 0.6 * e + 0.3 * ch_eff)).astype(int)

    sched30 = rng.choice([2, 3, 4], n, p=[.30, .50, .20])
    a30 = sigmoid(0.4 + 0.95 * e - 0.07 * d["days_to_first_consult"] + 0.3 * rng.normal(0, 1, n))
    d["consults_scheduled_first30"] = sched30
    d["consults_attended_first30"] = rng.binomial(sched30, a30)

    sched_tot = np.maximum(sched30, np.round(d["plan_months"] * rng.uniform(1.8, 2.6, n))).astype(int)
    a_tot = np.clip(0.75 * a30 + 0.25 * sigmoid(0.4 + 0.9 * e) + rng.normal(0, .07, n), 0.02, 1)
    attended_tot = np.maximum(d["consults_attended_first30"], rng.binomial(sched_tot, a_tot))
    attended_tot = np.minimum(attended_tot, sched_tot)
    d["consults_scheduled_total"] = sched_tot
    d["consults_attended_total"] = attended_tot
    att_rate = attended_tot / sched_tot
    att30 = d["consults_attended_first30"] / d["consults_scheduled_first30"]
    d["reschedule_count"] = rng.poisson(np.clip(0.8 + 1.0 * (1 - att_rate), 0.2, 2.5))
    d["coach_changes"] = rng.poisson(0.25 + 0.25 * (att_rate < .5), n)
    d["support_tickets"] = rng.poisson(0.35 + 0.6 * (att_rate < .5) + 0.15 * d["coach_changes"])

    d["app_logins_per_week"] = np.clip(np.exp(1.3 + 0.55 * e + rng.normal(0, .35, n)), 0, 21).round(1)
    d["meal_logs_per_week"] = np.clip(np.exp(1.1 + 0.6 * e + rng.normal(0, .45, n)), 0, 21).round(1)
    glucose = np.clip(np.exp(1.0 + 0.6 * e + rng.normal(0, .4, n)), 0, 14).round(1)
    d["last_active_days_ago"] = np.clip(rng.exponential(3.0 * np.exp(-0.75 * e)), 0, 60).round()

    # ---- clinical progress ------------------------------------------------
    base_hba1c = np.where(t2d, rng.normal(8.4, 1.2, n), rng.normal(6.0, 0.3, n)).clip(5.0, 13)
    scale = np.where(t2d, 1.0, 0.35)
    drop = scale * (0.25 + 0.9 * att_rate + 0.2 * np.tanh(e) + rng.normal(0, .25, n)) * np.minimum(1, d["plan_months"] / 6 + .3)
    d["baseline_hba1c"] = base_hba1c.round(1)
    latest_hba1c = (base_hba1c - drop).clip(4.8, 13).round(1)
    hba1c_delta = base_hba1c - latest_hba1c  # improvement (+)
    d["weight_change_kg"] = (-(0.4 + 2.2 * att_rate + 0.6 * np.tanh(e)) * np.minimum(1.2, d["plan_months"] / 5)
                             + rng.normal(0, 1.2, n)).round(1)
    d["nps_score"] = np.clip(np.round(6 + 3.0 * (att_rate - .6) + 1.0 * np.tanh(e) + rng.normal(0, 1.8, n)), 0, 10)

    # ---- TRUE renewal process (driven mainly by observable parameters) ----
    z = (3.2 * (att_rate - 0.65)
         + 2.2 * (att30 - 0.65)
         - 1.1 * (d["consults_attended_first30"] == 0)
         - 0.7 * (d["days_to_first_consult"] > 7)
         - 1.2 * (d["last_active_days_ago"] > 14)
         - 0.05 * d["last_active_days_ago"].clip(upper=14)
         + 0.30 * np.log1p(d["app_logins_per_week"]) - 0.4
         + 0.45 * d["device_connected"]
         + 0.55 * hba1c_delta * np.where(t2d, 1, 2.5)
         + 0.04 * (d["weight_change_kg"] * -1).clip(-3, 8)
         + 0.55 * d["family_member_enrolled"] + 0.70 * d["is_returning_customer"]
         - 0.35 * d["coach_changes"].clip(upper=3) - 0.28 * d["support_tickets"].clip(upper=4)
         - 0.25 * (d["discount_pct"] >= 30)
         + 0.35 * (d["plan_months"] == 12) - 0.15 * (d["plan_months"] == 3)
         + 0.25 * (d["payment_mode"] == "EMI")
         + ch_eff
         + 0.10 * (d["nps_score"] - 6)
         + 0.35 * m + np.where(t2d, 0.15, -0.20))
    z = 0.82 * z + 0.25 * rng.normal(0, 1, n)   # soften: keeps AUC realistic (~0.83-0.86)
    z = z + calibrate(np.asarray(z), 0.50)
    p_renew = sigmoid(z)
    renewed = (rng.random(n) < p_renew).astype(int)

    # ---- TRUE upsell process (only observable among renewers) -------------
    zu = (0.9 * hba1c_delta * np.where(t2d, 1, 2.0)
          + 0.35 * np.log1p(d["app_logins_per_week"])
          + 0.9 * d["family_member_enrolled"]
          + 0.45 * (d["plan_months"] == 3) + 0.20 * (d["plan_months"] == 6) - 0.9 * (d["plan_months"] == 12)
          - 0.70 * (d["discount_pct"] >= 20)
          + 0.15 * (d["nps_score"] - 6)
          + 0.8 * (att_rate - .65)
          + 0.45 * (d["payment_mode"] == "Credit card")
          + 0.30 * (d["age"] > 45) + 0.25 * t2d
          + 0.2 * m)
    zu = 1.5 * np.asarray(zu)
    zu = zu + calibrate(zu[renewed == 1], 0.25) if False else zu
    zu = zu + calibrate_masked(zu, renewed == 1, 0.25)
    upgraded = (rng.random(n) < sigmoid(zu)).astype(float)
    upgraded[renewed == 0] = np.nan   # selection: can't upgrade if you didn't renew

    # ---- wire up observed measurements with realistic gaps ----------------
    d["glucose_logs_per_week"] = np.where(d["device_connected"] == 1, glucose, np.nan)
    hba1c_missing = rng.random(n) < (0.10 + 0.30 * (1 - att_rate))     # informative: skipped lab test
    d["latest_hba1c"] = np.where(hba1c_missing, np.nan, latest_hba1c)
    nps_missing = rng.random(n) < (0.50 + 0.15 * (att_rate < .5))      # survey non-response
    d.loc[nps_missing, "nps_score"] = np.nan
    d.loc[rng.random(n) < .04, "bmi"] = np.nan
    d.loc[rng.random(n) < .03, "city"] = np.nan
    d.loc[rng.random(n) < .02, "age"] = np.nan
    d.loc[rng.random(n) < .02, "gender"] = np.nan
    d.loc[rng.random(n) < .05, "acquisition_channel"] = np.nan
    d.loc[rng.random(n) < .03, "payment_mode"] = np.nan

    # ---- light messiness ---------------------------------------------------
    d["city"] = d["city"].map(lambda c: rng.choice(CITY_VARIANTS[c]) if isinstance(c, str) else c)
    d.loc[rng.choice(n, max(2, n // 400), replace=False), "age"] = rng.choice([0, 1, 150, 999], max(2, n // 400))
    d.loc[rng.choice(n, max(2, n // 300), replace=False), "bmi"] = rng.choice([0.0, 95.0], max(2, n // 300))
    d["signup_date"] = d["signup_date"].dt.strftime("%Y-%m-%d")
    d["renewal_due_date"] = d["renewal_due_date"].dt.strftime("%Y-%m-%d")
    bad = rng.random(n) < .03   # mixed date format
    d.loc[bad, "signup_date"] = pd.to_datetime(d.loc[bad, "signup_date"]).dt.strftime("%d/%m/%Y")

    d["renewed"] = renewed
    d["upgraded"] = upgraded
    return d.sample(frac=1, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    dev = build(5000, "D", seed=42)
    dev.to_csv(OUT / "sf_dev_5000_labeled.csv", index=False)

    rec = build(1200, "R", seed=2026)
    rec.to_csv(OUT / "sf_recruiter_1200_labeled_PRIVATE.csv", index=False)
    rec.drop(columns=["renewed", "upgraded"]).to_csv(OUT / "sf_recruiter_1200_unlabeled.csv", index=False)
    rec.drop(columns=["renewed", "upgraded"]).head(50).to_csv(OUT / "sf_sample_50.csv", index=False)
    print("done")
