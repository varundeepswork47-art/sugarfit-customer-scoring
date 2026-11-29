"""config.py -- central settings for the SugarFit renewal + upsell scoring demo (SYNTHETIC data)."""
from pathlib import Path

BASE_DIR = Path(__file__).parent


def _folder_or_root(name: str) -> Path:
    """Use <repo>/<name>/ if that folder exists, otherwise look right next to the code (flat repo)."""
    d = BASE_DIR / name
    return d if d.is_dir() else BASE_DIR


DATA_DIR = _folder_or_root("data")
MODEL_DIR = _folder_or_root("models")

DEV_FILE = DATA_DIR / "sf_dev_5000_labeled.csv"

# Segment router: program_code prefix -> segment
SEGMENTS = ["diabetes_t2", "prediabetes"]
PROGRAM_PREFIX_TO_SEGMENT = {"T2D": "diabetes_t2", "PRE": "prediabetes"}

TARGET_RENEW = "renewed"
TARGET_UPSELL = "upgraded"   # only observed among members who renewed

NUMERIC_COLS = [
    "age", "bmi", "plan_months", "plan_price_inr", "discount_pct",
    "is_returning_customer", "family_member_enrolled", "days_to_first_consult",
    "device_connected", "consults_scheduled_first30", "consults_attended_first30",
    "consults_scheduled_total", "consults_attended_total", "reschedule_count",
    "coach_changes", "support_tickets", "app_logins_per_week", "meal_logs_per_week",
    "glucose_logs_per_week", "last_active_days_ago", "baseline_hba1c",
    "latest_hba1c", "weight_change_kg", "nps_score",
]
CATEGORICAL_COLS = ["city", "gender", "acquisition_channel", "payment_mode"]
ENGINEERED_COLS = ["att_rate_first30", "att_rate_total", "missed_total", "hba1c_improvement"]

FEATURE_COLUMNS = NUMERIC_COLS + ENGINEERED_COLS + CATEGORICAL_COLS

CITY_FIXES = {
    "new delhi": "Delhi", "bombay": "Mumbai", "bangalore": "Bengaluru", "hyd": "Hyderabad",
    "madras": "Chennai", "calcutta": "Kolkata", "mohali": "Chandigarh", "gurgaon": "Gurugram",
}

XGB_PARAMS = dict(
    n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=5, reg_lambda=2.0,
    eval_metric="logloss", enable_categorical=True, random_state=42,
)
UPSELL_XGB_PARAMS = {**XGB_PARAMS, "n_estimators": 200, "max_depth": 3}

# ---------------------------------------------------------------------------
# Call priority score = weighted blend of four 0-1 components (weights sum to 1).
# These are BUSINESS-JUDGEMENT weights, not model output. Edit them here.
# ---------------------------------------------------------------------------
PRIORITY_WEIGHTS = {
    "risk": 0.45,      # 1 - renewal_score            : how likely they are to churn
    "urgency": 0.25,   # days left to renewal          : fewer days left -> higher
    "value": 0.15,     # plan_price_inr (rank in file) : bigger plans -> higher
    "upsell": 0.15,    # renewal_score x upsell_score  : chance they renew AND upgrade
}
URGENCY_WINDOW_DAYS = 30   # >=30 days left -> urgency 0 ; 0 or overdue -> urgency 1
