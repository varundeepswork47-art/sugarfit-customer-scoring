"""app.py -- Streamlit dashboard: upload a member list, click Run, get ranked SCORES.
Model scores (renewal_score, upsell_score) are pure model outputs with no Yes/No cutoff.
call_priority_score blends them with days-to-renewal and plan value using weights in config.py.
Run:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

import config
import scoring

st.set_page_config(page_title="Renewal & Upsell Scoring", layout="wide")
st.title("Member Renewal & Upsell Scoring")
st.caption("Demo on SYNTHETIC data. Members, values and prices are fictional/illustrative, not real SugarFit data.")


@st.cache_resource
def get_bundles():
    return scoring.load_bundles()


bundles = get_bundles()
missing = [s for s, b in bundles.items() if b is None]
if missing:
    st.error(f"Model files missing for {missing}.")
    st.markdown("Expected files: " + ", ".join(f"`{s}_model.joblib`" for s in config.SEGMENTS))
    st.code(f"Looking in: {config.MODEL_DIR.resolve()}")
    found = sorted(p.name for p in config.BASE_DIR.rglob("*") if p.is_file() and not p.name.startswith(".")
                   and "__pycache__" not in str(p))
    st.code("Files found in the app: " + ", ".join(found))
    st.stop()


def read_upload(f):
    return pd.read_csv(f) if f.name.lower().endswith(".csv") else pd.read_excel(f)


w = config.PRIORITY_WEIGHTS
with st.expander("How are the scores calculated?", expanded=False):
    st.markdown(
        "**Model scores (from XGBoost, per program segment)**\n"
        "- **renewal_score**: probability (0-1) that the member renews. Low = at risk.\n"
        "- **upsell_score**: probability (0-1) that the member upgrades *if they renew*.\n\n"
        "**call_priority_score (0-100)**: who to call first. A weighted blend of four parts:\n"
        f"- Churn risk = 1 - renewal_score (weight {w['risk']:.0%})\n"
        f"- Urgency = fewer days to renewal scores higher; 0 at {config.URGENCY_WINDOW_DAYS}+ days (weight {w['urgency']:.0%})\n"
        f"- Plan value = plan price, ranked within the file (weight {w['value']:.0%})\n"
        f"- Upsell chance = renewal_score x upsell_score (weight {w['upsell']:.0%})\n\n"
        "The weights are business judgement, not model output; change them in `config.py`. "
        "The ranking is one of the four columns added to your file (1 = call first)."
    )

uploaded = st.file_uploader("Upload member list (CSV or Excel)", type=["csv", "xlsx", "xls"])
if uploaded is None:
    for k in ("scored", "result", "sig"):
        st.session_state.pop(k, None)
    st.info("Upload a file, e.g. `sf_sample_50.csv` or `sf_recruiter_1200_unlabeled.csv`.")
    st.stop()

sig = (uploaded.name, uploaded.size)
if st.session_state.get("sig") != sig:
    st.session_state.pop("scored", None)
    st.session_state.pop("result", None)
    st.session_state["sig"] = sig

if st.button("▶ Run model", type="primary"):
    with st.spinner("Scoring members..."):
        try:
            raw = read_upload(uploaded)
            scored = scoring.score_members(raw, bundles)
            st.session_state["scored"] = scored
            st.session_state["result"] = scoring.attach_scores(raw, scored)
        except Exception as e:
            st.error(f"Could not score this file: {e}")
            st.stop()

if "scored" not in st.session_state:
    st.info("File uploaded. Click **▶ Run model** to score it.")
    st.stop()

df = st.session_state["scored"]      # full internal scoring table (used for the summary only)
result = st.session_state["result"]  # uploaded file + 4 score columns (what you see and download)
if df["days_to_renewal"].isna().all():
    st.warning("No `days_to_renewal` column found, so urgency is neutral for everyone.")

c1, c2, c3 = st.columns(3)
c1.metric("Members scored", f"{len(df):,}")
c2.metric("Avg renewal score", f"{df['renewal_score'].mean():.2f}")
c3.metric("Avg upsell score", f"{df['upsell_score'].mean():.2f}")

st.caption("Rows are in the same order as your uploaded file. Four columns are added at the end: "
           "renewal_score, upsell_score, call_priority_score, call_priority_rank (1 = call first). "
           "Click a column header to sort the view.")
st.dataframe(result, height=560)

st.download_button("Download results as CSV", result.to_csv(index=False).encode("utf-8"),
                   file_name="member_scores.csv", mime="text/csv")
