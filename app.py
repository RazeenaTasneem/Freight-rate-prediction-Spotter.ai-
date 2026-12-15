"""Live demo: interactive freight-rate predictor.   Run:  streamlit run app.py"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from predict import default_distance, load_bundle, predict  # noqa: E402

st.set_page_config(page_title="Freight Rate Predictor", page_icon="🚚", layout="wide")


@st.cache_resource
def bundle():
    return load_bundle(ROOT / "models")


b = bundle()
cities = sorted(b["cities"].index)
daily = b["ctx"]["daily"]
EQUIP = ["Dry Van", "Flatbed", "Reefer"]

st.title("🚚 Freight Rate Predictor")
st.caption("Live demo of the LightGBM model (log rate-per-mile, L1 loss, 5-seed average) trained on Jan-Oct 2025 loads.")

tab_pred, tab_dec, tab_val = st.tabs(["Predict a load", "December 2025 forecast", "Validation results"])

with tab_pred:
    c1, c2 = st.columns([1, 1.4])
    with c1:
        pickup = st.selectbox("Pickup city", cities, index=cities.index("Lexington"))
        delivery = st.selectbox("Delivery city", cities, index=cities.index("Fort Wayne"))
        equipment = st.selectbox("Equipment", EQUIP)
        weight = st.number_input("Weight (lb)", 5000, 47500, 32000, step=500)
        date = st.date_input("Pickup date", pd.Timestamp("2025-12-10"),
                             min_value=daily.index.min().date(), max_value=daily.index.max().date())
        if pickup == delivery:
            st.error("Pickup and delivery must differ.")
            st.stop()
        dist0 = default_distance(b, pickup, delivery)
        distance = st.number_input("Distance (miles)", 70.0, 3500.0, round(dist0, 1), step=10.0,
                                   help="Pre-filled with the historical lane distance (or an estimate for new lanes).")
        with st.expander("Advanced: market signals (default = that day's market average)"):
            day = daily.loc[pd.Timestamp(date)]
            mi = st.number_input("market_index", 0.5, 1.6, float(round(day.mi_day, 3)), step=0.01)
            qs = st.number_input("quote_signal", 0.5, 4.0, float(round(day.qs_day, 3)), step=0.05)

    load = pd.DataFrame([dict(pickup=pickup, delivery=delivery, equipment=equipment, weight=weight,
                              date=pd.Timestamp(date), distance=distance, market_index=mi, quote_signal=qs)])
    rate = float(predict(b, load)[0])
    with c2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted rate", f"${rate:,.0f}")
        m2.metric("Per mile", f"${rate / distance:.2f}")
        m3.metric("Market index", f"{mi:.2f}")
        # same load across every date, to show weekly cycle and market level
        span = pd.date_range(pd.Timestamp(date) - pd.Timedelta(days=30), pd.Timestamp(date) + pd.Timedelta(days=30))
        span = span[(span >= daily.index.min()) & (span <= daily.index.max())]
        sweep = pd.concat([load.assign(date=d, market_index=float("nan"), quote_signal=float("nan")) for d in span], ignore_index=True)
        curve = pd.DataFrame({"Predicted rate ($)": predict(b, sweep)}, index=span)
        st.subheader("Same load, ±30 days")
        st.line_chart(curve, height=300)
        st.caption("Uses each day's average market_index / quote_signal, so the weekly cycle comes from the market signal.")

with tab_dec:
    dec_path = ROOT / "outputs" / "december_chart_predictions.csv"
    img = ROOT / "scorer_results" / "candidate_december.png"
    st.subheader("Lexington → Fort Wayne | 360 mi | Dry Van | 32,000 lb")
    if img.exists():
        st.image(str(img))
    if dec_path.exists():
        dd = pd.read_csv(dec_path, parse_dates=["date"]).set_index("date")
        st.line_chart(dd["predicted_rate"], height=260)
        st.dataframe(dd[["predicted_rate"]].rename(columns={"predicted_rate": "Predicted rate ($)"}), height=260)

with tab_val:
    mp = ROOT / "outputs" / "validation_metrics.json"
    if mp.exists():
        m = json.loads(mp.read_text())
        rows = []
        for f in m["folds"]:
            rows.append({"Fold": f["fold"], "Rows": f["n_val"], "Model MdAPE %": round(f["model_MdAPE_%"], 2),
                         "Model MAPE %": round(f["model_MAPE_%"], 2), "Model MAE $": round(f["model_MAE"]),
                         "Baseline MAE $": round(f["base_MAE"])})
        st.subheader("Rolling-origin time-based validation")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        u = m["unseen_city_holdout"]
        st.write(f"**Unseen-city hold-out:** MdAPE {u['MdAPE_%']:.2f}%, MAPE {u['MAPE_%']:.2f}%, MAE ${u['MAE']:.0f}")
    for name in ["holdout_diagnostics.png", "feature_importance.png"]:
        p = ROOT / "outputs" / name
        if p.exists():
            st.image(str(p))
