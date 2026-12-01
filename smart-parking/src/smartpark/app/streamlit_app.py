"""SmartPark operator dashboard.

    streamlit run src/smartpark/app/streamlit_app.py -- -c configs/default.yaml

Pick a lot and a test day, scrub through the 5-minute frames, see which spaces
are free (green) or taken (red), and the LSTM forecast for the next hour.
You can also upload your own frame from a PKLot camera.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from smartpark.app.pipeline import ParkingAnalyzer  # noqa: E402
from smartpark.data.pklot import LOTS  # noqa: E402
from smartpark.utils import load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("-c", "--config", default=None)
args, _ = ap.parse_known_args()
st.set_page_config(page_title="SmartPark", layout="wide")


@st.cache_resource
def get_analyzer(cfg_path):
    return ParkingAnalyzer(load_config(cfg_path))


an = get_analyzer(args.config)
cfg = an.cfg
raw = Path(cfg["paths"]["raw"])
st.title("SmartPark — parking occupancy & availability forecast")
st.caption(f"Classifier: {an.arch} · Forecaster: {'LSTM' if an.fc else 'not trained'} · Data: PKLot (CC BY 4.0)")

lot = st.sidebar.selectbox("Parking lot", [l for l in LOTS if l in set(an.df.lot)])
test = an.df[(an.df.lot == lot) & (an.df.split == "test")].sort_values("timestamp")
mode = st.sidebar.radio("Source", ["Test-day replay", "Upload a frame"])
spaces = [s for s in an.layout(lot)]

if mode == "Upload a frame":
    up = st.sidebar.file_uploader("Camera frame (same view as the selected lot)", type=["jpg", "jpeg", "png"])
    if up:
        res = an.analyze(Image.open(up), spaces)
        c1, c2 = st.columns([3, 1])
        c1.image(res["overlay"], width="stretch")
        c2.metric("Free spaces", res["n_free"], f"of {res['n_spaces']}")
        c2.metric("Occupancy", f"{res['occupancy_rate']:.0%}")
    st.stop()

days = sorted(test.date.unique())
if not days:
    st.warning("No test frames for this lot.")
    st.stop()
day = st.sidebar.selectbox("Test day", days)
frames = test[test.date == day].reset_index(drop=True)
i = st.slider("Frame (5-minute steps)", 0, len(frames) - 1, min(len(frames) - 1, cfg["data"]["timeseries"]["window"]))
row = frames.iloc[i]
spaces_known = [s for s in an.ann[int(row.image_id)] if s["occ"] >= 0]
res = an.analyze(Image.open(raw / row.path), spaces_known)

c1, c2 = st.columns([3, 1])
c1.image(res["overlay"], caption=f"{lot} · {row.timestamp} · {row.weather}", width="stretch")
c2.metric("Free spaces", res["n_free"], f"truth: {int(row.n_known - row.n_occupied)}")
c2.metric("Occupancy (camera)", f"{res['occupancy_rate']:.0%}", f"truth {row.occupancy_rate:.0%}", delta_color="off")

hist = frames.iloc[: i + 1][["timestamp", "weather", "occupancy_rate"]]
fc = an.forecast(hist, lot)
if fc:
    c2.subheader("Forecast")
    for k, v in fc.items():
        c2.metric(k, f"{v:.0%}", f"~{round((1 - v) * res['n_spaces'])} free", delta_color="off")
else:
    c2.info(f"Forecast needs {cfg['data']['timeseries']['window']} frames of history.")
chart = frames[["timestamp", "occupancy_rate"]].set_index("timestamp").rename(columns={"occupancy_rate": "occupancy (truth)"})
st.line_chart(chart)
