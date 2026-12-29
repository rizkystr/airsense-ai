import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from train import load_data

OUT = Path("models")
st.set_page_config(page_title="AirSense AI", page_icon="🌫️", layout="wide")


@st.cache_data
def data():
    return load_data()


@st.cache_resource
def artifacts():
    info = json.loads((OUT / "info.json").read_text())
    pred = pd.read_csv(OUT / "predictions.csv.gz", parse_dates=["datetime"])
    imp = pd.read_csv(OUT / "importance.csv", index_col=0)
    return joblib.load(OUT / "models.joblib"), info, pred, imp


def category(v):
    # batas PM2.5 standar Tiongkok (HJ 633, rata-rata 24 jam), dipakai sebagai indikasi
    for limit, label, color in [(35, "Baik", "green"), (75, "Sedang", "blue"),
                                (115, "Tercemar ringan", "orange"),
                                (150, "Tercemar sedang", "orange"),
                                (250, "Tercemar berat", "red")]:
        if v <= limit:
            return label, color
    return "Berbahaya", "violet"


st.title("AirSense AI")
st.write("Prediksi PM2.5 di 12 stasiun Beijing dengan Feedforward Neural Network dan Random Forest.")

if not (OUT / "info.json").exists():
    st.warning("Model belum ada. Jalankan `pdm run train`, lalu muat ulang halaman.")
    st.stop()

models, info, pred, imp = artifacts()
df = data()
h = info["horizon"]
stations = sorted(df["station"].unique())
tab_data, tab_eval, tab_pred = st.tabs(["Data", "Evaluasi model", "Prediksi"])

with tab_data:
    s = st.selectbox("Stasiun", stations)
    d = df[df["station"] == s].set_index("datetime")
    a, b, c = st.columns(3)
    a.metric("Jumlah baris", f"{len(d):,}")
    b.metric("Rata-rata PM2.5 (µg/m³)", f"{d['PM2.5'].mean():.1f}")
    c.metric("PM2.5 kosong", f"{d['PM2.5'].isna().mean():.1%}")
    st.subheader("Rata-rata harian PM2.5")
    st.line_chart(d["PM2.5"].resample("D").mean())
    st.subheader("Pola per jam")
    st.bar_chart(d.groupby("hour")["PM2.5"].mean())
    st.dataframe(d.head(100))

with tab_eval:
    st.caption(f"Target: PM2.5 {h} jam ke depan. Data uji: Maret 2016 sampai Februari 2017.")
    st.dataframe(pd.DataFrame(info["metrics"]).set_index("Model").style.format("{:.3f}"),
                 use_container_width=True)
    s = st.selectbox("Stasiun", stations, key="eval_station")
    p = pred[pred["station"] == s].set_index("datetime").drop(columns="station")
    days = st.slider("Jumlah hari terakhir yang ditampilkan", 3, 60, 14)
    st.line_chart(p[p.index >= p.index.max() - pd.Timedelta(days=days)])
    st.subheader("Fitur terpenting (Random Forest)")
    st.bar_chart(imp, horizontal=True)

with tab_pred:
    med = info["median"]
    with st.form("input"):
        cols = st.columns(4)
        values = {name: cols[i % 4].number_input(
            name, value=float(med[name]),
            min_value=None if name in ("TEMP", "DEWP") else 0.0)
            for i, name in enumerate(med)}
        a, b, c, e = st.columns(4)
        station = a.selectbox("Stasiun", stations)
        wd = b.selectbox("Arah angin", [f[3:] for f in info["features"] if f.startswith("wd_")])
        hour = c.slider("Jam pengukuran", 0, 23, 12)
        month = e.slider("Bulan", 1, 12, 1)
        go = st.form_submit_button("Prediksi PM2.5")
    if go:
        row = dict.fromkeys(info["features"], 0.0)
        row.update(values)
        row.update({"hour_sin": np.sin(2 * np.pi * hour / 24),
                    "hour_cos": np.cos(2 * np.pi * hour / 24),
                    "month_sin": np.sin(2 * np.pi * month / 12),
                    "month_cos": np.cos(2 * np.pi * month / 12),
                    f"wd_{wd}": 1.0, f"station_{station}": 1.0})
        X = pd.DataFrame([row])[info["features"]]
        for col, (name, model) in zip(st.columns(2), models.items()):
            v = max(0.0, float(model.predict(X)[0]))
            label, color = category(v)
            col.metric(f"{name}, {h} jam ke depan", f"{v:.1f} µg/m³")
            col.markdown(f":{color}[**{label}**]")
