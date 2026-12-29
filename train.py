"""Unduh data UCI 501, latih Random Forest dan FNN untuk memprediksi PM2.5."""
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"
ZIP = Path("data/beijing.zip")
OUT = Path("models")
HORIZON = 1              # jam ke depan; ubah ke 6 atau 24 bila perlu
CUTOFF = "2016-03-01"    # sebelum = latih, sesudah = uji
NUM = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
       "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]


def read_zip(zf):
    """Baca semua CSV stasiun, termasuk yang berada di dalam ZIP bersarang."""
    frames = []
    for name in zf.namelist():
        if name.lower().endswith(".zip"):
            frames += read_zip(zipfile.ZipFile(io.BytesIO(zf.read(name))))
        elif "PRSA_Data_" in name and name.endswith(".csv") and "__MACOSX" not in name:
            frames.append(pd.read_csv(zf.open(name)))
    return frames


def load_data():
    if not ZIP.exists():
        ZIP.parent.mkdir(exist_ok=True)
        print("Mengunduh dataset...")
        urllib.request.urlretrieve(URL, ZIP)
    df = pd.concat(read_zip(zipfile.ZipFile(ZIP)), ignore_index=True)
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    return df.sort_values(["station", "datetime"]).reset_index(drop=True)


def build_features(df):
    # target diambil sebelum pengisian nilai kosong agar tetap data asli
    target = df.groupby("station")["PM2.5"].shift(-HORIZON)
    X = df.groupby("station")[NUM].ffill(limit=3)
    for col, period in (("hour", 24), ("month", 12)):
        X[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / period)
        X[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / period)
    dummies = pd.get_dummies(df[["wd", "station"]], dtype=float)
    return pd.concat([X, dummies], axis=1), target


def main():
    OUT.mkdir(exist_ok=True)
    df = load_data()
    X, y = build_features(df)
    target_time = df["datetime"] + pd.Timedelta(hours=HORIZON)
    ok = y.notna()
    train = ok & (target_time < CUTOFF)
    test = ok & (df["datetime"] >= CUTOFF)

    models = {
        "Random Forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=100, max_depth=18, min_samples_leaf=5,
                                  max_samples=0.4, max_features=0.5,
                                  n_jobs=-1, random_state=42)),
        "Feedforward Neural Network": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            TransformedTargetRegressor(
                regressor=MLPRegressor(hidden_layer_sizes=(128, 64, 32),
                                       batch_size=512, alpha=1e-4, max_iter=60,
                                       early_stopping=True, random_state=42,
                                       verbose=True),
                transformer=StandardScaler())),
    }

    # pembanding: PM2.5 nanti sama dengan PM2.5 sekarang
    preds = {"Baseline (nilai terakhir)": X.loc[test, "PM2.5"].fillna(y[train].median())}
    for name, model in models.items():
        print(f"Melatih {name}...")
        model.fit(X[train], y[train])
        preds[name] = np.clip(model.predict(X[test]), 0, None)

    metrics = [{"Model": n,
                "MAE": mean_absolute_error(y[test], p),
                "RMSE": mean_squared_error(y[test], p) ** 0.5,
                "R2": r2_score(y[test], p)} for n, p in preds.items()]
    print(pd.DataFrame(metrics).round(3).to_string(index=False))

    result = df.loc[test, ["station", "datetime"]].copy()
    result["datetime"] += pd.Timedelta(hours=HORIZON)
    result["Aktual"] = y[test]
    for name, p in preds.items():
        result[name] = np.asarray(p)

    joblib.dump(models, OUT / "models.joblib", compress=3)
    result.to_csv(OUT / "predictions.csv.gz", index=False)
    importance = pd.Series(models["Random Forest"][-1].feature_importances_, index=X.columns)
    importance.nlargest(12).to_csv(OUT / "importance.csv")
    info = {"horizon": HORIZON, "features": list(X.columns), "metrics": metrics,
            "median": X[train][NUM].median().to_dict()}
    (OUT / "info.json").write_text(json.dumps(info))
    print("Selesai. Jalankan: pdm run app")


if __name__ == "__main__":
    main()
