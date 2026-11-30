"""Data loading for the Pima Indians Diabetes dataset.

The raw CSV has no header: 8 features followed by the 0/1 outcome.
Zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are
physiologically impossible and are treated as missing values (NaN).
Zeros in Pregnancies are legitimate and are kept.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "pima-indians-diabetes.csv"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
METRICS = RESULTS / "metrics"

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DPF", "Age",
]
TARGET = "Outcome"
ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
ZERO_IDX = [FEATURES.index(c) for c in ZERO_COLS]


def load_raw() -> pd.DataFrame:
    """Raw data exactly as distributed (impossible zeros still present)."""
    return pd.read_csv(RAW_CSV, header=None, names=FEATURES + [TARGET])


def load():
    """Return (X_nan, y, X_raw).

    X_nan : (768, 8) float array with impossible zeros replaced by NaN
    y     : (768,) int array, 1 = diabetic
    X_raw : (768, 8) float array with the zeros kept
    """
    df = load_raw()
    X_raw = df[FEATURES].to_numpy(dtype=float)
    X_nan = X_raw.copy()
    for j in ZERO_IDX:
        X_nan[X_nan[:, j] == 0, j] = np.nan
    y = df[TARGET].to_numpy(dtype=int)
    return X_nan, y, X_raw


def ensure_dirs():
    for d in (TABLES, FIGURES, METRICS):
        d.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    X, y, X_raw = load()
    print("shape", X.shape, "positives", int(y.sum()), "negatives", int((y == 0).sum()))
    print("missing per column:", dict(zip(FEATURES, np.isnan(X).sum(0).tolist())))
    print("complete rows:", int((~np.isnan(X).any(1)).sum()))
