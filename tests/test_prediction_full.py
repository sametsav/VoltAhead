"""Test Random Forest predictions for a fully occupied station."""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocessing import (
    load_base_data,
    create_temporal_features,
    create_station_features,
    create_lag_features,
    FEATURE_COLUMNS,
)
from prediction_integration import predict_availability


print("Loading historical data...")
df = load_base_data()

# Prepare features using the existing pipeline
df = create_temporal_features(df)
df = create_station_features(df)
df = create_lag_features(df)

observations = df.reset_index()

# Find a real observation where all chargers are occupied
required = [
    col for col in FEATURE_COLUMNS
    if col != "prediction_horizon"
]

full_stations = observations.loc[
    (observations["current_idle"] == 0)
    & (observations["time"] >= "2023-01-14")
    & (observations["time"] < "2023-01-22")
].dropna(subset=required)

if full_stations.empty:
    raise ValueError("No valid fully occupied observations found.")

snapshot = full_stations.iloc[[0]].copy()

print("\nSelected fully occupied station:")
print(snapshot[
    ["station_id", "time", "current_idle", "current_busy"]
].to_string(index=False))

for horizon in [30, 40, 60]:
    result = predict_availability(snapshot, prediction_horizon=horizon)

    print(f"\n{horizon}-minute prediction:")
    print(result.to_string(index=False))
