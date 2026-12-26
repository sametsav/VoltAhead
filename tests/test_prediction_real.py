"""Test VoltAhead predictions using real historical data."""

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


# 1. Load real UrbanEV observations
print("Loading historical data...")

df = load_base_data()

# 2. Select one real station
station_id = 1847

df = df.loc[
    df.index.get_level_values("station_id") == station_id
].copy()

# 3. Create input features using existing preprocessing
df = create_temporal_features(df)
df = create_station_features(df)
df = create_lag_features(df)

# 4. Find a valid observation on January 15
observations = df.reset_index()

observations = observations.loc[
    observations["time"].dt.date
    == pd.Timestamp("2023-01-15").date()
]

required = [
    col for col in FEATURE_COLUMNS
    if col != "prediction_horizon"
]

observations = observations.dropna(subset=required)

if observations.empty:
    raise ValueError(
        "No valid observations found for this station and date."
    )

# Select one real historical snapshot
snapshot = observations.iloc[[0]].copy()

print("\nSelected observation:")
print(snapshot[["station_id", "time", "current_idle", "current_busy"]])

# 5. Predict all three horizons
for horizon in [30, 40, 60]:

    result = predict_availability(
        snapshot,
        prediction_horizon=horizon,
    )

    print(f"\n{horizon}-minute prediction:")
    print(result.to_string(index=False))
