
"""VoltAhead — Random Forest Initial prediction integration."""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

if __package__:
    from .preprocessing import FEATURE_COLUMNS, PREDICTION_HORIZONS
else:
    from preprocessing import FEATURE_COLUMNS, PREDICTION_HORIZONS


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    PROJECT_ROOT
    / "outputs/models/random_forest/initial_model.joblib"
)
THRESHOLD = 0.50


@lru_cache(maxsize=1)
def load_prediction_model():
    """Load the original trained Random Forest pipeline once."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Random Forest model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    if list(model.feature_names_in_) != FEATURE_COLUMNS:
        raise ValueError("Model feature order does not match preprocessing.")

    if list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected model classes.")

    return model


def predict_availability(
    observations: pd.DataFrame,
    prediction_horizon: int,
) -> pd.DataFrame:
    """Predict future availability using already prepared features."""

    if prediction_horizon not in PREDICTION_HORIZONS:
        raise ValueError("Prediction horizon must be 30, 40, or 60.")

    if not isinstance(observations, pd.DataFrame):
        raise TypeError("Observations must be a pandas DataFrame.")

    required = [
        "station_id",
        "time",
        *[
            name for name in FEATURE_COLUMNS
            if name not in ("station_id", "prediction_horizon")
        ],
    ]

    missing = [col for col in required if col not in observations.columns]
    if missing:
        raise ValueError(f"Missing observation columns: {missing}")

    if observations.empty:
        return pd.DataFrame(
            columns=[
                "station_id", "time", "target_time",
                "prediction_horizon", "y_pred", "y_prob"
            ]
        )

    data = observations.copy()

    if data[required].isna().any().any():
        raise ValueError("Observations contain missing required values.")

    data["time"] = pd.to_datetime(data["time"], errors="raise")

    if data["time"].dt.tz is not None:
        raise ValueError("Timestamps must be timezone-naive.")

    if data["station_id"].duplicated().any():
        raise ValueError("Duplicate stations in historical snapshot.")

    data["prediction_horizon"] = prediction_horizon

    if (data["station_capacity"] <= 0).any():
        raise ValueError("Invalid station capacity.")

    if not np.allclose(
        data["current_idle"] + data["current_busy"],
        data["station_capacity"],
    ):
        raise ValueError("Inconsistent charger counts.")

    model = load_prediction_model()

    X = data[FEATURE_COLUMNS]
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)

    result = pd.DataFrame({
        "station_id": data["station_id"].to_numpy(),
        "time": data["time"].to_numpy(),
        "target_time": (
            data["time"] + pd.to_timedelta(prediction_horizon, unit="min")
        ).to_numpy(),
        "prediction_horizon": prediction_horizon,
        "y_pred": predictions,
        "y_prob": probabilities,
    })

    return result
