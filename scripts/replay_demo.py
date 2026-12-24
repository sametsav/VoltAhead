"""Reproducible offline demo. Run from repository root: python -m scripts.replay_demo.

--inspect-only verifies historical inputs without a model.
Full mode calls the two teammates' functions; no substitute model or ranking.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
from numbers import Real

from src.historical_replay import (
    inspect_historical_snapshot,
    load_historical_snapshot,
    load_station_metadata,
    validate_prediction_timestamp,
)
from src.preprocessing import PREDICTION_HORIZONS

DEMO_REQUEST = {
    "user_latitude": 22.54,
    "user_longitude": 114.05,
    "radius_km": 1.0,
    "prediction_timestamp": "2023-01-16T12:00:00",
    "prediction_horizon": 30,
}


def validate_request(request: dict) -> None:
    """Demo boundary validation; UI should apply the same contract."""
    for field in DEMO_REQUEST:
        if field not in request:
            raise ValueError(f"Missing request field: {field}")
    for key in ("user_latitude", "user_longitude", "radius_km"):
        if isinstance(request[key], bool) or not isinstance(request[key], Real) or not math.isfinite(request[key]):
            raise ValueError(f"{key} must be a finite number.")
    if not -90 <= request["user_latitude"] <= 90 or not -180 <= request["user_longitude"] <= 180:
        raise ValueError("Invalid user coordinates.")
    if request["radius_km"] <= 0:
        raise ValueError("Search radius must be positive.")
    h = request["prediction_horizon"]
    if isinstance(h, bool) or not isinstance(h, int) or h not in PREDICTION_HORIZONS:
        raise ValueError("Prediction horizon must be 30, 40 or 60 minutes.")
    validate_prediction_timestamp(request["prediction_timestamp"])


def run_demo_request(request: dict, predict_availability, rank_stations) -> list[dict]:
    """Integration harness, not a replacement for a production module."""
    validate_request(request)
    observations = load_historical_snapshot(request["prediction_timestamp"])
    if observations.empty:
        return []
    predictions = predict_availability(observations, request["prediction_horizon"])
    return rank_stations(predictions, load_station_metadata(), request)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--prediction-module", default="src.prediction",
                        help="module exposing predict_availability")
    parser.add_argument("--recommendation-module", default="src.recommendation",
                        help="module exposing rank_stations")
    args = parser.parse_args()
    snap = inspect_historical_snapshot(DEMO_REQUEST["prediction_timestamp"])
    print("HISTORICAL REPLAY — archived UrbanEV, NOT live availability")
    print("Local replay time:", snap.prediction_timestamp)
    print("Current/past feature coverage:", len(snap.observations), "valid stations")
    print("Excluded:", len(snap.skipped))
    print(snap.skipped.to_string(index=False))
    if args.inspect_only:
        print("\nObserved inputs (not predicted probabilities):")
        print(snap.observations.loc[
            snap.observations.station_id.isin([1847, 1879, 1882]),
            ["station_id", "current_idle", "current_busy", "idle_lag_120"],
        ].to_string(index=False))
        return
    try:
        predict = importlib.import_module(args.prediction_module).predict_availability
        rank = importlib.import_module(args.recommendation_module).rank_stations
    except (ModuleNotFoundError, AttributeError) as exc:
        parser.exit(2, f"Integration component not ready: {exc}. "
                    "Use --inspect-only until the teammates' functions are available.\n")
    for horizon in PREDICTION_HORIZONS:
        request = {**DEMO_REQUEST, "prediction_horizon": horizon}
        print(f"\n{horizon}-minute forecast, not live availability:")
        recommendations = run_demo_request(request, predict, rank)
        print(f"{len(recommendations)} ranked stations")
        print(json.dumps(recommendations[:5], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
