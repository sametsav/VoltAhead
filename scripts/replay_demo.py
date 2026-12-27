"""Reproducible offline demo. Run from repository root: python -m scripts.replay_demo.

--inspect-only verifies historical inputs without a model.
Full mode calls the two teammates' functions; no substitute model or ranking.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from datetime import datetime, timedelta
from numbers import Real
from pathlib import Path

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

# The secondary location exactly matches verified UrbanEV station 1847.
SECONDARY_REQUEST = {
    "user_latitude": 22.538613,
    "user_longitude": 114.051136,
    "radius_km": 0.5,
    "prediction_timestamp": "2023-01-18T13:10:00",
    "prediction_horizon": 30,
}
SCENARIOS = {
    "primary": DEMO_REQUEST,
    "secondary": SECONDARY_REQUEST,
    "empty-radius": {**DEMO_REQUEST, "radius_km": 0.01},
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


def inspect_request_coverage(request: dict) -> dict:
    """Only input-coverage diagnostics for demonstration; NOT the ranking module."""
    validate_request(request)
    snapshot = inspect_historical_snapshot(request["prediction_timestamp"])
    latitude, longitude = map(math.radians, [request["user_latitude"], request["user_longitude"]])
    nearby = set()
    for station in load_station_metadata():
        slat, slon = map(math.radians, [station["latitude"], station["longitude"]])
        a = (math.sin((slat - latitude) / 2) ** 2
             + math.cos(latitude) * math.cos(slat) * math.sin((slon - longitude) / 2) ** 2)
        distance = 6371.0088 * 2 * math.asin(math.sqrt(min(1.0, max(0.0, a))))
        if distance <= request["radius_km"] + 1e-9:
            nearby.add(station["station_id"])
    eligible = nearby.intersection(snapshot.observations.station_id)
    return {
        "total_valid": len(snapshot.observations),
        "nearby": len(nearby),
        "eligible": len(eligible),
        "excluded_station_ids": sorted(nearby - eligible),
        "eligible_station_ids": sorted(eligible),
    }


def run_demo_request(request: dict, predict_availability, rank_stations) -> list[dict]:
    """Integration harness, not a replacement for a production module."""
    validate_request(request)
    observations = load_historical_snapshot(request["prediction_timestamp"])
    if observations.empty:
        return []
    predictions = predict_availability(observations, request["prediction_horizon"])
    recommendations = rank_stations(predictions, load_station_metadata(), request)
    # Nehir normalizes IDs to strings; the revised team output uses integers.
    return [{**row, "station_id": int(row["station_id"])} for row in recommendations]


def verify_frozen_model_artifact():
    """Check the original artifact against the team's final config before loading."""
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "outputs/tables/final_model_config.json").read_text())
    path = root / config["model_artifact"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Verified Random Forest artifact required: {config['model_artifact']}"
        )
    with path.open("rb") as artifact:
        digest = hashlib.file_digest(artifact, "sha256").hexdigest()
    if digest != config["artifact_sha256"]:
        raise ValueError("Random Forest artifact SHA-256 does not match the final model config.")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--scenario", choices=SCENARIOS, default="primary")
    parser.add_argument("--prediction-module", default="src.prediction_integration",
                        help="module exposing predict_availability")
    parser.add_argument("--recommendation-module", default="src.recommendation",
                        help="module exposing rank_stations")
    args = parser.parse_args()
    base_request = SCENARIOS[args.scenario]
    snap = inspect_historical_snapshot(base_request["prediction_timestamp"])
    coverage = inspect_request_coverage(base_request)
    print("HISTORICAL REPLAY — archived UrbanEV, NOT live availability")
    print("Scenario:", args.scenario)
    print("Local replay time:", snap.prediction_timestamp)
    print("Search radius:", base_request["radius_km"], "km")
    print("Geographic candidates:", coverage["nearby"])
    print("Eligible nearby:", coverage["eligible"])
    print("Excluded nearby IDs:", coverage["excluded_station_ids"])
    print("Current/past feature coverage:", len(snap.observations), "valid stations")
    print("Excluded:", len(snap.skipped))
    print(snap.skipped.to_string(index=False))
    if args.inspect_only:
        for h in PREDICTION_HORIZONS:
            target = datetime.fromisoformat(snap.prediction_timestamp) + timedelta(minutes=h)
            print(f"Target time ({h} min): {target.isoformat()}")
        print("\nObserved nearby inputs (not predicted probabilities):")
        eligible = set(coverage["eligible_station_ids"])
        examples = [i for i in [1847, 1879, 1882] if i in eligible]
        examples += [i for i in sorted(eligible) if i not in examples]
        print(snap.observations.loc[
            snap.observations.station_id.isin(examples[:3]),
            ["station_id", "current_idle", "current_busy", "idle_lag_120"],
        ].to_string(index=False))
        return
    try:
        predict = importlib.import_module(args.prediction_module).predict_availability
        rank = importlib.import_module(args.recommendation_module).rank_stations
    except (ModuleNotFoundError, AttributeError) as exc:
        parser.exit(2, f"Integration component not ready: {exc}. "
                    "Use --inspect-only until the teammates' functions are available.\n")
    try:
        verify_frozen_model_artifact()
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(2, f"{exc}\nUse --inspect-only until the verified artifact is available.\n")
    for horizon in PREDICTION_HORIZONS:
        request = {**base_request, "prediction_horizon": horizon}
        print(f"\n{horizon}-minute forecast, not live availability:")
        recommendations = run_demo_request(request, predict, rank)
        print(f"{len(recommendations)} ranked stations")
        print(json.dumps(recommendations[:5], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
