"""TEMPORARY MOCK backend for UI development (shared contract, Section 6: Efe).

Returns Section 5 recommendation dicts. Real: station ids, coordinates and Haversine distances.
NOT real: ``availability_probability`` / ``predicted_availability`` are deterministic placeholders
derived from a hash, unrelated to the Random Forest model. The UI shows a permanent MOCK banner.
Used only when VOLTAHEAD_BACKEND=mock; the default is the real pipeline.
"""
from __future__ import annotations

import hashlib
import math
from datetime import datetime

from app.contract import station_sort_key
from app.stations import load_station_metadata

LABEL = "MOCK"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _placeholder_probability(station_id: str, timestamp: str, horizon: int) -> float:
    digest = hashlib.sha256(f"{station_id}|{timestamp}|{horizon}".encode()).hexdigest()
    return round(0.50 + 0.49 * (int(digest[:8], 16) / 0xFFFFFFFF), 4)


def recommend(request: dict) -> list[dict]:
    datetime.fromisoformat(request["prediction_timestamp"])  # understandable error for a bad timestamp
    horizon = int(request["prediction_horizon"])
    rows = []
    for s in load_station_metadata():
        d = haversine_km(request["user_latitude"], request["user_longitude"], s["latitude"], s["longitude"])
        if d <= request["radius_km"]:
            p = _placeholder_probability(s["station_id"], request["prediction_timestamp"], horizon)
            rows.append((-p, d, s["station_id"], s, p))
    rows.sort(key=lambda t: (t[0], t[1], station_sort_key(t[2])))
    return [{
        "rank": i, "station_id": s["station_id"], "latitude": s["latitude"], "longitude": s["longitude"],
        "distance_km": round(d, 3), "prediction_horizon": horizon,
        "availability_probability": p, "predicted_availability": int(p >= 0.5),
    } for i, (_, d, _, s, p) in enumerate(rows, start=1)]
