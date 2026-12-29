"""UI side of the shared VoltAhead integration contract (Sections 2 and 5).

The UI builds a request dict (Section 2) and displays a list of recommendation dicts (Section 5).
Field names are exactly those of the shared contract; nothing is renamed or added.
Validation here only checks the contract; it does not predict, filter or rank.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Mapping

VALID_HORIZONS = (30, 40, 60)
REQUEST_FIELDS = ("user_latitude", "user_longitude", "radius_km", "prediction_timestamp", "prediction_horizon")
RECOMMENDATION_FIELDS = ("rank", "station_id", "latitude", "longitude", "distance_km",
                         "prediction_horizon", "availability_probability", "predicted_availability")


class ContractError(ValueError):
    """The request or a backend response does not follow the shared contract."""


def build_request(user_latitude: float, user_longitude: float, radius_km: float,
                  prediction_timestamp: datetime, prediction_horizon: int) -> dict[str, Any]:
    """Section 2 request dict, validated."""
    if not -90 <= user_latitude <= 90 or not -180 <= user_longitude <= 180:
        raise ContractError("Latitude must be in [-90, 90] and longitude in [-180, 180].")
    if not radius_km > 0:
        raise ContractError("The search radius must be a positive number.")
    if prediction_horizon not in VALID_HORIZONS:
        raise ContractError(f"The prediction horizon must be exactly one of {VALID_HORIZONS} minutes.")
    if not isinstance(prediction_timestamp, datetime):
        raise ContractError("prediction_timestamp must be a date and time.")
    return {
        "user_latitude": float(user_latitude),
        "user_longitude": float(user_longitude),
        "radius_km": float(radius_km),
        "prediction_timestamp": prediction_timestamp.replace(microsecond=0).isoformat(),
        "prediction_horizon": int(prediction_horizon),
    }


def target_time(request: Mapping[str, Any]) -> datetime:
    """prediction_timestamp + prediction_horizon (used only for display)."""
    return datetime.fromisoformat(request["prediction_timestamp"]) + timedelta(minutes=int(request["prediction_horizon"]))


def station_sort_key(station_id: str) -> tuple[int, int | str]:
    """Station id tie-break, identical to src/recommendation.py: numeric ids by value, then other ids by name."""
    if re.fullmatch(r"\d+", station_id):
        return (0, int(station_id))
    return (1, station_id.casefold())


@dataclass(frozen=True)
class Recommendation:
    rank: int
    station_id: str
    latitude: float
    longitude: float
    distance_km: float
    prediction_horizon: int
    availability_probability: float
    predicted_availability: int


def parse_recommendations(raw: Any, request: Mapping[str, Any]) -> list[Recommendation]:
    """Validate a Section 5 list of recommendation dicts. An empty list is valid (no eligible station)."""
    if not isinstance(raw, list):
        raise ContractError(f"The backend must return a list of recommendations, got {type(raw).__name__}.")
    out: list[Recommendation] = []
    for i, item in enumerate(raw, start=1):
        if not isinstance(item, Mapping):
            raise ContractError(f"Recommendation #{i} is not a dictionary.")
        missing = [f for f in RECOMMENDATION_FIELDS if f not in item]
        if missing:
            raise ContractError(f"Recommendation #{i} is missing fields: {', '.join(missing)}.")
        try:
            rec = Recommendation(
                rank=int(item["rank"]), station_id=str(item["station_id"]),
                latitude=float(item["latitude"]), longitude=float(item["longitude"]),
                distance_km=float(item["distance_km"]), prediction_horizon=int(item["prediction_horizon"]),
                availability_probability=float(item["availability_probability"]),
                predicted_availability=int(item["predicted_availability"]),
            )
        except (TypeError, ValueError) as exc:
            raise ContractError(f"Recommendation #{i} has an invalid value: {exc}") from exc
        if not (math.isfinite(rec.latitude) and math.isfinite(rec.longitude)):
            raise ContractError(f"Station {rec.station_id}: coordinates are missing.")
        if not 0.0 <= rec.availability_probability <= 1.0:
            raise ContractError(f"Station {rec.station_id}: availability_probability must be between 0 and 1.")
        if rec.predicted_availability not in (0, 1):
            raise ContractError(f"Station {rec.station_id}: predicted_availability must be 0 or 1.")
        if rec.distance_km < 0 or rec.distance_km > request["radius_km"] + 1e-9:
            raise ContractError(f"Station {rec.station_id}: distance_km {rec.distance_km} is outside the search radius.")
        if rec.prediction_horizon != request["prediction_horizon"]:
            raise ContractError(f"Station {rec.station_id}: prediction_horizon does not match the request.")
        out.append(rec)
    if len({r.station_id for r in out}) != len(out):
        raise ContractError("A station appears more than once in the recommendations.")
    if [r.rank for r in out] != list(range(1, len(out) + 1)):
        raise ContractError("Ranks must be 1, 2, 3, ... in list order.")
    order = [(-r.availability_probability, r.distance_km, station_sort_key(r.station_id)) for r in out]
    if order != sorted(order):
        raise ContractError("Recommendations are not ordered by the contract "
                            "(probability descending, then distance ascending, then station_id).")
    return out
