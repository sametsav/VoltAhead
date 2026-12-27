"""Location-aware station filtering and ranking for VoltAhead.

The module consumes the shared prediction DataFrame produced by VoltAhead's
model/evaluation pipeline and station metadata from ``data_loader``. It does
not load a model, generate predictions, or access live charging-station data.

Prediction input columns follow ``src/evaluation.py``:
    station_id, time, target_time, prediction_horizon, y_pred, y_prob

Ranking policy:
1. Match the requested historical ``time`` and prediction horizon.
2. Match predictions to station metadata by station ID.
3. Skip stations with missing/invalid coordinates or no matching prediction.
4. Keep stations within the user's Haversine radius (inclusive).
5. Sort by descending P(Available=1), then ascending distance, then station ID.

The probability is the primary ranking criterion. Distance is only a tie-breaker;
there is no weighted score or additional recommendation model.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timedelta
from numbers import Integral, Real
from typing import Any, Sequence

import pandas as pd


ALLOWED_HORIZONS = frozenset({30, 40, 60})
EARTH_RADIUS_KM = 6371.0088
_DISTANCE_EPSILON_KM = 1e-9

PREDICTION_INPUT_COLUMNS = (
    "station_id",
    "time",
    "target_time",
    "prediction_horizon",
    "y_pred",
    "y_prob",
)


def _is_missing(value: Any) -> bool:
    """Return True for scalar pandas/NumPy missing values."""
    try:
        result = pd.isna(value)
        return bool(result)
    except (TypeError, ValueError):
        return False


def _as_finite_number(value: Any, field_name: str) -> float:
    """Convert a real scalar to float, rejecting booleans and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be a finite number.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be a finite number.")
    return number


def _normalize_station_id(value: Any) -> str:
    """Normalize integer station IDs and their string forms for reliable joins."""
    if _is_missing(value) or isinstance(value, bool):
        raise ValueError("station_id must be a non-empty identifier.")

    if isinstance(value, Integral):
        return str(int(value))

    if isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number) or not number.is_integer():
            raise ValueError("Numeric station_id values must be integers.")
        return str(int(number))

    if isinstance(value, str):
        normalized = value.strip()
        if not normalized:
            raise ValueError("station_id must be a non-empty identifier.")
        if re.fullmatch(r"[+-]?\d+", normalized):
            return str(int(normalized))
        return normalized

    raise ValueError("station_id must be a string or integer identifier.")


def _parse_local_timestamp(value: Any, field_name: str) -> datetime:
    """Parse an ISO timestamp and enforce the dataset's timezone-naive convention."""
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{field_name} must be a non-empty ISO 8601 timestamp.")
        try:
            parsed = datetime.fromisoformat(value.strip())
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a valid ISO 8601 timestamp.") from exc
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise ValueError(f"{field_name} must be an ISO 8601 timestamp or datetime.")

    if parsed.tzinfo is not None and parsed.utcoffset() is not None:
        raise ValueError(
            f"{field_name} must be timezone-naive because the UrbanEV dataset "
            "uses timezone-naive local timestamps."
        )
    return parsed


def _validate_horizon(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be one of 30, 40, or 60 minutes.")
    numeric = float(value)
    if not math.isfinite(numeric) or not numeric.is_integer():
        raise ValueError(f"{field_name} must be one of 30, 40, or 60 minutes.")
    horizon = int(numeric)
    if horizon not in ALLOWED_HORIZONS:
        raise ValueError(f"{field_name} must be one of 30, 40, or 60 minutes.")
    return horizon


def _validate_binary_prediction(value: Any, field_name: str) -> int:
    """Validate the shared evaluation module's binary ``y_pred`` value."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be 0 or 1.")
    number = float(value)
    if not math.isfinite(number) or number not in (0.0, 1.0):
        raise ValueError(f"{field_name} must be 0 or 1.")
    return int(number)


def _valid_coordinate_pair(
    latitude: Any,
    longitude: Any,
) -> tuple[float, float] | None:
    """Return valid latitude/longitude values, or None for unusable metadata."""
    try:
        lat = _as_finite_number(latitude, "latitude")
        lon = _as_finite_number(longitude, "longitude")
    except ValueError:
        return None

    if not -90.0 <= lat <= 90.0 or not -180.0 <= lon <= 180.0:
        return None
    return lat, lon


def haversine_distance_km(
    latitude_1: float,
    longitude_1: float,
    latitude_2: float,
    longitude_2: float,
) -> float:
    """Calculate great-circle distance between two points in kilometres."""
    lat1 = _as_finite_number(latitude_1, "latitude_1")
    lon1 = _as_finite_number(longitude_1, "longitude_1")
    lat2 = _as_finite_number(latitude_2, "latitude_2")
    lon2 = _as_finite_number(longitude_2, "longitude_2")

    if not -90.0 <= lat1 <= 90.0 or not -90.0 <= lat2 <= 90.0:
        raise ValueError("Latitude values must be between -90 and 90 degrees.")
    if not -180.0 <= lon1 <= 180.0 or not -180.0 <= lon2 <= 180.0:
        raise ValueError("Longitude values must be between -180 and 180 degrees.")

    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1)
        * math.cos(phi2)
        * math.sin(delta_lambda / 2.0) ** 2
    )
    a = min(1.0, max(0.0, a))
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def _station_sort_key(station_id: str) -> tuple[int, int | str]:
    """Sort numeric IDs numerically, then non-numeric IDs lexicographically."""
    if re.fullmatch(r"\d+", station_id):
        return (0, int(station_id))
    return (1, station_id.casefold())


def _validate_request(
    request: dict[str, Any],
) -> tuple[float, float, float, datetime, int]:
    if not isinstance(request, dict):
        raise ValueError("request must be a dictionary.")

    required = (
        "user_latitude",
        "user_longitude",
        "radius_km",
        "prediction_timestamp",
        "prediction_horizon",
    )
    missing = [key for key in required if key not in request]
    if missing:
        raise ValueError(f"Request is missing required fields: {missing}.")

    user_latitude = _as_finite_number(request["user_latitude"], "user_latitude")
    user_longitude = _as_finite_number(request["user_longitude"], "user_longitude")
    radius_km = _as_finite_number(request["radius_km"], "radius_km")

    if not -90.0 <= user_latitude <= 90.0:
        raise ValueError("user_latitude must be between -90 and 90 degrees.")
    if not -180.0 <= user_longitude <= 180.0:
        raise ValueError("user_longitude must be between -180 and 180 degrees.")
    if radius_km <= 0.0:
        raise ValueError("radius_km must be greater than zero.")

    prediction_timestamp = _parse_local_timestamp(
        request["prediction_timestamp"], "prediction_timestamp"
    )
    prediction_horizon = _validate_horizon(
        request["prediction_horizon"], "prediction_horizon"
    )

    return (
        user_latitude,
        user_longitude,
        radius_km,
        prediction_timestamp,
        prediction_horizon,
    )


def _matching_predictions(
    predictions: pd.DataFrame,
    prediction_timestamp: datetime,
    prediction_horizon: int,
) -> dict[str, dict[str, Any]]:
    """Select and validate prediction rows using the shared evaluation schema."""
    if not isinstance(predictions, pd.DataFrame):
        raise TypeError("predictions must be a pandas DataFrame.")

    missing = [column for column in PREDICTION_INPUT_COLUMNS if column not in predictions]
    if missing:
        raise ValueError(f"Predictions are missing required columns: {missing}.")

    if predictions.empty:
        return {}

    try:
        times = pd.to_datetime(predictions["time"], errors="coerce")
    except (TypeError, ValueError) as exc:
        raise ValueError("Prediction time values must be valid timestamps.") from exc

    if times.isna().any():
        raise ValueError("Prediction time values must not be missing or invalid.")
    if getattr(times.dt, "tz", None) is not None:
        raise ValueError("Prediction time values must be timezone-naive.")

    horizons = pd.to_numeric(predictions["prediction_horizon"], errors="coerce")
    if horizons.isna().any() or not horizons.isin(ALLOWED_HORIZONS).all():
        raise ValueError("Prediction horizons must be 30, 40, or 60 minutes.")

    requested_time = pd.Timestamp(prediction_timestamp)
    mask = times.eq(requested_time) & horizons.eq(prediction_horizon)
    matching_rows = predictions.loc[mask].copy()
    if matching_rows.empty:
        return {}

    try:
        target_times = pd.to_datetime(matching_rows["target_time"], errors="coerce")
    except (TypeError, ValueError) as exc:
        raise ValueError("Matching prediction target_time values must be valid timestamps.") from exc

    if target_times.isna().any():
        raise ValueError("Matching prediction target_time values must not be missing.")
    if getattr(target_times.dt, "tz", None) is not None:
        raise ValueError("Matching prediction target_time values must be timezone-naive.")

    expected_target_time = pd.Timestamp(
        prediction_timestamp + timedelta(minutes=prediction_horizon)
    )
    if not target_times.eq(expected_target_time).all():
        raise ValueError(
            "Matching prediction target_time must equal time + prediction_horizon."
        )

    matching: dict[str, dict[str, Any]] = {}
    for row_index, row in matching_rows.iterrows():
        station_id = _normalize_station_id(row["station_id"])
        if station_id in matching:
            raise ValueError(f"Duplicate matching prediction found for station {station_id}.")

        probability = _as_finite_number(row["y_prob"], f"y_prob at row {row_index}")
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"y_prob for station {station_id} must be between 0 and 1.")

        predicted_availability = _validate_binary_prediction(
            row["y_pred"], f"y_pred for station {station_id}"
        )

        matching[station_id] = {
            "availability_probability": probability,
            "predicted_availability": predicted_availability,
        }

    return matching


def _metadata_records(station_metadata: pd.DataFrame | Sequence[dict]) -> list[dict]:
    if isinstance(station_metadata, pd.DataFrame):
        return station_metadata.to_dict(orient="records")
    if isinstance(station_metadata, (list, tuple)):
        return list(station_metadata)
    raise TypeError("station_metadata must be a pandas DataFrame or a list of dictionaries.")


def rank_stations(
    predictions: pd.DataFrame,
    station_metadata: pd.DataFrame | Sequence[dict],
    request: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return nearby stations ranked by predicted future availability.

    Parameters
    ----------
    predictions:
        A DataFrame using the shared output contract from ``src/evaluation.py``.
        Required fields are ``station_id``, ``time``, ``target_time``,
        ``prediction_horizon``, ``y_prob`` and ``y_pred``. ``y_prob`` is
        P(Available=1), and ``y_pred`` is the model's binary class prediction.
    station_metadata:
        Either ``dl.load_station_info()`` or its list-of-records equivalent.
        The metadata must include ``station_id``, ``latitude`` and ``longitude``.
    request:
        Dictionary containing ``user_latitude``, ``user_longitude``, positive
        ``radius_km``, timezone-naive ISO ``prediction_timestamp`` and one of
        the supported ``prediction_horizon`` values (30, 40 or 60).

    Returns
    -------
    list[dict]
        Records ordered by probability descending, distance ascending, and
        station ID. Each record includes rank, station ID, coordinates,
        distance, horizon, availability probability and predicted class.

    Notes
    -----
    Other timestamps and horizons are ignored. Stations with missing/invalid
    coordinates or no matching prediction are skipped. Duplicate metadata IDs,
    duplicate matching predictions, and malformed matching prediction values
    raise ``ValueError``. Stations sharing coordinates remain separate when
    their station IDs differ.
    """
    (
        user_latitude,
        user_longitude,
        radius_km,
        prediction_timestamp,
        prediction_horizon,
    ) = _validate_request(request)

    prediction_by_station = _matching_predictions(
        predictions, prediction_timestamp, prediction_horizon
    )
    metadata_records = _metadata_records(station_metadata)

    seen_station_ids: set[str] = set()
    eligible: list[dict[str, Any]] = []

    for index, station in enumerate(metadata_records):
        if not isinstance(station, dict):
            raise ValueError(f"Station metadata at index {index} must be a dictionary.")

        raw_station_id = station.get("station_id")
        if _is_missing(raw_station_id) or raw_station_id == "":
            continue
        station_id = _normalize_station_id(raw_station_id)

        if station_id in seen_station_ids:
            raise ValueError(f"Duplicate station metadata found for station {station_id}.")
        seen_station_ids.add(station_id)

        prediction = prediction_by_station.get(station_id)
        if prediction is None:
            continue

        coordinates = _valid_coordinate_pair(
            station.get("latitude"), station.get("longitude")
        )
        if coordinates is None:
            continue
        latitude, longitude = coordinates

        distance_km = haversine_distance_km(
            user_latitude,
            user_longitude,
            latitude,
            longitude,
        )
        if distance_km > radius_km + _DISTANCE_EPSILON_KM:
            continue

        eligible.append(
            {
                "station_id": station_id,
                "latitude": latitude,
                "longitude": longitude,
                "distance_km": distance_km,
                "prediction_horizon": prediction_horizon,
                "availability_probability": prediction["availability_probability"],
                "predicted_availability": prediction["predicted_availability"],
            }
        )

    eligible.sort(
        key=lambda item: (
            -item["availability_probability"],
            item["distance_km"],
            _station_sort_key(item["station_id"]),
        )
    )

    return [
        {"rank": rank, **item}
        for rank, item in enumerate(eligible, start=1)
    ]
