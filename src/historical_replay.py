"""Point-in-time offline UrbanEV snapshots for the shared integration contract.

The replay component supplies model inputs, not forecasts or recommendations.
It never constructs target labels or reads future occupancy for inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

import numpy as np
import pandas as pd

from . import data_loader as dl
from .preprocessing import FEATURE_COLUMNS, LAG_INTERVALS

# Horizon is supplied independently to Zümra's predict_availability().
SNAPSHOT_FEATURE_COLUMNS = [c for c in FEATURE_COLUMNS if c != "prediction_horizon"]
SNAPSHOT_COLUMNS = ["time", "prediction_timestamp", *SNAPSHOT_FEATURE_COLUMNS]
SKIP_COLUMNS = ["station_id", "reason"]
ISO_LOCAL = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def validate_prediction_timestamp(prediction_timestamp: str) -> pd.Timestamp:
    """Validate an ISO 8601, timezone-naive Shenzhen local 5-minute timestamp."""
    if not isinstance(prediction_timestamp, str) or not ISO_LOCAL.fullmatch(prediction_timestamp):
        raise ValueError("Use a local ISO timestamp such as 2023-01-16T12:00:00.")
    try:
        t = pd.Timestamp(prediction_timestamp)
    except (ValueError, OverflowError) as exc:
        raise ValueError("Invalid historical timestamp.") from exc
    if pd.isna(t) or t.tzinfo is not None:
        raise ValueError("Choose a timezone-naive Shenzhen local timestamp.")
    if t != t.floor(dl.FREQ):
        raise ValueError("Prediction time must align with the 5-minute grid.")
    if not dl.START <= t <= dl.END:
        raise ValueError("Prediction time is outside the archived UrbanEV period.")
    return t


@dataclass
class Snapshot:
    """Historical model inputs and transparent exclusion diagnostics."""

    observations: pd.DataFrame
    skipped: pd.DataFrame
    prediction_timestamp: str


class HistoricalReplay:
    """Load data once, then retrieve independent, exact-timestamp snapshots."""

    def __init__(self, observations=None, station_info=None):
        raw = (
            dl.load_data(columns=["idle", "busy"], reindex=False)
            if observations is None else observations
        )
        info = dl.load_station_info() if station_info is None else station_info
        if not {"station_id", "charge_count", "latitude", "longitude"}.issubset(info.columns):
            raise ValueError("Station metadata schema is incomplete.")
        if info["station_id"].isna().any() or info["station_id"].duplicated().any():
            raise ValueError("Station metadata must have unique nonmissing IDs.")
        if raw.index.names != ["station_id", "time"]:
            raise ValueError("Observations need a (station_id, time) MultiIndex.")
        if raw.index.has_duplicates:
            raise ValueError("Duplicate station-time observations.")
        self._observations = raw[["idle", "busy"]]
        self._info = info.set_index("station_id").copy()
        self._info = self._info.reindex(
            self._info.index.union(raw.index.get_level_values("station_id").unique())
        )
        self._info.index.name = "station_id"
        for col in ["latitude", "longitude", "charge_count"]:
            self._info[col] = pd.to_numeric(self._info[col], errors="coerce")
        self._info = self._info.sort_index()

    def snapshot(self, prediction_timestamp: str) -> Snapshot:
        """Build one valid row per station using only exact t and t-lag values.

        The output uses numeric station_id for the fitted Random Forest encoder.
        Shared request/response dictionaries also use native int IDs, e.g. 1847.
        Missing observations/lag features/capacity are not imputed.
        Missing coordinates do not invalidate model inputs, but those stations
        are excluded from station_metadata() so ranking cannot include them.
        """
        t = validate_prediction_timestamp(prediction_timestamp)
        station_ids = self._info.index
        times = [t] + [t - pd.Timedelta(minutes=lag) for lag in LAG_INTERVALS]
        keys = pd.MultiIndex.from_product([station_ids, times], names=["station_id", "time"])
        # Every lookup key is <= t. In particular, absent future observations
        # cannot affect the station set, features or any downstream prediction.
        history = self._observations.reindex(keys)
        records, skipped = [], []
        for station_id, meta in self._info.iterrows():
            capacity = meta["charge_count"]
            reason = None
            if not np.isfinite(capacity) or capacity <= 0 or capacity != int(capacity):
                reason = "missing_or_invalid_capacity"
            else:
                station_history = history.loc[station_id]
                current = station_history.iloc[0]
                idle, busy = current["idle"], current["busy"]
                lags = station_history["idle"].iloc[1:].to_numpy()
                if not np.isfinite([idle, busy]).all():
                    reason = "missing_current_observation"
                elif idle < 0 or busy < 0 or not np.isclose(idle + busy, capacity):
                    reason = "invalid_current_observation"
                elif not np.isfinite(lags).all():
                    missing = [
                        str(lag) for lag, value in zip(LAG_INTERVALS, lags)
                        if not np.isfinite(value)
                    ]
                    reason = "missing_lag_features:" + ",".join(missing)
                elif (lags < 0).any() or (lags > capacity).any():
                    reason = "invalid_lag_features"
                else:
                    record = {
                        "time": t,
                        "prediction_timestamp": t.isoformat(),
                        "station_id": int(station_id),
                        "hour": t.hour,
                        "day_of_week": t.dayofweek,
                        "is_weekend": int(t.dayofweek >= 5),
                        "current_idle": float(idle),
                        "current_busy": float(busy),
                        "station_capacity": int(capacity),
                        "occupancy_rate": float(busy / capacity),
                    }
                    record.update(
                        {f"idle_lag_{lag}": float(value) for lag, value in zip(LAG_INTERVALS, lags)}
                    )
                    records.append(record)
            if reason is not None:
                skipped.append({"station_id": int(station_id), "reason": reason})
        return Snapshot(
            pd.DataFrame(records, columns=SNAPSHOT_COLUMNS),
            pd.DataFrame(skipped, columns=SKIP_COLUMNS),
            t.isoformat(),
        )

    def station_metadata(self) -> list[dict]:
        """Verified coordinate records, using IDs matching prediction dictionaries."""
        valid = (
            self._info["latitude"].between(-90, 90)
            & self._info["longitude"].between(-180, 180)
        )
        return [
            {
                "station_id": int(station_id),
                "latitude": float(row.latitude),
                "longitude": float(row.longitude),
            }
            for station_id, row in self._info.loc[valid].iterrows()
        ]


@lru_cache(maxsize=1)
def _shared_replay() -> HistoricalReplay:
    return HistoricalReplay()


def load_historical_snapshot(prediction_timestamp: str) -> pd.DataFrame:
    """Shared interface: return valid historical observations for prediction.

    Schema: time (local pandas datetime), prediction_timestamp (ISO str),
    station_id (int for the fitted
    encoder), remaining shared numerical features except prediction_horizon.
    Zümra adds prediction_horizon and selects FEATURE_COLUMNS in exact order.
    """
    validate_prediction_timestamp(prediction_timestamp)
    return _shared_replay().snapshot(prediction_timestamp).observations


def inspect_historical_snapshot(prediction_timestamp: str) -> Snapshot:
    """Optional diagnostics for testing and UI messages."""
    validate_prediction_timestamp(prediction_timestamp)
    return _shared_replay().snapshot(prediction_timestamp)


def load_station_metadata() -> list[dict]:
    """Station records for Nehir's rank_stations() input."""
    return _shared_replay().station_metadata()
