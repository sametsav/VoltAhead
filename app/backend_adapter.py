"""Connects the UI to a backend. The UI never imports model, replay or ranking code directly.

VOLTAHEAD_BACKEND   "real" (default) or "mock" (UI development only, placeholder probabilities)

Real backend, option A (one function, e.g. an integration module):
    VOLTAHEAD_PIPELINE_ENTRY="module:function"   function(request: dict) -> list[dict]   (Section 2 -> Section 5)

Real backend, option B (the three module functions of the shared contract, Section 6):
    VOLTAHEAD_REPLAY_ENTRY   default "src.historical_replay:load_historical_snapshot"    (Samet)
    VOLTAHEAD_PREDICT_ENTRY  default "src.prediction_integration:predict_availability"  (Zumra)
    VOLTAHEAD_RANK_ENTRY     default "src.recommendation:rank_stations"        (Nehir)
    Calls: snapshot = replay(ts); predictions = predict(snapshot, horizon); rank(predictions, stations, request)

No silent fallback from real to mock: a missing module or a failing call is shown as an error.
This adapter only wires the three functions together; it implements none of their logic.
"""
from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable

from app import mock_backend
from app.contract import ContractError, Recommendation, parse_recommendations
from app.stations import dataset_period, load_station_metadata

DEFAULTS = {
    "REPLAY": "src.historical_replay:load_historical_snapshot",
    "PREDICT": "src.prediction_integration:predict_availability",
    "RANK": "src.recommendation:rank_stations",
}
MAX_LAG_MIN = 120  # longest history lag among the model's input features
MAX_HORIZON_MIN = 60


class BackendUnavailable(RuntimeError):
    """The configured real backend could not be loaded."""


def default_replay_window() -> tuple[datetime, datetime]:
    """Timestamps whose lag history and target both lie inside the dataset period (dataset_config.json)."""
    start, end = dataset_period()
    return start + timedelta(minutes=MAX_LAG_MIN), end - timedelta(minutes=MAX_HORIZON_MIN)


@dataclass
class Backend:
    label: str  # "MOCK" or "REAL"
    recommend_fn: Callable[[dict], list]

    def recommend(self, request: dict) -> list[Recommendation]:
        return parse_recommendations(self.recommend_fn(request), request)

    def replay_window(self) -> tuple[datetime, datetime]:
        return default_replay_window()


def _load(entry: str) -> Callable:
    module_name, _, func_name = entry.partition(":")
    try:
        return getattr(importlib.import_module(module_name), func_name)
    except (ImportError, AttributeError) as exc:
        raise BackendUnavailable(
            f"'{entry}' could not be loaded ({exc}). The module has to exist in the repository; "
            "the entry can be changed with the VOLTAHEAD_*_ENTRY environment variables."
        ) from exc


def _compose(replay: Callable, predict: Callable, rank: Callable) -> Callable[[dict], list]:
    stations = load_station_metadata()

    def pipeline(request: dict) -> list:
        snapshot = replay(request["prediction_timestamp"])
        predictions = predict(snapshot, request["prediction_horizon"])
        return rank(predictions, stations, request)

    return pipeline


def get_backend(kind: str | None = None) -> Backend:
    kind = (kind or os.environ.get("VOLTAHEAD_BACKEND", "real")).lower()
    if kind == "mock":
        return Backend("MOCK", mock_backend.recommend)
    if kind != "real":
        raise BackendUnavailable(f"Unknown VOLTAHEAD_BACKEND={kind!r} (use 'mock' or 'real').")
    single = os.environ.get("VOLTAHEAD_PIPELINE_ENTRY")
    if single:
        return Backend("REAL", _load(single))
    fns = {k: _load(os.environ.get(f"VOLTAHEAD_{k}_ENTRY", d)) for k, d in DEFAULTS.items()}
    return Backend("REAL", _compose(fns["REPLAY"], fns["PREDICT"], fns["RANK"]))
