"""Verified station metadata (id, coordinates) from outputs/tables/selected_stations.csv."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATIONS_CSV = ROOT / "outputs" / "tables" / "selected_stations.csv"
DATASET_CONFIG = ROOT / "outputs" / "tables" / "dataset_config.json"


def load_stations(path: Path = STATIONS_CSV) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"Station file not found: {path}")
    df = pd.read_csv(path, usecols=["station_id", "longitude", "latitude"])
    df["station_id"] = df["station_id"].astype(str)
    return df


def load_station_metadata(path: Path = STATIONS_CSV) -> list[dict]:
    """Section 4 station metadata: [{station_id, latitude, longitude}] with string ids (e.g. "1847")."""
    return [{"station_id": r.station_id, "latitude": float(r.latitude), "longitude": float(r.longitude)}
            for r in load_stations(path).itertuples()]


def station_area_center(df: pd.DataFrame) -> tuple[float, float]:
    return float(df["latitude"].mean()), float(df["longitude"].mean())


def dataset_period(path: Path = DATASET_CONFIG) -> tuple[datetime, datetime]:
    """Modelling period from dataset_config.json (Dec 1 2022 - Jan 21 2023 inclusive)."""
    p = json.loads(Path(path).read_text())["dataset_period"]
    return datetime.fromisoformat(p["start"]), datetime.fromisoformat(p["end_inclusive"]).replace(hour=23, minute=55)
