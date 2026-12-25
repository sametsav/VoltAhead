"""End-to-end contract checks using the frozen RF and teammates' real modules.

Tests are explicitly skipped until both integration modules and the verified
model artifact are available. No mock probabilities are treated as results.
Set VOLTAHEAD_PREDICTION_MODULE / VOLTAHEAD_RECOMMENDATION_MODULE if filenames
differ from the defaults. Run from the repository root.
"""

import hashlib
import importlib
import importlib.util
import json
import math
import os
from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd

from scripts.replay_demo import DEMO_REQUEST, SECONDARY_REQUEST, run_demo_request
from src.historical_replay import load_historical_snapshot, load_station_metadata
from src.preprocessing import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
PRED_FIELDS = {
    "station_id", "prediction_timestamp", "prediction_horizon", "target_timestamp",
    "availability_probability", "predicted_availability",
}
REC_FIELDS = {
    "rank", "station_id", "latitude", "longitude", "distance_km",
    "prediction_horizon", "availability_probability", "predicted_availability",
}


def expected_distance(request, metadata):
    """Independent scalar Haversine reference (test only)."""
    lat1, lon1, lat2, lon2 = map(math.radians, [
        request["user_latitude"], request["user_longitude"],
        metadata["latitude"], metadata["longitude"],
    ])
    a = math.sin((lat2 - lat1) / 2) ** 2 + (
        math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 6371.0 * 2 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = [
            os.environ.get("VOLTAHEAD_PREDICTION_MODULE", "src.prediction"),
            os.environ.get("VOLTAHEAD_RECOMMENDATION_MODULE", "src.recommendation"),
        ]
        missing = [name for name in names if importlib.util.find_spec(name) is None]
        config = json.loads((ROOT / "outputs/tables/final_model_config.json").read_text())
        model_path = ROOT / config["model_artifact"]
        if not model_path.is_file():
            missing.append(str(model_path.relative_to(ROOT)))
        if missing:
            message = "Integration prerequisites missing: " + ", ".join(missing)
            if os.environ.get("VOLTAHEAD_REQUIRE_INTEGRATION") == "1":
                raise AssertionError(message)
            raise unittest.SkipTest(message)
        with model_path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != config["artifact_sha256"]:
            raise AssertionError("Wrong RF artifact: SHA-256 differs from frozen selection.")
        cls.reference_model = joblib.load(model_path)
        cls.threshold = config["threshold"]
        cls.predict = staticmethod(importlib.import_module(names[0]).predict_availability)
        cls.rank = staticmethod(importlib.import_module(names[1]).rank_stations)
        cls.metadata = load_station_metadata()
        cls.observations = load_historical_snapshot(DEMO_REQUEST["prediction_timestamp"])

    def check_predictions(self, predictions, request, observations=None):
        self.assertIsInstance(predictions, list)
        observations = self.observations if observations is None else observations
        expected_ids = set(observations.station_id.astype(int))
        ids = [p["station_id"] for p in predictions]
        self.assertEqual(set(ids), expected_ids)
        self.assertEqual(len(ids), len(set(ids)))
        target = (pd.Timestamp(request["prediction_timestamp"])
                  + pd.Timedelta(minutes=request["prediction_horizon"])).isoformat()
        horizon = request["prediction_horizon"]
        x = observations.assign(prediction_horizon=horizon)[FEATURE_COLUMNS]
        available_idx = list(self.reference_model.classes_).index(1)
        reference = dict(zip(x.station_id.astype(int),
                             self.reference_model.predict_proba(x)[:, available_idx]))
        for p in predictions:
            self.assertTrue(PRED_FIELDS.issubset(p))
            self.assertIs(type(p["station_id"]), int)
            self.assertEqual(p["prediction_timestamp"], request["prediction_timestamp"])
            self.assertEqual(p["target_timestamp"], target)
            self.assertEqual(p["prediction_horizon"], horizon)
            probability = p["availability_probability"]
            self.assertTrue(math.isfinite(probability) and 0 <= probability <= 1)
            self.assertAlmostEqual(probability, reference[p["station_id"]], places=8)
            self.assertEqual(p["predicted_availability"], int(probability >= self.threshold))

    def check_recommendations(self, recommendations, predictions, request):
        self.assertIsInstance(recommendations, list)
        meta = {m["station_id"]: m for m in self.metadata}
        eligible = []
        for p in predictions:
            station = meta.get(p["station_id"])
            if station is not None:
                d = expected_distance(request, station)
                if d <= request["radius_km"]:
                    eligible.append((p, d))
        eligible.sort(key=lambda x: (-x[0]["availability_probability"], x[1], x[0]["station_id"]))
        self.assertEqual(len(recommendations), len(eligible))
        for position, (rec, (pred, distance)) in enumerate(zip(recommendations, eligible), 1):
            self.assertTrue(REC_FIELDS.issubset(rec))
            self.assertEqual(rec["rank"], position)
            self.assertIs(type(rec["station_id"]), int)
            self.assertEqual(rec["station_id"], pred["station_id"])
            self.assertAlmostEqual(rec["distance_km"], distance, places=3)
            for col in ("prediction_horizon", "availability_probability", "predicted_availability"):
                self.assertEqual(rec[col], pred[col])
            self.assertAlmostEqual(rec["latitude"], meta[rec["station_id"]]["latitude"])
            self.assertAlmostEqual(rec["longitude"], meta[rec["station_id"]]["longitude"])

    def test_all_three_horizons_and_determinism(self):
        for h in (30, 40, 60):
            with self.subTest(horizon=h):
                request = {**DEMO_REQUEST, "prediction_horizon": h}
                predictions = self.predict(self.observations.copy(), h)
                self.check_predictions(predictions, request)
                self.assertEqual(predictions, self.predict(self.observations.copy(), h))
                rec = run_demo_request(request, self.predict, self.rank)
                self.check_recommendations(rec, predictions, request)
                self.assertEqual(len(rec), 21)
                self.assertEqual(rec, run_demo_request(request, self.predict, self.rank))

    def test_secondary_location_and_timestamp(self):
        for h in (30, 40, 60):
            with self.subTest(horizon=h):
                request = {**SECONDARY_REQUEST, "prediction_horizon": h}
                observations = load_historical_snapshot(request["prediction_timestamp"])
                predictions = self.predict(observations.copy(), h)
                self.check_predictions(predictions, request, observations)
                rec = run_demo_request(request, self.predict, self.rank)
                self.check_recommendations(rec, predictions, request)
                self.assertEqual(len(rec), 3)

    def test_no_stations_within_radius(self):
        request = {**DEMO_REQUEST, "radius_km": 0.01}
        self.assertEqual(run_demo_request(request, self.predict, self.rank), [])

    def test_invalid_horizon(self):
        with self.assertRaises(ValueError):
            self.predict(self.observations.copy(), 45)
        with self.assertRaises(ValueError):
            run_demo_request({**DEMO_REQUEST, "prediction_horizon": 45}, self.predict, self.rank)

    def test_missing_coordinates_do_not_rank(self):
        predictions = self.predict(self.observations.copy(), 30)
        # Remove, rather than invent, one genuine station coordinate record.
        metadata = [m for m in self.metadata if m["station_id"] != 1847]
        rec = self.rank(predictions, metadata, DEMO_REQUEST)
        self.assertNotIn(1847, [r["station_id"] for r in rec])
        self.assertEqual(len(rec), 20)


if __name__ == "__main__":
    unittest.main()
