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
from src import data_loader as dl
from src.historical_replay import load_historical_snapshot, load_station_metadata
from src.preprocessing import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
PRED_FIELDS = {
    "station_id", "time", "prediction_horizon", "target_time", "y_prob", "y_pred",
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
    return 6371.0088 * 2 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


class TestMergedModuleInterface(unittest.TestCase):
    """Exercise real merged functions without pretending to run frozen inference."""

    @classmethod
    def setUpClass(cls):
        from src.prediction_integration import predict_availability
        from src.recommendation import rank_stations
        cls.predict = staticmethod(predict_availability)
        cls.rank = staticmethod(rank_stations)

    def test_actual_prediction_validation(self):
        observations = load_historical_snapshot(DEMO_REQUEST["prediction_timestamp"])
        with self.assertRaisesRegex(ValueError, "Prediction horizon"):
            self.predict(observations, 45)
        with self.assertRaisesRegex(ValueError, "Missing observation columns"):
            self.predict(observations.drop(columns=["idle_lag_120"]), 30)

    def test_real_empty_snapshot_prediction_ranking(self):
        t = dl.START.isoformat()
        observations = load_historical_snapshot(t)
        self.assertTrue(observations.empty)
        for h in (30, 40, 60):
            with self.subTest(horizon=h):
                predictions = self.predict(observations, h)
                self.assertTrue(predictions.empty)
                self.assertEqual(set(predictions.columns), PRED_FIELDS)
                request = {**DEMO_REQUEST, "prediction_timestamp": t, "prediction_horizon": h}
                self.assertEqual(self.rank(predictions, load_station_metadata(), request), [])


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        names = [
            os.environ.get("VOLTAHEAD_PREDICTION_MODULE", "src.prediction_integration"),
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
        self.assertIsInstance(predictions, pd.DataFrame)
        self.assertTrue(PRED_FIELDS.issubset(predictions.columns))
        observations = self.observations if observations is None else observations
        expected_ids = set(observations.station_id.astype(int))
        self.assertTrue(pd.api.types.is_integer_dtype(predictions.station_id))
        self.assertEqual(set(predictions.station_id), expected_ids)
        self.assertTrue(predictions.station_id.is_unique)
        timestamp = pd.Timestamp(request["prediction_timestamp"])
        horizon = request["prediction_horizon"]
        target = timestamp + pd.Timedelta(minutes=horizon)
        self.assertTrue(predictions.time.eq(timestamp).all())
        self.assertTrue(predictions.target_time.eq(target).all())
        self.assertTrue(predictions.prediction_horizon.eq(horizon).all())
        x = observations.assign(prediction_horizon=horizon)[FEATURE_COLUMNS]
        available_idx = list(self.reference_model.classes_).index(1)
        reference = pd.Series(self.reference_model.predict_proba(x)[:, available_idx],
                              index=x.station_id)
        self.assertTrue(np.isfinite(predictions.y_prob).all())
        self.assertTrue(predictions.y_prob.between(0, 1).all())
        np.testing.assert_allclose(
            predictions.y_prob, reference.reindex(predictions.station_id),
            rtol=0, atol=1e-8,
        )
        np.testing.assert_array_equal(
            predictions.y_pred, (predictions.y_prob >= self.threshold).astype(int)
        )

    def check_recommendations(self, recommendations, predictions, request):
        self.assertIsInstance(recommendations, list)
        meta = {m["station_id"]: m for m in self.metadata}
        eligible = []
        for p in predictions.itertuples(index=False):
            station = meta.get(int(p.station_id))
            if station is not None:
                d = expected_distance(request, station)
                if d <= request["radius_km"] + 1e-9:
                    eligible.append((p, d))
        eligible.sort(key=lambda x: (-x[0].y_prob, x[1], x[0].station_id))
        self.assertEqual(len(recommendations), len(eligible))
        for position, (rec, (pred, distance)) in enumerate(zip(recommendations, eligible), 1):
            self.assertTrue(REC_FIELDS.issubset(rec))
            self.assertEqual(rec["rank"], position)
            self.assertIs(type(rec["station_id"]), int)
            self.assertEqual(rec["station_id"], pred.station_id)
            self.assertAlmostEqual(rec["distance_km"], distance, places=7)
            self.assertEqual(rec["prediction_horizon"], pred.prediction_horizon)
            self.assertEqual(rec["availability_probability"], pred.y_prob)
            self.assertEqual(rec["predicted_availability"], pred.y_pred)
            self.assertAlmostEqual(rec["latitude"], meta[rec["station_id"]]["latitude"])
            self.assertAlmostEqual(rec["longitude"], meta[rec["station_id"]]["longitude"])

    def run_checked_demo(self, request, observations):
        # Capture the exact DataFrame used by actual ranking; repeated forest
        # inference can differ by machine epsilon under parallel summation.
        captured = []

        def checked_rank(predictions, metadata, req):
            captured.append(predictions.copy())
            return self.rank(predictions, metadata, req)

        recommendations = run_demo_request(request, self.predict, checked_rank)
        self.assertEqual(len(captured), 1)
        self.check_predictions(captured[0], request, observations)
        self.check_recommendations(recommendations, captured[0], request)
        return recommendations, captured[0]

    def test_all_three_horizons_and_determinism(self):
        for h in (30, 40, 60):
            with self.subTest(horizon=h):
                request = {**DEMO_REQUEST, "prediction_horizon": h}
                predictions = self.predict(self.observations.copy(), h)
                self.check_predictions(predictions, request)
                rec, actual = self.run_checked_demo(request, self.observations)
                pd.testing.assert_frame_equal(predictions, actual, rtol=0, atol=1e-12)
                self.assertEqual(len(rec), 21)
                repeated, repeated_predictions = self.run_checked_demo(request, self.observations)
                pd.testing.assert_frame_equal(actual, repeated_predictions, rtol=0, atol=1e-12)
                # Within one inference, ordering and probabilities must obey
                # the exact ranking rule. Across inferences, compare station
                # identities and scores with numerical tolerance.
                left, right = (pd.DataFrame(rows).sort_values("station_id").reset_index(drop=True)
                               for rows in (rec, repeated))
                pd.testing.assert_frame_equal(
                    left.drop(columns="rank"), right.drop(columns="rank"), rtol=0, atol=1e-12
                )
                for i, first in enumerate(rec):
                    for second in rec[i+1:]:
                        if first["availability_probability"] - second["availability_probability"] > 1e-12:
                            ranks = {row["station_id"]: row["rank"] for row in repeated}
                            self.assertLess(ranks[first["station_id"]], ranks[second["station_id"]])

    def test_secondary_location_and_timestamp(self):
        for h in (30, 40, 60):
            with self.subTest(horizon=h):
                request = {**SECONDARY_REQUEST, "prediction_horizon": h}
                observations = load_historical_snapshot(request["prediction_timestamp"])
                rec, predictions = self.run_checked_demo(request, observations)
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
        self.assertNotIn(1847, [int(r["station_id"]) for r in rec])
        self.assertEqual(len(rec), 20)


if __name__ == "__main__":
    unittest.main()
