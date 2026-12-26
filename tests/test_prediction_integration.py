"""Unit tests for VoltAhead prediction integration."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prediction_integration import (
    predict_availability,
    load_prediction_model,
)


class TestPredictionIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.snapshot = pd.DataFrame([{
            "station_id": 1847,
            "time": pd.Timestamp("2023-01-15 16:30:00"),
            "hour": 16,
            "day_of_week": 6,
            "is_weekend": 1,
            "current_idle": 6,
            "current_busy": 0,
            "station_capacity": 6,
            "occupancy_rate": 0.0,
            "idle_lag_5": 6,
            "idle_lag_10": 6,
            "idle_lag_15": 6,
            "idle_lag_30": 6,
            "idle_lag_40": 6,
            "idle_lag_60": 6,
            "idle_lag_120": 6,
        }])

    def test_model_loading(self):
        model = load_prediction_model()
        self.assertEqual(model.n_features_in_, 16)
        self.assertEqual(list(model.classes_), [0, 1])

    def test_supported_horizons(self):
        for horizon in [30, 40, 60]:
            with self.subTest(horizon=horizon):
                result = predict_availability(
                    self.snapshot,
                    prediction_horizon=horizon
                )

                self.assertEqual(len(result), 1)
                self.assertEqual(
                    result.iloc[0]["prediction_horizon"],
                    horizon
                )

    def test_probability_range(self):
        result = predict_availability(self.snapshot, 30)

        probability = result.iloc[0]["y_prob"]
        self.assertGreaterEqual(probability, 0.0)
        self.assertLessEqual(probability, 1.0)

    def test_binary_prediction(self):
        result = predict_availability(self.snapshot, 30)

        predicted_class = result.iloc[0]["y_pred"]
        self.assertIn(predicted_class, [0, 1])

    def test_target_timestamp(self):
        result = predict_availability(self.snapshot, 40)

        expected = pd.Timestamp("2023-01-15 17:10:00")
        actual = pd.Timestamp(result.iloc[0]["target_time"])

        self.assertEqual(actual, expected)

    def test_invalid_horizon(self):
        with self.assertRaises(ValueError):
            predict_availability(self.snapshot, 20)

    def test_missing_feature(self):
        incomplete = self.snapshot.drop(columns=["idle_lag_120"])

        with self.assertRaises(ValueError):
            predict_availability(incomplete, 30)

    def test_missing_values(self):
        incomplete = self.snapshot.copy()
        incomplete.loc[0, "current_idle"] = np.nan

        with self.assertRaises(ValueError):
            predict_availability(incomplete, 30)

    def test_inconsistent_charger_counts(self):
        invalid = self.snapshot.copy()
        invalid.loc[0, "current_busy"] = 3

        with self.assertRaises(ValueError):
            predict_availability(invalid, 30)

    def test_multiple_stations(self):
        second = self.snapshot.copy()
        second["station_id"] = 1703

        observations = pd.concat(
            [self.snapshot, second],
            ignore_index=True
        )

        result = predict_availability(observations, 30)

        self.assertEqual(len(result), 2)
        self.assertEqual(
            set(result["station_id"]),
            {1847, 1703}
        )


if __name__ == "__main__":
    unittest.main()
