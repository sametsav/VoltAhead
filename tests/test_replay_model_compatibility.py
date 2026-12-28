"""Independent replay-to-frozen-model smoke tests (no training or model replacement).

The original artifact must be supplied by the model owner. These tests can
run before the prediction and ranking modules are implemented.
"""

import hashlib
import json
import os
from pathlib import Path
import unittest

import joblib
import numpy as np

from scripts.replay_demo import DEMO_REQUEST, SECONDARY_REQUEST
from src.historical_replay import load_historical_snapshot, SNAPSHOT_FEATURE_COLUMNS
from src.preprocessing import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "outputs/tables/final_model_config.json"


class TestReplayModelContract(unittest.TestCase):
    def test_frozen_configuration_matches_replay(self):
        config = json.loads(CONFIG.read_text())
        self.assertEqual(config["model_name"], "random_forest")
        self.assertEqual(config["model_version"], "initial")
        self.assertEqual(config["feature_columns"], FEATURE_COLUMNS)
        self.assertEqual(SNAPSHOT_FEATURE_COLUMNS, [c for c in config["feature_columns"]
                                                    if c != "prediction_horizon"])
        self.assertEqual(config["prediction_horizons"], [30, 40, 60])
        self.assertEqual(config["threshold"], 0.5)
        self.assertEqual(config["probability_definition"], "P(Available=1)")
        self.assertIsNone(config["calibration"])
        self.assertFalse(config["retraining"])


class TestFrozenModelCompatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = json.loads(CONFIG.read_text())
        model_path = ROOT / config["model_artifact"]
        if not model_path.is_file():
            message = f"Verified model handoff pending: {config['model_artifact']}"
            if os.environ.get("VOLTAHEAD_REQUIRE_INTEGRATION") == "1":
                raise AssertionError(message)
            raise unittest.SkipTest(message)
        with model_path.open("rb") as artifact:
            digest = hashlib.file_digest(artifact, "sha256").hexdigest()
        if digest != config["artifact_sha256"]:
            raise AssertionError("Frozen model artifact SHA-256 mismatch.")
        # The hash has been checked against the team's trusted final config.
        cls.model = joblib.load(model_path)
        cls.config = config

    def test_fitted_pipeline_and_feature_order(self):
        self.assertEqual(set(self.model.classes_), {0, 1})
        self.assertIn("preprocessor", self.model.named_steps)
        self.assertIn("classifier", self.model.named_steps)
        self.assertEqual(list(self.model.feature_names_in_), self.config["feature_columns"])

    def test_real_snapshot_probabilities_and_repeatability(self):
        positive = list(self.model.classes_).index(1)
        for request in (DEMO_REQUEST, SECONDARY_REQUEST):
            timestamp = request["prediction_timestamp"]
            historical = load_historical_snapshot(timestamp)
            for horizon in (30, 40, 60):
                with self.subTest(timestamp=timestamp, horizon=horizon):
                    x = historical.assign(prediction_horizon=horizon)[FEATURE_COLUMNS]
                    self.assertEqual(x.shape[1], 16)
                    self.assertTrue(x.notna().all().all())
                    probabilities = self.model.predict_proba(x)
                    self.assertEqual(probabilities.shape, (len(x), 2))
                    self.assertTrue(np.isfinite(probabilities).all())
                    self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
                    np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-12)
                    np.testing.assert_allclose(
                        probabilities[:, positive],
                        self.model.predict_proba(x.copy())[:, positive],
                        rtol=0, atol=1e-12,
                    )


if __name__ == "__main__":
    unittest.main()
