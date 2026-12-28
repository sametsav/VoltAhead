"""Optional comparison with the team's original saved validation predictions.

The reference Parquet is from the model owner's artifact ZIP and is not
committed. Reference results are accessed only after model inference.
"""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from scripts.replay_demo import verify_frozen_model_artifact
from src.historical_replay import load_historical_snapshot
from src.prediction_integration import predict_availability

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "outputs/predictions/random_forest/initial_validation.parquet"
TIMESTAMPS = ("2023-01-06T12:00:00", "2023-01-09T12:00:00", "2023-01-12T12:00:00")
KEYS = ["station_id", "time", "target_time", "prediction_horizon"]


class TestSavedValidationParity(unittest.TestCase):
    def test_original_saved_probabilities_and_labels(self):
        if not REFERENCE.is_file():
            self.skipTest("Optional original initial_validation.parquet is not present.")
        verify_frozen_model_artifact()
        # Generate all predictions solely from historical input snapshots.
        actual = pd.concat([
            predict_availability(load_historical_snapshot(timestamp), horizon)
            for timestamp in TIMESTAMPS
            for horizon in (30, 40, 60)
        ], ignore_index=True)
        # Only now read the saved validation output. No future target is used
        # to build the snapshot, determine its station set, or predict.
        saved = pd.read_parquet(REFERENCE)
        reference = saved.loc[saved.time.isin(pd.to_datetime(list(TIMESTAMPS)))]
        self.assertEqual(set(reference.model_name), {"random_forest"})
        self.assertEqual(set(reference.model_version), {"initial"})
        self.assertTrue(reference.threshold.eq(0.5).all())
        self.assertEqual(len(actual), 807)
        self.assertEqual(len(reference), 807)
        comparison = actual.merge(reference, on=KEYS, how="outer",
                                  validate="one_to_one", indicator=True,
                                  suffixes=("_replay", "_saved"))
        self.assertTrue(comparison["_merge"].eq("both").all())
        np.testing.assert_allclose(comparison.y_prob_replay, comparison.y_prob_saved,
                                   rtol=0, atol=1e-12)
        np.testing.assert_array_equal(comparison.y_pred_replay, comparison.y_pred_saved)


if __name__ == "__main__":
    unittest.main()
