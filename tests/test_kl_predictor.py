import csv
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kl_predictor import ROIS, predict_kl_grade


def _load_regions(csv_path: Path) -> dict:
    regions = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            metric = row.pop("Row")
            for roi, text in row.items():
                regions.setdefault(roi.strip(), {})[metric.strip()] = float(text)
    return regions


class KlPredictorTests(unittest.TestCase):
    def test_probabilities_valid_and_monotonic(self):
        regions = {
            r: {"FCL": 2.0, "Mean Thickness": 2.6, "Surface Area": 300.0, "Volume": 700.0}
            for r in ROIS
        }
        pred = predict_kl_grade(regions)
        encoded = json.dumps(pred, allow_nan=False)
        self.assertTrue(len(encoded) > 100)
        self.assertIn(pred["predicted_kl"], (0, 1, 2, 3, 4))
        self.assertGreaterEqual(pred["prob_kl_ge1"], pred["prob_kl_ge2"])
        self.assertGreaterEqual(pred["prob_kl_ge2"], pred["prob_kl_ge3"])
        self.assertGreaterEqual(pred["prob_kl_ge3"], pred["prob_kl_ge4"])
        self.assertGreaterEqual(pred["prob_kl_ge4"], 0.0)
        self.assertLessEqual(pred["prob_kl_ge1"], 1.0)
        total_p = sum(pred["class_probabilities"].values())
        self.assertAlmostEqual(total_p, 1.0, places=3)
        self.assertEqual(len(pred["top_contributors"]), 4)
        self.assertEqual(pred["imputed_features"], [])

    def test_missing_values_imputed_gracefully(self):
        pred = predict_kl_grade({"aMFC": {"Mean Thickness": 2.8}})
        json.dumps(pred, allow_nan=False)
        self.assertTrue(len(pred["imputed_features"]) > 0)
        self.assertIn(pred["predicted_kl"], (0, 1, 2, 3, 4))

    def test_real_kl0_vs_kl4_separation(self):
        p0 = ROOT / "registrations" / "oaizib_005" / "MorphQuant.csv"
        p4 = ROOT / "registrations" / "oaizib_490" / "MorphQuant.csv"
        if not (p0.is_file() and p4.is_file()):
            self.skipTest("Local oaizib_005 / oaizib_490 not present")
        pred0 = predict_kl_grade(_load_regions(p0))
        pred4 = predict_kl_grade(_load_regions(p4))
        self.assertLessEqual(pred0["predicted_kl"], 1)
        self.assertGreaterEqual(pred4["predicted_kl"], 3)
        self.assertLess(pred0["expected_kl"], pred4["expected_kl"])
        self.assertLess(pred0["prob_kl_ge2"], pred4["prob_kl_ge2"])
        self.assertLess(pred0["prob_kl_ge3"], pred4["prob_kl_ge3"])


if __name__ == "__main__":
    unittest.main()
