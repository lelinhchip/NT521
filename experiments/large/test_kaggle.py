"""Exercise report generation with CPU predictions as a known-answer fixture."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from . import kaggle


class ReportTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parts = kaggle.load_data()
        cls.cpu = kaggle.cpu_predictions(cls.parts)

    def test_report_matches_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in kaggle.MODES:
                (root / mode).mkdir()
                for key, filename in (("val", "validation"), ("test", "test")):
                    (root / mode / f"{filename}_predictions.json").write_text(json.dumps(self.cpu[key]))
            kaggle.compare(root, self.parts, self.cpu)
            with (root / "comparison.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertEqual(int(row["n"]), 1491)
                for key in kaggle.METRICS:
                    self.assertEqual(float(row[f"delta_{key}_pp"]), 0.0)
            with (root / "predictions.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 6 * 1491)
            self.assertEqual(kaggle.read(root / "confusion.json")["test"]["tfidf-cpu"], [[705, 18], [88, 680]])

    def test_refuse_wrong_ids_labels_or_threshold(self):
        rows = self.cpu["val"]
        for changes in ({"id": rows[1]["id"]}, {"label": 1-int(rows[0]["label"])},
                        {"prediction": 1-int(rows[0]["prediction"])}, {"score": float("nan")}):
            with self.assertRaises(ValueError):
                kaggle.measure(self.parts["val"], [{**rows[0], **changes}, *rows[1:]])

    def test_smoke_never_scores_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text('{"smoke": true}')
            with self.assertRaisesRegex(ValueError, "Smoke"):
                kaggle.lock_selection(root, self.parts)
