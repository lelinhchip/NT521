"""Kiểm tra lại bộ chia và tính điểm từ từng dự đoán CPU đã lưu."""

import csv
import hashlib
import json
import unittest

from experiments.week_1_2.metrics import evaluate
from . import data


class LargeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = data.load_examples()
        cls.splits = data.load_split(cls.examples)

    def test_split_and_audit(self):
        self.assertEqual([len(self.splits[k]) for k in ("train", "val", "test")], [6957, 1491, 1491])
        report = json.loads((data.HERE / "audit.json").read_text(encoding="utf-8"))
        self.assertEqual(report, json.loads(json.dumps(data.audit(self.examples, self.splits))))
        with (data.HERE / "fold0.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.reader(stream))
        expected = [
            [i, "validation" if part == "val" else part, str(self.examples[i].label)]
            for part, ids in self.splits.items() for i in ids
        ]
        self.assertEqual(rows, [["sample_id", "split", "label"], *expected])

    def test_baseline(self):
        folder = data.HERE / "results"
        report = json.loads((folder / "baseline_metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["source_sha256"], data.SOURCE_SHA256)
        self.assertEqual(report["split_manifest_sha256"], hashlib.sha256(data.MANIFEST.read_bytes()).hexdigest())
        self.assertEqual(report["train_n"], len(self.splits["train"]))
        self.assertTrue(report["converged"])
        self.assertLessEqual(report["gradient_norm"], report["tolerance"])
        self.assertEqual((report["threshold"], report["positive_label"]), (0.5, 0))
        with (folder / "baseline_predictions.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({r["split"] for r in rows}, {"val", "test"})
        for part in ("val", "test"):
            selected = [r for r in rows if r["split"] == part]
            self.assertEqual([r["id"] for r in selected], self.splits[part])
            scores = [float(r["score"]) for r in selected]
            labels = [self.examples[r["id"]].label for r in selected]
            self.assertEqual([int(r["label"]) for r in selected], labels)
            self.assertEqual([int(r["prediction"]) for r in selected], [int(s >= 0.5) for s in scores])
            self.assertEqual(evaluate(labels, scores, positive_label=0), report["metrics"][part])
