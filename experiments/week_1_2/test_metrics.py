import math
import unittest

from experiments.week_1_2.metrics import evaluate


class MetricsTest(unittest.TestCase):
    def test_perfect_and_reversed_rankings(self):
        self.assertEqual(evaluate([0, 1], [0.1, 0.9])["roc_auc"], 1.0)
        self.assertEqual(evaluate([0, 1], [0.9, 0.1])["roc_auc"], 0.0)

    def test_threshold_and_auc_ties(self):
        result = evaluate([0, 0, 1, 1], [0.1, 0.5, 0.5, 0.9])
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["precision"], 2 / 3)
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["f1"], 0.8)
        self.assertEqual(result["roc_auc"], 0.875)

    def test_overfitting_known_answer_with_threshold_tie(self):
        labels = [0, 0, 0, 0, 0, 1, 1]
        scores = [0.1, 0.2, 0.5, 0.8, 0.9, 0.4, 0.7]
        result = evaluate(labels, scores, positive_label=0)
        self.assertEqual(result["confusion_matrix"], [[2, 3], [1, 1]])
        self.assertEqual(result["accuracy"], 3 / 7)
        self.assertEqual(result["precision"], 2 / 3)
        self.assertEqual(result["recall"], 2 / 5)
        self.assertEqual(result["f1"], 0.5)
        self.assertEqual(result["roc_auc"], 0.5)
        self.assertEqual(evaluate(labels, scores)["f1"], 1 / 3)

    def test_missing_predictions_and_single_class(self):
        result = evaluate([0, 0], [0.1, 0.2])
        self.assertEqual(result["precision"], 0.0)
        self.assertEqual(result["recall"], 0.0)
        self.assertEqual(result["f1"], 0.0)
        self.assertIsNone(result["roc_auc"])

    def test_rejects_invalid_inputs(self):
        for labels, scores in [([], []), ([0], [0.1, 0.2]), ([2], [0.1]),
                               ([0], [math.nan]), ([0], [1.1])]:
            with self.subTest(labels=labels, scores=scores):
                with self.assertRaises(ValueError):
                    evaluate(labels, scores)
        with self.assertRaises(ValueError):
            evaluate([0], [0.1], positive_label=2)


if __name__ == "__main__":
    unittest.main()
