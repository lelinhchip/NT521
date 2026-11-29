"""Kiểm chứng dự đoán trên tập kiểm thử giữ riêng và báo cáo chỉ số APPT Small."""

import argparse
import csv
import json
import sys
from pathlib import Path

from .data import SEED, load_examples, load_split
from .metrics import evaluate


SOURCES = {
    "tfidf_logistic": "baseline_predictions.csv",
    "appt_frozen": "frozen_test_predictions.json",
    "appt_fine_tune": "fine_tune_test_predictions.json",
}


def load_predictions(path):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as stream:
            return [row for row in csv.DictReader(stream) if row.get("split", "test") == "test"]
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_predictions(path, expected_labels):
    predictions = {}
    for row in load_predictions(path):
        sample_id = row["id"]
        if sample_id in predictions or sample_id not in expected_labels:
            raise ValueError(f"{path.name}: unexpected or repeated test ID {sample_id}")
        label = int(row["label"])
        score = float(row["score"])
        prediction = int(row["prediction"])
        if label != expected_labels[sample_id] or prediction != int(score >= 0.5):
            raise ValueError(f"{path.name}: label or threshold mismatch for {sample_id}")
        predictions[sample_id] = score
    if predictions.keys() != expected_labels.keys():
        raise ValueError(f"{path.name}: missing {len(expected_labels.keys() - predictions.keys())} test IDs")
    return evaluate(
        [expected_labels[sample_id] for sample_id in predictions],
        list(predictions.values()),
        positive_label=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    examples = load_examples()
    expected_labels = {sample_id: examples[sample_id].label for sample_id in load_split(examples)["test"]}
    report = {
        "fold": f"small-grouped-seed{SEED}-v1",
        "seed": SEED,
        "test_count": len(expected_labels),
        "positive_label": 0,
        "positive_class": "overfitting",
        "score_class": "correct",
        "correct_score_threshold": 0.5,
        "confusion_matrix_order": [0, 1],
        "models": {},
    }
    for model, filename in SOURCES.items():
        path = args.results_dir / filename
        record = {"predictions": filename, "status": "Chưa có kết quả"}
        if path.is_file():
            record.update(status="Đã kiểm tra", metrics=evaluate_predictions(path, expected_labels))
        report["models"][model] = record
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.write_text(output, encoding="utf-8", newline="\n")
    sys.stdout.reconfigure(encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
