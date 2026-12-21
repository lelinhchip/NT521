"""Kiem chung ket qua da luu; khong huan luyen hoac cham test lai."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from experiments.week_1_2.data import MANIFEST, ROOT, load_examples, load_split

METRICS = ("n", "accuracy", "precision", "recall", "f1", "roc_auc",
           "confusion_matrix", "macro_f1", "balanced_accuracy",
           "prediction_counts", "single_class_prediction", "score_min", "score_max", "bce")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def recompute(rows, expected):
    assert len(rows) == len(expected), "Wrong prediction count"
    assert len({r["id"] for r in rows}) == len(rows), "Repeated sample ID"
    assert {r["id"] for r in rows} == set(expected), "Wrong sample IDs"
    confusion = [[0, 0], [0, 0]]
    scores = {0: [], 1: []}
    bce = 0.0
    for row in rows:
        label, prediction, probability = int(row["label"]), int(row["prediction"]), float(row["score"])
        assert label == expected[row["id"]], "Label differs from pinned dataset"
        assert math.isfinite(probability) and 0 <= probability <= 1
        assert prediction == int(probability >= 0.5), "Threshold mismatch"
        confusion[label][prediction] += 1
        scores[label].append(probability)
        likelihood = probability if label else 1-probability
        bce -= math.log(max(likelihood, 1e-15))
    (a, b), (c, d) = confusion
    n = len(rows)
    f0 = 2*a/(2*a+b+c) if 2*a+b+c else 0.0
    f1 = 2*d/(2*d+b+c) if 2*d+b+c else 0.0
    auc = sum(float(p > q)+0.5*float(p == q) for p in scores[1] for q in scores[0])
    auc /= len(scores[0])*len(scores[1])
    return {
        "n": n, "accuracy": (a+d)/n, "precision": a/(a+c) if a+c else 0.0,
        "recall": a/(a+b), "f1": f0, "roc_auc": auc, "confusion_matrix": confusion,
        "macro_f1": (f0+f1)/2, "balanced_accuracy": (a/(a+b)+d/(c+d))/2,
        "prediction_counts": {"0": a+c, "1": b+d},
        "single_class_prediction": min(a+c, b+d) == 0,
        "score_min": min(float(r["score"]) for r in rows),
        "score_max": max(float(r["score"]) for r in rows), "bce": bce/n,
    }


def matches(actual, recorded):
    for key in METRICS:
        if key not in recorded:
            continue
        value = actual[key]
        if isinstance(value, float):
            assert abs(value-recorded[key]) <= (1e-6 if key == "bce" else 1e-8), key
        else:
            assert value == recorded[key], key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Folder containing full/ and smoke/")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    full = args.run_dir/"full"
    examples = load_examples()
    split = load_split(examples)
    expected = {name: {i: examples[i].label for i in ids} for name, ids in split.items()}
    split_hash = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    config = read_json(full/"config.json")
    source = read_json(ROOT/"experiments/finetune_fix/source_manifest.json")
    assert config["commit"] == source["base_commit"]
    assert config["source_fix_manifest"]["payload_sha256"] == source["payload_sha256"]
    for path in source["computational_files"]:
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == source["files"][path], path
    assert read_json(full/"test_evaluation_started.json")["status"] == "complete"
    comparison = read_json(full/"comparison/metrics.json")
    with (full/"comparison/comparison.csv").open(encoding="utf-8", newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert {r["model"] for r in csv_rows} == set(comparison)
    for row in csv_rows:
        recorded = comparison[row["model"]]
        for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
            assert abs(float(row[key])-recorded[key]) < 1e-12
        assert json.loads(row["confusion_matrix"]) == recorded["confusion_matrix"]
    results, predictions = {}, {}
    for mode in ("fine-tune", "frozen"):
        directory = full/mode
        summary = read_json(directory/"summary.json")
        used = read_json(directory/"used_ids.json")
        assert all(used[k] == split[k] for k in split), "Split membership/order mismatch"
        assert summary["split_manifest_sha256"] == split_hash
        assert summary["code_fix_manifest_sha256"] == read_json(full/"fine-tune/summary.json")["code_fix_manifest_sha256"]
        assert summary["test_evaluated"] is True
        assert summary["head"]["sequence_pooling"] == "packed_last"
        epochs = summary["epochs"]
        assert [e["epoch"] for e in epochs] == list(range(1, 11))
        best = max(epochs, key=lambda e: (e["validation"]["macro_f1"], -e["validation"]["bce"], -e["epoch"]))
        assert summary["selected_epoch"] == best["epoch"]
        computed = {}
        for partition, filename in (("val", "validation_predictions.json"), ("test", "test_predictions.json")):
            rows = read_json(directory/filename)
            computed[partition] = recompute(rows, expected[partition])
            recorded = summary["selected_validation"] if partition == "val" else summary["test"]
            matches(computed[partition], recorded)
            if partition == "test":
                matches(computed[partition], comparison[mode])
                predictions[mode] = {r["id"]: r for r in rows}
        gradient_rows = [json.loads(line) for line in (full/(mode+".log")).read_text().splitlines()
                         if line.startswith("{") and "encoder_gradient_present" in line]
        assert len(gradient_rows) == 10
        assert all(g["encoder_gradient_present"] == (mode == "fine-tune") and g["classifier_gradient_present"]
                   for g in gradient_rows)
        assert (summary["trainable_encoder_parameters"] > 0) == (mode == "fine-tune")
        results[mode] = {"selected_epoch": best["epoch"], "epochs_completed": 10,
                         "gradient_checks": 10, **computed}
    with (full/"baseline/baseline_predictions.csv").open(encoding="utf-8", newline="") as stream:
        baseline_rows = list(csv.DictReader(stream))
    baseline = {}
    for partition in ("val", "test"):
        rows = [r for r in baseline_rows if r["split"] == partition]
        baseline[partition] = recompute(rows, expected[partition])
        if partition == "test":
            matches(baseline[partition], comparison["baseline"])
            predictions["baseline"] = {r["id"]: r for r in rows}
    results["baseline"] = baseline
    error_ids = {i for i, label in expected["test"].items()
                 if any(int(predictions[m][i]["prediction"]) != label for m in predictions)}
    with (full/"comparison/error_cases.csv").open(encoding="utf-8", newline="") as stream:
        errors = list(csv.DictReader(stream))
    assert len(errors) == len(error_ids) and {r["id"] for r in errors} == error_ids
    smoke = read_json(args.run_dir/"smoke/overfit_check.json")
    final_smoke = smoke["epochs"][-1]
    assert set(smoke["ids"]).issubset(expected["train"]) and len(smoke["ids"]) == 16
    assert smoke["status"] == "PASS" and final_smoke["accuracy"] >= 0.95
    assert final_smoke["bce"] < 0.8*smoke["initial"]["bce"]
    audit = {
        "status": "PASS", "scope": "recompute stored predictions; no training or new test evaluation",
        "run": args.run_dir.name, "split_sha256": split_hash, "test_rows": len(expected["test"]),
        "label_counts_test": dict(Counter(expected["test"].values())), "positive_class": "Overfitting (0)",
        "source_code_matches_executed_payload": True, "source_manifest": "experiments/finetune_fix/source_manifest.json",
        "selection_rule_verified": "validation macro-F1; lower BCE; earlier epoch",
        "test_marker": "complete", "smoke_train_accuracy": final_smoke["accuracy"],
        "error_union": len(error_ids), "models": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "test_rows": len(expected["test"]), "error_union": len(error_ids),
                      "selected_epochs": {m: results[m]["selected_epoch"] for m in ("fine-tune", "frozen")},
                      "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
