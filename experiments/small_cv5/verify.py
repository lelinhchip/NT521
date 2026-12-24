"""Recompute Kaggle's fold and pooled scores, without loading checkpoints."""
import csv
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import mean, stdev

from experiments.week_1_2.data import load_examples
from experiments.week_1_2.metrics import evaluate, diagnostics

ROOT = Path(__file__).resolve().parent / "kaggle_20261223"
MODELS = ("tfidf", "frozen", "fine-tune")
FOLDS = tuple(f"fold-{i}" for i in range(1, 6))
METRICS = ("accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy", "roc_auc")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def measure(rows):
    y = [int(r["label"]) for r in rows]
    scores = [float(r["p_correct"]) for r in rows]
    return {**evaluate(y, scores, positive_label=0), **diagnostics(y, scores)}


def compare(values, saved, name):
    for key, value in values.items():
        require(isclose(value, float(saved[key]), abs_tol=1e-10, rel_tol=0),
                f"Sai {key} trong {name}")


def load_report(root=ROOT, *, models=MODELS, split_root=None):
    examples = load_examples()
    tests = {}
    for fold in FOLDS:
        split = json.loads(((split_root or root / "splits") / (fold + ".json")).read_text(encoding="utf-8"))["splits"]
        require(set(split) == {"train", "val", "test"} and
                Counter(i for part in split.values() for i in part) == Counter(examples.keys()),
                f"Sai ID bộ chia {fold}")
        groups = {}
        for part, ids in split.items():
            for i in ids:
                require(groups.setdefault(examples[i].group_id, part) == part, f"Trùng nhóm ở {fold}")
        tests[fold] = set(split["test"])
    require(Counter(i for ids in tests.values() for i in ids) == Counter(examples.keys()),
            "Mỗi mẫu phải thuộc đúng một tập test")

    rows = read_csv(root / "oof_predictions.csv")
    grouped = defaultdict(list)
    for r in rows:
        i, m, f = r["id"], r["model"], r["fold"]
        require(m in models and i in tests.get(f, set()), f"Sai mô hình hoặc fold tại {i}")
        pred = int(float(r["p_correct"]) >= 0.5)
        require(int(r["label"]) == examples[i].label and r["group_id"] == examples[i].group_id
                and int(r["prediction"]) == pred and int(r["correct"]) == int(pred == examples[i].label),
                f"Sai nhãn hoặc dự đoán tại {i}")
        grouped[m, f].append(r)

    folds = read_csv(root / "per_fold.csv")
    require(Counter((r["model"], r["fold"]) for r in folds) ==
            Counter((m, f) for m in models for f in FOLDS), f"Cần đúng {len(models)*len(FOLDS)} lượt")
    for r in folds:
        key = r["model"], r["fold"]
        subset = grouped[key]
        require(Counter(x["id"] for x in subset) == Counter(tests[r["fold"]]),
                f"Thiếu hoặc trùng ID trong {key}")
        actual = measure(subset)
        compare({k: actual[k] for k in (*METRICS, "n")}, r, key)

    means = read_csv(root / "mean_std.csv")
    pooled = read_csv(root / "oof_metrics.csv")
    for table in (means, pooled):
        require(Counter(r["model"] for r in table) == Counter(models), "Thiếu hoặc trùng mô hình")
    for r in means:
        for k in METRICS:
            values = [float(v[k]) for v in folds if v["model"] == r["model"]]
            compare({k+"_mean": mean(values), k+"_std": stdev(values)}, r, r["model"])
    matrices = {}
    for r in pooled:
        m = r["model"]
        actual = measure([x for x in rows if x["model"] == m])
        actual["n_correct"] = round(actual["n"] * actual["accuracy"])
        compare({k: actual[k] for k in (*METRICS, "n", "n_correct")}, r, m)
        matrices[m] = actual["confusion_matrix"]
    return {r["model"]: r for r in means}, folds, rows, matrices


if __name__ == "__main__":
    averages, scores, predictions, _ = load_report()
    print(f"OK · {len(scores)} lượt · {len(predictions)} dự đoán · 7 chỉ số")
    for model in MODELS:
        print(model, "accuracy", format(float(averages[model]["accuracy_mean"]), ".2%"))
