"""Đối chiếu phân tích 12 mẫu với lượt 17/12/2026. Chỉ đọc dữ liệu đã lưu."""
from collections import Counter
import csv
from itertools import combinations
import json
from pathlib import Path

from experiments.week_1_2.data import load_examples, load_split

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "results/kaggle_20261217_074726_791595/full"
CASES = (1009, 985, 750, 1078, 906, 888, 403, 376, 532, 526, 9, 235)
MODELS = ("fine", "frozen", "baseline")


def load_rows(path):
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r.get("split", "test") == "test"]
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate ID in {path}")
    return by_id


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable consistency checks")
    dataset = load_examples()
    ids = load_split(dataset)["test"]
    examples = {k: dataset[k] for k in ids}
    assert len(examples) == 177
    saved = load_rows(RUN / "comparison/error_cases.csv")
    errors = {}
    scores = {}
    for model, file in zip(MODELS, ("fine-tune/test_predictions.json",
                                    "frozen/test_predictions.json",
                                    "baseline/baseline_predictions.csv"), strict=True):
        rows = load_rows(RUN / file)
        assert rows.keys() == examples.keys()
        errors[model] = set()
        scores[model] = {}
        for k, row in rows.items():
            p = float(row["score"])
            y = examples[k].label
            assert 0 <= p <= 1 and int(row["label"]) == y
            assert int(row["prediction"]) == int(p >= 0.5)
            scores[model][k] = p
            if (p >= 0.5) != y:
                errors[model].add(k)
            if k in saved:
                assert float(saved[k][model + "_score_correct"]) == p
                assert int(saved[k][model + "_prediction"]) == int(p >= 0.5)
    union = set.union(*errors.values())
    common = set.intersection(*errors.values())
    assert union == set(saved) and len(union) == 115
    for k, row in saved.items():
        item = examples[k]
        assert (row["buggy"], row["fixed"], int(row["label"])) == (item.buggy, item.fixed, item.label)
    fn = {k for k in errors["fine"] if examples[k].label == 0}
    fp = errors["fine"] - fn
    assert (len(fn), len(fp), len(common & fn), len(common & fp)) == (39, 30, 25, 7)
    assert [len(errors[m]) for m in MODELS] == [69, 80, 72]
    print("Test=177, union=115, common=32. Fine-tune FN=39, FP=30.")
    for m in ("frozen", "baseline"):
        print(m, "Fine-tune wins/losses:", len(errors[m] - errors["fine"]),
              len(errors["fine"] - errors[m]))
    print("Model error overlap:", Counter(sum(k in e for e in errors.values()) for k in ids))
    context = Counter(examples[k].buggy for k in errors["fine"])
    namespace = {k for k in ids if examples[k].buggy == examples["small-00888"].buggy}
    assert len(context) == 50 and len(namespace) == 10 and namespace <= common & fn
    print("Distinct original snippets in 69 errors:", len(context))
    print("Namespace variants:", *sorted(namespace))
    distances = [abs(scores["fine"][k] - 0.5) for k in errors["fine"]]
    assert sum(d < 0.05 for d in distances) == 7 and sum(d >= 0.30 for d in distances) == 17
    print("Distance to 0.5: below 0.05 = 7, at least 0.30 = 17")
    pairs = [(a, b) for a, b in combinations(ids, 2)
             if examples[a].buggy == examples[b].fixed and examples[a].fixed == examples[b].buggy]
    assert len(pairs) == 7 and all(examples[a].label == examples[b].label == 1 for a, b in pairs)
    print("Reversed pairs (exact text):", pairs)
    chosen = [f"small-{n:05d}" for n in CASES]
    assert set(chosen[:6]) <= fn and set(chosen[6:]) <= fp
    assert len({examples[k].buggy for k in chosen}) == 12
    report = (HERE / "README.md").read_text(encoding="utf-8-sig")
    for k in chosen:
        line = next(s for s in report.splitlines() if s.startswith("| " + k + " |"))
        cells = [x.strip(" *") for x in line.strip("|").split("|")]
        assert cells[1] == ("Correct" if k in fp else "Overfitting")
        for j, model in enumerate(MODELS):
            p = scores[model][k]
            label = "C" if p >= 0.5 else "O"
            assert cells[j+2] == f"{p:.4f} {label}".replace(".", ","), (k, model)
        print(line)
    print("PASS: all 12 case labels and 36 scores in README match the archived run.")


if __name__ == "__main__":
    main()
