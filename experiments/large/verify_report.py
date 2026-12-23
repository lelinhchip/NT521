"""Verify the 23 Dec Large run and recompute the EDA slices without a GPU."""
import csv
from collections import Counter
from io import StringIO
from math import isclose
from zipfile import ZipFile

from experiments.week_1_2.metrics import checkpoint_key, diagnostics, evaluate
from . import data
from .kaggle import (BASELINE, CPU_HASH, METRICS, MODES, SPLIT_HASH, cpu_predictions,
                     load_data, measure, read, require, sha)

RUN = BASELINE / "kaggle_20261223_4c78709c"
EDA = data.HERE.parent / "error_analysis_cv5" / "NT521_Du_lieu_va_kiem_chung.zip"
MODELS = ("tfidf-cpu", *MODES)
SLICES = {"all": "Toàn bộ test", "against_rule": "Trái quy tắc độ dài",
          "trunc": "Vượt 512 token", "same": "Hai vế giống nhau", "changed": "Hai vế khác nhau"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(x, y):
    return isclose(float(x), float(y), rel_tol=0, abs_tol=1e-12)


def verify_run(run=RUN):
    cfg = read(run / "config.json")
    require(not cfg["smoke"] and cfg["epochs"] == 10 and cfg["threshold"] == .5
            and cfg["positive_label"] == 0 and cfg["length"] == 512 and cfg["seed"] == 42
            and cfg["source_sha256"] == data.SOURCE_SHA256 and cfg["split_sha256"] == SPLIT_HASH
            and cfg["cpu_predictions_sha256"] == CPU_HASH, "Large protocol mismatch")
    parts = load_data()
    cpu = cpu_predictions(parts)
    require(read(run / "used_ids.json") == {k: [x.id for x in parts[k]] for k in ("train", "val")},
            "Unexpected training/validation IDs")
    selection = read(run / "selection.json")
    history = rows(run / "history.csv")
    require(len(history) == 20, "Expected 20 epochs")
    selected = {}
    for m in MODES:
        summary = read(run / f"{m}_summary.json")
        records = summary["epochs"]
        require(summary["config_sha256"] == sha(run / "config.json")
                and summary["split_manifest_sha256"] == SPLIT_HASH and summary["mode"] == m
                and summary["head"]["freeze_bert"] == (m == "frozen")
                and [r["epoch"] for r in records] == list(range(1, 11)), f"Invalid history for {m}")
        for raw, r in zip(records, [x for x in history if x["model"] == m], strict=True):
            require(int(r["epoch"]) == raw["epoch"] and close(r["train_bce"], raw["train_bce"])
                    and close(r["validation_bce"], raw["validation"]["bce"])
                    and close(r["macro_f1"], raw["validation"]["macro_f1"]), "History mismatch")
        best = max(records, key=lambda r: checkpoint_key(r["validation"], r["epoch"], "macro-f1"))
        require(best["epoch"] == selection[m]["epoch"] == summary["selected_epoch"]
                and selection[m]["sha256"] == summary["checkpoint_sha256"]
                and best["validation"] == summary["selected_validation"], f"Invalid selection for {m}")
        selected[m] = best["validation"]

    scores = rows(run / "comparison.csv")
    predictions = rows(run / "predictions.csv")
    matrices = read(run / "confusion.json")
    expected = Counter((part, m) for part in ("val", "test") for m in MODELS)
    require(Counter((r["split"], r["model"]) for r in scores) == expected
            and len(predictions) == 8946, "Missing/extra comparison rows")
    verified = {}
    test = {}
    for part in ("val", "test"):
        verified[part] = {}
        for m in MODELS:
            batch = [r for r in predictions if r["split"] == part and r["model"] == m]
            metrics = measure(parts[part], batch)
            if m == "tfidf-cpu":
                require(all(float(a["score"]) == float(b["score"]) for a, b in
                            zip(batch, cpu[part], strict=True)), "Baseline changed")
            elif part == "val":
                require(all(v == selected[m][k] for k, v in metrics.items()), "Wrong validation scores")
            if part == "test":
                test[m] = {r["id"]: float(r["score"]) for r in batch}
            verified[part][m] = metrics
            item = next(r for r in scores if r["split"] == part and r["model"] == m)
            baseline = verified[part]["tfidf-cpu"]
            require(int(item["n"]) == metrics["n"] and metrics["confusion_matrix"] == matrices[part][m]
                    and all(close(item[k], metrics[k]) and close(item[f"delta_{k}_pp"],
                        100 * (metrics[k] - baseline[k])) for k in METRICS), f"Inconsistent {part}/{m}")
    errors = [dict(r, outcome="FN" if r["label"] == "0" else "FP") for r in predictions
              if r["split"] == "test" and r["label"] != r["prediction"]]
    # Kaggle re-serializes test_errors via pandas. Compare scores numerically.
    for saved, expected_row in zip(rows(run / "test_errors.csv"), errors, strict=True):
        require(close(saved.pop("score"), expected_row.pop("score")) and saved == expected_row,
                "Incorrect list of errors")
    return verified, test, parts["test"]


def join_eda(test, examples):
    with ZipFile(EDA) as z:
        def eda_csv(n):
            return list(csv.DictReader(StringIO(z.read(f"Large_test_{n}.csv").decode("utf-8-sig"))))
        features = eda_csv(1491)
        against = eda_csv(250)
    require(Counter(r["id"] for r in features) == Counter(e.id for e in examples), "EDA test IDs")
    by_id = {r["id"]: r for r in features}
    joined = []
    for e in examples:
        f = by_id[e.id]
        shorter = len(e.fixed) < len(e.buggy)
        same = e.fixed == e.buggy
        bad_rule = int(not shorter) != e.label
        trunc = max(int(f["ta"]), int(f["tb"])) > 512
        require(int(f["label"]) == e.label and f["part"] == "test"
                and str(same) == f["same"] and str(trunc) == f["trunc"]
                and str(bad_rule) == f["against_rule"]
                and close(f["tfidf"], test["tfidf-cpu"][e.id]), f"EDA mismatch at {e.id}")
        item = dict(id=e.id, label=e.label, group_id=e.group_id, against_rule=bad_rule, trunc=trunc,
                    same=same, changed=not same, before_tokens=int(f["ta"]), after_tokens=int(f["tb"]))
        for m in MODELS:
            item[m] = test[m][e.id]
        item["n_errors"] = sum((item[m] >= .5) != e.label for m in MODELS)
        joined.append(item)
    require(Counter(r["id"] for r in against) == Counter(r["id"] for r in joined if r["against_rule"])
            and [sum(r[k] for r in joined) for k in ("against_rule", "trunc", "same")] == [250, 125, 141],
            "Incorrect EDA subsets")
    return joined


def subgroup_scores(joined):
    for key in SLICES:
        batch = [r for r in joined if key == "all" or r[key]]
        y = [r["label"] for r in batch]
        for m in MODELS:
            p = [r[m] for r in batch]
            metrics = {**evaluate(y, p, positive_label=0), **diagnostics(y, p)}
            (tp, fn), (fp, tn) = metrics["confusion_matrix"]
            yield dict(subset=key, model=m, n=len(y), correct=tp+tn, tp=tp, fn=fn, fp=fp, tn=tn,
                       **{k: metrics[k] for k in METRICS})


def check_export(path, values):
    require(rows(path) == [{k: str(v) for k, v in row.items()} for row in values],
            f"Saved results differ from {path.name}")


def load_report(run=RUN):
    verified, scores, examples = verify_run(run)
    joined = join_eda(scores, examples)
    groups = list(subgroup_scores(joined))
    check_export(run / "subgroups.csv", groups)
    check_export(run / "test_by_id.csv", joined)
    return verified, joined, groups


if __name__ == "__main__":
    metrics, joined, groups = load_report()
    print("PASS: 8946 predictions, 2 selections, 6 score rows, 15 subgroup rows")
    print("Errors per test ID:", sorted(Counter(r["n_errors"] for r in joined).items()))
    print("Shared errors:", [r["id"] for r in joined if r["n_errors"] == 3])
