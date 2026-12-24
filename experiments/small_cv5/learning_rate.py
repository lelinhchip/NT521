"""Check the additional fine-tuning run on the original five grouped splits."""
import hashlib
import json
from collections import Counter
from statistics import mean
from zipfile import ZipFile

from .verify import FOLDS, MODELS, ROOT, compare, load_report, read_csv, require
from experiments.week_1_2.metrics import checkpoint_key

RUN = ROOT.parent / "lr_20261224_e35a3b2c"
NEW = "fine-tune-bert1e-5"
ARCHIVE = RUN / "nt521_small_lr1e5_full_20261223_173044_e35a3b2c_report-c4891f.zip"
CASES = RUN / "NT521_Small_152_loi_sau_FineTune.csv"
PAPER = RUN / "paper_comparison.csv"
FIELDS = ("accuracy", "precision", "recall", "f1", "roc_auc")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def combined():
    """Read the four-way export. The original three-way analysis stays independent."""
    report = load_report(RUN, models=(*MODELS, NEW), split_root=ROOT / "splits")
    rows = report[2]
    original = read_csv(ROOT / "oof_predictions.csv")
    require([r for r in rows if r["model"] != NEW] == original, "Sai dự đoán tham chiếu")
    require([r for r in rows if r["model"] == NEW] == read_csv(RUN / "new_oof_predictions.csv"),
            "Sai dự đoán Fine-tune 1e-5")
    return report


def effects(rows):
    by_model = {m: {r["id"]: r for r in rows if r["model"] == m} for m in (*MODELS, NEW)}
    errors = {m: {i for i, r in data.items() if r["correct"] == "0"} for m, data in by_model.items()}
    bad = errors["fine-tune"]
    common = bad & errors["tfidf"] & errors["frozen"]
    current = errors[NEW] & errors["tfidf"] & errors["frozen"]
    changes = dict(fixed=len(bad - errors[NEW]), regressed=len(errors[NEW] - bad),
                   old_common=len(common), still_wrong=len(current & common), new_common=len(current))
    cases = read_csv(CASES)
    require(Counter(r["id"] for r in cases) == Counter(common), "Sai danh sách 152 lỗi cũ")
    for r in cases:
        pred = by_model[NEW][r["id"]]
        require(all(r[k] == pred[k] for k in ("fold", "label", "group_id"))
                and (r["ket_qua_moi"] == "Đã sửa đúng") == (pred["correct"] == "1"),
                "Sai kết quả " + r["id"])
        for model, data in by_model.items():
            require(float(r["p_correct_" + model]) == float(data[r["id"]]["p_correct"]),
                    "Sai điểm " + r["id"])
    for m, group in by_model.items():
        scores = [(float(r["p_correct"]), int(r["label"])) for r in group.values()]
        changes[m] = dict(confident=sum((y == 0 and p >= .9) or (y == 1 and p <= .1) for p, y in scores),
                          brier=mean((p-y)**2 for p, y in scores))
    return changes


def accuracy_interval(rows, reference):
    """Paired group bootstrap within each held-out fold, conditional on saved scores."""
    import numpy as np

    rng = np.random.default_rng(521)
    totals = np.zeros((10000, 2))
    old = {r["id"]: int(r["correct"]) for r in rows if r["model"] == reference}
    for fold in FOLDS:
        groups = {}
        for r in rows:
            if r["model"] == NEW and r["fold"] == fold:
                pair = groups.setdefault(r["group_id"], [0, 0])
                pair[0] += int(r["correct"]) - old[r["id"]]
                pair[1] += 1
        values = np.array([groups[k] for k in sorted(groups)])
        for start in range(0, len(totals), 500):
            idx = rng.integers(0, len(values), size=(500, len(values)))
            totals[start:start+500] += values[idx].sum(axis=1)
    return np.quantile(100 * totals[:, 0] / totals[:, 1], [.025, .975])


def verify():
    means, folds, rows, _ = combined()
    cfg = json.loads((RUN / "config.json").read_bytes())
    require((cfg["smoke"], cfg["lr_bert"], cfg["lr_head"], cfg["batch"], cfg["epochs"],
             cfg["seed"], cfg["length"], cfg["threshold"]) == (False, 1e-5, 5e-5, 4, 10, 42, 512, .5),
            "Cấu hình không đúng")
    changes = effects(rows)
    compare(dict(fixed=199, regressed=139, old_common=152, still_wrong=139, new_common=176), changes, "lỗi")
    with ZipFile(ARCHIVE) as z:
        require(z.testzip() is None, "ZIP hỏng")
        for path in z.namelist():
            if path.startswith("report-c4891f/") or path in {"config.json", "environment.json"}:
                # Git can convert LF to CRLF on Windows.
                local = (RUN / path.split("/")[-1]).read_bytes()
                raw = z.read(path)
                require(local == raw or (not path.endswith(".png") and
                        local.replace(b"\r\n", b"\n") == raw.replace(b"\r\n", b"\n")), path)
        for f in FOLDS:
            manifest = "splits/" + f + ".json"
            require(digest(z.read(manifest)) == cfg["splits"][f], f)
            parts = json.loads(z.read(manifest))["splits"]
            require(parts == json.loads((ROOT / manifest).read_bytes())["splits"], f)
            train = "train/" + f + "/fine-tune/"
            require(json.loads(z.read(train + "used_ids.json")) == parts, f)
            s = json.loads(z.read(train + "summary.json"))
            groups = s["optimizer_groups"]
            require(groups["bert"]["lr"] == 1e-5 and groups["bilstm_fc"]["lr"] == 5e-5
                    and s["split_manifest_sha256"] == cfg["splits"][f]
                    and not s["test_evaluated"] and len(s["epochs"]) == 10, f)
            best = max(s["epochs"], key=lambda e: checkpoint_key(e["validation"], e["epoch"], "macro-f1"))
            fold = next(r for r in folds if r["model"] == NEW and r["fold"] == f)
            require(best["epoch"] == s["selected_epoch"] == float(fold["epoch"]), f)
            test = json.loads(z.read("test/" + f + "/fine-tune/test_predictions.json"))
            actual = [(r["id"], float(r["p_correct"])) for r in rows if r["fold"] == f and r["model"] == NEW]
            require(actual == [(r["id"], r["score"]) for r in test], f)
    large = read_csv(ROOT.parents[1] / "large/results/kaggle_20261223_4c78709c/comparison.csv")
    for r in read_csv(PAPER):
        if r["source"] != "NT521":
            continue
        if r["dataset"] == "Small":
            scores = [means[r["model"]][k+"_mean"] for k in FIELDS]
        else:
            row = next(x for x in large if x["model"] == r["model"] and x["split"] == "test")
            scores = [row[k] for k in FIELDS]
        for k, v in zip(FIELDS, scores):
            require(r[k+"_pct"] == f"{100*float(v):.2f}", f"Sai {k} trong bảng đối chiếu")
    print("OK · 5 bộ chia · 20 lượt · 4.732 dự đoán · 152 lỗi gốc · bảng đối chiếu")
    print(changes)
    return rows


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Compute 95%% intervals with NumPy")
    options = parser.parse_args()
    predictions = verify()
    if options.bootstrap:
        for model in MODELS:
            lo, hi = accuracy_interval(predictions, model)
            print(f"Accuracy vs {model} (pp): [{lo:.2f}, {hi:.2f}]")
