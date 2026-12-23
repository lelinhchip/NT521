"""Train APPT Large on the locked split and score the two selected checkpoints."""
import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
from pathlib import Path
from time import perf_counter

from experiments.week_1_2.metrics import checkpoint_key, diagnostics, evaluate
from . import data

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
MODES = ("frozen", "fine-tune")
METRICS = ("accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy", "roc_auc")
BASELINE = data.HERE / "results"
SPLIT_HASH = "c87955afcf515d15aa90e3da78b764a52ab0b41c6857198924b034ff4b3569fe"
CPU_HASH = "50816934d190831c6a2d56cf9c1ba3ee39fb5b3902db96ab585344aa12f158c1"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_data():
    examples = data.load_examples()
    splits = data.load_split(examples)
    require(sha(data.MANIFEST) == SPLIT_HASH, "Unexpected Large split")
    return {part: [examples[i] for i in ids] for part, ids in splits.items()}


def measure(rows, predictions):
    require([p["id"] for p in predictions] == [r.id for r in rows], "Missing, reordered or repeated IDs")
    labels = [r.label for r in rows]
    scores = [float(p["score"]) for p in predictions]
    require([int(p["label"]) for p in predictions] == labels, "Wrong labels")
    require([int(p["prediction"]) for p in predictions] == [int(s >= 0.5) for s in scores],
            "Prediction threshold mismatch")
    return {**evaluate(labels, scores, positive_label=0), **diagnostics(labels, scores)}


def cpu_predictions(parts):
    path = BASELINE / "baseline_predictions.csv"
    require(sha(path) == CPU_HASH, "CPU prediction file changed")
    meta = read(BASELINE / "baseline_metrics.json")
    require(meta["source_sha256"] == data.SOURCE_SHA256 and meta["split_manifest_sha256"] == SPLIT_HASH
            and meta["train_n"] == len(parts["train"]) and meta["positive_label"] == 0
            and meta["threshold"] == 0.5, "CPU baseline protocol mismatch")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for part in ("val", "test"):
        result[part] = [r for r in rows if r["split"] == part]
        m = measure(parts[part], result[part])
        require(all(m[k] == v for k, v in meta["metrics"][part].items()), "CPU metrics mismatch")
    return result


def configure(device):
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(data.SEED)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Enable a GPU in Kaggle before starting training")
    return torch.device(device)


def train(args, parts):
    import torch
    import transformers
    from experiments.week_1_2 import pilot

    device = configure(args.device)
    cfg = read(args.output / "config.json")
    smoke = cfg["smoke"]
    mode = args.mode
    folder = args.output / mode
    folder.mkdir(exist_ok=False)
    frozen = mode == "frozen"
    head = dict(splicingMethod="cat", no_pretrain=False, freeze_bert=frozen, no_lstm=False,
                hidden_size=256, num_layers=2, dropout=0.5, num_classes=1, sequence_pooling="packed_last")
    require(cfg["bert_revision"] == pilot.BASE_REVISION, "Wrong BERT revision")
    for name, expected in cfg["bert_files"].items():
        require(sha(args.encoder / name) == expected, f"BERT file mismatch: {name}")
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.encoder, local_files_only=True, use_fast=True)
    encoder = transformers.BertModel.from_pretrained(args.encoder, local_files_only=True, use_safetensors=True)
    model = pilot.create_appt(encoder, head).to(device)
    require(all(p.requires_grad != frozen for p in encoder.parameters()), "Wrong BERT freeze state")
    metadata = dict(mode=mode, head=head, max_length=cfg["length"], seed=data.SEED,
                    encoder=pilot.BASE_MODEL, encoder_revision=pilot.BASE_REVISION,
                    encoder_weights_sha256=pilot.BASE_WEIGHTS_SHA256,
                    split_manifest_sha256=SPLIT_HASH, config_sha256=sha(args.output / "config.json"))
    used = {name: parts[name] for name in ("train", "val")}
    if smoke:
        for name, limit in (("train", 8), ("val", 4)):
            by_id = {r.id: r for r in parts[name]}
            used[name] = pilot.choose_examples(by_id, list(by_id), limit, data.SEED)
    pilot.write_json(folder / "used_ids.json", {k: [r.id for r in v] for k, v in used.items()})
    train_loader = pilot.make_loader(used["train"], tokenizer, cfg["length"], cfg["batch"], seed=data.SEED)
    val_loader = pilot.make_loader(used["val"], tokenizer, cfg["length"], cfg["batch"])
    loss = torch.nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"])
    history = []
    best = None
    for epoch in range(1, cfg["epochs"] + 1):
        start = perf_counter()
        train_loss = pilot.train_epoch(model, train_loader, loss, opt, device, frozen)
        metrics, scores = pilot.score(model, val_loader, loss, device)
        record = dict(epoch=epoch, train_bce=train_loss, validation=metrics, seconds=round(perf_counter()-start, 2))
        history.append(record)
        key = checkpoint_key(metrics, epoch, "macro-f1")
        if best is None or key > best:
            best, selected = key, record
            pilot.save_checkpoint(folder / "best.pt", model, tokenizer, {**metadata, "epoch": epoch})
            pilot.write_json(folder / "validation_predictions.json", pilot.prediction_rows(used["val"], scores))
        pilot.write_json(folder / "epochs.json", history)
        print(mode, json.dumps(record), flush=True)
    summary = dict(**metadata, epochs=history, selected_epoch=selected["epoch"],
                   selected_validation=selected["validation"], checkpoint_sha256=sha(folder / "best.pt"),
                   device=str(device), gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
                   torch=str(torch.__version__), transformers=transformers.__version__,
                   python=platform.python_version(), **pilot.vram(device))
    if smoke:
        restored, tok, meta = pilot.load_checkpoint(folder / "best.pt", device=device)
        _, scores = pilot.score(restored, pilot.make_loader(used["val"], tok, cfg["length"], cfg["batch"]), loss, device)
        expected = [r["score"] for r in read(folder / "validation_predictions.json")]
        torch.testing.assert_close(torch.tensor(scores), torch.tensor(expected), atol=1e-5, rtol=1e-5)
    pilot.write_json(folder / "summary.json", summary)


def lock_selection(output, parts):
    cfg = read(output / "config.json")
    require(not cfg["smoke"], "Smoke runs do not score test")
    expected = {part: [r.id for r in parts[part]] for part in ("train", "val")}
    selected = {}
    for mode in MODES:
        folder = output / mode
        s = read(folder / "summary.json")
        require(s["config_sha256"] == sha(output / "config.json") and s["mode"] == mode
                and s["head"]["freeze_bert"] == (mode == "frozen"), f"Wrong configuration for {mode}")
        require(read(folder / "used_ids.json") == expected, "Training or validation IDs changed")
        require([r["epoch"] for r in s["epochs"]] == list(range(1, cfg["epochs"] + 1)), "Incomplete training")
        best = max(s["epochs"], key=lambda e: checkpoint_key(e["validation"], e["epoch"], "macro-f1"))
        val = measure(parts["val"], read(folder / "validation_predictions.json"))
        require(best["epoch"] == s["selected_epoch"] and all(best["validation"][k] == v for k, v in val.items()),
                "Selected epoch or validation scores differ")
        require(not val["single_class_prediction"], f"{mode} predicts one class on validation. Inspect training.")
        require(sha(folder / "best.pt") == s["checkpoint_sha256"], "Checkpoint file changed")
        selected[mode] = {"epoch": best["epoch"], "sha256": s["checkpoint_sha256"]}
    return selected


def score_test(args, parts):
    import torch
    from experiments.week_1_2 import pilot
    device = configure(args.device)
    cfg = read(args.output / "config.json")
    selection = lock_selection(args.output, parts)
    marker = args.output / "selection.json"
    if marker.exists():
        require(read(marker) == selection, "The selected checkpoints changed after test started")
    else:
        pilot.write_json(marker, selection)
    for mode in MODES:
        folder = args.output / mode
        target = folder / "test_predictions.json"
        if target.exists():
            measure(parts["test"], read(target))
            continue
        model, tokenizer, meta = pilot.load_checkpoint(folder / "best.pt", device=device)
        require(meta["epoch"] == selection[mode]["epoch"] and meta["mode"] == mode
                and meta["config_sha256"] == sha(args.output / "config.json"), "Checkpoint metadata mismatch")
        loader = pilot.make_loader(parts["test"], tokenizer, cfg["length"], cfg["batch"])
        _, scores = pilot.score(model, loader, torch.nn.BCEWithLogitsLoss(), device)
        pilot.write_json(target, pilot.prediction_rows(parts["test"], scores))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(output, parts, cpu):
    results, predictions, matrices = [], [], {}
    for part, filename in (("val", "validation_predictions.json"), ("test", "test_predictions.json")):
        reference = measure(parts[part], cpu[part])
        matrices[part] = {}
        for name in ("tfidf-cpu", *MODES):
            rows = cpu[part] if name == "tfidf-cpu" else read(output / name / filename)
            m = measure(parts[part], rows)
            matrices[part][name] = m["confusion_matrix"]
            results.append(dict(split=part, model=name, n=m["n"], **{k: m[k] for k in METRICS},
                                **{f"delta_{k}_pp": 100*(m[k]-reference[k]) for k in METRICS}))
            predictions.extend(dict(split=part, model=name, id=r["id"], label=r["label"],
                                    score=r["score"], prediction=r["prediction"]) for r in rows)
    write_csv(output / "comparison.csv", results)
    write_csv(output / "predictions.csv", predictions)
    (output / "confusion.json").write_text(json.dumps(matrices, indent=2) + "\n", encoding="utf-8")
    shutil.copyfile(data.MANIFEST, output / "split.json")
    shutil.copyfile(BASELINE / "baseline_metrics.json", output / "baseline_metrics.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("check", "train", "evaluate"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--encoder", type=Path)
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    parts = load_data()
    if args.action == "train":
        if args.encoder is None or args.mode is None:
            p.error("Training needs --encoder and --mode")
        train(args, parts)
    else:
        cpu = cpu_predictions(parts)
        if args.action == "check":
            print("Large and CPU baseline verified", {k: len(v) for k, v in parts.items()})
        else:
            score_test(args, parts)
            compare(args.output, parts, cpu)


if __name__ == "__main__":
    main()
