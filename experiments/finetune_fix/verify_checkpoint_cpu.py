"""Nap checkpoint da sao luu va doi chieu vai mau CPU/GPU; khong train hoac cham lai toan bo test."""
import argparse
import gc
import hashlib
import json
import platform
from pathlib import Path

import torch
import transformers
from experiments.week_1_2.data import load_examples, load_split
from experiments.week_1_2.pilot import load_checkpoint, predict_pairs


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--backup-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    examples = load_examples()
    split = load_split(examples)
    ids = [i for label in (0, 1) for i in [x for x in split["test"] if examples[x].label == label][:2]]
    assert len(ids) == 4
    pairs = [(examples[i].buggy, examples[i].fixed) for i in ids]
    receipt = json.loads((args.run_dir/"checkpoint_backup.json").read_text(encoding="utf-8"))
    result = {"scope": "checkpoint reload and four-sample functional consistency per model; not a new benchmark",
              "python": platform.python_version(), "torch": str(torch.__version__),
              "transformers": transformers.__version__, "device": "cpu",
              "tolerance": args.tolerance, "models": {}}
    for mode in ("fine-tune", "frozen"):
        path = args.backup_dir/mode/"best.pt"
        digest = sha256(path)
        assert digest == receipt["checkpoints"][mode]["sha256"], "Checkpoint checksum mismatch"
        expected = {r["id"]: r for r in json.loads((args.run_dir/f"full/{mode}/test_predictions.json").read_text())}
        summary = json.loads((args.run_dir/f"full/{mode}/summary.json").read_text())
        model, tokenizer, metadata = load_checkpoint(path, device="cpu")
        assert metadata["epoch"] == summary["selected_epoch"]
        assert metadata["head"]["sequence_pooling"] == "packed_last"
        probabilities = predict_pairs(model, tokenizer, pairs, metadata["max_length"], torch.device("cpu"))
        checks = []
        for sample_id, probability in zip(ids, probabilities, strict=True):
            saved = expected[sample_id]
            difference = abs(probability-saved["score"])
            assert difference <= args.tolerance, (mode, sample_id, difference)
            assert int(probability >= 0.5) == saved["prediction"]
            checks.append({"id": sample_id, "label": examples[sample_id].label,
                           "prediction": int(probability >= 0.5), "cpu_score_correct": probability,
                           "saved_gpu_score_correct": saved["score"], "absolute_difference": difference})
        result["models"][mode] = {"sha256": digest, "selected_epoch": metadata["epoch"], "checks": checks}
        print(json.dumps({"mode": mode, "passed": len(checks),
                          "max_absolute_difference": max(x["absolute_difference"] for x in checks)}), flush=True)
        del model, tokenizer
        gc.collect()
    result["status"] = "PASS"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("PASS: both saved checkpoints reloaded; 8/8 CPU/GPU predictions match.", flush=True)


if __name__ == "__main__":
    main()
