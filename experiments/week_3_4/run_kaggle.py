"""Chạy hai cấu hình APPT trên cùng bộ chia đã khóa bằng GPU Kaggle."""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def run_logged(command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        stream.write("COMMAND: " + " ".join(map(str, command)) + "\n")
        stream.flush()
        with subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
            errors="replace", env={**os.environ, "PYTHONUNBUFFERED":"1"}
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            code = process.wait()
        if code:
            raise SystemExit(f"Run failed ({code}); see {log}. Do not report as completed.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--sequence-pooling", choices=("legacy_last", "packed_last"), default="packed_last")
    parser.add_argument("--checkpoint-metric", choices=("overfitting-f1", "macro-f1"), default="macro-f1")
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 4 <= args.max_length <= 512:
        parser.error("Invalid training configuration.")
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available. Enable GPU in Kaggle and restart session.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    configuration = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "commit": revision, "fold": "small-grouped-seed42-v1", "seed": 42,
        "epochs": args.epochs, "batch_size": args.batch_size,
        "max_length": args.max_length, "learning_rate": args.learning_rate,
        "sequence_pooling": args.sequence_pooling, "checkpoint_metric": args.checkpoint_metric,
        "validation_only": args.validation_only,
        "source_fix_manifest": json.loads((ROOT / ".appt_fix_manifest.json").read_text())
                               if (ROOT / ".appt_fix_manifest.json").exists() else None,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpus": [{"name": torch.cuda.get_device_name(i),
                  "memory_mib": round(torch.cuda.get_device_properties(i).total_memory / 2**20, 2)}
                 for i in range(torch.cuda.device_count())],
        "device": "cuda:0 (single GPU per run)"
    }
    (out / "config.json").write_text(json.dumps(configuration, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(configuration, indent=2), flush=True)
    py = sys.executable
    run_logged([py, "-m", "experiments.week_1_2.data"], out / "split_check.log")
    run_logged([py, "-m", "unittest", "-v", "experiments.week_1_2.test_metrics"], out / "metric_tests.log")
    if not args.validation_only:
        run_logged([py, "-m", "experiments.week_1_2.baseline", "--output-dir", str(out/"baseline")], out/"baseline.log")
    for mode in ("fine-tune", "frozen"):
        run_logged([py, "-u", "experiments/week_1_2/pilot.py", "--mode", mode,
                    "--device", "cuda", "--epochs", str(args.epochs),
                    "--batch-size", str(args.batch_size), "--max-length", str(args.max_length),
                    "--seed", "42", "--learning-rate", str(args.learning_rate),
                    "--sequence-pooling", args.sequence_pooling, "--checkpoint-metric", args.checkpoint_metric,
                    *( ["--validation-only"] if args.validation_only else [] ), "--output-dir", str(out/mode)],
                   out/(mode+".log"))
    if args.validation_only:
        print(f"Validation complete: inspect {out}; test has not been scored.")
        return
    run_logged([py, "-m", "experiments.week_3_4.report",
                "--fine", str(out/"fine-tune"/"test_predictions.json"),
                "--frozen", str(out/"frozen"/"test_predictions.json"),
                "--baseline", str(out/"baseline"/"baseline_predictions.csv"),
                "--output", str(out/"comparison")], out/"comparison.log")
    print(f"Verified results saved under {out}. Retain both best.pt files and logs.")

if __name__ == "__main__":
    main()
