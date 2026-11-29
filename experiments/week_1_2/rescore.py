"""Đánh giá lại checkpoint APPT đã lưu trên các ID xác thực và kiểm thử đã khóa."""

import argparse
import hashlib
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

if __package__:
    from .data import MANIFEST, load_examples, load_split
    from .pilot import load_checkpoint, make_loader, prediction_rows, score, sync, write_json
else:
    from data import MANIFEST, load_examples, load_split
    from pilot import load_checkpoint, make_loader, prediction_rows, score, sync, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if min(args.batch_size, args.torch_threads) < 1:
        parser.error("Batch size and thread count must be positive.")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.torch_threads)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("PyTorch cannot access a CUDA device.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error(f"Output directory must be empty: {args.output_dir}")

    examples = load_examples()
    splits = load_split(examples)
    model, tokenizer, metadata = load_checkpoint(args.checkpoint, device=device)
    if hashlib.sha256(MANIFEST.read_bytes()).hexdigest() != metadata["split_manifest_sha256"]:
        raise ValueError("The checkpoint and current split manifest have different SHA-256 hashes.")

    summary = {
        "checkpoint": args.checkpoint.as_posix(),
        "metadata": metadata,
        "device": str(device),
        "batch_size": args.batch_size,
        "positive_label": 0,
        "positive_class": "overfitting",
        "score": "P(correct)",
        "threshold": 0.5,
        "tie_label": 1,
    }
    loss_function = nn.BCEWithLogitsLoss()
    for split, output_name in (("val", "validation"), ("test", "test")):
        rows = [examples[sample_id] for sample_id in splits[split]]
        loader = make_loader(rows, tokenizer, metadata["max_length"], args.batch_size)
        sync(device)
        started = perf_counter()
        metrics, scores = score(model, loader, loss_function, device)
        sync(device)
        summary[output_name] = {**metrics, "seconds": round(perf_counter() - started, 3)}
        write_json(args.output_dir / f"{output_name}_predictions.json", prediction_rows(rows, scores))
    write_json(args.output_dir / "metrics.json", summary)


if __name__ == "__main__":
    main()
