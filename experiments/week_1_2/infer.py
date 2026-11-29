"""Phân loại một cặp mã nguồn trước và sau khi vá bằng checkpoint chạy thử APPT."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--id", help="Stable example ID from the locked Small split")
    source.add_argument("--buggy-file", type=Path, help="UTF-8 file with the original code")
    parser.add_argument("--fixed-file", type=Path, help="UTF-8 file with the patched code")
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")
    if (args.buggy_file is None) != (args.fixed_file is None):
        parser.error("provide both --buggy-file and --fixed-file, or use --id alone")

    result = {}
    if args.id is not None:
        from data import load_examples

        example = load_examples().get(args.id)
        if example is None:
            parser.error(f"unknown Small example ID: {args.id}")
        pair = (example.buggy, example.fixed)
        result.update(id=args.id, true_label=example.label)
    else:
        try:
            pair = tuple(path.read_text(encoding="utf-8") for path in (args.buggy_file, args.fixed_file))
        except (OSError, UnicodeError) as error:
            parser.error(str(error))

    from pilot import load_checkpoint, predict_pairs

    model, tokenizer, metadata = load_checkpoint(args.checkpoint, device=args.device)
    score, = predict_pairs(model, tokenizer, [pair], metadata["max_length"], args.device)
    label = int(score >= 0.5)
    result.update(
        mode=metadata["mode"],
        checkpoint=args.checkpoint.as_posix(),
        checkpoint_loaded=True,
        checkpoint_epoch=metadata.get("epoch"),
        score_correct=score,
        score_overfitting=1.0 - score,
        predicted_label=label,
        predicted_class="correct" if label else "overfitting",
        threshold=0.5,
        device=args.device,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
