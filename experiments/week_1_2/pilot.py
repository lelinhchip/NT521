"""Huấn luyện hai cấu hình APPT trên bộ chia tuần 2 đã khóa."""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
import transformers
from tokenizers import Tokenizer
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, BertConfig, BertModel, PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code"))
from Model import Model

if __package__:
    from .data import MANIFEST, load_examples, load_split
    from .metrics import evaluate, diagnostics, checkpoint_key
else:
    from data import MANIFEST, load_examples, load_split
    from metrics import evaluate, diagnostics, checkpoint_key


BASE_MODEL = "google-bert/bert-base-uncased"
BASE_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
BASE_WEIGHTS_SHA256 = "68d45e234eb4a928074dfd868cead0219ab85354cc53d20e772753c6bb9169d3"
CHECKPOINT_VERSION = 1
TOKEN_FIELDS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")


def create_appt(encoder, head_settings):
    config = SimpleNamespace(input_size=encoder.config.hidden_size, **head_settings)
    return Model(config, encoder=encoder)


def encode_texts(tokenizer, texts, max_length):
    all_ids = tokenizer(
        list(texts), return_attention_mask=False, return_token_type_ids=False, verbose=False,
    )["input_ids"]
    padded_ids = []
    attention_masks = []
    head_length = max_length // 2
    tail_length = max_length - head_length
    for ids in all_ids:
        if len(ids) > max_length:
            ids = ids[:head_length] + ids[-tail_length:]
        padding = max_length - len(ids)
        padded_ids.append(ids + [tokenizer.pad_token_id] * padding)
        attention_masks.append([1] * len(ids) + [0] * padding)
    return torch.tensor(padded_ids, dtype=torch.long), torch.tensor(attention_masks, dtype=torch.long)


def encode_pairs(tokenizer, pairs, max_length):
    before, after = zip(*pairs)
    before_ids, before_mask = encode_texts(tokenizer, before, max_length)
    after_ids, after_mask = encode_texts(tokenizer, after, max_length)
    return before_ids, before_mask, after_ids, after_mask


@torch.inference_mode()
def predict_pairs(model, tokenizer, pairs, max_length, device):
    pairs = list(pairs)
    if not pairs:
        return []
    model.eval()
    tensors = encode_pairs(tokenizer, pairs, max_length)
    logits = model(*(tensor.to(device) for tensor in tensors))
    return logits.sigmoid().cpu().tolist()


def save_checkpoint(path, model, tokenizer, metadata):
    tmp_path = path.with_suffix(".pt.tmp")
    checkpoint = {
        "format_version": CHECKPOINT_VERSION,
        "metadata": metadata,
        "encoder_config": model.bert.config.to_dict(),
        "tokenizer_json": tokenizer.backend_tokenizer.to_str(),
        "tokenizer_settings": {
            name: getattr(tokenizer, name) for name in TOKEN_FIELDS if getattr(tokenizer, name) is not None
        },
        "model_state_dict": model.state_dict(),
    }
    try:
        torch.save(checkpoint, tmp_path)
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != CHECKPOINT_VERSION:
        raise ValueError("Unsupported APPT pilot checkpoint version.")
    metadata = checkpoint["metadata"]
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(checkpoint["tokenizer_json"]),
        **checkpoint["tokenizer_settings"],
    )
    encoder = BertModel(BertConfig.from_dict(checkpoint["encoder_config"]))
    model = create_appt(encoder, metadata["head"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, tokenizer, metadata


def choose_examples(examples, ids, limit, seed):
    rows = [examples[sample_id] for sample_id in ids]
    if limit is None or limit >= len(rows):
        return rows
    positives = [row for row in rows if row.label == 1]
    negatives = [row for row in rows if row.label == 0]
    positive_count = max(1, limit - len(negatives), round(limit * len(positives) / len(rows)))
    positive_count = min(limit - 1, len(positives), positive_count)
    rng = random.Random(seed)
    chosen = rng.sample(positives, positive_count) + rng.sample(negatives, limit - positive_count)
    rng.shuffle(chosen)
    return chosen


def make_loader(rows, tokenizer, max_length, batch_size, seed=None):
    inputs = encode_pairs(tokenizer, [(row.buggy, row.fixed) for row in rows], max_length)
    labels = torch.tensor([row.label for row in rows], dtype=torch.float32)
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(TensorDataset(*inputs, labels), batch_size=batch_size, shuffle=seed is not None,
                      generator=generator)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def vram(device):
    if device.type != "cuda":
        return {"peak_cuda_allocated_mib": None, "peak_cuda_reserved_mib": None}
    return {
        "peak_cuda_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 2),
        "peak_cuda_reserved_mib": round(torch.cuda.max_memory_reserved(device) / 2**20, 2),
    }


@torch.inference_mode()
def collect_scores(model, loader, loss_function, device):
    model.eval()
    labels = []
    scores = []
    loss_sum = 0.0
    for *inputs, target in loader:
        target = target.to(device)
        logits = model(*(tensor.to(device) for tensor in inputs))
        loss_sum += loss_function(logits, target).item() * len(target)
        scores.extend(logits.sigmoid().cpu().tolist())
        labels.extend(map(int, target.cpu().tolist()))
    return labels, scores, loss_sum / len(labels)


def score(model, loader, loss_function, device):
    labels, scores, bce = collect_scores(model, loader, loss_function, device)
    return {**evaluate(labels, scores, positive_label=0), **diagnostics(labels, scores), "bce": bce}, scores


def prediction_rows(rows, scores):
    return [
        {"id": row.id, "label": row.label, "prediction": int(probability >= 0.5), "score": probability}
        for row, probability in zip(rows, scores, strict=True)
    ]


def train_epoch(model, loader, loss_function, optimizer, device, expected_frozen):
    model.train()
    if expected_frozen:
        model.bert.eval()
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    encoder_parameter = next(model.bert.parameters())
    loss_sum = 0.0
    for step, (*inputs, target) in enumerate(loader):
        target = target.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(*(tensor.to(device) for tensor in inputs))
        loss = loss_function(logits, target)
        loss.backward()
        if step == 0:
            if (encoder_parameter.grad is None) != expected_frozen:
                raise RuntimeError("BERT gradient state does not match the selected configuration.")
            if model.fc.weight.grad is None:
                raise RuntimeError("The APPT classifier did not receive gradients.")
        gradient_norm = nn.utils.clip_grad_norm_(params, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        loss_sum += loss.item() * len(target)
        if step == 0:
            print(json.dumps({"step": 1, "batch_loss": loss.item(),
                              "encoder_gradient_present": encoder_parameter.grad is not None,
                              "classifier_gradient_present": model.fc.weight.grad is not None,
                              "gradient_norm_before_clip": gradient_norm.item()}), flush=True)
        if (step + 1) % 25 == 0:
            print(f"Completed {step + 1}/{len(loader)} training batches", flush=True)
    return loss_sum / len(loader.dataset)


def write_json(path, payload):
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    tmp_path.replace(path)


def run(args):
    start = perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(args.torch_threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty: {args.output_dir}")
    examples = load_examples()
    split = load_split(examples)
    rows = {
        name: choose_examples(examples, ids, args.train_limit if name == "train" else args.eval_limit, args.seed)
        for name, ids in split.items()
    }
    build_started = perf_counter()
    source = str(args.encoder_local_dir) if args.encoder_local_dir else BASE_MODEL
    source_args = {"local_files_only": True} if args.encoder_local_dir else {"revision": BASE_REVISION}
    local_weights_sha256 = None
    if args.encoder_local_dir:
        with (args.encoder_local_dir / "model.safetensors").open("rb") as weights:
            digest = hashlib.sha256()
            for chunk in iter(lambda: weights.read(1024 * 1024), b""):
                digest.update(chunk)
        local_weights_sha256 = digest.hexdigest()
    tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **source_args)
    encoder = BertModel.from_pretrained(source, use_safetensors=True, **source_args)
    if args.max_length > encoder.config.max_position_embeddings:
        raise ValueError("Max token length exceeds the encoder position limit.")
    frozen = args.mode == "frozen"
    head = {
        "splicingMethod": "cat",
        "no_pretrain": False,
        "freeze_bert": frozen,
        "no_lstm": False,
        "hidden_size": 256,
        "num_layers": 2,
        "dropout": 0.5,
        "num_classes": 1,
        "sequence_pooling": args.sequence_pooling,
    }
    model = create_appt(encoder, head).to(device)
    del encoder
    sync(device)
    metadata = {
        "mode": args.mode,
        "head": head,
        "encoder": source,
        "encoder_revision": BASE_REVISION if local_weights_sha256 in (None, BASE_WEIGHTS_SHA256) else None,
        "encoder_weights_sha256": local_weights_sha256 or BASE_WEIGHTS_SHA256,
        "encoding": "head-tail, padded to max_length",
        "max_length": args.max_length,
        "seed": args.seed,
        "split_manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "code_fix_manifest_sha256": hashlib.sha256((Path(__file__).resolve().parents[2] / ".appt_fix_manifest.json").read_bytes()).hexdigest()
                                    if (Path(__file__).resolve().parents[2] / ".appt_fix_manifest.json").exists() else None,
    }
    summary = {
        **metadata,
        "started_utc": started_at,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "host_platform": platform.platform(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "torch_threads": torch.get_num_threads(),
        "model_load_seconds": round(perf_counter() - build_started, 3),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "trainable_encoder_parameters": sum(parameter.numel() for parameter in model.bert.parameters()
                                             if parameter.requires_grad),
    }
    forward_rows = [next(row for row in rows["train"] if row.label == label) for label in (0, 1)]
    forward_inputs = encode_pairs(tokenizer, [(row.buggy, row.fixed) for row in forward_rows], args.max_length)
    model.eval()
    sync(device)
    forward_started = perf_counter()
    with torch.inference_mode():
        logits = model(*(tensor.to(device) for tensor in forward_inputs))
    sync(device)
    if logits.shape != (len(forward_rows),) or not torch.isfinite(logits).all().item():
        raise RuntimeError("APPT forward returned unexpected shape or non-finite logits.")
    summary["forward"] = {
        "ids": [row.id for row in forward_rows],
        "labels": [row.label for row in forward_rows],
        "input_shape": list(forward_inputs[0].shape),
        "logits_shape": list(logits.shape),
        "logits": logits.cpu().tolist(),
        "seconds": round(perf_counter() - forward_started, 3),
    }
    if args.forward_only:
        summary["total_seconds"] = round(perf_counter() - start, 3)
        write_json(args.output_dir / "summary.json", {**summary, **vram(device)})
        return

    summary.update({
        "scope": "full split" if all(len(rows[name]) == len(ids) for name, ids in split.items()) else "limited pilot",
        "split_counts": {name: len(members) for name, members in rows.items()},
        "split_positive_counts": {name: sum(row.label for row in members) for name, members in rows.items()},
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "train_limit": args.train_limit,
        "eval_limit": args.eval_limit,
        "optimizer": "AdamW",
        "learning_rate": args.learning_rate,
        "gradient_clip_norm": 1.0,
        "frozen_bert_eval_mode": frozen,
        "metrics_positive_label": 0,
        "checkpoint_rule": f"maximum validation {args.checkpoint_metric}; minimum validation BCE; earliest epoch",
        "epochs": [],
    })
    write_json(args.output_dir / "used_ids.json", {name: [row.id for row in members] for name, members in rows.items()})
    encoding_started = perf_counter()
    train_loader = make_loader(rows["train"], tokenizer, args.max_length, args.batch_size, seed=args.seed)
    val_loader = make_loader(rows["val"], tokenizer, args.max_length, args.batch_size)
    test_loader = None if args.validation_only else make_loader(rows["test"], tokenizer, args.max_length, args.batch_size)
    summary["tokenization_seconds"] = round(perf_counter() - encoding_started, 3)

    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad],
                                  lr=args.learning_rate)
    checkpoint_path = args.output_dir / "best.pt"
    best = None
    sync(device)
    training_started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started = perf_counter()
        train_bce = train_epoch(model, train_loader, loss_function, optimizer, device, frozen)
        sync(device)
        train_seconds = perf_counter() - epoch_started
        validation_started = perf_counter()
        validation, validation_scores = score(model, val_loader, loss_function, device)
        sync(device)
        result = {"epoch": epoch, "train_bce": train_bce, "validation": validation,
                  "train_seconds": round(train_seconds, 3),
                  "validation_seconds": round(perf_counter() - validation_started, 3)}
        summary["epochs"].append(result)
        key = checkpoint_key(validation, epoch, args.checkpoint_metric)
        if best is None or key > best:
            best = key
            summary["selected_epoch"] = epoch
            summary["selected_validation"] = validation
            save_checkpoint(checkpoint_path, model, tokenizer, {**metadata, "epoch": epoch})
            write_json(args.output_dir / "validation_predictions.json", prediction_rows(rows["val"], validation_scores))
        if validation["single_class_prediction"]:
            print(f"WARNING: epoch {epoch} predicts only one class on validation", flush=True)
        print(json.dumps(result, allow_nan=False), flush=True)
        write_json(args.output_dir / "progress.json", {**summary, **vram(device)})
    summary["training_validation_checkpoint_seconds"] = round(perf_counter() - training_started, 3)
    summary.update(vram(device))

    if args.validation_only:
        summary["test_evaluated"] = False
        summary["total_seconds"] = round(perf_counter() - start, 3)
        write_json(args.output_dir / "summary.json", summary)
        (args.output_dir / "progress.json").unlink()
        return

    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model, _, checkpoint_metadata = load_checkpoint(checkpoint_path, device=device)
    test_started = perf_counter()
    test, scores = score(model, test_loader, loss_function, device)
    sync(device)
    summary["selected_epoch"] = checkpoint_metadata["epoch"]
    summary["test"] = test
    summary["test_evaluated"] = True
    summary["test_seconds"] = round(perf_counter() - test_started, 3)
    summary["total_seconds"] = round(perf_counter() - start, 3)
    write_json(args.output_dir / "test_predictions.json", prediction_rows(rows["test"], scores))
    write_json(args.output_dir / "summary.json", summary)
    (args.output_dir / "progress.json").unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("fine-tune", "frozen"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--sequence-pooling", choices=("legacy_last", "packed_last"), default="packed_last")
    parser.add_argument("--checkpoint-metric", choices=("overfitting-f1", "macro-f1"), default="macro-f1")
    parser.add_argument("--validation-only", action="store_true", help="Select checkpoint on validation without scoring test.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--forward-only", action="store_true")
    parser.add_argument("--encoder-local-dir", type=Path, help="Local BertModel and tokenizer, e.g. a verified snapshot.")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.torch_threads) < 1 or not 0 < args.learning_rate < math.inf:
        parser.error("Epochs, batch size, thread count and learning rate must be positive.")
    if not 4 <= args.max_length <= 512:
        parser.error("Max length must be between 4 and 512 tokens.")
    if any(limit is not None and limit < 2 for limit in (args.train_limit, args.eval_limit)):
        parser.error("Row limits must be at least 2 to include both labels.")
    run(args)


if __name__ == "__main__":
    main()
