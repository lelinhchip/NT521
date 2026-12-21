"""Kiểm tra khả năng học trên 16 mẫu TRAIN; không đánh giá validation/test."""
import argparse
import json
import os
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer, BertModel

from experiments.week_1_2.data import load_examples, load_split
from experiments.week_1_2.pilot import (BASE_MODEL, BASE_REVISION, create_appt, make_loader,
                                      score, train_epoch, write_json)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--max-length', type=int, default=512)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--encoder-local-dir', type=Path)
    args = p.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not 4 <= args.max_length <= 512 or not 0 < args.learning_rate < float('inf'):
        p.error('Invalid training arguments')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable; enable GPU in Kaggle')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    examples = load_examples()
    train_ids = load_split(examples)['train']
    rows, groups, counts = [], set(), {0: 0, 1: 0}
    for sample_id in train_ids:
        row = examples[sample_id]
        if counts[row.label] < 8 and row.group_id not in groups:
            rows.append(row)
            groups.add(row.group_id)
            counts[row.label] += 1
        if len(rows) == 16:
            break
    if counts != {0: 8, 1: 8}:
        raise RuntimeError('Expected 8 training samples per class')
    source = str(args.encoder_local_dir) if args.encoder_local_dir else BASE_MODEL
    source_args = {'local_files_only': True} if args.encoder_local_dir else {'revision': BASE_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, **source_args)
    encoder = BertModel.from_pretrained(source, use_safetensors=True, **source_args)
    head = dict(splicingMethod='cat', no_pretrain=False, freeze_bert=False, no_lstm=False,
                hidden_size=256, num_layers=2, dropout=0.5, num_classes=1, sequence_pooling='packed_last')
    model = create_appt(encoder, head).to(device)
    train = make_loader(rows, tokenizer, args.max_length, args.batch_size, seed=42)
    probe = make_loader(rows, tokenizer, args.max_length, args.batch_size)
    loss = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    initial, _ = score(model, probe, loss, device)
    result = {'scope': 'TRAIN ONLY: memorization diagnostic, not generalization',
              'ids': [r.id for r in rows], 'seed': 42, 'learning_rate': args.learning_rate,
              'max_length': args.max_length, 'batch_size': args.batch_size,
              'initial': initial, 'epochs': [], 'status': 'FAIL'}
    for epoch in range(1, args.epochs + 1):
        train_epoch(model, train, loss, optimizer, device, expected_frozen=False)
        fit, _ = score(model, probe, loss, device)
        result['epochs'].append({'epoch': epoch, **fit})
        print(json.dumps({'epoch': epoch, **fit}), flush=True)
        passed = fit['accuracy'] >= 0.95 and not fit['single_class_prediction'] and fit['bce'] < initial['bce'] * 0.8
        result['status'] = 'PASS' if passed else 'FAIL'
        write_json(args.output_dir / 'overfit_check.json', result)
        if passed:
            print('PASS: learned both classes on 16 TRAIN samples. This is not test accuracy.', flush=True)
            return
    raise SystemExit('FAIL: tiny TRAIN set was not learned; inspect overfit_check.json before a full run.')


if __name__ == '__main__':
    main()
