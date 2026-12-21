"""Chấm test một lần sau khi khóa cấu hình bằng validation."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn
from experiments.week_1_2.data import MANIFEST, load_examples, load_split
from experiments.week_1_2.pilot import load_checkpoint, make_loader, prediction_rows, score, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = p.parse_args()
    if args.batch_size < 1:
        p.error('Batch size must be positive')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    summaries = {}
    for mode in ('fine-tune', 'frozen'):
        directory = args.run_dir / mode
        s = json.loads((directory / 'summary.json').read_text())
        if s.get('test_evaluated') or (directory / 'test_predictions.json').exists():
            p.error(f'{mode}: test already evaluated; retain existing results')
        if s['scope'] != 'full split' or s['selected_validation']['single_class_prediction']:
            p.error(f'{mode}: incomplete run or selected validation predicts one class; diagnose before test')
        if s['split_manifest_sha256'] != hashlib.sha256(MANIFEST.read_bytes()).hexdigest():
            p.error('Split checksum mismatch')
        summaries[mode] = s
    # Mark before scoring: an interrupted test evaluation must not silently restart.
    marker = args.run_dir / 'test_evaluation_started.json'
    with marker.open('x') as stream:
        json.dump({'selection': 'configuration locked on validation', 'status': 'started'}, stream)
    examples = load_examples()
    split = load_split(examples)
    rows = [examples[i] for i in split['test']]
    for mode, s in summaries.items():
        directory = args.run_dir / mode
        model, tokenizer, metadata = load_checkpoint(directory / 'best.pt', device=args.device)
        loader = make_loader(rows, tokenizer, metadata['max_length'], args.batch_size)
        metrics, scores = score(model, loader, nn.BCEWithLogitsLoss(), torch.device(args.device))
        write_json(directory / 'test_predictions.json', prediction_rows(rows, scores))
        write_json(directory / 'summary.json', {**s, 'test_evaluated': True, 'test': metrics})
        del model
        if args.device == 'cuda':
            torch.cuda.empty_cache()
    py = sys.executable
    subprocess.run([py, '-m', 'experiments.week_1_2.baseline', '--output-dir', str(args.run_dir / 'baseline')], check=True)
    subprocess.run([py, '-m', 'experiments.week_3_4.report',
                    '--fine', str(args.run_dir / 'fine-tune/test_predictions.json'),
                    '--frozen', str(args.run_dir / 'frozen/test_predictions.json'),
                    '--baseline', str(args.run_dir / 'baseline/baseline_predictions.csv'),
                    '--output', str(args.run_dir / 'comparison')], check=True)
    write_json(marker, {'selection': 'configuration locked on validation', 'status': 'complete'})


if __name__ == '__main__':
    main()
