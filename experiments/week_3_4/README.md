# APPT — Week 3–4 handoff
Worktree: F:/NT521-w3-w4. Branch: research/appt-w3-w4. Keep main unchanged.

## Verified work
- Data audit: results/data_audit.json; 1183 rows, 6 exact duplicate rows, 13 normalized duplicate rows, no normalized snippet overlap across locked partitions. Bug-level leakage cannot be excluded.
- Truncation at 64/128/256/512 tokens: 944/310/86/17 pairs respectively.
- Pilot comparison: results/pilot_gpu_verified/metrics.json, comparison.csv, error_cases.csv, confusion.svg, roc.svg. Baseline CPU; APPT predictions from previous T4 one-epoch runs.
- Demo: results/demo_cpu_pilot.json from actual CPU fine-tune epoch-1 checkpoint. Not a new GPU result.
- Kaggle screenshots supplied on 2026-11-29 show Python 3.13.16, torch 2.11.0+cu130, transformers 4.55.4, numpy 2.1.3, tokenizers 0.21.4, two T4 GPUs and successful fine-tune smoke (16 train, 8 validation, 8 test, 512 tokens, batch 4, one epoch).
- Local desktop has CPU PyTorch only; no Kaggle API credentials or verified browser-control connection. Full GPU results have not been retrieved.

## Run on Kaggle
Use the existing Kaggle Python environment (do not install NumPy 1.26.4 on Python 3.13). In the notebook, after checking CUDA and the clean cloned branch:
```python
import sys, subprocess
from datetime import datetime
from pathlib import Path
repo = Path("/kaggle/working/NT521-w34")
run_dir = "/kaggle/working/appt-results-" + datetime.now().strftime("%Y%m%d-%H%M%S")
subprocess.run([sys.executable,"-u","-m","experiments.week_3_4.run_kaggle","--output",run_dir,"--epochs","10","--batch-size","4","--max-length","512"],cwd=repo,check=True)
```
Do not overwrite previous run directories. If an OOM occurs, record the failure, reduce batch size for both APPT modes and rerun under a fresh directory. The runner selects checkpoints with validation F1, not test F1. It uses one GPU at a time. This is a single grouped split, not the paper's five-fold protocol.

## Export charts and demo after successful training
```python
from pathlib import Path
r = Path(run_dir)
subprocess.run([sys.executable,"-m","experiments.week_3_4.charts","--metrics",str(r/"comparison/metrics.json"),"--baseline",str(r/"baseline/baseline_predictions.csv"),"--fine",str(r/"fine-tune/test_predictions.json"),"--frozen",str(r/"frozen/test_predictions.json"),"--output",str(r/"comparison")],cwd=repo,check=True)
for mode in ("fine-tune","frozen"):
    subprocess.run([sys.executable,"-m","experiments.week_3_4.demo","--device","cuda","--checkpoint",str(r/mode/"best.pt"),"--ids","small-00009","small-00010","--output",str(r/mode/"demo.json")],cwd=repo,check=True)
```
If charts.py or demo.py are absent from the Kaggle clone, use git pull --ff-only on the clean branch before running these commands. Save Kaggle outputs or download the artifacts before the session ends. Do not commit large model weights to GitHub. Retain checkpoints in a controlled artifact store; commit metrics, logs, prediction files, configuration and links only.

## Local demo
```powershell
Set-Location F:/NT521-w3-w4
& F:/APPT/.venv/Scripts/python.exe -m experiments.week_3_4.demo --checkpoint F:/APPT/experiments/week_1_2/runs/fine-tune/best.pt --ids small-00009 small-00010
```
Omit --ids to enter interactive ID selection. The checkpoint must be trusted. Labels: 0=overfitting, 1=correct. Score is P(correct); it is not a formal proof of patch correctness.

## Final handoff (2026-11-29)
See [HANDOFF_20261129.md](HANDOFF_20261129.md) for verified local GPU-trained checkpoint backup and CPU demo. The earlier pending-backup status has been resolved.
