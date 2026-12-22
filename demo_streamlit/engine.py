"""Local CPU inference. Never execute text entered by the reviewer."""
import csv
import gc
import hashlib
import json
import math
import os
import sys
import threading
import time
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from experiments.week_1_2.data import load_examples, load_split
from experiments.week_1_2.metrics import evaluate

RUN = ROOT / "experiments/finetune_fix/results/kaggle_20261217_074726_791595"
MODELS = {"fine-tune": "Fine-tune", "frozen": "Frozen"}
ALL = {**MODELS, "baseline": "TF-IDF + LR"}
EPOCHS = {"fine-tune": 3, "frozen": 10}
CASES = {
    "small-00453": "A · Vị trí cuối dòng",
    "small-00809": "B · Vị trí cuối dòng",
    "small-01009": "C · Sao chép đối tượng",
    "small-00536": "D · Vẽ biểu đồ",
    "small-00009": "E · Tìm nghiệm",
}
MAX_CHARS = 30000


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def test_data():
    examples = load_examples()
    ids = load_split(examples)["test"]
    if len(ids) != 177 or not set(CASES).issubset(ids):
        raise ValueError("Cần đúng bộ chia Small gồm 177 mẫu test.")
    return {k: examples[k] for k in ids}


def benchmark(data):
    """Aligned predictions of the three archived runs. No online scores here."""
    out = {}
    for mode in ALL:
        base = RUN / "full" / mode
        if mode == "baseline":
            with (base / "baseline_predictions.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
        else:
            rows = read_json(base / "test_predictions.json")
        by_id = {r["id"]: r for r in rows}
        if len(rows) != len(data) or set(by_id) != set(data):
            raise ValueError("Danh sách ID dự đoán không khớp với tập test.")
        scores = {k: float(by_id[k]["score"]) for k in data}
        if any(int(by_id[k]["label"]) != d.label or
               int(by_id[k]["prediction"]) != int(scores[k] >= .5) for k, d in data.items()):
            raise ValueError("Tệp dự đoán có nhãn hoặc ngưỡng không khớp.")
        labels = [d.label for d in data.values()]
        metrics = evaluate(labels, scores.values(), positive_label=0)
        # Overfitting is positive. Equal scores must change coordinates together.
        total_pos = labels.count(0)
        total_neg = len(data) - total_pos
        tp = fp = 0
        curve = [(0., 0.)]
        for _, group in groupby(sorted(scores, key=scores.get), key=scores.get):
            for k in group:
                tp += int(data[k].label == 0)
                fp += int(data[k].label == 1)
            curve.append((fp / total_neg, tp / total_pos))
        area = sum((x2-x1)*(y1+y2)/2 for (x1,y1),(x2,y2) in zip(curve,curve[1:]))
        if abs(area - metrics["roc_auc"]) > 1e-8:
            raise ValueError("Diện tích đường ROC chưa khớp.")
        out[mode] = dict(metrics=metrics, curve=curve, scores=scores)
    return out


def checkpoint(mode):
    spec = read_json(RUN / "checkpoint_backup.json")["checkpoints"][mode]
    path = Path(os.environ["APPT_CHECKPOINT_DIR"]) / mode / "best.pt" if os.getenv("APPT_CHECKPOINT_DIR") else Path(spec["path"])
    return path, spec


def validate_pair(before, after):
    if not before.strip() or not after.strip():
        raise ValueError("Hãy nhập cả hai đoạn mã trước và sau khi vá.")
    if before.strip() == after.strip():
        raise ValueError("Hai đoạn mã giống nhau. Hãy sửa ít nhất một chi tiết trong bản vá.")
    if max(len(before),len(after)) > MAX_CHARS:
        raise ValueError("Mỗi đoạn mã cần ngắn hơn 30.001 ký tự.")


class Reviewer:
    """Serialize inference and hook registration. Keep only one model resident."""
    def __init__(self):
        self.lock = threading.RLock()
        self.mode = self.bundle = self.signature = None
        self.checked = set()

    def load(self, mode):
        from experiments.week_1_2.pilot import load_checkpoint
        import torch
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        path, spec = checkpoint(mode)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint {MODELS[mode]}. Kiểm tra APPT_CHECKPOINT_DIR.")
        stat = path.stat()
        signature = (mode, path, stat.st_size, stat.st_mtime_ns, spec["sha256"])
        if self.bundle is not None and signature == self.signature:
            return self.bundle
        if signature not in self.checked:
            h = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(1024*1024), b""):
                    h.update(block)
            if h.hexdigest().lower() != spec["sha256"].lower():
                raise ValueError("Checkpoint khác bản đã xác minh. Dừng nạp trọng số.")
            self.checked.add(signature)
        self.bundle = self.signature = self.mode = None
        gc.collect()
        model, tok, meta = load_checkpoint(path, "cpu")
        if (meta["mode"] != mode or meta["epoch"] != EPOCHS[mode] or
            meta["max_length"] != 512 or model.sequence_pooling != "packed_last" or
            model.splicingMethod != "cat"):
            raise ValueError("Cấu hình checkpoint chưa khớp lượt Kaggle 17/12.")
        self.bundle, self.mode, self.signature = (model.eval(), tok, meta), mode, signature
        return self.bundle

    def predict(self, mode, before, after):
        validate_pair(before, after)
        with self.lock:
            return self._run(mode, before, after)

    def _run(self, mode, before, after):
        start = time.perf_counter()
        model, tok, meta = self.load(mode)
        import torch
        from experiments.week_1_2.pilot import encode_pairs
        limit = meta["max_length"]
        inputs = encode_pairs(tok, [(before, after)], limit)
        info = []
        for text, ids, mask in [(before,*inputs[:2]), (after,*inputs[2:])]:
            orig = tok(text, verbose=False)["input_ids"]
            info.append({"raw":len(orig), "kept":int(mask.sum()), "ids":ids[0].tolist(),
                         "tokens":tok.convert_ids_to_tokens(ids[0].tolist()), "mask":mask[0].tolist()})
        trace = {"bert":[], "embedding":[]}
        def encoder_hook(m, x, y):
            trace["bert"].append(list(y[0].shape))
            trace["embedding"].append(y[0][0,0,:8].tolist())
        def recurrent_hook(m, x, y):
            trace["packed"] = list(x[0].data.shape)
            trace["hidden"] = list(y[1][0].shape)
        def head_hook(m, x, y):
            trace["head"] = list(x[0].shape)
            trace["features"] = x[0][0,:8].tolist()
            trace["out"] = list(y.shape)
        hooks = []
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                for mod, hook in ((model.bert,encoder_hook),(model.lstm,recurrent_hook),(model.fc,head_hook)):
                    hooks.append(mod.register_forward_hook(hook))
                z = model(*inputs)
                score = float(z.sigmoid().item())
        finally:
            for hook in hooks:
                hook.remove()
        end = time.perf_counter()
        if not math.isfinite(score) or not math.isfinite(z.item()):
            raise ValueError("Điểm mô hình không hợp lệ.")
        return {"mode": mode, "epoch":meta["epoch"], "score":score, "prediction":int(score>=.5),
                "logit":float(z.item()), "trace":trace, "tokens":info, "seconds":end-start,
                "forward_ms":round(1000*(end-t0)), "trainable":sum(p.numel() for p in model.parameters() if p.requires_grad),
                "total":sum(p.numel() for p in model.parameters())}
