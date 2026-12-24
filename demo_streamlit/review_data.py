"""Join APPT code with held-out predictions. No checkpoint or inference here."""
import csv
import json
from dataclasses import dataclass

import streamlit as st

from engine import ROOT
from experiments.week_1_2.data import Example, load_examples as small_examples
from experiments.large.data import load_examples as large_examples
from experiments.small_cv5.learning_rate import RUN as SMALL_RUN, NEW
from experiments.small_cv5.verify import ROOT as SMALL_BASE

LARGE_RUN = ROOT / "experiments/large_cv5/20261224"
SMALL_NAMES = {
    "tfidf": "TF-IDF + LR", "frozen": "Frozen",
    "fine-tune": "Fine-tune 5e-5", NEW: "Fine-tune 1e-5",
}
MODEL_NAMES = tuple(SMALL_NAMES.values())


@dataclass(frozen=True)
class Review:
    example: Example
    fold: int
    scores: dict[str, float]


@st.cache_resource(show_spinner=False)
def reviews(dataset):
    """Build one read-only index per dataset, shared across Streamlit reruns."""
    if dataset not in ("Small", "Large"):
        raise ValueError(dataset)
    small = dataset == "Small"
    examples = small_examples() if small else large_examples()
    run = SMALL_RUN if small else LARGE_RUN
    index = {}
    for fold in range(1, 6):
        path = SMALL_BASE / "splits" / f"fold-{fold}.json" if small else run / f"fold_{fold}.json"
        split = json.loads(path.read_text(encoding="utf-8-sig"))
        for key in (split["splits"] if small else split)["test"]:
            if key in index or key not in examples:
                raise ValueError(f"ID kiểm thử bị trùng hoặc không tồn tại · {key}")
            index[key] = Review(examples[key], fold, {})
    if index.keys() != examples.keys() or len(index) != (1183 if small else 9939):
        raise ValueError(f"Thiếu bản vá trong 5 fold của {dataset}")

    with (run / "oof_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["id"]
            item = index[key]
            model = SMALL_NAMES[row["model"]] if small else row["model"]
            score = float(row["p_correct" if small else "score"])
            if (model not in MODEL_NAMES or model in item.scores
                    or row["fold"] != (f"fold-{item.fold}" if small else str(item.fold))
                    or int(row["label"]) != item.example.label
                    or not 0 <= score <= 1 or int(row["prediction"]) != int(score >= 0.5)):
                raise ValueError(f"Sai dự đoán hoặc bộ chia · {key} · {model}")
            item.scores[model] = score
    if any(len(item.scores) != len(MODEL_NAMES) for item in index.values()):
        raise ValueError(f"Thiếu dự đoán trong {dataset}")
    return index
