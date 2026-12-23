"""Chạy TF-IDF + hồi quy logistic L2 bằng NumPy trên bộ chia APPT đã khóa."""

import argparse
import csv
import hashlib
import json
import platform
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .metrics import evaluate


TOKEN_PATTERN = re.compile(r"[A-Za-z_$][\w$]*|\d+|[^\s]")
THRESHOLD = 0.5
POSITIVE_LABEL = 0
MAX_STEPS = 2000
TOLERANCE = 1e-7


def terms(example):
    """Đếm unigram và bigram của mã nguồn riêng cho từng vế trước và sau khi vá."""
    counts = Counter()
    for role, text in enumerate((example.buggy, example.fixed)):
        tokens = TOKEN_PATTERN.findall(text)
        counts.update((role, token) for token in tokens)
        counts.update((role, left, right) for left, right in zip(tokens, tokens[1:]))
    return counts


@dataclass(frozen=True)
class SparseFeatures:
    """Chỉ lưu các giá trị khác 0 và tọa độ tương ứng cho bộ tối ưu."""

    row_indices: np.ndarray
    col_indices: np.ndarray
    weights: np.ndarray
    rows: int
    columns: int

    def predict_logit(self, coefficients):
        return np.bincount(
            self.row_indices, self.weights * coefficients[self.col_indices], minlength=self.rows,
        )

    def transpose_dot(self, residuals):
        return np.bincount(
            self.col_indices, self.weights * residuals[self.row_indices], minlength=self.columns,
        )


def transform(documents, vocabulary, idf):
    rows, columns, values = [], [], []
    for row, document in enumerate(documents):
        present = [(vocabulary[term], count) for term, count in document.items() if term in vocabulary]
        if not present:
            continue
        indices, tf = zip(*present, strict=True)
        weights = np.asarray(tf) * idf[list(indices)]
        weights /= np.linalg.norm(weights)
        rows.extend([row] * len(indices))
        columns.extend(indices)
        values.extend(weights)
    return SparseFeatures(
        np.asarray(rows, dtype=np.int32), np.asarray(columns, dtype=np.int32), np.asarray(values),
        len(documents), len(vocabulary),
    )


def sigmoid(logits):
    return 1 / (1 + np.exp(-np.clip(logits, -500, 500)))


def fit(features, labels):
    """Tối thiểu hóa hàm mất mát logistic trung bình cùng thành phần phạt L2 trên trọng số đặc trưng."""
    l2 = 1 / len(labels)
    # Mỗi đầu vào có chuẩn L2 không quá 1. Khi tính cả hệ số chặn, độ cong của hàm logistic được chặn trên bởi 0,5.
    smoothness = 0.5 + l2
    step = 1 / smoothness
    momentum = (np.sqrt(smoothness) - np.sqrt(l2)) / (np.sqrt(smoothness) + np.sqrt(l2))
    coefficients = np.zeros(features.columns + 1)
    search = coefficients.copy()

    for iteration in range(1, MAX_STEPS + 1):
        residuals = sigmoid(features.predict_logit(search[:-1]) + search[-1]) - labels
        gradient = features.transpose_dot(residuals) / len(labels) + l2 * search[:-1]
        gradient = np.append(gradient, residuals.mean())
        gradient_norm = np.sqrt(np.square(gradient).sum())
        if gradient_norm <= TOLERANCE:
            return search, iteration, float(gradient_norm)

        updated = search - step * gradient
        search = updated + momentum * (updated - coefficients)
        coefficients = updated

    raise RuntimeError(f"Logistic regression failed to converge in {MAX_STEPS} iterations ({gradient_norm=:.3g})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("small", "large"), default="small")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()

    if args.dataset == "large":
        from experiments.large import data
    else:
        from . import data
    examples = data.load_examples()
    splits = data.load_split(examples)
    train = [examples[sample_id] for sample_id in splits["train"]]
    fit_started = time.perf_counter()
    train_terms = [terms(example) for example in train]
    document_frequencies = Counter(term for document in train_terms for term in document)
    vocabulary = {term: index for index, term in enumerate(sorted(document_frequencies))}
    df = np.array([document_frequencies[term] for term in vocabulary])
    idf = np.log((1 + len(train)) / (1 + df)) + 1
    train_matrix = transform(train_terms, vocabulary, idf)
    del train_terms, document_frequencies
    labels = np.asarray([example.label for example in train])
    coefficients, iterations, gradient_norm = fit(train_matrix, labels)
    fit_seconds = time.perf_counter() - fit_started

    rows = []
    metrics = {}
    for split in ("val", "test"):
        members = [examples[sample_id] for sample_id in splits[split]]
        matrix = transform([terms(example) for example in members], vocabulary, idf)
        probabilities = sigmoid(matrix.predict_logit(coefficients[:-1]) + coefficients[-1])
        true_labels = [example.label for example in members]
        metrics[split] = evaluate(true_labels, probabilities, THRESHOLD, positive_label=POSITIVE_LABEL)
        predictions = probabilities >= THRESHOLD
        rows.extend(
            (split, example.id, example.label, int(predicted), float(probability))
            for example, predicted, probability in zip(members, predictions, probabilities, strict=True)
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "baseline_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["split", "id", "label", "prediction", "score"])
        writer.writerows(rows)

    report = {
        "model": "tfidf_logistic_regression_numpy",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "dataset": data.SOURCE.as_posix(),
        "source_sha256": data.SOURCE_SHA256,
        "fold": f"{args.dataset}-grouped-seed{data.SEED}-v1",
        "split_manifest_sha256": hashlib.sha256(data.MANIFEST.read_bytes()).hexdigest(),
        "seed": data.SEED,
        "train_n": len(train),
        "vocabulary_size": len(vocabulary),
        "token_pattern": TOKEN_PATTERN.pattern,
        "ngram_range": [1, 2],
        "document": "role-prefixed before/after n-grams, case-sensitive",
        "tf": "raw counts",
        "idf": "log((1 + train_n) / (1 + train_df)) + 1",
        "norm": "l2 per sample",
        "regularization": "L2: 1 / train_n, intercept exempt",
        "optimizer": "accelerated batch gradient descent",
        "iterations": iterations,
        "max_steps": MAX_STEPS,
        "converged": True,
        "gradient_norm": gradient_norm,
        "tolerance": TOLERANCE,
        "threshold": THRESHOLD,
        "score": "P(correct)",
        "positive_label": POSITIVE_LABEL,
        "positive_class": "overfitting",
        "confusion_labels": [0, 1],
        "fit_seconds": round(fit_seconds, 3),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "metrics": metrics,
    }
    (args.output_dir / "baseline_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n",
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
