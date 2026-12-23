"""Chuẩn bị và xác minh bộ chia APPT Large theo cùng quy tắc với Small."""

import argparse
import csv
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from itertools import combinations
from numbers import Integral
from pathlib import Path
from statistics import median

from experiments.week_1_2.data import (
    GROUPING, ROOT, SEED, TARGET, Example, _group_roots, _make_split, _split_counts,
)

SOURCE = Path("dataset/Large/data_code_large.pkl")
SOURCE_SHA256 = "8b2c92f2822f886d00e41930d93dbeef757ad0b1cef5bce514251bbe58242d5e"
HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "split.json"


def load_examples():
    payload = (ROOT / SOURCE).read_bytes()
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Unexpected SHA-256 for {SOURCE}")
    buggy, fixed, labels = pickle.loads(payload)
    if not len(buggy) == len(fixed) == len(labels) == 9939:
        raise ValueError("Expected 9,939 aligned rows")
    for i, (before, after, label) in enumerate(zip(buggy, fixed, labels, strict=True), 1):
        if not all(isinstance(t, str) and t.strip() for t in (before, after)):
            raise ValueError(f"Empty or invalid code at row {i}")
        if not isinstance(label, Integral) or label not in (0, 1):
            raise ValueError(f"Invalid label at row {i}")
    groups = _group_roots(buggy, fixed)
    return {
        f"large-{i+1:05d}": Example(
            f"large-{i+1:05d}", str(buggy[i]), str(fixed[i]), int(labels[i]),
            f"large-group-{group+1:05d}",
        )
        for i, group in enumerate(groups)
    }


def make_manifest(examples):
    splits = _make_split(examples)
    if Counter(i for ids in splits.values() for i in ids) != Counter(examples.keys()):
        raise ValueError("Every source ID must occur exactly once")
    return {
        "version": 1, "source": SOURCE.as_posix(), "source_sha256": SOURCE_SHA256,
        "seed": SEED, "target_percent": TARGET, "grouping": GROUPING,
        "counts": _split_counts(splits, examples), "splits": splits,
    }


def load_split(examples=None):
    examples = load_examples() if examples is None else examples
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest != make_manifest(examples):
        raise ValueError("Large manifest differs from the deterministic split")
    return manifest["splits"]


def audit(examples, splits):
    snippets = {}
    for name, ids in splits.items():
        snippets[name] = {
            " ".join(text.split()) for i in ids
            for text in (examples[i].buggy, examples[i].fixed)
        }
    overlaps = {f"{a}-{b}": len(snippets[a] & snippets[b]) for a, b in combinations(splits, 2)}
    if any(overlaps.values()):
        raise ValueError(f"Shared snippets across partitions: {overlaps}")
    report = {
        "source_sha256": SOURCE_SHA256, "rows": len(examples),
        "labels": dict(sorted(Counter(r.label for r in examples.values()).items())),
        "invalid_labels": 0, "empty_snippets": 0,
        "cross_split_normalized_snippet_overlap": overlaps,
        "train_by_label": {},
    }
    for label in (0, 1):
        rows = [examples[i] for i in splits["train"] if examples[i].label == label]
        report["train_by_label"][str(label)] = {
            "rows": len(rows),
            "median_buggy_chars": median(len(r.buggy) for r in rows),
            "median_fixed_chars": median(len(r.fixed) for r in rows),
            "fixed_shorter": sum(len(r.fixed) < len(r.buggy) for r in rows),
        }
    for mode in ("exact", "normalized"):
        pairs = defaultdict(list)
        unchanged = Counter()
        for row in examples.values():
            a, b = row.buggy, row.fixed
            if mode == "normalized":
                a, b = " ".join(a.split()), " ".join(b.split())
            pairs[a, b].append(row)
            if a == b:
                unchanged[row.label] += 1
        report[mode] = {
            "unique_pairs": len(pairs), "duplicate_rows": len(examples) - len(pairs),
            "identical_before_after_by_label": dict(sorted(unchanged.items())),
            "conflicting_pairs": [
                [r.id for r in rows] for rows in pairs.values() if len({r.label for r in rows}) > 1
            ],
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate split, CSV and audit")
    args = parser.parse_args()
    examples = load_examples()
    manifest = make_manifest(examples)
    splits = manifest["splits"]
    report = audit(examples, splits)
    if args.write:
        for path, obj in ((MANIFEST, manifest), (HERE / "audit.json", report)):
            path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")
        with (HERE / "fold0.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("sample_id", "split", "label"))
            for part, ids in splits.items():
                name = "validation" if part == "val" else part
                writer.writerows((i, name, examples[i].label) for i in ids)
    load_split(examples)
    print(json.dumps(manifest["counts"], indent=2))
    print(report["cross_split_normalized_snippet_overlap"])


if __name__ == "__main__":
    main()
