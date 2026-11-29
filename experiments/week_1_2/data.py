"""Nạp bộ dữ liệu APPT Small đã cố định phiên bản và tái tạo bộ chia tuần 1–2."""

import argparse
import csv
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("dataset/Small/data_code.pkl")
SOURCE_SHA256 = "67aa5e8c3810269ed244ba3c5463de2b6ec6634f3c6cf7efb167dd46255ace31"
MANIFEST = Path(__file__).with_name("split.json")
SEED = 42
TARGET = {"train": 70, "val": 15, "test": 15}
GROUPING = "connected components of equal whitespace-normalized snippets in either input field"


@dataclass(frozen=True)
class Example:
    id: str
    buggy: str
    fixed: str
    label: int
    group_id: str


def _group_roots(buggy, fixed):
    parents = list(range(len(buggy)))
    snippet_owner = {}

    def find(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, pair in enumerate(zip(buggy, fixed, strict=True)):
        for snippet in pair:
            normalized = " ".join(snippet.split())
            owner = snippet_owner.setdefault(normalized, index)
            current_root, owner_root = find(index), find(owner)
            parents[max(current_root, owner_root)] = min(current_root, owner_root)

    return [find(index) for index in range(len(parents))]


def load_examples() -> dict[str, Example]:
    """Đọc nội dung và nhãn gốc của mẫu sau khi kiểm tra mã băm file pickle đã cố định."""
    payload = (ROOT / SOURCE).read_bytes()
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Unexpected SHA-256 for {SOURCE}; use the pinned dataset version")

    buggy, fixed, labels = pickle.loads(payload)
    if set(labels) != {0, 1}:
        raise ValueError("Expected APPT labels 0 and 1")

    examples = {}
    groups = _group_roots(buggy, fixed)
    for index, (before, after, label, group) in enumerate(zip(buggy, fixed, labels, groups, strict=True)):
        sample_id = f"small-{index + 1:05d}"
        examples[sample_id] = Example(sample_id, before, after, int(label), f"small-group-{group + 1:05d}")
    return examples


def _split_counts(splits, examples):
    counts = {}
    for partition, ids in splits.items():
        labels = Counter(examples[sample_id].label for sample_id in ids)
        counts[partition] = {
            "rows": len(ids),
            "incorrect_0": labels[0],
            "correct_1": labels[1],
            "groups": len({examples[sample_id].group_id for sample_id in ids}),
        }
    return counts


def _make_split(examples):
    groups = defaultdict(list)
    for example in examples.values():
        groups[example.group_id].append(example)

    labels = Counter(example.label for example in examples.values())
    totals = (len(examples), labels[0], labels[1])
    targets = {name: tuple(size * percent / 100 for size in totals) for name, percent in TARGET.items()}
    counts = {name: (0, 0, 0) for name in TARGET}
    splits = {name: [] for name in TARGET}

    def order(group_id):
        tie_breaker = hashlib.sha256(f"{SEED}:{group_id}".encode("ascii")).digest()
        return (-len(groups[group_id]), tie_breaker)

    for group_id in sorted(groups, key=order):
        group = groups[group_id]
        group_labels = Counter(example.label for example in group)
        increment = (len(group), group_labels[0], group_labels[1])

        def cost_delta(partition):
            return sum(
                ((current + added - target) ** 2 - (current - target) ** 2) / target
                for current, added, target in zip(counts[partition], increment, targets[partition], strict=True)
            )

        chosen = min(TARGET, key=cost_delta)
        splits[chosen].extend(example.id for example in group)
        counts[chosen] = tuple(current + added for current, added in zip(counts[chosen], increment, strict=True))

    return {name: sorted(ids) for name, ids in splits.items()}


def _metadata():
    return {
        "version": 1,
        "source": SOURCE.as_posix(),
        "source_sha256": SOURCE_SHA256,
        "seed": SEED,
        "target_percent": TARGET,
        "grouping": GROUPING,
    }


def load_split(examples: dict[str, Example] | None = None) -> dict[str, list[str]]:
    """Kiểm tra ID đã lưu trong Git và trả về theo tập huấn luyện, xác thực và kiểm thử."""
    examples = load_examples() if examples is None else examples
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if any(manifest.get(key) != value for key, value in _metadata().items()):
        raise ValueError("Split manifest metadata does not match the pinned split configuration")

    splits = manifest["splits"]
    if set(splits) != set(TARGET):
        raise ValueError("Expected train, val, and test partitions")

    seen_ids = set()
    group_partitions = {}
    for partition, ids in splits.items():
        if not ids:
            raise ValueError(f"Empty {partition} partition")
        for sample_id in ids:
            if sample_id not in examples or sample_id in seen_ids:
                raise ValueError(f"Unknown or repeated sample ID: {sample_id}")
            seen_ids.add(sample_id)
            group_id = examples[sample_id].group_id
            if group_partitions.setdefault(group_id, partition) != partition:
                raise ValueError(f"Group {group_id} spans multiple partitions")

    if seen_ids != set(examples):
        raise ValueError("Split does not cover every row in the source dataset")
    if manifest["counts"] != _split_counts(splits, examples):
        raise ValueError("Split counts do not match the locked sample IDs")
    return splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the split manifest")
    parser.add_argument("--export-csv", type=Path, help="Export the verified IDs, partitions and labels")
    args = parser.parse_args()
    examples = load_examples()
    splits = _make_split(examples)
    counts = _split_counts(splits, examples)

    if args.write:
        manifest = {**_metadata(), "counts": counts, "splits": splits}
        MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    if load_split(examples) != splits:
        raise ValueError("Locked split differs from the deterministic split generator")
    if args.export_csv is not None:
        with args.export_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("sample_id", "split", "label"))
            for partition, ids in splits.items():
                name = "validation" if partition == "val" else partition
                writer.writerows((sample_id, name, examples[sample_id].label) for sample_id in ids)
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
