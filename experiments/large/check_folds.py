"""Đối chiếu năm fold gốc của APPT Large với tệp đầy đủ, không dùng để fit."""

import argparse
import hashlib
import json
import pickle
import zipfile
from collections import Counter
from pathlib import Path

from .data import HERE, SOURCE, SOURCE_SHA256, load_examples

ZIP_SHA256 = "7cba3a9314343defc86c4141b99cef61bdafc02c0998b78348e5cb798015d9ca"


def verify_archive(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ZIP_SHA256:
        raise ValueError("Unexpected dataset.zip SHA-256")
    hashes = json.loads((HERE / "upstream_sha256.json").read_text(encoding="utf-8"))
    hashes[SOURCE.name] = SOURCE_SHA256
    with zipfile.ZipFile(path) as archive:
        for name, expected in hashes.items():
            if hashlib.sha256(archive.read(f"dataset/Large/{name}")).hexdigest() != expected:
                raise ValueError(f"Archive mismatch for {name}")
    print(f"Verified {len(hashes)} Large files in the authors' archive")


def read_fold(directory, filename, hashes):
    payload = (directory / filename).read_bytes()
    if hashlib.sha256(payload).hexdigest() != hashes[filename]:
        raise ValueError(f"Unexpected SHA-256 for {filename}")
    return Counter(zip(*pickle.loads(payload), strict=True))


def snippets(rows):
    return {" ".join(text.split()) for a, b, _ in rows for text in (a, b)}


def check(directory):
    hashes = json.loads((HERE / "upstream_sha256.json").read_text(encoding="utf-8"))
    source = Counter((r.buggy, r.fixed, r.label) for r in load_examples().values())
    all_tests = Counter()
    report = []
    for index in range(5):
        train = read_fold(directory, f"data_code_train_large_{index}.pkl", hashes)
        test = read_fold(directory, f"data_code_test_large_{index}.pkl", hashes)
        all_tests.update(test)
        report.append({
            "fold": index, "train": train.total(), "test": test.total(),
            "train_plus_test_matches_source": train + test == source,
            "shared_exact_pairs": len({(a, b) for a, b, _ in train} & {(a, b) for a, b, _ in test}),
            "shared_normalized_snippets": len(snippets(train) & snippets(test)),
        })
    return {"folds": report, "combined_tests_match_source": all_tests == source}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Original APPT dataset/Large directory")
    parser.add_argument("--archive", type=Path, help="Optional dataset.zip from the APPT README")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.archive:
        verify_archive(args.archive)
    output = HERE / "upstream_folds.json"
    result = check(args.directory)
    print(json.dumps(result, indent=2))
    if args.write:
        output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    elif result != json.loads(output.read_text(encoding="utf-8")):
        raise ValueError("Upstream fold audit differs from saved results")
