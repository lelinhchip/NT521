"""Kiểm tra dữ liệu APPT đã khóa và tỷ lệ cắt token mà không sửa bất kỳ mẫu nào."""
import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from transformers import AutoTokenizer
from experiments.week_1_2.data import load_examples, load_split

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    examples = load_examples()
    splits = load_split(examples)
    tok = AutoTokenizer.from_pretrained(args.encoder, local_files_only=True)
    normalize = lambda s: " ".join(s.split())
    pairs = defaultdict(list)
    for row in examples.values():
        pairs[(normalize(row.buggy), normalize(row.fixed))].append(row)
    exact = Counter((r.buggy, r.fixed) for r in examples.values())
    snippets = {k: {normalize(s) for i in ids for s in (examples[i].buggy, examples[i].fixed)} for k, ids in splits.items()}
    overlap = {a+"-"+b: len(snippets[a] & snippets[b]) for a,b in combinations(splits,2)}
    assert not any(overlap.values())
    report = {"n":len(examples), "labels":dict(Counter(r.label for r in examples.values())),
              "exact_duplicate_rows":len(examples)-len(exact),
              "normalized_duplicate_rows":len(examples)-len(pairs),
              "conflicting_labels":[[r.id for r in rs] for rs in pairs.values() if len({r.label for r in rs})>1],
              "normalized_duplicate_groups":[[r.id for r in rs] for rs in pairs.values() if len(rs)>1],
              "identical_before_after":[r.id for r in examples.values() if normalize(r.buggy)==normalize(r.fixed)],
              "cross_split_normalized_snippet_overlap":overlap,
              "limitation":"No bug/project IDs; semantic or same-bug leakage not ruled out.", "truncation":{}}
    for name, ids in {**splits,"all":list(examples)}.items():
        rows=[examples[i] for i in ids]
        before=[len(x) for x in tok([r.buggy for r in rows],verbose=False)["input_ids"]]
        after=[len(x) for x in tok([r.fixed for r in rows],verbose=False)["input_ids"]]
        report["truncation"][name]={"n":len(rows),"max_before":max(before),"max_after":max(after),"limits":{}}
        for limit in (64,128,256,512):
            n=sum(max(a,b)>limit for a,b in zip(before,after))
            report["truncation"][name]["limits"][str(limit)]={"before":sum(a>limit for a in before),"after":sum(b>limit for b in after),"either":n,"fraction":n/len(rows)}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
