"""Tính lại chỉ số từ dự đoán thực tế trên tập kiểm thử và xuất các trường hợp sai."""
import argparse
import csv
import json
from pathlib import Path
from experiments.week_1_2.data import load_examples, load_split
from experiments.week_1_2.compare_results import evaluate_predictions, load_predictions

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--fine",type=Path,required=True)
    p.add_argument("--frozen",type=Path,required=True)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    examples=load_examples()
    split=load_split(examples)
    expected={i:examples[i].label for i in split["test"]}
    results={}
    predictions={}
    for name,path in (("baseline",args.baseline),("fine-tune",args.fine),("frozen",args.frozen)):
        results[name]=evaluate_predictions(path,expected)
        predictions[name]={r["id"]:r for r in load_predictions(path)}
        if name!="baseline":
            used=json.loads(path.with_name("used_ids.json").read_text())
            assert all(set(used[k])==set(v) and len(used[k])==len(v) for k,v in split.items())
            summary=json.loads(path.with_name("summary.json").read_text())
            results[name]["run"]={k:summary.get(k) for k in ("device_name","epochs_requested","selected_epoch","max_length","batch_size","seed","peak_cuda_allocated_mib","total_seconds","split_manifest_sha256")}
            for k,v in summary["test"].items():
                if k in results[name]:
                    actual=results[name][k]
                    assert abs(actual-v)<1e-8 if isinstance(v,(int,float)) else actual==v, (name,k)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"metrics.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
    with (args.output/"comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["model","accuracy","precision","recall","f1","roc_auc","confusion_matrix"])
        for n,r in results.items(): w.writerow([n,*[r[k] for k in ("accuracy","precision","recall","f1","roc_auc","confusion_matrix")]])
    with (args.output/"error_cases.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["id","label","baseline_prediction","fine_prediction","frozen_prediction","baseline_score_correct","fine_score_correct","frozen_score_correct","buggy","fixed"])
        for i,y in expected.items():
            rows=[predictions[n][i] for n in ("baseline","fine-tune","frozen")]
            if any(int(r["prediction"])!=y for r in rows):
                w.writerow([i,y,*[r["prediction"] for r in rows],*[r["score"] for r in rows],examples[i].buggy,examples[i].fixed])
    print(json.dumps(results,indent=2))
if __name__=="__main__":
    main()
