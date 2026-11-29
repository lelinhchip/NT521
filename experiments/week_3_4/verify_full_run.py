"""Kiểm chứng minh chứng lượt chạy đầy đủ và tạo các bảng phân tích có thể tái lập."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from experiments.week_1_2.data import load_examples, load_split, MANIFEST
from experiments.week_1_2.compare_results import evaluate_predictions, load_predictions

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    args=p.parse_args()
    r=args.run
    read=lambda p:json.loads(p.read_text(encoding="utf-8"))
    config=read(r/"config.json")
    examples=load_examples()
    split=load_split(examples)
    expected={i:examples[i].label for i in split["test"]}
    digest=hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    assert config["epochs"]==10 and config["max_length"]==512 and config["batch_size"]==4 and config["seed"]==42
    original=read(r/"comparison/metrics.json")
    recomputed=read(r/"recomputed/metrics.json")
    assert original==recomputed
    paths={"baseline":r/"baseline/baseline_predictions.csv","fine-tune":r/"fine-tune/test_predictions.json","frozen":r/"frozen/test_predictions.json"}
    by_model={}
    for mode,path in paths.items():
        metrics=evaluate_predictions(path,expected)
        assert all(metrics[k]==recomputed[mode][k] for k in metrics)
        by_model[mode]={x["id"]:x for x in load_predictions(path)}
    assert read(r/"baseline/baseline_metrics.json")["metrics"]["test"]=={k:recomputed["baseline"][k] for k in ("n","accuracy","precision","recall","f1","roc_auc","confusion_matrix")}
    history=[]
    for mode in ("fine-tune","frozen"):
        s=read(r/mode/"summary.json")
        assert s["scope"]=="full split" and s["split_manifest_sha256"]==digest
        assert s["device"].startswith("cuda") and s["cuda_available"]
        assert s["epochs_requested"]==10 and len(s["epochs"])==10
        assert s["max_length"]==512 and s["batch_size"]==4 and s["seed"]==42
        assert s["split_counts"]=={k:len(v) for k,v in split.items()}
        assert read(r/mode/"used_ids.json")==split
        best=max(s["epochs"],key=lambda e:(e["validation"]["f1"],-e["validation"]["bce"],-e["epoch"]))
        assert best["epoch"]==s["selected_epoch"]
        assert (s["trainable_encoder_parameters"]==0)==(mode=="frozen")
        assert s["test"]["n"]==len(expected)
        gradients=[json.loads(line) for line in (r/(mode+".log")).read_text(encoding="utf-8").splitlines() if line.startswith("{") and '"encoder_gradient_present"' in line]
        assert len(gradients)==10 and all(x["classifier_gradient_present"] and x["encoder_gradient_present"]==(mode=="fine-tune") for x in gradients)
        for e in s["epochs"]:
            history.append({"mode":mode,"epoch":e["epoch"],"train_bce":e["train_bce"],"val_bce":e["validation"]["bce"],"val_f1":e["validation"]["f1"],"val_auc":e["validation"]["roc_auc"],"selected":e["epoch"]==s["selected_epoch"]})
    out=r/"recomputed"
    with (out/"epoch_history.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    cases=[]
    for i,y in expected.items():
        b,t,z=(by_model[m][i] for m in paths)
        wrong=[m for m in paths if int(by_model[m][i]["prediction"])!=y]
        if wrong:
            cases.append({"id":i,"true_label":y,"wrong_models":";".join(wrong),"fine_score":float(t["score"]),"frozen_score":float(z["score"]),"baseline_score":float(b["score"])})
    strata=Counter((x["true_label"],x["wrong_models"]) for x in cases)
    # Chọn tối đa 12 mẫu đại diện theo nhóm lỗi quan sát được; không chọn mô hình dựa trên tập kiểm thử.
    buckets={}
    for x in cases:
        buckets.setdefault((x["true_label"],x["wrong_models"]),[]).append(x)
    sample=[]
    while len(sample)<12 and any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key] and len(sample)<12: sample.append(buckets[key].pop(0))
    with (out/"representative_errors.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(sample[0])+["buggy","fixed"]);w.writeheader()
        for x in sample:w.writerow({**x,"buggy":examples[x["id"]].buggy,"fixed":examples[x["id"]].fixed})
    report={"status":"PASS","dataset":"APPT Small","split_sha256":digest,"test_rows":len(expected),"epochs_verified_per_mode":10,"metrics_match":True,"checkpoint_selection_verified":True,"gradient_logs_verified":True,"checkpoint_binary_in_archive":False,"error_union":len(cases),"representative_errors":len(sample),"error_patterns":[{"label":k[0],"wrong_models":k[1],"count":v} for k,v in sorted(strata.items())],"score_ranges":{m:[min(float(x["score"]) for x in rows.values()),max(float(x["score"]) for x in rows.values())] for m,rows in by_model.items()}}
    (out/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
if __name__=="__main__":
    main()
