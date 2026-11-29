"""Kiểm chứng ZIP checkpoint xuất từ Kaggle; lưu trọng số bên ngoài repository Git."""
import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path
from zipfile import ZipFile
from experiments.week_1_2.data import load_examples, load_split

MODES = ("fine-tune", "frozen")
DEMO_IDS = ("small-00009", "small-00010")
REQUIRED = {f"{mode}/{name}" for mode in MODES for name in ("best.pt", "demo.json")}

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib,"file_digest") else _digest(f)

def _digest(f):
    h=hashlib.sha256()
    for chunk in iter(lambda:f.read(1024*1024),b""):
        h.update(chunk)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def require(condition, message):
    if not condition:
        raise ValueError(message)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--backup",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    a=p.parse_args()
    archive=a.archive.resolve()
    backup=a.backup.resolve()
    root=Path(__file__).resolve().parents[2]
    require(not backup.is_relative_to(root),"Store weights outside the repository.")
    require(not backup.exists(),"Backup destination already exists; choose a fresh directory.")
    require(archive.is_file(),"Checkpoint ZIP is not downloaded.")
    with ZipFile(archive) as z:
        require(set(z.namelist())==REQUIRED and len(z.namelist())==len(REQUIRED),"Unexpected archive members.")
        for info in z.infolist():
            require(0<info.file_size<(1024**3 if info.filename.endswith(".pt") else 1024**2),"Unexpected member size.")
        require(z.testzip() is None,"ZIP integrity check failed.")
        require(shutil.disk_usage(backup.parent if backup.parent.exists() else backup.anchor).free>sum(x.file_size for x in z.infolist()),"Insufficient free disk space.")
        backup.mkdir(parents=True,exist_ok=False)
        z.extractall(backup)
    import torch
    from experiments.week_1_2.pilot import load_checkpoint, predict_pairs
    torch.set_num_threads(4)
    examples=load_examples()
    test=set(load_split(examples)["test"])
    report={"archive_sha256":sha256(archive),"run":a.run.name,"archive_members":sorted(REQUIRED),"checkpoint_files":{},"status":"PASS"}
    for mode in MODES:
        ckpt=backup/mode/"best.pt"
        summary=read(a.run/mode/"summary.json")
        expected={x["id"]:x for x in read(a.run/mode/"test_predictions.json")}
        demo=read(backup/mode/"demo.json")
        require(len(demo)==len(DEMO_IDS) and {x["id"] for x in demo}==set(DEMO_IDS),"Unexpected demo IDs.")
        model,tok,meta=load_checkpoint(ckpt,"cpu")
        for key,value in (("mode",mode),("epoch",summary["selected_epoch"]),("max_length",summary["max_length"]),("seed",summary["seed"]),("split_manifest_sha256",summary["split_manifest_sha256"])):
            require(meta.get(key)==value,f"{mode}: checkpoint metadata mismatch {key}")
        require((sum(p.numel() for p in model.bert.parameters() if p.requires_grad)==0)==(mode=="frozen"),"Encoder freeze mismatch.")
        # Kiểm chứng demo gốc và thêm hai mẫu Overfitting thuộc tập kiểm thử.
        ids=list(DEMO_IDS)+sorted(i for i in test if examples[i].label==0)[:2]
        pairs=[(examples[i].buggy,examples[i].fixed) for i in ids]
        scores=predict_pairs(model,tok,pairs,meta["max_length"],"cpu")
        checks=[]
        for i,score in zip(ids,scores,strict=True):
            row=expected[i]
            require(i in test and row["label"]==examples[i].label,"Label mismatch.")
            require(math.isfinite(score) and abs(score-row["score"])<1e-4 and int(score>=.5)==row["prediction"],f"{mode}: CPU prediction differs for {i}")
            checks.append({"id":i,"label":row["label"],"prediction":int(score>=.5),"cpu_score_correct":score,"saved_gpu_score_correct":row["score"],"absolute_difference":abs(score-row["score"])})
        for row in demo:
            ref=expected[row["id"]]
            require(row["true_label"]==ref["label"] and row["prediction"]==ref["prediction"] and abs(row["score_correct"]-ref["score"])<1e-4 and row["epoch"]==summary["selected_epoch"] and row["mode"]==mode,"Exported demo mismatch.")
        report["checkpoint_files"][mode]={"sha256":sha256(ckpt),"bytes":ckpt.stat().st_size,"selected_epoch":meta["epoch"],"exported_demo_verified":True,"cpu_checks":checks}
        del model,tok
    (backup/"verification.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
