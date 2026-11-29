"""Demo tương tác trong terminal bằng checkpoint APPT đáng tin cậy và các mẫu kiểm thử giữ riêng."""
import argparse
import json
from pathlib import Path
from experiments.week_1_2.data import load_examples, load_split
from experiments.week_1_2.pilot import load_checkpoint, predict_pairs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--ids",nargs="+")
    p.add_argument("--output",type=Path)
    args=p.parse_args()
    examples=load_examples()
    ids=load_split(examples)["test"]
    allowed=set(ids)
    model,tok,meta=load_checkpoint(args.checkpoint,args.device)
    names={0:"overfitting",1:"correct"}
    def predict(i):
        if i not in allowed:
            raise ValueError("Use an ID from the locked test split.")
        r=examples[i]
        score,=predict_pairs(model,tok,[(r.buggy,r.fixed)],meta["max_length"],args.device)
        result={"id":i,"true_label":r.label,"true_class":names[r.label],
                "prediction":int(score>=.5),"predicted_class":names[int(score>=.5)],
                "score_correct":score,"score_overfitting":1-score,
                "mode":meta["mode"],"epoch":meta.get("epoch"),"device":args.device,
                "buggy":r.buggy,"fixed":r.fixed}
        print(json.dumps(result,ensure_ascii=True,indent=2))
        return result
    results=[]
    if args.ids:
        results=[predict(i) for i in args.ids]
    else:
        print("Held-out examples:",", ".join(ids[:12]))
        while True:
            i=input("Sample ID (empty to quit): ").strip()
            if not i: break
            try: results.append(predict(i))
            except ValueError as e: print(e)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
if __name__=="__main__":
    main()
