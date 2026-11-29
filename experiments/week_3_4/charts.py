"""Xuất biểu đồ SVG từ chỉ số và dự đoán đã kiểm chứng, không cần thư viện phụ thuộc."""
import argparse
import json
from pathlib import Path
from html import escape
from experiments.week_1_2.compare_results import load_predictions

def save(path, elements, height=360):
    path.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}" viewBox="0 0 760 {height}"><rect width="100%" height="100%" fill="white"/><g font-family="Arial,sans-serif" fill="#243248">'+''.join(elements)+'</g></svg>\n',encoding="utf-8")

def label(x,y,s,size=13):
    return f'<text x="{x}" y="{y}" font-size="{size}">{escape(str(s))}</text>'

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--metrics",type=Path,required=True)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--fine",type=Path,required=True)
    p.add_argument("--frozen",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    results=json.loads(a.metrics.read_text())
    colors=["#3977a7","#287f71","#c27a43"]
    e=[label(24,30,"Confusion matrices | rows = true; columns = predicted",19)]
    for i,(name,r) in enumerate(results.items()):
        x=30+i*245
        e += [label(x,65,name,16),label(x+45,94,"Overfit"),label(x+132,94,"Correct")]
        for j,row in enumerate(r["confusion_matrix"]):
            e.append(label(x,125+j*70,["O","C"][j]))
            for k,v in enumerate(row):
                xx=x+30+k*88; yy=100+j*70
                e += [f'<rect x="{xx}" y="{yy}" width="84" height="66" fill="{colors[i]}" fill-opacity="{.12+.75*v/177}"/>',label(xx+30,yy+38,v,19)]
    save(a.output/"confusion.svg",e,260)
    e=[label(24,30,"ROC | positive class = overfitting",19)]
    x0,y0,w,h=70,300,250,250
    e += [f'<path d="M{x0} {y0-h} V{y0} H{x0+w}" fill="none" stroke="#243248"/>',f'<path d="M{x0} {y0} L{x0+w} {y0-h}" stroke="#999" stroke-dasharray="5 5"/>',label(130,337,"False positive rate"),label(7,46,"TPR")]
    for i,(name,path) in enumerate([("baseline",a.baseline),("fine-tune",a.fine),("frozen",a.frozen)]):
        rows=load_predictions(path)
        pos=sum(int(r["label"])==0 for r in rows); neg=len(rows)-pos
        tp=fp=0; points=[(0,0)]
        groups={}
        for r in rows: groups.setdefault(1-float(r["score"]),[]).append(int(r["label"]))
        for s in sorted(groups,reverse=True):
            tp+=groups[s].count(0); fp+=groups[s].count(1)
            points.append((fp/neg,tp/pos))
        xy=" ".join(f"{x0+w*x:.3f},{y0-h*y:.3f}" for x,y in points)
        e += [f'<polyline points="{xy}" fill="none" stroke="{colors[i]}" stroke-width="2.5"/>',f'<path d="M370 {80+i*28} h24" stroke="{colors[i]}" stroke-width="3"/>',label(402,84+i*28,f"{name}: AUC {results[name]['roc_auc']:.4f}")]
    save(a.output/"roc.svg",e)
if __name__=="__main__":
    main()
