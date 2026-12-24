"""Run python verify.py <AB.zip> <1e-5.zip> [data_code_large.pkl] with Python 3.10+."""
import csv, hashlib, io, json, math, statistics, sys, zipfile, pickle
from itertools import groupby,combinations
from collections import Counter
from pathlib import Path

class Archive:
    def __init__(self,file):
        self.z=zipfile.ZipFile(file)
        assert self.z.testzip() is None and len(self.z.namelist())==len(set(self.z.namelist()))
        self.root=self.z.namelist()[0].split('/')[0]+'/'
    def read(self,p): return self.z.read(self.root+p)
    def obj(self,p): return json.loads(self.read(p))
    def rows(self,p): return list(csv.DictReader(io.StringIO(self.read(p).decode('utf-8-sig'))))
def sha(data):return hashlib.sha256(data).hexdigest()
def calc(rows):
    pairs=Counter((r['label'],r['prediction']) for r in rows)
    tp,fn,fp,tn=[pairs[k] for k in [(0,0),(0,1),(1,0),(1,1)]]
    p=tp/(tp+fp); r=tp/(tp+fn); f=2*tp/(2*tp+fp+fn)
    seen=0
    wins2=0
    for _,g in groupby(sorted(rows,key=lambda x:x['score']),lambda x:x['score']):
        labels=Counter(t['label'] for t in g)
        wins2+=labels[1]*(2*seen+labels[0])
        seen+=labels[0]
    return dict(n=len(rows),accuracy=(tp+tn)/len(rows),precision_0=p,recall_0=r,f1_0=f,macro_f1=(f+2*tn/(2*tn+fp+fn))/2,
                auc=wins2/(2*(tp+fn)*(fp+tn)),TP=tp,FN=fn,FP=fp,TN=tn)
def check(row,expected):
    for k,v in expected.items():
        assert abs(float(row[k])-v)<1e-10,(k,row[k],v)
def tuples(r):
    return (r['id'],int(r['label']),int(r['prediction']),float(r['score']),int(r['fold']))
def data(path):
    class Dtype:
        def __setstate__(self,state):assert state[1] in ("<","|","=")
        def __init__(self,kind,*args):self.kind=kind
    def scalar(dtype,raw):
        if dtype.kind.startswith("U"):return raw.decode("utf-32-le").rstrip(chr(0))
        assert dtype.kind in ('i8','i4','u1','i1','b1'),dtype.kind
        return int.from_bytes(raw,'little')
    class Reader(pickle.Unpickler):
        def find_class(self,m,n):
            if m=='numpy' and n=='dtype':return Dtype
            if m in ('numpy.core.multiarray','numpy._core.multiarray') and n=='scalar':return scalar
            raise ValueError((m,n))
    raw=Path(path).read_bytes()
    assert sha(raw)=='8b2c92f2822f886d00e41930d93dbeef757ad0b1cef5bce514251bbe58242d5e'
    return Reader(io.BytesIO(raw)).load()
def verify(ab_zip,ft_zip,source=None):
    a,b=map(Archive,[ab_zip,ft_zip])
    ca,cb=[x.obj('config.json') for x in [a,b]]
    assert ca['reference_sha']==sha(b.read('config.json')) and cb['bert_lr']==1e-5
    assert ca['mode']=='full' and ca['n']==9939 and ca['head_lr']==5e-5 and ca['positive_class']==0 and ca['threshold']==.5
    for k in set(ca)&set(cb)-{'sources','protocol'}:assert ca[k]==cb[k],k
    for z,c in [(a,ca),(b,cb)]:
        for name,digest in c['sources'].items(): assert sha(z.read('source/'+name))==digest
    assert a.obj('reference/config.json')==cb
    ref=set(map(tuples,b.rows('oof_predictions.csv')))
    assert ref==set(map(tuples,a.rows('reference/oof_predictions.csv'))) and len(ref)==9939
    tasks=[]
    for part in 'AB':
        root='parts/'+part+'/'
        info=a.obj(root+'part_complete.json')
        assert info['part']==part and info['config_sha']==sha(a.read('config.json'))
        for path,digest in info['files'].items():
            if path.endswith('/progress.json'):continue  # transient progress not packaged by merge
            real=root+path if path in ('dataset.json','session.json') else path
            if path.startswith('reference/fold_'): real=path.split('/')[-1]
            assert sha(a.read(real))==digest,path
        tasks.extend(map(tuple,info['tasks']))
    assert len(tasks)==15 and set(tasks)=={(v,i) for v in ('tfidf','frozen','ft5') for i in range(1,6)}
    labels={f'large-{i:05d}':y for i,y in enumerate(a.obj('labels.json'),1)}
    assert Counter(labels.values())=={0:4821,1:5118}
    info={'models':{},'train_val_test':[],'data_sha256':ca['data_sha256'],'task_counts':[8,7,5],'predictions':39756}
    if source:
        pre,post,ys=data(source)
        assert list(ys)==list(labels.values()) and len(pre)==len(post)==9939
        code={i:tuple(' '.join(s.split()) for s in pair) for i,pair in zip(labels,zip(pre,post))}
        info['unique_pairs_normalized']=len(set(code.values()))
    split={}
    for i in range(1,6):
        name=f'fold_{i}.json'
        assert a.read(name)==b.read(name) and sha(a.read(name))==ca['fold_sha'][str(i)]
        f=split[i]=a.obj(name)
        assert Counter(sum(f.values(),[]))==Counter(labels.keys())
        info['train_val_test'].append([len(f[k]) for k in ('train','val','test')])
        if source:
            ss=[{s for idx in part for s in code[idx]} for part in f.values()]
            assert all(not (u&v) for u,v in combinations(ss,2))
    if source:info['cross_partition_normalized_overlap_per_fold']=[0]*5
    assert Counter(sum([x['test'] for x in split.values()],[]))==Counter(labels.keys())
    models=['TF-IDF + LR','Frozen','Fine-tune 5e-5','Fine-tune 1e-5']
    oof=a.rows('oof_predictions.csv')
    assert len(oof)==39756
    byfold={(r['model'],int(r['fold'])):r for r in a.rows('metrics_by_fold.csv')}
    assert len(byfold)==20
    errors={}
    for m,v in zip(models,['tfidf','frozen','ft5','']):
        z=a if v else b
        total=[]; scores=[]
        for i in range(1,6):
            root=(v+'/' if v else '')+f'fold_{i}/'
            done=z.obj(root+'done.json')
            assert done['fold']==i and done['run']==sha(z.read('config.json'))
            for p,d in done['files'].items():
                if p!='best.pt':assert sha(z.read(root+p))==d
            summary=z.obj(root+'summary.json')
            assert summary['test_evaluated'] and summary['split_manifest_sha256']==ca['fold_sha'][str(i)]
            if v!='tfidf':
                history=z.obj(root+'history.json')
                assert len(history)==10 and [r['epoch'] for r in history]==list(range(1,11))
                pick=min(history,key=lambda r:(-r['validation']['macro_f1'],r['validation']['bce'],r['epoch']))
                assert summary['selected_epoch']==pick['epoch']==float(byfold[m,i]['selected_epoch'] if v else next(u['epoch'] for u in b.rows('metrics_by_fold.csv') if int(u['fold'])==i))
                assert summary['head_lr']==5e-5 and summary['bert_lr']=={'frozen':None,'ft5':5e-5,'':1e-5}[v]
                assert summary['head']['freeze_bert']==(v=='frozen')
            for part,file in [('val','validation'),('test','test')]:
                pred=z.obj(root+file+'_predictions.json')
                assert Counter(r['id'] for r in pred)==Counter(split[i][part])
                for r in pred:
                    assert r['label']==labels[r['id']] and 0<=r['score']<=1 and r['prediction']==int(r['score']>=.5)
                    r['fold']=i
                if part=='val' and v!='tfidf':
                    assert abs(calc(pred)['macro_f1']-pick['validation']['macro_f1'])<1e-10
            vals=calc(pred); check(byfold[m,i],vals)
            scores.append(vals); total.extend(pred)
        grouped=set(map(tuples,total))
        assert grouped=={tuples(r) for r in oof if r['model']==m}
        if not v:assert grouped==ref
        pooled=calc(total)
        check(next(r for r in a.rows('pooled_metrics.csv') if r['model']==m),pooled)
        avg={}
        for key in ['accuracy','precision_0','recall_0','f1_0','macro_f1','auc']:
            values=[r[key] for r in scores]
            avg[key+'_mean']=statistics.mean(values)
            avg[key+'_sd']=statistics.stdev(values)
        check(next(r for r in a.rows('mean_sd.csv') if r['model']==m),avg)
        errors[m]={r['id'] for r in total if r['prediction']!=r['label']}
        info['models'][m]={'means_and_sd':avg,'pooled':pooled,'errors':len(errors[m]),'high_score_errors':sum(max(r['score'],1-r['score'])>=.9 for r in total if r['id'] in errors[m]),'brier':statistics.mean((r['label']-r['score'])**2 for r in total)}
        if source:
            bad=[r for r in total if int(len(post[int(r['id'][6:])-1])>=len(pre[int(r['id'][6:])-1]))!=r['label']]
            info['models'][m]['against_length_rule']={'n':len(bad),'correct':sum(r['prediction']==r['label'] for r in bad)}
    common=set.intersection(*errors.values())
    assert common=={r['id'] for r in a.rows('common_errors.csv')}
    info['common_errors']=len(common)
    info['common_labels']=dict(Counter(labels[i] for i in common))
    info['vs_ft5']={'fixed':len(errors[models[2]]-errors[models[3]]),'regressed':len(errors[models[3]]-errors[models[2]]),'both_wrong':len(errors[models[2]]&errors[models[3]])}
    return info
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    print(json.dumps(verify(*sys.argv[1:]),indent=2))
