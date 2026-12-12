"""Fit-only contextual restoration of attested diacritic variants."""
import argparse,collections as C,json,math,re,sys
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v159'))
from marks import norm,strip,read,load

def run(root,out):
    d=root/'MAKHZAN_v141/data'; fit=load(d/'fit_references.jsonl'); fg={r['id']:r['group'] for r in load(d/'fit/manifest.jsonl')}; dg={r['id']:r['group'] for r in load(d/'dev100/manifest.jsonl')}; assert not set(fg.values())&set(dg.values())
    lex=C.defaultdict(C.Counter); support=C.defaultdict(set); context=C.Counter()
    for r in fit:
        ws=norm(r['reference']).split()
        for j,w in enumerate(ws):
            lex[strip(w)][w]+=1;support[w].add(fg[r['id']]);context[strip(ws[j-1]) if j else '^',w,'L']+=1;context[strip(ws[j+1]) if j+1<len(ws) else '$',w,'R']+=1
    p=read(root/'v159/word_visual_predictions.json');base=p['lexical'];refs={r['id']:norm(r['reference']) for r in load(d/'dev100_references.jsonl')};rows=[]
    for i,a in base.items():
        spans=list(re.finditer(r'\S+',a));ws=[m.group() for m in spans];ops=[];ff=[]
        for j,w in enumerate(ws):
            forms=lex[strip(w)]; prev=strip(ws[j-1]) if j else '^';nex=strip(ws[j+1]) if j+1<len(ws) else '$'
            for v in sorted(forms):
                if v==w or L.distance(v,w)>3:continue
                prior=math.log((forms[v]+.15)/(forms[w]+.15));bg=sum(math.log((context[q,v,k]+.25)/(context[q,w,k]+.25)) for q,k in [(prev,'L'),(nex,'R')]);gp=math.log((len(support[v])+.25)/(len(support[w])+.25));ops.append((spans[j].start(),spans[j].end(),v));ff.append([prior,bg,gp,int(len(v)>len(w)),len(support[v])])
        rows.append(dict(id=i,group=dg[i],base=a,ops=ops,f=np.asarray(ff).reshape(-1,5)))
    families=[(b,g,m) for b in [0,.5,1] for g in [0,.5,1] for m in ['all','add','multi_group']]; ts=[0,1,2,3,4,5,6,8,1e9]
    def pred(r,k,t):
        b,g,m=k;f=r['f'];a=r['base'];val=f[:,0]+b*f[:,1]+g*f[:,2];taken=[]
        for j in np.argsort(-val,kind='stable'):
            if val[j]<=t:break
            if m=='add' and not f[j,3]:continue
            if m=='multi_group' and f[j,4]<2:continue
            l,u,v=r['ops'][j]
            if any(l<q and p<u for p,q,_ in taken):continue
            taken.append((l,u,v))
        for l,u,v in sorted(taken,reverse=True):a=a[:l]+v+a[u:]
        return norm(a)
    ps={'baseline':base,'nested':{},**{str(k):{} for k in families}};choices={}
    for group in sorted({r['group'] for r in rows}):
        train=[r for r in rows if r['group']!=group];test=[r for r in rows if r['group']==group];sel={}
        for k in families:
            e,_,t=min((sum(L.distance(refs[r['id']],pred(r,k,t)) for r in train),-t,t) for t in ts);sel[k]=(e,t)
            for r in test:ps[str(k)][r['id']]=pred(r,k,t)
        k=min(sel,key=lambda k:sel[k][0]);choices[group]={'family':str(k),'threshold':sel[k][1]}
        for r in test:ps['nested'][r['id']]=ps[str(k)][r['id']]
    n=sum(len(refs[i]) for i in base);nw=sum(len(refs[i].split()) for i in base);metrics={}
    for k,p in ps.items():
        diff=[L.distance(refs[i],s)-L.distance(refs[i],base[i]) for i,s in p.items()];e=sum(L.distance(refs[i],s) for i,s in p.items());we=sum(L.distance(refs[i].split(),s.split()) for i,s in p.items());metrics[k]=dict(errors=e,CER=e/n,word_errors=we,WER=we/nw,improved=sum(x<0 for x in diff),worse=sum(x>0 for x in diff))
    best=min((k for k in ps if k not in ('baseline','nested')),key=lambda k:metrics[k]['errors']);report=dict(candidates=sum(len(r['ops']) for r in rows),families=len(families),best_fixed=best,metrics=metrics,choices=choices,scope='Repeated development; lexical statistics fit-only; policy selected on other groups; no independent test.')
    out.mkdir(exist_ok=True,parents=True);(out/'marks_report.json').write_text(json.dumps(report,indent=2));(out/'marks_predictions.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2));print({k:report[k] for k in ['candidates','families','best_fixed','choices']});print({k:metrics[k] for k in ['baseline','nested',best]})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
