"""Group-held-out benefit/harm ranking of v161 lexical candidates."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein as L
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v159'))
from marks import norm,read,load

def run(root,out):
    rows=read(out/'candidates.json'); refs={r['id']:norm(r['reference']) for r in load(root/'MAKHZAN_v141/data/dev100_references.jsonl')}
    X=[]; y=[]; gr=[]; groups=sorted({r['group'] for r in rows})
    for r in rows:
        f=np.asarray(r['f']).reshape(-1,10); v=f[:,7:]; n=len(f); a=r['base']; ref=refs[r['id']]; base=L.distance(ref,a)
        r['slice']=slice(len(X),len(X)+n); X.extend(np.column_stack([f,v.mean(1),v.max(1),v.min(1),v.std(1),np.sum(v>0,axis=1),[len(a[l:u]) for l,u,_ in r['ops']]])); y.extend(base-L.distance(ref,s) for s in r['strings']); gr.extend([r['group']]*n)
    X=np.asarray(X); y=np.asarray(y); gr=np.asarray(gr); cache={}
    def fit(gs,C):
        key=(tuple(gs),C)
        if key in cache:return cache[key]
        mask=np.isin(gr,gs); sc=StandardScaler().fit(X[mask]); z=sc.transform(X); w=np.asarray([1/np.sum(gr[mask]==g) for g in gr[mask]]); w*=len(w)/w.sum(); probs=[]
        for yy in [y>0,y<0]:
            model=LogisticRegression(C=C,max_iter=500).fit(z[mask],yy[mask],sample_weight=w); probs.append(model.predict_proba(z)[:,1])
        cache[key]=probs;return probs
    families=[(c,h,m) for c in [.01,.1,1.] for h in [.25,.5,1.] for m in ['single','multi']]; ts=[0,.05,.1,.2,.3,.4,.5,.7,1e9]
    def pred(r,p,policy,t):
        _,h,m=policy; f=np.asarray(r['f']); val=p[0][r['slice']]-h*p[1][r['slice']]; taken=[]; s=r['base']
        for j in np.argsort(-val,kind='stable'):
            if val[j]<=t:break
            if f[j,5]:continue
            l,u,v=r['ops'][j]
            if any(l<q and a<u for a,q,_ in taken):continue
            taken.append((l,u,v))
            if m=='single':break
        for l,u,v in sorted(taken,reverse=True):s=s[:l]+v+s[u:]
        return norm(s)
    ps={str(k):{} for k in families}; ps['nested']={}; ps['baseline']={r['id']:r['base'] for r in rows}; choices={}
    for g in groups:
        train=[h for h in groups if h!=g]; sel={}
        for k in families:
            c,_,_=k; inner=[(r,fit([h for h in train if h!=r['group']],c)) for r in rows if r['group'] in train]
            e,_,t=min((sum(L.distance(refs[r['id']],pred(r,p,k,t)) for r,p in inner),-t,t) for t in ts); sel[k]=(e,t); p=fit(train,c)
            for r in rows:
                if r['group']==g:ps[str(k)][r['id']]=pred(r,p,k,t)
        k=min(sel,key=lambda k:sel[k][0]); choices[g]={'family':str(k),'threshold':sel[k][1]}
        for r in rows:
            if r['group']==g:ps['nested'][r['id']]=ps[str(k)][r['id']]
    n=sum(len(refs[r['id']]) for r in rows); nw=sum(len(refs[r['id']].split()) for r in rows); met={}
    for k,p in ps.items():
        dif=[L.distance(refs[i],s)-L.distance(refs[i],ps['baseline'][i]) for i,s in p.items()]; e=sum(L.distance(refs[i],s) for i,s in p.items()); we=sum(L.distance(refs[i].split(),s.split()) for i,s in p.items()); met[k]=dict(errors=e,CER=e/n,word_errors=we,WER=we/nw,improved=sum(x<0 for x in dif),worse=sum(x>0 for x in dif))
    report=dict(candidates=len(y),beneficial=int((y>0).sum()),harmful=int((y<0).sum()),neutral=int((y==0).sum()),metrics=met,choices=choices,scope='Inner group cross-fitted threshold and family selection; outer group evaluation; v159 baseline repeatedly exposed; no independent test.')
    (out/'rank_report.json').write_text(json.dumps(report,indent=2)); (out/'rank_predictions.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2)); print(json.dumps(report,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
