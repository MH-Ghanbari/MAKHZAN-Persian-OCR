"""Group-cross-fitted noisy-channel rescoring of cached lexical edits (CPU)."""
import argparse, collections as C, json, math, sys
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v159'))
from marks import norm,read,load

def edits(src,dst):
    for e in L.editops(src,dst):
        a=src[e.src_pos] if e.tag!='insert' else ''
        b=dst[e.dest_pos] if e.tag!='delete' else ''
        yield a,b

def run(root,out):
    rows=read(root/'v161/candidates.json')
    refs={r['id']:norm(r['reference']) for r in load(root/'MAKHZAN_v141/data/dev100_references.jsonl')}
    groups=sorted({r['group'] for r in rows}); counts={g:C.Counter() for g in groups}; totals={g:C.Counter() for g in groups}
    for r in rows:
        g=r['group']; ref=refs[r['id']]; a=r['base']; counts[g].update(edits(a,ref)); totals[g].update(a); totals[g]['']+=len(a)+1
        r['f']=np.asarray(r['f']).reshape(-1,10)
        r['edits']=[list(edits(a[l:u],v)) for l,u,v in r['ops']]
    def channel(gs,r):
        c=sum((counts[g] for g in gs),C.Counter()); t=sum((totals[g] for g in gs),C.Counter()); n=sum(c.values()); typ=C.Counter()
        for (a,b),v in c.items():typ[(bool(a),bool(b))]+=v
        # Shrink sparse character confusions to shared edit-type frequencies.
        return np.array([sum(math.log((c[a,b]+.25)/(t[a]+5)) - math.log((typ[bool(a),bool(b)]+1)/(sum(t.values())+3)/30) for a,b in es) for es in r['edits']])
    cache={(tuple(gs),r['id']):channel(gs,r) for g in groups for gs in [[h for h in groups if h!=g],*[ [h for h in groups if h not in (g,j)] for j in groups if j!=g]] for r in rows}
    families=[(v,l,c,h) for v in [0,.5,1] for l in [.25,.5] for c in [0,.25] for h in [.5,1,2]]; ts=[0,1,2,3,4,6,8,12,1e9]
    def predict(r,gs,k,t):
        v,l,c,h=k; f=r['f']; s=r['base']; val=v*f[:,7:].mean(1)+l*f[:,0]+c*f[:,1]+h*cache[tuple(gs),r['id']]; taken=[]
        for j in np.argsort(-val,kind='stable'):
            if val[j]<=t:break
            if f[j,5] or f[j,3]>2:continue
            a,b,w=r['ops'][j]
            if any(a<q and p<b for p,q,_ in taken):continue
            taken.append((a,b,w))
        for a,b,w in sorted(taken,reverse=True):s=s[:a]+w+s[b:]
        return norm(s)
    base={r['id']:r['base'] for r in rows}; ps={'baseline':base,'nested':{},**{str(k):{} for k in families}}; choices={}
    for g in groups:
        train=[h for h in groups if h!=g]; sel={}
        inner=[(r,[h for h in train if h!=r['group']]) for r in rows if r['group'] in train]
        for k in families:
            e,_,t=min((sum(L.distance(refs[r['id']],predict(r,gs,k,t)) for r,gs in inner),-t,t) for t in ts);sel[k]=(e,t)
            for r in rows:
                if r['group']==g:ps[str(k)][r['id']]=predict(r,train,k,t)
        k=min(sel,key=lambda k:sel[k][0]);choices[g]={'family':str(k),'threshold':sel[k][1]}
        for r in rows:
            if r['group']==g:ps['nested'][r['id']]=ps[str(k)][r['id']]
    n=sum(len(refs[i]) for i in base); nw=sum(len(refs[i].split()) for i in base); metrics={}
    for k,p in ps.items():
        e=sum(L.distance(refs[i],s) for i,s in p.items());we=sum(L.distance(refs[i].split(),s.split()) for i,s in p.items());diff=[L.distance(refs[i],s)-L.distance(refs[i],base[i]) for i,s in p.items()];metrics[k]=dict(errors=e,CER=e/n,word_errors=we,WER=we/nw,improved=sum(x<0 for x in diff),worse=sum(x>0 for x in diff))
    best=min((k for k in ps if k not in ('baseline','nested')),key=lambda k:metrics[k]['errors'])
    report=dict(lines=len(rows),chars=n,words=nw,candidates=sum(len(r['ops']) for r in rows),families=len(families),best_fixed=best,metrics=metrics,choices=choices,scope='Repeated development; v159 baseline selected on same data; confusion counts and thresholds exclude outer group; no fresh image inference or independent test.')
    out.mkdir(exist_ok=True,parents=True);(out/'report.json').write_text(json.dumps(report,indent=2));(out/'predictions.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2));print(json.dumps({k:report[k] for k in ['lines','chars','words','candidates','families','best_fixed','choices']},indent=2));print({k:metrics[k] for k in ['baseline','nested',best]})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
