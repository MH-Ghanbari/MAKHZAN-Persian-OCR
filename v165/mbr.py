"""Approximate minimum Bayes risk decoding of a cached lattice; group-nested calibration."""
import argparse,collections as C,json,sys
from pathlib import Path
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein as L
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v159'))
from marks import norm,strip,read,load

def run(root,out):
    rows=read(root/'v157/locked.json');a=np.load(root/'v157/features.npz');X=a['X'];K=a['kind'];refs={r['id']:norm(r['reference']) for r in load(root/'MAKHZAN_v141/data/dev100_references.jsonl')};p=read(root/'v159/word_visual_predictions.json');base=p['lexical'];original=p['baseline']; G=[];Y=[];off=0
    def transfer(i,s):
        old=original[i].split();new=base[i].split();ws=s.split(); mapping={}
        for o in L.opcodes(old,new):
            if o.tag=='replace' and o.src_end-o.src_start==o.dest_end-o.dest_start:
                for j,k in zip(range(o.src_start,o.src_end),range(o.dest_start,o.dest_end)):
                    if strip(old[j])==strip(new[k]):mapping[j]=new[k]
        for o in L.opcodes(old,ws):
            if o.tag=='equal':
                for j,k in zip(range(o.src_start,o.src_end),range(o.dest_start,o.dest_end)):
                    if j in mapping:ws[k]=mapping[j]
        return ' '.join(ws)
    for r in rows:
        i=r['id'];n=len(r['strings']);r['ix']=np.arange(off,off+n);off+=n;G.extend([r['group']]*n);Y.extend([L.distance(refs[i],r['base'])-L.distance(refs[i],s) for s in r['strings']]);r['transferred']=[transfer(i,s) for s in r['strings']]
    assert off==len(X); G=np.array(G);Y=np.array(Y);groups=sorted(set(G)); cache={}; scache={}
    def fit(gs):
        key=tuple(sorted(gs))
        if key not in cache:
            m=np.isin(G,key)&(K==0);sc=StandardScaler().fit(X[m]);z=np.clip(sc.transform(X),-8,8);cnt=C.Counter(G[m]);w=np.array([1/cnt[g] for g in G[m]]);w/=w.mean();ps=[LogisticRegression(C=.1,max_iter=400).fit(z[m],t[m],sample_weight=w).predict_proba(z)[:,1] for t in (Y>0,Y<0)];cache[key]=ps[0]-.35*ps[1]
        return cache[key]
    def scores(gs):
        key=tuple(sorted(gs))
        if key not in scache:scache[key]=np.mean([fit(gs)]+[fit(gs-{g}) for g in sorted(gs)],axis=0)
        return scache[key]
    families=[(n,t,pool) for n in [8,24,64] for t in [.04,.12,.3] for pool in ['old','all']];thresholds=[0,.05,.1,.2,.4,.7,1,2,1e9]; pcache={}
    def pick(r,gs,k):
        key=(r['id'],tuple(sorted(gs)),k)
        if key not in pcache:
            n,temp,pool=k; ix=r['ix'];s=scores(gs)[ix].copy(); s[(K[ix]>=4)&(K[ix]!=5)]=-1e6
            if pool=='old':s[r['nprev']:]=-1e6
            anchor=base[r['id']]; seen={anchor};ss=[anchor];vv=[]
            # Anchor probability derives from its relative position, not a held-out reference.
            bscore=max((float(s[j]) for j,z in enumerate(r['transferred']) if z==anchor),default=.45);vv=[bscore]
            for j in np.argsort(-s,kind='stable'):
                if s[j]<-100:break
                z=r['transferred'][j]
                if z in seen:continue
                seen.add(z);ss.append(z);vv.append(s[j]);
                if len(ss)>=n+1:break
            z=np.array(vv);w=np.exp((z-z.max())/temp);w/=w.sum();dist=process.cdist(ss,ss,scorer=L.distance,dtype=np.float32);risk=dist@w; j=int(np.argmin(risk));pcache[key]=(float(risk[0]-risk[j]),ss[j])
        return pcache[key]
    ps={'baseline':base,'nested':{},**{str(k):{} for k in families}};choices={}
    for g in groups:
        train=set(groups)-{g};sel={};tr=[r for r in rows if r['group']!=g];te=[r for r in rows if r['group']==g]
        for k in families:
            cc=[(r,*pick(r,train-{r['group']},k)) for r in tr];e,_,t=min((sum(L.distance(refs[r['id']],z if v>t else base[r['id']]) for r,v,z in cc),-t,t) for t in thresholds);sel[k]=(e,t)
            for r in te:
                v,z=pick(r,train,k);ps[str(k)][r['id']]=z if v>t else base[r['id']]
        k=min(sel,key=lambda k:sel[k][0]);choices[g]={'family':str(k),'threshold':sel[k][1]}
        for r in te:ps['nested'][r['id']]=ps[str(k)][r['id']]
        print('fold',g,choices[g],flush=True)
    n=sum(len(refs[i]) for i in base);nw=sum(len(refs[i].split()) for i in base);met={}
    for k,p in ps.items():
        diff=[L.distance(refs[i],s)-L.distance(refs[i],base[i]) for i,s in p.items()];e=sum(L.distance(refs[i],s) for i,s in p.items());w=sum(L.distance(refs[i].split(),s.split()) for i,s in p.items());met[k]=dict(errors=e,CER=e/n,word_errors=w,WER=w/nw,improved=sum(x<0 for x in diff),worse=sum(x>0 for x in diff))
    report=dict(lines=len(rows),chars=n,words=nw,candidates=len(X),families=len(families),metrics=met,choices=choices,scope='Approximate MBR with softmax over discriminative scores (not calibrated posterior); repeated development, group-nested thresholds and families; upstream baseline exposed; no independent test.')
    out.mkdir(exist_ok=True,parents=True);(out/'mbr_report.json').write_text(json.dumps(report,indent=2));(out/'mbr_predictions.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2));print(sorted((v['errors'],k,v['word_errors']) for k,v in met.items())[:12]);print('nested',met['nested'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
