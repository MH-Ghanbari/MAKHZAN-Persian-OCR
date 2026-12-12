"""CPU lexical retrieval with word splits/joins and cached CTC verification."""
import argparse, collections as C, json, math, re, sys
from pathlib import Path
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v159'))
from marks import norm, strip, read, load, score

def run(root,out):
    torch.set_num_threads(2)
    d=root/'MAKHZAN_v141/data'
    fit=load(d/'fit_references.jsonl'); groups={r['id']:r['group'] for r in load(d/'fit/manifest.jsonl')}
    assert not set(groups.values()) & {r['group'] for r in load(d/'dev100/manifest.jsonl')}
    uni=C.Counter(); bi=C.Counter(); support=C.defaultdict(set)
    for r in fit:
        ws=norm(r['reference']).split(); uni.update(ws); bi.update(zip(['^']+ws,ws+['$']))
        for w in ws: support[w].add(groups[r['id']])
    vocab=sorted(w for w,n in uni.items() if n>=2); N=sum(uni.values()); V=len(uni)
    def lm(words): return sum(math.log((uni[w]+.25)/(N+.25*V)) for w in words)
    def ctx(prev,words,nex):
        seq=[prev]+words+[nex]
        return sum(math.log((bi[a,b]+.25)/(uni[a]+.25*V)) for a,b in zip(seq,seq[1:]))
    base=read(root/'v159/word_visual_predictions.json')['lexical']; old=read(root/'v150/exact_predictions.json')
    refs={r['id']:norm(r['reference']) for r in load(d/'dev100_references.jsonl')}
    codec={v:int(k) for k,v in read(root/'base/v33/codec.json').items() if int(k)}; rows=[]
    for r in old:
        i=r['id']; a=norm(base[i]); spans=list(re.finditer(r'\S+',a)); ws=[m.group() for m in spans]; ops=[]; strings=[]; ff=[]
        for j,w in enumerate(ws):
            for k in (1,2):
                if j+k>len(ws): continue
                src=ws[j:j+k]; raw=' '.join(src); joined=''.join(src); prev=ws[j-1] if j else '^'; nex=ws[j+k] if j+k<len(ws) else '$'; candidates=set()
                if k==1:
                    for v in vocab:
                        if abs(len(v)-len(w))<=2 and L.distance(w,v,score_cutoff=2)<= (2 if len(w)>=5 and len(support[v])>=2 else 1): candidates.add(v)
                    for q in range(1,len(w)):
                        u,v=w[:q],w[q:]
                        if uni[u]>=2 and uni[v]>=2 and bi[u,v]>=1: candidates.add(u+' '+v)
                else:
                    if uni[joined]>=2: candidates.add(joined)
                for v in sorted(candidates):
                    if v==raw: continue
                    dest=v.split(); size=L.distance(raw,v); l,u=spans[j].start(),spans[j+k-1].end(); s=norm(a[:l]+v+a[u:]);
                    ops.append((l,u,v)); strings.append(s); ff.append([lm(dest)-lm(src),ctx(prev,dest,nex)-ctx(prev,src,nex),min(len(support[x]) for x in dest),size,int(k!=len(dest)),int(strip(raw)==strip(v)),int(all(uni[x]>0 for x in src))])
        p=torch.load(root/'base/v112/posteriors'/f'{i}.pt',weights_only=True); p0=torch.load(root/'base/v59/posteriors'/f'{i}.pt',weights_only=True)[0]; vals=[]
        for lp in [p0,p['persian'],p['arabic']]:
            z=score(lp,[a]+strings,codec); vals.append(z[1:]-z[0])
        visual=np.nan_to_num(np.array(vals).T,nan=-50,posinf=-50,neginf=-50)
        rows.append(dict(id=i,group=r['group'],base=a,ops=ops,strings=strings,f=np.column_stack([np.asarray(ff).reshape(-1,7),visual])))
    out.mkdir(parents=True,exist_ok=True); (out/"candidates.json").write_text(json.dumps([{**r,"f":r["f"].tolist()} for r in rows],ensure_ascii=False))
    policies={'visual':(1,0,0,'mean',False),'visual_max':(1,0,0,'max',False),'joint_light':(1,.25,.25,'mean',False),'joint':(1,.5,.5,'mean',False),'joint_max':(1,.5,.5,'max',False),'joint_strict':(1,.5,.5,'mean',True),'lexical':(0,1,.5,'mean',True),'spacing':(1,.5,.5,'mean',False),'context':(1,.1,1,'mean',False)}
    ts=[0,1,2,3,4,6,8,12,1e9]
    def predict(r,key,t):
        v,l,c,agg,strict=policies[key]; f=r['f']; s=r['base']; visual=f[:,7:].mean(1) if agg=='mean' else f[:,7:].max(1); val=v*visual+l*f[:,0]+c*f[:,1]; taken=[]
        for j in np.argsort(-val,kind='stable'):
            if val[j]<=t:break
            if strict and (f[j,2]<2 or f[j,3]>1):continue
            if key=='spacing' and not f[j,4]:continue
            if f[j,5]:continue # preserve prior dedicated mark correction
            a,b,w=r['ops'][j]
            if any(a<q and p<b for p,q,_ in taken):continue
            taken.append((a,b,w))
        for a,b,w in sorted(taken,reverse=True): s=s[:a]+w+s[b:]
        return norm(s)
    ps={'baseline':base,'nested':{},**{k:{} for k in policies}}; choices={}
    for g in sorted({r['group'] for r in rows}):
        train=[r for r in rows if r['group']!=g]; test=[r for r in rows if r['group']==g]; sel={}
        for k in policies:
            e,_,t=min((sum(L.distance(refs[r['id']],predict(r,k,t)) for r in train),-t,t) for t in ts); sel[k]=(e,t)
            for r in test:ps[k][r['id']]=predict(r,k,t)
        k=min(sel,key=lambda k:sel[k][0]); choices[g]={'policies':sel,'nested':k}
        for r in test:ps['nested'][r['id']]=ps[k][r['id']]
    n=sum(len(refs[r['id']]) for r in rows); nw=sum(len(refs[r['id']].split()) for r in rows); metrics={}
    for k,p in ps.items():
        dif=[L.distance(refs[i],s)-L.distance(refs[i],base[i]) for i,s in p.items()]; e=sum(L.distance(refs[i],s) for i,s in p.items()); we=sum(L.distance(refs[i].split(),s.split()) for i,s in p.items()); metrics[k]=dict(errors=e,CER=e/n,word_errors=we,WER=we/nw,improved=sum(x<0 for x in dif),worse=sum(x>0 for x in dif))
    oracle=sum(min(L.distance(refs[r['id']],s) for s in [r['base'],*r['strings']]) for r in rows)
    report=dict(lines=len(rows),chars=n,words=nw,fit_lines=len(fit),vocab=len(vocab),candidates=sum(len(r['ops']) for r in rows),spacing_candidates=sum(int(r['f'][:,4].sum()) for r in rows),single_edit_oracle_errors=oracle,metrics=metrics,choices=choices,scope='Repeated development; v159 baseline preselected; no new image inference; threshold and family selection use other groups only.')
    out.mkdir(parents=True,exist_ok=True); (out/'report.json').write_text(json.dumps(report,indent=2)); (out/'predictions.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2)); print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
