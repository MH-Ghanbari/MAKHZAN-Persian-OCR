"""CPU insertion-only recovery with local and whole-line CTC evidence."""
import argparse, collections as C, json, math, re, sys
from pathlib import Path
import numpy as np, torch
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v159'))
from marks import norm,strip,read,load,score

def direct(lp, strings, vocab):
    out=np.full(len(strings),np.nan); jobs=[]
    for i,w in enumerate(strings):
        y=[vocab.get(c,-1) for c in w[::-1]]
        if y and min(y)>0 and len(y)+sum(a==b for a,b in zip(y,y[1:]))<=len(lp):jobs.append((i,y))
    with torch.inference_mode():
        for k in range(0,len(jobs),64):
            b=jobs[k:k+64]; n=len(b); y=[t for _,t in b]
            out[[i for i,_ in b]]=-torch.nn.functional.ctc_loss(lp[:,None,:].expand(-1,n,-1).contiguous(),torch.tensor(sum(y,[])),torch.full((n,),len(lp)),torch.tensor(list(map(len,y))),reduction='none').numpy()
    return out

def run(root,out):
    torch.set_num_threads(2); d=root/'MAKHZAN_v141/data'; fit=load(d/'fit_references.jsonl'); fg={r['id']:r['group'] for r in load(d/'fit/manifest.jsonl')}; base=read(root/'v159/word_visual_predictions.json')['lexical']; groups={r['id']:r['group'] for r in read(root/'v150/exact_predictions.json')}; assert not set(fg.values())&set(groups.values())
    freq=C.Counter(); bi=C.Counter(); sup=C.defaultdict(set); idx=C.defaultdict(set)
    for r in fit:
        w=norm(r['reference']).split(); freq.update(w); bi.update(zip(['^']+w,w+['$']))
        for v in w:sup[v].add(fg[r['id']])
    for w in freq:
        for j in range(len(w)):
            if w[j]!=' ' and strip(w[j]):idx[w[:j]+w[j+1:]].add(w)
    crop=[r for r in read(root/'v125/words.json') if r['split']=='dev100']; lookup={(r['id'],r['start']):j for j,r in enumerate(crop)}; anchor={r['id']:norm(r['pred']['shape_joint_fixed']) for r in read(root/'v122/predictions.json')}
    wp=np.load(root/'v137/posteriors.npz'); wc=read(root/'v132/training.json')['vocab']; wide=torch.load(root/'v158/wide/dev_posteriors.pt',weights_only=True); vc=torch.load(root/'v158/wide/line_model.pt',weights_only=True)['vocab']; codec={v:int(k) for k,v in read(root/'base/v33/codec.json').items() if int(k)}; rows=[]
    for i,a in base.items():
        spans=list(re.finditer(r'\S+',a)); aw=[m.group() for m in spans]; bw=list(re.finditer(r'\S+',anchor[i])); mapping={}
        for o in L.opcodes(list(map(strip,aw)),[strip(m.group()) for m in bw]):
            if o.tag=='equal':
                for j,k in zip(range(o.src_start,o.src_end),range(o.dest_start,o.dest_end)):mapping[j]=lookup.get((i,bw[k].start()))
        ops=[]; ss=[]; ff=[]
        for j,w in enumerate(aw):
            prev=aw[j-1] if j else '^'; nex=aw[j+1] if j+1<len(aw) else '$'; b=mapping.get(j); variants=sorted(idx[w]); local=np.full((len(variants),2),np.nan)
            if b is not None:
                for k,mode in enumerate(['all_margin','nastaliq_margin']):
                    z=direct(torch.from_numpy(wp[mode][b]),[w]+variants,wc);local[:,k]=z[1:]-z[0]
            for k,v in enumerate(variants):
                l,u=spans[j].span();ops.append((l,u,v));ss.append(norm(a[:l]+v+a[u:]));ff.append([math.log((freq[v]+.15)/(freq[w]+.15)),math.log((bi[prev,v]+.25)/(bi[prev,w]+.25))+math.log((bi[v,nex]+.25)/(bi[w,nex]+.25)),len(sup[v]),int(freq[w]>0),len(w),*local[k]])
        p=torch.load(root/'base/v112/posteriors'/f'{i}.pt',weights_only=True);p0=torch.load(root/'base/v59/posteriors'/f'{i}.pt',weights_only=True)[0]; vals=[]
        for lp in [p0,p['persian'],p['arabic']]:
            z=score(lp,[a]+ss,codec);vals.append(z[1:]-z[0])
        z=direct(wide[i],[a]+ss,vc); vals.append(z[1:]-z[0]);f=np.column_stack([np.asarray(ff).reshape(-1,7),np.array(vals).T]);rows.append(dict(id=i,group=groups[i],base=a,ops=ops,strings=ss,f=f));print(i,len(ss),flush=True)
    out.mkdir(exist_ok=True,parents=True);(out/'features.json').write_text(json.dumps([{**r,'f':r['f'].tolist()} for r in rows],ensure_ascii=False))
    refs={r['id']:norm(r['reference']) for r in load(d/'dev100_references.jsonl')}; policies=[(l,w,v,s) for l in [.25,.5,1] for w in [0,.5,1] for v in [0,.25,.5] for s in [1,2]]; ts=[0,1,2,3,4,6,8,12,1e9]
    def predict(r,k,t):
        l,w,v,s=k;f=r['f'];a=r['base'];local=np.nan_to_num(f[:,5:7],nan=0,neginf=-30,posinf=-30).mean(1);visual=np.nan_to_num(f[:,7:10],nan=-30,neginf=-30,posinf=-30).mean(1);wide=np.nan_to_num(f[:,10],nan=0,neginf=-30,posinf=-30);val=l*f[:,0]+.25*f[:,1]+w*local+visual+v*wide;taken=[]
        for j in np.argsort(-val,kind='stable'):
            if val[j]<=t:break
            if f[j,2]<s or (w>0 and not np.isfinite(f[j,5:7]).all()):continue
            p,q,z=r['ops'][j]
            if any(p<u and l<q for l,u,_ in taken):continue
            taken.append((p,q,z))
        for p,q,z in sorted(taken,reverse=True):a=a[:p]+z+a[q:]
        return norm(a)
    ps={'baseline':base,'nested':{},**{str(k):{} for k in policies}};choices={}
    for g in sorted(set(groups.values())):
        tr=[r for r in rows if r['group']!=g];te=[r for r in rows if r['group']==g];sel={}
        for k in policies:
            e,_,t=min((sum(L.distance(refs[r['id']],predict(r,k,t)) for r in tr),-t,t) for t in ts);sel[k]=(e,t)
            for r in te:ps[str(k)][r['id']]=predict(r,k,t)
        k=min(sel,key=lambda k:sel[k][0]);choices[g]={'family':str(k),'threshold':sel[k][1]}
        for r in te:ps['nested'][r['id']]=ps[str(k)][r['id']]
    n=sum(len(refs[i]) for i in base);nw=sum(len(refs[i].split()) for i in base);metrics={}
    for k,p in ps.items():
        dif=[L.distance(refs[i],z)-L.distance(refs[i],base[i]) for i,z in p.items()];e=sum(L.distance(refs[i],z) for i,z in p.items());w=sum(L.distance(refs[i].split(),z.split()) for i,z in p.items());metrics[k]=dict(errors=e,CER=e/n,word_errors=w,WER=w/nw,improved=sum(x<0 for x in dif),worse=sum(x>0 for x in dif))
    report=dict(lines=len(rows),chars=n,words=nw,candidates=sum(len(r['ops']) for r in rows),local_candidates=sum(int(np.isfinite(r['f'][:,5:7]).all(1).sum()) for r in rows),beneficial=sum(L.distance(refs[r['id']],s)<L.distance(refs[r['id']],r['base']) for r in rows for s in r['strings']),families=len(policies),metrics=metrics,choices=choices,scope='Repeated development; cached posteriors, insertion candidates fit-only; no independent test or new image forward passes.')
    (out/'report.json').write_text(json.dumps(report,indent=2));(out/'predictions.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2));print({k:v for k,v in report.items() if k not in ['metrics','choices']});print(sorted((v['errors'],k,v['word_errors']) for k,v in metrics.items())[:10]);print('nested',metrics['nested'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
