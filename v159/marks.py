"""Fit-only lexical diacritic priors, exact CTC rescoring, grouped development audit."""
import argparse, collections as C, json, math, re, unicodedata as U
from pathlib import Path
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein as L

def norm(s): return re.sub(r'\s+',' ',U.normalize('NFC',s).translate(str.maketrans({'ي':'ی','ك':'ک','ى':'ی'}))).strip()
def strip(s): return ''.join(c for c in s if not U.combining(c))
def read(p): return json.loads(p.read_text())
def load(p): return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def score(lp,ss,codec):
    out=np.full(len(ss),np.nan); vi=[]; ys=[]; T=len(lp)
    for i,s in enumerate(ss):
        y=[codec.get(c,-1) for c in U.normalize('NFD',s)[::-1]]
        if y and min(y)>0 and len(y)+sum(a==b for a,b in zip(y,y[1:]))<=T: vi.append(i);ys.append(y)
    with torch.inference_mode():
        for k in range(0,len(ys),64):
            z=ys[k:k+64]; n=len(z)
            out[vi[k:k+n]]=-torch.nn.functional.ctc_loss(lp[:,None,:].expand(-1,n,-1).contiguous(),torch.tensor(sum(z,[])),torch.full((n,),T),torch.tensor(list(map(len,z))),reduction='none').numpy()
    return out

def run(root,out):
    torch.set_num_threads(2); D=root/'MAKHZAN_v141/data'; fit=load(D/'fit_references.jsonl'); man=load(D/'fit/manifest.jsonl'); devman=load(D/'dev100/manifest.jsonl'); assert not {r['group'] for r in man}&{r['group'] for r in devman}
    lex=C.defaultdict(Counter); contexts=C.defaultdict(Counter); marks=C.Counter()
    for r in fit:
        for w in norm(r['reference']).split():
            lex[strip(w)][w]+=1
            chars=[]
            for c in w:
                if U.combining(c) and chars: chars[-1]+=c;marks[c]+=1
                else:chars.append(c)
            for i,ch in enumerate(chars):
                k=(strip(chars[i-1]) if i else '^',strip(ch),strip(chars[i+1]) if i+1<len(chars) else '$'); contexts[k][ch]+=1
    codec={v:int(k) for k,v in read(root/'base/v33/codec.json').items() if int(k)}; ms=[m for m,n in marks.most_common() if n>=5 and m in codec]; print('marks',[(m,marks[m]) for m in ms],flush=True)
    refs={r['id']:norm(r['reference']) for r in load(D/'dev100_references.jsonl')}; old=read(root/'v150/exact_predictions.json'); groups={r['group'] for r in old}; rows=[]
    for r in old:
        a=norm(r['pred']['single_fit_benefit_harm_True_0']); i=r['id']; cand={};
        for m in re.finditer(r'\S+',a):
            w=m.group(); forms=lex[strip(w)]; ws=set(forms)|{strip(w)}
            for j,c in enumerate(w):
                if U.combining(c): ws.add(w[:j]+w[j+1:]); ws.update(w[:j]+d+w[j+1:] for d in ms if d!=c)
                elif U.category(c).startswith('L') and (j+1==len(w) or not U.combining(w[j+1])): ws.update(w[:j+1]+d+w[j+1:] for d in ms)
            for v in ws:
                if v==w or strip(v)!=strip(w) or L.distance(v,w)>3:continue
                s=norm(a[:m.start()]+v+a[m.end():]); prior=math.log((forms[v]+.15)/(forms[w]+.15));
                def context(x):
                    cc=[]
                    for c in x:
                        if U.combining(c) and cc:cc[-1]+=c
                        else:cc.append(c)
                    ret=0.
                    for j,ch in enumerate(cc):
                        k=(strip(cc[j-1]) if j else '^',strip(ch),strip(cc[j+1]) if j+1<len(cc) else '$');co=contexts[k];ret+=math.log((co[ch]+.2)/(sum(co.values())+.2*(len(ms)+1)))
                    return ret
                cand[s]=(prior,context(v)-context(w),m.start(),m.end(),v)
        ss=sorted(cand); p=torch.load(root/'base/v112/posteriors'/f'{i}.pt',weights_only=True); p0=torch.load(root/'base/v59/posteriors'/f'{i}.pt',weights_only=True)[0]; vals=[]
        for lp in [p0,p['persian'],p['arabic']]:
            z=score(lp,[a]+ss,codec); vals.append(z[1:]-z[0])
        f=np.array(vals).T; f=np.nan_to_num(f,nan=-30,posinf=-30,neginf=-30); rows.append(dict(id=i,group=r['group'],base=a,ss=ss,features=np.column_stack([f,np.array([cand[s][:2] for s in ss])]) if ss else np.empty((0,5)),ops=[cand[s][2:] for s in ss])); print(i,len(ss),flush=True)
    # Compare fixed policy families; select thresholds only on the other manuscript groups.
    policies={'visual_mean':(0,0,'mean'),'visual_max':(0,0,'max'),'lexical_025':(.25,0,'mean'),'lexical_1':(1,0,'mean'),'context_025':(0,.25,'mean'),'context_1':(0,1,'mean'),'joint':(.5,.5,'mean'),'joint_max':(.5,.5,'max')}; thresholds=[-4,-2,-1,0,1,2,4,8,1e9]
    def predict(r,key,t):
        w,c,agg=policies[key];f=r['features'];s=r['base']; a=(f[:,:3].mean(1) if agg=='mean' else f[:,:3].max(1))+w*f[:,3]+c*f[:,4];taken=[]
        for j in np.argsort(-a,kind='stable'):
            if a[j]<=t:break
            l,u,v=r['ops'][j]
            if any(l<q and p<u for p,q,_ in taken):continue
            taken.append((l,u,v))
        for l,u,v in sorted(taken,reverse=True):s=s[:l]+v+s[u:]
        return norm(s)
    def errs(rr,ps):return sum(L.distance(refs[r['id']],p) for r,p in zip(rr,ps))
    pred={k:{} for k in ['baseline','nested',*policies]};choices={}
    for r in rows:pred['baseline'][r['id']]=r['base']
    for g in sorted(groups):
        train=[r for r in rows if r['group']!=g];test=[r for r in rows if r['group']==g];sel={}
        for k in policies:
            e,_,t=min((errs(train,[predict(r,k,t) for r in train]),-t,t) for t in thresholds);sel[k]=(e,t)
            for r in test:pred[k][r['id']]=predict(r,k,t)
        k=min(sel,key=lambda k:sel[k][0]);choices[g]={'policies':sel,'nested':k}
        for r in test:pred['nested'][r['id']]=pred[k][r['id']]
    n=sum(len(refs[r['id']]) for r in rows);nw=sum(len(refs[r['id']].split()) for r in rows); metrics={}
    for k,ps in pred.items():
        e=sum(L.distance(refs[i],p) for i,p in ps.items());we=sum(L.distance(refs[i].split(),p.split()) for i,p in ps.items());metrics[k]=dict(errors=e,CER=e/n,word_errors=we,WER=we/nw)
    oracle=sum(min(L.distance(refs[r['id']],s) for s in [r['base'],*r['ss']]) for r in rows)
    report=dict(chars=n,words=nw,lines=len(rows),fit_lines=len(fit),marks=ms,candidates=sum(len(r['ss']) for r in rows),single_edit_oracle_errors=oracle,metrics=metrics,choices=choices,scope='Repeated development; baseline predictions preselected on this set; threshold and family selection only on other dev groups; no independent test or new image forward passes.')
    out.mkdir(parents=True,exist_ok=True); (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));(out/'predictions.json').write_text(json.dumps(pred,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False),flush=True)
Counter=C.Counter
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
