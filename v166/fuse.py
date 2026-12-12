"""Fuse newly inferred line CTC evidence with cached candidates; group-nested calibration."""
import collections as C,json,sys,unicodedata as U
from pathlib import Path
import numpy as np,torch
from rapidfuzz.distance import Levenshtein as L
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
R=Path(__file__).resolve().parent;P=R.parent;Q=R/'mixed' if '--mixed' in sys.argv else R;torch.set_num_threads(3)
sys.path.insert(0,str(P/'v159'));from marks import norm,strip,read,load
rows=read(P/'v157/locked.json');a=np.load(P/'v157/features.npz');X=a['X'];K=a['kind'];p=read(P/'v159/word_visual_predictions.json');base=p['lexical'];original=p['baseline'];refs={r['id']:norm(r['reference']) for r in load(P/'MAKHZAN_v141/data/dev100_references.jsonl')};post=torch.load(Q/'dev_posteriors.pt',weights_only=True);vocab=torch.load(Q/'line_model.pt',weights_only=True)['vocab']
def transfer(i,s):
 a=original[i].split();b=base[i].split();w=s.split();mapping={}
 for o in L.opcodes(a,b):
  if o.tag=='replace' and o.src_end-o.src_start==o.dest_end-o.dest_start:
   for j,k in zip(range(o.src_start,o.src_end),range(o.dest_start,o.dest_end)):
    if strip(a[j])==strip(b[k]):mapping[j]=b[k]
 for o in L.opcodes(a,w):
  if o.tag=='equal':
   for j,k in zip(range(o.src_start,o.src_end),range(o.dest_start,o.dest_end)):
    if j in mapping:w[k]=mapping[j]
 return ' '.join(w)
def ctc(lp,ss):
 out=np.full(len(ss),np.nan);ys=[];ix=[];T=len(lp)
 for i,s in enumerate(ss):
  y=[vocab.get(c,-1) for c in s[::-1]]
  if y and min(y)>0 and len(y)+sum(a==b for a,b in zip(y,y[1:]))<=T:ys.append(y);ix.append(i)
 with torch.inference_mode():
  for i in range(0,len(ys),64):
   z=ys[i:i+64];n=len(z);out[ix[i:i+n]]=-torch.nn.functional.ctc_loss(lp[:,None,:].expand(-1,n,-1).contiguous(),torch.tensor(sum(z,[])),torch.full((n,),T),torch.tensor(list(map(len,z))),reduction='none').numpy()
 return out
G=[];Y=[];A=[];I=[];off=0
for r in rows:
 i=r['id'];n=r['nprev'];I.extend(range(off,off+n));off+=len(r['strings']);r['ix']=np.arange(len(G),len(G)+n);r['s']=[transfer(i,s) for s in r['strings'][:n]];b=base[i];ed=np.array([max(1,L.distance(b,s)) for s in r['s']]);z=ctc(post[i],[b]+r['s']);d=z[1:]-z[0];ok=np.isfinite(d);A.extend(np.column_stack([np.where(ok,d/ed,0),np.where(ok,d/len(post[i]),0),ok]));G.extend([r['group']]*n);Y.extend([L.distance(refs[i],b)-L.distance(refs[i],s) for s in r['s']]);print(i,int(ok.sum()),flush=True)
X=X[I];K=K[I];G=np.array(G);Y=np.array(Y);A=np.array(A);groups=set(G);cache={};scache={}
def fit(gs,vis):
 key=(tuple(sorted(gs)),vis)
 if key not in cache:
  m=np.isin(G,list(gs))&(K==0);Z=np.column_stack([X,A]) if vis else X;sc=StandardScaler().fit(Z[m]);Z=np.clip(sc.transform(Z),-8,8);cnt=C.Counter(G[m]);w=np.array([1/cnt[g] for g in G[m]]);w/=w.mean();p,h=[LogisticRegression(C=.1,max_iter=400).fit(Z[m],t[m],sample_weight=w).predict_proba(Z)[:,1] for t in (Y>0,Y<0)];cache[key]=p-.35*h
 return cache[key]
def scores(gs,vis):
 key=(tuple(sorted(gs)),vis)
 if key not in scache:scache[key]=np.mean([fit(gs,vis)]+[fit(gs-{g},vis) for g in sorted(gs)],axis=0)
 return scache[key]
policies=[(vis,w) for vis in (False,True) for w in (0,.025,.05,.1,.2)];ts=[.05,.1,.2,.3,.4,.45,.5,.55,.6,.65,.7,.8,.9,1e9]
def pick(r,gs,k):
 vis,w=k;ix=r['ix'];v=scores(gs,vis)[ix]+w*np.tanh(A[ix,0]/3);j=int(v.argmax());return float(v[j]),r['s'][j]
def pred(r,v,s,t):return s if v>t else base[r['id']]
ps={'baseline':base,'nested':{},**{str(k):{} for k in policies}};choices={}
for g in sorted(groups):
 gs=groups-{g};tr=[r for r in rows if r['group'] in gs];te=[r for r in rows if r['group']==g];sel={}
 for k in policies:
  cc=[(r,*pick(r,gs-{r['group']},k)) for r in tr];e,_,t=min((sum(L.distance(refs[r['id']],pred(r,v,s,t)) for r,v,s in cc),-t,t) for t in ts);sel[k]=(e,t)
  for r in te:ps[str(k)][r['id']]=pred(r,*pick(r,gs,k),t)
 k=min(sel,key=lambda k:sel[k][0]);choices[g]={'family':str(k),'threshold':sel[k][1]}
 for r in te:ps['nested'][r['id']]=ps[str(k)][r['id']]
 print('fold',g,choices[g],flush=True)
n=sum(len(refs[i]) for i in base);nw=sum(len(refs[i].split()) for i in base);met={}
for k,p in ps.items():
 diff=[L.distance(refs[i],s)-L.distance(refs[i],base[i]) for i,s in p.items()];e=sum(L.distance(refs[i],s) for i,s in p.items());w=sum(L.distance(refs[i].split(),s.split()) for i,s in p.items());met[k]=dict(errors=e,CER=e/n,word_errors=w,WER=w/nw,improved=sum(x<0 for x in diff),worse=sum(x>0 for x in diff))
report=dict(lines=len(rows),chars=n,words=nw,candidates=len(Y),finite=int(A[:,2].sum()),families=len(policies),metrics=met,choices=choices,scope='Fresh auxiliary line inference, cached lattice; other-group calibration; upstream baseline repeatedly exposed; no independent test.');(Q/'fusion_report.json').write_text(json.dumps(report,indent=2));(Q/'fusion_predictions.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2));print(json.dumps(met,indent=2))
