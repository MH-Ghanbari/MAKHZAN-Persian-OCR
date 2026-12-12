"""Calibrate visual word recovery on disjoint inner crops, then evaluate fixed policies."""
from train import *
import collections as C,re
from rapidfuzz import process

def run(root,out):
 torch.set_num_threads(3);fit,inner,dev,x,xi,xd=data(root);models=[];vocab=None
 for path in [out/'model.pt',out/'refined/model.pt']:
  ck=torch.load(path,weights_only=True);vocab=ck['vocab'];m=OCR(len(vocab)+4);m.load_state_dict(ck['state']);m.eval();models.append(m)
 d=root/'MAKHZAN_v141/data';load=lambda p:[json.loads(s) for s in p.read_text().splitlines() if s.strip()];freq=C.Counter(w for r in load(d/'fit_references.jsonl') for w in norm(r['reference']).split());lex=sorted(w for w in freq if len(w)<=16 and all(c in vocab for c in w));anchors={r['id']:norm(r['pred']['shape_joint_fixed']) for r in read(root/'v122/predictions.json')};base=read(root/'v159/word_visual_predictions.json')['lexical'];greed={r['id']:norm(r['text']) for r in read(root/'v127/features_locked.json') if r['split']=='inner'};iref={r['id']:norm(r['reference']) for r in load(d/'inner_references.jsonl')};strip=lambda s:''.join(c for c in s if not U.combining(c))
 def mapping(a,b):
  ret={}
  for op in L.opcodes([strip(v.group()) for v in a],[strip(v.group()) for v in b]):
   if op.tag in ('equal','replace') and op.src_end-op.src_start==op.dest_end-op.dest_start:
    for i,j in zip(range(op.src_start,op.src_end),range(op.dest_start,op.dest_end)):
     if L.distance(a[i].group(),b[j].group())<=2:ret[b[j].start()]=a[i]
  return ret
 def spans(s):return list(re.finditer(r'\S+',s))
 inner_map={i:mapping(spans(greed[i]),spans(t)) for i,t in iref.items()};dev_map={i:mapping(spans(t),spans(anchors[i])) for i,t in base.items()};cases=[];rng=np.random.default_rng(173)
 for j,r in enumerate(inner):
  t=norm(r['word']);w=inner_map[r['id']].get(r['start']);a=w.group() if w else t
  # Real aligned wrong anchors plus clean anchors; synthetic deletions only as a separate stress regime.
  cases.append(dict(split='clean',crop=j,word=t,truth=t,weight=1.0));
  if a!=t:cases.append(dict(split='real',crop=j,word=a,truth=t,weight=1.0))
  if len(t)>1:
   k=int(rng.integers(len(t)));a=t[:k]+t[k+1:];cases.append(dict(split='delete',crop=j,word=a,truth=t,weight=.25))
 inner_count=len(cases)
 for j,r in enumerate(dev):
  a=dev_map[r['id']].get(r['start']);
  if a is not None:cases.append(dict(split='dev',crop=j,word=a.group(),id=r['id'],start=a.start(),end=a.end()))
 # Freeze visual features for each crop, and a fit-only average image memory as a language control.
 with torch.inference_mode():
  enc=[]
  for m in models:
   hh,ll=zip(*(m.encode(b) for b in torch.cat([xi,xd]).split(64)));h=torch.cat(hh);l=torch.cat(ll).log_softmax(-1);prior=torch.cat([m.encode(b)[0] for b in x[::5].split(64)]).mean(0,keepdim=True);g=greedy(m,torch.cat([xi,xd]),vocab);enc.append((m,h,l,prior,g))
 def candidates(a,g):
  if not a or len(a)>16 or any(c not in vocab for c in a):return [a]
  hits=process.extract(a,lex,scorer=L.distance,score_cutoff=2,limit=None);hits=sorted(hits,key=lambda z:(z[1],-freq[z[0]],z[0]));one=[w for w,e,_ in hits if e==1];two=[w for w,e,_ in hits if e==2 and len(w)>len(a) and L.distance(a,w)==len(w)-len(a)];ws=[a]+one[:64]+two[:24];ws.extend(w for w in g if w and len(w)<=16 and L.distance(a,w)<=2 and all(c in vocab for c in w));return list(dict.fromkeys(ws))
 for r in cases:
  idx=r['crop']+(len(inner) if r['split']=='dev' else 0);r['idx']=idx;r['options']=candidates(r['word'],[e[4][idx] for e in enc]);r['offset']=0
 allw=[];allix=[]
 for r in cases:r['offset']=len(allw);allw.extend(r['options']);allix.extend([r['idx']]*len(r['options']))
 print('cases',C.Counter(r['split'] for r in cases),'candidates',len(allw),flush=True);ff=[]
 for m,h,l,prior,g in enc:
  a=[];b=[]
  for i in range(0,len(allw),256):
   w=allw[i:i+256];ii=allix[i:i+len(w)];a.extend(scores(m,h[ii],w,vocab));b.extend(scores(m,prior.expand(len(w),-1,-1),w,vocab))
  a=np.array(a);b=np.array(b);length=np.array([len(w) for w in allw]);lens=l[allix,length.clip(0,16)].numpy();ff.append(np.column_stack([a,a/(length+1),a-b,lens]))
 for r in cases:
  n=len(r['options']);i=r['offset'];a=r['word'];q=np.column_stack([f[i:i+n]-f[i] for f in ff]);q=np.column_stack([q,[math.log((freq[w]+.25)/(freq[a]+.25)) for w in r['options']],[L.distance(a,w) for w in r['options']]])
  r['f']=q;r['insert']=np.array([len(w)>len(a) and L.distance(a,w)==len(w)-len(a) for w in r['options']]);r['insert'][0]=True
  if r['split']!='dev':r['errors']=np.array([L.distance(r['truth'],w) for w in r['options']]);r['base_err']=r['errors'][0]
 def values(r,k):
  model,mode,wl,wx,kind=k;f=r['f'];q=(f[:,:4]+f[:,4:8])/2 if model=='mean' else f[:,0:4] if model=='first' else f[:,4:8];v=q[:,mode]+wl*q[:,3]+wx*f[:,8];v=v.copy();v[0]=0
  if kind=='insertion':v[~r['insert']]=-1e9
  return v
 policies=[(m,mode,wl,wx,kind) for m in ['first','refined','mean'] for mode in [0,1,2] for wl in [0,.5,1] for wx in [0,.5,1] for kind in ['insertion','all']];ths=[0,.25,.5,1,2,3,4,6,8,1e9];ic=cases[:inner_count];dc=cases[inner_count:];weights=np.array([r['weight'] for r in ic]);base_err=np.array([r['base_err'] for r in ic]);report={};selected={}
 for family in ['insertion','all']:
  grid=[]
  for k in policies:
   if k[-1]!=family:continue
   vv=[values(r,k) for r in ic];jj=np.array([v.argmax() for v in vv]);best=np.array([v[j] for v,j in zip(vv,jj)]);delta=np.array([r['errors'][j]-r['base_err'] for r,j in zip(ic,jj)])
   for th in ths:
    changed=best>th;gain=(delta*changed*weights).sum();grid.append((float(gain),int(changed.sum()),-th,k,th))
  gain,changes,_,k,th=min(grid);selected[family]=(k,th);report[family]=dict(policy=list(k),threshold=th,weighted_gain=-gain,changes=changes)
 print('selected',report,flush=True)
 preds={'baseline':base}
 for family,(k,th) in selected.items():
  edits=C.defaultdict(list)
  for r in dc:
   v=values(r,k);j=int(v.argmax());
   if j and v[j]>th:edits[r['id']].append((r['start'],r['end'],r['options'][j]))
  pred={}
  for i,s in base.items():
   for a,b,w in sorted(set(edits[i]),reverse=True):s=s[:a]+w+s[b:]
   pred[i]=norm(s)
  preds[family]=pred
 # Calibrate a learned edit-risk model with manuscript-held-out cross-fitting on inner only.
 from sklearn.linear_model import LogisticRegression
 from sklearn.preprocessing import StandardScaler
 from sklearn.ensemble import HistGradientBoostingClassifier
 for r in ic:r['group']=inner[r['crop']]['group']
 def feat(r):
  a=r['word'];ws=r['options'];return np.column_stack([r['f'],[len(w)-len(a) for w in ws],[math.log1p(freq[w]) for w in ws],np.full(len(ws),len(a)),np.full(len(ws),math.log1p(freq[a])),r['insert'].astype(float),[int(any(U.combining(c) for c in w)) for w in ws]])
 for r in cases:r['X']=feat(r)
 def learn(rr,kind):
  xx=[];yy=[];ww=[]
  for r in rr:
   n=len(r['options'])-1
   if n<1:continue
   xx.extend(r['X'][1:]);yy.extend(np.sign(r['base_err']-r['errors'][1:])+1);ww.extend([r['weight']/n]*n)
  X=np.asarray(xx);y=np.asarray(yy);w=np.asarray(ww);w/=w.mean()
  if kind=='linear':
   sc=StandardScaler().fit(X);mod=LogisticRegression(C=.1,max_iter=300).fit(np.clip(sc.transform(X),-8,8),y,sample_weight=w)
   return lambda x:mod.predict_proba(np.clip(sc.transform(x),-8,8))
  mod=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=3,random_state=173).fit(X,y,sample_weight=w)
  return mod.predict_proba
 def collect(rr,fun):
  if not rr:return []
  p=fun(np.concatenate([r['X'] for r in rr],axis=0));out=[];i=0
  for r in rr:n=len(r['options']);out.append(p[i:i+n]);i+=n
  return out
 g=sorted({r['group'] for r in ic});cross={};final={}
 for typ in ['linear','tree']:
  cv=[None]*len(ic)
  for h in g:
   tr=[r for r in ic if r['group']!=h];ii=[j for j,r in enumerate(ic) if r['group']==h];pp=collect([ic[j] for j in ii],learn(tr,typ))
   for j,v in zip(ii,pp):cv[j]=v
  cross[typ]=cv;final[typ]=collect(dc,learn(ic,typ))
 def pick(r,p,risk,th,kind):
  v=p[:,2]-risk*p[:,0];v[0]=-1e9
  if kind=='insertion':v[~r['insert']]=-1e9
  j=int(v.argmax());return j if v[j]>th else 0
 for family in ['insertion','all']:
  grid=[]
  for typ,pp in cross.items():
   for risk in [.5,1.,2.,4.]:
    for th in [0,.025,.05,.1,.2,.3,.4,.5,.7,.9,1.1]:
     jj=[pick(r,p,risk,th,family) for r,p in zip(ic,pp)];gain=sum(r['weight']*(r['errors'][j]-r['base_err']) for r,j in zip(ic,jj));grid.append((float(gain),sum(j!=0 for j in jj),-th,typ,risk,th))
  gain,ch,_,typ,risk,th=min(grid);key='learned_'+family;report[key]=dict(model=typ,risk=risk,threshold=th,weighted_gain=-gain,changes=ch,folds=g)
  edits=C.defaultdict(list)
  for r,p in zip(dc,final[typ]):
   j=pick(r,p,risk,th,family)
   if j:edits[r['id']].append((r['start'],r['end'],r['options'][j]))
  pred={}
  for i,s in base.items():
   for a,b,w in sorted(set(edits[i]),reverse=True):s=s[:a]+w+s[b:]
   pred[i]=norm(s)
  preds[key]=pred
 write(out/'predictions.json',preds) # lock before accessing dev reference strings
 ref={r['id']:norm(r['reference']) for r in load(d/'dev100_references.jsonl') if r['id'] in base};n=sum(map(len,ref.values()));nw=sum(len(w.split()) for w in ref.values());met={}
 for k,p in preds.items():
  e=sum(L.distance(ref[i],s) for i,s in p.items());w=sum(L.distance(ref[i].split(),s.split()) for i,s in p.items());met[k]=dict(errors=e,CER=e/n,word_errors=w,WER=w/nw,changed_lines=sum(s!=base[i] for i,s in p.items()))
 result=dict(scope='Fit-only training, inner calibration and manuscript-cross-fitted risk training using clean, real greedy-confusion and simulated deletion word anchors; fresh neural word-crop inference, cached line baseline; repeated dev, not independent test.',cases=dict(C.Counter(r['split'] for r in cases)),candidate_count=len(allw),policies=len(policies),inner_weighted_baseline=float((base_err*weights).sum()),choices=report,metrics=met,chars=n,words=nw);write(out/'fusion_report.json',result);print(result,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
