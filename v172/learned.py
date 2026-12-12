"""Conservative joint visual/lexical edits; select using simulated high-quality inner anchors only."""
import argparse,collections as C,json,math,random,re
from pathlib import Path
import joblib,numpy as np
from rapidfuzz.distance import Levenshtein as L
from local_visual import norm,read,load,dump,clusters,features

def run(root,out):
 d=root/'MAKHZAN_v141/data';r=read(root/'v124/patches.json');z=np.load(root/'v124/patches.npz');x=features(z['x'],z['word']);m=joblib.load(out/'model.joblib');z=np.clip(m['scaler'].transform(x),-8,8);fam=np.array([v['family'] for v in r]);probs={}
 for f,model in m['letter_models'].items():
  ii=np.flatnonzero(fam==f);a=list(model.classes_);p=model.predict_log_proba(z[ii]);
  for i,s in zip(ii,p):probs[int(i)]=(a,s,np.log([max(r[i]['ctc_family'].get(c,0),1e-8) for c in a]))
 fit=load(d/'fit_references.jsonl');freq=C.Counter(w for x in fit for w in norm(x['reference']).split());inner={x['id']:norm(x['reference']) for x in load(d/'inner_references.jsonl')};anchors={x['id']:norm(x['pred']['shape_joint_fixed']) for x in read(root/'v122/predictions.json')};base=read(root/'v159/word_visual_predictions.json')['lexical'];look={(x['split'],x['id'],x['pos']):i for i,x in enumerate(r)}
 def mapping(s,t,id,split):
  a,ap=clusters(s);b,bp=clusters(t);mp={}
  for o in L.opcodes([v[0] for v in a],[v[0] for v in b]):
   if o.tag=='equal' or (o.tag=='replace' and o.src_end-o.src_start==o.dest_end-o.dest_start):
    for j,k in zip(range(o.src_start,o.src_end),range(o.dest_start,o.dest_end)):
     i=look.get((split,id,bp[k]));
     if i is not None and a[j][0] in probs[i][0]:mp[j]=i
  return a,mp
 def candidates(a,mp):
  # Candidate features computed for a fixed anchor. Only observed local image evidence and fit lexicon.
  ret=[]
  for j,i in mp.items():
   old=a[j][0];alphabet,vis,ctc=probs[i];k=alphabet.index(old);l=j;u=j+1
   while l and not a[l-1].isspace():l-=1
   while u<len(a) and not a[u].isspace():u+=1
   w=''.join(a[l:u]);
   for q,c in enumerate(alphabet):
    if c==old:continue
    v=''.join(a[l:j])+c+a[j][1:]+''.join(a[j+1:u]);vr=float(vis[q]-vis[k]);cr=float(ctc[q]-ctc[k]);lex=math.log((freq[v]+.25)/(freq[w]+.25));ret.append((j,c,vr,cr,lex,freq[v],l,u))
  return ret
 def predict(a,cands,p):
  vth,cth,lth,require=p;changed=set();b=a.copy()
  for j,c,v,q,l,f,start,end in sorted(cands,key=lambda x:-(x[2]+.25*x[3]+x[4])):
   if v<=vth or q<=cth or l<=lth or (require and not f) or any(t in changed for t in range(start,end)):continue
   b[j]=c+a[j][1:];changed.update(range(start,end))
  return norm(''.join(b))
 # Fit-only three-way expected edit gain (benefit/neutral/harm) from actual local
 # CTC mistakes injected at several strengths. Inner threshold selection uses the same fixed protocol.
 from sklearn.ensemble import HistGradientBoostingClassifier
 def simulate(texts,split,seed,repeats):
  rng=random.Random(seed);ret=[]
  for rate in [.15,.3,.5,.7,1.]:
   for trial in range(repeats):
    for id,t in texts.items():
     a,mp=mapping(t,t,id,split);b=a.copy()
     for j,i in mp.items():
      al,v,q=probs[i];c=al[int(q.argmax())]
      if c!=a[j][0] and rng.random()<rate:b[j]=c+a[j][1:]
     ret.append((t,b,candidates(b,mp),a))
  return ret
 def feat(a,q):
  j,c,v,ct,l,f,start,end=q
  return [v,ct,l,math.log1p(f),math.log1p(freq[''.join(a[start:end])]),end-start,j-start,end-j-1,ord(a[j][0]),ord(c),int(len(a[j])>1)]
 train=simulate({x['id']:norm(x['reference']) for x in fit},'fit',172,2);xx=[];yy=[]
 for _,a,cs,t in train:
  for q in cs:
   j,c=q[:2];xx.append(feat(a,q));yy.append(2 if c==t[j][0] else 0 if a[j][0]==t[j][0] else 1)
 model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=2,random_state=172).fit(np.asarray(xx),yy)
 joblib.dump(model,out/'learned_ranker.joblib',compress=3);print('fit ranker',len(yy),dict(C.Counter(yy)),flush=True)
 def scored(a,cs):
  if not cs:return []
  p=model.predict_proba(np.array([feat(a,q) for q in cs]));return sorted(zip(cs,p[:,2]-p[:,0]),key=lambda v:-v[1])
 def predict_rank(a,sc,th,attested):
  b=a.copy();used=set()
  for (j,c,v,q,l,f,start,end),score in sc:
   if score<=th or (attested and not f) or any(t in used for t in range(start,end)):continue
   b[j]=c+a[j][1:];used.update(range(start,end))
  return norm(''.join(b))
 data=simulate(inner,'inner',173,3);data=[(t,a,scored(a,cs)) for t,a,cs,_ in data];baseline=sum(L.distance(t,''.join(a)) for t,a,_ in data);grid=[]
 for th in [0,.025,.05,.1,.15,.2,.3,.4,.5,.7,.9,1.1]:
  for at in [True,False]:
   e=sum(L.distance(t,predict_rank(a,sc,th,at)) for t,a,sc in data);ch=sum(predict_rank(a,sc,th,at)!=norm(''.join(a)) for t,a,sc in data);grid.append((e,ch,th,at))
 e,ch,th,at=min(grid,key=lambda x:(x[0],x[1],-x[2],not x[3]));policy=(th,at);print('inner synthetic',len(data),baseline,e,ch,policy,flush=True)
 pred={}
 for id,s in base.items():
  a,mp=mapping(s,anchors[id],id,'dev100');pred[id]=predict_rank(a,scored(a,candidates(a,mp)),*policy)
 dump(out/'learned_predictions.json',pred)
 refs={x['id']:norm(x['reference']) for x in load(d/'dev100_references.jsonl') if x['id'] in base};n=sum(map(len,refs.values()));nw=sum(len(x.split()) for x in refs.values());metrics={}
 for k,ps in [('baseline',base),('learned',pred)]:
  errs=sum(L.distance(refs[i],s) for i,s in ps.items());we=sum(L.distance(refs[i].split(),s.split()) for i,s in ps.items());metrics[k]=dict(errors=errs,CER=errs/n,word_errors=we,WER=we/nw,changed_lines=sum(s!=base[i] for i,s in ps.items()))
 rep=dict(scope='Fit-only learned expected gain ranker, using fit visual models on their training images (optimistic fit probabilities); threshold on simulated inner anchors; cached image crops, not fresh full-line inference; no independent test.',inner_instances=len(data),inner_baseline_errors=baseline,inner_selected_errors=e,inner_changed_lines=ch,policy=dict(zip(['threshold','attested'],policy)),policies=len(grid),fit_examples=len(yy),fit_classes=dict(C.Counter(yy)),metrics=metrics);dump(out/'learned_report.json',rep);print(json.dumps(rep,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
