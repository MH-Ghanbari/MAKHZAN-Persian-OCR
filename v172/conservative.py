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
 # Simulate stronger anchors than raw CTC by randomly retaining correct glyphs. Actual local
 # misclassification candidates, not random characters. The same seeds/policies are fixed here.
 rng=random.Random(172);data=[]
 for rate in [.3,.5,.7]:
  for trial in range(5):
   for id,t in inner.items():
    a,mp=mapping(t,t,id,'inner');b=a.copy()
    for j,i in mp.items():
     al,v,q=probs[i];c=al[int(q.argmax())]
     if c!=a[j][0] and rng.random()<rate:b[j]=c+a[j][1:]
    data.append((t,b,candidates(b,mp)))
 policies=[(v,c,l,f) for v in [0,1,2,3,4,6] for c in [-4,0,1,2] for l in [0,1,2] for f in [True]]+[(1e9,0,0,True)]
 baseline=sum(L.distance(t,''.join(a)) for t,a,_ in data);grid=[]
 for p in policies:
  e=sum(L.distance(t,predict(a,c,p)) for t,a,c in data);ch=sum(predict(a,c,p)!=norm(''.join(a)) for t,a,c in data);grid.append((e,ch,p))
 e,ch,policy=min(grid,key=lambda x:(x[0],x[1],-x[2][0]));print('inner synthetic',len(data),baseline,e,ch,policy,flush=True)
 pred={}
 for id,s in base.items():
  a,mp=mapping(s,anchors[id],id,'dev100');pred[id]=predict(a,candidates(a,mp),policy)
 dump(out/'conservative_predictions.json',pred)
 refs={x['id']:norm(x['reference']) for x in load(d/'dev100_references.jsonl') if x['id'] in base};n=sum(map(len,refs.values()));nw=sum(len(x.split()) for x in refs.values());metrics={}
 for k,ps in [('baseline',base),('conservative',pred)]:
  errs=sum(L.distance(refs[i],s) for i,s in ps.items());we=sum(L.distance(refs[i].split(),s.split()) for i,s in ps.items());metrics[k]=dict(errors=errs,CER=errs/n,word_errors=we,WER=we/nw,changed_lines=sum(s!=base[i] for i,s in ps.items()))
 rep=dict(scope='Fit-only visual model and lexicon; simulated inner high-quality anchors using actual CTC confusions; fixed policy before dev scoring; cached visual crops, not standalone OCR; no independent test.',inner_instances=len(data),inner_baseline_errors=baseline,inner_selected_errors=e,inner_changed_lines=ch,policy=dict(zip(['visual_margin','local_ctc_margin','lexical_log_ratio','attested'],policy)),policies=len(policies),metrics=metrics);dump(out/'conservative_report.json',rep);print(json.dumps(rep,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
