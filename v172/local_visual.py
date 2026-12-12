"""Fit-only local shape and mark classifiers; calibration on inner aligned patches."""
import argparse,json,re,unicodedata as U,collections as C
from pathlib import Path
import cv2,numpy as np,joblib
from rapidfuzz.distance import Levenshtein as L
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

def norm(s):return re.sub(r'\s+',' ',U.normalize('NFC',s).translate(str.maketrans({'ي':'ی','ك':'ک','ى':'ی'}))).strip()
def read(p):return json.loads(p.read_text())
def load(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def clusters(s):
 a=[];pos=[]
 for i,c in enumerate(s):
  if U.combining(c) and a and not a[-1].isspace():a[-1]+=c
  else:a.append(c);pos.append(i)
 return a,pos

def features(x,w):
 h=cv2.HOGDescriptor((48,48),(16,16),(8,8),(8,8),9);out=[]
 for a,b in zip(x,w):
  a=255-a;ink=255-b[0];ix=np.flatnonzero(b[1].max(0));center=int(ix.mean()) if len(ix) else 48
  small=np.zeros((4,4));n,_,stats,cent=cv2.connectedComponentsWithStats((a>110).astype(np.uint8))
  for v,(cx,cy) in zip(stats[1:],cent[1:]):
   if v[4]<65:small[min(3,int(cy/12)),min(3,int(cx/12))]+=1
  local=ink[:,max(0,center-12):min(96,center+13)]
  out.append(np.r_[h.compute(a).ravel(),cv2.resize(a,(12,12),interpolation=cv2.INTER_AREA).ravel()/255,cv2.resize(ink,(24,12),interpolation=cv2.INTER_AREA).ravel()/255,a.mean(1)/255,a.mean(0)/255,local.mean(1)/255,small.ravel(),center/96,len(ix)/96])
 return np.array(out,dtype=np.float32)

def run(root,out):
 cv2.setNumThreads(1);out.mkdir(exist_ok=True,parents=True);d=root/'MAKHZAN_v141/data';r=read(root/'v124/patches.json');z=np.load(root/'v124/patches.npz');X=features(z['x'],z['word']);refs={s:{x['id']:norm(x['reference']) for x in load(d/f'{s}_references.jsonl')} for s in ['fit','inner']};anchors={x['id']:norm(x['pred']['shape_joint_fixed']) for x in read(root/'v122/predictions.json')};refs['dev100']=anchors
 groups={s:{x['group'] for x in r if x['split']==s} for s in refs};assert not groups['fit']&groups['inner'] and not groups['fit']&groups['dev100'] and not groups['inner']&groups['dev100']
 fit,inner,dev=[np.array([i for i,x in enumerate(r) if x['split']==s]) for s in ['fit','inner','dev100']];chars=np.array([x['char'] for x in r]);fam=np.array([x['family'] for x in r]);marks=[]
 for x in r:
  t=refs[x['split']][x['id']];i=x['pos'];assert t[i]==x['char'];j=i+1
  while j<len(t) and U.combining(t[j]):j+=1
  marks.append(t[i+1:j])
 marks=np.array(marks);sc=StandardScaler().fit(X[fit]);Z=np.clip(sc.transform(X),-8,8);print('features',X.shape,'fit/inner/dev',len(fit),len(inner),len(dev),flush=True)
 models={};post={};ctc={}
 for g in sorted(set(fam)):
  tr=fit[fam[fit]==g];ii=np.flatnonzero(fam==g);model=LogisticRegression(C=.025,max_iter=220).fit(Z[tr],chars[tr]);models[int(g)]=model;alphabet=list(model.classes_);a=model.predict_log_proba(Z[ii]);b=np.log([[max(r[i]['ctc_family'].get(c,0),1e-8) for c in alphabet] for i in ii]);
  for k,i in enumerate(ii):post[int(i)]=(alphabet,a[k]);ctc[int(i)]=b[k]
 print('letter models fitted',flush=True)
 def probs(i,w):a,p=post[i];return a,ctc[i]+w*p
 grid=[]
 for w in [.25,.5,1,2]:
  for th in [0,.5,1,2,3,5,1e9]:
   e=ch=0
   for i in inner:
    a,p=probs(int(i),w);old=int(ctc[int(i)].argmax());k=int(p.argmax());k=k if p[k]-p[old]>th else old;e+=a[k]!=chars[i];ch+=k!=old
   grid.append(dict(weight=w,threshold=th,errors=int(e),changes=int(ch)))
 choice=min(grid,key=lambda v:(v['errors'],v['changes'],-v['threshold']));initial=sum(post[int(i)][0][int(ctc[int(i)].argmax())]!=chars[i] for i in inner);print('inner letter',initial,choice,flush=True)
 y=(marks!='').astype(int);mgrid=[];mm={}
 for c in [.001,.01,.05]:
  model=LogisticRegression(C=c,max_iter=300).fit(Z[fit],y[fit]);mm[c]=model;mgrid.append(dict(C=c,AP=float(average_precision_score(y[inner],model.predict_proba(Z[inner])[:,1]))))
 c=max(mgrid,key=lambda v:v['AP'])['C'];mp=mm[c].predict_proba(Z)[:,1];counts=C.Counter(marks[fit[y[fit]==1]]);per=C.defaultdict(C.Counter)
 for i in fit[y[fit]==1]:per[chars[i]][marks[i]]+=1
 def marktype(c):return max(sorted(counts),key=lambda k:per[c][k]+.25*counts[k])
 mg=[]
 for th in [.01,.02,.03,.05,.075,.1,.15,.2,.3,.5,1.1]:
  p=[marktype(chars[i]) if mp[i]>th else '' for i in inner];mg.append(dict(threshold=th,errors=sum(L.distance(s,marks[i]) for i,s in zip(inner,p)),changes=sum(bool(s) for s in p)))
 mc=min(mg,key=lambda v:(v['errors'],v['changes'],-v['threshold']));print('inner marks',int(y[inner].sum()),mgrid,mc,flush=True)
 joblib.dump(dict(scaler=sc,letter_models=models,mark_model=mm[c],letter_policy=choice,mark_policy=mc,mark_counts=dict(counts),mark_by_char=dict(per)),out/'model.joblib',compress=3)
 baseline=read(root/'v159/word_visual_predictions.json')['lexical'];lookup={(r[i]['id'],r[i]['pos']):int(i) for i in dev};preds={k:{} for k in ['baseline','letters','marks','joint']};mapped=0
 for id,s in baseline.items():
  a,apos=clusters(s);b,bpos=clusters(anchors[id]);mapping={}
  for op in L.opcodes([x[0] for x in a],[x[0] for x in b]):
   if op.tag=='equal':
    for j,k in zip(range(op.src_start,op.src_end),range(op.dest_start,op.dest_end)):
     q=lookup.get((id,bpos[k]));
     if q is not None:mapping[j]=q
  mapped+=len(mapping);aa=a.copy();bb=a.copy();cc=a.copy()
  for j,i in mapping.items():
   alphabet,p=probs(i,choice['weight']);old=a[j][0]
   if old not in alphabet:continue
   k=int(p.argmax());letter=alphabet[k] if p[k]-p[alphabet.index(old)]>choice['threshold'] else old;mark=a[j][1:];newmark=marktype(old) if not mark and mp[i]>mc['threshold'] else mark;aa[j]=letter+mark;bb[j]=old+newmark;cc[j]=letter+newmark
  for k,p in [('baseline',s),('letters',''.join(aa)),('marks',''.join(bb)),('joint',''.join(cc))]:preds[k][id]=norm(p)
 dump(out/'predictions.json',preds) # frozen predictions before reading dev labels
 ref={x['id']:norm(x['reference']) for x in load(d/'dev100_references.jsonl') if x['id'] in baseline};assert set(ref)==set(baseline);n=sum(map(len,ref.values()));nw=sum(len(x.split()) for x in ref.values());metrics={}
 for k,p in preds.items():
  e=sum(L.distance(ref[i],s) for i,s in p.items());we=sum(L.distance(ref[i].split(),s.split()) for i,s in p.items());metrics[k]=dict(errors=e,CER=e/n,word_errors=we,WER=we/nw,changed_lines=sum(s!=baseline[i] for i,s in p.items()))
 rep=dict(scope='Fit-only training; inner policy selection on true-character-aligned patches (optimistic proxy); fresh classifier inference on cached image crops, not fresh full-line OCR; repeatedly exposed dev; no independent test.',fit_patches=len(fit),inner_patches=len(inner),dev_patches=len(dev),mapped_patches=mapped,fit_marked=int(y[fit].sum()),inner_marked=int(y[inner].sum()),inner_letter_initial_errors=int(initial),letter_policy=choice,mark_models=mgrid,mark_policy=mc,reference_chars=n,reference_words=nw,metrics=metrics);dump(out/'report.json',rep);print(json.dumps(rep,indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
