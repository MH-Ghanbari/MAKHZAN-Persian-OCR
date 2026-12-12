"""Fit-only phrase retrieval and exact cached CTC rescoring on CPU."""
import argparse,collections as C,json,math,re,sys
from pathlib import Path
import numpy as np,torch
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v159'))
from marks import norm,strip,read,load,score

def run(root,out,marks=False):
 torch.set_num_threads(2);d=root/'MAKHZAN_v141/data';fit=load(d/'fit_references.jsonl'); fg={r['id']:r['group'] for r in load(d/'fit/manifest.jsonl')}; groups={r['id']:r['group'] for r in read(root/'v150/exact_predictions.json')};assert not set(fg.values())&set(groups.values());refs={r['id']:norm(r['reference']) for r in load(d/'dev100_references.jsonl')};base=read(root/'v159/word_visual_predictions.json')['lexical'];uni=C.Counter();phr=C.Counter();sup=C.defaultdict(set);index=C.defaultdict(set)
 for r in fit:
  ws=norm(r['reference']).split();uni.update(ws)
  for n in (2,3,4):
   for j in range(len(ws)-n+1):
    p=tuple(ws[j:j+n]);phr[p]+=1;sup[p].add(fg[r['id']]);
    for w in set(p):index[strip(w)].add(p)
 codec={v:int(k) for k,v in read(root/'base/v33/codec.json').items() if int(k)};rows=[]
 for i,a in base.items():
  spans=list(re.finditer(r'\S+',a));ws=[m.group() for m in spans];ops=[];ss=[];ff=[];seen=set()
  for j in range(len(ws)):
   for n in (2,3,4):
    if j+n>len(ws):continue
    raw=tuple(ws[j:j+n]);s=' '.join(raw);cands=set().union(*(index[strip(w)] for w in raw if len(strip(w))>=2));l,u=spans[j].start(),spans[j+n-1].end()
    for p in sorted(cands):
     v=' '.join(p);dist=L.distance(s,v,score_cutoff=3)
     if not 0<dist<=min(3,n) or abs(len(p)-n)>1:continue
     # require shared complete word(s) and substantial phrase overlap
     shared=sum((C.Counter(map(strip,p))&C.Counter(map(strip,raw))).values())
     if shared<max(1,n-2) or (n==2 and max(len(s),len(v))<6):continue
     op=(l,u,v)
     if op in seen:continue
     seen.add(op);ops.append(op);ss.append(norm(a[:l]+v+a[u:]));ff.append([math.log((phr[p]+.15)/(phr[raw]+.15)),len(sup[p]),dist,shared,n,int(strip(s)==strip(v)),sum(math.log(uni[w]+.25) for w in p)-sum(math.log(uni[w]+.25) for w in raw)])
  vals=[];p=torch.load(root/'base/v112/posteriors'/f'{i}.pt',weights_only=True);p0=torch.load(root/'base/v59/posteriors'/f'{i}.pt',weights_only=True)[0]
  for lp in [p0,p['persian'],p['arabic']]:
   z=score(lp,[a]+ss,codec);vals.append(z[1:]-z[0])
  f=np.column_stack([np.asarray(ff).reshape(-1,7),np.nan_to_num(np.asarray(vals).T,nan=-50,posinf=-50,neginf=-50)]);rows.append(dict(id=i,group=groups[i],base=a,ops=ops,strings=ss,f=f))
 policies=[(v,l,m) for v in [0,.5,1] for l in [.5,1,2] for m in ['all','support','long']];ts=[0,1,2,3,4,6,8,12,1e9]
 def predict(r,k,t):
  v,l,m=k;f=r['f'];a=r['base'];val=v*f[:,7:].mean(1)+l*f[:,0]+.1*f[:,6];taken=[]
  for j in np.argsort(-val,kind='stable'):
   if val[j]<=t:break
   if bool(f[j,5])!=marks or (m=='support' and f[j,1]<2) or (m=='long' and f[j,4]<3):continue
   l,u,w=r['ops'][j]
   if any(l<q and p<u for p,q,_ in taken):continue
   taken.append((l,u,w))
  for l,u,w in sorted(taken,reverse=True):a=a[:l]+w+a[u:]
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
  diff=[L.distance(refs[i],s)-L.distance(refs[i],base[i]) for i,s in p.items()];e=sum(L.distance(refs[i],s) for i,s in p.items());w=sum(L.distance(refs[i].split(),s.split()) for i,s in p.items());metrics[k]=dict(errors=e,CER=e/n,word_errors=w,WER=w/nw,improved=sum(x<0 for x in diff),worse=sum(x>0 for x in diff))
 report=dict(phrases=len(phr),candidates=sum(len(r['ops']) for r in rows),beneficial=sum(L.distance(refs[r['id']],s)<L.distance(refs[r['id']],r['base']) for r in rows for s in r['strings']),families=len(policies),metrics=metrics,choices=choices,scope='Repeated development; phrase index fit-only; cached CTC, no independent test.')
 out.mkdir(exist_ok=True,parents=True);(out/('phrase_marks_report.json' if marks else 'phrase_report.json')).write_text(json.dumps(report,indent=2));(out/('phrase_marks_predictions.json' if marks else 'phrase_predictions.json')).write_text(json.dumps(ps,ensure_ascii=False,indent=2));print({k:report[k] for k in ['phrases','candidates','beneficial','families']});print(sorted((v['errors'],k,v['word_errors']) for k,v in metrics.items())[:15]);print('nested',metrics['nested'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--marks',action='store_true');a=p.parse_args();run(a.root,a.out,a.marks)
