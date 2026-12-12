"""Fit-only OCR confusion channel from real aligned word crops."""
import argparse,collections as C,json,math,sys
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v159'))
from marks import norm,read,load

def run(root,out):
 d=root/'MAKHZAN_v141/data';refs={r['id']:norm(r['reference']) for r in load(d/'dev100_references.jsonl')};rows=read(root/'v161/candidates.json');fit=read(root/'v126/expanded.json');gs=sorted({r['group'] for r in rows});assert not set(gs)&{r['group'] for r in fit}
 def edits(a,b):return [(a[e.src_pos] if e.tag!='insert' else '',b[e.dest_pos] if e.tag!='delete' else '') for e in L.editops(a,b)]
 for r in rows:r['f']=np.asarray(r['f']).reshape(-1,10)
 for typ in ['all','nastaliq']:
  cc=C.Counter();tot=C.Counter();pairs=C.Counter();src=C.Counter();supports=C.defaultdict(set)
  for r in fit:
   if typ!='all' and r['script']!=typ:continue
   if not r['wrong']:continue
   a,b=norm(r['wrong']),norm(r['word']);cc.update(edits(a,b));tot.update(a);tot['']+=len(a)+1;pairs[a,b]+=1;src[a]+=1;supports[a,b].add(r['group'])
  for r in rows:
   a=r['base'];ch=[]
   for l,u,b in r['ops']:
    w=a[l:u];es=edits(w,b);ch.append([sum(math.log((cc[x,y]+.1)/(tot[x]+1)) for x,y in es),math.log1p(pairs[w,b]),len(supports[w,b]),pairs[w,b]/max(1,src[w])])
   r[typ]=np.asarray(ch).reshape(-1,4)
 policies=[(typ,mode,v,l) for typ in ['all','nastaliq'] for mode in ['channel','pairs','support'] for v in [0,.5,1] for l in [0,.25]];ts=[0,.25,.5,1,2,3,4,6,8,1e9]
 def predict(r,k,t):
  typ,mode,v,l=k;f=r['f'];ch=r[typ];a=r['base'];visual=f[:,7:].mean(1);val=v*visual+l*f[:,0]+(ch[:,0]+5*f[:,3] if mode=='channel' else 2*ch[:,1]+ch[:,3]);taken=[]
  for j in np.argsort(-val,kind='stable'):
   if val[j]<=t:break
   if f[j,5] or (mode!='channel' and ch[j,1]==0) or (mode=='support' and ch[j,2]<2):continue
   p,q,w=r['ops'][j]
   if any(p<u and l<q for l,u,_ in taken):continue
   taken.append((p,q,w))
  for p,q,w in sorted(taken,reverse=True):a=a[:p]+w+a[q:]
  return norm(a)
 base={r['id']:r['base'] for r in rows};ps={'baseline':base,'nested':{},**{str(k):{} for k in policies}};choices={}
 for g in gs:
  tr=[r for r in rows if r['group']!=g];te=[r for r in rows if r['group']==g];sel={}
  for k in policies:
   e,_,t=min((sum(L.distance(refs[r['id']],predict(r,k,t)) for r in tr),-t,t) for t in ts);sel[k]=(e,t)
   for r in te:ps[str(k)][r['id']]=predict(r,k,t)
  k=min(sel,key=lambda k:sel[k][0]);choices[g]={'family':str(k),'threshold':sel[k][1]}
  for r in te:ps['nested'][r['id']]=ps[str(k)][r['id']]
 n=sum(len(refs[i]) for i in base);nw=sum(len(refs[i].split()) for i in base);metrics={}
 for k,p in ps.items():
  diff=[L.distance(refs[i],s)-L.distance(refs[i],base[i]) for i,s in p.items()];e=sum(L.distance(refs[i],s) for i,s in p.items());w=sum(L.distance(refs[i].split(),s.split()) for i,s in p.items());metrics[k]=dict(errors=e,CER=e/n,word_errors=w,WER=w/nw,improved=sum(x<0 for x in diff),worse=sum(x>0 for x in diff))
 report=dict(fit_pairs=sum(bool(r['wrong']) for r in fit),nastaliq_pairs=sum(bool(r['wrong']) and r['script']=='nastaliq' for r in fit),families=len(policies),metrics=metrics,choices=choices,scope='Real fit-only OCR crop errors; repeated dev thresholds selected on other groups; no independent test.')
 out.mkdir(exist_ok=True,parents=True);(out/'channel_report.json').write_text(json.dumps(report,indent=2));(out/'channel_predictions.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2));print(sorted((v['errors'],k,v['word_errors']) for k,v in metrics.items())[:15]);print('nested',metrics['nested'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
