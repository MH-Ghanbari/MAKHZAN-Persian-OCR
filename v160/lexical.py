"""Conservative fit-only word frequency correction for common similar Persian letters."""
import argparse,collections as C,json,math,re,sys
from pathlib import Path
import numpy as np,torch
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v159'))
from marks import norm,strip,read,load,score
FAMILIES=['بپتثنیٮ','جچحخ','دذ','رزژ','سشڛ','صض','طظ','عغ','فق','کگ','ههۀ','اوآ']
def run(root,out):
 torch.set_num_threads(2);d=root/'MAKHZAN_v141/data';m={r['id']:r['group'] for r in load(d/'fit/manifest.jsonl')};lex=C.Counter();grp=C.defaultdict(set);big=C.Counter();variants=C.defaultdict(set)
 for r in load(d/'fit_references.jsonl'):
  ws=norm(r['reference']).split()
  for w in ws:lex[w]+=1;grp[w].add(m[r['id']]);variants[strip(w)].add(w)
  big.update(zip(['^']+ws,ws+['$']))
 old=read(root/'v150/exact_predictions.json');ref={r['id']:norm(r['reference']) for r in load(d/'dev100_references.jsonl')};p159=read(root/'v159/word_visual_predictions.json')['lexical'];codec={v:int(k) for k,v in read(root/'base/v33/codec.json').items() if int(k)};rows=[]
 for r in old:
  i=r['id'];a=norm(r['pred']['single_fit_benefit_harm_True_0']);ws=list(re.finditer(r'\S+',a));words=[w.group() for w in ws];ops=[];ss=[];ff=[]
  for j,w in enumerate(words):
   vs=set(variants[strip(w)]);prev=words[j-1] if j else '^';nex=words[j+1] if j+1<len(words) else '$';
   for k,ch in enumerate(w):
    for family in FAMILIES:
     if ch in family:vs.update(w[:k]+v+w[k+1:] for v in family if v!=ch)
   for v in sorted(vs):
    if v==w or lex[v]<2 or L.distance(v,w)>2:continue
    ismark=strip(v)==strip(w);prior=math.log((lex[v]+.15)/(lex[w]+.15));bg=math.log((big[prev,v]+.3)/(big[prev,w]+.3))+math.log((big[v,nex]+.3)/(big[w,nex]+.3));ops.append((ws[j].start(),ws[j].end(),v));ss.append(norm(a[:ws[j].start()]+v+a[ws[j].end():]));ff.append([prior,bg,len(grp[v]),ismark,len(w)])
  p=torch.load(root/'base/v112/posteriors'/f'{i}.pt',weights_only=True);p0=torch.load(root/'base/v59/posteriors'/f'{i}.pt',weights_only=True)[0];vals=[]
  for lp in [p0,p['persian'],p['arabic']]:
   z=score(lp,[a]+ss,codec);vals.append(z[1:]-z[0])
  f=np.column_stack([np.asarray(ff).reshape(-1,5),np.nan_to_num(np.array(vals).T,nan=-30,posinf=-30,neginf=-30)]);rows.append(dict(id=i,group=r['group'],base=a,ops=ops,f=f))
 policies={'marks_only':(0,0,1),'marks_context':(.5,0,1),'letters_only':(0,0,0),'letters_context':(.5,0,0),'letters_visual':(.25,.25,0),'all_lexical':(0,0,2),'all_context':(.5,0,2),'all_visual':(.25,.25,2)};ts=[1,2,3,4,5,6,8,1e9]
 def predict(r,key,t):
  b,v,k=policies[key];f=r['f'];s=r['base'];val=f[:,0]+b*f[:,1]+v*f[:,5:].mean(1);taken=[]
  for j in np.argsort(-val,kind='stable'):
   if val[j]<=t:break
   if (k!=2 and f[j,3]!=k) or (not f[j,3] and (f[j,2]<2 or f[j,4]<3)):continue
   l,u,w=r['ops'][j]
   if any(l<q and p<u for p,q,_ in taken):continue
   taken.append((l,u,w))
  for l,u,w in sorted(taken,reverse=True):s=s[:l]+w+s[u:]
  return norm(s)
 ps={'v150':{r['id']:r['base'] for r in rows},'v159':p159,'nested':{},**{k:{} for k in policies}};choices={}
 for g in sorted({r['group'] for r in rows}):
  train=[r for r in rows if r['group']!=g];test=[r for r in rows if r['group']==g];sel={}
  for k in policies:
   e,_,t=min((sum(L.distance(ref[r['id']],predict(r,k,t)) for r in train),-t,t) for t in ts);sel[k]=(e,t)
   for r in test:ps[k][r['id']]=predict(r,k,t)
  k=min(sel,key=lambda k:sel[k][0]);choices[g]={'policies':sel,'nested':k}
  for r in test:ps['nested'][r['id']]=ps[k][r['id']]
 n=sum(len(ref[r['id']]) for r in rows);nw=sum(len(ref[r['id']].split()) for r in rows);met={}
 for k,p in ps.items():
  e=sum(L.distance(ref[i],s) for i,s in p.items());we=sum(L.distance(ref[i].split(),s.split()) for i,s in p.items());met[k]=dict(errors=e,CER=e/n,word_errors=we,WER=we/nw)
 report=dict(candidates=sum(len(r['ops']) for r in rows),metrics=met,choices=choices,scope='Exploratory repeated development; fit-only word frequencies and manuscript support; fixed family or outer group family selection, based on previously exposed v150 predictions.')
 out.mkdir(exist_ok=True,parents=True);(out/'report.json').write_text(json.dumps(report,indent=2));(out/'predictions.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2));print(json.dumps(report),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
