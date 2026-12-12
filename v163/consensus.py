"""CPU experiment: family-balanced edit voting and attested mark transfer."""
import argparse, collections as C, json, math, re, sys
from pathlib import Path
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v159'))
from marks import norm,strip,read,load

SOURCES={'early':('v118/predictions.json',['v112','v112_plus_rag_only_fixed','v112_plus_rag_only']), 'shape':('v122/predictions.json',['shape_joint_fixed','shape_joint_nested','visual_language_joint_nested']), 'word':('v125/pair_joint_predictions.json',['context_real_pair_nested','real_pair_nested','v123_control_nested']), 'transfer':('v137/predictions.json',['v125_transfer_word_ctc_fixed','v125_transfer_word_ctc_nested','v125_replay_nested']), 'single':('v150/exact_predictions.json',['single_fit_benefit_harm_True_0','single_fit_harm_strong_True_0','single_fit_gain_True_0','single_fit_risk_True_0']), 'pair':('v150/exact_predictions.json',['pair_fit_benefit_harm_True_0','pair_balanced_benefit_harm_True_0','pair_balanced_gain_True_0','pair_balanced_harm_strong_True_0']), 'listwise':('v150/listwise_predictions.json',['best_0.03','gain_0.03','soft_0.03'])}
def run(root,out):
 d=root/'MAKHZAN_v141/data';refs={r['id']:norm(r['reference']) for r in load(d/'dev100_references.jsonl')}; base=read(root/'v159/word_visual_predictions.json')['lexical']; original=read(root/'v159/word_visual_predictions.json')['baseline']; groups={r['id']:r['group'] for r in read(root/'v150/exact_predictions.json')}; gs=sorted(set(groups.values())); lex=C.defaultdict(C.Counter); support=C.defaultdict(set); fg={r['id']:r['group'] for r in load(d/'fit/manifest.jsonl')}; assert not set(fg.values())&set(gs)
 for r in load(d/'fit_references.jsonl'):
  for w in norm(r['reference']).split():lex[strip(w)][w]+=1;support[w].add(fg[r['id']])
 # Transfer only the already accepted mark edits to alternate strings with exact word alignment.
 def transfer(i,s):
  a=original[i].split(); b=base[i].split(); w=s.split(); mapping={}
  for o in L.opcodes(a,b):
   if o.tag=='replace' and o.src_end-o.src_start==o.dest_end-o.dest_start:
    for j,k in zip(range(o.src_start,o.src_end),range(o.dest_start,o.dest_end)):
     if strip(a[j])==strip(b[k]):mapping[j]=b[k]
  for o in L.opcodes(a,w):
   if o.tag=='equal':
    for j,k in zip(range(o.src_start,o.src_end),range(o.dest_start,o.dest_end)):
     if j in mapping:w[k]=mapping[j]
  return ' '.join(w)
 models={}
 for family,(path,keys) in SOURCES.items():
  data=read(root/path);models[family]={k:{r['id']:transfer(r['id'],norm(r['pred'][k])) for r in data} for k in keys}
 rows={}
 for i,a in base.items():
  counts=C.defaultdict(dict)
  for f,ms in models.items():
   local=C.Counter()
   for p in ms.values():
    s=p[i];local.update((o.src_start,o.src_end,s[o.dest_start:o.dest_end]) for o in L.opcodes(a,s) if o.tag!='equal')
   for op,n in local.items():counts[op][f]=n/len(ms)
  rows[i]=counts
 def render(a,ops):
  for l,u,v in sorted(ops,reverse=True):a=a[:l]+v+a[u:]
  return norm(a)
 families=[(mode,near) for mode in ['sum','max','count','late','weighted'] for near in [False,True]];ts=[.24,.49,.74,.99,1.49,1.99,2.49,2.99,3.99,4.99,1e9]
 def predict(i,k,t):
  mode,near=k;a=base[i];scores=[]
  for (l,u,v),votes in rows[i].items():
   if strip(a[l:u])==strip(v) or L.distance(a[l:u],v)>3:continue
   if near and not any(f in votes for f in ['single','pair','listwise']):continue
   if mode=='sum':val=sum(votes.values())
   elif mode=='max':val=max(votes.values())
   elif mode=='count':val=len(votes)
   elif mode=='late':val=sum(votes.get(f,0) for f in ['single','pair','listwise'])
   else:val=sum(n*(1 if f in ['single','pair','listwise'] else .5) for f,n in votes.items())
   scores.append((val,l,u,v))
  taken=[]
  for val,l,u,v in sorted(scores,reverse=True):
   if val<=t:break
   if any(l<=q and p<=u for p,q,_ in taken):continue
   taken.append((l,u,v))
  return render(a,taken)
 # Baseline explicitly competes with each policy; choose thresholds on other groups only.
 ps={'baseline':base,'nested':{},**{str(k):{} for k in families}};choices={}
 for g in gs:
  tr=[i for i in base if groups[i]!=g];te=[i for i in base if groups[i]==g];sel={}
  for k in families:
   e,_,t=min((sum(L.distance(refs[i],predict(i,k,t)) for i in tr),-t,t) for t in ts);sel[k]=(e,t)
   for i in te:ps[str(k)][i]=predict(i,k,t)
  k=min(sel,key=lambda k:sel[k][0]);choices[g]={'family':str(k),'threshold':sel[k][1]}
  for i in te:ps['nested'][i]=ps[str(k)][i]
 # Also evaluate fixed alternative policies with transferred marks, no fitting here.
 for f,ms in models.items():
  for k,p in ms.items():ps[f'{f}:{k}']=p
 n=sum(len(refs[i]) for i in base);nw=sum(len(refs[i].split()) for i in base);metrics={}
 for k,p in ps.items():
  diff=[L.distance(refs[i],p[i])-L.distance(refs[i],base[i]) for i in base];e=sum(L.distance(refs[i],p[i]) for i in base);w=sum(L.distance(refs[i].split(),p[i].split()) for i in base);metrics[k]=dict(errors=e,CER=e/n,word_errors=w,WER=w/nw,improved=sum(x<0 for x in diff),worse=sum(x>0 for x in diff))
 report=dict(lines=len(base),groups=len(gs),chars=n,words=nw,source_families=len(models),source_policies=sum(map(len,models.values())),candidates=sum(map(len,rows.values())),metrics=metrics,choices=choices,scope='Exploratory repeatedly exposed dev; sources share ancestry, not independent; thresholds exclude outer group but upstream policies selected on same set; no fresh image inference.')
 out.mkdir(exist_ok=True,parents=True);(out/'report.json').write_text(json.dumps(report,indent=2));(out/'predictions.json').write_text(json.dumps(ps,ensure_ascii=False,indent=2));print(sorted((v['errors'],k,v['word_errors']) for k,v in metrics.items())[:20]);print('nested',metrics['nested'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
