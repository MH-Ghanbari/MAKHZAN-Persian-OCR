"""Post-hoc cross-architecture agreement and nonconflicting union audit. No dev labels in rules."""
from train import *
def changes(a,b):return {(o.src_start,o.src_end,b[o.dest_start:o.dest_end]) for o in L.opcodes(a,b) if o.tag!='equal'}
def conflicts(x,y):
 a,b,_=x;c,d,_=y
 return (a<d and c<b) or (a==b and c<=a<=d) or (c==d and a<=c<=b)
def apply(a,edits):
 for l,r,v in sorted(edits,reverse=True):a=a[:l]+v+a[r:]
 return norm(a)
def run(root,out):
 a=read(root/'v159/word_visual_predictions.json')['lexical'];b=read(root/'v172/conservative_predictions.json');c=read(out/'predictions.json')['learned_all'];p={k:{} for k in ['agreement','safe_union','v172','v173']}
 assert set(a)==set(b)==set(c)
 for i,s in a.items():
  x,y=changes(s,b[i]),changes(s,c[i]);common=x&y;union=common|{v for v in x-y if not any(conflicts(v,w) for w in y-x)}|{v for v in y-x if not any(conflicts(v,w) for w in x-y)};p['agreement'][i]=apply(s,common);p['safe_union'][i]=apply(s,union);p['v172'][i]=b[i];p['v173'][i]=c[i]
 write(out/'merge_predictions.json',p)
 ref={r['id']:norm(r['reference']) for r in map(json.loads,(root/'MAKHZAN_v141/data/dev100_references.jsonl').read_text().splitlines()) if r['id'] in a};n=sum(map(len,ref.values()));nw=sum(len(w.split()) for w in ref.values());m={}
 for k,q in p.items():
  e=sum(L.distance(ref[i],s) for i,s in q.items());w=sum(L.distance(ref[i].split(),s.split()) for i,s in q.items());m[k]=dict(errors=e,CER=e/n,word_errors=w,WER=w/nw,changed_lines=sum(s!=a[i] for i,s in q.items()))
 rep=dict(scope='Post-hoc exploratory merge of frozen outputs; no labels in merge rules; same exposed dev; not a new held-out result.',metrics=m);write(out/'merge_report.json',rep);print(rep)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
