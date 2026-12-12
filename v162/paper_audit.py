"""Paired document-level descriptive audit; not an independent test."""
import argparse, json,sys
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'v159'))
from marks import norm,read,load

def run(root,out):
    p=read(root/'v159/word_visual_predictions.json'); groups={r['id']:r['group'] for r in read(root/'v150/exact_predictions.json')};refs={r['id']:norm(r['reference']) for r in load(root/'MAKHZAN_v141/data/dev100_references.jsonl')}
    native={r['id']:r['predictions'] for r in read(root/'base/v112/native_predictions.json')}; models={k:p[k] for k in ['baseline','lexical','nested']}
    for k in ['persian','arabic']:
        if all(i in native for i in groups):models['native_'+k]={i:norm(native[i][k]) for i in groups}
    table=[]
    for g in sorted(set(groups.values())):
        ids=[i for i in groups if groups[i]==g];table.append(dict(group=g,lines=len(ids),chars=sum(len(refs[i]) for i in ids),words=sum(len(refs[i].split()) for i in ids),errors={k:sum(L.distance(refs[i],v[i]) for i in ids) for k,v in models.items()},word_errors={k:sum(L.distance(refs[i].split(),v[i].split()) for i in ids) for k,v in models.items()}))
    n=sum(r['chars'] for r in table);nw=sum(r['words'] for r in table);metrics={k:dict(errors=sum(r['errors'][k] for r in table),CER=sum(r['errors'][k] for r in table)/n,word_errors=sum(r['word_errors'][k] for r in table),WER=sum(r['word_errors'][k] for r in table)/nw) for k in models}
    rng=np.random.default_rng(42);idx=rng.integers(len(table),size=(10000,len(table)));chars=np.array([r['chars'] for r in table]);d=np.array([r['errors']['baseline']-r['errors']['lexical'] for r in table]);delta=100*d[idx].sum(1)/chars[idx].sum(1)
    audit=dict(lines=len(groups),groups=len(table),chars=n,words=nw,metrics=metrics,group_table=table,paired_group_bootstrap_gain_pp=np.quantile(delta,[.025,.5,.975]).tolist(),scope='Descriptive only: 5 groups, repeated development, policy selected on same data; bootstrap does not account for model selection and is not confirmatory.')
    out.mkdir(exist_ok=True,parents=True);(out/'paper_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root,a.out)
