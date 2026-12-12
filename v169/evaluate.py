"""Stress test on labeled inner lines with simulated reader errors and older real OCR proxy."""
import argparse,json,random
from pathlib import Path
from rapidfuzz.distance import Levenshtein as L
from guarded import norm,guarded
from risk_guard import lexicon,reconcile

def read(p):return json.loads(p.read_text())
def lines(p):return {r['id']:norm(r['reference']) for r in map(json.loads,p.read_text().splitlines())}
def metric(ref,p):
    n=sum(map(len,ref.values()));nw=sum(len(s.split()) for s in ref.values());e=sum(L.distance(s,p[i]) for i,s in ref.items());w=sum(L.distance(s.split(),p[i].split()) for i,s in ref.items());return dict(errors=e,chars=n,CER=e/n,word_errors=w,words=nw,WER=w/nw)
def evaluate(ref,g,streams,freq):
    results={'guided':g}; modes=['codepoint','atomic','word_guard','fallback'];
    for mode in modes:results[mode]={i:guarded(g[i],[s[i] for s in streams],mode) for i in g}
    results['risk_guard']={i:reconcile(g[i],[s[i] for s in streams],freq)[0] for i in g}
    return {k:{**metric(ref,p),'changed_lines':sum(p[i]!=g[i] for i in g)} for k,p in results.items()}
def main(root):
    d=root/'MAKHZAN_v141/data';freq=lexicon(d/'fit_references.jsonl');inner=lines(d/'inner_references.jsonl');
    groups=lambda s:{r['group'] for r in map(json.loads,(d/s/'manifest.jsonl').read_text().splitlines())}
    assert not groups('fit')&groups('inner') and not groups('fit')&groups('dev100') and not groups('inner')&groups('dev100')
    rng=random.Random(169);families=['بپتث','جچحخ','رزژ','سش','کگ','فق','عغ','دذ'];sub={c:[x for x in f if x!=c] for f in families for c in f}
    def corrupt(w):
        pos=[i for i,c in enumerate(w) if c in sub];
        if pos and rng.random()<.7:
            j=rng.choice(pos);return w[:j]+rng.choice(sub[w[j]])+w[j+1:]
        if len(w)>1:
            j=rng.randrange(len(w));return w[:j]+w[j+1:]
        return w
    stress={}
    for scenario,gp,common,ind in [('independent',.10,0,.12),('correlated',.06,.14,.05),('edition_noise',.25,.04,.06)]:
        ref={};g={};ss=[{}, {}, {}]
        for trial in range(10):
            for i,s in inner.items():
                k=f'{trial}:{i}';ref[k]=s;ws=s.split(); gw=[];rw=[[],[],[]]
                for w in ws:
                    gw.append(corrupt(w) if rng.random()<gp else w);shared=corrupt(w) if rng.random()<common else w
                    for a in rw:a.append(corrupt(shared) if rng.random()<ind else shared)
                g[k]=' '.join(gw)
                for t,a in zip(ss,rw):t[k]=' '.join(a)
        stress[scenario]=evaluate(ref,g,ss,freq)
    def get(path,key):
        x=read(root/path);p=x[key] if isinstance(x,dict) else {r['id']:r['pred'][key] for r in x};return {i:norm(s) for i,s in p.items()}
    base=get('v159/word_visual_predictions.json','lexical');ref={i:s for i,s in lines(d/'dev100_references.jsonl').items() if i in base};assert set(ref)==set(base)
    proxy={}
    for name,g,streams in [('late_related',base,[get('v122/predictions.json','shape_joint_fixed'),get('v137/predictions.json','v125_transfer_word_ctc_fixed'),get('v150/exact_predictions.json','single_fit_benefit_harm_True_0')]),('early_rag_related',get('v118/predictions.json','v112_plus_rag_only_fixed'),[get('v118/predictions.json','v110'),get('v118/predictions.json','v112'),get('v118/predictions.json','old_local')])]:
        assert set(g)==set(ref) and all(set(s)==set(ref) for s in streams);proxy[name]=evaluate(ref,g,streams,freq)
    return dict(seed=169,inner_lines=len(inner),trials=10,fit_vocabulary=len(freq),stress=stress,proxy=proxy,scope='Simulated errors on inner reference strings, not image inference. Real proxy uses older cached correlated OCR. No v167 readings, no new v167 CER or independent test.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(main(a.root),indent=2)+'\n')
