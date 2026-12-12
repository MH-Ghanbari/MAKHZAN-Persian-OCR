"""Conservative whole-word consensus with fit-only lexical support and abstention."""
import argparse, json, math, unicodedata as U
from collections import Counter
from pathlib import Path
from rapidfuzz.distance import Levenshtein as L
from guarded import norm, clusters, load


def lexicon(path):
    return Counter(w for line in Path(path).read_text().splitlines() if line.strip() for w in norm(json.loads(line)['reference']).split())


def reconcile(guided, reads, freq):
    if len(reads)!=3: raise ValueError('Three direct readings required')
    g=norm(guided); rs=list(map(norm,reads)); a=g.split(); maps=[]
    for r in rs:
        b=r.split(); mapping={}
        for op in L.opcodes(a,b):
            if op.tag in ('equal','replace') and op.src_end-op.src_start==op.dest_end-op.dest_start:
                for i,j in zip(range(op.src_start,op.src_end),range(op.dest_start,op.dest_end)): mapping[i]=b[j]
        maps.append(mapping)
    out=a[:]; accepted=0
    for i,w in enumerate(a):
        if not all(i in m for m in maps): continue
        votes=Counter(m[i] for m in maps); v,n=votes.most_common(1)[0]
        if v==w or n<2 or maps[0][i]!=v: continue
        if L.distance(clusters(w),clusters(v))>2: continue
        # No restoration based on shared model error alone: require attested variant.
        # Two-vote corrections demand stronger evidence than unanimous corrections.
        ratio=(freq[v]+.25)/(freq[w]+.25)
        if freq[v]<1 or ratio < (2 if n==3 else 4): continue
        out[i]=v; accepted+=1
    return norm(' '.join(out)),accepted


def combine(guide,streams,freq):
    if len(streams)!=3 or not guide or any(set(s)!=set(guide) for s in streams): raise ValueError('Reading ID mismatch')
    return {i:reconcile(guide[i],[s[i] for s in streams],freq)[0] for i in sorted(guide)}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--guided',required=True);p.add_argument('--direct',nargs=3,required=True);p.add_argument('--fit-references',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=combine(load(a.guided),[load(p) for p in a.direct],lexicon(a.fit_references))
    with a.output.open('x',encoding='utf-8') as f:
        for i,s in result.items(): f.write(json.dumps({'id':i,'prediction':s},ensure_ascii=False)+'\n')
