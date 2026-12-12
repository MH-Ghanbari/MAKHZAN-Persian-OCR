"""Reference-free alternatives for guided historical Persian OCR consensus."""
import argparse
import json
import unicodedata as U
from collections import Counter
from pathlib import Path
from rapidfuzz.distance import Levenshtein as L


def norm(s):
    return ' '.join(U.normalize('NFC', s).translate(str.maketrans('يكى','یکی')).split())


def clusters(s):
    result=[]
    for c in s:
        if U.category(c).startswith('M') and result and not result[-1].isspace():
            result[-1]+=c
        else:
            result.append(c)
    return result


def align(a,b):
    slots=[()]*(2*len(a)+1)
    slots[1::2]=[(c,) for c in a]
    for op,i,j in L.editops(a,b):
        if op=='insert': slots[2*i]+=(b[j],)
        elif op=='delete': slots[2*i+1]=()
        else: slots[2*i+1]=(b[j],)
    return slots


def unanimous(guided,reads,atomic=True):
    tokenize=clusters if atomic else list
    a=tokenize(guided)
    cols=zip(*(align(a,tokenize(r)) for r in [guided,*reads]))
    return norm(''.join(''.join(v[0] if len(set(v))==1 else old) for old,*v in cols))


def medoid(reads):
    return min(reads,key=lambda s:sum(L.distance(s,t) for t in reads))


def guarded(guided,reads,mode='word_guard'):
    if len(reads)!=3: raise ValueError('Expected ink, context, historical readings')
    g=norm(guided); r=list(map(norm,reads))
    if mode=='codepoint': return unanimous(g,r,False)
    if mode=='atomic': return unanimous(g,r)
    if mode not in ('word_guard','fallback'): raise ValueError('Unknown mode')
    # Use a whole-word mapping only when the alignment has one-to-one cardinality.
    a=g.split(); maps=[]
    for s in r:
        b=s.split(); mapping={}
        for op in L.opcodes(a,b):
            if op.tag in ('equal','replace') and op.src_end-op.src_start==op.dest_end-op.dest_start:
                for i,j in zip(range(op.src_start,op.src_end),range(op.dest_start,op.dest_end)):
                    mapping[i]=b[j]
        maps.append(mapping)
    out=a[:]
    for i,w in enumerate(a):
        if not all(i in m for m in maps): continue
        ink,context,hist=[m[i] for m in maps]
        if ink==context==hist: out[i]=ink
        elif ink==hist and ink!=w and L.distance(clusters(w),clusters(ink))<=2:
            # Two complementary prompt roles agree on a complete nearby word.
            out[i]=ink
    s=norm(' '.join(out))
    if mode=='fallback':
        # Reject a strongly divergent edition only if all three direct strings are close.
        m=medoid(r); diameter=max(L.distance(x,y) for x in r for y in r)
        if diameter<=max(1,.10*len(m)) and min(L.distance(g,x) for x in r)>=max(3,.35*len(m)):
            return unanimous(m,r)
    return s


def load(path):
    result={}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        row=json.loads(line); i=row['id']; s=row['prediction']
        if not isinstance(i,str) or not i or i in result or not isinstance(s,str): raise ValueError('Invalid or duplicate reading')
        result[i]=s
    if not result: raise ValueError('Empty readings')
    return result


def combine(guide,streams,mode):
    if len(streams)!=3 or not guide or any(set(s)!=set(guide) for s in streams): raise ValueError('Reading ID mismatch')
    return {i:guarded(guide[i],[s[i] for s in streams],mode) for i in sorted(guide)}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--guided',required=True);p.add_argument('--direct',nargs=3,required=True);p.add_argument('--mode',choices=['codepoint','atomic','word_guard','fallback'],default='atomic');p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    result=combine(load(a.guided),[load(s) for s in a.direct],a.mode)
    with a.output.open('x',encoding='utf-8') as f:
        for i,s in result.items(): f.write(json.dumps({'id':i,'prediction':s},ensure_ascii=False)+'\n')
