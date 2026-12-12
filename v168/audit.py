"""Verify v159 IDs against v167's pinned manifest and test consensus on older cached OCR (proxy only)."""
import argparse,hashlib,json
from pathlib import Path
from zipfile import ZipFile
from rapidfuzz.distance import Levenshtein as L
from guarded import norm,combine


def run(root,kit):
    with ZipFile(kit) as z:
        m=z.read('data/dev100/manifest.jsonl'); r=z.read('data/dev100_references.jsonl')
    mh,rh=map(lambda b:hashlib.sha256(b).hexdigest(),(m,r))
    assert mh=='b5f4e36a3d3403807b6c71066210e14aee8d22d59706f4edcf84f4188597f309'
    assert rh=='de87e14bfc89f6ca94284a545e453cb45385fd130cd09adbecf176d87b43ef9e'
    groups={x['id']:str(x['group']) for x in map(json.loads,m.splitlines()) if x['script']=='nastaliq' and str(x['group']) in {'1482','2017','2300','3496','971'}}
    ref={x['id']:norm(x['reference']) for x in map(json.loads,r.splitlines()) if x['id'] in groups}
    def read(path,key):
        x=json.loads((root/path).read_text()); v=x[key] if isinstance(x,dict) else {r['id']:r['pred'][key] for r in x}
        assert set(v)==set(ref);return {i:norm(s) for i,s in v.items()}
    def metric(pred):
        e=sum(L.distance(s,pred[i]) for i,s in ref.items());w=sum(L.distance(s.split(),pred[i].split()) for i,s in ref.items());n=sum(map(len,ref.values()));nw=sum(len(s.split()) for s in ref.values())
        return dict(errors=e,CER=e/n,word_errors=w,WER=w/nw)
    base=read('v159/word_visual_predictions.json','lexical'); assert metric(base)['errors']==273 and metric(base)['word_errors']==182
    scenarios=[('late_related',base,[read('v122/predictions.json','shape_joint_fixed'),read('v137/predictions.json','v125_transfer_word_ctc_fixed'),read('v150/exact_predictions.json','single_fit_benefit_harm_True_0')]),('early_rag_related',read('v118/predictions.json','v112_plus_rag_only_fixed'),[read('v118/predictions.json','v110'),read('v118/predictions.json','v112'),read('v118/predictions.json','old_local')])]
    results={}
    for name,g,streams in scenarios:
        results[name]={'guided':metric(g),'direct':[metric(x) for x in streams]}
        for mode in ('codepoint','atomic','word_guard','fallback'):
            p=combine(g,streams,mode); results[name][mode]={**metric(p),'changed_lines':sum(p[i]!=g[i] for i in g)}
    return dict(lines=len(ref),chars=sum(map(len,ref.values())),words=sum(len(s.split()) for s in ref.values()),manifest_sha256=mh,references_sha256=rh,exact_v159_id_match=True,v159=metric(base),proxy=results,scope='Older correlated cached OCR outputs, not v167 vision readings. No new v167 CER, no independent test. Policies fixed before scoring proxy.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--kit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(a.root,a.kit),indent=2)+'\n');print(a.out.read_text())
