"""Reference-separated evaluation with exact sample coverage and archive audit."""
from __future__ import annotations
import argparse, hashlib, json, statistics, unicodedata
from pathlib import Path
from collections import Counter

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def norm(text):
    return " ".join(unicodedata.normalize("NFC", text).translate(str.maketrans("يكى","یکی")).split())

def read_rows(path):
    p = Path(path)
    rows = json.loads(p.read_text()) if p.suffix == ".json" else [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Expected nonempty list in {p}")
    return rows

def index(rows):
    out = {}
    for row in rows:
        ident = row["id"]
        if ident in out or not isinstance(ident,str) or not ident:
            raise ValueError(f"Invalid or duplicate ID: {ident}")
        out[ident] = row
    return out

def write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n")

def write_jsonl(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))

def dist(a,b):
    if len(a) < len(b): a,b = b,a
    prev = list(range(len(b)+1))
    for i,x in enumerate(a,1):
        curr=[i]
        for j,y in enumerate(b,1):
            curr.append(min(prev[j]+1,curr[-1]+1,prev[j-1]+(x!=y)))
        prev=curr
    return prev[-1]

def manifest(path, verify_images=True):
    p=Path(path); rows=index(read_rows(p))
    for row in rows.values():
        if set(row) != {"id","image","sha256","group","page","script"}:
            raise ValueError("Unexpected manifest fields; references must stay separate")
        f=(p.parent / row["image"]).resolve()
        if not f.is_relative_to(p.parent.resolve()): raise ValueError("Unsafe image path")
        if verify_images and sha(f)!=row["sha256"]: raise ValueError(f"Image hash mismatch: {row['id']}")
    return rows

def audit(root):
    root=Path(root); splits={}
    for name in ("fit","inner","dev100"):
        path=root/name/"manifest.jsonl"; items=manifest(path)
        refs=index(read_rows(root/f"{name}_references.jsonl"))
        if set(items)!=set(refs) or any(not norm(r["reference"]) for r in refs.values()):
            raise ValueError(f"Reference/manifest mismatch: {name}")
        splits[name]=items
    overlap={}
    for a,b in (("fit","inner"),("fit","dev100"),("inner","dev100")):
        d={k:len({r[k] for r in splits[a].values()} & {r[k] for r in splits[b].values()}) for k in ("id","sha256","group","page")}
        overlap[f"{a}:{b}"]=d
        if any(d.values()): raise ValueError(f"Split overlap: {a} {b} {d}")
    return {"scope":"Previously exposed development corpus; not independent test. Hash, ID, group, page checks only.",
        "splits":{k:{"lines":len(v),"groups":len({r["group"] for r in v.values()}),"scripts":dict(Counter(r["script"] for r in v.values())),
                     "manifest_sha256":sha(root/k/"manifest.jsonl")} for k,v in splits.items()},
        "overlap":overlap}

def metrics(ids, refs, preds, transform=norm):
    pairs=[(transform(refs[i]["reference"]), transform(preds[i]["prediction"])) for i in ids]
    chars=sum(len(x) for x,_ in pairs); words=sum(len(x.split()) for x,_ in pairs)
    ce=sum(dist(x,y) for x,y in pairs); we=sum(dist(x.split(),y.split()) for x,y in pairs)
    return {"n":len(ids),"chars":chars,"words":words,"errors":ce,"word_errors":we,
            "CER":ce/chars if chars else None,"WER":we/words if words else None}

def evaluate(manifest_path, refs_path, prediction_paths, *, ids=None, base=None):
    rows=manifest(manifest_path,False); refs=index(read_rows(refs_path))
    if set(refs)!=set(rows): raise ValueError("Reference coverage mismatch")
    ids=list(rows) if ids is None else list(ids)
    if not ids or len(ids)!=len(set(ids)) or not set(ids)<=set(rows): raise ValueError("Invalid selected IDs")
    preds={}
    for name,p in prediction_paths.items():
        pred=index(read_rows(p))
        if not set(ids)<=set(pred) or not set(pred)<=set(rows):
            raise ValueError(f"Missing selected IDs or unexpected IDs in {name}")
        if any(not isinstance(pred[i].get("prediction"),str) for i in ids):
            raise ValueError(f"Invalid predictions in {name}")
        preds[name]=pred
    if base and base not in preds: raise ValueError("Unknown base")
    report={"scope":"Development only, fixed ID coverage; CER includes spaces and preserves diacritics/ZWNJ.",
        "manifest_sha256":sha(manifest_path),"reference_sha256":sha(refs_path),
        "prediction_sha256":{n:sha(p) for n,p in prediction_paths.items()},
        "subsets":{}}
    for subset in ["all"]+sorted({rows[i]["script"] for i in ids}):
        selected=[i for i in ids if subset=="all" or rows[i]["script"]==subset]
        results={}
        for name,p in preds.items():
            r=metrics(selected,refs,p)
            r["strict_NFC"]=metrics(selected,refs,p,lambda s:unicodedata.normalize("NFC",s))
            r["groups"]=len({rows[i]["group"] for i in selected})
            r["empty"]=sum(not norm(p[i]["prediction"]) for i in selected)
            r["truncated"]=sum(bool(p[i].get("possibly_truncated",False)) for i in selected) if all("possibly_truncated" in p[i] for i in selected) else None
            ratios=[len(norm(p[i]["prediction"]))/max(1,len(norm(refs[i]["reference"]))) for i in selected]
            r["median_prediction_reference_length_ratio"]=statistics.median(ratios)
            if base:
                delta=[dist(norm(refs[i]["reference"]),norm(preds[base][i]["prediction"]))-dist(norm(refs[i]["reference"]),norm(p[i]["prediction"])) for i in selected]
                r["wins_ties_losses"]=[sum(d>0 for d in delta),sum(d==0 for d in delta),sum(d<0 for d in delta)]
            results[name]=r
        if base:
            # Uses labels, not a deployable method.
            selected_best={i:min((p[i] for p in preds.values()),key=lambda r:dist(norm(refs[i]["reference"]),norm(r["prediction"]))) for i in selected}
            results["reference_oracle_diagnostic_only"]=metrics(selected,refs,selected_best)
        report["subsets"][subset]=results
    return report

def replay_archive(folder,out):
    p=Path(folder); out=Path(out)
    paths={n:p/f"{n}.jsonl" for n in ("htr_frozen","qwen","churro","lighton")}
    historical=json.loads((p/"compare.json").read_text())
    for name,path in paths.items():
        if sha(path)!=historical["predictions_sha256"][name]: raise ValueError(f"Archive hash mismatch: {name}")
    for item,key in [("manifest.jsonl","manifest_sha256"),("dev100_references.jsonl","references_sha256")]:
        if sha(p/item)!=historical[key]: raise ValueError("Archive dataset hash mismatch")
    provenance={}
    for n in ("qwen","churro","lighton"):
        meta=json.loads((p/f"{n}.jsonl.meta.json").read_text())
        if meta["output_sha256"]!=sha(paths[n]) or meta["manifest_sha256"]!=historical["manifest_sha256"]:
            raise ValueError(f"GPU provenance mismatch: {n}")
        provenance[n]={k:meta[k] for k in ("repo","revision","device","dtype","n","torch","transformers","peak_allocated_bytes","seconds_total_excluding_model_load")}
    full=evaluate(p/"manifest.jsonl",p/"dev100_references.jsonl",paths,base="htr_frozen")
    for subset,models in historical["metrics"].items():
        for name,m in models.items():
            measured=full["subsets"][subset][name]
            for k in ("n","chars","words","errors","word_errors"):
                if measured[k]!=m[k]: raise ValueError(f"Historical metric mismatch {subset}/{name}/{k}")
    frozen=read_rows(p/"v122.json")
    anchor=out/"private_anchor43.jsonl"
    write_jsonl(anchor,[{"id":r["id"],"prediction":r["pred"]["shape_joint_fixed"]} for r in frozen])
    cpu={n:p/f"{n}.jsonl" for n in ("cpu_lexical","cpu_agreement") if (p/f"{n}.jsonl").is_file()}
    subset=evaluate(p/"manifest.jsonl",p/"dev100_references.jsonl",{"cpu_anchor_v122":anchor,**cpu,**{n:v for n,v in paths.items() if n!="htr_frozen"}},ids=[r["id"] for r in frozen],base="cpu_agreement" if "cpu_agreement" in cpu else "cpu_anchor_v122")
    if "cpu_agreement" in cpu:
        m=subset["subsets"]["all"]["cpu_agreement"]
        if (m["n"],m["chars"],m["errors"],m["word_errors"])!=(43,2258,272,181):
            raise ValueError("Final CPU agreement counts do not match main README")
    return {"status":"Recomputed and verified all historical counts from raw predictions; no new model inference.",
            "gpu_provenance":provenance,"dev100":full,"dev43":subset}

if __name__=="__main__":
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("audit");a.add_argument("data");a.add_argument("--out",required=True)
    a=s.add_parser("replay");a.add_argument("archive");a.add_argument("--out",required=True)
    a=s.add_parser("score");a.add_argument("--manifest",required=True);a.add_argument("--references",required=True);a.add_argument("--prediction",nargs="+",required=True,help="name=path");a.add_argument("--out",required=True);a.add_argument("--base")
    args=p.parse_args()
    if args.cmd=="audit": report=audit(args.data)
    elif args.cmd=="replay": report=replay_archive(args.archive,Path(args.out).parent)
    else:
        pairs=[x.split("=",1) for x in args.prediction]
        if len(dict(pairs))!=len(pairs): raise ValueError("Duplicate method name")
        report=evaluate(args.manifest,args.references,dict(pairs),base=args.base)
    write_json(args.out,report)
    print(f"Saved {args.out}")
