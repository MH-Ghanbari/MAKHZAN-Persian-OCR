"""Choose by inner micro CER, then WER, then stable key. Never open dev references."""
import json
import torch

from data171 import DATA, RUN, audit, digest, manifest, metrics, refs, write
from pipeline import (MODELS, TIGHT, export_lm, import_lm, model_inputs,
                      posteriors, setup)
from search import consensus, make_lm, readout


def main():
    audit()
    torch.set_num_threads(2)
    readers, codec = setup()
    export_lm(make_lm(codec))
    lm = import_lm(codec)
    paths = {i: DATA / "inner" / r["image"] for i, r in manifest("inner").items()}
    ref = refs("inner")
    pred = {}
    for family in ("multi", "full", "views"):
        pred.update(json.loads((RUN / (family+"-inner-predictions.json")).read_text()))
    modes = ("lm35", "lm65")
    for view in TIGHT:
        posts = posteriors(readers, paths, view, [*MODELS, "pool"])
        for name, lp in posts.items():
            for mode in ((*modes, "greedy", "ctc") if view == "trim" else modes):
                key = f"{name}/{view}/{mode}"
                out = readout(lp, lm, mode)
                if key in pred:
                    assert out == pred[key], key
                pred[key] = out
                print(key, metrics(ref, out)["errors"], flush=True)
    for name in (*MODELS, "pool"):
        for mode in modes:
            pred[f"{name}/tightvote/{mode}"] = consensus([pred[f"{name}/{v}/{mode}"] for v in TIGHT])
    assert all(p.keys() == ref.keys() for p in pred.values())
    scores = {key: metrics(ref, p) for key, p in pred.items()}
    select = min(scores, key=lambda k: (scores[k]["errors"], scores[k]["word_errors"], k))
    print("Selected", select, scores[select], flush=True)
    benchmarks = list(dict.fromkeys([select, "multi/1.35/greedy", "full/1.35/greedy",
                                    "multi/trim/greedy", "trim/trim/greedy", "multi/trim/lm65"]))
    write(RUN / "inner-predictions.json", pred)
    write(RUN / "selection.json", dict(selected=select, benchmarks=benchmarks,
                                      inner=scores, sha256=model_inputs(),
                                      fit_digest=digest(DATA / "fit_references.jsonl"),
                                      inner_digest=digest(DATA / "inner_references.jsonl")))
    print("Frozen", digest(RUN / "selection.json"), flush=True)


if __name__ == "__main__":
    main()
