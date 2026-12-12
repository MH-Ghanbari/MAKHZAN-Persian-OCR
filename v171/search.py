"""Generate image-only candidates. Tune on inner before running dev."""
import argparse
import json
import time

import torch

import hpmd
from data171 import RUN, WEIGHTS, audit, decode, digest, extract, metrics, refs, write
from decoder import Language, beam, vote
from train import SCALES, infer, load_features, restore

CONFIGS = {"greedy": None, "ctc": (0., 0.), "lm35": (.35, .9),
           "lm65": (.65, 1.65), "lm95": (.95, 2.4),
           "long35": (.35, 2.3), "long65": (.65, 3.1), "long95": (.95, 3.8)}


def reader(name):
    base, _ = hpmd.load_model(WEIGHTS)
    path = RUN / (name + ".pt")
    assert digest(path) == json.loads((RUN / (name+".json")).read_text())["checkpoint_sha256"]
    model, codec = restore(base, path)
    if name == "full":
        base.conv.load_state_dict(torch.load(path, weights_only=True)["conv"])
    return base, model, codec


def make_lm(codec):
    return Language(refs("fit").values(), codec)


def readout(logps, lm, mode):
    if mode == "greedy":
        return {i: decode(lp, lm.codec) for i, lp in logps.items()}
    return {i: beam(lp, lm, *CONFIGS[mode]) for i, lp in logps.items()}


def consensus(sources):
    assert all(x.keys() == sources[0].keys() for x in sources)
    return {i: vote([s[i] for s in sources]) for i in sources[0]}


def tune_single(name):
    audit()
    val = refs("inner")
    base, model, codec = reader(name)
    lm = make_lm(codec)
    preds, report = {}, {}
    for scale in SCALES:
        feats = load_features("inner", scale) if name == "multi" else extract(base, "inner", scale)
        post = infer(model, feats)
        assert val.keys() == post.keys()
        torch.save(post, RUN / f"{name}-{scale}-inner.pt")
        for mode in CONFIGS:
            start = time.monotonic()
            key = f"{name}/{scale}/{mode}"
            preds[key] = readout(post, lm, mode)
            report[key] = metrics(val, preds[key])
            print(key, report[key]["errors"], round(time.monotonic()-start, 2), flush=True)
        write(RUN / f"{name}-inner-predictions.json", preds)
        write(RUN / f"{name}-inner.json", report)
    for mode in CONFIGS:
        key = f"{name}/vote/{mode}"
        preds[key] = consensus([preds[f"{name}/{s}/{mode}"] for s in SCALES])
        report[key] = metrics(val, preds[key])
        print(key, report[key]["errors"], flush=True)
    write(RUN / f"{name}-inner-predictions.json", preds)
    write(RUN / f"{name}-inner.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=("multi", "full"))
    torch.set_num_threads(1)
    tune_single(p.parse_args().name)
