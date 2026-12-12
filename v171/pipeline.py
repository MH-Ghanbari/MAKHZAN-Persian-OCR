"""Fresh inference primitives shared by the inner search and the locked predictor."""
from collections import Counter
import json
from pathlib import Path
import math

from PIL import Image
import torch

from data171 import RUN, WEIGHTS, digest, feature, write
from decoder import Language
from search import consensus, reader, readout
from views import change
from train import SCALES

MODELS = ("multi", "trim", "full")
TIGHT = ("trim", "trim115", "trim155")


def export_lm(lm):
    write(RUN / "language.json", lm.counts)


def import_lm(codec):
    lm = Language([], codec)
    for context, counts in json.loads((RUN / "language.json").read_text()).items():
        lm.counts[context] = Counter(counts)
        lm.totals[context] = sum(counts.values()), len(counts)
    return lm


def setup():
    readers = {name: reader(name) for name in MODELS}
    codec = readers["multi"][2]
    assert all(x[2] == codec for x in readers.values())
    return readers, codec


def model_inputs():
    root = Path(__file__).resolve().parent
    files = [root / (n+".py") for n in ("data171", "train", "hpmd", "decoder", "search",
                                         "views", "pipeline", "freeze", "predict")]
    files += [RUN / f"{n}.pt" for n in MODELS] + [WEIGHTS, RUN / "language.json"]
    return {f.name: digest(f) for f in files}


def requested(key):
    model, view, mode = key.split("/")
    if view == "vote":
        views = [str(x) for x in SCALES]
    elif view == "tightvote":
        views = TIGHT
    else:
        views = [view]
    return [(model, v, mode) for v in views]


def features(base, image, view):
    if view in TIGHT:
        return feature(base, change(image, "trim"), dict(zip(TIGHT, (1.35, 1.15, 1.55)))[view])
    if view in ("pad", "contrast"):
        return feature(base, change(image, view), {"pad": 1.55, "contrast": 1.45}[view])
    return feature(base, image, float(view))


@torch.no_grad()
def posteriors(readers, paths, view, wanted):
    need = set(wanted)
    if "pool" in wanted:
        need.update(MODELS)
    post = {name: {} for name in wanted}
    for i, path in paths.items():
        with Image.open(path) as im:
            feats, lp = {}, {}
            for name in sorted(need - {"pool"}):
                base, model, _ = readers[name]
                source = "full" if name == "full" else "original"
                if source not in feats:
                    feats[source] = features(base, im, view)
                lp[name] = model(feats[source][None])[0]
            if "pool" in wanted:
                lp["pool"] = torch.stack([lp[n] for n in MODELS]).logsumexp(0) - math.log(len(MODELS))
            for name in wanted:
                post[name][i] = lp[name]
    return post


def predict(readers, lm, paths, keys):
    terms = sorted({term for key in keys for term in requested(key)})
    outputs = {}
    for view in sorted({v for _, v, _ in terms}):
        names = {n for n, v, _ in terms if v == view}
        posts = posteriors(readers, paths, view, names)
        for n, v, mode in terms:
            if v == view:
                outputs[n, v, mode] = readout(posts[n], lm, mode)
    result = {}
    for key in keys:
        sources = [outputs[t] for t in requested(key)]
        result[key] = sources[0] if len(sources) == 1 else consensus(sources)
    return result
