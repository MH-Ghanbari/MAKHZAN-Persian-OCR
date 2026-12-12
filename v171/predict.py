"""Recognize segmented lines from a frozen run. No corpus access for arbitrary files."""
import argparse
import json
from pathlib import Path
import time

from PIL import Image
import torch

import hpmd
from data171 import DATA, DEV_GROUPS, RUN, WEIGHTS, decode, digest, manifest, write
from pipeline import features, import_lm, model_inputs, predict, setup


@torch.no_grad()
def pretrained(paths, views):
    base, codec = hpmd.load_model(WEIGHTS)
    result = {}
    for view in views:
        pred = {}
        for i, path in paths.items():
            with Image.open(path) as im:
                x = features(base, im, view)[None]
            for layer in base.rnn:
                x = layer(x)[0]
            pred[i] = decode(base.out(x)[0], codec)
        result["original/"+view+"/greedy"] = pred
    return result


def main(args):
    torch.set_num_threads(2)
    lock = RUN / "selection.json"
    frozen = json.loads(lock.read_text())
    if model_inputs() != frozen["sha256"]:
        raise ValueError("Frozen weights, LM or inference source changed")
    readers, codec = setup()
    lm = import_lm(codec)
    winner = frozen["selected"]
    if args.images:
        paths = {str(p): p for p in args.images}
        write(args.output, predict(readers, lm, paths, [winner])[winner])
        return
    m = manifest("dev100")
    ids = {i for i, row in m.items() if row["script"] == "nastaliq" and row["group"] in DEV_GROUPS}
    assert len(ids) == 43
    for repeat in range(1, args.repeats+1):
        start = time.monotonic()
        paths = {i: DATA / "dev100" / row["image"] for i, row in m.items() if repeat == 1 or i in ids}
        assert all(digest(path) == m[i]["sha256"] for i, path in paths.items())
        keys = frozen["benchmarks"] if repeat == 1 else [winner]
        preds = predict(readers, lm, paths, keys)
        if repeat == 1:
            preds.update(pretrained(paths, ("1.35", "trim")))
        elapsed = time.monotonic()-start
        target = RUN / f"dev-{repeat}-predictions.json"
        write(target, dict(selection_sha256=digest(lock), repeat=repeat, predictions=preds))
        print(repeat, len(paths), round(elapsed, 2), digest(target), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="*", type=Path)
    p.add_argument("--output", type=Path, default=Path("line-predictions.json"))
    p.add_argument("--repeats", type=int, default=3)
    main(p.parse_args())
