"""Extra image-side ablation for the frozen-feature recurrent model."""
import numpy as np
from PIL import Image, ImageOps
import torch

from data171 import DATA, RUN, audit, feature, manifest, metrics, refs, write
from search import infer, make_lm, reader, readout

VIEWS = {"trim": 1.35, "contrast": 1.45, "pad": 1.55}


def change(im, name):
    im = im.convert("L")
    if name == "trim":
        return ImageOps.crop(im, 6) if min(im.size) > 12 else im
    if name == "contrast":
        # White background outside line masks is excluded when estimating the paper tone.
        ink = np.asarray(im)
        paper = ink[ink < 250]
        lo, hi = np.percentile(paper, [1, 80]) if len(paper) else (0, 255)
        if hi-lo < 30:
            return im
        return Image.fromarray(np.uint8(np.clip((ink-lo)*255/(hi-lo), 0, 255)))
    if name == "pad":
        return ImageOps.expand(im, (0, round(im.height*.05)), fill=255)
    raise ValueError(name)


def view_features(base, split, ids, view):
    m = manifest(split)
    features = {}
    for i in ids:
        with Image.open(DATA / split / m[i]["image"]) as im:
            features[i] = feature(base, change(im, view), VIEWS[view])
    return features


def main():
    audit()
    torch.set_num_threads(1)
    val = refs("inner")
    base, model, codec = reader("multi")
    lm = make_lm(codec)
    preds = {}
    for view in VIEWS:
        post = infer(model, view_features(base, "inner", val, view))
        for mode in ("lm35", "lm65"):
            key = f"multi/{view}/{mode}"
            preds[key] = readout(post, lm, mode)
            print(key, metrics(val, preds[key]), flush=True)
    write(RUN / "views-inner-predictions.json", preds)


if __name__ == "__main__":
    main()
