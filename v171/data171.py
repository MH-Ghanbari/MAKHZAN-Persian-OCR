"""Private handoff reader, split checks, normalization and image encoder."""
from pathlib import Path
import hashlib
import json
import os
import unicodedata as U

from PIL import Image
import numpy as np
from rapidfuzz.distance import Levenshtein as L
import torch
import torch.nn.functional as F

import hpmd

ROOT = Path(os.environ.get("OCR_ROOT", "ocrwork"))
DATA = ROOT / "MAKHZAN_v141/data"
WEIGHTS = Path(os.environ.get("HPMD", "recognition.safetensors"))
RUN = Path(os.environ.get("RUN", "runs"))
DEV_GROUPS = {"1482", "2017", "2300", "3496", "971"}


def norm(s):
    return " ".join(U.normalize("NFC", s).translate(str.maketrans("يكى", "یکی")).split())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(file):
    items = [json.loads(s) for s in file.read_text().splitlines() if s.strip()]
    d = {r["id"]: r for r in items}
    assert len(items) == len(d)
    return d


def manifest(split):
    return rows(DATA / split / "manifest.jsonl")


def refs(split):
    records = rows(DATA / f"{split}_references.jsonl")
    assert manifest(split).keys() == records.keys()
    return {i: norm(r["reference"]) for i, r in records.items()}


def audit():
    seen = {key: set() for key in ["id", "group", "page", "sha256"]}
    for split, size in [("fit", 740), ("inner", 60), ("dev100", 100)]:
        m = manifest(split)
        assert len(m) == size
        for key in seen:
            values = {row[key] for row in m.values()}
            assert not seen[key].intersection(values)
            seen[key].update(values)
        for row in m.values():
            path = DATA / split / row["image"]
            assert path.resolve().is_relative_to((DATA / split).resolve())
            assert digest(path) == row["sha256"]


def metrics(ref, pred, ids=None):
    ids = list(pred) if ids is None else list(ids)
    c = e = w = we = 0
    for i in ids:
        a, b = norm(ref[i]), norm(pred[i])
        c += len(a)
        w += len(a.split())
        e += L.distance(a, b)
        we += L.distance(a.split(), b.split())
    return dict(lines=len(ids), chars=c, errors=e, CER=e/c, words=w, word_errors=we, WER=we/w)


def rectify(im):
    # v29 PCA deskew, with Pillow bicubic resampling.
    im = im.convert("L")
    y, x = np.where(np.asarray(im) < 245)
    if len(y) < 50:
        return im
    v, e = np.linalg.eigh(np.cov([x, y]))
    angle = (np.degrees(np.arctan2(e[1, 1], e[0, 1])) + 90) % 180 - 90
    if v[1] < 3 * v[0] or abs(angle) < 8:
        return im
    dest = im.rotate(float(angle), Image.Resampling.BICUBIC, expand=True, fillcolor=255)
    y, x = np.where(np.asarray(dest) < 245)
    if not len(x):
        return im
    return dest.crop((max(0, x.min()-3), max(0, y.min()-3),
                      min(dest.width, x.max()+4), min(dest.height, y.max()+4)))


@torch.no_grad()
def feature(model, im, scale):
    im = rectify(im)
    width = max(8, min(5500, round(im.width * 120 * scale / im.height)))
    a = np.array(im.resize((width, 120), Image.Resampling.BICUBIC))
    x = F.pad(1 - torch.from_numpy(a).float() / 255, (16, 16))[None, None]
    for j, conv in enumerate(model.conv):
        x = F.relu(conv(x))
        if j < 3:
            x = F.max_pool2d(x, 2)
    return x[0].permute(2, 1, 0).flatten(1).contiguous()


def extract(model, split, scale, all_scripts=False):
    feats = {}
    for i, row in manifest(split).items():
        if all_scripts or row["script"] == "nastaliq":
            with Image.open(DATA / split / row["image"]) as im:
                feats[i] = feature(model, im, scale)
    return feats


def decode(lp, codec):
    return norm("".join(codec[k] for k in lp.argmax(-1).unique_consecutive().tolist() if k)[::-1])


if __name__ == "__main__":
    import sys
    import time
    audit()
    torch.set_num_threads(2)
    model, codec = hpmd.load_model(WEIGHTS)
    assert codec == {int(k): v for k, v in json.loads((ROOT / "base/v33/codec.json").read_text()).items() if int(k) <= len(codec)}
    RUN.mkdir(exist_ok=True, parents=True)
    for scale in map(float, sys.argv[1:]):
        for split in ["inner", "fit"]:
            start = time.monotonic()
            feats = extract(model, split, scale)
            torch.save(feats, RUN / f"{split}-{scale}.pt")
            print(scale, split, len(feats), round(time.monotonic()-start, 2), flush=True)
