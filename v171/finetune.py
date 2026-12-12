"""End-to-end HPMD transfer with brightness jitter and variable margins."""
from itertools import chain
import random
import time

from PIL import Image
import torch
from torch.nn import functional as F

import hpmd
from data171 import (DATA, RUN, WEIGHTS, audit, decode, digest, extract, manifest,
                     metrics, rectify, refs, write)
from train import infer, labels, new_reader


def load_fit():
    out = {}
    for i, row in manifest("fit").items():
        if row["script"] == "nastaliq":
            with Image.open(DATA / "fit" / row["image"]) as im:
                out[i] = rectify(im)
    assert len(out) == 240
    return out


def augment(im, need, rng):
    height = rng.randint(109, 120)
    dy = rng.randint(0, 120-height)
    scale = rng.uniform(1.05, 1.65)
    width = max(need*8, min(5500, round(im.width * 120 * scale / im.height)))
    import numpy as np
    x = 1 - torch.from_numpy(np.array(im.resize((width, height), Image.Resampling.BICUBIC))).float()/255
    x = (x.pow(rng.uniform(.8, 1.2)) * rng.uniform(.87, 1.15)).clamp(0, 1)
    return F.pad(x, (16, 16, dy, 120-height-dy))


def forward(conv, model, batch):
    x = torch.stack([F.pad(t, (0, max(b.size(1) for b in batch) - t.size(1))) for t in batch])
    x = x[:, None].contiguous(memory_format=torch.channels_last)
    for j, layer in enumerate(conv):
        x = F.relu(layer(x))
        if j < 3:
            x = F.max_pool2d(x, 2)
    return model(x.permute(0, 3, 2, 1).flatten(2))


def main():
    audit()
    rng = random.Random(172)
    torch.manual_seed(172)
    torch.set_num_threads(2)
    base, codec = hpmd.load_model(WEIGHTS)
    tr, val = refs("fit"), refs("inner")
    images = load_fit()
    model, chars = new_reader(base, codec, (tr[i] for i in images))
    enc = {c: k for k, c in chars.items()}
    y = {i: torch.tensor([enc[c] for c in labels(tr[i])]) for i in images}
    need = {i: len(t) + int((t[:-1] == t[1:]).sum()) for i, t in y.items()}
    base.conv.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW([{"params": base.conv.parameters(), "lr": .00004},
                             {"params": model.parameters(), "lr": .00018}], weight_decay=.01)
    report = dict(seed=172, base_sha256=digest(WEIGHTS), fit_ids=list(images),
                  inner_ids=list(val), history=[], trainable=sum(
                      p.numel() for p in chain(model.parameters(), base.conv.parameters())))
    best = float("inf")
    for epoch in range(1, 6):
        start = time.monotonic()
        model.train()
        order = {i: augment(im, need[i], rng) for i, im in images.items()}
        keys = sorted(order, key=lambda i: order[i].shape[1])
        batches = [keys[j:j+4] for j in range(0, len(keys), 4)]
        rng.shuffle(batches)
        losses = []
        for batch in batches:
            features = [order[i] for i in batch]
            targets = [y[i] for i in batch]
            opt.zero_grad(set_to_none=True)
            lp = forward(base.conv, model, features)
            loss = F.ctc_loss(lp.transpose(0, 1), torch.cat(targets),
                              [x.size(1)//8 for x in features], list(map(len, targets)))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(chain(model.parameters(), base.conv.parameters()), 2.)
            opt.step()
            losses.append(loss.item())
            if len(losses) % 20 == 0:
                print(epoch, len(losses), round(time.monotonic()-start, 1), flush=True)
        valid = extract(base, "inner", 1.35)
        pred = {i: decode(lp, chars) for i, lp in infer(model, valid).items()}
        score = metrics(val, pred)
        item = dict(epoch=epoch, loss=sum(losses)/len(losses), **score,
                    seconds=round(time.monotonic()-start, 2))
        report["history"].append(item)
        if score["errors"] < best:
            best = score["errors"]
            path = RUN / "full.pt"
            torch.save(dict(model=model.state_dict(), codec=chars, epoch=epoch,
                            conv=base.conv.state_dict()), path)
            report.update(best_epoch=epoch, checkpoint_sha256=digest(path))
        print(item, "best", report["best_epoch"], flush=True)
        write(RUN / "full.json", report)
        if epoch - report["best_epoch"] >= 2:
            break


if __name__ == "__main__":
    main()
