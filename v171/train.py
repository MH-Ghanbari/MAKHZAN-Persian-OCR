"""Fit a multi-scale residual temporal adapter and recurrent CTC head."""
import argparse
import random
import time
import unicodedata as U

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import hpmd
from data171 import RUN, WEIGHTS, audit, decode, digest, metrics, refs, write

SCALES = (1.35, 1.0, 1.7)


class Reader(nn.Module):
    def __init__(self, base, extra):
        super().__init__()
        self.rnn = base.rnn
        self.adapter = nn.Sequential(
            nn.LayerNorm(400), nn.Linear(400, 64), nn.GELU(),
            nn.Dropout(.2), nn.Linear(64, 400, bias=False))
        nn.init.zeros_(self.adapter[-1].weight)
        self.head = nn.Linear(400, base.out.out_features + len(extra))
        with torch.no_grad():
            n = base.out.out_features
            self.head.weight[:n].copy_(base.out.weight)
            self.head.bias[:n].copy_(base.out.bias)
            self.head.bias[n:].fill_(-6)

    def forward(self, x):
        for j, layer in enumerate(self.rnn):
            x = F.dropout(x, .12 if j else .08, self.training)
            x, _ = layer(x)
            if j == 1:
                x = x + self.adapter(x)
        return self.head(F.dropout(x, .1, self.training)).log_softmax(-1)


def labels(text):
    return U.normalize("NFD", text)[::-1]


def new_reader(base, codec, targets):
    extra = sorted(set("".join(labels(s) for s in targets)) - set(codec.values()))
    chars = dict(codec)
    for c in extra:
        chars[len(chars)+1] = c
    return Reader(base, extra), chars


def restore(base, path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    codec = state["codec"]
    model = Reader(base, range(len(codec)+1-base.out.out_features))
    model.load_state_dict(state["model"])
    return model.eval(), codec


@torch.no_grad()
def infer(model, feats):
    model.eval()
    return {i: model(f[None])[0] for i, f in feats.items()}


def load_features(split, scale):
    return torch.load(RUN / f"{split}-{scale}.pt", weights_only=True)


def train(args):
    audit()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    base, codec = hpmd.load_model(WEIGHTS)
    tr, val = refs("fit"), refs("inner")
    scales = SCALES if args.multi else SCALES[:1]
    if args.trim:
        from PIL import Image, ImageOps
        from data171 import DATA, manifest, feature
        def cropped(split):
            feats = {}
            for i, row in manifest(split).items():
                if row["script"] == "nastaliq":
                    with Image.open(DATA / split / row["image"]) as im:
                        img = ImageOps.crop(im, 6) if min(im.size) > 12 else im
                        feats[i] = feature(base, img, SCALES[0])
            return feats
        assert not args.multi
        bank = {SCALES[0]: cropped("fit")}
        valid = cropped("inner")
        torch.save(valid, RUN / "trim-inner-features.pt")
    else:
        bank = {s: load_features("fit", s) for s in scales}
        valid = load_features("inner", SCALES[0])
    assert valid.keys() == val.keys()
    ids = list(bank[scales[0]])
    assert len(ids) == 240
    model, chars = new_reader(base, codec, (tr[i] for i in ids))
    enc = {c: k for k, c in chars.items()}
    y = {i: torch.tensor([enc[c] for c in labels(tr[i])]) for i in ids}
    need = {i: len(t) + int((t[:-1] == t[1:]).sum()) for i, t in y.items()}
    usable = {i: [s for s in scales if len(bank[s][i]) >= need[i] > 0] for i in ids}
    if not args.multi and not args.trim:
        model.adapter.requires_grad_(False)
    opt = torch.optim.AdamW([
        {"params": model.rnn.parameters(), "lr": args.lr},
        {"params": model.head.parameters(), "lr": args.lr * 2},
        {"params": model.adapter.parameters(), "lr": args.lr * 3}], weight_decay=.01)
    report = dict(args=vars(args), base_sha256=digest(WEIGHTS), scales=scales, fit_ids=ids,
                  skipped=[i for i in ids if not usable[i]], inner_ids=list(valid),
                  trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  codec_size=len(chars), history=[])
    print(args, report["trainable"], report["codec_size"], "skipped", len(report["skipped"]))
    best = float("inf")
    for epoch in range(args.epochs+1):
        start = time.monotonic()
        losses = []
        if epoch:
            model.train()
            # Randomize horizontal scale independently, then bucket to minimize padding.
            order = [(i, bank[rng.choice(usable[i])][i]) for i in ids if usable[i]]
            order.sort(key=lambda t: len(t[1]) * rng.uniform(.96, 1.04))
            batches = [order[j:j+8] for j in range(0, len(order), 8)]
            rng.shuffle(batches)
            for batch in batches:
                keys, features = zip(*batch)
                targets = [y[i] for i in keys]
                opt.zero_grad(set_to_none=True)
                lp = model(pad_sequence(features, batch_first=True))
                loss = F.ctc_loss(lp.transpose(0, 1), torch.cat(targets),
                                  list(map(len, features)), list(map(len, targets)))
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite CTC loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.)
                opt.step()
                losses.append(loss.item())
        pred = {i: decode(lp, chars) for i, lp in infer(model, valid).items()}
        score = metrics(val, pred)
        item = dict(epoch=epoch, loss=sum(losses)/max(1, len(losses)), **score,
                    seconds=round(time.monotonic()-start, 2))
        report["history"].append(item)
        if score["errors"] < best:
            best = score["errors"]
            path = RUN / (args.name + ".pt")
            torch.save(dict(model=model.state_dict(), codec=chars, epoch=epoch), path)
            report.update(best_epoch=epoch, checkpoint_sha256=digest(path))
        print(item, "best", report["best_epoch"], flush=True)
        write(RUN / (args.name+".json"), report)
        if epoch - report["best_epoch"] >= 4:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--trim", action="store_true")
    p.add_argument("--multi", action="store_true")
    p.add_argument("--lr", type=float, default=.00035)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=171)
    train(p.parse_args())
