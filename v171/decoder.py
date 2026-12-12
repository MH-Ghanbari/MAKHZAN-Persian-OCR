"""CTC prefix beam search and fit-only reverse character language model."""
from collections import Counter, defaultdict
from functools import lru_cache
import math
import unicodedata as U

from rapidfuzz.distance import Levenshtein as L
import torch

from data171 import norm


class Language:
    def __init__(self, texts, codec):
        self.counts = defaultdict(Counter)
        self.codec = codec
        for line in texts:
            s = U.normalize("NFD", norm(line))[::-1]
            for j, c in enumerate(s):
                for n in range(min(j, 5)+1):
                    self.counts[s[j-n:j]][c] += 1
        self.totals = {k: (sum(d.values()), len(d)) for k, d in self.counts.items()}
        self.translate = {k: U.normalize("NFD", c.translate(str.maketrans("يكى", "یکی")))
                          for k, c in codec.items()}

    @lru_cache(maxsize=180000)
    def score(self, context, k):
        history = "".join(self.translate[j] for j in context)
        p = .00001
        c = self.translate[k]
        for n in range(min(5, len(history))+1):
            h = history[len(history)-n:]
            if h not in self.counts:
                break
            total, distinct = self.totals[h]
            backoff = 2 * distinct
            p = (self.counts[h][c] + backoff * p) / (total + backoff)
        return math.log(p + 1e-8)


NEG = -math.inf


def add(a, b):
    if a < b:
        a, b = b, a
    return a if b < a-18 or b == NEG else a + math.log1p(math.exp(b-a))


def beam(lp, lm, weight, bonus, width=12):
    """State is prefix -> (ends in blank, ends in nonblank) in log space."""
    states = {b"": (0., NEG)}
    values, keys = torch.topk(lp[:, 1:], min(6, lp.size(1)-1), dim=-1)
    for blank, v, ks in zip(lp[:, 0].tolist(), values.tolist(), keys.tolist()):
        if blank > -1e-5:
            # Empty frame approximation, removing a constant from all paths.
            states = {s: (add(a, b), NEG) for s, (a, b) in states.items()}
            continue
        choices = [(k+1, z, bytes([k+1])) for k, z in zip(ks, v)
                   if z >= max(blank, v[0])-9]
        nxt = {}
        for s, (a, b) in states.items():
            total = add(a, b)
            nb = nxt.get(s, (NEG, NEG))[1]
            last = s[-1] if s else -1
            for k, z, token in choices:
                if last == k:
                    nb = add(nb, b+z)
                    src = a
                else:
                    src = total
                if src == NEG:
                    continue
                ext = s + token
                ba, bb = nxt.get(ext, (NEG, NEG))
                cost = weight * lm.score(s[-5:], k) + bonus if weight else bonus
                nxt[ext] = (ba, add(bb, src+z+cost))
            nxt[s] = (total+blank, nb)
        states = dict(sorted(nxt.items(), key=lambda pair: add(*pair[1]), reverse=True)[:width])
    return norm("".join(lm.codec[k] for k in next(iter(states)))[::-1])


def vote(strings):
    """Character consensus anchored at a minimum edit distance hypothesis."""
    center = min(strings, key=lambda a: sum(L.distance(a, b) for b in strings))
    columns = [Counter() for _ in range(2*len(center)+1)]
    for s in strings:
        row = [""] * len(columns)
        for tag, i, j, k, l in L.opcodes(center, s):
            if tag == "insert":
                row[2*i] = s[k:l]
            elif tag != "delete":
                row[2*i+1:2*j:2] = s[k:l]
        assert len(row) == len(columns)
        for c, token in zip(columns, row):
            c[token] += 1
    return norm("".join(c.most_common(1)[0][0] for c in columns))
