"""Combine multiple readings in logical Persian order. No labels are needed."""
import argparse
import json
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from benchmark import norm, texts


def align(anchor, reading):
    """Alternate gaps and characters. Preserve each insertion as a single string."""
    slots = [""] * (2 * len(anchor) + 1)
    slots[1::2] = anchor
    for op, i, j in Levenshtein.editops(anchor, reading):
        if op == "insert":
            slots[2 * i] += reading[j]
        elif op == "delete":
            slots[2 * i + 1] = ""
        else:
            slots[2 * i + 1] = reading[j]
    return slots


def vote(readings):
    """Use a minimum-distance anchor, keeping its spelling on tied votes."""
    if not readings:
        raise ValueError("No readings")
    lines = [norm(s) for s in readings]
    anchor = min(lines, key=lambda a: sum(Levenshtein.distance(a, b) for b in lines))
    lines.remove(anchor)
    aligned = [align(anchor, s) for s in [anchor, *lines]]
    return norm("".join(Counter(slot).most_common(1)[0][0] for slot in zip(*aligned)))


def reconcile(guided, readings):
    """Override an edition-assisted reading only on unanimous image-only evidence."""
    columns = zip(*(align(guided, s) for s in [guided, *readings]), strict=True)
    return norm("".join(ink[0] if len(set(ink)) == 1 else original
                        for original, *ink in columns))


def combine(streams, guided=None):
    if not streams or not streams[0]:
        raise ValueError("No predictions")
    ids = streams[0].keys()
    if any(s.keys() != ids for s in streams) or (guided is not None and guided.keys() != ids):
        raise ValueError("All readings must have the same line IDs")
    if guided is None:
        return {i: vote([s[i] for s in streams]) for i in sorted(ids)}
    if len(streams) < 3:
        raise ValueError("Reconciliation requires three or more direct readings")
    return {i: reconcile(guided[i], [s[i] for s in streams]) for i in sorted(ids)}


def write_predictions(path, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for i, s in predictions.items():
            f.write(json.dumps({"id": i, "prediction": s}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("readings", type=Path, nargs="+")
    p.add_argument("--guided", type=Path, help="Additional reading with edition suggestions")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    paths = a.readings + ([a.guided] if a.guided else [])
    if len(a.readings) < 3 or len({path.resolve() for path in paths}) != len(paths):
        p.error("Supply at least three distinct OCR readings")
    guided = texts(a.guided) if a.guided else None
    write_predictions(a.output, combine([texts(path) for path in a.readings], guided))
