"""Score complete line predictions using the v1.59 CER/WER conventions."""
import argparse
import hashlib
import json
import unicodedata
from pathlib import Path

from rapidfuzz.distance import Levenshtein

# The v1.17 kit contains all 100 lines. Select via metadata, never via OCR errors.
DEV43_GROUPS = {"1482", "2017", "2300", "3496", "971"}
DEV_MANIFEST = "b5f4e36a3d3403807b6c71066210e14aee8d22d59706f4edcf84f4188597f309"
DEV_REFERENCES = "de87e14bfc89f6ca94284a545e453cb45385fd130cd09adbecf176d87b43ef9e"
FOLD = str.maketrans("يكى", "یکی")


def norm(s):
    return " ".join(unicodedata.normalize("NFC", s).translate(FOLD).split())


def read_rows(path):
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            key = row["id"]
            if not isinstance(key, str) or not key or key in rows:
                raise ValueError(f"{path}: invalid or duplicate id {key!r}")
            rows[key] = row
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


SUBSETS = ("all", "dev43", "extra17", "nastaliq60")


def select(manifest, subset):
    rows = read_rows(manifest)
    if subset == "all":
        return rows
    if subset not in SUBSETS or sha(manifest) != DEV_MANIFEST:
        raise ValueError("Named subsets require the v1.17 dev100 manifest")
    nastaliq = {i: row for i, row in rows.items() if row["script"] == "nastaliq"}
    if subset == "nastaliq60":
        return nastaliq
    return {i: row for i, row in nastaliq.items()
            if (str(row["group"]) in DEV43_GROUPS) == (subset == "dev43")}


def texts(path, field="prediction"):
    if field == "prediction" and path.suffix == ".json":
        # v1.59 word_visual_predictions.json, lexical family.
        values = json.loads(path.read_text(encoding="utf-8"))["lexical"]
    else:
        values = {i: r[field] for i, r in read_rows(path).items()}
    if not isinstance(values, dict) or not all(isinstance(s, str) for s in values.values()):
        raise ValueError(f"{path}: invalid {field} values")
    return {i: norm(s) for i, s in values.items()}


def measure(ref, pred):
    if ref.keys() != pred.keys():
        raise ValueError("Missing or extra prediction IDs")
    chars = sum(map(len, ref.values()))
    words = sum(len(s.split()) for s in ref.values())
    if not chars or not words:
        raise ValueError("Empty reference set")
    errors = sum(Levenshtein.distance(s, pred[i]) for i, s in ref.items())
    word_errors = sum(Levenshtein.distance(s.split(), pred[i].split()) for i, s in ref.items())
    return dict(lines=len(ref), chars=chars, words=words, errors=errors,
                CER=errors / chars, word_errors=word_errors, WER=word_errors / words,
                below_10_percent=10 * errors < chars)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(manifest, references, paths, subset_name="all"):
    rows, ref = read_rows(manifest), texts(references, "reference")
    if rows.keys() != ref.keys():
        raise ValueError("Manifest and reference IDs differ")
    if subset_name != "all" and sha(references) != DEV_REFERENCES:
        raise ValueError("Named subsets require the v1.17 dev100 references")
    subset = select(manifest, subset_name)
    groups = sorted({str(r["group"]) for r in subset.values()})
    # Accept only known, complete supersets, never a partial intersection.
    accepted = [subset.keys(), rows.keys()]
    if subset_name in ("dev43", "extra17"):
        accepted.append(select(manifest, "nastaliq60").keys())
    results = {}
    stems = [p.stem for p in paths]
    for path in paths:
        name = path.stem if stems.count(path.stem) == 1 else f"{path.parent.name}/{path.stem}"
        if name in results:
            raise ValueError("Use distinct prediction filenames or parent folders")
        pred = texts(path)
        if pred.keys() not in accepted:
            raise ValueError(f"{path}: expected complete predictions for the selection or manifest")

        def metrics(ids):
            return measure({i: ref[i] for i in ids}, {i: pred[i] for i in ids})

        results[name] = {
            **metrics(subset),
            "by_group": {g: metrics([i for i, r in subset.items() if str(r["group"]) == g])
                         for g in groups},
            "sha256": sha(path),
        }
    return dict(manifest_sha256=sha(manifest), references_sha256=sha(references),
                subset=subset_name, metrics=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--references", type=Path, required=True)
    p.add_argument("--subset", choices=SUBSETS, default="all")
    p.add_argument("predictions", type=Path, nargs="+")
    a = p.parse_args()
    print(json.dumps(evaluate(a.manifest, a.references, a.predictions, a.subset), indent=2))
