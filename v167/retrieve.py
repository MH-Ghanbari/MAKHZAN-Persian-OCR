"""Find an approximate matching passage in a local Ganjoor edition."""
import re
import sqlite3
from array import array
from pathlib import Path

import edlib

from benchmark import norm

# These folds are for retrieval only; do not apply to references or CER.
FOLD = str.maketrans("گپچژآؤأئإۀةٱ", "کبجزاوایاهها")
NONLETTERS = re.compile("[^ء-غف-يپچژکگیۀ ]+")
LETTERS = "ءآأؤإئابتثجحخدذرزسشصضطظعغفقکلمنوهیةۀپچژگ"
CODES = {c: i + 1 for i, c in enumerate(LETTERS)}


def clean(text):
    return norm(NONLETTERS.sub("", norm(text).replace("ـ", "")))


def encode(text):
    return bytes(CODES.get(c, 255) for c in text.translate(FOLD) if c != " ")


class Edition:
    def __init__(self, passages):
        self.text = clean(" ".join(passages))
        self.letters = encode(self.text)
        if not self.letters:
            raise ValueError("No searchable text in the edition")
        self.offset = array("I", (i for i, c in enumerate(self.text) if c != " "))

    @classmethod
    def from_ganjoor(cls, path):
        db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            rows = db.execute("SELECT text FROM verse ORDER BY poem_id, vorder")
            return cls(s for s, in rows if s)
        finally:
            db.close()

    def find(self, prediction):
        key = encode(clean(prediction))
        if len(key) < 12:
            return None
        match = edlib.align(key, self.letters, mode="HW", task="locations", k=len(key) // 3)
        if match["editDistance"] < 0:
            return None
        left, right = match["locations"][0]
        return self.text[self.offset[left]:self.offset[right] + 1]


if __name__ == "__main__":
    import argparse
    import json
    from benchmark import texts

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ganjoor", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    readings = texts(args.input)
    corpus = Edition.from_ganjoor(args.ganjoor)
    suggestions = {i: corpus.find(s) for i, s in readings.items()}
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(suggestions, f, ensure_ascii=False, indent=2)
