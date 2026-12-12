"""Rebuild the four-reading result offline. Optionally re-score from a v1.17 kit."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmark import evaluate, sha, texts
from consensus import combine, write_predictions


def replay(readings, output, kit=None):
    report = json.loads(Path(__file__).with_name("summary.json").read_text(encoding="utf-8"))
    hashes = report["artifacts_sha256"]
    direct = []
    for name in ("ink.jsonl", "context.jsonl", "historical.jsonl", "hinted.jsonl"):
        path = readings / name
        if sha(path) != hashes[name]:
            raise ValueError(f"{name} differs from the recorded run. Use consensus.py for new inputs.")
        direct.append(texts(path))
    guided = direct.pop()
    with TemporaryDirectory() as work:
        prediction = Path(work) / "predictions.jsonl"
        write_predictions(prediction, combine(direct, guided))
        if sha(prediction) != hashes[prediction.name]:
            raise ValueError("Rebuilt output differs from the recorded result")
        print(f"Verified the output hash for {len(guided)} lines.")
        if kit:
            with ZipFile(kit) as archive:
                manifest = Path(work) / "manifest.jsonl"
                ref = Path(work) / "dev100_references.jsonl"
                manifest.write_bytes(archive.read("data/dev100/manifest.jsonl"))
                ref.write_bytes(archive.read("data/dev100_references.jsonl"))
            for name, saved in report["sets"].items():
                result = evaluate(manifest, ref, [prediction], name)["metrics"]["predictions"]
                expected = saved["metrics"]["predictions"]
                if any(expected[k] != result[k] for k in expected):
                    raise ValueError(f"Unexpected score on {name}")
                print(f"{name:12} CER {result['errors']}/{result['chars']} = {result['CER']:.2%}"
                      f"   WER {result['word_errors']}/{result['words']} = {result['WER']:.2%}")
        else:
            print("Supply --kit to compute CER and WER against references.")
        if output:
            with output.open("xb") as f:
                f.write(prediction.read_bytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--readings", type=Path, required=True)
    p.add_argument("--kit", type=Path, help="MAKHZAN_v117_GPU_Training_Kit.zip")
    p.add_argument("--output", type=Path, help="New JSONL output file")
    a = p.parse_args()
    replay(a.readings, a.output, a.kit)
