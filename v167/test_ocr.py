"""Small synthetic fixtures, no manuscript data or remote calls."""
import itertools
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from benchmark import evaluate, measure, norm, read_rows, select, sha, texts
from consensus import align, combine, reconcile, vote, write_predictions
from recognize import images, read_batch, vision
from retrieve import Edition


class Alignment(unittest.TestCase):
    def test_roundtrip(self):
        tiny = ["".join(w) for n in range(5) for w in itertools.product("اب", repeat=n)]
        for a, b in itertools.product(tiny, repeat=2):
            self.assertEqual("".join(align(a, b)), b)

    def test_insertion_and_empty(self):
        self.assertEqual(align("سر", "سحر"), ["", "س", "ح", "ر", ""])
        self.assertEqual(align("", "سحر"), ["سحر"])
        self.assertEqual(vote(["سحر", "سحر", ""]), "سحر")
        self.assertEqual(vote(["الف", "", ""]), "")

    def test_unanimity(self):
        self.assertEqual(reconcile("گل", ["کل", "کل", "گل"]), "گل")
        self.assertEqual(reconcile("گل", ["کل"] * 3), "کل")
        self.assertEqual(reconcile("بر", ["بهار"] * 3), "بهار")
        self.assertEqual(reconcile("بهار", ["بر"] * 3), "بر")
        self.assertEqual(reconcile("گُل", ["گل", "گل", "گُل"]), "گُل")

    def test_coverage(self):
        with self.assertRaises(ValueError):
            combine([{"a": "x"}, {"b": "y"}])
        with self.assertRaises(ValueError):
            combine([{"a": "x"}] * 3, {"a": "x", "b": "y"})

    def test_strict_target(self):
        self.assertFalse(measure({"a": "ب" * 10}, {"a": "ب" * 9})["below_10_percent"])
        self.assertTrue(measure({"a": "ب" * 11}, {"a": "ب" * 10})["below_10_percent"])
        self.assertEqual(norm("  ي\tكى   ا\u0653 بَ  "), "ی کی آ بَ")
        self.assertEqual(measure({"a": "آب باد"}, {"a": ""})["word_errors"], 2)


class Pipeline(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "sample.png"
        Image.new("L", (56, 32), 255).save(self.path)
        self.manifest = self.root / "manifest.jsonl"
        self.row = dict(id="a", image="sample.png", group="one", sha256=sha(self.path))
        self.manifest.write_text(json.dumps(self.row))

    def test_image_manifest(self):
        self.assertEqual(images(self.manifest, "all"), {"a": self.path})
        for change in (dict(image="../sample.png"), dict(sha256="wrong"), dict(text="answer")):
            self.manifest.write_text(json.dumps(self.row | change))
            with self.assertRaises(ValueError):
                images(self.manifest, "all")
        with self.assertRaises(ValueError):
            select(self.manifest, "dev43")

    def test_scoring(self):
        labels = self.root / "ref.jsonl"
        labels.write_text(json.dumps({"id": "a", "reference": "آب باد"}))
        pred = self.root / "predictions.jsonl"
        write_predictions(pred, {"a": "آب بادِ"})
        result = evaluate(self.manifest, labels, [pred])["metrics"]["predictions"]
        self.assertEqual((result["errors"], result["word_errors"]), (1, 1))
        legacy = self.root / "old.json"
        legacy.write_text(json.dumps({"lexical": {"a": "آب باد"}}))
        self.assertEqual(evaluate(self.manifest, labels, [legacy])["metrics"]["old"]["CER"], 0)
        pred.write_text(pred.read_text() * 2)
        with self.assertRaises(ValueError):
            read_rows(pred)
        pred.write_text(json.dumps({"id": "b", "prediction": ""}))
        with self.assertRaises(ValueError):
            evaluate(self.manifest, labels, [pred])

    def test_edition(self):
        db_path = self.root / "test.s3db"
        db = sqlite3.connect(db_path)
        db.execute("create table verse (poem_id int, vorder int, text text)")
        db.execute("insert into verse values (1,1,'کتیبه سنگی بقعه قدیمی')")
        db.commit()
        db.close()
        db = Edition.from_ganjoor(db_path)
        self.assertIsNone(db.find("کتیبه"))
        self.assertEqual(db.find("کتیبه سنکی بقعه قدیمی"), "کتیبه سنگی بقعه قدیمی")
        self.assertIsNone(db.find("ز" * 18))
        with self.assertRaises(ValueError):
            Edition([])

    @patch("recognize.subprocess.run")
    def test_cli_batch(self, run):
        def simulate(cmd, **kwargs):
            self.assertIn("--ephemeral", cmd)
            self.assertNotIn(str(self.path), cmd)
            self.assertNotIn("reference", kwargs["input"])
            Path(cmd[cmd.index("-o") + 1]).write_text(json.dumps({"lines": ["يك"]}))

        run.side_effect = simulate
        self.assertEqual(read_batch([self.path], "read", None), ["یک"])
        with self.assertRaises(ValueError):
            read_batch([self.path] * 2, "read", None)

    @patch("recognize.read_batch")
    def test_vision_modes(self, read):
        phrase = "کتیبه سنگی بقعه قدیمی"
        read.side_effect = [[phrase], [phrase], [phrase], ["کتیبه"]]
        result = vision({"a": self.path}, self.root, edition=Edition([phrase]))
        self.assertEqual(result["a"], phrase)
        self.assertIn(phrase, read.call_args.args[1])
        self.assertEqual(texts(self.root / "hinted.jsonl"), {"a": "کتیبه"})
        read.side_effect = [["آب"], ["باد"], ["آب"]]
        self.assertEqual(vision({"a": self.path}, self.root / "plain"), {"a": "آب"})


if __name__ == "__main__":
    unittest.main()
