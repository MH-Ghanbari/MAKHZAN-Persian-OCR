import json,tempfile,unittest
from pathlib import Path
from evaluate import norm,dist,manifest,evaluate,sha,write_jsonl
class TestProtocol(unittest.TestCase):
    def test_distance_and_normalization(self):
        self.assertEqual(norm("  كمي  "), "کمی")
        self.assertEqual(norm("می\u200cرود"),"می\u200cرود")
        self.assertEqual(dist("abc","adc"),1)
        self.assertEqual(dist("abc","abcd"),1)
        self.assertEqual(dist(["a","b"],["b"]),1)
    def test_strict_coverage_and_no_ground_truth_input(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/"im").write_bytes(b"test")
            row={"id":"1","image":"im","sha256":sha(p/"im"),"group":"g","page":"p","script":"nastaliq"}
            write_jsonl(p/"manifest.jsonl",[row]); manifest(p/"manifest.jsonl")
            write_jsonl(p/"refs.jsonl",[{"id":"1","reference":"سلام"}])
            write_jsonl(p/"pred.jsonl",[{"id":"1","prediction":"سالم"}])
            report=evaluate(p/"manifest.jsonl",p/"refs.jsonl",{"model":p/"pred.jsonl"})
            self.assertEqual(report["subsets"]["all"]["model"]["errors"],2)
            write_jsonl(p/"pred.jsonl",[{"id":"2","prediction":"سلام"}])
            with self.assertRaises(ValueError):evaluate(p/"manifest.jsonl",p/"refs.jsonl",{"model":p/"pred.jsonl"})
            write_jsonl(p/"manifest.jsonl",[{**row,"reference":"سلام"}])
            with self.assertRaises(ValueError):manifest(p/"manifest.jsonl")
    def test_image_hash_and_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"im").write_bytes(b"test")
            row={"id":"1","image":"im","sha256":"bad","group":"g","page":"p","script":"nastaliq"}
            write_jsonl(p/"manifest.jsonl",[row])
            with self.assertRaises(ValueError):manifest(p/"manifest.jsonl")
            write_jsonl(p/"manifest.jsonl",[row,row])
            with self.assertRaises(ValueError):manifest(p/"manifest.jsonl",False)
if __name__=="__main__":unittest.main()
