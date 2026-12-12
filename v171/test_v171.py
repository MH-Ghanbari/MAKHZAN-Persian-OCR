import itertools
from collections import Counter
import unittest

import torch

from data171 import metrics, norm
from decoder import Language, beam, vote


class TestOCR(unittest.TestCase):
    def test_metric(self):
        self.assertEqual(norm("  ي  ك  ى "), "ی ک ی")
        self.assertEqual(norm("ا\u0653"), "آ")
        s = metrics({"a": "بِ", "b": "ک\u200cی"}, {"a": "ب", "b": "کی"})
        self.assertEqual((s["chars"], s["errors"], s["words"], s["word_errors"]), (5, 2, 2, 2))

    def test_repeat_and_rtl(self):
        lm = Language([], {1: "ب", 2: "ت"})
        lp = torch.full((5, 3), -30.)
        lp[range(5), [1, 1, 0, 1, 2]] = 0.
        self.assertEqual(beam(lp, lm, 0., 0.), "تبب")

    def test_ctc_against_exhaustive(self):
        lm = Language([], {1: "ب", 2: "ت"})
        rng = torch.Generator().manual_seed(171)
        for _ in range(12):
            probs = torch.rand((5, 3), generator=rng).softmax(-1)
            totals = Counter()
            for path in itertools.product(range(3), repeat=len(probs)):
                p = probs[range(len(path)), list(path)].prod().item()
                text = "".join(lm.codec[v] for v, _ in itertools.groupby(path) if v)[::-1]
                totals[text] += p
            self.assertEqual(beam(probs.log(), lm, 0., 0., width=256), totals.most_common(1)[0][0])

    def test_vote(self):
        self.assertEqual(vote(["abc", "abxc", "abxc"]), "abxc")
        self.assertEqual(vote(["", "", "a"]), "")
        self.assertEqual(vote(["abc", "abcd", "ac"]), "abc")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
