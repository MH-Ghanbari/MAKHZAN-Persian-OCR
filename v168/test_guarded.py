import itertools
import unittest
from guarded import align,clusters,guarded,combine,norm

class Test(unittest.TestCase):
    def test_alignment_roundtrip(self):
        words=[''.join(x) for n in range(4) for x in itertools.product(['ب','بَ','ت',' '],repeat=n)]
        for a,b in itertools.product(words,repeat=2):
            x,y=clusters(a),clusters(b)
            self.assertEqual(''.join(c for slot in align(x,y) for c in slot),b)
    def test_clusters(self):
        self.assertEqual(clusters('بَتِ'),['بَ','تِ'])
    def test_atomic_no_mixed_marks(self):
        self.assertEqual(guarded('بَ',['تِ','تُ','تَ'],'atomic'),'بَ')
        self.assertEqual(guarded('بَ',['تِ','تُ','تَ'],'codepoint'),'تَ')
    def test_historical_word(self):
        self.assertEqual(guarded('گل باد',['کل باد','گل باد','کل باد'],'word_guard'),'کل باد')
    def test_disagree(self):
        self.assertEqual(guarded('گل باد',['کل باد','گل باد','دل باد'],'word_guard'),'گل باد')
    def test_unanimous(self):
        for mode in ['codepoint','atomic','word_guard','fallback']:
            self.assertEqual(guarded('گل باد',['کل باد']*3,mode),'کل باد')
    def test_fallback(self):
        self.assertEqual(guarded('کتاب دیگر',['آب سرد']*3,'fallback'),'آب سرد')
    def test_no_fallback_on_disagreement(self):
        self.assertEqual(guarded('کتاب دیگر',['آب سرد','ابر گرم','ابر دور'],'fallback'),'کتاب دیگر')
    def test_coverage(self):
        with self.assertRaises(ValueError):combine({'a':'x'},[{'b':'x'}]*3,'atomic')
    def test_normalization(self):
        self.assertEqual(norm(' ي  ك '),'ی ک')

if __name__=='__main__':unittest.main()
