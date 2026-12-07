import unittest
import numpy as np
from risk_lab_data import threshold_rows, paired_bootstrap, PERCENTILES
from risk_lab import render

class LabTests(unittest.TestCase):
    def test_thresholds_use_development_only(self):
        p=[.1,.2,.3,.4]; oof=[.01,.02,.03,.04]
        a=threshold_rows([0,0,1,1],p,oof)
        b=threshold_rows([1,1,0,0],p,oof)
        self.assertEqual([v["threshold"] for v in a],[v["threshold"] for v in b])
        self.assertEqual([v["percentile"] for v in a],PERCENTILES)
        self.assertTrue(all(v["flagged"]==4 for v in a))
    def test_counts_reconcile(self):
        for v in threshold_rows([0,1,0,1],[.1,.2,.3,.4],[.1,.2,.3,.4]):
            self.assertEqual(v["true_positive"]+v["false_negative"],2)
            self.assertEqual(v["true_negative"]+v["false_positive"],2)
            self.assertEqual(v["flagged"],v["true_positive"]+v["false_positive"])
    def test_paired_equal_models(self):
        args=([0,1,0,1],[.1,.3,.2,.5],[.1,.3,.2,.5],["a","a","b","b"])
        a=paired_bootstrap(*args,repeats=20)
        self.assertEqual(a["interval"],[0.,0.])
        self.assertEqual(a,paired_bootstrap(*args,repeats=20))
    def test_script_escape(self):
        self.assertIn(r"\u003c/script>",render({"test":"</script>"}))
