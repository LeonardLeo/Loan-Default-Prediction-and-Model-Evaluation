import unittest
from pathlib import Path
import numpy as np
from loan_analysis import load,split,FEATURES,EXCLUDED,TARGET,GROUP,ID,diagnostic,reliability,metrics

ROOT=Path(__file__).parent

class LoanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame=load(ROOT/"train.csv")

    def test_source_counts(self):
        self.assertEqual(len(self.frame),67463)
        self.assertEqual(int(self.frame[TARGET].sum()),6241)
        self.assertEqual(self.frame[GROUP].nunique(),41)

    def test_batch_disjoint(self):
        a,b=split(self.frame)
        self.assertFalse(set(a[GROUP])&set(b[GROUP]))
        self.assertEqual(len(a)+len(b),len(self.frame))
        self.assertFalse(set(a[ID])&set(b[ID]))

    def test_feature_exclusions(self):
        self.assertFalse(set(FEATURES)&set(EXCLUDED+[ID,GROUP,TARGET]))
        self.assertNotIn("Total Received Interest",FEATURES)
        self.assertNotIn("Recoveries",FEATURES)

    def test_external_unlabelled(self):
        f=load(ROOT/"test.csv",labelled=False)
        self.assertTrue(f[TARGET].isna().all())
        self.assertGreater(len(f),0)

    def test_diagnostic_counts(self):
        r=diagnostic([1,1,0,0],[.9,.4,.7,.1],.5)
        self.assertEqual([r[k] for k in ["true_positive","false_positive","false_negative","true_negative"]],[1,1,1,1])
        self.assertIsNone(diagnostic([0,1],[.1,.2],.9)["precision"])

    def test_reliability_reconciles(self):
        r=reliability([0,1,1],[0,.5,1])
        self.assertEqual(sum(x["n"] for x in r),3)

    def test_constant_baseline(self):
        result=metrics([0,0,0,1],np.full(4,.25))
        self.assertAlmostEqual(result["average_precision"],.25)
        self.assertEqual(result["roc_auc"],.5)

if __name__=="__main__":
    unittest.main()
