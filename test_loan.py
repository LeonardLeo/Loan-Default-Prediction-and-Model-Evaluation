import unittest
from pathlib import Path
import numpy as np
from loan_analysis import load,split,FEATURES,EXCLUDED,TARGET,GROUP,ID,diagnostic,reliability,metrics,bootstrap_ap,source_checks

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

    def test_reliability_minimum_and_ties(self):
        p=np.repeat([.08,.10,.12],[51,10,51])
        y=np.arange(len(p))%2
        groups=reliability(y,p)
        self.assertEqual(sum(g["n"] for g in groups),len(p))
        self.assertTrue(all(g["n"]>=30 for g in groups))
        self.assertEqual(reliability(y,np.full(len(p),.1))[0]["n"],len(p))
        self.assertEqual(len(reliability(y,np.full(len(p),.1))),1)

    def test_constant_baseline(self):
        result=metrics([0,0,0,1],np.full(4,.25))
        self.assertAlmostEqual(result["average_precision"],.25)
        self.assertEqual(result["roc_auc"],.5)

    def test_invalid_scores(self):
        for p in ([float("nan"),.2],[1.2,.1],[.1]):
            with self.assertRaises(ValueError):
                diagnostic([0,1],p,.5)

    def test_bootstrap_baseline_lift(self):
        y=[0,1,0,1,0,1]
        a=bootstrap_ap(y,[.5]*6,["a","a","b","b","c","c"],repeats=30)
        self.assertEqual(a["lift_over_prevalence_interval"],[0.,0.])
        self.assertEqual(a,bootstrap_ap(y,[.5]*6,["a","a","b","b","c","c"],repeats=30))

    def test_source_checks_reconcile(self):
        train,test=split(self.frame)
        external=load(ROOT/"test.csv",labelled=False)
        report=source_checks(self.frame,external,train,test)
        self.assertEqual(report["labelled"]["distinct_batches"],41)
        self.assertEqual(report["unlabelled"]["distinct_batches"],41)
        self.assertLessEqual(report["holdout_feature_matches"],len(test))
        self.assertGreaterEqual(report["labelled"]["grade_subgrade_prefix_mismatch"],0)

if __name__=="__main__":
    unittest.main()
