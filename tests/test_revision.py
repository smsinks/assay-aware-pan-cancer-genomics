"""Regression tests for the manuscript tables and their analysis populations."""
import csv
from pathlib import Path
import unittest
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"

class ManuscriptTests(unittest.TestCase):
    def test_fixed_sensitivity_set(self):
        keys = pd.read_csv(ROOT/"config"/"heterogeneity_contexts.csv")
        summaries = pd.read_csv(TABLES/"gene_pair_study_heterogeneity.csv")
        loo = pd.read_csv(TABLES/"gene_pair_leave_one_study_out.csv")
        self.assertEqual(len(keys), 48)
        self.assertEqual(len(loo), 1249)
        self.assertEqual(len(keys.merge(summaries,on=["cancer","pair"],validate="1:1")),48)
        self.assertEqual(len(loo.merge(keys,on=["cancer","pair"],validate="m:1")),1249)

    def test_survival_eligibility(self):
        x = pd.read_csv(TABLES/"survival_screen_eligibility.csv")
        x = x[x.scope.eq("cancer-specific")]
        self.assertEqual(len(x),5134)
        self.assertEqual(x.eligible.sum(),2492)
        self.assertTrue(x[["geneAFrequency","geneBFrequency"]].ge(.1).all().all())

    def test_warning_analysis(self):
        x = pd.read_csv(TABLES/"survival_complete_screen.csv")
        self.assertEqual(x.fitStatus.ne("estimated").sum(),29)
        self.assertEqual(x.excludeWarningContext.sum(),30)
        self.assertEqual(x.unboundedCI.sum(),15)
        self.assertTrue(x.loc[x.excludeWarningContext,"warningFreeFdr"].isna().all())
        joint = x[x.contrast.str.startswith("A+B")]
        self.assertEqual((~joint.unboundedCI).sum(),2611)
        cancer = joint[joint.scope.eq("cancer-specific")]
        self.assertEqual(cancer.globalFdr.lt(.05).sum(),431)
        self.assertEqual(cancer.warningFreeFdr.lt(.05).sum(),430)
        self.assertEqual(cancer.loc[cancer.globalFdr.lt(.05) & cancer.excludeWarningContext,"context"].tolist(),["BRCA2–FAT4 (UCEC)"])

    def test_adjusted_ph_subset(self):
        x = pd.read_csv(TABLES/"survival_selected_ph_tests.csv")
        self.assertEqual(x.phFdr.notna().sum(),8)
        self.assertEqual(x.loc[x.phFdr.lt(.05),"context"].tolist(),["KEAP1–KRAS (LUAD)"])

    def test_extreme_tails(self):
        x = pd.read_csv(TABLES/"gene_pair_three_specifications.csv",usecols=["noBurden_full_p","noBurden_full_fdr"])
        self.assertEqual(x.noBurden_full_p.eq(1e-300).sum(),4)
        self.assertFalse(x.eq(0).any().any())
        lr = pd.read_csv(TABLES/"survival_pan_cancer_logrank.csv")
        self.assertEqual(lr.logRankP.iloc[0],1e-300)
        self.assertEqual(lr.testStatus.iloc[0],"upper bound")
