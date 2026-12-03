"""Applies the rule-based checkers to the 1,000 reference answers of the Hospital BI set.

Gives the checker ceiling reported in the paper (form 85.4%, time/purpose/value 100%) and the
ceiling on the 200-question in-domain test split.
Usage: python scripts/check_references.py
"""
import os, sys, json
import pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from aafaq_bi.checkers import score_column

bi = pd.read_csv(os.path.join(ROOT, "data", "case_study", "hospital_bi_case_study_aafaq_compatible.csv"))
sc = score_column(bi, bi["reference_answer_ar"])
print("All 1,000 reference answers (% passing):")
print((100 * sc[["form", "time", "purpose", "combined", "value"]].mean()).round(1).to_string())
print("Failing form checks by expected answer form:")
print(bi.loc[sc.form == 0, "expected_answer_form"].value_counts().to_string())
split = json.load(open(os.path.join(ROOT, "data", "splits", "bi_split.json")))
test = sc[bi.case_id.isin(split["test"]).values]
print(f"In-domain test split ({len(test)} questions, % passing):")
print((100 * test[["form", "time", "purpose", "combined", "value"]].mean()).round(1).to_string())
