"""Tests for the rule-based checkers and the stored BI outputs."""
import json, os, sys
import pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from aafaq_bi.checkers import score_answer, score_column

BI = pd.read_csv(os.path.join(ROOT, "data", "case_study", "hospital_bi_case_study_aafaq_compatible.csv"))
SPLIT = json.load(open(os.path.join(ROOT, "data", "splits", "bi_split.json")))


def test_dataset_shape():
    assert len(BI) == 1000 and BI.case_id.is_unique
    assert {len(v) for v in SPLIT.values()} == {600, 200}
    assert not set(SPLIT["train"]) & set(SPLIT["test"])


def test_reference_ceiling():
    sc = score_column(BI, BI.reference_answer_ar)
    assert round(100 * sc.form.mean(), 1) == 85.4
    assert sc.time.mean() == sc.purpose.mean() == sc.value.mean() == 1.0
    test = sc[BI.case_id.isin(SPLIT["test"]).values]
    assert round(100 * test.form.mean(), 1) == 84.5


def test_empty_answer_fails():
    r = BI.iloc[0]
    assert score_answer("", r) == {"form": 0, "time": 0, "purpose": 0, "value": 0, "combined": 0}


def test_stored_bi_scores_match_checkers():
    folder = os.path.join(ROOT, "outputs", "bi_finetune")
    for sub in sorted(os.listdir(folder)):
        for f in os.listdir(os.path.join(folder, sub)):
            if not f.startswith("bi_test_"):
                continue
            d = pd.read_csv(os.path.join(folder, sub, f))
            rows = BI.set_index("case_id").loc[d.case_id].reset_index()
            sc = score_column(rows, d.hyp.fillna(""))
            for k in ("form", "time", "purpose", "combined", "value"):
                assert (sc[k].values == d[k].values).all(), (f, k)


def test_stored_zeroshot_scores_match_checkers():
    folder = os.path.join(ROOT, "outputs", "generation")
    rows = BI.set_index("case_id")
    for sub in sorted(os.listdir(folder)):
        p = os.path.join(folder, sub)
        if not os.path.isdir(p):
            continue
        for f in os.listdir(p):
            if not f.startswith("gen_bi_"):
                continue
            d = pd.read_csv(os.path.join(p, f))
            sc = score_column(rows.loc[d.case_id].reset_index(), d.hyp.fillna(""))
            for k in ("form", "time", "purpose", "combined", "value"):
                assert (sc[k].values == d[k].values).all(), (f, k)
