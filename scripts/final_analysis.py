"""Aggregates all reported results from the saved item-level outputs (no training).

Writes CSV tables to outputs/final_tables:
  T_cls_overall.csv, T_cls_perhead.csv           AAFAQ classification
  T_cls_bootstrap.csv                             paired bootstrap, AraBERT vs baselines
  T_gen_aafaq_and_zeroshot.csv                    AAFAQ generation and zero-shot BI checks (mean/SD over seeds)
  T_gen_aafaq_paired.csv                          paired bootstrap of BLEU vs the no-label model
  T_bi_indomain.csv, T_bi_indomain_mcnemar.csv    BI in-domain fine-tuning (600/200/200)
  T_bi_pred_by_purpose.csv                        predicted-label condition by BI purpose
  T_bi_transfer.csv, T_bi_labelshift.csv          AraBERT label transfer to BI and label-distribution shift
  BI_dataset_structure.json                       template and label statistics of the BI set

Requires data/aafaq/AAFAQ_Dataset.csv (see data/README.md).
"""
import os, sys, glob, json
import numpy as np, pandas as pd
from scipy import stats
import sacrebleu
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "experiments")); sys.path.insert(0, os.path.join(ROOT, "src"))
from common import HEADS, load, normalize
O = os.path.join(ROOT, "outputs"); T = os.path.join(O, "final_tables"); os.makedirs(T, exist_ok=True)
rng = np.random.default_rng(2026); SEEDS = [13, 42, 2026]
df = load(os.path.join(ROOT, "data", "aafaq", "AAFAQ_Dataset.csv")).set_index("QuestionID")
bi = pd.read_csv(os.path.join(ROOT, "data/case_study/hospital_bi_case_study_aafaq_compatible.csv"))

# ---- classification (all seeds) ----
from sklearn.metrics import f1_score
C = os.path.join(O, "classification")
def runs(pat): return sorted(glob.glob(os.path.join(C, pat)))
models = {"Majority": runs("pred_test_Majority.csv"), "TF-IDF + LR": runs("pred_test_TF-IDF_LR.csv"),
          "BiLSTM": runs("pred_test_BiLSTM_seed*.csv"), "AraBERT": runs("pred_test_AraBERT_seed*.csv")}
def head_scores(p):
    ids = p.index
    return {h: (f1_score(df.loc[ids, h], p.loc[ids, h].astype(str), average="macro", zero_division=0),
                (df.loc[ids, h] == p.loc[ids, h].astype(str)).mean()) for h in HEADS}
ov, ph = [], []
for m, fs in models.items():
    per = [head_scores(pd.read_csv(f).set_index("QuestionID")) for f in fs]
    f1 = [np.mean([s[h][0] for h in HEADS]) for s in per]; ac = [np.mean([s[h][1] for h in HEADS]) for s in per]
    ov.append({"model": m, "runs": len(fs), "macroF1_mean": np.mean(f1), "macroF1_sd": np.std(f1, ddof=1) if len(f1) > 1 else np.nan,
               "acc_mean": np.mean(ac), "acc_sd": np.std(ac, ddof=1) if len(ac) > 1 else np.nan})
    for h in HEADS:
        v = [s[h][0] for s in per]
        ph.append({"model": m, "head": h, "macroF1_mean": np.mean(v), "macroF1_sd": np.std(v, ddof=1) if len(v) > 1 else np.nan})
# seed-matched paired bootstrap AraBERT vs each baseline (1,000 resamples per seed, pooled percentiles)
test_ids = pd.read_csv(models["AraBERT"][0]).QuestionID.values
def mmf1(p, ids): return np.mean([f1_score(df.loc[ids, h], p.loc[ids, h].astype(str), average="macro", zero_division=0) for h in HEADS])
ara = [pd.read_csv(f).set_index("QuestionID") for f in models["AraBERT"]]
cmp = []
for m in ("TF-IDF + LR", "BiLSTM"):
    base = [pd.read_csv(f).set_index("QuestionID") for f in models[m]]
    diffs = []
    for k, a in enumerate(ara):
        b = base[k % len(base)]
        for _ in range(334):
            s = rng.choice(test_ids, len(test_ids), replace=True); diffs.append(mmf1(a, s) - mmf1(b, s))
    cmp.append({"comparison": f"AraBERT - {m}", "diff_mean": np.mean(diffs), "ci_low": np.percentile(diffs, 2.5),
                "ci_high": np.percentile(diffs, 97.5), "p_le_0": np.mean(np.array(diffs) <= 0)})
pd.DataFrame(ov).to_csv(os.path.join(T, "T_cls_overall.csv"), index=False)
pd.DataFrame(ph).to_csv(os.path.join(T, "T_cls_perhead.csv"), index=False)
pd.DataFrame(cmp).to_csv(os.path.join(T, "T_cls_bootstrap.csv"), index=False)

# ---- AAFAQ generation ----
G = pd.read_csv(os.path.join(O, "generation", "generation_all_seeds.csv"))
ORDER = [("none", "question_only"), ("AT", "predicted"), ("AT_TC", "predicted"), ("AT_TC_PC", "predicted"), ("full", "predicted"), ("full", "gold")]
gm = ["BLEU", "chrF", "ROUGE_L", "BERTScore_F1"]; bm = ["BI_form_%", "BI_time_%", "BI_purpose_%", "BI_combined_%", "BI_value_%"]
agg = G.groupby(["config", "labels"])[gm + bm].agg(["mean", "std"]).loc[ORDER]
agg.columns = [f"{a}_{b}" for a, b in agg.columns]
agg.reset_index().to_csv(os.path.join(T, "T_gen_aafaq_and_zeroshot.csv"), index=False)
# paired bootstrap of corpus BLEU / chrF vs none, per seed (1,000 resamples), pooled
def gfile(cfg, lab, seed):
    f = glob.glob(os.path.join(O, "generation", "*", f"gen_test_{cfg}_{lab}_seed{seed}.csv"))
    return pd.read_csv(f[0]).set_index("QuestionID")
refs = df.Answer.map(normalize)
pair = []
for cfg, lab in ORDER[1:]:
    d_b, d_c = [], []
    for seed in SEEDS:
        a = gfile(cfg, lab, seed); n = gfile("none", "question_only", seed).loc[a.index]
        ids = a.index.values; ha = a.hyp.fillna("").map(normalize); hn = n.hyp.fillna("").map(normalize); r = refs.loc[ids]
        for _ in range(334):
            s = rng.integers(0, len(ids), len(ids))
            rr = [r.iloc[s].tolist()]
            d_b.append(sacrebleu.corpus_bleu(ha.iloc[s].tolist(), rr, tokenize="intl").score - sacrebleu.corpus_bleu(hn.iloc[s].tolist(), rr, tokenize="intl").score)
    pair.append({"config": cfg, "labels": lab, "BLEU_diff_vs_none": np.mean(d_b), "ci_low": np.percentile(d_b, 2.5), "ci_high": np.percentile(d_b, 97.5)})
pd.DataFrame(pair).to_csv(os.path.join(T, "T_gen_aafaq_paired.csv"), index=False)

# ---- BI in-domain ----
B = os.path.join(O, "bi_finetune")
R = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(B, "*", "bi_finetune_results.csv"))])
im = ["BLEU", "chrF", "ROUGE_L", "form_%", "time_%", "purpose_%", "combined_%", "value_%"]
ia = R.groupby(["config", "labels"])[im].agg(["mean", "std"]); ia.columns = [f"{a}_{b}" for a, b in ia.columns]
ia.reset_index().to_csv(os.path.join(T, "T_bi_indomain.csv"), index=False)
# item-level McNemar (per seed) predicted vs gold for purpose and combined
mc = []
for seed in SEEDS:
    g = pd.read_csv(glob.glob(os.path.join(B, "*", f"bi_test_full_gold_seed{seed}.csv"))[0]).set_index("case_id")
    p = pd.read_csv(glob.glob(os.path.join(B, "*", f"bi_test_full_predicted_seed{seed}.csv"))[0]).set_index("case_id").loc[g.index]
    n = pd.read_csv(glob.glob(os.path.join(B, "*", f"bi_test_none_question_only_seed{seed}.csv"))[0]).set_index("case_id").loc[g.index]
    for k in ("form", "purpose", "combined"):
        b = int(((g[k] == 1) & (p[k] == 0)).sum()); c = int(((g[k] == 0) & (p[k] == 1)).sum())
        mc.append({"seed": seed, "criterion": k, "gold_only": b, "pred_only": c,
                   "mcnemar_p": stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0,
                   "none_vs_gold_identical_hyp_%": 100 * (n.hyp == g.hyp).mean()})
pd.DataFrame(mc).to_csv(os.path.join(T, "T_bi_indomain_mcnemar.csv"), index=False)
# purpose failures by purpose class (predicted)
pp = []
for seed in SEEDS:
    p = pd.read_csv(glob.glob(os.path.join(B, "*", f"bi_test_full_predicted_seed{seed}.csv"))[0])
    for g_, s in p.groupby("bi_purpose_target"):
        pp.append({"seed": seed, "purpose": g_, "n": len(s), "purpose_%": 100 * s.purpose.mean(), "form_%": 100 * s.form.mean()})
pd.DataFrame(pp).groupby("purpose")[["n", "purpose_%", "form_%"]].mean().to_csv(os.path.join(T, "T_bi_pred_by_purpose.csv"))

# ---- AraBERT transfer to BI and label shift ----
split = json.load(open(os.path.join(C, "split_ids.json"))); tr = df.loc[df.index.isin(split["train"])]
DIMS = ["AnswerType", "Intent", "CognitiveLevel", "TemporalContext", "PurposeContext"]
tf = []
for seed in SEEDS:
    p = pd.read_csv(os.path.join(C, f"pred_bi_AraBERT_seed{seed}.csv")).set_index("case_id").loc[bi.case_id]
    for d in DIMS:
        gold = bi[f"AAFAQ_{d}"].astype(str).values
        tf.append({"seed": seed, "dim": d, "acc": (p[d].astype(str).values == gold).mean(),
                   "macroF1": f1_score(gold, p[d].astype(str).values, average="macro", zero_division=0)})
tfd = pd.DataFrame(tf).groupby("dim")[["acc", "macroF1"]].agg(["mean", "std"]); tfd.columns = [f"{a}_{b}" for a, b in tfd.columns]
aa = pd.DataFrame(ph); aa = aa[(aa.model == "AraBERT") & aa["head"].isin(DIMS)].set_index("head")["macroF1_mean"].rename("AAFAQ_test_macroF1")
tfd.join(aa).to_csv(os.path.join(T, "T_bi_transfer.csv"))
ls = []
for d in DIMS:
    bc = bi[f"AAFAQ_{d}"].astype(str).value_counts(normalize=True)
    tc = tr[d].value_counts(normalize=True)
    for lab, share in bc.items():
        ls.append({"dim": d, "label": lab, "BI_%": 100 * share, "AAFAQ_train_%": 100 * tc.get(lab, 0.0)})
pd.DataFrame(ls).to_csv(os.path.join(T, "T_bi_labelshift.csv"), index=False)

# BI dataset structure
def skel(r, s):
    import re
    s = str(s)
    for a, b in [(str(r.expected_time_scope), "<T>"), (r.department_ar, "<D>"), (r.operational_metric_ar, "<M>"), (f"{r.synthetic_value}", "<V>"),
                 (f"{r.synthetic_value:g}", "<V>"), (str(r.risk_status), "<R>"), (str(r.unit), "<U>")]:
        s = s.replace(a, b)
    return re.sub(r"المنطقة \S+", "المنطقة <Z>", s)
qt = bi.apply(lambda r: skel(r, r.question_ar), axis=1); at = bi.apply(lambda r: skel(r, r.reference_answer_ar), axis=1)
json.dump({"question_templates": int(qt.nunique()), "answer_templates": int(at.nunique()),
           "q_to_single_answer_template_%": float(100 * (pd.DataFrame({"q": qt, "a": at}).groupby("q").a.nunique() == 1).mean()),
           "departments": int(bi.department_ar.nunique()), "metrics": int(bi.operational_metric.nunique()),
           "answer_forms": bi.expected_answer_form.value_counts().to_dict(), "purpose": bi.bi_purpose_target.value_counts().to_dict(),
           "temporal": bi.temporal_context.value_counts().to_dict(), "risk": bi.risk_status.value_counts().to_dict()},
          open(os.path.join(T, "BI_dataset_structure.json"), "w"), ensure_ascii=False, indent=1)
print("done")
