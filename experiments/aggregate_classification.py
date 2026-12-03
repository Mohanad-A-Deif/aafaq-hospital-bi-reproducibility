"""Aggregate classification results (mean +- SD over seeds) and paired bootstrap CIs vs the BiLSTM."""
import sys, os, glob
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
sys.path.insert(0, os.path.dirname(__file__))
from common import HEADS, load

data, d = sys.argv[1], sys.argv[2]
df = load(data).set_index("QuestionID")
def model_files(prefix):
    return sorted(glob.glob(os.path.join(d, f"pred_test_{prefix}*.csv")))
models = {"Majority": model_files("Majority"), "TF-IDF + LR": model_files("TF-IDF_LR"),
          "BiLSTM (multi-task)": model_files("BiLSTM_seed"), "AraBERT (multi-task)": model_files("AraBERT_seed")}
def mean_macro(pred, ids):
    return np.mean([f1_score(df.loc[ids, h].astype(str), pred.loc[ids, h].astype(str), average="macro", zero_division=0) for h in HEADS])
rows, perhead = [], []
rng = np.random.default_rng(2026)
ref = None
for name, files in models.items():
    if not files: continue
    preds = [pd.read_csv(f).set_index("QuestionID") for f in files]
    ids = preds[0].index
    sc = [mean_macro(p, ids) for p in preds]
    acc = [np.mean([(p.loc[ids, h].astype(str) == df.loc[ids, h].astype(str)).mean() for h in HEADS]) for p in preds]
    rows.append({"model": name, "runs": len(files), "macroF1_mean": np.mean(sc), "macroF1_sd": np.std(sc, ddof=1) if len(sc) > 1 else 0,
                 "acc_mean": np.mean(acc), "acc_sd": np.std(acc, ddof=1) if len(acc) > 1 else 0})
    for h in HEADS:
        perhead.append({"model": name, "head": h, "macro_f1": np.mean([f1_score(df.loc[ids, h].astype(str), p.loc[ids, h].astype(str), average="macro", zero_division=0) for p in preds])})
    if name.startswith("BiLSTM"): ref = (preds[0], ids)
res = pd.DataFrame(rows)
# paired bootstrap of the difference in mean macro-F1 vs BiLSTM (first seed of each), 1,000 resamples
if ref is not None:
    cis = []
    for name, files in models.items():
        if not files or name.startswith("BiLSTM"): cis.append(np.nan); continue
        p = pd.read_csv(files[0]).set_index("QuestionID"); ids = ref[1]; diffs = []
        for _ in range(1000):
            b = rng.choice(ids, size=len(ids), replace=True)
            diffs.append(mean_macro(p, b) - mean_macro(ref[0], b))
        cis.append(f"[{np.percentile(diffs, 2.5):+.3f}, {np.percentile(diffs, 97.5):+.3f}]")
    res["diff_vs_BiLSTM_95CI"] = [c for c, (n, f) in zip(cis, [(n, f) for n, f in models.items() if f])]
res.to_csv(os.path.join(d, "classification_summary.csv"), index=False)
pd.DataFrame(perhead).pivot(index="head", columns="model", values="macro_f1").to_csv(os.path.join(d, "classification_per_head_macroF1.csv"))
print(res.round(4).to_string(index=False))
print(pd.DataFrame(perhead).pivot(index="head", columns="model", values="macro_f1").round(3).to_string())
