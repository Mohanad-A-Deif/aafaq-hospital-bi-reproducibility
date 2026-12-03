"""Additional tables used in the text and in Figure 3.

  T_cls_perclass.csv       AraBERT per-class F1 on the AAFAQ test split (predictions pooled over
                           the three seeds), with test and training frequencies
  T_gen_by_answertype.csv  AAFAQ generation: corpus chrF by gold answer type, per seed, for the
                           no-label model and the full-label model (gold and predicted labels)

Requires data/aafaq/AAFAQ_Dataset.csv (see data/README.md).
Usage: python scripts/extra_tables.py
"""
import os, sys, glob, json
import pandas as pd, sacrebleu
from sklearn.metrics import precision_recall_fscore_support
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from common import HEADS, load, normalize
O = os.path.join(ROOT, "outputs"); T = os.path.join(O, "final_tables"); os.makedirs(T, exist_ok=True)
SEEDS = [13, 42, 2026]
df = load(os.path.join(ROOT, "data", "aafaq", "AAFAQ_Dataset.csv")).set_index("QuestionID")
split = json.load(open(os.path.join(ROOT, "data", "splits", "aafaq_split_ids.json")))
train = df.loc[df.index.isin(split["train"])]

# per-class F1, AraBERT, pooled over seeds
P = [pd.read_csv(f).set_index("QuestionID") for f in sorted(glob.glob(os.path.join(O, "classification", "pred_test_AraBERT_seed*.csv")))]
rows = []
for h in HEADS:
    gold = pd.concat([df.loc[p.index, h] for p in P]); pred = pd.concat([p[h].astype(str) for p in P])
    labels = sorted(set(gold) | set(pred))
    _, _, f1, n = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    t = pd.DataFrame({"head": h, "label": labels, "f1": f1, "test_n": n / len(P)})
    t["train_n"] = t.label.map(train[h].value_counts()).fillna(0).astype(int)
    rows.append(t[t.test_n > 0])
pd.concat(rows).to_csv(os.path.join(T, "T_cls_perclass.csv"), index=False)

# chrF by answer type
refs = df.Answer.map(normalize); rows = []
for cfg in ("none_question_only", "full_gold", "full_predicted"):
    for seed in SEEDS:
        g = pd.read_csv(glob.glob(os.path.join(O, "generation", "*", f"gen_test_{cfg}_seed{seed}.csv"))[0]).set_index("QuestionID")
        at = df.loc[g.index, "AnswerType"]
        for t, ids in g.groupby(at).groups.items():
            hyp = g.loc[ids].hyp.fillna("").map(normalize).tolist()
            rows.append({"cfg": cfg, "seed": seed, "AT": t, "n": len(ids),
                         "chrF": sacrebleu.corpus_chrf(hyp, [refs.loc[ids].tolist()]).score})
pd.DataFrame(rows).to_csv(os.path.join(T, "T_gen_by_answertype.csv"), index=False)
print("done")
