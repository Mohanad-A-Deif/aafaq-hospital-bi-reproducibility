"""Majority and TF-IDF + logistic-regression baselines for multi-dimensional AAFAQ classification."""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack
sys.path.insert(0, os.path.dirname(__file__))
from common import HEADS, load, make_split, evaluate, summary

data, out = sys.argv[1], sys.argv[2]
df = load(data)
split = make_split(df, os.path.join(out, "split_ids.json"))
idx = {k: df.QuestionID.isin(v).values for k, v in split.items()}
tr, va, te = (df[idx[k]] for k in ("train", "val", "test"))
print({k: int(v.sum()) for k, v in idx.items()})
preds = {}
# majority
maj = {h: [tr[h].mode()[0]] * len(te) for h in HEADS}
preds["Majority"] = maj
# tf-idf + LR, C tuned on validation per head
cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)
Xtr = hstack([cv.fit_transform(tr.text), wv.fit_transform(tr.text)]).tocsr()
Xva = hstack([cv.transform(va.text), wv.transform(va.text)]).tocsr()
Xte = hstack([cv.transform(te.text), wv.transform(te.text)]).tocsr()
lr, chosen = {}, {}
from sklearn.metrics import f1_score
for h in HEADS:
    best = None
    for C in (0.5, 2, 8, 32):
        m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, tr[h])
        f = f1_score(va[h], m.predict(Xva), average="macro", zero_division=0)
        if best is None or f > best[0]:
            best = (f, C, m)
    chosen[h] = best[1]
    lr[h] = best[2].predict(Xte).tolist()
preds["TF-IDF + LR"] = lr
yt = {h: te[h].tolist() for h in HEADS}
res = []
for name, p in preds.items():
    ph = evaluate(yt, p); ph.insert(0, "model", name); res.append(ph)
    pd.DataFrame({"QuestionID": te.QuestionID, **{h: p[h] for h in HEADS}}).to_csv(
        os.path.join(out, f"pred_test_{name.replace(' ', '').replace('+', '_')}.csv"), index=False)
    print(name, {k: round(v, 4) for k, v in summary(ph).items()})
pd.concat(res).to_csv(os.path.join(out, "per_head_classical.csv"), index=False)
json.dump(chosen, open(os.path.join(out, "tfidf_lr_chosen_C.json"), "w"))
