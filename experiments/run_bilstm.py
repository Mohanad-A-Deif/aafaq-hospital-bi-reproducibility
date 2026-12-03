"""Multi-task BiLSTM baseline (shared encoder, one softmax head per AAFAQ dimension).

Word + character-trigram hashing is avoided: a word vocabulary is built from the training split
only. Model selection by mean validation macro-F1 (early stopping, patience 4). Seeds given on
the command line; one prediction file and one per-head result file per seed.
"""
import sys, os, json, time, random
from collections import Counter
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__))
from common import HEADS, load, evaluate, summary
from sklearn.metrics import f1_score

data, out, seeds = sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3].split(",")]
torch.set_num_threads(2)
df = load(data); split = json.load(open(os.path.join(out, "split_ids.json")))
parts = {k: df[df.QuestionID.isin(v)].reset_index(drop=True) for k, v in split.items()}
tok = lambda s: s.split()
cnt = Counter(w for t in parts["train"].text for w in tok(t))
vocab = {w: i + 2 for i, (w, c) in enumerate(cnt.most_common()) if c >= 1}
enc = {h: {l: i for i, l in enumerate(sorted(parts["train"][h].unique()))} for h in HEADS}
dec = {h: {i: l for l, i in enc[h].items()} for h in HEADS}
MAXLEN = 40

def tensorize(d):
    X = torch.zeros(len(d), MAXLEN, dtype=torch.long)
    for i, t in enumerate(d.text):
        ids = [vocab.get(w, 1) for w in tok(t)][:MAXLEN]
        X[i, :len(ids)] = torch.tensor(ids)
    Y = torch.tensor(np.stack([[enc[h].get(l, -100) for l in d[h]] for h in HEADS], 1))
    return X, Y

class MTL(nn.Module):
    def __init__(s, V, E=200, H=192, drop=0.3):
        super().__init__()
        s.emb = nn.Embedding(V, E, padding_idx=0)
        s.lstm = nn.LSTM(E, H, batch_first=True, bidirectional=True)
        s.drop = nn.Dropout(drop)
        s.heads = nn.ModuleList([nn.Linear(2 * H, len(enc[h])) for h in HEADS])
    def forward(s, x):
        m = (x != 0).unsqueeze(-1)
        h, _ = s.lstm(s.drop(s.emb(x)))
        z = h.masked_fill(~m, -1e4).max(1).values
        z = s.drop(z)
        return [hd(z) for hd in s.heads]

Xtr, Ytr = tensorize(parts["train"]); Xva, Yva = tensorize(parts["val"]); Xte, Yte = tensorize(parts["test"])
def predict(model, X):
    model.eval()
    with torch.no_grad():
        outs = model(X)
    return [o.argmax(1).numpy() for o in outs]
def val_f1(model):
    p = predict(model, Xva)
    return np.mean([f1_score(Yva[:, k].numpy(), p[k], average="macro", zero_division=0) for k in range(len(HEADS))])

summ = []
for seed in seeds:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = MTL(len(vocab) + 2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss(ignore_index=-100)
    best, bad, state, t0 = -1, 0, None, time.time()
    for ep in range(30):
        model.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(perm), 32):
            b = perm[i:i + 32]; outs = model(Xtr[b])
            loss = sum(lossf(o, Ytr[b, k]) for k, o in enumerate(outs)) / len(HEADS)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        f = val_f1(model)
        if f > best:
            best, bad, state, best_ep = f, 0, {k: v.clone() for k, v in model.state_dict().items()}, ep + 1
        else:
            bad += 1
            if bad >= 4: break
    model.load_state_dict(state)
    p = predict(model, Xte)
    preds = {h: [dec[h][int(i)] for i in p[k]] for k, h in enumerate(HEADS)}
    ph = evaluate({h: parts["test"][h].tolist() for h in HEADS}, preds); ph.insert(0, "seed", seed)
    ph.to_csv(os.path.join(out, f"per_head_bilstm_seed{seed}.csv"), index=False)
    pd.DataFrame({"QuestionID": parts["test"].QuestionID, **preds}).to_csv(os.path.join(out, f"pred_test_BiLSTM_seed{seed}.csv"), index=False)
    s = summary(ph); s.update(seed=seed, best_epoch=best_ep, val_macro_f1=best, minutes=(time.time() - t0) / 60)
    summ.append(s); print({k: round(float(v), 4) for k, v in s.items()}, flush=True)
pd.DataFrame(summ).to_csv(os.path.join(out, "summary_bilstm.csv"), index=False)
