"""Multi-task AraBERT classifier (shared encoder, one linear head per AAFAQ dimension).

Run on a GPU (e.g. Google Colab):
    python run_arabert.py --data AAFAQ_Dataset.csv --out outputs/classification \
        --bi hospital_bi_case_study_aafaq_compatible.csv --seeds 13,42,2026
Uses the same grouped 80/10/10 split as the baselines (split_ids.json). Also predicts the
taxonomy labels of the 1,000 Hospital BI questions, which the generation script uses as the
predicted-label (end-to-end) condition.
"""
import argparse, os, sys, json, time, random
import numpy as np, pandas as pd, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup
from sklearn.metrics import f1_score
sys.path.insert(0, os.path.dirname(__file__))
from common import HEADS, load, make_split, evaluate, summary, normalize

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--bi")
ap.add_argument("--model", default="aubmindlab/bert-base-arabertv02")
ap.add_argument("--seeds", default="13,42,2026"); ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--maxlen", type=int, default=64); ap.add_argument("--patience", type=int, default=3)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
df = load(a.data)
sp = os.path.join(a.out, "split_ids.json")
split = json.load(open(sp)) if os.path.exists(sp) else make_split(df, sp)
parts = {k: df[df.QuestionID.isin(v)].reset_index(drop=True) for k, v in split.items()}
enc = {h: {l: i for i, l in enumerate(sorted(parts["train"][h].unique()))} for h in HEADS}
dec = {h: {i: l for l, i in enc[h].items()} for h in HEADS}
tok = AutoTokenizer.from_pretrained(a.model)

def batches(d, shuffle, with_y=True):
    order = np.random.permutation(len(d)) if shuffle else np.arange(len(d))
    for i in range(0, len(d), a.bs):
        b = d.iloc[order[i:i + a.bs]]
        t = tok(b.text.tolist(), padding=True, truncation=True, max_length=a.maxlen, return_tensors="pt").to(dev)
        y = torch.tensor([[enc[h].get(l, -100) for h, l in zip(HEADS, row)] for row in zip(*[b[h] for h in HEADS])]).to(dev) if with_y else None
        yield t, y

class MTL(nn.Module):
    def __init__(s):
        super().__init__()
        s.enc = AutoModel.from_pretrained(a.model); H = s.enc.config.hidden_size
        s.drop = nn.Dropout(0.1); s.heads = nn.ModuleList([nn.Linear(H, len(enc[h])) for h in HEADS])
    def forward(s, t):
        z = s.drop(s.enc(**t).last_hidden_state[:, 0])
        return [hd(z) for hd in s.heads]

def predict(model, d):
    model.eval(); P = [[] for _ in HEADS]
    with torch.no_grad():
        for t, _ in batches(d, False, with_y=False):
            for k, o in enumerate(model(t)): P[k] += o.argmax(1).tolist()
    return {h: [dec[h][i] for i in P[k]] for k, h in enumerate(HEADS)}

bi = None
if a.bi:
    bi = pd.read_csv(a.bi); bi["text"] = bi.question_ar.map(normalize)
summ = []
for seed in [int(s) for s in a.seeds.split(",")]:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = MTL().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps = a.epochs * ((len(parts["train"]) + a.bs - 1) // a.bs)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    lossf = nn.CrossEntropyLoss(ignore_index=-100)
    best, bad, t0 = -1, 0, time.time()
    for ep in range(a.epochs):
        model.train()
        for t, y in batches(parts["train"], True):
            outs = model(t); loss = sum(lossf(o, y[:, k]) for k, o in enumerate(outs)) / len(HEADS)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        pv = predict(model, parts["val"])
        f = np.mean([f1_score(parts["val"][h], pv[h], average="macro", zero_division=0) for h in HEADS])
        print(f"seed {seed} epoch {ep+1} val_macroF1 {f:.4f}", flush=True)
        if f > best:
            best, bad, best_ep = f, 0, ep + 1
            torch.save(model.state_dict(), os.path.join(a.out, f"arabert_seed{seed}.pt"))
        else:
            bad += 1
            if bad >= a.patience: break
    model.load_state_dict(torch.load(os.path.join(a.out, f"arabert_seed{seed}.pt"), map_location=dev))
    pt = predict(model, parts["test"])
    ph = evaluate({h: parts["test"][h].tolist() for h in HEADS}, pt); ph.insert(0, "seed", seed)
    ph.to_csv(os.path.join(a.out, f"per_head_arabert_seed{seed}.csv"), index=False)
    pd.DataFrame({"QuestionID": parts["test"].QuestionID, **pt}).to_csv(os.path.join(a.out, f"pred_test_AraBERT_seed{seed}.csv"), index=False)
    # predicted labels for all AAFAQ rows (train rows via the same model) are not used; test only.
    if bi is not None:
        pb = predict(model, bi)
        pd.DataFrame({"case_id": bi.case_id, **pb}).to_csv(os.path.join(a.out, f"pred_bi_AraBERT_seed{seed}.csv"), index=False)
    s = summary(ph); s.update(seed=seed, best_epoch=best_ep, val_macro_f1=best, minutes=(time.time() - t0) / 60)
    summ.append(s); print(s, flush=True)
pd.DataFrame(summ).to_csv(os.path.join(a.out, "summary_arabert.csv"), index=False)
