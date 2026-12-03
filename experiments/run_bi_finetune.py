"""In-domain test of taxonomy conditioning on the synthetic Hospital BI questions.

AraT5 is fine-tuned on a training split of the 1,000 BI questions and evaluated on a held-out
test split, once without and once with taxonomy labels in the input. Answers are scored with the
deterministic checkers (form, time, purpose, combined, value) and with BLEU/chrF/ROUGE-L against
the reference answers. Gold labels are used for training; testing uses gold labels and the
AraBERT-predicted labels (pred_bi_AraBERT_seed*.csv) of the same seed.

Run on a GPU after run_arabert.py:
    python run_bi_finetune.py --bi data/case_study/hospital_bi_case_study_aafaq_compatible.csv \
        --cls outputs/classification --out outputs/bi_finetune --seeds 13,42,2026 --bs 8 --accum 2
Split: 600/200/200, stratified by expected answer form, seed 2026 (saved as bi_split.json).
The synthetic-data disclaimer sentences are removed from the evidence text, so the model sees
only the department, metric, value, time scope and risk status.
"""
import argparse, os, sys, json, random, time, gc, re
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sklearn.model_selection import train_test_split
from scipy import stats
import sacrebleu
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import normalize
from aafaq_bi.checkers import form_ok, time_ok, purpose_ok, value_ok

ap = argparse.ArgumentParser()
ap.add_argument("--bi", required=True); ap.add_argument("--cls", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="UBC-NLP/AraT5v2-base-1024")
ap.add_argument("--seeds", default="13,42,2026"); ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--accum", type=int, default=2); ap.add_argument("--src_len", type=int, default=256)
ap.add_argument("--tgt_len", type=int, default=96); ap.add_argument("--beams", type=int, default=4)
ap.add_argument("--configs", default="none,full")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
CFG = {"none": [], "AT_TC_PC": ["AnswerType", "TemporalContext", "PurposeContext"],
       "full": ["AnswerType", "Intent", "CognitiveLevel", "TemporalContext", "PurposeContext"]}
AR = {"AnswerType": "نوع الإجابة", "Intent": "النية", "CognitiveLevel": "المستوى المعرفي",
      "TemporalContext": "السياق الزمني", "PurposeContext": "سياق الغرض"}

bi = pd.read_csv(a.bi)
for c in CFG["full"]:
    bi[c] = bi[f"AAFAQ_{c}"].astype(str)
def clean_ctx(s):
    s = re.sub(r"^بيان تركيبي[^:]*:\s*", "", str(s))
    return re.sub(r"\s*لا يمثل هذا البيان.*$", "", s).strip()
bi["ctx"] = bi.AAFAQ_AnswerSourceText.map(clean_ctx)
sp = os.path.join(a.out, "bi_split.json")
if os.path.exists(sp):
    split = json.load(open(sp))
else:
    tr, rest = train_test_split(bi.case_id, test_size=0.4, random_state=2026, stratify=bi.expected_answer_form)
    va, te = train_test_split(rest, test_size=0.5, random_state=2026, stratify=bi.set_index("case_id").loc[rest].expected_answer_form)
    split = {"train": tr.tolist(), "val": va.tolist(), "test": te.tolist()}; json.dump(split, open(sp, "w"))
P = {k: bi[bi.case_id.isin(v)].reset_index(drop=True) for k, v in split.items()}

def source(row, dims, lab=None):
    lab = row if lab is None else lab
    s = f"سؤال: {row['question_ar']} | سياق: {row['ctx']}"
    for d in dims:
        s += f" | {AR[d]}: {lab[d]}"
    return s

def rouge_l(h, r):
    h, r = normalize(h).split(), normalize(r).split()
    if not h or not r: return 0.0
    dp = [[0] * (len(r) + 1) for _ in range(len(h) + 1)]
    for i in range(len(h)):
        for j in range(len(r)):
            dp[i + 1][j + 1] = dp[i][j] + 1 if h[i] == r[j] else max(dp[i][j + 1], dp[i + 1][j])
    l = dp[-1][-1]
    return 0.0 if l == 0 else 2 * (l / len(h)) * (l / len(r)) / (l / len(h) + l / len(r))

def batches(d, dims, lab=None, order=None):
    order = np.arange(len(d)) if order is None else order
    for i in range(0, len(d), a.bs):
        idx = order[i:i + a.bs]
        yield idx, [source(d.iloc[j], dims, None if lab is None else lab.iloc[j]) for j in idx]

def train(dims, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(a.model); model = AutoModelForSeq2SeqLM.from_pretrained(a.model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr); best, bad, state = 1e9, 0, None
    for ep in range(a.epochs):
        model.train(); opt.zero_grad()
        for n, (idx, srcs) in enumerate(batches(P["train"], dims, order=np.random.permutation(len(P["train"])))):
            x = tok(srcs, max_length=a.src_len, truncation=True, padding=True, return_tensors="pt").to(dev)
            y = tok(text_target=P["train"].reference_answer_ar.iloc[idx].tolist(), max_length=a.tgt_len, truncation=True, padding=True, return_tensors="pt").input_ids.to(dev)
            y[y == tok.pad_token_id] = -100
            (model(**x, labels=y).loss / a.accum).backward()
            if (n + 1) % a.accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad()
        opt.step(); opt.zero_grad()
        model.eval(); vl = []
        with torch.no_grad():
            for idx, srcs in batches(P["val"], dims):
                x = tok(srcs, max_length=a.src_len, truncation=True, padding=True, return_tensors="pt").to(dev)
                y = tok(text_target=P["val"].reference_answer_ar.iloc[idx].tolist(), max_length=a.tgt_len, truncation=True, padding=True, return_tensors="pt").input_ids.to(dev)
                y[y == tok.pad_token_id] = -100; vl.append(model(**x, labels=y).loss.item())
        v = float(np.mean(vl)); print(f"  epoch {ep+1} val_loss {v:.4f}", flush=True)
        if v < best: best, bad, state = v, 0, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 3: break
    model.load_state_dict(state); del opt; gc.collect(); torch.cuda.empty_cache()
    return tok, model

def generate(tok, model, d, dims, lab):
    out = []; model.eval()
    with torch.no_grad():
        for idx, srcs in batches(d, dims, lab):
            x = tok(srcs, max_length=a.src_len, truncation=True, padding=True, return_tensors="pt").to(dev)
            g = model.generate(**x, num_beams=a.beams, max_new_tokens=a.tgt_len, no_repeat_ngram_size=3)
            out += tok.batch_decode(g, skip_special_tokens=True)
    return out

def score(hyp, d):
    rows = []
    for h, (_, r) in zip(hyp, d.iterrows()):
        f, t, p = int(form_ok(h, r)), int(time_ok(h, r)), int(purpose_ok(h, r))
        rows.append({"form": f, "time": t, "purpose": p, "combined": f * t * p, "value": int(value_ok(h, r))})
    return pd.DataFrame(rows)

results = []; te = P["test"]
for seed in [int(s) for s in a.seeds.split(",")]:
    pb = pd.read_csv(os.path.join(a.cls, f"pred_bi_AraBERT_seed{seed}.csv")).astype(str).set_index("case_id").loc[te.case_id].reset_index()
    for cfg in a.configs.split(","):
        dims = CFG[cfg]; t0 = time.time(); print(f"seed {seed} config {cfg}", flush=True)
        tok, model = train(dims, seed)
        for mode, lab in ([("question_only", None)] if not dims else [("gold", None), ("predicted", pb)]):
            hyp = generate(tok, model, te, dims, lab); sc = score(hyp, te)
            hn, rn = [normalize(h) for h in hyp], [normalize(r) for r in te.reference_answer_ar]
            pd.concat([te[["case_id", "expected_answer_form", "bi_purpose_target", "temporal_context"]], pd.Series(hyp, name="hyp"), sc], axis=1)\
              .to_csv(os.path.join(a.out, f"bi_test_{cfg}_{mode}_seed{seed}.csv"), index=False)
            r = {"seed": seed, "config": cfg, "labels": mode,
                 "BLEU": sacrebleu.corpus_bleu(hn, [rn], tokenize="intl").score, "chrF": sacrebleu.corpus_chrf(hn, [rn]).score,
                 "ROUGE_L": 100 * np.mean([rouge_l(h, r) for h, r in zip(hyp, te.reference_answer_ar)]),
                 **{f"{k}_%": 100 * sc[k].mean() for k in sc}, "minutes": (time.time() - t0) / 60}
            results.append(r); print(r, flush=True)
            pd.DataFrame(results).to_csv(os.path.join(a.out, "bi_finetune_results.csv"), index=False)
        del model, tok; gc.collect(); torch.cuda.empty_cache()
