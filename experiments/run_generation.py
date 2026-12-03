"""Taxonomy-conditioned Arabic answer generation with AraT5 (question-only vs taxonomy-conditioned).

Run on a GPU (e.g. Google Colab), after run_arabert.py:
    python run_generation.py --data AAFAQ_Dataset.csv --bi hospital_bi_case_study_aafaq_compatible.csv \
        --cls outputs/classification --out outputs/generation --seeds 13,42,2026

Conditioning configurations (each fine-tuned separately, same hyper-parameters and seeds):
    none  : question (+ evidence)                                   -> answer
    AT    : + [AnswerType]
    AT_TC : + [AnswerType, TemporalContext]
    AT_TC_PC : + [AnswerType, TemporalContext, PurposeContext]
    full  : + [AnswerType, Intent, CognitiveLevel, TemporalContext, PurposeContext]
Models are trained with gold labels and tested with (i) predicted labels from the AraBERT
classifier (end-to-end) and (ii) gold labels (upper bound, 'full' only).
The same fine-tuned models answer the 1,000 synthetic Hospital BI questions; their outputs are
scored with the deterministic checkers in src/aafaq_bi/checkers.py.
"""
import argparse, os, sys, json, random, time, gc
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import sacrebleu
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from common import load, normalize
from aafaq_bi.checkers import form_ok, time_ok, purpose_ok, value_ok

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--bi", required=True)
ap.add_argument("--cls", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--model", default="UBC-NLP/AraT5v2-base-1024")
ap.add_argument("--seeds", default="13,42,2026"); ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--accum", type=int, default=1, help="gradient accumulation steps; effective batch = bs*accum")
ap.add_argument("--src_len", type=int, default=384); ap.add_argument("--tgt_len", type=int, default=128)
ap.add_argument("--beams", type=int, default=4); ap.add_argument("--no_context", action="store_true")
ap.add_argument("--configs", default="none,AT,AT_TC,AT_TC_PC,full")
ap.add_argument("--bertscore", action="store_true", help="also compute BERTScore (needs model download)")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
CFG = {"none": [], "AT": ["AnswerType"], "AT_TC": ["AnswerType", "TemporalContext"],
       "AT_TC_PC": ["AnswerType", "TemporalContext", "PurposeContext"],
       "full": ["AnswerType", "Intent", "CognitiveLevel", "TemporalContext", "PurposeContext"]}
AR = {"AnswerType": "نوع الإجابة", "Intent": "النية", "CognitiveLevel": "المستوى المعرفي",
      "TemporalContext": "السياق الزمني", "PurposeContext": "سياق الغرض"}

df = load(a.data); split = json.load(open(os.path.join(a.cls, "split_ids.json")))
parts = {k: df[df.QuestionID.isin(v)].reset_index(drop=True) for k, v in split.items()}
bi = pd.read_csv(a.bi)
for c in CFG["full"]:
    bi[c] = bi[f"AAFAQ_{c}"].astype(str)
bi["QuestionText"], bi["AnswerSourceText"], bi["Answer"] = bi.question_ar, bi.AAFAQ_AnswerSourceText, bi.reference_answer_ar

def source(row, dims, labels=None):
    s = f"سؤال: {row['QuestionText']}"
    if not a.no_context:
        s += f" | سياق: {row['AnswerSourceText']}"
    lab = row if labels is None else labels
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
    l = dp[-1][-1]; p, rc = l / len(h), l / len(r)
    return 0.0 if l == 0 else 2 * p * rc / (p + rc)

def gen_metrics(hyp, ref):
    hyp_n, ref_n = [normalize(x) for x in hyp], [normalize(x) for x in ref]
    m = {"BLEU": sacrebleu.corpus_bleu(hyp_n, [ref_n], tokenize="intl").score,
         "chrF": sacrebleu.corpus_chrf(hyp_n, [ref_n]).score,
         "ROUGE_L": 100 * np.mean([rouge_l(h, r) for h, r in zip(hyp, ref)])}
    if a.bertscore:
        from bert_score import score
        m["BERTScore_F1"] = float(score(hyp_n, ref_n, lang="ar", verbose=False)[2].mean())
    return m

def train(dims, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(a.model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    tr, va = parts["train"], parts["val"]
    best, bad = 1e9, 0
    for ep in range(a.epochs):
        model.train(); order = np.random.permutation(len(tr))
        opt.zero_grad()
        for n, i in enumerate(range(0, len(tr), a.bs)):
            b = tr.iloc[order[i:i + a.bs]]
            x = tok([source(r, dims) for _, r in b.iterrows()], max_length=a.src_len, truncation=True, padding=True, return_tensors="pt").to(dev)
            y = tok(text_target=b.Answer.tolist(), max_length=a.tgt_len, truncation=True, padding=True, return_tensors="pt").input_ids.to(dev)
            y[y == tok.pad_token_id] = -100
            loss = model(**x, labels=y).loss / a.accum
            loss.backward()
            if (n + 1) % a.accum == 0 or i + a.bs >= len(tr):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); opt.zero_grad()
        model.eval(); vl = []
        with torch.no_grad():
            for i in range(0, len(va), a.bs):
                b = va.iloc[i:i + a.bs]
                x = tok([source(r, dims) for _, r in b.iterrows()], max_length=a.src_len, truncation=True, padding=True, return_tensors="pt").to(dev)
                y = tok(text_target=b.Answer.tolist(), max_length=a.tgt_len, truncation=True, padding=True, return_tensors="pt").input_ids.to(dev)
                y[y == tok.pad_token_id] = -100
                vl.append(model(**x, labels=y).loss.item())
        v = float(np.mean(vl)); print(f"  epoch {ep+1} val_loss {v:.4f}", flush=True)
        if v < best:
            best, bad, state = v, 0, {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 2: break
    model.load_state_dict(state)
    del opt; gc.collect(); torch.cuda.empty_cache()
    return tok, model

def generate(tok, model, rows, dims, labels):
    out = []; model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), a.bs):
            b = rows.iloc[i:i + a.bs]
            srcs = [source(r, dims, None if labels is None else labels.iloc[i + j]) for j, (_, r) in enumerate(b.iterrows())]
            x = tok(srcs, max_length=a.src_len, truncation=True, padding=True, return_tensors="pt").to(dev)
            g = model.generate(**x, num_beams=a.beams, max_new_tokens=a.tgt_len, no_repeat_ngram_size=3)
            out += tok.batch_decode(g, skip_special_tokens=True)
    return out

def bi_scores(hyp):
    rows = []
    for h, (_, r) in zip(hyp, bi.iterrows()):
        f, t, p = int(form_ok(h, r)), int(time_ok(h, r)), int(purpose_ok(h, r))
        rows.append({"form": f, "time": t, "purpose": p, "combined": f * t * p, "value": int(value_ok(h, r))})
    return pd.DataFrame(rows)

results = []
for seed in [int(s) for s in a.seeds.split(",")]:
    pt = pd.read_csv(os.path.join(a.cls, f"pred_test_AraBERT_seed{seed}.csv")).set_index("QuestionID").loc[parts["test"].QuestionID].reset_index().astype(str)
    pb = pd.read_csv(os.path.join(a.cls, f"pred_bi_AraBERT_seed{seed}.csv")).astype(str)
    for cfg in a.configs.split(","):
        dims = CFG[cfg]; t0 = time.time(); print(f"seed {seed} config {cfg}", flush=True)
        tok, model = train(dims, seed)
        modes = [("question_only", None)] if not dims else [("predicted", "pred")] + ([("gold", "gold")] if cfg == "full" else [])
        for mode, src_lab in modes:
            lab_t = None if src_lab != "pred" else pt
            lab_b = None if src_lab != "pred" else pb
            hyp = generate(tok, model, parts["test"], dims, lab_t)
            m = gen_metrics(hyp, parts["test"].Answer.tolist())
            hb = generate(tok, model, bi, dims, lab_b)
            bs = bi_scores(hb)
            pd.DataFrame({"QuestionID": parts["test"].QuestionID, "hyp": hyp}).to_csv(os.path.join(a.out, f"gen_test_{cfg}_{mode}_seed{seed}.csv"), index=False)
            pd.concat([bi[["case_id"]], pd.Series(hb, name="hyp"), bs], axis=1).to_csv(os.path.join(a.out, f"gen_bi_{cfg}_{mode}_seed{seed}.csv"), index=False)
            r = {"seed": seed, "config": cfg, "labels": mode, **m, **{f"BI_{k}_%": 100 * bs[k].mean() for k in bs},
                 "minutes": (time.time() - t0) / 60}
            results.append(r); print(r, flush=True)
            pd.DataFrame(results).to_csv(os.path.join(a.out, "generation_results.csv"), index=False)
        del model, tok; gc.collect(); torch.cuda.empty_cache()
