"""Figure 3: (a) AraBERT temporal-context predictions as a flow from gold to predicted class; (b) per-class F1 vs. training frequency."""
import sys, os, glob, json; sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from figstyle import plt, BLACK, DRED, DBLUE, DGREEN, GREY
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path
import numpy as np, pandas as pd
from common import load
ROOT = os.path.join(os.path.dirname(__file__), ".."); OUT = sys.argv[1]; B = dict(family="cmb10")
df = load(os.path.join(ROOT, "data", "aafaq", "AAFAQ_Dataset.csv")).set_index("QuestionID")
P = [pd.read_csv(f).set_index("QuestionID") for f in sorted(glob.glob(os.path.join(ROOT, "outputs/classification/pred_test_AraBERT_seed*.csv")))]
EN = {"حاضر": "Present", "غير متعلق بالوقت": "Not time-related", "ماضي": "Past", "مستقبل": "Future", "وقت محدد": "Specific time"}
g = pd.concat([df.loc[p.index, "TemporalContext"] for p in P]).map(EN).values
pr = pd.concat([p["TemporalContext"].astype(str) for p in P]).map(EN).values
M = pd.crosstab(g, pr)  # pooled counts over the three seeds (3 x 514 predictions)
order = ["Not time-related", "Present", "Past", "Future", "Specific time"]
M = M.reindex(index=order, columns=order, fill_value=0)
COL = {"Not time-related": GREY, "Present": DBLUE, "Past": DGREEN, "Future": DRED, "Specific time": "#5B2C6F"}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.32))
# ---- (a) flow diagram
a1.set_xlim(-0.55, 1.55); a1.axis("off"); gap = 54; W = 0.08
def stack(sizes):
    y, pos = 0, {}
    for k in order[::-1]:
        pos[k] = (y, y + sizes[k]); y += sizes[k] + gap
    return pos, y - gap
L, HL = stack(M.sum(1)); R, HR = stack(M.sum(0)); Ht = max(HL, HR); a1.set_ylim(-24, Ht + 66)
lcur = {k: L[k][1] for k in order}; rcur = {k: R[k][1] for k in order}
for s in order:
    for t in order:
        v = M.loc[s, t]
        if v <= 0: continue
        y0a, y0b = lcur[s] - v, lcur[s]; lcur[s] -= v
        y1a, y1b = rcur[t] - v, rcur[t]; rcur[t] -= v
        x0, x1 = W, 1 - W; xm = 0.5
        verts = [(x0, y0b), (xm, y0b), (xm, y1b), (x1, y1b), (x1, y1a), (xm, y1a), (xm, y0a), (x0, y0a), (x0, y0b)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
        a1.add_patch(PathPatch(Path(verts, codes), fc=COL[s], ec="none", alpha=0.55 if s == t else 0.28, zorder=1))
for k in order:
    a1.add_patch(Rectangle((0, L[k][0]), W, L[k][1] - L[k][0], fc=COL[k], ec="none", zorder=2))
    a1.add_patch(Rectangle((1 - W, R[k][0]), W, R[k][1] - R[k][0], fc=COL[k], ec="none", zorder=2))
    nud = {"Future": 18, "Specific time": -18}.get(k, 0)
    a1.text(-0.03, (L[k][0] + L[k][1]) / 2 + nud, f"{k} ({M.loc[k].sum():.0f})", ha="right", va="center", fontsize=6.4)
    a1.text(1.03, (R[k][0] + R[k][1]) / 2 + nud, f"{k} ({M[k].sum():.0f})", ha="left", va="center", fontsize=6.4)
a1.text(W / 2, Ht + 30, "Gold", ha="center", fontsize=7, **B); a1.text(1 - W / 2, Ht + 30, "Predicted", ha="center", fontsize=7, **B)
a1.set_title("(a) Temporal context: gold to predicted", loc="left", fontsize=8, **B)

# ---- (b) per-class F1 vs training frequency
PC = pd.read_csv(os.path.join(ROOT, "outputs/final_tables/T_cls_perclass.csv")); PC = PC[PC.train_n > 0]
grp = {"QuestionParticle": "Surface form", "QuestionParticleType": "Surface form", "QuestionType": "Surface form", "List": "Surface form",
       "AnswerType": "Answer and intent", "Intent": "Answer and intent", "CognitiveLevel": "Answer and intent", "Subjectivity": "Answer and intent",
       "TemporalContext": "Temporal and purpose", "PurposeContext": "Temporal and purpose"}
GC = {"Surface form": (GREY, "o"), "Answer and intent": (DBLUE, "s"), "Temporal and purpose": (DRED, "D")}
for gname, (c, mk) in GC.items():
    d = PC[PC["head"].map(grp) == gname]
    a2.scatter(d.train_n, d.f1, s=14 + d.test_n.clip(upper=200) * 0.25, c=c, marker=mk, alpha=0.8, edgecolors="white", lw=0.4, label=gname, zorder=3)
ann = [("TemporalContext", "وقت محدد", "Temporal: specific time"), ("PurposeContext", "اتخاذ القرارات", "Purpose: decision making"),
       ("AnswerType", "كمية", "Answer type: quantity"), ("TemporalContext", "مستقبل", "Temporal: future")]
for h, l, t in ann:
    r = PC[(PC["head"] == h) & (PC.label == l)].iloc[0]
    a2.annotate(t, (r.train_n, r.f1), xytext=(8, -2), textcoords="offset points", fontsize=6, color=BLACK,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.5))
a2.set_xscale("log"); a2.set_ylim(-0.05, 1.05); a2.set_xlabel("Training examples per class (log scale)"); a2.set_ylabel("AraBERT F1 (pooled over three seeds)")
a2.grid(color="#e3e3e3", lw=0.5); a2.set_axisbelow(True)
lg = a2.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, handletextpad=0.2, columnspacing=0.8)
for h in lg.legend_handles: h.set_sizes([22])
a2.set_title("(b) Per-class F1 vs. class frequency", loc="left", fontsize=8, **B)
for f in ("pdf", "png"): fig.savefig(os.path.join(OUT, f"Fig3_classification_errors.{f}"))
print(M.round(1))
