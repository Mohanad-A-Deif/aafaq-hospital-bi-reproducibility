"""Figure 5: effect of predicted labels relative to no labels (BI in-domain), and answer template by predicted purpose label."""
import sys, os, glob; sys.path.insert(0, os.path.dirname(__file__))
from figstyle import plt, BLACK, DRED, DBLUE, DGREEN, GREY
import numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(__file__), ".."); OUT = sys.argv[1]; B = dict(family="cmb10")
BF = os.path.join(ROOT, "outputs", "bi_finetune"); CL = os.path.join(ROOT, "outputs", "classification")
def tmpl(h):
    h = str(h)
    if "يوصى" in h: return "Recommendation"
    if "يشير المستوى" in h: return "Interpretation"
    if "يساوي" in h and "يصنف" in h: return "Report"
    return "Other"
diffs, comp = [], []
for s in (13, 42, 2026):
    n = pd.read_csv(glob.glob(f"{BF}/*/bi_test_none_question_only_seed{s}.csv")[0]).set_index("case_id")
    p = pd.read_csv(glob.glob(f"{BF}/*/bi_test_full_predicted_seed{s}.csv")[0]).set_index("case_id").loc[n.index]
    for cls in ("reporting", "decision_support"):
        m = n.bi_purpose_target == cls
        for k in ("form", "purpose", "combined"):
            diffs.append({"seed": s, "cls": cls, "crit": k, "d": 100 * (p.loc[m, k].mean() - n.loc[m, k].mean())})
    lab = pd.read_csv(f"{CL}/pred_bi_AraBERT_seed{s}.csv").set_index("case_id").loc[p.index, "PurposeContext"]
    comp.append(pd.DataFrame({"label": lab.values, "tmpl": p.hyp.map(tmpl).values}))
D = pd.DataFrame(diffs).groupby(["cls", "crit"]).d.agg(["mean", "std"])
C = pd.concat(comp, ignore_index=True)
EN = {"جمع المعلومات": "Information gathering", "حل المشكلات": "Problem solving", "التفاعل الاجتماعي": "Social interaction",
      "اتخاذ القرارات": "Decision making", "التعلم": "Learning", "الترفيه": "Entertainment"}
C["label_en"] = C.label.map(lambda x: EN.get(x, x))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.75))
crit = [("form", "Answer form"), ("purpose", "Purpose"), ("combined", "All three")]
ys, labs, cols, vals, sds = [], [], [], [], []
y = 0
for cls, name, c in (("reporting", "Reporting", DBLUE), ("decision_support", "Decision support", DRED)):
    for k, kn in crit:
        ys.append(y); labs.append(kn); cols.append(c); vals.append(D.loc[(cls, k), "mean"]); sds.append(D.loc[(cls, k), "std"]); y -= 1
    y -= 0.7
a1.barh(ys, vals, xerr=sds, color=cols, height=0.7, ecolor=BLACK, error_kw=dict(lw=0.7, capsize=1.6))
a1.axvline(0, color=BLACK, lw=0.8)
for yy, v, sd in zip(ys, vals, sds):
    sd = 0 if np.isnan(sd) else sd
    txt = ("$-$" if v < 0 else "+") + f"{abs(v):.1f}"
    if v < 0: a1.text(v - sd - 2, yy, txt, va="center", ha="right", fontsize=7)
    else: a1.text(v + sd + 2, yy, txt, va="center", ha="left", fontsize=7)
a1.set_yticks(ys); a1.set_yticklabels(labs); a1.set_xlim(-92, 30); a1.set_ylim(ys[-1] - 0.7, ys[0] + 1.6)
a1.set_xlabel("Change in pass rate (percentage points)")
a1.text(-90, ys[0] + 0.85, "Reporting questions", color=DBLUE, fontsize=7.6, **B)
a1.text(-90, ys[3] + 0.85, "Decision-support questions", color=DRED, fontsize=7.6, **B)
a1.set_title("(a) Predicted vs. no labels", loc="left", **B)
a1.spines["left"].set_visible(False); a1.tick_params(axis="y", length=0)
order = C.label_en.value_counts().index.tolist()
T = [t for t in ["Report", "Interpretation", "Recommendation", "Other"] if (C.tmpl == t).any()]; TC = {"Report": DBLUE, "Interpretation": DGREEN, "Recommendation": DRED, "Other": GREY}
tab = pd.crosstab(C.label_en, C.tmpl).reindex(index=order, columns=T, fill_value=0)
pct = tab.div(tab.sum(1), axis=0) * 100
left = np.zeros(len(order)); yy = np.arange(len(order))[::-1]
for t in T:
    a2.barh(yy, pct[t].values, left=left, color=TC[t], height=0.62, label=t, edgecolor="white", lw=0.5)
    for y_, l_, w_ in zip(yy, left, pct[t].values):
        if w_ >= 12: a2.text(l_ + w_ / 2, y_, f"{w_:.0f}%", ha="center", va="center", color="white", fontsize=7.2, **B)
    left += pct[t].values
a2.set_yticks(yy); a2.set_yticklabels([f"{l}  ($n$={tab.loc[l].sum()})" for l in order]); a2.set_xlim(0, 100)
a2.set_xlabel("Generated answers (%)"); a2.tick_params(axis="y", length=0); a2.spines["left"].set_visible(False)
a2.legend(frameon=False, ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.35, -0.24), handlelength=1.2, columnspacing=1.0)
a2.set_title("(b) Answer template by predicted purpose label", loc="left", **B)
for f in ("pdf", "png"): fig.savefig(os.path.join(OUT, f"Fig5_bi_label_effect.{f}"))
print(D.round(1)); print(tab)
