"""Figures 2 and 4 from outputs/final_tables (Computer Modern, dark academic colours)."""
import sys, os, glob; sys.path.insert(0, os.path.dirname(__file__))
from figstyle import plt, BLACK, DRED, DBLUE, DGREEN, GREY
import numpy as np, pandas as pd
T = os.path.join(os.path.dirname(__file__), "..", "outputs", "final_tables"); OUT = sys.argv[1]
B = dict(family="cmb10")
def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png")); plt.close(fig)

# Fig 2: per-head macro-F1, four models
ph = pd.read_csv(os.path.join(T, "T_cls_perhead.csv"))
names = {"QuestionParticle": "Question particle", "QuestionParticleType": "Particle type", "QuestionType": "Question type",
         "List": "List", "AnswerType": "Answer type", "Intent": "Intent", "CognitiveLevel": "Cognitive level",
         "Subjectivity": "Subjectivity", "TemporalContext": "Temporal context", "PurposeContext": "Purpose context"}
order = ph[ph.model == "AraBERT"].sort_values("macroF1_mean")["head"].tolist()
M = [("Majority", GREY, "o"), ("TF-IDF + LR", DGREEN, "s"), ("BiLSTM", DBLUE, "^"), ("AraBERT", DRED, "D")]
fig, ax = plt.subplots(figsize=(5.6, 3.5)); yy = np.arange(len(order))
for k, (m, c, mk) in enumerate(M):
    d = ph[ph.model == m].set_index("head").loc[order]; off = (k - 1.5) * 0.17
    ax.errorbar(d.macroF1_mean, yy + off, xerr=d.macroF1_sd.fillna(0), fmt=mk, ms=3.6, color=c, ecolor=c, elinewidth=0.8, capsize=1.6, label=m)
ax.set_yticks(yy); ax.set_yticklabels([names[h] for h in order]); ax.set_xlim(-0.02, 1.03)
ax.set_xlabel("Macro-F1 on the AAFAQ test split"); ax.grid(axis="x", color="#dddddd", lw=0.5); ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=4, handletextpad=0.3, columnspacing=1.2)
save(fig, "Fig2_perhead_macroF1")

# Fig 4: (a) AraBERT AAFAQ vs BI macro-F1 per dimension; (b) label shift dumbbell
tr = pd.read_csv(os.path.join(T, "T_bi_transfer.csv")).set_index("dim")
dims = ["AnswerType", "Intent", "CognitiveLevel", "TemporalContext", "PurposeContext"]
ls = pd.read_csv(os.path.join(T, "T_bi_labelshift.csv"))
pick = [("AnswerType", "رقم", "Answer type: number"), ("AnswerType", "نعم/لا", "Answer type: yes/no"),
        ("Intent", "تخطيط", "Intent: planning"), ("Intent", "اقتراح", "Intent: suggestion"),
        ("CognitiveLevel", "تقييم", "Cognitive level: evaluation"), ("TemporalContext", "وقت محدد", "Temporal: specific time"),
        ("TemporalContext", "مستقبل", "Temporal: future"), ("PurposeContext", "اتخاذ القرارات", "Purpose: decision making")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=0.62))
x = np.arange(len(dims)); w = 0.36
a1.bar(x - w / 2, tr.loc[dims, "AAFAQ_test_macroF1"], w, color=DBLUE, label="AAFAQ test")
a1.bar(x + w / 2, tr.loc[dims, "macroF1_mean"], w, yerr=tr.loc[dims, "macroF1_std"], color=DRED, ecolor=BLACK,
       error_kw=dict(lw=0.7, capsize=1.6), label="Hospital BI")
a1.set_xticks(x); a1.set_xticklabels(["Answer\ntype", "Intent", "Cogn.\nlevel", "Temp.\ncontext", "Purp.\ncontext"], fontsize=7)
a1.set_ylabel("AraBERT macro-F1"); a1.set_ylim(0, 1); a1.legend(frameon=False, loc="upper right", fontsize=7)
a1.set_title("(a) Label transfer", loc="left", **B)
yy = np.arange(len(pick))[::-1]
for (d, lab, en), yv in zip(pick, yy):
    r = ls[(ls.dim == d) & (ls.label == lab)].iloc[0]
    a2.plot([r.AAFAQ_train_pct if "AAFAQ_train_pct" in r else r["AAFAQ_train_%"], r["BI_%"]], [yv, yv], color=GREY, lw=0.9, zorder=1)
    a2.scatter(r["AAFAQ_train_%"], yv, color=DBLUE, s=16, zorder=2); a2.scatter(r["BI_%"], yv, color=DRED, s=16, marker="D", zorder=2)
a2.set_yticks(yy); a2.set_yticklabels([p[2] for p in pick]); a2.set_xlabel("Share of questions (%)"); a2.set_xlim(-1, 40)
a2.scatter([], [], color=DBLUE, s=16, label="AAFAQ training split"); a2.scatter([], [], color=DRED, marker="D", s=16, label="Hospital BI")
a2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2, fontsize=7, handletextpad=0.2); a2.set_title("(b) Label distribution", loc="left", **B)
save(fig, "Fig4_label_transfer_shift")
