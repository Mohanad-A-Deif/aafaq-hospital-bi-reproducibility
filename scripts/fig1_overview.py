"""Figure 1: overview of the study (classification, controlled generation and evaluation settings)."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from figstyle import plt, BLACK, DRED, DBLUE, DGREEN, GREY
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.font_manager import FontProperties
out = sys.argv[1]; B = dict(family="cmb10")
import fontawesomefree  # pip install fontawesomefree (Font Awesome Free, SIL OFL 1.1 font licence)
FA = FontProperties(fname=os.path.join(os.path.dirname(fontawesomefree.__file__), "static", "fontawesomefree", "webfonts", "fa-solid-900.ttf"))
ICON = {"brain": chr(0xf5dc), "q": "", "doc": "", "net": "", "tags": "", "gen": "", "book": "",
        "hosp": "", "hospu": "", "check": "", "users": ""}
LB, LR, LG, LGR = "#E7EDF5", "#F5E8E8", "#E8F0E8", "#EFEFEF"
fig, ax = plt.subplots(figsize=(7.2, 3.45)); ax.set_xlim(0, 120); ax.set_ylim(4, 62); ax.set_aspect("equal"); ax.axis("off")

def badge(x, y, r, icon, c, fc, isize):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=c, lw=1.1, zorder=4))
    ax.text(x, y, ICON[icon], fontproperties=FA, fontsize=isize, color=c, ha="center", va="center", zorder=5)
def curve(p0, p1, c=BLACK, rad=0.0, lw=1.0, ls="-", ms=8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=3))
def chip(x, y, txt, c, fc, w=None, fs=5.9):
    w = w or (len(txt) * 1.05 + 3)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - 1.45), w, 2.9, boxstyle="round,pad=0,rounding_size=1.4", fc=fc, ec=c, lw=0.7, zorder=4))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=BLACK, zorder=5)

# column headers
for x0, x1, t, c in [(1, 22, "Input", GREY), (24, 60, "Multi-task classification", DBLUE), (62, 84, "Generation", DRED), (86, 119, "Evaluation", BLACK)]:
    ax.plot([x0, x1], [57.4, 57.4], color=c, lw=1.1); ax.text((x0 + x1) / 2, 59.4, t, ha="center", color=c, fontsize=7.6, **B)

# inputs
badge(10, 42, 5.0, "q", DBLUE, LB, 15); ax.text(10, 34.6, "Arabic question", ha="center", fontsize=6.4, **B)
badge(10, 17, 5.0, "doc", DRED, LR, 15); ax.text(10, 8.4, "Question +\nevidence text", ha="center", fontsize=6.4, linespacing=1.0, **B)

# classifier
badge(33, 42, 7.2, "brain", DBLUE, LB, 24)
ax.text(33, 31.8, "AraBERT encoder", ha="center", fontsize=6.6, **B); ax.text(33, 28.2, "ten task heads;\nBiLSTM, TF-IDF baselines", ha="center", fontsize=5.6, color=GREY, linespacing=1.0)
curve((15.2, 42), (25.6, 42), c=DBLUE, lw=1.1)

# ten heads -> five conditioning labels as chips
labs = [("Answer type", 51.5), ("Intent", 46.5), ("Cognitive level", 41.5), ("Temporal context", 36.5), ("Purpose context", 31.5)]
for t, y in labs:
    chip(52, y, t, DBLUE, "white", w=15.5)
    curve((40.3, 42 + (y - 41.5) * 0.25), (44.1, y), c=DBLUE, rad=-0.15 if y > 42 else (0.15 if y < 41 else 0), lw=0.7, ms=6)
ax.text(52, 25.6, "5 of 10 dimensions\nused as control labels", ha="center", fontsize=5.6, color=GREY, linespacing=1.0)

# generator
badge(73, 30, 7.2, "gen", DRED, LR, 22)
ax.text(73, 19.8, "AraT5 generator", ha="center", fontsize=6.6, **B); ax.text(73, 16.2, "labels: none,\npredicted or gold", ha="center", fontsize=5.6, color=GREY, linespacing=1.0)
import numpy as np
for t, y in labs:
    ax.plot([59.85, 62.0], [y, y], color=DRED, lw=0.8, zorder=3)
ax.plot([62.0, 62.0], [labs[-1][1], labs[0][1]], color=DRED, lw=0.8, zorder=3)
curve((62.0, 36.5), (66.6, 32.6), c=DRED, rad=0.0, lw=1.1)
curve((15.2, 17), (66.2, 25.6), c=DRED, lw=1.1, rad=0.10)

# evaluation targets
E = [(52.5, "book", DBLUE, LB, "(A) AAFAQ test", "514 questions", "macro-F1, accuracy; BLEU,\nchrF, ROUGE-L, BERTScore"),
     (32.0, "hosp", DGREEN, LG, "(B) Hospital BI, zero-shot", "1,000 synthetic questions", "rule checkers; label transfer"),
     (11.5, "hospu", DRED, LR, "(C) Hospital BI, in-domain", "600 / 200 / 200 split", "rule checkers; BLEU, chrF;\nhuman and expert ratings")]
for y, ic, c, fc, t, s1, s2 in E:
    badge(93, y, 4.6, ic, c, fc, 13)
    ax.text(99, y + 2.6, t, fontsize=6.4, color=c, va="center", **B)
    ax.text(99, y + 0.0, s1, fontsize=5.6, color=GREY, va="center", style="italic")
    ax.text(99, y - 3.0, s2, fontsize=5.6, color=BLACK, va="center", linespacing=1.0)
curve((80.3, 31.5), (88.6, 51.0), c=BLACK, rad=-0.25, lw=1.0)
curve((80.3, 30.0), (88.4, 32.0), c=BLACK, rad=0.0, lw=1.0)
curve((80.3, 28.5), (88.6, 13.0), c=BLACK, rad=0.25, lw=1.0)
# classifier evaluated directly on AAFAQ (dashed)
ax.plot([33, 33, 86.5], [49.3, 55.0, 55.0], color=DBLUE, lw=0.9, ls=(0, (3, 2)), zorder=3)
curve((86.5, 55.0), (89.1, 54.9), c=DBLUE, lw=0.9)
ax.text(60, 55.8, "classification metrics on AAFAQ", ha="center", fontsize=5.4, color=DBLUE, style="italic")
for f in ("pdf", "png"): fig.savefig(os.path.join(out, f"Fig1_overview.{f}"))
