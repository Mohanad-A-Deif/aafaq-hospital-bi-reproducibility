"""Shared data handling for the AAFAQ classification experiments (split, normalisation, metrics)."""
from __future__ import annotations
import re, json, os
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score, accuracy_score

HEADS = ["QuestionParticle", "QuestionParticleType", "QuestionType", "List", "AnswerType", "Intent",
         "CognitiveLevel", "Subjectivity", "TemporalContext", "PurposeContext"]
SPLIT_SEED = 2026

_DIAC = re.compile(r"[ؗ-ًؚ-ْٰ]")
def normalize(t: str) -> str:
    t = _DIAC.sub("", str(t)).replace("ـ", "")
    t = re.sub("[إأآا]", "ا", t)
    t = t.replace("ى", "ي")
    return re.sub(r"\s+", " ", t).strip()

def load(path):
    df = pd.read_csv(path)
    df["text"] = df.QuestionText.map(normalize)
    for h in HEADS:
        df[h] = df[h].astype(str)
    return df

def make_split(df, out_json=None):
    """80/10/10 split grouped by normalised question text, so duplicate texts never cross splits."""
    g = df.text.values
    s1 = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SPLIT_SEED)
    tr, rest = next(s1.split(df, groups=g))
    s2 = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=SPLIT_SEED)
    va, te = next(s2.split(df.iloc[rest], groups=g[rest]))
    split = {"train": df.QuestionID.iloc[tr].tolist(), "val": df.QuestionID.iloc[rest[va]].tolist(),
             "test": df.QuestionID.iloc[rest[te]].tolist()}
    if out_json:
        json.dump(split, open(out_json, "w"))
    return split

def evaluate(y_true: dict, y_pred: dict) -> pd.DataFrame:
    rows = []
    for h in HEADS:
        rows.append({"head": h, "accuracy": accuracy_score(y_true[h], y_pred[h]),
                     "macro_f1": f1_score(y_true[h], y_pred[h], average="macro", zero_division=0),
                     "weighted_f1": f1_score(y_true[h], y_pred[h], average="weighted", zero_division=0)})
    r = pd.DataFrame(rows)
    return r

def summary(per_head: pd.DataFrame) -> dict:
    return {"mean_macro_f1": per_head.macro_f1.mean(), "mean_accuracy": per_head.accuracy.mean(),
            "mean_weighted_f1": per_head.weighted_f1.mean()}
