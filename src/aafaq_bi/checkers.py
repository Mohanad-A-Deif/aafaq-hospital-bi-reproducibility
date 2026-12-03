"""Deterministic, rule-based checkers for answers to the synthetic Hospital BI questions.

Every indicator is computed from the answer text and the case metadata only. The rules are
applied identically to every model configuration:

value_ok(a)    : the recorded synthetic value appears in the answer (as written, e.g. 70.0,
                 or in compact form, e.g. 70).
time_ok(a)     : the requested time scope string appears in the answer AND the answer does
                 not introduce a different, unrequested time scope ("العام الماضي").
form_ok(a)     : depends on the expected answer form of the question
    numeric_value_with_unit / quantity_with_unit -> value_ok and the unit appear;
    yes_no_with_brief_rationale -> value_ok and either the risk label or an explicit
                                   yes/no token (نعم / لا);
    short_explanatory_sentence  -> value_ok and the metric and department are named;
    reasoned_explanation        -> value_ok and an explanatory connective
                                   (يشير|بناءً على|لأن|بسبب|نتيجة).
purpose_ok(a)  : reporting       -> value_ok and the risk label is stated;
                 decision_support -> value_ok and an action/recommendation marker
                                   (يوصى|ضرورة|ينبغي|يجب|مراجعة).
combined(a)    : form_ok and time_ok and purpose_ok.
"""
from __future__ import annotations
import re
import pandas as pd

OTHER_TIME = ["العام الماضي"]
EXPLAIN = re.compile(r"(يشير|بناءً على|لأن|بسبب|نتيجة)")
ACTION = re.compile(r"(يوصى|ضرورة|ينبغي|يجب|مراجعة)")


def _value_strings(v) -> set[str]:
    v = float(v)
    return {f"{v}", f"{v:g}", f"{v:.1f}"}


def value_ok(ans: str, row) -> bool:
    toks = set(re.findall(r"\d+(?:\.\d+)?", ans))
    return bool(toks & _value_strings(row["synthetic_value"]))


def time_ok(ans: str, row) -> bool:
    scope = str(row["expected_time_scope"])
    if scope not in ans:
        return False
    return not any(t in ans and t not in scope for t in OTHER_TIME)


def form_ok(ans: str, row) -> bool:
    f = row["expected_answer_form"]
    if not value_ok(ans, row):
        return False
    if f in ("numeric_value_with_unit", "quantity_with_unit"):
        return str(row["unit"]) in ans
    if f == "yes_no_with_brief_rationale":
        return str(row["risk_status"]) in ans or bool(re.search(r"(^|\s)(نعم|لا)[،,\s]", ans))
    if f == "short_explanatory_sentence":
        return str(row["operational_metric_ar"]) in ans and str(row["department_ar"]) in ans
    if f == "reasoned_explanation":
        return bool(EXPLAIN.search(ans))
    raise ValueError(f"unknown answer form: {f}")


def purpose_ok(ans: str, row) -> bool:
    if not value_ok(ans, row):
        return False
    if row["bi_purpose_target"] == "reporting":
        return str(row["risk_status"]) in ans
    if row["bi_purpose_target"] == "decision_support":
        return bool(ACTION.search(ans))
    raise ValueError(f"unknown purpose: {row['bi_purpose_target']}")


CRITERIA = {"form": form_ok, "time": time_ok, "purpose": purpose_ok, "value": value_ok}


def score_answer(ans, row) -> dict:
    """Score one answer against one case row; returns 0/1 indicators."""
    ans = "" if ans is None else str(ans)
    out = {name: int(fn(ans, row)) for name, fn in CRITERIA.items()}
    out["combined"] = out["form"] * out["time"] * out["purpose"]
    return out


def score_column(df: pd.DataFrame, answers) -> pd.DataFrame:
    """Score a sequence of answers aligned with the rows of df."""
    rows = [score_answer(a, r) for a, (_, r) in zip(answers, df.iterrows())]
    out = pd.DataFrame(rows, index=df.index)
    out.insert(0, "case_id", df["case_id"].values)
    return out
