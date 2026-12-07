"""Accuracy, precision, recall and confusion matrix for AOI results."""
from __future__ import annotations

from .dataset import LABELS

PRED_COLS = list(LABELS) + ["both", "no_board"]


def _ratio(num: float, den: float):
    return num / den if den else None


def _pct(x) -> str:
    return "  n/a" if x is None else f"{100 * x:5.1f}%"


def summarize(rows: list[dict]) -> dict:
    """rows: dicts with 'truth' (good/bridge/missing), 'pred' (Verdict.label), 'types' (set), 'result'."""
    n = len(rows)
    out: dict = {"n": n}
    out["class_accuracy"] = _ratio(sum(r["truth"] == r["pred"] for r in rows), n)

    # Pass / fail view (this is what the reject mechanism actually acts on).
    tp = sum(r["truth"] != "good" and r["result"] != "PASS" for r in rows)
    tn = sum(r["truth"] == "good" and r["result"] == "PASS" for r in rows)
    fp = sum(r["truth"] == "good" and r["result"] != "PASS" for r in rows)
    fn = sum(r["truth"] != "good" and r["result"] == "PASS" for r in rows)
    out["binary"] = {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "accuracy": _ratio(tp + tn, n),
        "precision": _ratio(tp, tp + fp),     # of boards rejected, how many were really bad
        "recall": _ratio(tp, tp + fn),        # of bad boards, how many were rejected
        "specificity": _ratio(tn, tn + fp),   # of good boards, how many passed
    }

    # Per defect type.
    out["per_type"] = {}
    for t in ("bridge", "missing"):
        tpt = sum(r["truth"] == t and t in r["types"] for r in rows)
        fpt = sum(r["truth"] != t and t in r["types"] for r in rows)
        fnt = sum(r["truth"] == t and t not in r["types"] for r in rows)
        out["per_type"][t] = {"tp": tpt, "fp": fpt, "fn": fnt,
                              "precision": _ratio(tpt, tpt + fpt), "recall": _ratio(tpt, tpt + fnt)}

    # Confusion matrix: rows = truth, columns = prediction.
    cm = {t: {p: 0 for p in PRED_COLS} for t in LABELS}
    for r in rows:
        cm[r["truth"]][r["pred"]] += 1
    out["confusion"] = cm
    out["no_board"] = sum(r["pred"] == "no_board" for r in rows)
    return out


def format_report(s: dict, title: str = "") -> str:
    b = s["binary"]
    lines = []
    if title:
        lines += [title, "=" * len(title)]
    lines.append(f"Images evaluated          : {s['n']}")
    lines.append(f"3-class accuracy          : {_pct(s['class_accuracy'])}   (good / bridge / missing all correct)")
    lines.append(f"Pass/fail accuracy        : {_pct(b['accuracy'])}   (what the reject mechanism acts on)")
    lines.append(f"  precision (REJECT)      : {_pct(b['precision'])}")
    lines.append(f"  recall    (REJECT)      : {_pct(b['recall'])}")
    lines.append(f"  specificity (PASS)      : {_pct(b['specificity'])}")
    lines.append(f"  TP={b['tp']}  TN={b['tn']}  FP={b['fp']} (good board rejected)  FN={b['fn']} (bad board passed)")
    lines.append("")
    for t, d in s["per_type"].items():
        lines.append(f"{t:<8} precision {_pct(d['precision'])}  recall {_pct(d['recall'])}   "
                     f"(TP={d['tp']} FP={d['fp']} FN={d['fn']})")
    lines.append("")
    lines.append("Confusion matrix (rows = truth, columns = prediction)")
    head = "".join(f"{c:>10}" for c in PRED_COLS)
    lines.append(f"{'':<10}{head}")
    for t in LABELS:
        lines.append(f"{t:<10}" + "".join(f"{s['confusion'][t][c]:>10}" for c in PRED_COLS))
    if s["no_board"]:
        lines.append("")
        lines.append(f"NOTE: {s['no_board']} image(s) could not be aligned (NO_BOARD). They count as REJECT "
                     "(fail-safe) in the pass/fail numbers and as wrong in the 3-class accuracy.")
    return "\n".join(lines)
