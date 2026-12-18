"""CPU: exploratory answer-bias calibration of completed screens (original routes unchanged).

Per model x prompt (screen rows.csv; primary wordings):
  raw_diff      r_diff > 0             raw_same   -r_same > 0
  combined      (r_diff - r_same)/2 > 0
  biascorr_*    same scores, threshold = midpoint of TRAIN class means
  logistic      LogisticRegression on [r_diff, r_same], fit on TRAIN (class-balanced)
Evaluated on dev (story-level balanced accuracy, recalls, AUROC; pair accuracy) and, when available,
on the recency-challenge dev items (scores.csv from sx_recency; same frozen train-fitted parameters).
Output: results/<run>/calibration/{calibration.csv, summary.json}, figures/calibration_balacc.png

  python -I sx_calib.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import shiftlib as S  # noqa: E402


def wide(rows):
    w = rows[rows.question.isin(["diff", "same"])].pivot_table(
        index=["story_id", "pair_id", "construction", "split", "condition", "label"], columns="question", values="r").reset_index()
    return w.rename(columns={"diff": "r_diff", "same": "r_same"})


def metrics(y, score, thr, pairs=None):
    pred = score > thr
    rec1, rec0 = float(pred[y == 1].mean()), float((~pred)[y == 0].mean())
    out = dict(bal_acc=(rec1 + rec0) / 2, recall_shift=rec1, recall_no_shift=rec0,
               auroc=float(roc_auc_score(y, score)) if len(set(y)) == 2 else np.nan, pred_shift_rate=float(pred.mean()))
    if pairs is not None:
        d = pd.DataFrame(dict(p=pairs, y=y, s=score)).pivot_table(index="p", columns="y", values="s")
        out["pair_acc"] = float((d[1] - d[0] > 1e-6).mean())
    return out


def calibrators(tr):
    y = tr.label.to_numpy()
    sc = {"raw_diff": lambda w: w.r_diff.to_numpy(), "raw_same": lambda w: -w.r_same.to_numpy(),
          "combined": lambda w: (w.r_diff.to_numpy() - w.r_same.to_numpy()) / 2}
    out = {}
    for name, f in sc.items():
        out[name] = (f, 0.0)
        s = f(tr)
        out["biascorr_" + name.split("_", 1)[-1] if name != "combined" else "biascorr_combined"] = (
            f, float((s[y == 1].mean() + s[y == 0].mean()) / 2))
    lr = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000).fit(tr[["r_diff", "r_same"]].to_numpy(), y)
    out["logistic"] = (lambda w, lr=lr: lr.decision_function(w[["r_diff", "r_same"]].to_numpy()), 0.0)
    return out, dict(logistic_coef=lr.coef_[0].tolist(), logistic_intercept=float(lr.intercept_[0]))


def main():
    out = S.RUN / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    recs, summ = [], {}
    for d in sorted((S.RUN / "screen").glob("*_*")):
        if not (d / "rows.csv").exists() or d.name.endswith("_smoke"):
            continue
        w = wide(pd.read_csv(d / "rows.csv"))
        tr, dv = w[w.split == "train"], w[w.split == "dev"]
        cal, params = calibrators(tr)
        summ[d.name] = params
        evals = [("dev", dv)]
        rp = S.RUN / "recency" / d.name / "scores.csv"
        if rp.exists():
            rc = pd.read_csv(rp)
            rc = rc[rc.split == "dev"].assign(r_diff=lambda x: x.s_diff, r_same=lambda x: -x.s_same)
            evals.append(("recency_dev", rc))
            for v, g in rc.groupby("shift_target_is_last"):
                evals.append((f"recency_dev_shift_target_is_last={v}", g))
        for name, (f, thr) in cal.items():
            for ev, g in evals:
                recs.append(dict(condition=d.name, method=name, eval_set=ev, threshold=thr,
                                 **metrics(g.label.to_numpy(), f(g), thr, g.pair_id.to_numpy())))
    C = pd.DataFrame(recs)
    S.write_csv(out / "calibration.csv", C)
    S.write_json(out / "summary.json", summ)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        dv = C[C.eval_set == "dev"].pivot(index="condition", columns="method", values="bal_acc")
        ax = dv.plot.bar(figsize=(10, 4), width=.85)
        ax.axhline(.75, ls="--", c="k", lw=.8)
        ax.set_ylabel("dev balanced accuracy")
        ax.set_title("Answer-bias calibration (exploratory; fit on train)")
        ax.legend(fontsize=7, ncol=4)
        plt.tight_layout()
        (S.RUN / "figures").mkdir(exist_ok=True)
        plt.savefig(S.RUN / "figures" / "calibration_balacc.png", dpi=130)
    except Exception as e:  # pragma: no cover
        print("figure failed:", e)
    print(C[C.eval_set == "dev"].pivot(index="condition", columns="method", values="bal_acc").round(2).to_string())


if __name__ == "__main__":
    main()
