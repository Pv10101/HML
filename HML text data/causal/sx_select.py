"""Stage `select` (CPU): freeze the intervention site per endpoint from whole-state patch maps.

Rule (protocol.yaml `sites.selection`):
  train: rank target-subject blocks (pos_subject) by mean signed P (both donor directions pooled;
         Study B uses out-of-fold readout effects P_oof), ties -> earlier; keep top 3 + anchor B ceil(.25L).
  dev:   choose the candidate with the largest mean P among those with positive mean in BOTH donor
         directions and >= 4/6 constructions positive (Study A: additionally positive under both wordings).
         Otherwise use the anchor and mark localization inconclusive.
Also reports the strongest non-subject site on dev as an exploratory alternative (never selected).

Output: results/<run>/effects/selection_<outcome>_<model>_<prompt>.json

  python -I sx_select.py --model granite2b --prompt zeroshot --outcome readout
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import shiftlib as S  # noqa: E402

TOL = 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--prompt", required=True, choices=S.PROMPTS)
    ap.add_argument("--outcome", required=True, choices=["readout", "behavior"])
    a = ap.parse_args()
    src = S.RUN / "effects" / f"patch_{a.outcome}_{a.model}_{a.prompt}"
    meta = json.loads((src / "meta.json").read_text())
    assert meta["complete"], "patch sweep incomplete: selection is pending"
    R = pd.read_csv(src / "rows.csv")
    L = meta["blocks"]
    anchor = S.depth(L, .25)
    eff = "P_oof" if a.outcome == "readout" else "P"
    sub = R[R.site == "pos_subject"]

    tr = sub[sub.split == "train"]
    rank = (tr.groupby("block")[eff].mean().rename("train_mean").reset_index()
            .sort_values(["train_mean", "block"], ascending=[False, True]))
    if a.outcome == "readout":
        rank = rank[rank.block < meta["readout_block"]]
    top = list(rank.block.head(3))
    cands = top + ([anchor] if anchor not in top else [])

    dv = sub[sub.split == "dev"]
    info = []
    for k in cands:
        d = dv[dv.block == k]
        by_dir = d.groupby("recipient_condition").P.mean()
        by_con = d.groupby("construction").P.mean()
        by_q = d.groupby("question").P.mean()
        ok = bool((by_dir > TOL).all() and (by_con > TOL).sum() >= 4 and
                  (a.outcome == "readout" or (by_q > TOL).all()))
        info.append(dict(block=int(k), is_anchor=k == anchor, train_mean=float(rank.set_index("block").train_mean.get(k, np.nan)),
                         dev_mean=float(d.P.mean()), dev_by_direction=by_dir.to_dict(),
                         dev_constructions_positive=int((by_con > TOL).sum()), dev_by_question=by_q.to_dict(),
                         eligible=ok))
    elig = [c for c in info if c["eligible"]]
    if elig:
        best = max(elig, key=lambda c: (c["dev_mean"], -c["block"]))
        sel = dict(block=best["block"], site="pos_subject", localization="selected")
    else:
        sel = dict(block=anchor, site="pos_subject", localization="inconclusive_anchor")
    other = R[(R.split == "dev") & (R.site != "pos_subject")].groupby(["site", "block"]).P.mean()
    alt = dict(site=other.idxmax()[0], block=int(other.idxmax()[1]), dev_mean=float(other.max())) if len(other) else None
    res = dict(model=a.model, prompt=a.prompt, outcome=a.outcome, effect_used_for_train_rank=eff, anchor=anchor,
               train_rank=rank.head(10).to_dict("records"), candidates=info, selected=sel,
               exploratory_strongest_non_subject_dev=alt, frozen_at=pd.Timestamp.now().isoformat())
    S.write_json(S.RUN / "effects" / f"selection_{a.outcome}_{a.model}_{a.prompt}.json", res)
    print(json.dumps(dict(selected=sel, candidates=[(c["block"], round(c["dev_mean"], 3), c["eligible"]) for c in info],
                          alt=alt), indent=1))


if __name__ == "__main__":
    main()
