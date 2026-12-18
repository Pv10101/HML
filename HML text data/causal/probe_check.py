"""Readability check (start of Phase 2A): is subject change linearly readable in the model?

Caches the residual after every layer at several pre-question sites for train + dev stories,
fits a mean-difference direction on train, and scores dev pairs (pair accuracy = shift story
projects higher than its partner). Also fits a 'mention order' direction (t_first) as the
alternative-explanation control, and reports the cosine between the two directions.

Run:  <venv python> -I probe_check.py --model unsloth/Llama-3.2-1B-Instruct
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch

from causal_utils import DATA, RESULTS, encode, load, resid

SITES = ["pos_subject", "pos_subject_next", "pos_target_end", "pos_prior_end", "pos_target_name_poss"]


def pair_acc(X, df, d):
    s = X @ d
    w = df.assign(s=s).pivot_table(index="pair_id", columns="condition", values="s")
    return float((w["shift"] > w["noshift"]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Llama-3.2-1B-Instruct")
    args = ap.parse_args()
    model, tok, device, *_ = load(args.model)
    df = pd.read_csv(DATA / "stimuli_trainside.csv", keep_default_na=False)
    acts = {s: [] for s in SITES}
    with torch.inference_mode():
        for i, (_, r) in enumerate(df.iterrows()):
            R = resid(model, encode(tok, r, "diff", device)).float().cpu().numpy()  # [L, seq, d]
            for s in SITES:
                acts[s].append(R[:, int(r[s])])
            if i % 64 == 0:
                print(f"  {i}/{len(df)}", flush=True)
    tr, dv = (df.split == "train").to_numpy(), (df.split == "dev").to_numpy()
    rows = []
    for s in SITES:
        A = np.stack(acts[s])  # [n, L, d]
        for L in range(A.shape[1]):
            X = A[:, L]
            mu = X[tr].mean(0)
            d_shift = X[tr & (df.label == 1)].mean(0) - X[tr & (df.label == 0)].mean(0)
            d_order = X[tr & (df.t_first == 1)].mean(0) - X[tr & (df.t_first == 0)].mean(0)
            cos = float(d_shift @ d_order / (np.linalg.norm(d_shift) * np.linalg.norm(d_order) + 1e-9))
            rows.append(dict(site=s, layer=L,
                             dev_pair_acc_shift_dir=pair_acc(X[dv] - mu, df[dv], d_shift),
                             dev_pair_acc_order_dir=pair_acc(X[dv] - mu, df[dv], d_order),
                             train_pair_acc_shift_dir=pair_acc(X[tr] - mu, df[tr], d_shift),
                             cos_shift_order=cos))
        np.save(RESULTS / f"acts_{args.model.split('/')[-1]}_{s}.npy", A.astype(np.float16))
    res = pd.DataFrame(rows)
    out = RESULTS / f"probe_check_{args.model.split('/')[-1]}.csv"
    res.to_csv(out, index=False)
    print(res.pivot(index="layer", columns="site", values="dev_pair_acc_shift_dir").round(2).to_string())
    print("\nmention-order direction scored on shift pairs (dev):")
    print(res.pivot(index="layer", columns="site", values="dev_pair_acc_order_dir").round(2).to_string())
    print("\ncosine(shift dir, order dir):")
    print(res.pivot(index="layer", columns="site", values="cos_shift_order").round(2).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
