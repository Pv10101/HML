from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import torch

from common import (CACHE_LAYERS, OUT, WORDINGS, Meter, build_prompt, load_model,
                    residual_hooks, subject_token_index, yes_no_gap, yes_no_ids)


def run(style: str):
    df = pd.read_csv(OUT / "stimuli.csv")
    model, tok = load_model()
    yid, nid = yes_no_ids(tok)
    n, L, d = len(df), len(CACHE_LAYERS), model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    subj = np.zeros((n, L, d), np.float32)
    subjB = np.zeros((n, L, d), np.float32)
    final = {w:np.zeros((n, L, d), np.float32) for w in WORDINGS}
    recs = []
    with Meter(f"forward+cache [{style}] (96 stories x 2 wordings, 4 layers)"):
        for i, r in df.iterrows():
            rec = dict(pair_id=r.pair_id, condition=r.condition, split=r.split)
            subj_by_w = []
            for w in WORDINGS:
                text, ids, offs = build_prompt(tok, r.prior, r.target, w, style)
                si = subject_token_index(tok, text, offs, r.prior, r.target, r.target_subject)
                cap = {}
                with residual_hooks(model, cap):
                    logits = model(input_ids=ids).logits[0, -1]
                gap, mass = yes_no_gap(logits, yid, nid)
                rec[f"gap_{w}"], rec[f"mass_{w}"] = gap, mass
                rec["subj_idx"], rec["seq_len"] = si, ids.shape[1]
                subj_by_w.append(np.stack([cap[l][si].numpy() for l in CACHE_LAYERS]))
                final[w][i] = np.stack([cap[l][-1].numpy() for l in CACHE_LAYERS])
            if style == "zeroshot":
                assert np.allclose(subj_by_w[0], subj_by_w[1], atol=1e-3), "subject state depends on wording?"
            subj[i] = subj_by_w[0]
            subjB[i] = subj_by_w[1]
            recs.append(rec)
            if i == 7:
                print("first 4 pairs done")
    np.save(OUT / f"acts_subject_{style}.npy", subj)
    np.save(OUT / f"acts_subjectB_{style}.npy", subjB)
    for w in WORDINGS:
        np.save(OUT / f"acts_final_{w}_{style}.npy", final[w])
    beh = pd.DataFrame(recs)
    beh.to_csv(OUT / f"behavior_rows_{style}.csv", index=False)
    return beh


def pair_table(beh: pd.DataFrame) -> pd.DataFrame:
    s = beh[beh.condition == "shift"].set_index("pair_id")
    ns = beh[beh.condition == "noshift"].set_index("pair_id")
    t = pd.DataFrame({"split": s.split})
    t["dA"] = s.gap_A_change - ns.gap_A_change
    t["dB"] = s.gap_B_same - ns.gap_B_same
    t["d_combined"] = (t.dA - t.dB) / 2
    t["construction"] = [p.rsplit("_p", 1)[0] for p in t.index]
    return t


def summarize(t: pd.DataFrame, split: str) -> dict:
    g = t[t.split == split]
    return dict(split=split, n_pairs=len(g),
                A_correct=int((g.dA > 0).sum()), B_correct=int((g.dB < 0).sum()),
                combined_correct=int((g.d_combined > 0).sum()),
                median_combined=float(g.d_combined.median()),
                median_dA=float(g.dA.median()), median_dB=float(g.dB.median()))


if __name__ == "__main__":
    import sys
    style = sys.argv[1] if len(sys.argv) > 1 else "zeroshot"
    print("prompt style:", style)
    beh = run(style)
    t = pair_table(beh)
    t.to_csv(OUT / f"behavior_pairs_{style}.csv")
    rows = [summarize(t, s) for s in ("train", "dev")]
    print(pd.DataFrame(rows).to_string(index=False))
    print("mean P(Yes)+P(No):", beh[[c for c in beh if c.startswith("mass_")]].mean().round(3).to_dict())
    print("mean gap by condition (train+dev):")
    print(beh[beh.split != "test"].groupby("condition")[["gap_A_change", "gap_B_same"]].mean().round(3))
    dev = rows[1]
    ok = dev["combined_correct"] >= 9 and dev["median_combined"] > 0
    print(f"\nDEV GATE (>=9/12 and median>0): {'PASS' if ok else 'FAIL'} "
          f"({dev['combined_correct']}/12, median {dev['median_combined']:.3f})")
