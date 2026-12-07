
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from common import (CACHE_LAYERS, OUT, WORDINGS, Meter, build_prompt, load_model, prompt_style,
                    residual_hooks, subject_token_index, yes_no_gap, yes_no_ids)
from step4_crosscoder import CrossCoder

N_SHARD = 16384


def main():
    df = pd.read_csv(OUT / "stimuli.csv")
    fz = json.loads((OUT / "frozen_choices.json").read_text())
    j, sign = fz["crosscoder_latent"], fz["crosscoder_sign"]
    sh = j // N_SHARD
    st = prompt_style()
    A = torch.from_numpy(np.load(OUT / f"acts_subject_{st}.npy"))
    Af = torch.from_numpy(np.load(OUT / f"acts_final_A_change_{st}.npy"))
    y = torch.from_numpy(df.label.values).bool()
    tr = torch.from_numpy((df.split == "train").values)
    U = {L: A[tr & y, li].mean(0) - A[tr & ~y, li].mean(0) for li, L in enumerate(CACHE_LAYERS)}
    U = {L: u / u.norm() for L, u in U.items()}
    uf = Af[tr & y, 3].mean(0) - Af[tr & ~y, 3].mean(0)
    uf = uf / uf.norm()

    cc = CrossCoder()
    p = cc.sh[sh]
    enc_L = CACHE_LAYERS[sh]

    def act(x):  # latent activation from its encoder-layer residual
        pre = x.float() @ p["w_enc"][:, j % N_SHARD] + p["b_enc"][j % N_SHARD]
        return pre * (pre > p["threshold"][j % N_SHARD])

    dec = p["w_dec"][j % N_SHARD, sh]  # its decoder vector into its own (encoder) layer
    model, tok = load_model()
    yid, nid = yes_no_ids(tok)

    # (1) token inspection
    recs = []
    for _, r in df.iterrows():
        text, ids, offs = build_prompt(tok, r.prior, r.target, "A_change")
        cap = {}
        with residual_hooks(model, cap, layers=(enc_L,)):
            model(input_ids=ids)
        a = act(cap[enc_L]).numpy()
        s0 = text.rindex(r.prior)
        tgt0 = s0 + len(r.prior)
        for i, (s, e) in enumerate(offs):
            if s >= s0 and e <= tgt0 + 1 + len(r.target):
                piece = text[s:e].strip()
                kind = ("target_subject" if piece == r.target_subject and s >= tgt0
                        else "prior_subject" if piece == r.prior_subject
                        else "prior_nonsubject_name" if piece in (r.target_subject, r.other)
                        else "other")
                recs.append(dict(pair_id=r.pair_id, split=r.split, condition=r.condition,
                                 tok=piece, kind=kind, act=float(a[i])))
    t = pd.DataFrame(recs)
    t.to_csv(OUT / "crosscoder_latent_token_acts.csv", index=False)
    print(f"latent {j} (encoder layer {enc_L}): activation by token kind x condition, all stories")
    print(t.groupby(["kind", "condition"]).act.agg(mean="mean", frac_active=lambda s: (s > 0).mean()).round(2))
    print("\ntop tokens:")
    print(t.nlargest(10, "act")[["pair_id", "condition", "tok", "kind", "act"]].to_string(index=False))

    # (2) intervention at layer enc_L only
    idx = {(r.pair_id, r.condition): i for i, r in df.iterrows()}
    gen = torch.Generator().manual_seed(1)
    out = []

    def run(i, edit):
        r = df.loc[i]
        res = {}
        for w in WORDINGS:
            text, ids, offs = build_prompt(tok, r.prior, r.target, w)
            si = subject_token_index(tok, text, offs, r.prior, r.target, r.target_subject)
            cap = {}
            edits = {enc_L: (lambda h: edit(h, si))} if edit else None
            with residual_hooks(model, cap, layers=(9, 12, 15), edits=edits):
                lg = model(input_ids=ids).logits[0, -1]
            res[w] = yes_no_gap(lg, yid, nid)[0]
            if w == "A_change":
                for L in (9, 12, 15):
                    res[f"L{L}_subj"] = float(cap[L][si] @ U[L])
                res["L15_final"] = float(cap[15][-1] @ uf)
        res["answer"] = (res.pop("A_change") - res.pop("B_same")) / 2
        return res

    def add(h, si, v):
        h = h.clone()
        h[0, si] += v
        return h

    def put(h, si, v):
        h = h.clone()
        h[0, si] = v
        return h

    with Meter("crosscoder latent patching (48 pairs x 2 directions)"):
        for pid in df.pair_id.unique():
            for rc, dc in (("shift", "noshift"), ("noshift", "shift")):
                ri, di = idx[(pid, rc)], idx[(pid, dc)]
                li = CACHE_LAYERS.index(enc_L)
                xr, xd = A[ri, li], A[di, li]
                delta = (act(xd) - act(xr)) * dec
                rv = torch.randn(xr.shape[0], generator=gen)
                rv = rv / rv.norm() * delta.norm()
                base, donor = run(ri, None), run(di, None)
                for name, e in (("latent", lambda h, si: add(h, si, delta)),
                                ("whole5", lambda h, si: put(h, si, xd)),
                                ("rand5", lambda h, si: add(h, si, rv))):
                    res = run(ri, e)
                    for ro in res:
                        gap = donor[ro] - base[ro]
                        out.append(dict(pair_id=pid, split=df.loc[ri].split, recipient=rc, intervention=name,
                                        readout=ro, effect=(1 if dc == "shift" else -1) * (res[ro] - base[ro]),
                                        frac_to_donor=(res[ro] - base[ro]) / gap if abs(gap) > 1e-9 else np.nan,
                                        latent_delta=float(act(xd) - act(xr))))
    o = pd.DataFrame(out)
    o.to_csv(OUT / "crosscoder_latent_patching.csv", index=False)
    summ = (o.groupby(["readout", "intervention"])
            .agg(n=("effect", "size"), frac_pred_dir=("effect", lambda e: (e > 0).mean()),
                 median_frac_to_donor=("frac_to_donor", "median")).round(3))
    print(f"\nLayer-{enc_L} intervention at subject token (all 48 pairs, both directions):")
    print(summ.to_string())
    print(f"\nfraction of pairs where latent delta is 0 (latent silent in both): "
          f"{(o[(o.intervention == 'latent') & (o.readout == 'answer')].latent_delta == 0).mean():.2f}")


if __name__ == "__main__":
    main()
