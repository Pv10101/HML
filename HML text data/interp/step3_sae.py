from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from common import (CACHE_LAYERS, OUT, SAE_ID, JumpReLUSAE, Meter, build_prompt, load_model,
                    prompt_style, residual_hooks)

LI = CACHE_LAYERS.index(12)


def paired(df, v, mask):
    d = df[mask].assign(v=v[mask])
    p = d.pivot(index="pair_id", columns="condition", values="v")
    return p["shift"] - p["noshift"]


def main():
    df = pd.read_csv(OUT / "stimuli.csv")
    st = prompt_style()
    X = torch.from_numpy(np.load(OUT / f"acts_subject_{st}.npy")[:, LI, :])
    tr, dv = (df.split == "train").values, (df.split == "dev").values
    with Meter("SAE encode + shortlist + select"):
        sae = JumpReLUSAE()
        F = sae.encode(X)
        R = sae.decode(F)
        nontest = torch.from_numpy(~(df.split == "test").values)
        Xn, Rn = X[nontest], R[nontest]
        fvu = float(((Xn - Rn) ** 2).sum() / ((Xn - Xn.mean(0)) ** 2).sum())
        rel = float((((Xn - Rn) ** 2).sum(1) / (Xn ** 2).sum(1)).median())
        l0 = float((F[nontest] > 0).float().sum(1).mean())
        print(f"SAE {SAE_ID}: relMSE={rel:.3f}  FVU-across-items={fvu:.3f}  mean L0={l0:.1f} "
              f"(config L0={sae.cfg['l0']})")
        y = torch.from_numpy(df.label.values)
        trm = torch.from_numpy(tr)
        dvec = X[trm & (y == 1)].mean(0) - X[trm & (y == 0)].mean(0)
        dvec = dvec / dvec.norm()
        for nm, M in (("x", X), ("x_hat (SAE recon)", R), ("error x - x_hat", X - R)):
            pd_ = paired(df, (M @ dvec).numpy(), dv)
            print(f"  dev pairs on mean-diff direction using {nm:18s}: {int((pd_ > 0).sum())}/12 "
                  f"median paired diff {pd_.median():8.2f}")
        ptr = paired(df, (X @ dvec).numpy(), tr)
        ptr_r = paired(df, (R @ dvec).numpy(), tr)
        print(f"  train: share of paired shift signal (on that direction) kept by x_hat: "
              f"{(ptr_r.values @ ptr.values) / (ptr.values @ ptr.values):.2f}")

        Fn = F.numpy()
        D = np.stack([paired(df, Fn[:, j], tr).values for j in range(Fn.shape[1])], 1)
        pos, neg = (D > 0).sum(0), (D < 0).sum(0)
        consistency = np.abs(pos - neg)
        effect = np.abs(D.mean(0)) / (D.std(0) + 1e-6)
        order = np.lexsort((-effect, -consistency))
        short = [int(j) for j in order[:3]]
        rows = []
        for j in short:
            sign = 1 if pos[j] >= neg[j] else -1
            dd = paired(df, Fn[:, j] * sign, dv)
            rows.append(dict(feature=j, sign=sign, train_consistent=f"{max(pos[j], neg[j])}/24",
                             train_ties=int(24 - pos[j] - neg[j]),
                             train_mean_diff=float(D[:, j].mean()),
                             dev=f"{int((dd > 0).sum())}/12", dev_hits=int((dd > 0).sum()),
                             dev_ties=int((dd == 0).sum()), dev_median_diff=float(dd.median()),
                             frac_active_trdev=float((Fn[~(df.split == "test").values, j] > 0).mean())))
        sl = pd.DataFrame(rows)
        print(sl.to_string(index=False))
        best = sl.sort_values(["dev_hits", "dev_median_diff"], ascending=False).iloc[0]
        feat, sign = int(best.feature), int(best.sign)

    act_rate = (Fn[tr] > 0).mean(0)
    cand = np.where((act_rate > 0.3) & (consistency <= 4) & (np.arange(Fn.shape[1]) != feat))[0]
    ctrl = int(cand[np.argmin(np.abs(act_rate[cand] - act_rate[feat]))]) if len(cand) else None

    sl.to_csv(OUT / "sae_shortlist.csv", index=False)
    path = OUT / "frozen_choices.json"
    d = json.loads(path.read_text())
    d.update({"sae_id": SAE_ID, "sae_feature": feat, "sae_sign": sign, "sae_shortlist": short,
              "control_feature": ctrl, "sae_relmse_trdev": round(rel, 4)})
    path.write_text(json.dumps(d, indent=2))
    print(f"\nfrozen SAE feature {feat} (sign {sign}); control feature {ctrl}")

    inspect(df, sae, feat, short)


def inspect(df, sae, feat, short):
    model, tok = load_model()
    recs = []
    for _, r in df[df.split != "test"].iterrows():
        text, ids, offs = build_prompt(tok, r.prior, r.target, "A_change")
        cap = {}
        with residual_hooks(model, cap, layers=(12,)):
            model(input_ids=ids)
        f = sae.encode(cap[12])[:, short].numpy()
        story_start = text.rindex(r.prior)
        story_end = story_start + len(r.prior) + 1 + len(r.target)
        for i, (s, e) in enumerate(offs):
            if s >= story_start and e <= story_end:
                piece = text[s:e]
                kind = ("target_subject" if piece.strip() == r.target_subject and s >= story_start + len(r.prior)
                        else "name_T" if piece.strip() == r.target_subject
                        else "name_O" if piece.strip() == r.other else "other")
                recs.append(dict(pair_id=r.pair_id, condition=r.condition, tok=piece, kind=kind,
                                 **{f"f{j}": float(f[i, k]) for k, j in enumerate(short)}))
    t = pd.DataFrame(recs)
    t.to_csv(OUT / "sae_token_acts_trdev.csv", index=False)
    fc = f"f{feat}"
    print(f"\nFeature {feat}: mean activation by token kind x condition (train+dev stories)")
    print(t.groupby(["kind", "condition"])[fc].agg(["mean", lambda s: (s > 0).mean()])
          .rename(columns={"<lambda_0>": "frac_active"}).round(3).to_string())
    print(f"\nTop-15 activating tokens for feature {feat}:")
    print(t.nlargest(15, fc)[["pair_id", "condition", "tok", "kind", fc]].to_string(index=False))


if __name__ == "__main__":
    main()
