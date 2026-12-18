"""Stage `recency` (per model x prompt): recency / pre-target shortcut challenge (train+dev constructions).

Original stimuli always make the target subject the most recently mentioned name. Here, for every
original item (construction, i, order) and both possessive owners (prior subject S, or the other
name N), the prior clause is held fixed and the target clause's subject is either S (no shift) or
N (shift). Within a pair only the target subject differs, so the pre-target prefix is identical
(pre-target scores must tie). Crossed: order (canon/flip) x last-mentioned name (= S or = N) x label.
In half the pairs the shift target IS the last-mentioned name, in half it is NOT.

Scores, with NO refitting (frozen objects from the original training manipulation):
  * frozen Study-B readout (probes/<m>_<p>/readout.npz) at its block, clause end
  * per-block mean-difference directions fitted on original train acts (subject and clause end)
  * the primary Yes/No questions (diff, same): signed gap
Report by `shift_target_is_last`.

Output: results/<run>/recency/<model>_<prompt>/{stimuli.csv, scores.csv, summary.json}

  python -I sx_recency.py --model granite2b --prompt zeroshot
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import shiftlib as S  # noqa: E402
from build_stimuli import C as CONS  # noqa: E402
from sx_extract import SITES  # noqa: E402
from sx_probes import FrozenReadout, pair_stats, within_pair_dir  # noqa: E402


def build(orig: pd.DataFrame) -> pd.DataFrame:
    rows = []
    shift = orig[orig.condition == "shift"]
    for r in shift.itertuples():
        c = CONS[r.construction]
        i = int(re.search(r"_i(\d+)_", r.pair_id).group(1))
        Sname, Nname = r.prior_subject, r.target_name     # in the original shift story S=other, N=T
        tgt_pred = c["p"][i]
        for poss_owner, last_is in ((Nname, "N"), (Sname, "S")):
            prior = c[r.order].format(S=Sname, N=Nname, T=poss_owner, x=c["x"][i])
            pid = f"RC_{r.construction}_i{i}_{r.order}_last{last_is}"
            for cond, subj in (("shift", Nname), ("no_shift", Sname)):
                target = c["target"].format(T=subj, p=tgt_pred)
                rows.append(dict(pair_id=pid, construction=r.construction, split=r.split, order=r.order, condition=cond,
                                 label=int(cond == "shift"), setup="", prior=prior, target=target, target_name=subj,
                                 other=Nname if subj == Sname else Sname, prior_subject=Sname, distractor="",
                                 target_surface=subj, last_mentioned=poss_owner,
                                 target_is_last=int(subj == poss_owner),
                                 shift_target_is_last=int(Nname == poss_owner), family="recency_challenge",
                                 t_first=int(r.prior.find(Nname) < r.prior.find(Sname))))
    df = pd.DataFrame(rows)
    df["story_id"] = df.pair_id + "|" + df.condition
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--prompt", required=True, choices=S.PROMPTS)
    a = ap.parse_args()
    out = S.RUN / "recency" / f"{a.model}_{a.prompt}"
    out.mkdir(parents=True, exist_ok=True)
    orig = S.load_trainside()
    ch = build(orig)
    S.write_csv(out / "stimuli.csv", ch)
    tok = S.load_tok(a.model)
    model = S.load_model(a.model)
    L = S.n_blocks(model)
    audit = json.loads((S.RUN / "audit" / a.model / "audit.json").read_text())
    yes, no = audit["yes_id"], audit["no_id"]
    P, D, ids_all = S.positions(tok, ch, a.prompt, "diff")
    # activations at pre_target, subject, target_end for all blocks
    want = ["pos_pre_target", "pos_subject", "pos_target_end"]
    A = np.zeros((len(ch), len(want), L + 1, model.config.hidden_size), np.float32)
    for i in range(len(ch)):
        end = int(P.at[i, "pos_target_end"])
        st = S.forward_states(model, torch.tensor([ids_all[i][: end + 1]], device="cuda"))["states"][:, 0]
        A[i] = st[:, [int(P.at[i, w]) for w in want]].permute(1, 0, 2).float().cpu().numpy()
    # behavior: primary questions
    beh = []
    for q in S.PRIMARY_Q:
        for i, r in ch.iterrows():
            ids = torch.tensor([S.encode(tok, S.render(tok, r.to_dict(), q, a.prompt))], device="cuda")
            lg = S.forward_states(model, ids, need_logits=True)["logits"][0]
            rr, _, _, mass = S.yn_scores(lg, yes, no)
            beh.append(dict(story_id=r.story_id, question=q, s=float(S.polarity(q) * rr), mass=float(mass)))
    B = pd.DataFrame(beh)
    # frozen original-train objects
    src = S.RUN / "acts" / f"{a.model}_{a.prompt}"
    meta = json.loads((src / "meta.json").read_text())
    OA = np.load(src / "acts.npy", mmap_mode="r")
    oidx = pd.read_csv(src / "index.csv", keep_default_na=False)
    oidx["row"] = np.arange(len(oidx))
    otr = oidx[oidx.split == "train"]
    ch["row"] = np.arange(len(ch))
    res = dict(model=a.model, prompt=a.prompt, n_pairs=int(ch.pair_id.nunique()), alignment_ok=int(D.aligned.sum()))
    curves = []
    for w_i, w in enumerate(want):
        o_i = meta["sites"].index(w)
        for k in range(L + 1):
            Xo = np.asarray(OA[:, o_i, k], np.float64)
            u, _ = within_pair_dir(Xo, otr)
            mu = Xo[otr.row].mean(0)
            sc = (A[:, w_i, k] - mu) @ u
            for sub, g in [("all", ch)] + [(f"shift_target_is_last={v}", g) for v, g in ch.groupby("shift_target_is_last")]:
                for split, gs in g.groupby("split"):
                    st = pair_stats(gs, sc[gs.row])
                    curves.append(dict(site=w, block=k, subset=sub, split=split, pair_acc=st["pair_acc"], ties=st["ties"],
                                       mean_gap=st["mean_gap"]))
    S.write_csv(out / "curves.csv", pd.DataFrame(curves))
    rp = S.RUN / "probes" / f"{a.model}_{a.prompt}" / "readout.npz"
    sc_rows = []
    if rp.exists():
        ro = FrozenReadout.load(rp)
        z = ro.decision(A[:, want.index("pos_target_end"), ro.block].astype(np.float64))
        ch["readout"] = z
        res["frozen_readout"] = {f"{sub}|{split}": pair_stats(gs, z[gs.row])
                                 for sub, g in [("all", ch)] + [(f"shift_target_is_last={v}", g) for v, g in ch.groupby("shift_target_is_last")]
                                 for split, gs in g.groupby("split")}
    for q, gq in B.groupby("question"):
        m = ch.merge(gq, on="story_id")
        m["row"] = np.arange(len(m))
        res[f"behavior_{q}"] = {f"{sub}|{split}": pair_stats(gs, m.s.to_numpy()[gs.row])
                                for sub, g in [("all", m)] + [(f"shift_target_is_last={v}", g) for v, g in m.groupby("shift_target_is_last")]
                                for split, gs in g.groupby("split")}
    S.write_csv(out / "scores.csv", ch.drop(columns=["row"]).merge(B.pivot(index="story_id", columns="question", values="s")
                                                                  .add_prefix("s_").reset_index(), on="story_id"))
    res["env"] = S.env_info()
    S.write_json(out / "summary.json", res)
    for k in ("frozen_readout", "behavior_diff", "behavior_same"):
        if k in res:
            print(k, {kk: (v["pair_correct"], v["pairs"], round(v["mean_gap"], 2)) for kk, v in res[k].items()})


if __name__ == "__main__":
    main()
