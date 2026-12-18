"""Stage `effects` (CPU): paired effect estimates from an interv_* directory.

Per pair i and endpoint e (readout log-odds, or signed logit for diff/same/team):
  G_i(op)  = s(shift story) - s(no_shift story)                    (s = polarity * r for questions)
  A_i(op)  = G_i(clean) - G_i(op)                                   (drop in discrimination)
  D_i(fam) = A_i(ablate:learned) - mean_j A_i(fam_j)                fam in rotated (PRIMARY), ablate:random,
                                                                    ablate:shuffled
Study A primary: D averaged with equal weight over the diff and same wordings, per pair.
Bootstrap: 10,000 hierarchical replicates (constructions, then pairs within), seed 1731;
plus per-construction estimates and leave-one-construction-out. Train/dev are descriptive only.
Also: steering curves (per wording, +-1 SD contrasts), whole/direction patch P per donor direction,
control-question selectivity (drop in correct-answer margin), answer-mass changes.

  python -I sx_effects.py results/r01_scaleup/effects/interv_readout_granite2b_zeroshot_anchor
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

POL = {"diff": 1, "same": -1, "team": 1}
FAMS = ["rotated", "ablate:random", "ablate:shuffled"]


def batch_adjust(R):
    """Remove batch-shape noise: edited value := clean_ref + (value - clean row of the same batch), where
    clean_ref is the clean row of batch 0 for that story x question. Clean rows of later batches are
    dropped from analysis (kept as a diagnostic of batch-to-batch clean agreement)."""
    key = ["story_id", "question"]
    clean = R[R.op == "clean"]
    diag = clean.groupby(key).agg(**({"r_spread": ("r", lambda x: float(x.max() - x.min()))} if "r" in R else {}),
                                  readout_spread=("readout", lambda x: float(x.max() - x.min())))
    ref = clean[clean.j == 0].set_index(key)
    R = R[(R.op != "clean") | (R.j == 0)].copy()
    idx = pd.MultiIndex.from_frame(R[key])
    for col, cb in (("r", "r_cb"), ("readout", "readout_cb")):
        if col in R and cb in R:
            R[col] = ref[col].reindex(idx).to_numpy() + (R[col].to_numpy() - R[cb].to_numpy())
    R.attrs["clean_spread"] = {c: float(diag[c].max()) for c in diag.columns}
    return R


def hboot(vals: pd.Series, n=10000, seed=None):
    """vals indexed by (construction, pair_id). Mean of construction means (equal weights)."""
    rng = np.random.default_rng(S.SEEDS["resampling"] if seed is None else seed)
    groups = [g.to_numpy() for _, g in vals.groupby(level=0)]
    k = len(groups)
    est = float(np.mean([g.mean() for g in groups]))
    reps = np.empty(n)
    for b in range(n):
        gi = rng.integers(0, k, k)
        reps[b] = np.mean([groups[c][rng.integers(0, len(groups[c]), len(groups[c]))].mean() for c in gi])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    # conditional within-construction interval (constructions fixed)
    reps2 = np.empty(2000)
    for b in range(2000):
        reps2[b] = np.mean([g[rng.integers(0, len(g), len(g))].mean() for g in groups])
    lo2, hi2 = np.percentile(reps2, [2.5, 97.5])
    by = {c: float(g.mean()) for c, g in vals.groupby(level=0)}
    loo = {c: float(np.mean([v for cc, v in by.items() if cc != c])) for c in by}
    return dict(est=est, ci95=[float(lo), float(hi)], ci95_within=[float(lo2), float(hi2)], n_groups=k,
                n_units=int(len(vals)), by_group=by, leave_one_group_out=loo)


def score_col(R, endpoint):
    if endpoint == "readout":
        return R.readout
    return POL[endpoint] * R.r


def gaps(R, endpoint):
    q = "diff" if endpoint == "readout" else endpoint
    d = R[R.question == q].copy()
    d["s"] = score_col(d, endpoint)
    ctrl = d.op.isin(FAMS)
    agg_learned = d[~ctrl].pivot_table(index=["construction", "pair_id", "op", "j"], columns="condition", values="s")
    G = (agg_learned["shift"] - agg_learned["no_shift"]).rename("G").reset_index()
    # controls: pair-level G per draw, then summarised per pair
    c = d[ctrl].pivot_table(index=["construction", "pair_id", "op", "j"], columns="condition", values="s")
    Gc = (c["shift"] - c["no_shift"]).rename("G").reset_index()
    return G, Gc


def analyse(R, endpoint):
    G, Gc = gaps(R, endpoint)
    key = ["construction", "pair_id"]
    clean = G[G.op == "clean"].set_index(key).G
    learned = G[G.op == "ablate:learned"].set_index(key).G
    A_l = clean - learned
    out = dict(endpoint=endpoint, clean_G=hboot(clean), A_learned=hboot(A_l),
               clean_pair_acc=float((clean > 1e-6).mean()))
    for fam in FAMS:
        g = Gc[Gc.op == fam]
        A_c = (clean.reindex(g.set_index(key).index).to_numpy() - g.G.to_numpy())
        g = g.assign(A=A_c)
        A_cm = g.groupby(key).A.mean()
        D = A_l - A_cm
        out[f"A_{fam}_mean_over_draws"] = hboot(A_cm)
        out[f"D_vs_{fam}"] = hboot(D)
        # dispersion over draws (pooled pairs): distribution of draw-level mean A
        dm = g.groupby("j").A.mean()
        out[f"draw_dispersion_{fam}"] = dict(q025=float(dm.quantile(.025)), median=float(dm.median()),
                                             q975=float(dm.quantile(.975)),
                                             learned_rank_frac=float((dm < A_l.mean()).mean()))
    for op in ["ablate:order", "ablate:resid", "leace", "rename_both"]:
        x = G[G.op == op].set_index(key).G
        if len(x):
            out[f"A_{op}"] = hboot(clean - x)
    st = G[G.op == "steer"].groupby("j").G.mean()
    out["steer_curve_meanG"] = {float(k): float(v) for k, v in st.items()}  # ~flat by design (shared push)
    # signed steering response: mean change in s (positive = toward "shift"), per alpha, per label
    q = "diff" if endpoint == "readout" else endpoint
    d = R[R.question == q].copy()
    d["s"] = score_col(d, endpoint)
    base = d[d.op == "clean"].set_index("story_id").s
    e = d[d.op == "steer"].copy()
    e["ds"] = e.s.to_numpy() - base.reindex(e.story_id).to_numpy()
    out["steer_curve_delta_s"] = {f"{k:g}": float(v) for k, v in e.groupby("j").ds.mean().items()}
    out["steer_curve_delta_s_by_label"] = {f"{lab}|{k:g}": float(v) for (lab, k), v in e.groupby(["label", "j"]).ds.mean().items()}
    if "r" in e and endpoint != "readout":
        braw = d[d.op == "clean"].set_index("story_id").r
        out["steer_curve_delta_raw_yes_minus_no"] = {f"{k:g}": float(v) for k, v in
                                                     (e.r - braw.reindex(e.story_id).to_numpy()).groupby(e.j).mean().items()}
    pm = e.groupby("j").ds.mean()
    if {1, -1} <= set(pm.index):
        out["steer_pm1sd_contrast"] = float(pm.loc[1] - pm.loc[-1])
    if "mass" in e:
        out["steer_mass_median"] = {f"{k:g}": float(v) for k, v in e.groupby("j").mass.median().items()}
    return out


def patch_effects(R, endpoint):
    """Donor-swap P for wholepatch/dirpatch, per donor direction (opposite-label donors)."""
    q = "diff" if endpoint == "readout" else endpoint
    d = R[(R.question == q)].copy()
    d["s"] = score_col(d, endpoint)
    base = d[d.op == "clean"].set_index("story_id").s
    res = {}
    for op in ["wholepatch", "dirpatch"]:
        e = d[d.op == op].copy()
        t_don = np.where(e.condition == "shift", -1, 1)  # donor = partner, opposite label
        e["P"] = t_don * (e.s.to_numpy() - base.reindex(e.story_id).to_numpy())
        res[op] = {f"recipient_{c}": hboot(g.set_index(["construction", "pair_id"]).P, n=2000)
                   for c, g in e.groupby("condition")}
    # identity diagnostic: same-label renamed donor, signed and absolute raw change
    e = d[d.op == "rename_both"]
    ch = e.s.to_numpy() - base.reindex(e.story_id).to_numpy()
    res["rename_both_raw_change"] = dict(signed_mean=float(ch.mean()), abs_mean=float(np.abs(ch).mean()))
    return res


def control_selectivity(R):
    """Drop in correct-answer margin on character vs control questions, learned minus rotated."""
    out = {}
    for q in ["diff", "same", "team", "mentioned", "tense", "mentioned_absent", "tense_future"]:
        d = R[R.question == q].copy()
        if d.empty:
            continue
        if q in POL:
            d["m"] = (2 * d.label - 1) * POL[q] * d.r        # correct-answer margin
        else:
            d["m"] = d.r * (1 if S.CONTROL_ANSWER[q] == 1 else -1)   # control margin toward the correct answer
        base = d[d.op == "clean"].set_index("story_id")
        def drop(op):
            e = d[d.op == op]
            v = base.m.reindex(e.story_id).to_numpy() - e.m.to_numpy()
            return e.assign(drop=v).groupby(["construction", "story_id"]).drop.mean()
        dl, dc = drop("ablate:learned"), drop("rotated")
        diff = (dl - dc).groupby(level=0).mean()
        e = d[d.op == "ablate:learned"]
        out[q] = dict(clean_acc=float((base.m > 0).mean()), drop_learned=float(dl.mean()), drop_rotated=float(dc.mean()),
                      learned_minus_rotated=float((dl - dc).mean()), by_construction=diff.to_dict(),
                      mass_clean=float(base.mass.median()), mass_learned=float(e.mass.median()),
                      abs_r_change_learned=float((e.r.to_numpy() - base.r.reindex(e.story_id).to_numpy()).__abs__().mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    a = ap.parse_args()
    d = Path(a.dir)
    R = pd.read_csv(d / "rows.csv.gz")
    R = batch_adjust(R)
    em = json.loads((d / "edits_meta.json").read_text())
    res = dict(meta={k: em[k] for k in ("model", "prompt", "outcome", "block", "site", "label", "splits")})
    res["clean_batch_spread_max"] = R.attrs.get("clean_spread")
    endpoints = ["readout"] if em["outcome"] == "readout" else (["diff", "same", "team"] +
                                                                (["readout"] if R.readout.notna().any() else []))
    for e in endpoints:
        res[e] = analyse(R, e)
        res[e]["patch"] = patch_effects(R, e)
    if em["outcome"] == "behavior":
        # primary Study-A contrast: equal-weight mean of D over the two wordings, per pair
        key = ["construction", "pair_id"]
        Ds = []
        for e in ("diff", "same"):
            G, Gc = gaps(R, e)
            clean = G[G.op == "clean"].set_index(key).G
            A_l = clean - G[G.op == "ablate:learned"].set_index(key).G
            g = Gc[Gc.op == "rotated"]
            g = g.assign(A=clean.reindex(g.set_index(key).index).to_numpy() - g.G.to_numpy())
            Ds.append(A_l - g.groupby(key).A.mean())
        res["primary_D_mean_wordings"] = hboot((Ds[0] + Ds[1]) / 2)
        res["control_selectivity"] = control_selectivity(R)
    S.write_json(d / "effects.json", res)
    for e in endpoints:
        x = res[e]
        print(f"[{e}] clean G {x['clean_G']['est']:+.3f}  A_learned {x['A_learned']['est']:+.3f} "
              f"{np.round(x['A_learned']['ci95'], 3)}  D_vs_rotated {x['D_vs_rotated']['est']:+.3f} "
              f"{np.round(x['D_vs_rotated']['ci95'], 3)}")
    if "primary_D_mean_wordings" in res:
        p = res["primary_D_mean_wordings"]
        print(f"[A primary] D(mean wordings) {p['est']:+.3f} {np.round(p['ci95'], 3)}")


if __name__ == "__main__":
    main()
