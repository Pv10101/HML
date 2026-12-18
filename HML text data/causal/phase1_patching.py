"""Phase 1: whole-state activation patching (layer x site), both directions.

Outcomes
  --outcome readout (default; used for 1B, which fails the behavior gate):
      r = (h - mu) . d_hat, where h = output of the last decoder layer at the last token of the
      target clause (pos_target_end), d_hat = unit mean-difference (shift - noshift) direction
      fitted on TRAIN stories only, mu = train mean. Higher r = more "shift".
      This readout precedes the question, so it is question-independent and patched runs
      only need tokens up to pos_target_end.
  --outcome behavior: signed Yes-No logit at the answer position (for models that pass the gate).

For each matched pair: recipient = one story, donor = its partner (other condition, same names).
Patch the donor's layer-L output at a site into the recipient and read the outcome.
  toward = (o_patched - o_recipient) * sign(o_donor - o_recipient)    (positive = moved toward donor)
  recovery = sum(toward) / sum(|o_donor - o_recipient|)               (aggregates only)

Identity controls (--controls): donor has the SAME condition as the recipient but renamed
characters (rename_both, rename_other). A pure shift-status code predicts ~0 for these.

Built-in checks: prefix-cache patching equals a full patched run; patching the readout site at
the readout layer (or the final position after the last layer) reproduces the donor exactly.

Run:  <venv python> -I phase1_patching.py --splits train,dev --pairs-per-construction 0 --controls
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from build_stimuli import POOLS  # noqa: E402
from causal_utils import (RESULTS, Patcher, cluster_boot_ci, encode, layers, load, load_stimuli,  # noqa: E402
                          patched_final_logits, patched_readout, prefix_cache, readout_resid, rename,
                          resid, signed, sites, verify_prefix_patching)

PRE_READOUT_SITES = ["name_slot1", "name_slot2", "T_poss", "prior_end", "subject", "subject_next", "target_end"]


def pick_pairs(df, splits, per_construction, seed=0):
    df = df[df.split.isin(splits)]
    ids = []
    for (split, c), g in df.groupby(["split", "construction"]):
        p = sorted(g.pair_id.unique())
        if per_construction and split == "train":
            p = list(np.random.default_rng(seed).choice(p, min(per_construction, len(p)), replace=False))
        ids += p
    return df[df.pair_id.isin(ids)]


def control_donor(row, kind):
    pool = [n for n in POOLS[row.split] if n not in (row.target_name, row.other)]
    if kind == "rename_both":
        return rename(row, {row.other: pool[0], row.target_name: pool[1]})
    return rename(row, {row.other: pool[0]})


class Readout:
    """Frozen train-fitted shift direction at (read_layer, pos_target_end)."""

    def __init__(self, model, tok, device, df, read_layer, fewshot):
        tr = df[df.split == "train"]
        H = torch.stack([readout_resid(model, encode(tok, r, "diff", device, fewshot), int(r.pos_target_end), read_layer)
                         for _, r in tr.iterrows()]).cpu().numpy()
        lab = tr.label.to_numpy()
        self.mu = H.mean(0)
        d = H[lab == 1].mean(0) - H[lab == 0].mean(0)
        self.d = d / np.linalg.norm(d)
        proj = (H - self.mu) @ self.d
        self.sd = float(proj.std())
        w = tr.assign(r=proj).pivot_table(index="pair_id", columns="condition", values="r")
        self.train_pair_acc = float((w["shift"] > w["noshift"]).mean())
        self.read_layer = read_layer

    def __call__(self, h):  # h: [..., d] torch -> numpy readout in train-SD units
        return ((h.float().cpu().numpy() - self.mu) @ self.d) / self.sd


@torch.inference_mode()
def run_one_readout(model, patcher, tok, device, ro, rec, don, nL, check, fewshot):
    ids_r, ids_d = encode(tok, rec, "diff", device, fewshot), encode(tok, don, "diff", device, fewshot)
    end = int(rec.pos_target_end)
    assert int(don.pos_target_end) == end and torch.equal(ids_r[0, end:], ids_d[0, end:]), "unaligned donor"
    R_d = resid(model, ids_d, end)
    o_r = float(ro(readout_resid(model, ids_r, end, ro.read_layer)))
    o_d = float(ro(R_d[ro.read_layer, end]))
    out = []
    for site in PRE_READOUT_SITES:
        pos = sites(rec)[site]
        p = min(pos)
        Ls = [L for L in range(nL) if not (site == "target_end" and L > ro.read_layer)]
        if check and site == "subject":
            verify_prefix_patching(model, patcher, ids_r[:, : end + 1], R_d, nL // 2, pos)
        h = patched_readout(model, patcher, ids_r, end, ro.read_layer, p, prefix_cache(model, ids_r, p),
                            [(L, pos, R_d[L, pos]) for L in Ls])
        o_p = ro(h)
        if site == "target_end":
            assert abs(o_p[-1] - o_d) < 1e-3 * max(1, abs(o_d)), ("readout-site patch != donor", o_p[-1], o_d)
        out += [dict(site=site, layer=L, o_recipient=o_r, o_donor=o_d, o_patched=float(v)) for L, v in zip(Ls, o_p)]
    return out


@torch.inference_mode()
def run_one_behavior(model, patcher, tok, device, yes, no, rec, don, q, nL, check, fewshot):
    ids_r, ids_d = encode(tok, rec, q, device, fewshot), encode(tok, don, q, device, fewshot)
    assert ids_r.shape == ids_d.shape, "unaligned donor"
    R_d = resid(model, ids_d)
    o_r = float(signed(model(input_ids=ids_r).logits[0, -1].float(), yes, no, q))
    o_d = float(signed(model(input_ids=ids_d).logits[0, -1].float(), yes, no, q))
    out = []
    for site, pos in sites(rec).items():
        p = min(pos)
        if check:
            verify_prefix_patching(model, patcher, ids_r, R_d, nL // 2, pos)
        logits = patched_final_logits(model, patcher, ids_r, p, prefix_cache(model, ids_r, p),
                                      [(L, pos, R_d[L, pos]) for L in range(nL)])
        o_p = signed(logits, yes, no, q).cpu().numpy()
        if site == "final":
            assert abs(o_p[-1] - o_d) < 1e-2 * max(1, abs(o_d)), ("final patch != donor", o_p[-1], o_d)
        out += [dict(site=site, layer=L, o_recipient=o_r, o_donor=o_d, o_patched=float(o_p[L])) for L in range(nL)]
    return out


def summarize(rows):
    rows = rows.assign(delta=rows.o_patched - rows.o_recipient)
    sign = np.sign(rows.o_donor - rows.o_recipient).replace(0, 1)
    rows["toward"] = rows.delta * sign
    rows["denom"] = (rows.o_donor - rows.o_recipient).abs()
    keys = ["kind", "split", "question", "site", "layer"]
    summ = []
    for k, g in rows.groupby(keys):
        lo, hi = cluster_boot_ci(g.toward.to_numpy(), g.construction.to_numpy(), n_boot=500)
        summ.append(dict(zip(keys, k), n=len(g), mean_toward=g.toward.mean(), ci_lo=lo, ci_hi=hi,
                         mean_delta=g.delta.mean(),
                         recovery=g.toward.sum() / g.denom.sum() if g.denom.sum() > 0 else np.nan,
                         mean_baseline_gap=g.denom.mean()))
    return rows, pd.DataFrame(summ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Llama-3.2-1B-Instruct")
    ap.add_argument("--outcome", choices=["readout", "behavior"], default="readout")
    ap.add_argument("--read-layer", type=int, default=-1, help="readout layer (default: last)")
    ap.add_argument("--splits", default="train,dev")
    ap.add_argument("--questions", default="diff,same", help="behavior outcome only")
    ap.add_argument("--pairs-per-construction", type=int, default=0, help="train only; 0 = all")
    ap.add_argument("--controls", action="store_true")
    ap.add_argument("--fewshot", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    splits = args.splits.split(",")
    assert "sealed" not in splits, "Phase 1 never touches the sealed set"

    model, tok, device, yes, no = load(args.model)
    nL = len(layers(model))
    full = load_stimuli(tok, args.fewshot)
    df = pick_pairs(full, splits, args.pairs_per_construction)
    pair_ids = df.pair_id.unique()[: args.limit or None]
    tag = (args.model.split("/")[-1] + f"_{args.outcome}" + ("_fewshot" if args.fewshot else "")
           + ("_smoke" if args.limit else ""))
    out = RESULTS / f"patching_{tag}"
    out.mkdir(parents=True, exist_ok=True)

    ro = None
    if args.outcome == "readout":
        read_layer = args.read_layer % nL
        ro = Readout(model, tok, device, full, read_layer, args.fewshot)
        print(f"readout: layer {read_layer} at pos_target_end; train pair acc {ro.train_pair_acc:.2f}", flush=True)
    print(f"{args.model} ({nL} layers) on {device}: {len(pair_ids)} pairs, outcome={args.outcome}", flush=True)

    rows, t0 = [], time.time()
    with Patcher(model) as patcher:
        for i, pid in enumerate(pair_ids):
            g = df[df.pair_id == pid].set_index("condition")
            jobs = [("pair", "toward_shift", g.loc["noshift"], g.loc["shift"]),
                    ("pair", "toward_noshift", g.loc["shift"], g.loc["noshift"])]
            if args.controls:
                for cond in ("noshift", "shift"):
                    for kind in ("rename_both", "rename_other"):
                        jobs.append((kind, cond, g.loc[cond], control_donor(g.loc[cond], kind)))
            for kind, direction, rec, don in jobs:
                if ro is not None:
                    res = [(None, run_one_readout(model, patcher, tok, device, ro, rec, don, nL, i == 0, args.fewshot))]
                else:
                    res = [(q, run_one_behavior(model, patcher, tok, device, yes, no, rec, don, q, nL, i == 0, args.fewshot))
                           for q in args.questions.split(",")]
                for q, rr in res:
                    rows += [dict(r, kind=kind, direction=direction, question=q or "readout", pair_id=pid,
                                  construction=rec.construction, split=rec.split, order=rec.order) for r in rr]
            el = time.time() - t0
            if (i + 1) % 5 == 0 or i == 0:
                print(f"  pair {i + 1}/{len(pair_ids)}  {el / 60:.1f} min  (~{el / (i + 1) * (len(pair_ids) - i - 1) / 60:.0f} min left)",
                      flush=True)
            if (i + 1) % 20 == 0:
                pd.DataFrame(rows).to_csv(out / "patch_rows_partial.csv", index=False)
    rows, summ = summarize(pd.DataFrame(rows))
    rows.to_csv(out / "patch_rows.csv", index=False)
    summ.to_csv(out / "patch_summary.csv", index=False)
    meta = vars(args) | dict(n_pairs=int(len(pair_ids)), n_layers=nL, minutes=round((time.time() - t0) / 60, 1))
    if ro is not None:
        meta |= dict(read_layer=ro.read_layer, readout_train_pair_acc=ro.train_pair_acc, readout_train_sd=ro.sd)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    for split in [s for s in ("dev", "train") if s in splits]:
        d = summ[(summ.kind == "pair") & (summ.split == split)]
        for q, gq in d.groupby("question"):
            print(f"\n[{split}] recovery ({q}); rows = site, cols = layer")
            print(gq.pivot(index="site", columns="layer", values="recovery").round(2).to_string())
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
