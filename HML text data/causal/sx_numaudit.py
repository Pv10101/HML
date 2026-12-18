"""Numerical stability audit of the batch-shape correction (train sample only).

For a representative TRAIN sample (one pair per train construction), at the model's selected Study-B
subject site, the same edits are scored by four methods:
  M1 production  fixed batch shape B, row 0 = clean, edits in rows 1.., padding = clean;  delta = edit - row0
  M2 reordered   same shape, edits in reverse order, clean in the LAST row, padding first
  M3 bs1         every edit and the clean run at batch size 1 (bf16)
  M4 fp32        FP32 model, batch size 1 (reference)
Ops: self_patch (h->h), identical (no edit, duplicate row), zero_steer, ablate:learned, rotated x3, steer:+1.
Outcomes: signed 'diff' logit gap s and the frozen Study-B readout (log-odds).
Output: results/<run>/audit/numerics_<model>/{rows.csv, summary.json}

  python -I sx_numaudit.py --model granite2b --block 13
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import shiftlib as S  # noqa: E402
from sx_interv import fit_dirs  # noqa: E402
from sx_probes import FrozenReadout  # noqa: E402


def make_ops(F, u, mu_u, sig, dev, dtype):
    T = lambda x: torch.tensor(x, device=dev, dtype=torch.float32)
    R = [T(F["random"][j]) for j in range(3)]
    ops = [("self_patch", lambda h: h.clone()), ("identical", None), ("zero_steer", lambda h: h + 0.0 * sig * u),
           ("ablate:learned", lambda h: h - u * (h @ u - mu_u))]
    for j, r in enumerate(R):
        ops.append((f"rotated/{j}", lambda h, r=r: h - r * (h @ u - mu_u)))
    ops.append(("steer:+1", lambda h: h + sig * u))
    return ops


@torch.inference_mode()
def score_batch(model, ids, k, pos, end, edits_by_row, B, yes, no, ro_w, ro_b, kR):
    """edits_by_row: {row: fn}; returns (s_diff per row, readout per row)."""
    cap = {}
    def hk(m, i, o):
        h = o[0] if isinstance(o, tuple) else o
        cap["h"] = h[:, end].double()
    handle = S.blocks(model)[kR - 1].register_forward_hook(hk)
    items = [(row, k, pos, lambda x, fn=fn: fn(x)) for row, fn in edits_by_row.items() if fn is not None]
    try:
        with S.RowEdit(model, items):
            hs = model.model(input_ids=ids.expand(B, -1), use_cache=False).last_hidden_state[:, -1]
    finally:
        handle.remove()
    lg = S.head_logits(model, hs).double()
    return (lg[:, yes] - lg[:, no]).cpu().numpy(), (cap["h"] @ ro_w + ro_b).cpu().numpy()


def run_methods(key, dtype, methods, block, sample, P, ids_all, F, yes, no, ro, B):
    model = S.load_model(key, dtype=dtype)
    dev = "cuda"
    u = torch.tensor(F["u"], device=dev, dtype=torch.float32)
    mu_u = float(F["u"] @ F["mu"])
    sig = F["sigma"]
    ro_w = torch.tensor(ro.coef / ro.scale, device=dev, dtype=torch.float64)
    ro_b = float(ro.intercept - (ro.mean / ro.scale) @ ro.coef)
    rows = []
    for i in sample:
        ids = torch.tensor([ids_all[i]], device=dev)
        pos, end = int(P.at[i, "pos_subject"]), int(P.at[i, "pos_target_end"])
        ops = make_ops(F, u, mu_u, sig, dev, dtype)
        def wrap(fn):
            return None if fn is None else (lambda x, fn=fn: fn(x.float()).to(x.dtype))
        for meth in methods:
            if meth in ("M1", "M2"):
                n = len(ops)
                if meth == "M1":
                    layout = {0: ("clean", None)} | {1 + t: ops[t] for t in range(n)}
                    clean_row = 0
                else:
                    layout = {B - 1: ("clean", None)} | {B - 2 - t: ops[t] for t in range(n)}
                    clean_row = B - 1
                fns = {row: wrap(fn) for row, (name, fn) in layout.items()}
                s, rd = score_batch(model, ids, block, pos, end, fns, B, yes, no, ro_w, ro_b, ro.block)
                for row, (name, _) in layout.items():
                    if name == "clean":
                        continue
                    rows.append(dict(method=meth, story=i, op=name, d_s=float(s[row] - s[clean_row]),
                                     d_readout=float(rd[row] - rd[clean_row])))
            else:  # M3 / M4: batch size 1
                s0, r0 = score_batch(model, ids, block, pos, end, {}, 1, yes, no, ro_w, ro_b, ro.block)
                for name, fn in ops:
                    s1, r1 = score_batch(model, ids, block, pos, end, {0: wrap(fn)}, 1, yes, no, ro_w, ro_b, ro.block)
                    rows.append(dict(method=meth, story=i, op=name, d_s=float(s1[0] - s0[0]), d_readout=float(r1[0] - r0[0])))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    out = S.RUN / "audit" / f"numerics_{a.model}"
    out.mkdir(parents=True, exist_ok=True)
    tok = S.load_tok(a.model)
    df = S.load_trainside()
    tr = df[df.split == "train"]
    pick = tr.groupby("construction").pair_id.first().tolist()
    sample = list(df.index[df.pair_id.isin(pick)])
    P, D, ids_all = S.positions(tok, df, "zeroshot", "diff")
    audit = json.loads((S.RUN / "audit" / a.model / "audit.json").read_text())
    yes, no = audit["yes_id"], audit["no_id"]
    src = S.RUN / "acts" / f"{a.model}_zeroshot"
    meta = json.loads((src / "meta.json").read_text())
    A = np.load(src / "acts.npy", mmap_mode="r")
    idx = pd.read_csv(src / "index.csv", keep_default_na=False)
    idx["row"] = np.arange(len(idx))
    X = np.asarray(A[:, meta["sites"].index("pos_subject"), a.block], np.float64)
    F = fit_dirs(X, idx[idx.split == "train"], 3, X.shape[1])
    ro = FrozenReadout.load(S.RUN / "probes" / f"{a.model}_zeroshot" / "readout.npz")
    rows = run_methods(a.model, torch.bfloat16, ["M1", "M2", "M3"], a.block, sample, P, ids_all, F, yes, no, ro, a.batch)
    rows += run_methods(a.model, torch.float32, ["M4"], a.block, sample, P, ids_all, F, yes, no, ro, a.batch)
    R = pd.DataFrame(rows)
    S.write_csv(out / "rows.csv", R)
    ref = R[R.method == "M4"].set_index(["story", "op"])
    summ = dict(model=a.model, block=a.block, batch=a.batch, n_stories=len(sample), env=S.env_info(), by_method={})
    for m, g in R[R.method != "M4"].groupby("method"):
        g = g.set_index(["story", "op"])
        e = (g[["d_s", "d_readout"]] - ref[["d_s", "d_readout"]].reindex(g.index)).abs()
        summ["by_method"][m] = {op: dict(err_s_mean=float(v.d_s.mean()), err_s_max=float(v.d_s.max()),
                                         err_readout_mean=float(v.d_readout.mean()), err_readout_max=float(v.d_readout.max()))
                                for op, v in e.groupby(level="op")}
    eff = ref.groupby(level="op")[["d_s", "d_readout"]].apply(lambda v: v.abs().mean())
    summ["fp32_effect_size_mean_abs"] = eff.to_dict("index")
    zero = R[R.op.isin(["self_patch", "identical", "zero_steer"])].groupby(["method", "op"])[["d_s", "d_readout"]].apply(
        lambda v: v.abs().max()).to_dict("index")
    summ["null_edit_max_abs"] = {f"{k[0]}|{k[1]}": v for k, v in zero.items()}
    learned = eff.loc["ablate:learned"]
    summ["ratio_max_error_to_learned_effect"] = {
        m: dict(s=max(v["err_s_max"] for v in d.values()) / max(learned.d_s, 1e-12),
                readout=max(v["err_readout_max"] for v in d.values()) / max(learned.d_readout, 1e-12))
        for m, d in summ["by_method"].items()}
    S.write_json(out / "summary.json", summ)
    print(json.dumps({k: summ[k] for k in ("null_edit_max_abs", "fp32_effect_size_mean_abs", "ratio_max_error_to_learned_effect")},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
