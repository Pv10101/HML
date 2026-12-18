"""Exploratory (conditional item 12): rank-k subspace mean-ablation at a Study-B site.

Triggered because whole-state patching at granite-2B B13 moves ~all of the readout while rank-1
mean-difference ablation removes ~22% of the readout gap (primary result preserved unchanged).
Subspaces fitted on TRAIN acts (pos_subject, block k), never on dev:
  pca{k}    top-k principal directions of within-pair (shift - no_shift) train differences, k in 2,4,8
  meandiff  rank-1 mean difference (re-run for reference, same code path)
  probe     L2 logistic direction (C=.01, standardised then mapped back, unit norm)
  (rank-1 LEACE is already in the primary interv run: A_leace; not repeated here)
Edit: h -> h - U U^T (h - mu)  (mean ablation inside span(U)).
Size-matched controls: h -> h - Q U^T (h - mu), Q a random orthonormal k-frame (50 draws per subspace).
Outcomes on the same edited forward: frozen B30 readout; diff/same signed answer scores. DEV only.
Output: results/<run>/subspace/<model>_<prompt>_B<k>/{rows.csv.gz, summary.json}

  python -I sx_subspace.py --model granite2b --prompt zeroshot --block 13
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
from sklearn.linear_model import LogisticRegression  # noqa: E402

import shiftlib as S  # noqa: E402
from sx_effects import batch_adjust, hboot  # noqa: E402
from sx_interv import fit_dirs  # noqa: E402
from sx_probes import FrozenReadout  # noqa: E402

N_CTRL = 50


def subspaces(X, tr):
    piv = tr.pivot_table(index="pair_id", columns="condition", values="row")
    piv = piv.dropna().astype(int)
    Dd = X[piv["shift"].to_numpy()] - X[piv["no_shift"].to_numpy()]
    _, _, Vt = np.linalg.svd(Dd, full_matrices=False)  # uncentred: includes the mean difference
    out = {f"pca{k}": Vt[:k].T for k in (2, 4, 8)}
    F = fit_dirs(X, tr, 1, X.shape[1])
    out["meandiff"] = F["u"][:, None]
    Z = X[tr.row]
    m, s = Z.mean(0), Z.std(0) + 1e-6
    lr = LogisticRegression(C=0.01, max_iter=5000).fit((Z - m) / s, tr.label)
    w = lr.coef_[0] / s
    out["probe"] = (w / np.linalg.norm(w))[:, None]
    return {k: np.linalg.qr(U)[0] for k, U in out.items()}, X[tr.row].mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="granite2b")
    ap.add_argument("--prompt", default="zeroshot")
    ap.add_argument("--block", type=int, default=13)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    out = S.RUN / "subspace" / f"{a.model}_{a.prompt}_B{a.block}"
    out.mkdir(parents=True, exist_ok=True)
    k = a.block
    src = S.RUN / "acts" / f"{a.model}_{a.prompt}"
    meta = json.loads((src / "meta.json").read_text())
    A = np.load(src / "acts.npy", mmap_mode="r")
    idx = pd.read_csv(src / "index.csv", keep_default_na=False)
    idx["row"] = np.arange(len(idx))
    X = np.asarray(A[:, meta["sites"].index("pos_subject"), k], np.float64)
    U, mu = subspaces(X, idx[idx.split == "train"])
    cos = {n: float(np.linalg.norm(U["meandiff"].T @ V)) for n, V in U.items()}
    tok = S.load_tok(a.model)
    model = S.load_model(a.model)
    audit = json.loads((S.RUN / "audit" / a.model / "audit.json").read_text())
    yes, no = audit["yes_id"], audit["no_id"]
    ro = FrozenReadout.load(S.RUN / "probes" / f"{a.model}_{a.prompt}" / "readout.npz")
    rc = torch.tensor(ro.coef / ro.scale, device="cuda", dtype=torch.float64)
    roff = float(ro.intercept - (ro.mean / ro.scale) @ ro.coef)
    rng = np.random.default_rng(S.SEEDS["controls"] + 12)
    T = lambda x: torch.tensor(x, device="cuda", dtype=torch.float32)
    mu_t = T(mu)
    ops = []
    for n, V in U.items():
        Vt_ = T(V)
        ops.append((f"learned:{n}", 0, lambda h, V=Vt_: h - V @ (V.T @ (h - mu_t))))
        for j in range(N_CTRL):
            Q = T(np.linalg.qr(rng.normal(size=V.shape))[0])
            ops.append((f"rotated:{n}", j, lambda h, V=Vt_, Q=Q: h - Q @ (V.T @ (h - mu_t))))
    df = S.load_trainside()
    dev = df[df.split == "dev"]
    pos = {q: S.positions(tok, df, a.prompt, q) for q in S.PRIMARY_Q}

    @torch.inference_mode()
    def run(ids, items, end):
        cap = {}
        def f(m, i, o):
            h = o[0] if isinstance(o, tuple) else o
            cap["h"] = h[:, end].double()
        hk = S.blocks(model)[ro.block - 1].register_forward_hook(f)
        try:
            with S.RowEdit(model, items):
                hs = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
        finally:
            hk.remove()
        lg = S.head_logits(model, hs).double()
        return (lg[:, yes] - lg[:, no]).cpu().numpy(), (cap["h"] @ rc + roff).cpu().numpy()

    part = out / "rows.partial.jsonl"
    done = {json.loads(l)["story_id"] for l in part.read_text().splitlines() if l.strip()} if part.exists() else set()
    fh = open(part, "a")
    per = a.batch - 1
    t0 = time.time()
    for n_, (i, r) in enumerate(dev.iterrows()):
        if r.story_id in done:
            continue
        recs = []
        for q in S.PRIMARY_Q:
            P, _, ids_all = pos[q]
            ids = torch.tensor([ids_all[i]], device="cuda")
            p_r, end = int(P.at[i, "pos_subject"]), int(P.at[i, "pos_target_end"])
            h = S.forward_states(model, ids, upto=k)["states"][k, 0, p_r].float()
            for bi, b in enumerate(range(0, len(ops), per)):
                chunk = [("clean", bi, None)] + ops[b: b + per]
                items = [(row, k, p_r, lambda _x, hv=fn(h): hv) for row, (op, j, fn) in enumerate(chunk) if fn is not None]
                rr, rd = run(ids.expand(a.batch, -1), items, end)
                for row, (op, j, fn) in enumerate(chunk):
                    recs.append(dict(story_id=r.story_id, pair_id=r.pair_id, construction=r.construction, split="dev",
                                     condition=r.condition, label=int(r.label), question=q, op=op, j=j, batch=bi,
                                     r=float(rr[row]), r_cb=float(rr[0]), readout=float(rd[row]), readout_cb=float(rd[0])))
        for x in recs:
            fh.write(json.dumps(x) + "\n")
        fh.flush()
        if (n_ + 1) % 12 == 0:
            print(f"  {n_ + 1}/{len(dev)} {(time.time() - t0) / 60:.1f} min", flush=True)
    fh.close()
    R = pd.DataFrame([json.loads(l) for l in part.read_text().splitlines() if l.strip()])
    R.to_csv(out / "rows.csv.gz", index=False, compression="gzip")
    R = batch_adjust(R)
    key = ["construction", "pair_id"]
    summ = dict(model=a.model, prompt=a.prompt, block=k, overlap_with_meandiff=cos, env=S.env_info(), results={})
    for endpoint in ("readout", "diff", "same"):
        d = R[R.question == ("diff" if endpoint == "readout" else endpoint)].copy()
        d["s"] = d.readout if endpoint == "readout" else (1 if endpoint == "diff" else -1) * d.r
        w = d.pivot_table(index=key + ["op", "j"], columns="condition", values="s")
        G = (w["shift"] - w["no_shift"]).rename("G").reset_index()
        clean = G[G.op == "clean"].groupby(key).G.mean()
        res = dict(clean_G=hboot(clean, n=2000))
        for n in U:
            Al = clean - G[G.op == f"learned:{n}"].set_index(key).G
            gr = G[G.op == f"rotated:{n}"].copy()
            gr["A"] = clean.reindex(gr.set_index(key).index).to_numpy() - gr.G.to_numpy()
            res[n] = dict(rank=int(U[n].shape[1]), A_learned=hboot(Al, n=2000),
                          D_vs_rotated=hboot(Al - gr.groupby(key).A.mean(), n=2000),
                          frac_of_clean=float(Al.mean() / clean.mean()))
        summ["results"][endpoint] = res
    S.write_json(out / "summary.json", summ)
    for e, res in summ["results"].items():
        print(e, "clean", round(res["clean_G"]["est"], 2),
              {n: (round(v["D_vs_rotated"]["est"], 2), round(v["frac_of_clean"], 2)) for n, v in res.items() if n != "clean_G"})


if __name__ == "__main__":
    main()
