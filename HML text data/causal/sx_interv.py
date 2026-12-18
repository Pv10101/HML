"""Stage `interv` (per model x prompt x outcome x site): controlled single-site interventions.

Direction fitting (train only, same model/prompt/block/role as the edit) from acts/<m>_<p>/acts.npy:
  u    unit mean of within-pair (h_shift - h_no_shift), construction-equal weights
  mu   pooled train mean (vector);  sigma = train SD of u.(h - mu)
Operators on the recipient vector h at (block k, site):
  ablate:learned     h - u [u.(h-mu)]
  ablate:random/j    same operator on random unit r_j                 (200, seed 1730)
  rotated/j          h - r_j [u.(h-mu)]   size-matched rotation of the learned change (PRIMARY comparator)
  ablate:shuffled/j  operator with a shuffled-label direction (within-pair label swaps)  (200)
  ablate:order       mention-order direction;  ablate:resid  shift dir with order projected out
  leace              rank-1 LEACE eraser, Ledoit-Wolf covariance, eigenvalue floor 1e-6*max
  steer/a            h + a sigma u,  a in {-2,-1,-.5,0,.5,1,2}
  dirpatch           h + u [u.(g-h)]  (g = partner story at its own site position)
  wholepatch         g
  rename_both        whole patch from a same-label donor with both names replaced (identity diagnostic)
Outcomes:
  readout   frozen Study-B readout log-odds at its block / last target-clause token
  behavior  final-position Yes/No logits for diff, same, team, mentioned, tense (+ the frozen readout
            from the SAME edited forward when it exists, for side-by-side endpoints)
Also (readout mode): erasure diagnostic -- fresh probes on mean-ablated train states at the clause end
for every later block, scored on edited dev states.

Output: results/<run>/effects/interv_<outcome>_<model>_<prompt>_<label>/{rows.csv.gz, edits_meta.json, erasure.csv}

  python -I sx_interv.py --model granite2b --prompt zeroshot --outcome readout --block 10 --label anchor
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
from sklearn.covariance import LedoitWolf  # noqa: E402

import shiftlib as S  # noqa: E402
from causal_utils import rename  # noqa: E402
from build_stimuli import POOLS  # noqa: E402
from sx_probes import FrozenReadout, choose_C, fit_logistic, order_dir, pair_stats, within_pair_dir  # noqa: E402

ALPHAS = [-2, -1, -0.5, 0, 0.5, 1, 2]
ALL_Q = ["diff", "same", "team", "mentioned", "tense", "mentioned_absent", "tense_future"]


def fit_dirs(X, tr, n_ctrl, d):
    rng = np.random.default_rng(S.SEEDS["controls"])
    u, unorm = within_pair_dir(X, tr)
    mu = X[tr.row].mean(0)
    proj = (X[tr.row] - mu) @ u
    o, _ = order_dir(X, tr)
    res = u - (u @ o) * o
    rn = float(np.linalg.norm(res))
    R = rng.normal(size=(n_ctrl, d))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    # shuffled-label directions: random within-pair label swaps, pair structure and construction weights kept
    sh = []
    for j in range(n_ctrl):
        parts = []
        for c, g in tr.groupby("construction"):
            a = g[g.condition == "shift"].set_index("pair_id")
            b = g[g.condition == "no_shift"].set_index("pair_id")
            ids = a.index.intersection(b.index)
            diff = X[a.loc[ids, "row"].to_numpy()] - X[b.loc[ids, "row"].to_numpy()]
            sgn = rng.choice([-1.0, 1.0], size=len(ids))
            parts.append((diff * sgn[:, None]).mean(0))
        v = np.mean(parts, 0)
        sh.append(v / np.linalg.norm(v))
    # LEACE (rank-1, binary concept)
    Xc = X[tr.row] - mu
    z = tr.label.to_numpy().astype(float)
    sxz = (Xc * (z - z.mean())[:, None]).mean(0)
    cov = LedoitWolf().fit(X[tr.row]).covariance_
    w, V = np.linalg.eigh(cov)
    floor = 1e-6 * w.max()
    w = np.clip(w, floor, None)
    Wh = (V * w ** 0.5) @ V.T          # Sigma^{1/2}
    Wih = (V * w ** -0.5) @ V.T        # Sigma^{-1/2}
    v = Wih @ sxz
    v /= np.linalg.norm(v)
    le_a, le_b = Wh @ v, Wih @ v
    return dict(u=u, unorm=unorm, mu=mu, sigma=float(proj.std()), proj_range=(float(np.percentile(proj, 2.5)),
                float(np.percentile(proj, 97.5))), order=o, cos_order=float(u @ o), resid=res / rn if rn > 1e-6 else None,
                resid_norm=rn, random=R, shuffled=np.stack(sh), le_a=le_a, le_b=le_b, le_floor=float(floor),
                cos_shuffled_mean=float(np.abs(np.stack(sh) @ u).mean()))


def build_ops(F, n_ctrl):
    """List of (op, j, fn(h, g)) with h, g torch fp32 vectors on cuda."""
    T = lambda x: torch.tensor(x, device="cuda", dtype=torch.float32)
    u, mu = T(F["u"]), T(F["mu"])
    m_u = float(F["u"] @ F["mu"])
    ops = [("clean", 0, None)]
    ops.append(("ablate:learned", 0, lambda h, g: h - u * (h @ u - m_u)))
    for j in range(n_ctrl):
        r = T(F["random"][j]); m_r = float(F["random"][j] @ F["mu"])
        ops.append(("ablate:random", j, lambda h, g, r=r, m_r=m_r: h - r * (h @ r - m_r)))
        ops.append(("rotated", j, lambda h, g, r=r: h - r * (h @ u - m_u)))
        s = T(F["shuffled"][j]); m_s = float(F["shuffled"][j] @ F["mu"])
        ops.append(("ablate:shuffled", j, lambda h, g, s=s, m_s=m_s: h - s * (h @ s - m_s)))
    o = T(F["order"]); m_o = float(F["order"] @ F["mu"])
    ops.append(("ablate:order", 0, lambda h, g: h - o * (h @ o - m_o)))
    if F["resid"] is not None:
        rr = T(F["resid"]); m_rr = float(F["resid"] @ F["mu"])
        ops.append(("ablate:resid", 0, lambda h, g: h - rr * (h @ rr - m_rr)))
    la, lb = T(F["le_a"]), T(F["le_b"])
    ops.append(("leace", 0, lambda h, g: h - la * ((h - mu) @ lb)))
    sig = F["sigma"]
    for al in ALPHAS:
        ops.append((f"steer", al, lambda h, g, al=al: h + al * sig * u))
    ops.append(("dirpatch", 0, lambda h, g: h + u * ((g - h) @ u)))
    ops.append(("wholepatch", 0, lambda h, g: g.clone()))
    return ops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--prompt", required=True, choices=S.PROMPTS)
    ap.add_argument("--outcome", required=True, choices=["readout", "behavior"])
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--site", default="pos_subject")
    ap.add_argument("--label", required=True, help="e.g. selected / anchor / bsite")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"], help="fp32 = numerical reference rerun")
    ap.add_argument("--splits", default="dev")
    ap.add_argument("--n-ctrl", type=int, default=200)
    ap.add_argument("--batch", type=int, default=0, help="fixed batch shape; 0 = 32 zero-shot, 8 four-shot")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.batch = a.batch or (32 if a.prompt == "zeroshot" else 8)
    tag = f"interv_{a.outcome}_{a.model}_{a.prompt}_{a.label}" + ("_smoke" if a.limit else "")
    out = S.RUN / "effects" / tag
    out.mkdir(parents=True, exist_ok=True)
    src = S.RUN / "acts" / f"{a.model}_{a.prompt}"
    meta = json.loads((src / "meta.json").read_text())
    A = np.load(src / "acts.npy", mmap_mode="r")
    idx = pd.read_csv(src / "index.csv", keep_default_na=False)
    idx["row"] = np.arange(len(idx))
    si = meta["sites"].index(a.site)
    X = np.asarray(A[:, si, a.block], dtype=np.float64)
    tr = idx[idx.split == "train"]
    F = fit_dirs(X, tr, a.n_ctrl, X.shape[1])
    ops = build_ops(F, a.n_ctrl)

    tok = S.load_tok(a.model)
    df = S.load_trainside()
    model = S.load_model(a.model, dtype=torch.float32 if a.dtype == "fp32" else torch.bfloat16)
    L = S.n_blocks(model)
    audit = json.loads((S.RUN / "audit" / a.model / "audit.json").read_text())
    yes, no = audit["yes_id"], audit["no_id"]
    rpath = S.RUN / "probes" / f"{a.model}_{a.prompt}" / "readout.npz"
    ro = FrozenReadout.load(rpath) if rpath.exists() else None
    if a.outcome == "readout":
        assert ro is not None and a.block < ro.block, "Study B needs a frozen readout after the edited block"
    if ro is not None:
        rc = torch.tensor(ro.coef / ro.scale, device="cuda", dtype=torch.float64)
        roff = float(ro.intercept - (ro.mean / ro.scale) @ ro.coef)
    questions = ["diff"] if a.outcome == "readout" else ALL_Q
    pos = {q: S.positions(tok, df, a.prompt, q) for q in questions}

    stories = df[df.split.isin(a.splits.split(","))]
    if a.limit:
        stories = stories[stories.pair_id.isin(stories.pair_id.unique()[: a.limit])]
    partner = {r.story_id: df[(df.pair_id == r.pair_id) & (df.story_id != r.story_id)].index[0] for r in stories.itertuples()}

    # renamed-identity donors (same label, both names replaced from the same split pool)
    def renamed(i):
        r = df.loc[i]
        pool = [n for n in POOLS[r.split] if n not in (r.target_name, r.other)]
        return rename(r, {r.other: pool[0], r.target_name: pool[1]})

    @torch.inference_mode()
    def run(ids, items, end, need_logits):
        cap = {}
        hk = None
        if ro is not None:
            def f(m, i, o):
                h = o[0] if isinstance(o, tuple) else o
                cap["h"] = h[:, end].double()
            hk = S.blocks(model)[ro.block - 1].register_forward_hook(f)
        try:
            with S.RowEdit(model, items):
                if need_logits:
                    hs = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
                    lg = S.head_logits(model, hs)
                else:
                    try:
                        with S.stop_after(model, ro.block):
                            model.model(input_ids=ids[:, : end + 1], use_cache=False)
                    except S.Stop:
                        pass
                    lg = None
        finally:
            if hk:
                hk.remove()
        rd = (cap["h"] @ rc + roff).cpu().numpy() if ro is not None else None
        return lg, rd

    rows, t0 = [], time.time()
    part = out / "rows.partial.jsonl"
    done = set()
    if part.exists():
        for line in part.read_text().splitlines():
            try:
                done.add(json.loads(line)["story_id"])
            except json.JSONDecodeError:
                pass
    fh = open(part, "a", encoding="utf-8")
    u_t = torch.tensor(F["u"], device="cuda", dtype=torch.float32)
    m_u = float(F["u"] @ F["mu"])
    for n, (i, r) in enumerate(stories.iterrows()):
        if r.story_id in done:
            continue
        story_rows = []
        for q in questions:
            P, D, ids_all = pos[q]
            ids = torch.tensor([ids_all[i]], device="cuda")
            p_r = int(P.at[i, a.site])
            end = int(P.at[i, "pos_target_end"])
            j_p = partner[r.story_id]
            st = S.forward_states(model, ids, upto=a.block)["states"][a.block, 0]
            h = st[p_r].float()
            g = S.forward_states(model, torch.tensor([ids_all[j_p]], device="cuda"), upto=a.block)["states"][a.block, 0][int(P.at[j_p, a.site])].float()
            rn = renamed(i)
            Pn, _, idn = S.positions(tok, pd.DataFrame([rn]).reset_index(drop=True), a.prompt, q)
            gn = S.forward_states(model, torch.tensor([idn[0]], device="cuda"), upto=a.block)["states"][a.block, 0][int(Pn.at[0, a.site])].float()
            all_ops = [o for o in ops if o[0] != "clean"] + [("rename_both", 0, lambda hh, gg, gn=gn: gn.clone())]
            # Fixed-shape batches: row 0 = unedited (recorded as op 'clean' once per batch), rows 1.. = edits,
            # padding = unedited. Effects are later taken against the clean row of the same batch.
            per = a.batch - 1
            for bi, b in enumerate(range(0, len(all_ops), per)):
                chunk = [("clean", bi, None)] + all_ops[b: b + per]
                items, meta_rows = [], []
                for row, (op, j, fn) in enumerate(chunk):
                    if fn is None:
                        hv = h
                    else:
                        hv = fn(h, g)
                        items.append((row, a.block, p_r, lambda _x, hv=hv: hv))
                    meta_rows.append((op, j, float((hv - h).norm()), float(h @ u_t - m_u), float(hv @ u_t - m_u)))
                lg, rd = run(ids.expand(a.batch, -1), items, end, a.outcome == "behavior")
                cb_rd = float(rd[0]) if rd is not None else np.nan
                cb_r = float(S.yn_scores(lg[0], yes, no)[0]) if lg is not None else np.nan
                for row, (op, j, en, pb, pa) in enumerate(meta_rows):
                    rec = dict(story_id=r.story_id, pair_id=r.pair_id, construction=r.construction, split=r.split,
                               condition=r.condition, label=int(r.label), question=q, op=op, j=j, batch=bi,
                               edit_norm=en, proj_before=pb, proj_after=pa,
                               readout=float(rd[row]) if rd is not None else np.nan, readout_cb=cb_rd)
                    if lg is not None:
                        rr, ly, ln, mass = S.yn_scores(lg[row], yes, no)
                        rec.update(r=float(rr), mass=float(mass), r_cb=cb_r)
                    story_rows.append(rec)
        for rec in story_rows:
            fh.write(json.dumps(rec) + "\n")
        fh.flush()
        if (n + 1) % 12 == 0:
            el = time.time() - t0
            print(f"  story {n + 1}/{len(stories)} {el / 60:.1f} min (~{el / (n + 1) * (len(stories) - n - 1) / 60:.0f} left)", flush=True)
    fh.close()
    R = pd.DataFrame([json.loads(l) for l in part.read_text().splitlines() if l.strip()])
    R = R.drop_duplicates(["story_id", "question", "op", "j", "batch"], keep="last")
    assert set(R.story_id) == set(stories.story_id), "incomplete intervention run"
    R.to_csv(out / "rows.csv.gz.tmp", index=False, compression="gzip")
    (out / "rows.csv.gz.tmp").replace(out / "rows.csv.gz")

    em = dict(model=S.MODELS[a.model], prompt=a.prompt, outcome=a.outcome, block=a.block, site=a.site, label=a.label,
              splits=a.splits, n_ctrl=a.n_ctrl, dir_norm=F["unorm"], sigma=F["sigma"], train_proj_central95=F["proj_range"],
              cos_shift_order=F["cos_order"], resid_norm_frac=F["resid_norm"], leace_floor=F["le_floor"],
              mean_abs_cos_shuffled_vs_learned=F["cos_shuffled_mean"], readout=None if ro is None else dict(block=ro.block),
              n_rows=len(R), env=S.env_info())
    em["dtype"] = a.dtype
    S.write_json(out / "edits_meta.json", em)

    # erasure diagnostic (readout mode): fresh probes on mean-ablated states at later blocks
    if a.outcome == "readout" and not a.limit:
        P, D, ids_all = pos["diff"]
        E = {}
        for i in df.index:
            if df.at[i, "split"] not in ("train", "dev"):
                continue
            ids = torch.tensor([ids_all[i]], device="cuda")
            p_r, end = int(P.at[i, a.site]), int(P.at[i, "pos_target_end"])
            items = [(0, a.block, p_r, lambda h: h - u_t * (h @ u_t - m_u))]
            with S.RowEdit(model, items):
                st = S.forward_states(model, ids[:, : end + 1])["states"][:, 0, end]
            E[i] = st.float().cpu().numpy()
        Es = np.stack([E[i] for i in df.index])
        er = []
        dv = idx[idx.split == "dev"]
        for k in range(a.block + 1, L + 1):
            Xk = Es[:, k]
            C, _ = choose_C(Xk[tr.row], tr.label.to_numpy(), tr.construction.to_numpy())
            mean, scale, coef, b0 = fit_logistic(Xk[tr.row], tr.label.to_numpy(), C=C)
            z = ((Xk - mean) / scale) @ coef + b0
            from sklearn.metrics import roc_auc_score
            er.append(dict(block=k, C=C, dev_story_auroc=float(roc_auc_score(dv.label, z[dv.row])), **pair_stats(dv, z[dv.row])))
        S.write_csv(out / "erasure.csv", pd.DataFrame(er))
    print("wrote", out, len(R), "rows")


if __name__ == "__main__":
    main()
