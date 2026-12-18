"""Exploratory: recency vs character-shift vs mention-order interventions (granite-2B zero-shot default).

Directions (all fitted on TRAIN-construction data at block k, target-subject site):
  shift    within-pair mean difference on the ORIGINAL train stories (as in sx_interv)
  order    mention-order direction on the original train stories
  recency  separate counterbalanced TRAIN set: recency-challenge-style stories from train constructions,
           predicates rotated by 3 (so no story equals a challenge item); direction = mean over labels of
           [mean(target_is_last=1) - mean(target_is_last=0)], construction-equal weights
Evaluation: ORIGINAL dev stories and recency-challenge DEV stories (never used for fitting).
Ops per story (fixed batch, row 0 clean): ablate:{shift,recency,order}, dirpatch:shift (partner donor),
  rotated:{shift,recency,order}/j (size-matched to each learned ablation; 100/50/50 draws), steer:recency:+-1.
Outcomes on the SAME edited forward: frozen B30 readout and diff/same answer logits.
Output: results/<run>/recint/<model>_<prompt>_B<k>/{rows.csv.gz, dirs.json, summary.json}

  python -I sx_recint.py --model granite2b --prompt zeroshot --block 13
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

import shiftlib as S  # noqa: E402
from build_stimuli import C as CONS  # noqa: E402
from sx_effects import hboot  # noqa: E402
from sx_probes import FrozenReadout, order_dir, pair_stats, within_pair_dir  # noqa: E402
from sx_recency import build as build_challenge  # noqa: E402

N_ROT = {"shift": 100, "recency": 50, "order": 50}


def build_recency_train(orig):
    tr = orig[orig.split == "train"]
    ch = build_challenge(tr)
    # rotate predicates so no story coincides with a challenge item
    out = []
    for r in ch.itertuples():
        c = CONS[r.construction]
        i = int(r.pair_id.split("_i")[1].split("_")[0])
        pred = c["p"][(i + 3) % len(c["p"])]
        d = r._asdict()
        d.pop("Index")
        d["target"] = c["target"].format(T=r.target_name, p=pred)
        d["pair_id"] = r.pair_id.replace("RC_", "RT_")
        d["story_id"] = d["pair_id"] + "|" + r.condition
        out.append(d)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="granite2b", choices=list(S.MODELS))
    ap.add_argument("--prompt", default="zeroshot", choices=S.PROMPTS)
    ap.add_argument("--block", type=int, default=13)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    out = S.RUN / "recint" / f"{a.model}_{a.prompt}_B{a.block}"
    out.mkdir(parents=True, exist_ok=True)
    tok = S.load_tok(a.model)
    model = S.load_model(a.model)
    k = a.block
    audit = json.loads((S.RUN / "audit" / a.model / "audit.json").read_text())
    yes, no = audit["yes_id"], audit["no_id"]
    ro = FrozenReadout.load(S.RUN / "probes" / f"{a.model}_{a.prompt}" / "readout.npz")
    rc = torch.tensor(ro.coef / ro.scale, device="cuda", dtype=torch.float64)
    roff = float(ro.intercept - (ro.mean / ro.scale) @ ro.coef)

    orig = S.load_trainside()
    # ---- directions
    src = S.RUN / "acts" / f"{a.model}_{a.prompt}"
    meta = json.loads((src / "meta.json").read_text())
    A = np.load(src / "acts.npy", mmap_mode="r")
    idx = pd.read_csv(src / "index.csv", keep_default_na=False)
    idx["row"] = np.arange(len(idx))
    X = np.asarray(A[:, meta["sites"].index("pos_subject"), k], np.float64)
    tr = idx[idx.split == "train"]
    u_shift, _ = within_pair_dir(X, tr)
    u_order, _ = order_dir(X, tr)
    mu = X[tr.row].mean(0)
    rt = build_recency_train(orig)
    S.write_csv(out / "recency_train_stimuli.csv", rt)
    Pt, _, idt = S.positions(tok, rt, a.prompt, "diff")
    H = np.zeros((len(rt), X.shape[1]))
    for i in range(len(rt)):
        e = int(Pt.at[i, "pos_target_end"])
        st = S.forward_states(model, torch.tensor([idt[i][: e + 1]], device="cuda"), upto=k)["states"][k, 0]
        H[i] = st[int(Pt.at[i, "pos_subject"])].float().cpu().numpy()
    parts = []
    for c, g in rt.groupby("construction"):
        dl = [H[g.index[(g.label == lab) & (g.target_is_last == 1)]].mean(0) - H[g.index[(g.label == lab) & (g.target_is_last == 0)]].mean(0)
              for lab in (0, 1)]
        parts.append(np.mean(dl, 0))
    u_rec = np.mean(parts, 0)
    u_rec /= np.linalg.norm(u_rec)
    mu_rec = H.mean(0)
    dirs = {"shift": u_shift, "recency": u_rec, "order": u_order}
    cos = {f"{x}|{y}": float(dirs[x] @ dirs[y]) for x in dirs for y in dirs if x < y}
    # held-out validity of the recency direction on the challenge DEV (score only, no fitting)
    S.write_json(out / "dirs.json", dict(block=k, cos=cos, recency_train_n=len(rt)))

    # ---- evaluation stimuli
    ch = build_challenge(orig)
    ev = pd.concat([orig[orig.split == "dev"].assign(eval_set="orig_dev", shift_target_is_last=1),
                    ch[ch.split == "dev"].assign(eval_set="recency_dev")], ignore_index=True)
    pos = {q: S.positions(tok, ev, a.prompt, q) for q in S.PRIMARY_Q}
    rng = np.random.default_rng(S.SEEDS["controls"] + 7)
    T = lambda x: torch.tensor(x, device="cuda", dtype=torch.float32)
    mus = {n: float(d @ (mu_rec if n == "recency" else mu)) for n, d in dirs.items()}
    Ut = {n: T(d) for n, d in dirs.items()}
    rand = {n: [T(v / np.linalg.norm(v)) for v in rng.normal(size=(N_ROT[n], X.shape[1]))] for n in dirs}
    sig_rec = float(((H - mu_rec) @ u_rec).std())
    ops = []
    for n in dirs:
        u_, m_ = Ut[n], mus[n]
        ops.append((f"ablate:{n}", 0, lambda h, g, u_=u_, m_=m_: h - u_ * (h @ u_ - m_)))
        for j, r in enumerate(rand[n]):
            ops.append((f"rotated:{n}", j, lambda h, g, u_=u_, m_=m_, r=r: h - r * (h @ u_ - m_)))
    ops.append(("dirpatch:shift", 0, lambda h, g: h + Ut["shift"] * ((g - h) @ Ut["shift"])))
    for al in (-1, 1):
        ops.append(("steer:recency", al, lambda h, g, al=al: h + al * sig_rec * Ut["recency"]))
    partner = {}
    for pid, g in ev.groupby("pair_id"):
        i, j = g.index
        partner[i], partner[j] = j, i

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
    done = set()
    if part.exists():
        done = {json.loads(l)["story_id"] for l in part.read_text().splitlines() if l.strip()}
    fh = open(part, "a")
    t0 = time.time()
    per = a.batch - 1
    for n, (i, r) in enumerate(ev.iterrows()):
        if r.story_id in done:
            continue
        recs = []
        for q in S.PRIMARY_Q:
            P, _, ids_all = pos[q]
            ids = torch.tensor([ids_all[i]], device="cuda")
            p_r, end = int(P.at[i, "pos_subject"]), int(P.at[i, "pos_target_end"])
            h = S.forward_states(model, ids, upto=k)["states"][k, 0, p_r].float()
            jp = partner[i]
            g = S.forward_states(model, torch.tensor([ids_all[jp]], device="cuda"), upto=k)["states"][k, 0, int(P.at[jp, "pos_subject"])].float()
            for bi, b in enumerate(range(0, len(ops), per)):
                chunk = [("clean", bi, None)] + ops[b: b + per]
                items = [(row, k, p_r, lambda _x, hv=fn(h, g): hv) for row, (op, j, fn) in enumerate(chunk) if fn is not None]
                rr, rd = run(ids.expand(a.batch, -1), items, end)
                for row, (op, j, fn) in enumerate(chunk):
                    recs.append(dict(story_id=r.story_id, pair_id=r.pair_id, construction=r.construction, eval_set=r.eval_set,
                                     shift_target_is_last=int(r.shift_target_is_last), condition=r.condition, label=int(r.label),
                                     question=q, op=op, j=j, batch=bi, r=float(rr[row]), r_cb=float(rr[0]),
                                     readout=float(rd[row]), readout_cb=float(rd[0])))
        for x in recs:
            fh.write(json.dumps(x) + "\n")
        fh.flush()
        if (n + 1) % 24 == 0:
            el = time.time() - t0
            print(f"  {n + 1}/{len(ev)} {el / 60:.1f} min", flush=True)
    fh.close()
    R = pd.DataFrame([json.loads(l) for l in part.read_text().splitlines() if l.strip()])
    R.to_csv(out / "rows.csv.gz", index=False, compression="gzip")
    # ---- analysis (batch-adjusted, like sx_effects)
    from sx_effects import batch_adjust
    R = batch_adjust(R.assign(split="dev"))
    summ = dict(model=a.model, prompt=a.prompt, block=k, cos=cos, env=S.env_info(), results={})
    key = ["construction", "pair_id"]
    for (es, sub), E in [((es, "all"), g) for es, g in R.groupby("eval_set")] + \
                        [((es, f"stl={v}"), g) for (es, v), g in R.groupby(["eval_set", "shift_target_is_last"]) if es == "recency_dev"]:
        for endpoint in ("readout", "diff", "same"):
            d = E[E.question == ("diff" if endpoint == "readout" else endpoint)].copy()
            d["s"] = d.readout if endpoint == "readout" else (1 if endpoint == "diff" else -1) * d.r
            w = d.pivot_table(index=key + ["op", "j"], columns="condition", values="s")
            G = (w["shift"] - w["no_shift"]).rename("G").reset_index()
            clean = G[G.op == "clean"].set_index(key).G
            res = dict(clean_G=hboot(clean, n=2000))
            for nme in dirs:
                Al = clean - G[G.op == f"ablate:{nme}"].set_index(key).G
                gr = G[G.op == f"rotated:{nme}"].copy()
                gr["A"] = clean.reindex(gr.set_index(key).index).to_numpy() - gr.G.to_numpy()
                Ar = gr.groupby(key).A.mean()
                res[f"A_{nme}"] = hboot(Al, n=2000)
                res[f"D_{nme}_vs_rotated"] = hboot(Al - Ar, n=2000)
            dp = d[d.op == "dirpatch:shift"].set_index("story_id").s
            base = d[d.op == "clean"].set_index("story_id").s
            tdon = d[d.op == "dirpatch:shift"].set_index("story_id").condition.map({"shift": -1, "no_shift": 1})
            res["dirpatch_shift_P_mean"] = float((tdon * (dp - base.reindex(dp.index))).mean())
            st = d[d.op == "steer:recency"].copy()
            st["ds"] = st.s.to_numpy() - base.reindex(st.story_id).to_numpy()
            res["steer_recency_delta_s"] = st.groupby("j").ds.mean().to_dict()
            summ["results"][f"{es}|{sub}|{endpoint}"] = res
    S.write_json(out / "summary.json", summ)
    for k_, v in summ["results"].items():
        print(k_, "clean", round(v["clean_G"]["est"], 2), {n: (round(v[f"D_{n}_vs_rotated"]["est"], 2),
              [round(x, 2) for x in v[f"D_{n}_vs_rotated"]["ci95"]]) for n in dirs})


if __name__ == "__main__":
    main()
