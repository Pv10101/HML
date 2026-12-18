"""GPU, EXPLORATORY, PARSER-ONLY: Zacks (2009) natural transfer of frozen synthetic measurements.

Uses frozen eligibility from sx_zacks_annot.py (results/<run>/zacks/items.csv, hash in eligibility.json).
Per model (zero-shot frame, exactly the immediately preceding clause as context):
  behaviour  diff / same / team (CharacterNew wording) / goal (exploratory Goal wording) Yes-No scores;
             team_ctx3: team question with up to 3 preceding clauses (team-style window; separate)
  readout    frozen synthetic Study-B readout at the clause-end token (question-independent position)
  direction  frozen synthetic TRAIN mean-difference direction at the model's Study-B site block
             (subject = last subtoken of the parser subject span); projection pre/post ranges
  ablation   frozen edit h - u (u.h - mu_u) at the subject token vs 50 size-matched rotated controls
             (eligible items only; fixed batch shape, row 0 clean)
No natural label is used to fit anything.  Analysis: sx_zacks_report.py
Output: results/<run>/zacks/<model>/rows.csv.gz

  python -I sx_zacks.py --model granite2b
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

import prompts as PR  # noqa: E402
import shiftlib as S  # noqa: E402
from sx_interv import fit_dirs  # noqa: E402
from sx_probes import FrozenReadout  # noqa: E402

PR.QUESTIONS["goal_x"] = dict(dimension="Goal", polarity=+1, text=(
    "Does the target clause introduce a new goal, or a change in a character's goal, compared to the "
    "immediately preceding clause?"))
QS = ["diff", "same", "team", "goal_x"]
N_ROT = 50


def site_block(m):
    sel = S.RUN / "effects" / f"selection_readout_{m}_zeroshot.json"
    if sel.exists():
        s = json.loads(sel.read_text())
        if s["selected"].get("block") is not None:
            return int(s["selected"]["block"]), s["selected"].get("localization", "selected")
    L = {"granite2b": 40, "mistral7b": 32, "granite8b": 40}[m]
    return S.depth(L, .25), "anchor"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    zd = S.RUN / "zacks"
    out = zd / a.model
    out.mkdir(parents=True, exist_ok=True)
    I = pd.read_csv(zd / "items.csv", keep_default_na=False)
    el = json.loads((zd / "eligibility.json").read_text())
    assert S.sha256_bytes(I[["item", "inclusion"]].to_csv(index=False).encode()) == el["eligibility_sha256"], "eligibility changed"
    I = I[I.inclusion != "exclude"].reset_index(drop=True)
    k, kind = site_block(a.model)
    tok = S.load_tok(a.model)
    model = S.load_model(a.model)
    audit = json.loads((S.RUN / "audit" / a.model / "audit.json").read_text())
    yes, no = audit["yes_id"], audit["no_id"]
    ro = FrozenReadout.load(S.RUN / "probes" / f"{a.model}_zeroshot" / "readout.npz")
    rc = torch.tensor(ro.coef / ro.scale, device="cuda", dtype=torch.float64)
    roff = float(ro.intercept - (ro.mean / ro.scale) @ ro.coef)
    src = S.RUN / "acts" / f"{a.model}_zeroshot"
    meta = json.loads((src / "meta.json").read_text())
    A = np.load(src / "acts.npy", mmap_mode="r")
    idx = pd.read_csv(src / "index.csv", keep_default_na=False)
    idx["row"] = np.arange(len(idx))
    X = np.asarray(A[:, meta["sites"].index("pos_subject"), k], np.float64)
    F = fit_dirs(X, idx[idx.split == "train"], 1, X.shape[1])
    u_np = F["u"]
    mu_u = float(u_np @ F["mu"])
    syn_proj = X[idx[idx.split == "train"].row] @ u_np
    T = lambda x: torch.tensor(x, device="cuda", dtype=torch.float32)
    u = T(u_np)
    rng = np.random.default_rng(S.SEEDS["controls"] + 21)
    R_ = [T(v / np.linalg.norm(v)) for v in rng.normal(size=(N_ROT, X.shape[1]))]
    ops = [("ablate:learned", 0, lambda h: h - u * (h @ u - mu_u))] + \
          [("rotated", j, lambda h, r=r: h - r * (h @ u - mu_u)) for j, r in enumerate(R_)]

    def prompt_and_pos(r, q, ctx):
        row = dict(setup="", prior=ctx, target=r.target_text, other="")
        p = S.render(tok, row, q, "zeroshot")
        enc = tok(p, add_special_tokens=False, return_offsets_mapping=True)
        offs = enc["offset_mapping"]
        def tok_at(ci):
            for j, (s0, s1) in enumerate(offs):
                if s0 <= ci < s1:
                    return j
            raise ValueError(ci)
        key = 'Target clause (the very next clause):\n"'
        t0 = p.index(key) + len(key)
        pos = dict(end=tok_at(t0 + len(r.target_text) - 1))
        if r.subj_start >= 0:
            pos["subj"] = tok_at(t0 + int(r.subj_end) - 1)
            pos["subj_first"] = tok_at(t0 + int(r.subj_start))
        return enc["input_ids"], pos

    @torch.inference_mode()
    def run(ids, items, end, B):
        cap = {}
        def f(m, i, o):
            h = o[0] if isinstance(o, tuple) else o
            cap["h"] = h[:, end].double()
        hk = S.blocks(model)[ro.block - 1].register_forward_hook(f)
        try:
            with S.RowEdit(model, items):
                hs = model.model(input_ids=ids.expand(B, -1), use_cache=False).last_hidden_state[:, -1]
        finally:
            hk.remove()
        lg = S.head_logits(model, hs).double()
        lp = torch.log_softmax(lg, -1)
        return ((lg[:, yes] - lg[:, no]).cpu().numpy(), (cap["h"] @ rc + roff).cpu().numpy(),
                (lp[:, yes].exp() + lp[:, no].exp()).cpu().numpy())

    part = out / "rows.partial.jsonl"
    done = {json.loads(l)["item"] for l in part.read_text().splitlines() if l.strip()} if part.exists() else set()
    fh = open(part, "a")
    per = a.batch - 1
    t0 = time.time()
    for n, r in I.iterrows():
        if r["item"] in done:
            continue
        recs = []
        base = dict(item=r["item"], story=r.story, inclusion=r.inclusion, subj_type=r.subj_type)
        ids, pos = prompt_and_pos(r, "team", r.prev3_text)
        rr, rd, ms = run(torch.tensor([ids], device="cuda"), [], pos["end"], 1)
        recs.append(dict(base, question="team_ctx3", op="clean", j=0, batch=0, r=float(rr[0]), r_cb=float(rr[0]),
                         readout=float(rd[0]), readout_cb=float(rd[0]), mass=float(ms[0])))
        for q in QS:
            ids, pos = prompt_and_pos(r, q, r.prev_text)
            ids_t = torch.tensor([ids], device="cuda")
            if r.inclusion != "eligible":
                rr, rd, ms = run(ids_t, [], pos["end"], 1)
                recs.append(dict(base, question=q, op="clean", j=0, batch=0, r=float(rr[0]), r_cb=float(rr[0]),
                                 readout=float(rd[0]), readout_cb=float(rd[0]), mass=float(ms[0])))
                continue
            h = S.forward_states(model, ids_t, upto=k)["states"][k, 0, pos["subj"]].float()
            if q == "diff":
                base["proj_pre"] = float(h.double().cpu().numpy() @ u_np)
                base["proj_post"] = float(ops[0][2](h).double().cpu().numpy() @ u_np)
                base["subj_pieces"] = pos["subj"] - pos["subj_first"] + 1
            for bi, b in enumerate(range(0, len(ops), per)):
                chunk = [("clean", bi, None)] + ops[b: b + per]
                items = [(row, k, pos["subj"], lambda _x, hv=fn(h): hv) for row, (op, j, fn) in enumerate(chunk) if fn is not None]
                rr, rd, ms = run(ids_t, items, pos["end"], a.batch)
                for row, (op, j, fn) in enumerate(chunk):
                    recs.append(dict(base, question=q, op=op, j=j, batch=bi, r=float(rr[row]), r_cb=float(rr[0]),
                                     readout=float(rd[row]), readout_cb=float(rd[0]), mass=float(ms[row])))
        for x in recs:
            fh.write(json.dumps(x) + "\n")
        fh.flush()
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(I)} {(time.time() - t0) / 60:.1f} min", flush=True)
    fh.close()
    R = pd.DataFrame([json.loads(l) for l in part.read_text().splitlines() if l.strip()])
    R.to_csv(out / "rows.csv.gz", index=False, compression="gzip")
    S.write_json(out / "meta.json", dict(model=a.model, block=k, site_kind=kind, readout_block=ro.block, n_items=len(I),
                                         synthetic_train_proj=dict(min=float(syn_proj.min()), max=float(syn_proj.max()),
                                                                   mu_u=mu_u), parser_only=True, human_reviewed=False,
                                         env=S.env_info()))
    print("done", len(R))


if __name__ == "__main__":
    main()
