"""Stage `patch` (per model x prompt x outcome): whole-state donor patching sweep, train+dev.

Donor and recipient are the two stories of a matched pair (opposite labels), aligned by ROLE:
the donor's vector at its own site position replaces the recipient's vector at the recipient's
position for that site. Every row carries `length_mismatch` / `token_aligned` flags.

--outcome readout   Study B. Endpoint = frozen readout (probes/<m>_<p>/readout.npz) at its block,
                    last target-clause token. Sites strictly before that token; blocks strictly
                    before the readout block. Forward stops after the readout block.
--outcome behavior  Study A. Signed Yes-No logit difference at the final prompt position, for the
                    two co-primary wordings. Sites include question cue and final position; blocks 1..L.
                    The final-position patch after BL must reproduce donor logits (checked per pair).

Effect per row: P = t_donor * (s_edited - s_clean), t_donor = +1 if the donor is the shift story.
Outputs: results/<run>/effects/patch_<outcome>_<model>_<prompt>/{rows.parquet|csv, checks.csv, meta.json}

  python -I sx_patch.py --model granite2b --prompt zeroshot --outcome readout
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
from sx_probes import FrozenReadout  # noqa: E402

PRE_SITES = ["pos_prior_subject", "pos_other", "pos_target_name_poss", "pos_prior_end", "pos_pre_target",
             "pos_subject", "pos_subject_next"]
Q_SITES = ["pos_target_end", "pos_question_start", "pos_final"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--prompt", required=True, choices=S.PROMPTS)
    ap.add_argument("--outcome", required=True, choices=["readout", "behavior"])
    ap.add_argument("--batch", type=int, default=0, help="fixed batch shape; 0 = 32 zero-shot, 8 four-shot")
    ap.add_argument("--limit", type=int, default=0, help="smoke: first N pairs")
    a = ap.parse_args()
    a.batch = a.batch or (32 if a.prompt == "zeroshot" else 8)
    tag = f"patch_{a.outcome}_{a.model}_{a.prompt}" + ("_smoke" if a.limit else "")
    out = S.RUN / "effects" / tag
    out.mkdir(parents=True, exist_ok=True)
    tok = S.load_tok(a.model)
    df = S.load_trainside()
    model = S.load_model(a.model)
    L = S.n_blocks(model)
    audit = json.loads((S.RUN / "audit" / a.model / "audit.json").read_text())
    yes, no = audit["yes_id"], audit["no_id"]

    if a.outcome == "readout":
        ro = FrozenReadout.load(S.RUN / "probes" / f"{a.model}_{a.prompt}" / "readout.npz")
        kR = ro.block
        coef = torch.tensor(ro.coef / ro.scale, device="cuda", dtype=torch.float64)
        off = float(ro.intercept - (ro.mean / ro.scale) @ ro.coef)
        oof = {}
        for f in sorted((S.RUN / "probes" / f"{a.model}_{a.prompt}" / "oof").glob("*.npz")):
            r_c = FrozenReadout.load(f)
            oof[f.stem] = (torch.tensor(r_c.coef / r_c.scale, device="cuda", dtype=torch.float64),
                           float(r_c.intercept - (r_c.mean / r_c.scale) @ r_c.coef))
        questions = ["diff"]  # prefix is question-independent; one rendering suffices
        sites, blocks_ = PRE_SITES, list(range(1, kR))
    else:
        questions = list(S.PRIMARY_Q)
        sites, blocks_ = PRE_SITES + Q_SITES, list(range(1, L + 1))

    pos = {q: S.positions(tok, df, a.prompt, q) for q in questions}
    pairs = list(df.pair_id.unique())[: a.limit or None]
    rows, checks, clean_rows = [], [], []
    part = out / "rows.partial.csv"
    done = set()
    if part.exists():
        prev = pd.read_csv(part)
        done = set(zip(prev.pair_id, prev.question, prev.recipient_condition))
        rows = prev.to_dict("records")
    t0 = time.time()

    def score(ids_b, edits, q, end, cons=None):
        """Batch forward with RowEdit; returns per-row score (readout log-odds or signed logit).
        Readout mode returns (frozen, out-of-fold) scores; oof is NaN outside train."""
        if a.outcome == "readout":
            with S.RowEdit(model, edits):
                st = S.forward_states(model, ids_b[:, : end + 1], upto=kR)["states"]
            h = st[kR, :, end].double()
            fz = (h @ coef + off).cpu().numpy()
            if cons in oof:
                w, b0 = oof[cons]
                return np.stack([fz, (h @ w + b0).cpu().numpy()], 1)
            return np.stack([fz, np.full_like(fz, np.nan)], 1)
        with S.RowEdit(model, edits):
            lg = S.forward_states(model, ids_b, need_logits=True)["logits"]
        sb = (S.polarity(q) * (lg[:, yes] - lg[:, no])).double().cpu().numpy()
        return np.stack([sb, np.full_like(sb, np.nan)], 1)

    for n, pid in enumerate(pairs):
        g = df[df.pair_id == pid]
        for q in questions:
            P, D, ids_all = pos[q]
            flag = D.set_index("pair_id").loc[pid]
            for rec_i, don_i in ((g.index[0], g.index[1]), (g.index[1], g.index[0])):
                rcond = df.at[rec_i, "condition"]
                cons = df.at[rec_i, "construction"] if df.at[rec_i, "split"] == "train" else None
                if (pid, q, rcond) in done:
                    continue
                t_don = 1 if df.at[don_i, "condition"] == "shift" else -1
                ids_r = torch.tensor([ids_all[rec_i]], device="cuda")
                ids_d = torch.tensor([ids_all[don_i]], device="cuda")
                end = int(P.at[rec_i, "pos_target_end"])
                Dst = S.forward_states(model, ids_d)["states"][:, 0]  # [L+1, T, d] donor
                clean, clean_oof = score(ids_r, [], q, end, cons)[0]
                donor_clean, donor_oof = score(ids_d, [], q, int(P.at[don_i, "pos_target_end"]), cons)[0]
                donor_clean_batch = float(score(ids_d.expand(a.batch, -1), [], q, int(P.at[don_i, "pos_target_end"]), cons)[0][0])
                jobs = [(s, k) for s in sites for k in blocks_]
                # Fixed-shape batches: row 0 = unedited recipient, rows 1.. = edits, padding = unedited.
                # bf16 kernels differ by batch shape (audit: up to ~0.7 nats), so every effect is taken
                # against the clean row of its own batch.
                per = a.batch - 1
                vals = []
                for b in range(0, len(jobs), per):
                    chunk = jobs[b: b + per]
                    edits = []
                    for row, (s, k) in enumerate(chunk, start=1):
                        pr, pd_ = int(P.at[rec_i, s]), int(P.at[don_i, s])
                        v = Dst[k, pd_].float().clone()
                        edits.append((row, k, pr, lambda h, v=v: v))
                    out_b = score(ids_r.expand(a.batch, -1), edits, q, end, cons)
                    vals += [(out_b[i], out_b[0]) for i in range(1, len(chunk) + 1)]
                    clean_rows.append(dict(pair_id=pid, question=q, recipient_condition=rcond, batch_start=b,
                                           s_clean_batch=float(out_b[0][0]), s_clean_bs1=float(clean)))
                for (s, k), (v, cb) in zip(jobs, vals):
                    rows.append(dict(pair_id=pid, construction=df.at[rec_i, "construction"], split=df.at[rec_i, "split"],
                                     order=df.at[rec_i, "order"], question=q, recipient_condition=rcond,
                                     site=s, block=k, s_clean=float(clean), s_clean_batch=float(cb[0]),
                                     s_donor=float(donor_clean), s_edit=float(v[0]),
                                     P=t_don * (float(v[0]) - float(cb[0])), P_oof=t_don * (float(v[1]) - float(cb[1])),
                                     s_clean_oof=float(clean_oof), s_donor_oof=float(donor_oof), length_mismatch=not bool(flag.equal_length),
                                     token_aligned=bool(flag.aligned)))
                if a.outcome == "behavior":
                    fin = [r for r in rows[-len(jobs):] if r["site"] == "pos_final" and r["block"] == L][0]
                    checks.append(dict(pair_id=pid, question=q, recipient_condition=rcond, check="final_BL_gives_donor",
                                       err=abs(fin["s_edit"] - donor_clean_batch), err_vs_bs1=abs(fin["s_edit"] - donor_clean)))
        if (n + 1) % 8 == 0:
            S.write_csv(part, pd.DataFrame(rows))
            el = time.time() - t0
            print(f"  pair {n + 1}/{len(pairs)} {el / 60:.1f} min (~{el / (n + 1) * (len(pairs) - n - 1) / 60:.0f} left)", flush=True)
    R = pd.DataFrame(rows)
    S.write_csv(out / "rows.csv", R)
    if checks:
        S.write_csv(out / "checks.csv", pd.DataFrame(checks))
    if clean_rows:
        S.write_csv(out / "clean_batch_diag.csv", pd.DataFrame(clean_rows))
    exp = len(pairs) * len(questions) * 2 * len(sites) * len(blocks_)
    S.write_json(out / "meta.json", dict(model=S.MODELS[a.model], prompt=a.prompt, outcome=a.outcome, blocks=L,
                                         readout_block=kR if a.outcome == "readout" else None, sites=sites,
                                         patched_blocks=[blocks_[0], blocks_[-1]], expected_rows=exp, rows=len(R),
                                         complete=len(R) == exp, env=S.env_info(),
                                         final_check_max_err=max((c["err"] for c in checks), default=None)))
    if part.exists() and len(R) == exp:
        part.unlink()
    summ = R.groupby(["split", "question", "site"]).P.mean().unstack("site").round(3)
    print(summ.to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
