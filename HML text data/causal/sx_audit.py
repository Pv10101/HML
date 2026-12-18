"""Stage `audit` (per model): prompts, token alignment, answer ids, layer mapping, numerical checks.

Writes results/<run>/audit/<model>/{audit.json, positions_<prompt>.csv, alignment_<prompt>.csv,
rendered_examples.txt, numerics.csv}. Train/dev only. Never opens the sealed CSV.

  python -I sx_audit.py --model granite2b
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import shiftlib as S  # noqa: E402
from prompts import QUESTIONS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--cpu-only", action="store_true", help="tokenizer checks only")
    a = ap.parse_args()
    out = S.RUN / "audit" / a.model
    out.mkdir(parents=True, exist_ok=True)
    tok = S.load_tok(a.model)
    df = S.load_trainside()
    rep = dict(model=S.MODELS[a.model], env=S.env_info(), checks={}, notes=[])
    chk = rep["checks"]

    # ---------------- 1. templates, date pinning, system handling
    r0 = df.iloc[0].to_dict()
    ex = []
    for pc in S.PROMPTS:
        t1, t2 = S.render(tok, r0, "diff", pc), S.render(tok, r0, "diff", pc)
        chk[f"render_deterministic_{pc}"] = t1 == t2
        ex.append(f"===== {pc} / diff =====\n{t1}")
    ex.append("===== zeroshot / diff + answer Yes =====\n" + S.render(tok, r0, "diff", "zeroshot", answer="Yes"))
    S.atomic_write(out / "rendered_examples.txt", "\n\n".join(ex))
    rep["template_note"] = S._TEMPLATE_NOTES.get(tok.name_or_path, "system role accepted")
    import re
    dates = re.findall(r"(?:Today|Date)[^\n]{0,40}", t1)
    rep["date_strings_in_prompt"] = dates

    # ---------------- 2. positions & alignment per prompt condition
    cover = {}
    for pc in S.PROMPTS:
        P, D, ids = S.positions(tok, df, pc, "diff")
        # prefix through target clause must be identical across all five questions
        same_prefix = True
        for q in QUESTIONS:
            if q == "diff":
                continue
            Pq, _, _ = S.positions(tok, df.iloc[:24], pc, q)
            same_prefix &= bool((Pq.prefix_sha.values == P.prefix_sha.values[:24]).all())
        chk[f"prefix_question_independent_{pc}"] = same_prefix
        S.write_csv(out / f"positions_{pc}.csv", pd.concat([df[["story_id", "pair_id", "construction", "split",
                                                               "condition"]], P], axis=1))
        S.write_csv(out / f"alignment_{pc}.csv", D)
        cover[pc] = dict(pairs=len(D), aligned=int(D.aligned.sum()),
                         by_split=D.groupby("split").aligned.agg(["sum", "count"]).to_dict("index"),
                         subject_pieces=P.subject_pieces.value_counts().to_dict(),
                         subject_tok_clean=float(P.subject_tok_clean.mean()),
                         target_end_tokens=P.target_end_tok_text.value_counts().head(8).to_dict(),
                         misaligned=D.loc[~D.aligned, "pair_id"].tolist())
    rep["coverage"] = cover
    demo = S.fewshot_demo_pairs(df)
    rep["fewshot_demo_pairs_in_train"] = demo

    # ---------------- 3. answer ids (context dependent)
    ans = {}
    for pc in S.PROMPTS:
        for q in QUESTIONS:
            firsts = {}
            for r in df.sample(16, random_state=S.SEEDS["ordering"]).itertuples():
                A = S.answer_ids(tok, r._asdict(), q, pc)
                firsts.setdefault("Yes", set()).add(A["Yes"]["first"])
                firsts.setdefault("No", set()).add(A["No"]["first"])
                multi = A["Yes"]["multi"] or A["No"]["multi"]
            ans[f"{pc}/{q}"] = dict(yes=sorted(firsts["Yes"]), no=sorted(firsts["No"]), multi=multi,
                                    yes_tok=[tok.decode([t]) for t in firsts["Yes"]],
                                    no_tok=[tok.decode([t]) for t in firsts["No"]],
                                    decoded_yes_answer=A["Yes"]["decoded"])
    rep["answer_ids"] = ans
    ys = {v["yes"][0] for v in ans.values()} if all(len(v["yes"]) == 1 for v in ans.values()) else None
    ns = {v["no"][0] for v in ans.values()} if all(len(v["no"]) == 1 for v in ans.values()) else None
    chk["answer_ids_constant"] = bool(ys and ns and len(ys) == 1 and len(ns) == 1)
    chk["answer_single_token"] = not any(v["multi"] for v in ans.values())
    naive = (tok.encode("Yes", add_special_tokens=False)[0], tok.encode("No", add_special_tokens=False)[0])
    rep["naive_ids_old_code"] = dict(yes=naive[0], no=naive[1], match_context=bool(ys and naive[0] in ys and naive[1] in ns))
    if chk["answer_ids_constant"]:
        rep["yes_id"], rep["no_id"] = ys.pop(), ns.pop()

    if a.cpu_only or not torch.cuda.is_available():
        S.write_json(out / "audit.json", rep)
        print("cpu-only audit written", out)
        return

    # ---------------- 4. layer mapping + numerical checks on GPU
    model = S.load_model(a.model)
    L = S.n_blocks(model)
    rep["blocks"] = L
    rep["endpoints"] = dict(readout=S.depth(L, .75), alt50=S.depth(L, .5), anchor=S.depth(L, .25))
    yes, no = rep["yes_id"], rep["no_id"]
    num = []
    P, D, ids_all = S.positions(tok, df, "zeroshot", "diff")
    dev = torch.device("cuda")
    # two train pairs per construction, plus dev constructions
    pick = (df[df.pair_id.isin(D[D.aligned].pair_id)].groupby("construction").pair_id.unique()
            .apply(lambda x: list(x[:2])).sum())
    E_ties, B1_diff = [], []
    for pid in pick:
        i, j = df.index[df.pair_id == pid]
        ia = torch.tensor([ids_all[i]], device=dev)
        ib = torch.tensor([ids_all[j]], device=dev)
        fa, fb = S.forward_states(model, ia, need_logits=True), S.forward_states(model, ib, need_logits=True)
        ps = int(P.at[i, "pos_subject"])
        E_ties.append(float((fa["states"][0, 0, ps] - fb["states"][0, 0, ps]).abs().max()))
        B1_diff.append(float((fa["states"][1, 0, ps] - fb["states"][1, 0, ps]).float().norm()))
        # head logits vs model logits
        ref = model(input_ids=ia, use_cache=False).logits[0, -1].float()
        num.append(dict(check="head_fp32_vs_model_logits", pair=pid,
                        err=float((fa["logits"][0] - ref).abs().max()), scale=float(ref.abs().max())))
        r, ly, ln, m = S.yn_scores(fa["logits"][0], yes, no)
        num.append(dict(check="logp_diff_equals_logit_diff", pair=pid, err=float((ly - ln - r).abs()), scale=1.0))
        # identity edit & zero-strength steering
        for k in (1, L // 2, L):
            with S.Edit(model, {k: lambda h: h.clone()}):
                o = S.forward_states(model, ia, need_logits=True)["logits"][0]
            num.append(dict(check=f"identity_edit_B{k}", pair=pid, err=float((o - fa["logits"][0]).abs().max()), scale=1.0))
            with S.Edit(model, {k: lambda h: h + 0.0 * h}):
                o = S.forward_states(model, ia, need_logits=True)["logits"][0]
            num.append(dict(check=f"zero_steer_B{k}", pair=pid, err=float((o - fa["logits"][0]).abs().max()), scale=1.0))
        # final position after BL replaced by donor -> donor logits
        donor_last = fb["states"][L, 0, -1].clone()

        def put_last(h, v=donor_last):
            h = h.clone(); h[:, -1] = v; return h
        with S.Edit(model, {L: put_last}):
            o = S.forward_states(model, ia, need_logits=True)["logits"][0]
        num.append(dict(check="final_pos_after_BL_gives_donor", pair=pid, err=float((o - fb["logits"][0]).abs().max()),
                        scale=float(fb["logits"][0].abs().max())))
        # nonfinal story token after BL cannot change final score
        def put_subj(h, v=fb["states"][L, 0, ps].clone()):
            h = h.clone(); h[:, ps] = v; return h
        with S.Edit(model, {L: put_subj}):
            o = S.forward_states(model, ia, need_logits=True)["logits"][0]
        num.append(dict(check="nonfinal_after_BL_no_effect", pair=pid, err=float((o - fa["logits"][0]).abs().max()), scale=1.0))
        # future-position patch cannot change an earlier readout (subject patch, read at prior_end)
        pe = int(P.at[i, "pos_prior_end"])
        def put_mid(h, v=fb["states"][L // 2, 0, ps].clone()):
            h = h.clone(); h[:, ps] = v; return h
        with S.Edit(model, {L // 2: put_mid}):
            st = S.forward_states(model, ia)["states"]
        num.append(dict(check="future_patch_no_effect_on_earlier", pair=pid,
                        err=float((st[:, 0, pe] - fa["states"][:, 0, pe]).abs().max()), scale=1.0))
        # nonzero effect: same subject patch must move the final score
        with S.Edit(model, {L // 2: put_mid}):
            o = S.forward_states(model, ia, need_logits=True)["logits"][0]
        num.append(dict(check="subject_patch_nonzero_effect", pair=pid,
                        err=float(((o[yes] - o[no]) - (fa["logits"][0][yes] - fa["logits"][0][no])).abs()), scale=1.0))
        # batched (B=3, same length) == single
        bat = S.forward_states(model, torch.cat([ia, ia, ia]), need_logits=True)["logits"]
        num.append(dict(check="batched_vs_single", pair=pid, err=float((bat - fa["logits"][0]).abs().max()),
                        scale=float(fa["logits"][0].abs().max())))
    N = pd.DataFrame(num)
    S.write_csv(out / "numerics.csv", N)
    agg = N.groupby("check").agg(max_err=("err", "max"), max_scale=("scale", "max")).reset_index()
    rep["numerics"] = agg.to_dict("records")
    rep["layer_mapping"] = dict(
        convention="states[0]=E (embed_tokens output), states[k]=output of model.model.layers[k-1], norm=model.model.norm",
        old_probe_check_index="old 'layer L' = B(L+1)",
        E_subject_max_abs_diff_across_pair=max(E_ties),
        B1_subject_norm_diff_across_pair=dict(min=min(B1_diff), median=float(np.median(B1_diff))))
    chk["E_identical_at_subject"] = max(E_ties) == 0.0
    tol = {"identity_edit": 0, "zero_steer": 0, "nonfinal_after_BL_no_effect": 0,
           "future_patch_no_effect_on_earlier": 0, "logp_diff_equals_logit_diff": 1e-6}
    for rec in rep["numerics"]:
        c = rec["check"]
        for k, t in tol.items():
            if c.startswith(k):
                chk[c] = rec["max_err"] <= t
        if c == "final_pos_after_BL_gives_donor":
            chk[c] = rec["max_err"] <= 1e-3 * max(1, rec["max_scale"])
        if c == "subject_patch_nonzero_effect":
            chk[c] = N[N.check == c].err.min() > 0
    rep["all_checks_pass"] = all(bool(v) for v in chk.values())
    S.write_json(out / "audit.json", rep)
    print(pd.Series(chk).to_string())
    print(agg.to_string())
    print("wrote", out)


if __name__ == "__main__":
    main()
