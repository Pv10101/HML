"""Exploratory: previous-subject retrieval diagnostic (per model; zero-shot style framing; DEV stories).

Context variants built from each original dev story (no fitting; nothing here is a gate):
  V1 prev_alone       prior clause only, no target clause
  V2 both             original prior + target clause (no_shift = same subject, shift = different subject)
  V3 neutral          prior + neutral sentence ("The room was quiet for a moment.") + target
  V4 distractor       prior + "{D} watched from across the room." + target (3 candidates)
  V5 other_first      "{non-subject} arrived early. " + prior + target   (first mention = non-subject)
  V6 subject_first    "{prior subject} arrived early. " + prior + target (first mention = prior subject)
Question styles: pos (positional: 'immediately preceding clause' / 'first sentence of the narrative
context' / 'this sentence') and quoted ('the sentence "<prior>"'); plus a current-subject question
('the target clause') in V2-V4.  Candidates listed in every cyclic order; teacher-forced full-name
log-probs (sx_diag.seq_logprob).  Metrics: accuracy (argmax correct), margin (correct - best wrong),
picks_current (argmax = target subject when that is wrong), candidate-order sensitivity.
Output: results/<run>/retrieval/<model>/{rows.csv, summary.json}

  python -I sx_retrieval.py --model granite2b
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402

import shiftlib as S  # noqa: E402
import sx_diag as DG  # noqa: E402

NEUTRAL = "The room was quiet for a moment."
DISTRACT = ["Owen", "Mia", "Hugo", "Ella"]


def frame(context, target, question, instruction):
    s = f"Narrative context so far:\n\"{context}\"\n\n"
    if target is not None:
        s += f"Target clause (the very next clause):\n\"{target}\"\n\n"
    return s + f"Situation dimension: Character\nQuestion: {question}\n{instruction}"


def variants(r):
    nonsubj = ({r.target_name, r.other} - {r.prior_subject}).pop()
    d = next(x for x in DISTRACT if x not in (r.target_name, r.other))
    prior = (r.setup + " " + r.prior).strip() if isinstance(r.setup, str) else r.prior
    q_quoted = f"Who is the subject of the sentence \"{r.prior}\"?"
    prev = "Who is the subject of the immediately preceding clause?"
    first = "Who is the subject of the first sentence of the narrative context?"
    curr = ("curr", "Who is the subject of the target clause?", r.target_name)
    two = [r.prior_subject, nonsubj]
    out = [("V1_prev_alone", prior, None, [("pos", "Who is the subject of this sentence?", r.prior_subject),
                                           ("quoted", q_quoted, r.prior_subject)], two),
           ("V2_both", prior, r.target, [("pos", prev, r.prior_subject), ("quoted", q_quoted, r.prior_subject), curr], two),
           ("V3_neutral", prior + " " + NEUTRAL, r.target, [("pos", first, r.prior_subject),
                                                            ("quoted", q_quoted, r.prior_subject), curr], two),
           ("V4_distractor", prior + f" {d} watched from across the room.", r.target,
            [("pos", first, r.prior_subject), ("quoted", q_quoted, r.prior_subject), curr], two + [d]),
           ("V5_other_first", f"{nonsubj} arrived early. " + prior, r.target, [("pos", prev, r.prior_subject),
                                                                             ("quoted", q_quoted, r.prior_subject)], two),
           ("V6_subject_first", f"{r.prior_subject} arrived early. " + prior, r.target,
            [("pos", prev, r.prior_subject), ("quoted", q_quoted, r.prior_subject)], two)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()
    out = S.RUN / "retrieval" / a.model
    out.mkdir(parents=True, exist_ok=True)
    tok = S.load_tok(a.model)
    model = S.load_model(a.model)
    model._tok = tok
    df = S.load_trainside()
    df = df[df.split == a.split].reset_index(drop=True)
    part = out / "rows.partial.jsonl"
    done = set()
    if part.exists():
        done = {json.loads(l)["story_id"] for l in part.read_text().splitlines() if l.strip()}
    fh = open(part, "a")
    for i, r in df.iterrows():
        if r.story_id in done:
            continue
        recs = []
        for vname, ctx, tgt, qs, cands in variants(r):
            for style, qtext, correct in qs:
                cset = cands if style != "curr" else [r.target_name, ({r.target_name, r.other} - {r.target_name}).pop()]
                cset = cset if correct in cset else cset + [correct]
                for o in range(len(cset)):
                    order = cset[o:] + cset[:o]
                    instr = "Answer with the name only: " + (" or ".join(order) if len(order) == 2 else
                                                             ", ".join(order[:-1]) + " or " + order[-1]) + "."
                    user = frame(ctx, tgt, qtext, instr)
                    pt = DG.chat(tok, user, kind="name")
                    DG.ptxt_user[pt] = user
                    lps = {c: DG.seq_logprob(model, tok, pt, c)[0] for c in cset}
                    best_wrong = max((c for c in cset if c != correct), key=lps.get)
                    pick = max(cset, key=lps.get)
                    recs.append(dict(story_id=r.story_id, pair_id=r.pair_id, construction=r.construction,
                                     condition=r.condition, variant=vname, style=style, cand_order=o,
                                     first_listed_correct=int(order[0] == correct), n_cand=len(cset), correct=correct,
                                     target_subject=r.target_name, pick=pick, acc=int(pick == correct),
                                     picks_current=int(pick == r.target_name and correct != r.target_name),
                                     margin=lps[correct] - lps[best_wrong],
                                     margin_vs_current=(lps[correct] - lps[r.target_name]) if r.target_name != correct and r.target_name in lps else None,
                                     **{f"lp_{k}": v for k, v in zip(("c0", "c1", "c2"), [lps[c] for c in cset])}))
        for x in recs:
            fh.write(json.dumps(x) + "\n")
        fh.flush()
        if i % 24 == 0:
            print(f"  {i}/{len(df)}", flush=True)
    fh.close()
    R = pd.DataFrame([json.loads(l) for l in part.read_text().splitlines() if l.strip()])
    S.write_csv(out / "rows.csv", R)
    g = R.groupby(["variant", "style", "condition"])
    T = g.agg(acc=("acc", "mean"), margin=("margin", "mean"), picks_current=("picks_current", "mean"), n=("acc", "size")).reset_index()
    sens = R.groupby(["variant", "style", "condition", "first_listed_correct"]).acc.mean().unstack()
    T = T.merge((sens[1] - sens[0]).rename("acc_first_listed_minus_not").reset_index(), on=["variant", "style", "condition"])
    S.write_csv(out / "table.csv", T)
    S.write_json(out / "summary.json", dict(model=a.model, split=a.split, n_stories=len(df), env=S.env_info(),
                                            table=T.to_dict("records")))
    print(T.round(2).to_string())


if __name__ == "__main__":
    main()
