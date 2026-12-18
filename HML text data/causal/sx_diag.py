"""Stage `diag` (per model, zero-shot): bounded prompt/task diagnostics (pre-registered in LOG.md).

Same system message, context and target-clause framing as the screen. Only the question and the
answer instruction change. Train + dev.
  plain_diff / plain_same   plain-language wording, Yes/No             -> scorer route (separate run)
  ab_map1 / ab_map2         forced choice, mapping reversed:  map1 A=same,B=different ; map2 A=different,B=same
                            score = logit(label meaning 'different') - logit(label meaning 'same')
                            -> scorer via adapter: map1 as 'different' (yes:=different-label, no:=same-label),
                               map2 as 'same' (yes:=same-label, no:=different-label)
  recall_prev / recall_curr "Who is the subject of the ... clause?"  candidates in two orders;
                            teacher-forced full-name log-prob, correct minus alternative
Outputs: results/<run>/diag/<model>/{rows.csv, plain_dev.csv, ab_dev.csv, *_gate.json, summary.json}

  python -I sx_diag.py --model mistral7b
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import shiftlib as S  # noqa: E402
from prompts import SYSTEM, context_text  # noqa: E402

SCORER = Path(__file__).resolve().parents[2] / "score_shift_screen.py"
PLAIN = {"plain_diff": "Is the person who is the subject of the target clause different from the person who is the "
                       "subject of the previous clause?",
         "plain_same": "Is the person who is the subject of the target clause the same as the person who is the "
                       "subject of the previous clause?"}
AB = {"ab_map1": ("the same character as the subject of the immediately preceding clause",
                  "a different character from the subject of the immediately preceding clause"),
      "ab_map2": ("a different character from the subject of the immediately preceding clause",
                  "the same character as the subject of the immediately preceding clause")}


def frame(row, question, instruction):
    return (f"Narrative context so far:\n\"{context_text(row)}\"\n\n"
            f"Target clause (the very next clause):\n\"{row['target']}\"\n\n"
            f"Situation dimension: Character\nQuestion: {question}\n{instruction}")


SYS_ALT = {"yesno": SYSTEM,
           "ab": SYSTEM.replace("Reply with only Yes or No.", "Reply with only A or B."),
           "name": SYSTEM.replace("Reply with only Yes or No.", "Reply with only the name.")}
_sys_of = {}


def chat(tok, user, answer=None, kind=None):
    kind = kind or _sys_of.get(user, "yesno")
    _sys_of[user] = kind
    msgs = [{"role": "system", "content": SYS_ALT[kind]},
            {"role": "user", "content": user}]
    kw = dict(tokenize=False, date_string="26 Jul 2024")
    if answer is None:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, **kw)
    return tok.apply_chat_template(msgs + [{"role": "assistant", "content": answer}], add_generation_prompt=False, **kw)


def answer_tokens(tok, ptxt, ans):
    """Token ids of `ans` as the model would write it after the generation header (eos stripped)."""
    ftxt = chat(tok, ptxt_user[ptxt], ans)
    tail = ptxt[-24:]
    cont = ftxt[ftxt.rindex(tail) + len(tail):]
    p = S.encode(tok, ptxt)
    full = S.encode(tok, ptxt + cont)
    assert full[: len(p)] == p, "prompt not a prefix"
    rest = full[len(p):]
    out = []
    for t in rest:
        out.append(t)
        if ans in tok.decode(out):
            return out
    raise ValueError(f"answer {ans!r} not found in continuation {tok.decode(rest)!r}")


ptxt_user = {}


@torch.inference_mode()
def seq_logprob(model, tok, ptxt, ans):
    p = S.encode(tok, ptxt)
    a = answer_tokens(tok, ptxt, ans)
    ids = torch.tensor([p + a], device="cuda")
    hs = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, len(p) - 1: len(p) - 1 + len(a)]
    lp = torch.log_softmax(S.head_logits(model, hs).double(), -1)
    return float(lp[torch.arange(len(a)), torch.tensor(a, device="cuda")].sum()), len(a)


@torch.inference_mode()
def first_logits(model, ptxt):
    ids = torch.tensor([S.encode(model._tok, ptxt)], device="cuda")
    hs = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1]
    return S.head_logits(model, hs)[0]


def run_scorer(path):
    r = subprocess.run([sys.executable, "-I", str(SCORER), str(path)], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else {"error": r.stderr[-500:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    m = ap.parse_args().model
    out = S.RUN / "diag" / m
    out.mkdir(parents=True, exist_ok=True)
    tok = S.load_tok(m)
    model = S.load_model(m)
    model._tok = tok
    df = S.load_trainside()
    ids_of = {}
    for lab in ("Yes", "No", "A", "B"):
        r0 = df.iloc[0].to_dict()
        u0 = frame(r0, "x", "y" + lab)
        pt = chat(tok, u0, kind="yesno" if lab in ("Yes", "No") else "ab")
        ptxt_user[pt] = u0
        t = answer_tokens(tok, pt, lab)
        ids_of[lab] = t[0]
    rows = []
    for i, r in df.iterrows():
        rd = r.to_dict()
        for q, text in PLAIN.items():
            pt = chat(tok, frame(rd, text, "Answer with a single word: Yes or No."), kind="yesno")
            lg = first_logits(model, pt)
            rr, ly, ln, mass = S.yn_scores(lg, ids_of["Yes"], ids_of["No"])
            rows.append(dict(task=q, story_id=r.story_id, pair_id=r.pair_id, construction=r.construction, split=r.split,
                             condition=r.condition, label=int(r.label), logit_yes=float(lg[ids_of["Yes"]]),
                             logit_no=float(lg[ids_of["No"]]), mass=float(mass)))
        for q, (optA, optB) in AB.items():
            pt = chat(tok, frame(rd, f"Is the subject of the target clause A) {optA}, or B) {optB}?",
                                 "Answer with a single letter: A or B."), kind="ab")
            lg = first_logits(model, pt)
            lp = torch.log_softmax(lg.double(), -1)
            diff_lab, same_lab = ("B", "A") if q == "ab_map1" else ("A", "B")
            rows.append(dict(task=q, story_id=r.story_id, pair_id=r.pair_id, construction=r.construction, split=r.split,
                             condition=r.condition, label=int(r.label), logit_diff_label=float(lg[ids_of[diff_lab]]),
                             logit_same_label=float(lg[ids_of[same_lab]]),
                             mass=float(lp[ids_of["A"]].exp() + lp[ids_of["B"]].exp()), logit_A=float(lg[ids_of["A"]]),
                             logit_B=float(lg[ids_of["B"]])))
        names = {r.target_name, r.other}
        for which, correct in (("recall_prev", r.prior_subject), ("recall_curr", r.target_name)):
            (wrong,) = names - {correct}
            for order in (0, 1):
                c1, c2 = (correct, wrong) if order == 0 else (wrong, correct)
                clause = "target clause" if which == "recall_curr" else "immediately preceding clause"
                user = frame(rd, f"Who is the subject of the {clause}?", f"Answer with the name only: {c1} or {c2}.")
                pt = chat(tok, user, kind="name")
                ptxt_user[pt] = user
                lc, nc = seq_logprob(model, tok, pt, correct)
                lw, nw = seq_logprob(model, tok, pt, wrong)
                rows.append(dict(task=which, story_id=r.story_id, pair_id=r.pair_id, construction=r.construction,
                                 split=r.split, condition=r.condition, label=int(r.label), cand_order=order,
                                 lp_correct=lc, lp_wrong=lw, n_tok_correct=nc, n_tok_wrong=nw, margin=lc - lw))
        if i % 48 == 0:
            print(f"  {i}/{len(df)}", flush=True)
    R = pd.DataFrame(rows)
    S.write_csv(out / "rows.csv", R)
    summ = dict(model=S.MODELS[m], answer_ids=ids_of, env=S.env_info())
    dev = R[R.split == "dev"]
    base = dict(run_id=S.RUN_ID, model=S.MODELS[m]["id"], split="dev")
    pl = dev[dev.task.isin(PLAIN)]
    pdv = pd.DataFrame(dict(base, prompt_id="diag_plain", construction=pl.construction, pair_id=pl.pair_id,
                            condition=pl.condition, question=pl.task.map({"plain_diff": "different", "plain_same": "same"}),
                            logit_yes=pl.logit_yes.map(repr), logit_no=pl.logit_no.map(repr), yesno_mass=pl.mass.map(repr)))
    S.write_csv(out / "plain_dev.csv", pdv)
    ab = dev[dev.task.isin(AB)].copy()
    # adapter: map1 -> 'different' (yes := different-label); map2 -> 'same' (yes := same-label)
    yes = np.where(ab.task == "ab_map1", ab.logit_diff_label, ab.logit_same_label)
    no = np.where(ab.task == "ab_map1", ab.logit_same_label, ab.logit_diff_label)
    abv = pd.DataFrame(dict(base, prompt_id="diag_ab_adapter", construction=ab.construction, pair_id=ab.pair_id,
                            condition=ab.condition, question=ab.task.map({"ab_map1": "different", "ab_map2": "same"}),
                            logit_yes=pd.Series(yes, index=ab.index).map(repr),
                            logit_no=pd.Series(no, index=ab.index).map(repr), yesno_mass=ab.mass.map(repr)))
    S.write_csv(out / "ab_dev.csv", abv)
    for name in ("plain", "ab"):
        g = run_scorer(out / f"{name}_dev.csv")
        S.write_json(out / f"{name}_gate.json", g)
        summ[f"{name}_route"] = g.get("route", g.get("error"))
    ab["s"] = ab.logit_diff_label - ab.logit_same_label
    summ["ab_label_bias"] = {t: dict(rate_A=float((g.logit_A > g.logit_B).mean()),
                                     mean_s_shift=float(g[g.label == 1].s.mean()), mean_s_noshift=float(g[g.label == 0].s.mean()))
                             for t, g in ab.groupby("task")}
    rc = dev[dev.task.str.startswith("recall")]
    summ["recall"] = {f"{t}|order{o}": dict(acc=float((g.margin > 0).mean()), mean_margin=float(g.margin.mean()))
                      for (t, o), g in rc.groupby(["task", "cand_order"])}
    summ["recall_by_condition"] = {f"{t}|{c}": float((g.margin > 0).mean()) for (t, c), g in rc.groupby(["task", "condition"])}
    S.write_json(out / "summary.json", summ)
    print(json.dumps({k: v for k, v in summ.items() if k != "env"}, indent=1, default=str))


if __name__ == "__main__":
    main()
