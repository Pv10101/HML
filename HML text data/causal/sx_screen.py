"""Stage `screen` (per model x prompt condition): behavioral screen on train+dev.

Batch size 1 (no padding), FP32 logits from the final normed state, context-dependent
answer ids from the audit. Resumable: rows are keyed by (story_id, question) and appended
to a partial file that is reconciled before the final atomic write.

Outputs under results/<run>/screen/<model>_<prompt>/:
  rows.csv            every story x question (train+dev), incl. top-5 next tokens
  dev_primary.csv     normalized export for score_shift_screen.py (dev, diff/same)
  dev_gate.json       scorer output (route), or pending.json if incomplete
  summary.json        per-question metrics incl. team + control questions, train and dev

  python -I sx_screen.py --model granite2b --prompt zeroshot
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import shiftlib as S  # noqa: E402
from prompts import QUESTIONS  # noqa: E402

SCORER = Path(__file__).resolve().parents[2] / "score_shift_screen.py"
QMAP = {"diff": "different", "same": "same"}


def export_dev(rows, model_key, prompt):
    d = rows[(rows.split == "dev") & rows.question.isin(QMAP)].copy()
    return pd.DataFrame(dict(run_id=S.RUN_ID, model=S.MODELS[model_key]["id"], prompt_id=prompt, split="dev",
                             construction=d.construction, pair_id=d.pair_id, condition=d.condition,
                             question=d.question.map(QMAP), logit_yes=d.logit_yes.map(repr),
                             logit_no=d.logit_no.map(repr), yesno_mass=d.yesno_mass.map(repr)))


def metrics(rows):
    out = {}
    for split, g in rows.groupby("split"):
        o = {}
        for q in QUESTIONS:
            r = g[g.question == q]
            pol = S.polarity(q)
            m = dict(n=len(r), median_mass=float(r.yesno_mass.median()), yes_rate=float((r.r > 0).mean()))
            if pol == 0:
                yes_ok = S.CONTROL_ANSWER[q] == 1
                m["accuracy"] = float(((r.r > 0) == yes_ok).mean())
                m["correct_answer"] = "Yes" if yes_ok else "No"
            else:
                s = pol * r.r
                pred = s > 1e-6
                y = r.label == 1
                rec1, rec0 = float(pred[y].mean()), float((~pred)[~y].mean())
                w = r.assign(s=s).pivot_table(index=["construction", "pair_id"], columns="condition", values="s")
                gap = (w["shift"] - w["no_shift"])
                m.update(balanced_accuracy=(rec1 + rec0) / 2, recall_shift=rec1, recall_no_shift=rec0,
                         pair_accuracy=float((gap > 1e-6).mean()), pair_ties=int((gap.abs() <= 1e-6).sum()),
                         mean_gap=float(gap.mean()),
                         per_construction_mean_gap=gap.groupby(level=0).mean().to_dict())
            o[q] = m
        out[split] = o
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--prompt", required=True, choices=S.PROMPTS)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N stories")
    a = ap.parse_args()
    tag = f"{a.model}_{a.prompt}" + ("_smoke" if a.limit else "")
    out = S.RUN / "screen" / tag
    out.mkdir(parents=True, exist_ok=True)
    audit = json.loads((S.RUN / "audit" / a.model / "audit.json").read_text())
    assert audit["checks"].get("answer_ids_constant") and audit["checks"].get("answer_single_token"), \
        "answer ids not constant/single-token: implement teacher-forced variant before screening"
    yes, no = audit["yes_id"], audit["no_id"]

    tok = S.load_tok(a.model)
    df = S.load_trainside()
    if a.limit:
        df = df.iloc[: a.limit]
    model = S.load_model(a.model)
    jobs = [(i, q) for i in range(len(df)) for q in QUESTIONS]
    rng = np.random.default_rng(S.SEEDS["ordering"])
    jobs = [jobs[k] for k in rng.permutation(len(jobs))]

    part = out / "rows.partial.jsonl"
    done = set()
    if part.exists():
        for line in part.read_text().splitlines():
            try:
                d = json.loads(line)
                done.add((d["story_id"], d["question"]))
            except json.JSONDecodeError:
                pass  # truncated last line from a killed job
    t0 = time.time()
    with open(part, "a", encoding="utf-8") as fh:
        for n, (i, q) in enumerate(jobs):
            r = df.iloc[i]
            if (r.story_id, q) in done:
                continue
            prompt = S.render(tok, r.to_dict(), q, a.prompt)
            ids = torch.tensor([S.encode(tok, prompt)], device="cuda")
            res = S.forward_states(model, ids, need_logits=True)
            lg = res["logits"][0]
            rr, ly, ln, mass = S.yn_scores(lg, yes, no)
            top = torch.topk(torch.log_softmax(lg.double(), -1), 5)
            rec = dict(story_id=r.story_id, pair_id=r.pair_id, construction=r.construction, split=r.split,
                       order=r.order, condition=r.condition, label=int(r.label), t_first=int(r.t_first), question=q,
                       logit_yes=float(lg[yes]), logit_no=float(lg[no]), r=float(rr), logp_yes=float(ly),
                       logp_no=float(ln), yesno_mass=float(mass), n_tokens=ids.shape[1],
                       top5=[[tok.decode([int(t)]), float(v)] for v, t in zip(top.values, top.indices)])
            fh.write(json.dumps(rec) + "\n")
            if n % 200 == 0:
                fh.flush()
                print(f"  {n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)

    rows = pd.DataFrame([json.loads(l) for l in part.read_text().splitlines() if l.strip()])
    rows = rows.drop_duplicates(["story_id", "question"], keep="last")
    expected = {(s, q) for s in df.story_id for q in QUESTIONS}
    missing = expected - set(zip(rows.story_id, rows.question))
    rows = rows.sort_values(["split", "construction", "pair_id", "condition", "question"])
    S.write_csv(out / "rows.csv", rows)
    meta = dict(model=S.MODELS[a.model], prompt=a.prompt, yes_id=yes, no_id=no, n_rows=len(rows),
                expected=len(expected), missing=len(missing), env=S.env_info(),
                data_sha256=S.sha256_file(S.DATA / "stimuli_trainside.csv"))
    if a.prompt == "fewshot4":
        meta["demo_pairs_excluded_from_fitting"] = S.fewshot_demo_pairs(df)
    S.write_json(out / "meta.json", meta)
    if missing:
        S.write_json(out / "pending.json", dict(missing=sorted(map(list, missing))[:50], n_missing=len(missing)))
        print(f"PENDING: {len(missing)} rows missing")
        return
    S.write_json(out / "summary.json", metrics(rows))
    if not a.limit:
        exp = export_dev(rows, a.model, a.prompt)
        S.write_csv(out / "dev_primary.csv", exp)
        res = subprocess.run([sys.executable, "-I", str(SCORER), str(out / "dev_primary.csv")],
                             capture_output=True, text=True)
        if res.returncode:
            S.atomic_write(out / "dev_gate.error.txt", res.stderr)
            print("scorer rejected export:", res.stderr)
        else:
            S.atomic_write(out / "dev_gate.json", res.stdout)
            g = json.loads(res.stdout)
            print("ROUTE:", g["route"])
            for q in ("different", "same"):
                p = g["pooled"][q]
                print(f"  {q}: pairs {p['pair_correct']}/72 bal {p['balanced_accuracy']:.2f} "
                      f"gap {p['mean_gap']:+.3f} mass {p['median_mass']:.3f} yes_rate {p['yes_rate']:.2f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
