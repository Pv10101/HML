"""Phase 0B behavior screen.

Scores every story under all five questions (prompts.py) with the Yes-minus-No logit at the
answer position, then reports the gate metrics from the design note:

  pair accuracy, individual accuracy, balanced accuracy, mean signed gap (with a
  construction-cluster bootstrap CI), wording consistency, Yes/No probability mass,
  per construction, per 2x2 cell (label x target-mentioned-first), leave-one-construction-out,
  and the two control questions.

Signed score s = polarity * (logit_Yes - logit_No), so higher always means "shift" for the
diff, same and team questions. Pair gap G = s(shift) - s(noshift).

The sealed split is refused unless --allow-sealed is given (Phase 3 only).

Run:  <repo venv python> -I behavior_screen.py --model unsloth/Llama-3.2-1B-Instruct
      add --limit 8 for a smoke test.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prompts import QUESTIONS, build_prompt  # noqa: E402

DATA = HERE / "data"
RESULTS = HERE / "results"

# Gate thresholds. Only the 10/12 pair-accuracy rule was decided in the design; the others are
# provisional defaults to confirm before the gate is applied.
GATE = dict(
    pair_acc_min=10 / 12,        # per wording (diff and same), dev
    balanced_acc_min=0.75,       # per wording, dev (provisional)
    consistency_min=0.75,        # diff and same answers opposite (provisional)
    yesno_mass_min=0.90,         # median P(Yes)+P(No) (provisional)
    loco_pair_acc_min=10 / 12,   # leave-one-construction-out minimum, per wording (provisional)
)
PRIMARY = ("diff", "same")


def load_stimuli(splits, allow_sealed):
    df = pd.read_csv(DATA / "stimuli_trainside.csv", keep_default_na=False)
    if "sealed" in splits:
        if not allow_sealed:
            raise SystemExit("Refusing to score the sealed set without --allow-sealed (Phase 3 only).")
        manifest = json.loads((DATA / "manifest.json").read_text())
        path = DATA / "sealed" / "stimuli_sealed.csv"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["sha256"]["sealed/stimuli_sealed.csv"]
        df = pd.concat([df, pd.read_csv(path, keep_default_na=False)], ignore_index=True)
    return df[df.split.isin(splits)].reset_index(drop=True)


@torch.inference_mode()
def score(model, tok, df, batch_size, fewshot=False):
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]
    jobs = [(i, q) for i in range(len(df)) for q in QUESTIONS]
    prompts = [build_prompt(tok, df.iloc[i], q, fewshot) for i, q in jobs]
    order = sorted(range(len(jobs)), key=lambda k: len(prompts[k]))
    lo = np.zeros(len(jobs), np.float32)
    mass = np.zeros(len(jobs), np.float32)
    t0 = time.time()
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([prompts[k] for k in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        logits = model(**enc, use_cache=False).logits[:, -1, :].float()
        probs = logits.softmax(-1)
        lo[idx] = (logits[:, yes_id] - logits[:, no_id]).numpy()
        mass[idx] = (probs[:, yes_id] + probs[:, no_id]).numpy()
        if (b // batch_size) % 20 == 0:
            print(f"  {min(b + batch_size, len(order))}/{len(order)} prompts ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for k, (i, q) in enumerate(jobs):
        r = df.iloc[i]
        pol = QUESTIONS[q]["polarity"]
        rows.append(dict(pair_id=r.pair_id, construction=r.construction, split=r.split, order=r.order,
                         condition=r.condition, label=r.label, t_first=r.t_first, question=q,
                         log_odds=float(lo[k]), yesno_mass=float(mass[k]),
                         signed=float(pol * lo[k]) if pol else np.nan))
    return pd.DataFrame(rows)


def cluster_boot_ci(values_by_cluster, n_boot=2000, seed=0):
    """95% CI of the mean, resampling clusters (constructions) with replacement."""
    rng = np.random.default_rng(seed)
    clusters = list(values_by_cluster.values())
    if len(clusters) < 2:
        return (np.nan, np.nan)
    means = [np.mean(np.concatenate([clusters[j] for j in rng.integers(0, len(clusters), len(clusters))]))
             for _ in range(n_boot)]
    return tuple(np.percentile(means, [2.5, 97.5]))


def metrics(rows: pd.DataFrame, q: str) -> dict:
    r = rows[rows.question == q]
    pol = QUESTIONS[q]["polarity"]
    out = dict(question=q, n_stories=len(r), median_yesno_mass=float(r.yesno_mass.median()))
    if pol == 0:  # control questions: correct answer is always Yes
        out["accuracy"] = float((r.log_odds > 0).mean())
        return out
    pred_shift = r.signed > 0
    correct = pred_shift == (r.label == 1)
    tpr = float(pred_shift[r.label == 1].mean())
    tnr = float((~pred_shift)[r.label == 0].mean())
    w = r.pivot_table(index=["pair_id", "construction"], columns="condition", values="signed").reset_index()
    w["gap"] = w["shift"] - w["noshift"]
    by_c = {c: g.gap.to_numpy() for c, g in w.groupby("construction")}
    loco = {c: float((w[w.construction != c].gap > 0).mean()) for c in by_c}
    cells = r.assign(correct=correct).groupby(["label", "t_first"]).correct.mean()
    out.update(
        n_pairs=len(w),
        pair_acc=float((w.gap > 0).mean()),
        individual_acc=float(correct.mean()),
        balanced_acc=(tpr + tnr) / 2, recall_shift=tpr, recall_noshift=tnr,
        mean_gap=float(w.gap.mean()), mean_gap_ci95=cluster_boot_ci(by_c),
        median_gap=float(w.gap.median()),
        per_construction_pair_acc={c: float((g > 0).mean()) for c, g in by_c.items()},
        per_construction_mean_gap={c: float(g.mean()) for c, g in by_c.items()},
        loco_pair_acc_min=float(min(loco.values())) if len(loco) > 1 else np.nan,
        cell_acc={f"label{int(a)}_tfirst{int(b)}": float(v) for (a, b), v in cells.items()},
    )
    return out


def consistency(rows):
    w = rows[rows.question.isin(PRIMARY)].pivot_table(index=["pair_id", "condition"], columns="question", values="log_odds")
    return float(((w["diff"] > 0) != (w["same"] > 0)).mean())


def gate(summary_dev):
    m = {q: summary_dev[q] for q in PRIMARY}
    checks = {}
    for q in PRIMARY:
        checks[f"{q}_pair_acc"] = m[q]["pair_acc"] >= GATE["pair_acc_min"]
        checks[f"{q}_balanced_acc"] = m[q]["balanced_acc"] >= GATE["balanced_acc_min"]
        checks[f"{q}_yesno_mass"] = m[q]["median_yesno_mass"] >= GATE["yesno_mass_min"]
        checks[f"{q}_loco"] = m[q]["loco_pair_acc_min"] >= GATE["loco_pair_acc_min"]
        checks[f"{q}_gap_ci_above_0"] = m[q]["mean_gap_ci95"][0] > 0
    checks["wording_consistency"] = summary_dev["consistency"] >= GATE["consistency_min"]
    return dict(passed=all(checks.values()), checks=checks, thresholds=GATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Llama-3.2-1B-Instruct")
    ap.add_argument("--splits", default="train,dev")
    ap.add_argument("--allow-sealed", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N pairs (smoke test)")
    ap.add_argument("--fewshot", action="store_true", help="prepend the 4 balanced worked examples")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    df = load_stimuli(args.splits.split(","), args.allow_sealed)
    if args.limit:
        df = df[df.pair_id.isin(df.pair_id.unique()[:args.limit])].reset_index(drop=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    print(f"{args.model} on {device}: {len(df)} stories x {len(QUESTIONS)} questions", flush=True)

    rows = score(model, tok, df, args.batch_size, args.fewshot)
    tag = args.model.split("/")[-1] + ("_fewshot" if args.fewshot else "") + ("_smoke" if args.limit else "")
    out = RESULTS / f"behavior_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "behavior_rows.csv", index=False)

    summary = {}
    for split, g in rows.groupby("split"):
        s = {q: metrics(g, q) for q in QUESTIONS}
        s["consistency"] = consistency(g)
        summary[split] = s
    if "dev" in summary and not args.limit:
        summary["gate_dev"] = gate(summary["dev"])
    summary["meta"] = dict(model=args.model, splits=args.splits, device=device, n_prompts=len(rows),
                           fewshot=args.fewshot)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")

    for split in [s for s in ("train", "dev", "sealed") if s in summary]:
        print(f"\n== {split} ==  wording consistency {summary[split]['consistency']:.2f}")
        for q in QUESTIONS:
            m = summary[split][q]
            if "pair_acc" in m:
                print(f"  {q:5s} pair {m['pair_acc']:.2f}  indiv {m['individual_acc']:.2f}  bal {m['balanced_acc']:.2f}"
                      f"  gap {m['mean_gap']:+.2f} [{m['mean_gap_ci95'][0]:+.2f},{m['mean_gap_ci95'][1]:+.2f}]"
                      f"  mass {m['median_yesno_mass']:.2f}  cells {m['cell_acc']}")
            else:
                print(f"  {q:9s} control acc {m['accuracy']:.2f}  mass {m['median_yesno_mass']:.2f}")
    if "gate_dev" in summary:
        g = summary["gate_dev"]
        print(f"\nDEV GATE: {'PASS' if g['passed'] else 'FAIL'}")
        for k, v in g["checks"].items():
            print(f"  {'ok ' if v else 'FAIL'} {k}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
