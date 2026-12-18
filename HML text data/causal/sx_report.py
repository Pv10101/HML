"""CPU: regenerate the morning report from whatever results exist (safe with jobs still running).

Writes results/<run>/MORNING_REPORT.md and figures/report_*.png. Every section degrades to
'PENDING' when its inputs are missing. Interpretation (sections 11-12) is read from
results/<run>/report_notes.md, which is written by hand and carries its own timestamp.

  python -I sx_report.py            # once
  python -I sx_report.py --loop 900 --until 08:30   # regenerate every 15 min
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import shiftlib as S  # noqa: E402

RUN = S.RUN
FIG = RUN / "figures"
MODELS = ["granite2b", "mistral7b", "granite8b"]
CONDS = [(m, p) for m in MODELS for p in ("zeroshot", "fewshot4")]


def J(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def ci(d, nd=2):
    if not d:
        return "—"
    c = d.get("ci95")
    return f"{d['est']:+.{nd}f} [{c[0]:+.{nd}f}, {c[1]:+.{nd}f}]" if c else f"{d['est']:+.{nd}f}"


def md_table(df):
    if df is None or len(df) == 0:
        return "_none yet_\n"
    cols = list(df.columns)
    out = "| " + " | ".join(map(str, cols)) + " |\n|" + "---|" * len(cols) + "\n"
    for _, r in df.iterrows():
        out += "| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else (f"{v:.3g}" if isinstance(v, float) else str(v))
                                 for v in r) + " |\n"
    return out


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60).stdout
    except Exception as e:  # pragma: no cover
        return f"({e})"


# ------------------------------------------------------------------ sections
def sec_jobs():
    q = sh("squeue -u $USER -h -o '%i|%j|%T|%M|%l|%r'")
    acc = sh("sacct -u $USER -X -n -P -S 2026-12-17T20:00 -o JobID,JobName%60,State,Elapsed,ExitCode")
    rows = [l.split("|") for l in acc.strip().splitlines() if l]
    A = pd.DataFrame(rows, columns=["id", "name", "state", "elapsed", "exit"]) if rows else pd.DataFrame()
    s = "### Queue now\n\n"
    Q = pd.DataFrame([l.split("|") for l in q.strip().splitlines() if l], columns=["id", "name", "state", "time", "limit", "reason"]) \
        if q.strip() else pd.DataFrame()
    s += md_table(Q)
    if len(A):
        s += f"\n### All jobs since 20:00 ({len(A)}): " + ", ".join(f"{k} {v}" for k, v in A.state.value_counts().items()) + "\n\n"
        bad = A[~A.state.isin(["COMPLETED", "RUNNING", "PENDING"])]
        s += "Failed / cancelled / timed-out jobs (logs kept in HML/logs/<name>-<id>.out):\n\n" + md_table(bad)
    f = RUN / "jobs" / "failed.tsv"
    if f.exists():
        s += "\nFailed chain steps (jobs/failed.tsv; each was diagnosed and resubmitted, see LOG.md):\n\n```\n" + \
             "\n".join(l.split("\t")[0] + "  " + l.split("\t")[1] + "  " + l.split("\t")[-1][:110] for l in f.read_text().splitlines()) + "\n```\n"
    return s


def sec_behaviour():
    recs = []
    for m, p in CONDS:
        g = J(RUN / "screen" / f"{m}_{p}" / "dev_gate.json")
        if not g:
            recs.append(dict(model=m, prompt=p, route="PENDING"))
            continue
        r = dict(model=m, prompt=p, route=g["route"])
        for q in ("different", "same"):
            x = g["pooled"][q]
            r.update({f"{q}: pairs/72": x["pair_correct"], f"{q}: bal acc": x["balanced_accuracy"],
                      f"{q}: gap": x["mean_gap"], f"{q}: Yes rate": x["yes_rate"]})
        recs.append(r)
    D = pd.DataFrame(recs)
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        for ax, q in zip(axes, ("different", "same")):
            d = D.dropna(subset=[f"{q}: gap"])
            lab = d.model + "\n" + d.prompt
            ax.bar(lab, d[f"{q}: bal acc"], color=["#4C72B0" if p == "zeroshot" else "#DD8452" for p in d.prompt])
            ax.axhline(.75, ls="--", c="k", lw=.8)
            ax.axhline(.5, c="grey", lw=.6)
            ax.set_ylim(0, 1)
            ax.set_title(f"'{q}' wording: dev balanced accuracy (bars); gate .75")
            ax.tick_params(axis="x", labelsize=7)
        plt.tight_layout()
        plt.savefig(FIG / "report_screen.png", dpi=120)
        plt.close(fig)
    except Exception:
        pass
    s = md_table(D) + "\n![screen](figures/report_screen.png)\n"
    dg = []
    for m in MODELS:
        x = J(RUN / "diag" / m / "summary.json")
        if x:
            dg.append(dict(model=m, **{k: round(v["acc"], 2) for k, v in x.get("recall", {}).items()},
                           **{f"plain_{k}": v for k, v in (J(RUN / "diag" / m / "plain_gate.json") or {}).items() if k == "route"},
                           **{f"ab_{k}": v for k, v in (J(RUN / "diag" / m / "ab_gate.json") or {}).items() if k == "route"}))
    s += "\nBounded diagnostics (zero-shot, dev; recall = accuracy of naming the subject, by candidate order):\n\n" + md_table(pd.DataFrame(dg))
    return s


def effects_row(d, endpoint):
    e = J(d / "effects.json")
    if not e or endpoint not in e:
        return None
    x = e[endpoint]
    meta = e["meta"]
    return dict(model=meta["model"]["id"].split("/")[-1], prompt=meta["prompt"], label=meta["label"], block=meta["block"],
                endpoint=endpoint, clean_G=ci(x.get("clean_G")), A_learned=ci(x.get("A_learned")),
                D_vs_rotated=ci(x.get("D_vs_rotated")), D_vs_random=ci(x.get("D_vs_ablate:random")),
                D_vs_shuffled=ci(x.get("D_vs_ablate:shuffled")), A_leace=ci(x.get("A_leace")),
                A_order=ci(x.get("A_ablate:order")), A_resid=ci(x.get("A_ablate:resid")),
                frac=(x["A_learned"]["est"] / x["clean_G"]["est"]) if x.get("clean_G") and x["clean_G"]["est"] else np.nan,
                _D=x.get("D_vs_rotated"))


def sec_studyB():
    s = "Frozen readouts (dev; gate: ≥60/72 pairs, AUROC ≥.75, ≥5/6 constructions):\n\n"
    ro = []
    for m, p in CONDS:
        a = J(RUN / "probes" / f"{m}_{p}" / "readout_audit.json")
        if a:
            e = [x for x in a["evaluated"] if x.get("usable")] or a["evaluated"][-1:]
            e = e[0]
            sel = J(RUN / "effects" / f"selection_readout_{m}_{p}.json")
            ro.append(dict(model=m, prompt=p, status=a["status"], readout_block=f"B{e['block']}", pairs=e["pair_correct"],
                           auroc=e["story_auroc"], constructions=e["constructions_positive"],
                           selected_site=(f"B{sel['selected']['block']} ({sel['selected']['localization']})" if sel else "PENDING")))
        else:
            ro.append(dict(model=m, prompt=p, status="PENDING"))
    s += md_table(pd.DataFrame(ro))
    rows = [effects_row(d, "readout") for d in sorted((RUN / "effects").glob("interv_readout_*")) if "smoke" not in d.name]
    rows = [r for r in rows if r]
    s += "\nControlled interventions, readout endpoint (A = drop in the frozen-readout pair gap G; D = A(learned) − A(control); " \
         "10k hierarchical bootstrap, construction then pair; primary contrast = D vs rotated):\n\n"
    T = pd.DataFrame(rows)
    s += md_table(T.drop(columns=["_D"]) if len(T) else T)
    pend = [f"{m}_{p}" for m, p in CONDS if not any((RUN / "effects" / f"interv_readout_{m}_{p}_{l}" / "effects.json").exists()
                                                       for l in ("bsite",))]
    s += f"\nPENDING readout interventions (bsite): {', '.join(pend) or 'none'}\n"
    sub = J(RUN / "subspace" / "granite2b_zeroshot_B13" / "summary.json")
    if sub:
        s += "\nExploratory rank-k subspace ablation, granite-2B zero-shot B13 (item 12; size-matched random k-frames):\n\n"
        recs = []
        for ep, res in sub["results"].items():
            for n, v in res.items():
                if n != "clean_G":
                    recs.append(dict(endpoint=ep, subspace=n, rank=v["rank"], D_vs_rotated=ci(v["D_vs_rotated"]),
                                     frac_of_clean_G=v["frac_of_clean"]))
        s += md_table(pd.DataFrame(recs))
    else:
        s += "\nSubspace analysis (item 12): PENDING\n"
    try:
        import matplotlib.pyplot as plt
        P = pd.read_csv(RUN / "effects" / "patch_readout_granite2b_zeroshot" / "rows.csv")
        M = P[P.split == "dev"].groupby(["site", "block"]).P.mean().unstack()
        fig, ax = plt.subplots(figsize=(10, 3.2))
        im = ax.imshow(M.to_numpy(), aspect="auto", cmap="viridis")
        ax.set_yticks(range(len(M.index)))
        ax.set_yticklabels(M.index, fontsize=7)
        ax.set_xticks(range(len(M.columns)))
        ax.set_xticklabels(M.columns, fontsize=6)
        ax.set_xlabel("block")
        ax.set_title("granite-2B zero-shot: whole-state patch effect P on the frozen B30 readout (dev mean)")
        fig.colorbar(im)
        plt.tight_layout()
        plt.savefig(FIG / "report_patchmap_granite2b.png", dpi=120)
        plt.close(fig)
        s += "\n![patch map](figures/report_patchmap_granite2b.png)\n"
    except Exception:
        pass
    return s


def sec_behav_vs_internal():
    rows = []
    for d in sorted((RUN / "effects").glob("interv_behavior_*")):
        if "smoke" in d.name:
            continue
        for ep in ("diff", "same", "team", "readout"):
            r = effects_row(d, ep)
            if r:
                r["run"] = d.name.replace("interv_behavior_", "")
                rows.append(r)
        e = J(d / "effects.json")
        if e and "primary_D_mean_wordings" in e:
            rows.append(dict(run=d.name.replace("interv_behavior_", ""), endpoint="PRIMARY mean(diff,same)",
                             D_vs_rotated=ci(e["primary_D_mean_wordings"])))
    T = pd.DataFrame(rows)
    s = "Same edited forward passes: answer endpoints (signed gap per wording) and the frozen readout.\n\n"
    if len(T):
        s += md_table(T[[c for c in ["run", "endpoint", "clean_G", "A_learned", "D_vs_rotated", "D_vs_shuffled", "A_leace", "frac"] if c in T]])
        sel = []
        for d in sorted((RUN / "effects").glob("interv_behavior_*")):
            if "smoke" in d.name:
                continue
            e = J(d / "effects.json")
            if e and "control_selectivity" in e:
                sel.append(dict(run=d.name.replace("interv_behavior_", ""),
                                **{q: f"{v['learned_minus_rotated']:+.2f}" if isinstance(v, dict) and "learned_minus_rotated" in v else "" for q, v in
                                   e["control_selectivity"].items()}))
        s += ("\nControl-question selectivity: mean |Δ answer log-odds| under the learned ablation minus the mean over rotated controls "
              "(point estimates; target questions diff/same/team vs controls mentioned/mentioned_absent/tense/tense_future):\n\n") + md_table(pd.DataFrame(sel))
    else:
        s += "PENDING (granite-2B B13 bf16 + FP32 replicate; Mistral-7B and granite-8B chains)\n"
    return s


def sec_recency():
    rows = []
    for m, p in CONDS:
        x = J(RUN / "recency" / f"{m}_{p}" / "summary.json")
        if not x:
            rows.append(dict(model=m, prompt=p, status="PENDING"))
            continue
        r = dict(model=m, prompt=p)
        for key, lab in (("frozen_readout", "readout"), ("behavior_diff", "diff"), ("behavior_same", "same")):
            for st in ("0", "1"):
                v = x[key].get(f"shift_target_is_last={st}|dev")
                r[f"{lab} pairs (target last={st})"] = f"{v['pair_correct']}/{v['pairs']}" if v else ""
        rows.append(r)
    s = "Recency challenge (dev; 'target last=0' = the shift target is NOT the most recently mentioned name):\n\n" + md_table(pd.DataFrame(rows))
    ri = sorted((RUN / "recint").glob("*/summary.json"))
    if ri:
        for f in ri:
            x = J(f)
            s += f"\nRecency intervention study `{f.parent.name}` (exploratory). cos between directions: " + \
                 ", ".join(f"{k}={v:+.2f}" for k, v in x["cos"].items()) + "\n\n"
            recs = []
            for k, v in x["results"].items():
                es, sub, ep = k.split("|")
                recs.append(dict(eval=es, subset=sub, endpoint=ep, clean_G=ci(v["clean_G"]),
                                 D_shift=ci(v["D_shift_vs_rotated"]), D_recency=ci(v["D_recency_vs_rotated"]),
                                 D_order=ci(v["D_order_vs_rotated"]), dirpatch_P=v["dirpatch_shift_P_mean"]))
            s += md_table(pd.DataFrame(recs))
    else:
        s += "\nRecency intervention study (item 6): PENDING\n"
    return s


def sec_retrieval():
    s = ""
    for m in MODELS:
        f = RUN / "retrieval" / m / "table.csv"
        if not f.exists():
            s += f"- {m}: PENDING\n"
            continue
        T = pd.read_csv(f)
        s += f"\n**{m}** (dev, {T.n.max()} prompts per cell max; acc = correct name has the highest teacher-forced log-prob)\n\n"
        s += md_table(T.round(3))
    return s


def sec_calib():
    f = RUN / "calibration" / "calibration.csv"
    if not f.exists():
        return "PENDING\n"
    C = pd.read_csv(f)
    D = C[C.eval_set == "dev"].pivot(index="condition", columns="method", values="bal_acc").round(3).reset_index()
    s = "Dev balanced accuracy (all parameters fitted on train; original routes unchanged):\n\n" + md_table(D)
    R = C[C.eval_set.str.startswith("recency")]
    if len(R):
        s += "\nRecency challenge (dev), same frozen calibrators:\n\n" + md_table(
            R.pivot_table(index=["condition", "eval_set"], columns="method", values="bal_acc").round(3).reset_index())
    return s + "\n![calibration](figures/calibration_balacc.png)\n"


def sec_repr():
    s = ""
    x = J(RUN / "xlayer" / "summary.json") or {}
    fr = {k: v for k, v in x.items() if "frozen_readout" in k}
    if fr:
        s += "Frozen readout applied across prompts (dev):\n\n" + md_table(pd.DataFrame(
            [dict(transfer=k, pair_acc=v.get("pair_acc"), story_auroc=v.get("story_auroc")) for k, v in fr.items()]))
    for f in sorted(FIG.glob("xlayer_*.png")) + sorted(FIG.glob("xprompt_*.png")) + [FIG / "shift_order_overlap.png"] + \
            sorted(FIG.glob("identity_*.png")):
        if f.exists():
            s += f"\n![{f.stem}](figures/{f.name})\n"
    return s or "PENDING\n"


def sec_zacks():
    try:
        import sx_zacks_report as ZR
    except Exception:
        return "PENDING\n"
    el = J(RUN / "zacks" / "eligibility.json")
    s = "**EXPLORATORY, PARSER-ONLY (spaCy); no human review of subject spans.** "
    if el:
        s += f"Corpus: {el['n']} clauses, stories {el['stories']}; inclusion {el['counts_inclusion']}; subject types {el['counts_subj_type']}.\n\n"
    for m in MODELS:
        try:
            z = ZR.analyse(m)
        except Exception as e:
            s += f"- {m}: analysis error {e!r}\n"
            continue
        if not z:
            s += f"- {m}: PENDING\n"
            continue
        B = pd.DataFrame([dict(subset=k.split("|")[0], question=k.split("|")[1], n=v["n"], pos=v["n_pos"], auroc=v["auroc"],
                               ap=v["ap"], bal_acc=v["bal_acc"], pred_pos=v["pred_pos_rate"], mass=v.get("mass"))
                          for k, v in z["behaviour"].items()])
        s += f"\n**{m}** behaviour vs human CharacterNew (goal_x vs Goal):\n\n" + md_table(B)
        s += "\nFrozen synthetic readout: " + json.dumps({k: {kk: (round(vv, 3) if vv is not None else None) for kk, vv in v.items()}
                                                         for k, v in z["readout"].items()}) + "\n"
        s += "\nLexical/context baselines (AUROC for CharacterNew): " + json.dumps(
            {k: {kk: (round(vv, 3) if vv is not None else None) for kk, vv in v.items()} for k, v in z["baselines"].items()}) + "\n"
        if z["ablation"]:
            A = pd.DataFrame([dict(endpoint=k, D_balanced=v["D_balanced"], ci95=f"[{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]",
                                   loso_min=min(v["leave_one_story_out"].values()), loso_max=max(v["leave_one_story_out"].values()),
                                   n=v["n_items"]) for k, v in z["ablation"].items()])
            s += "\nFrozen ablation vs 50 rotated controls (class-balanced correct-answer margin; item bootstrap within story×class):\n\n" + md_table(A)
            if "projection" in z:
                s += f"\nProjection range pre {z['projection']['pre_min']:.2f}..{z['projection']['pre_max']:.2f}, post " \
                     f"{z['projection']['post_min']:.2f}..{z['projection']['post_max']:.2f}\n"
    return s


def sec_numerics():
    s = ""
    for m in ("granite2b", "mistral7b"):
        x = J(RUN / "audit" / f"numerics_{m}" / "summary.json")
        if not x:
            s += f"- {m}: PENDING\n"
            continue
        nz = {k: v for k, v in x["null_edit_max_abs"].items() if max(v.values()) > 0}
        rows = []
        R = pd.read_csv(RUN / "audit" / f"numerics_{m}" / "rows.csv")
        W = R.pivot_table(index=["story", "op"], columns="method", values=["d_s", "d_readout"])
        for v in ("d_s", "d_readout"):
            for meth in ("M1", "M2", "M3"):
                e = (W[(v, meth)] - W[(v, "M4")]).unstack()
                con = lambda X: X["ablate:learned"] - X[[c for c in X.columns if c.startswith("rotated")]].mean(axis=1)
                cb, cf = con(W[(v, meth)].unstack()), con(W[(v, "M4")].unstack())
                rows.append(dict(endpoint=v, method={"M1": "batched (production)", "M2": "batched, reversed order",
                                                     "M3": "batch size 1 (bf16)"}[meth],
                                 learned_err_mean=e["ablate:learned"].mean(), learned_err_sd=e["ablate:learned"].std(),
                                 max_abs_err=float(np.nanmax(np.abs(e.to_numpy()))),
                                 fp32_learned_effect_mean_abs=x["fp32_effect_size_mean_abs"]["ablate:learned"][v],
                                 contrast_err_mean=(cb - cf).mean(), contrast_corr_fp32=float(np.corrcoef(cb, cf)[0, 1])))
        s += f"\n**{m}** at its Study-B site, {x['n_stories']} train stories, reference = FP32 batch size 1. " \
             f"Null edits (self-patch, identical input, zero steer) non-zero in: {nz or 'none (all exactly 0 in every method)'}.\n\n" + md_table(pd.DataFrame(rows))
    fp = J(RUN / "effects" / "interv_behavior_granite2b_zeroshot_asite_fp32" / "effects.json")
    bf = J(RUN / "effects" / "interv_behavior_granite2b_zeroshot_asite" / "effects.json")
    if fp and bf:
        s += "\nFP32 vs bf16 rerun of the granite-2B B13 behavioural intervention:\n\n" + md_table(pd.DataFrame(
            [dict(endpoint=ep, bf16=ci(bf[ep]["D_vs_rotated"], 3), fp32=ci(fp[ep]["D_vs_rotated"], 3)) for ep in ("diff", "same", "team", "readout")
             if ep in bf and ep in fp] + [dict(endpoint="PRIMARY", bf16=ci(bf["primary_D_mean_wordings"], 3), fp32=ci(fp["primary_D_mean_wordings"], 3))]))
    else:
        s += "\nFP32 rerun of the granite-2B B13 behavioural intervention: PENDING\n"
    return s


SECTIONS = [("1. Job status, runtime, failures, remaining queue", sec_jobs),
            ("2. Behavioural results, six original conditions", sec_behaviour),
            ("3. Primary granite-2B Study B (frozen downstream readout)", sec_studyB),
            ("4. Behavioural versus internal intervention effects", sec_behav_vs_internal),
            ("5. Recency challenge and recency interventions", sec_recency),
            ("6. Previous-subject retrieval (exploratory)", sec_retrieval),
            ("7. Answer-bias calibration (exploratory)", sec_calib),
            ("8. Cross-layer / cross-prompt representations (exploratory)", sec_repr),
            ("9. Zacks natural transfer (exploratory, parser-only)", sec_zacks),
            ("10. Numerical stability verification", sec_numerics)]


def refresh_cpu_analyses():
    """Re-run cheap CPU analyses whose inputs changed (calibration needs every recency scores.csv)."""
    here = Path(__file__).resolve().parent
    cal = RUN / "calibration" / "calibration.csv"
    inputs = list((RUN / "recency").glob("*/scores.csv")) + list((RUN / "screen").glob("*/rows.csv"))
    if not cal.exists() or any(f.stat().st_mtime > cal.stat().st_mtime for f in inputs):
        subprocess.run([sys.executable, "-I", str(here / "sx_calib.py")], cwd=here, capture_output=True, timeout=900)


def build():
    FIG.mkdir(exist_ok=True)
    try:
        refresh_cpu_analyses()
    except Exception:
        traceback.print_exc()
    import matplotlib
    matplotlib.use("Agg")
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    out = [f"# r01_scaleup — morning report\n\n_Auto-generated {now} by `sx_report.py` from files on disk; jobs may still be running. "
           "Labels: **PRIMARY** = pre-registered protocol contrast; everything marked exploratory was added on 2026-12-17 night "
           "and is not confirmatory. Sealed data untouched._\n"]
    for title, fn in SECTIONS:
        try:
            body = fn()
        except Exception:
            body = "section failed to build:\n```\n" + traceback.format_exc()[-1500:] + "\n```\n"
        out.append(f"\n## {title}\n\n{body}")
    notes = RUN / "report_notes.md"
    out.append("\n" + (notes.read_text() if notes.exists() else "## 11–12. Interpretation\n\nPENDING\n"))
    S.atomic_write(RUN / "MORNING_REPORT.md", "\n".join(out))
    return RUN / "MORNING_REPORT.md"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", type=int, default=0)
    ap.add_argument("--until", default="08:30")
    a = ap.parse_args()
    while True:
        p = build()
        print(dt.datetime.now().strftime("%H:%M"), "wrote", p, flush=True)
        if not a.loop:
            break
        hh, mm = map(int, a.until.split(":"))
        now = dt.datetime.now()
        if now.hour * 60 + now.minute >= hh * 60 + mm and now.hour < 12:
            break
        time.sleep(a.loop)


if __name__ == "__main__":
    main()
