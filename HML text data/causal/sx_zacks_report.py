"""CPU: analyse Zacks natural-transfer rows (EXPLORATORY, PARSER-ONLY). Callable from sx_report.py.

Per model: clean behaviour (AUROC, AP, balanced accuracy, yes rate, answer mass, by story, leave-one-
story-out) for diff/same/team/goal_x/team_ctx3 vs CharacterNew (and goal_x vs Goal); frozen readout
AUROC; lexical / context baselines; frozen ablation effect on the class-balanced correct-answer margin
(2y-1)s relative to 50 rotated controls, by story and leave-one-story-out; Character x Goal cells.
Output: results/<run>/zacks/<model>/summary.json

  python -I sx_zacks_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

import shiftlib as S  # noqa: E402

POL = {"diff": 1, "same": -1, "team": 1, "goal_x": 1, "team_ctx3": 1}


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else None


def behav(y, s, mass=None):
    out = dict(n=int(len(y)), n_pos=int(y.sum()), auroc=auc(y, s),
               ap=float(average_precision_score(y, s)) if len(set(y)) == 2 else None,
               bal_acc=float(((s > 0)[y == 1].mean() + (s <= 0)[y == 0].mean()) / 2) if len(set(y)) == 2 else None,
               pred_pos_rate=float((s > 0).mean()))
    if mass is not None:
        out["mass"] = float(np.mean(mass))
    return out


def analyse(m):
    zd = S.RUN / "zacks"
    f = zd / m / "rows.csv.gz"
    if not f.exists():
        return None
    I = pd.read_csv(zd / "items.csv", keep_default_na=False).set_index("item")
    R = pd.read_csv(f)
    R["y_char"] = I.CharacterNew.reindex(R["item"]).to_numpy()
    R["y_goal"] = I.Goal.reindex(R["item"]).to_numpy()
    R["s"] = R.question.map(POL) * R.r
    # batch adjustment: edited := batch-0 clean + (value - same-batch clean)
    clean0 = R[(R.op == "clean") & (R.batch == 0)].set_index(["item", "question"])
    for col, cb in (("s", None), ("readout", "readout_cb")):
        pass
    R["s_cb"] = R.question.map(POL) * R.r_cb
    ref_s = clean0.s.reindex(pd.MultiIndex.from_frame(R[["item", "question"]])).to_numpy()
    ref_ro = clean0.readout.reindex(pd.MultiIndex.from_frame(R[["item", "question"]])).to_numpy()
    R["s_adj"] = ref_s + (R.s - R.s_cb)
    R["ro_adj"] = ref_ro + (R.readout - R.readout_cb)
    C = R[(R.op == "clean") & (R.batch == 0)]
    summ = dict(model=m, parser_only=True, human_reviewed=False, behaviour={}, readout={}, baselines={}, ablation={})
    for sub, keep in (("with_pred", C.inclusion.isin(["eligible", "behavior_only"])), ("eligible", C.inclusion == "eligible")):
        Cs = C[keep]
        for q, g in Cs.groupby("question"):
            ylab = "y_goal" if q == "goal_x" else "y_char"
            res = behav(g[ylab].to_numpy(), g.s.to_numpy(), g.mass.to_numpy())
            res["by_story_auroc"] = {st: auc(h[ylab].to_numpy(), h.s.to_numpy()) for st, h in g.groupby("story")}
            res["leave_one_story_out_auroc"] = {st: auc(g[g.story != st][ylab].to_numpy(), g[g.story != st].s.to_numpy())
                                                for st in g.story.unique()}
            if q != "goal_x":
                res["auroc_vs_Goal"] = auc(g.y_goal.to_numpy(), g.s.to_numpy())
            summ["behaviour"][f"{sub}|{q}"] = res
        g = Cs[Cs.question == "diff"]
        summ["readout"][sub] = dict(auroc_CharacterNew=auc(g.y_char.to_numpy(), g.readout.to_numpy()),
                                    auroc_Goal=auc(g.y_goal.to_numpy(), g.readout.to_numpy()),
                                    corr_with_diff_answer=float(np.corrcoef(g.readout, g.s)[0, 1]))
        it = I.loc[g["item"]]
        y = it.CharacterNew.to_numpy()
        summ["baselines"][sub] = {
            "subject_named": auc(y, (it.subj_type == "named").astype(int).to_numpy()),
            "subject_implied(neg)": auc(y, -(it.subj_type == "implied").astype(int).to_numpy()),
            "has_capitalized_name": auc(y, it.has_capitalized_name.to_numpy()),
            "starts_sentence": auc(y, it.starts_sentence.to_numpy()),
            "begins_raymond": auc(y, it.begins_raymond.to_numpy()),
            "parser_different_named": auc(y, (it.parser_resolution == "different").astype(int).to_numpy()),
        }
    cells = I[I.inclusion == "eligible"]
    summ["char_x_goal_eligible"] = pd.crosstab(cells.CharacterNew, cells.Goal).to_dict()
    E = R[R.inclusion == "eligible"]
    if (E.op == "ablate:learned").any():
        proj = E[E.question == "diff"].drop_duplicates("item")[["proj_pre", "proj_post"]] if "proj_pre" in E else None
        if proj is not None:
            summ["projection"] = dict(pre_min=float(proj.proj_pre.min()), pre_max=float(proj.proj_pre.max()),
                                      post_min=float(proj.proj_post.min()), post_max=float(proj.proj_post.max()))
        for q, g in E.groupby("question"):
            if not (g.op == "ablate:learned").any():
                continue
            ylab = "y_goal" if q == "goal_x" else "y_char"
            sign = 2 * g[ylab] - 1
            g = g.assign(margin=sign * g.s_adj, ro_margin=sign * g.ro_adj)
            for val in ("margin", "ro_margin"):
                if val == "ro_margin" and q != "diff":
                    continue
                w = g.pivot_table(index=["item", "story", ylab], columns="op", values=val, aggfunc="mean")
                drop_l = w["clean"] - w["ablate:learned"]
                drop_r = w["clean"] - w["rotated"]
                D = (drop_l - drop_r).reset_index()
                D.columns = ["item", "story", "y", "D"]
                bal = lambda d: float(d.groupby("y").D.mean().mean())
                rng = np.random.default_rng(S.SEEDS["resampling"])
                boots = []
                for _ in range(2000):
                    bs = pd.concat([h.sample(len(h), replace=True, random_state=int(rng.integers(1 << 31)))
                                    for _, h in D.groupby(["story", "y"])])
                    boots.append(bal(bs))
                summ["ablation"][f"{q}|{val}"] = dict(
                    D_balanced=bal(D), ci95=[float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                    by_story={st: bal(h) for st, h in D.groupby("story")},
                    leave_one_story_out={st: bal(D[D.story != st]) for st in D.story.unique()},
                    by_class={int(k): float(v) for k, v in D.groupby("y").D.mean().items()}, n_items=int(len(D)))
        # Character x Goal: movement of character vs goal answers under the same edit
        mv = E[E.question.isin(["diff", "same", "team", "goal_x"])].pivot_table(index=["item", "question"], columns="op", values="s_adj", aggfunc="mean")
        mv = (mv["ablate:learned"] - mv["rotated"]).unstack()
        mv = mv.join(I[["CharacterNew", "Goal"]])
        summ["char_x_goal_movement"] = {f"C{c}G{g_}": dict(n=int(len(h)), d_diff=float(h["diff"].mean()),
                                                           d_goal=float(h["goal_x"].mean()), d_team=float(h["team"].mean()))
                                        for (c, g_), h in mv.groupby(["CharacterNew", "Goal"])}
    S.write_json(S.RUN / "zacks" / m / "summary.json", summ)
    return summ


def main():
    for m in ("granite2b", "mistral7b", "granite8b"):
        s = analyse(m)
        if s:
            print(m, {k: (round(v["auroc"], 3) if v["auroc"] else None) for k, v in s["behaviour"].items()}, s["readout"])


if __name__ == "__main__":
    main()
