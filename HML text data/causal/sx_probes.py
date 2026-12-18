"""Stage `probes` (CPU, per model x prompt): representation curves + frozen Study-B readout.

Inputs: results/<run>/acts/<model>_<prompt>/{acts.npy,index.csv}
Outputs: results/<run>/probes/<model>_<prompt>/
  curves.csv          site x block: dev strict pair acc, ties, story AUROC, train-threshold bal acc,
                      order-direction scores, cos(shift, order), residualized shift score
  curves_strata.csv   dev pair acc by construction and by (t_first of shift story) per site x block
  readout.npz/json    frozen L2-logistic readout (+ preprocessing, C, train ids) at the chosen endpoint
  readout_audit.json  dev audit of primary endpoint and, if needed, the preset alternatives
  meandiff_readout.npz  cross-check mean-difference readout at the same endpoint

  python -I sx_probes.py --model granite2b --prompt zeroshot
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score  # noqa: E402

import shiftlib as S  # noqa: E402

TOL = 1e-6
C_GRID = [0.01, 0.1, 1.0, 10.0]


def pair_frame(idx, score):
    w = idx.assign(s=score).pivot_table(index=["construction", "pair_id"], columns="condition", values="s")
    return (w["shift"] - w["no_shift"])


def pair_stats(idx, score):
    g = pair_frame(idx, score)
    return dict(pair_correct=int((g > TOL).sum()), pairs=int(len(g)), pair_acc=float((g > TOL).mean()),
                ties=int((g.abs() <= TOL).sum()), mean_gap=float(g.mean()),
                constructions_positive=int((g.groupby(level=0).mean() > TOL).sum()),
                n_constructions=int(g.index.get_level_values(0).nunique()))


def within_pair_dir(X, idx):
    """Unit vector of construction-equal-weighted mean of (h_shift - h_no_shift)."""
    parts = []
    for c, g in idx.groupby("construction"):
        a = g[g.condition == "shift"].set_index("pair_id")
        b = g[g.condition == "no_shift"].set_index("pair_id")
        common = a.index.intersection(b.index)
        parts.append((X[a.loc[common, "row"].to_numpy()] - X[b.loc[common, "row"].to_numpy()]).mean(0))
    v = np.mean(parts, 0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v, float(n)


def order_dir(X, idx):
    """Mention-order direction: within label and item, t_first=1 minus t_first=0 (canon vs flip of the
    same item i), construction-equal weights."""
    parts = []
    item = idx.pair_id.str.replace(r"_(canon|flip)$", "", regex=True)
    tmp = idx.assign(item=item)
    for c, g in tmp.groupby("construction"):
        diffs = []
        for (it, lab), h in g.groupby(["item", "label"]):
            if set(h.t_first) == {0, 1}:
                diffs.append(X[h[h.t_first == 1].row.iloc[0]] - X[h[h.t_first == 0].row.iloc[0]])
        if diffs:
            parts.append(np.mean(diffs, 0))
    v = np.mean(parts, 0)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v, float(n)


def story_metrics(y, s, thr):
    auc = float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")
    pred = s > thr
    rec1, rec0 = float(pred[y == 1].mean()), float((~pred)[y == 0].mean())
    return dict(auroc=auc, bal_acc=(rec1 + rec0) / 2, recall_shift=rec1, recall_no_shift=rec0)


def curves(A, idx, sites):
    tr = idx[idx.split == "train"]
    dv = idx[idx.split == "dev"]
    rows, strata = [], []
    for si, site in enumerate(sites):
        for k in range(A.shape[2]):
            X = A[:, si, k]
            mu = X[tr.row].mean(0)
            u, unorm = within_pair_dir(X, tr)
            o, onorm = order_dir(X, tr)
            st = (X - mu) @ u
            so = (X - mu) @ o
            ptr = st[tr.row]
            thr = (ptr[tr.label == 1].mean() + ptr[tr.label == 0].mean()) / 2
            cos = float(u @ o)
            resid = u - cos * o
            rn = float(np.linalg.norm(resid))
            sr = (X - mu) @ (resid / rn) if rn > 1e-6 else np.zeros(len(X))
            ds = pair_stats(dv, st[dv.row])
            # order direction scored on dev order contrasts within label (story AUROC for t_first)
            ord_auc = float(roc_auc_score(dv.t_first, so[dv.row]))
            rows.append(dict(site=site, block=k, dir_norm=unorm, order_dir_norm=onorm, cos_shift_order=cos,
                             dev_pair_acc=ds["pair_acc"], dev_pair_correct=ds["pair_correct"], dev_ties=ds["ties"],
                             dev_mean_gap=ds["mean_gap"], dev_constructions_positive=ds["constructions_positive"],
                             train_pair_acc=pair_stats(tr, st[tr.row])["pair_acc"],
                             **{f"dev_story_{m}": v for m, v in story_metrics(dv.label.to_numpy(), st[dv.row], thr).items()},
                             dev_pair_acc_order_dir=pair_stats(dv, so[dv.row])["pair_acc"],
                             dev_story_auroc_order_dir_for_shift=float(roc_auc_score(dv.label, so[dv.row])),
                             dev_order_auroc_for_tfirst=ord_auc,
                             resid_norm_frac=rn, dev_pair_acc_residualized=pair_stats(dv, sr[dv.row])["pair_acc"]))
            g = pair_frame(dv, st[dv.row])
            tf = dv[dv.condition == "shift"].set_index("pair_id").t_first
            for c, v in g.groupby(level=0):
                strata.append(dict(site=site, block=k, stratum="construction", value=c, pair_acc=float((v > TOL).mean()),
                                   mean_gap=float(v.mean())))
            for t, v in g.groupby(g.index.get_level_values(1).map(tf)):
                strata.append(dict(site=site, block=k, stratum="shift_story_t_first", value=int(t),
                                   pair_acc=float((v > TOL).mean()), mean_gap=float(v.mean())))
    return pd.DataFrame(rows), pd.DataFrame(strata)


class FrozenReadout:
    """Train-only standardisation + L2 logistic. decision() returns log-odds of shift."""

    def __init__(self, mean, scale, coef, intercept, C, block, site, train_ids):
        self.mean, self.scale, self.coef, self.intercept = mean, scale, coef, intercept
        self.C, self.block, self.site, self.train_ids = C, block, site, train_ids

    def decision(self, X):
        return ((X - self.mean) / self.scale) @ self.coef + self.intercept

    def save(self, path):
        np.savez(path, mean=self.mean, scale=self.scale, coef=self.coef, intercept=self.intercept)
        S.write_json(path.with_suffix(".json"), dict(C=self.C, block=self.block, site=self.site, train_ids=self.train_ids,
                                                     orientation="positive = shift", units="log-odds",
                                                     sha256=S.sha256_file(path)))

    @classmethod
    def load(cls, path):
        z, j = np.load(path), json.loads(Path(path).with_suffix(".json").read_text())
        return cls(z["mean"], z["scale"], z["coef"], float(z["intercept"]), j["C"], j["block"], j["site"], j["train_ids"])


def fit_logistic(X, y, w=None, C=1.0):
    mean = X.mean(0)
    scale = X.std(0)
    scale[scale < 1e-8] = 1.0
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=10000, tol=1e-6)
    m.fit((X - mean) / scale, y)
    return mean, scale, m.coef_[0], float(m.intercept_[0])


def choose_C(X, y, groups):
    res = {}
    for C in C_GRID:
        losses = []
        for g in np.unique(groups):
            te = groups == g
            mean, scale, coef, b = fit_logistic(X[~te], y[~te], C=C)
            z = ((X[te] - mean) / scale) @ coef + b
            p = 1 / (1 + np.exp(-z))
            losses.append(log_loss(y[te], np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1]))
        res[C] = float(np.mean(losses))
    best = min(C_GRID, key=lambda c: (round(res[c], 12), c))
    return best, res


def readout_at(A, idx, sites, block, site="pos_target_end"):
    tr = idx[idx.split == "train"]
    dv = idx[idx.split == "dev"]
    si = sites.index(site)
    X = A[:, si, block].astype(np.float64)
    C, cv = choose_C(X[tr.row], tr.label.to_numpy(), tr.construction.to_numpy())
    mean, scale, coef, b = fit_logistic(X[tr.row], tr.label.to_numpy(), C=C)
    ro = FrozenReadout(mean, scale, coef, b, C, block, site, tr.story_id.tolist())
    z = ro.decision(X)
    ps = pair_stats(dv, z[dv.row])
    sm = story_metrics(dv.label.to_numpy(), z[dv.row], 0.0)
    g = pair_frame(dv, z[dv.row])
    audit = dict(block=block, site=site, C=C, cv_logloss=cv, **ps, **{f"story_{k}": v for k, v in sm.items()},
                 margins=dict(q05=float(g.quantile(.05)), median=float(g.median()), q95=float(g.quantile(.95))),
                 per_construction=g.groupby(level=0).agg(["mean", lambda v: float((v > TOL).mean())])
                 .rename(columns={"<lambda_0>": "pair_acc"}).to_dict("index"),
                 train_pair_acc=pair_stats(tr, z[tr.row])["pair_acc"])
    audit["usable"] = bool(ps["pair_correct"] >= 60 and sm["auroc"] >= .75 and ps["constructions_positive"] >= 5)
    return ro, audit, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--prompt", required=True, choices=S.PROMPTS)
    a = ap.parse_args()
    src = S.RUN / "acts" / f"{a.model}_{a.prompt}"
    out = S.RUN / "probes" / f"{a.model}_{a.prompt}"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((src / "meta.json").read_text())
    A = np.load(src / "acts.npy", mmap_mode="r")
    idx = pd.read_csv(src / "index.csv", keep_default_na=False)
    idx["row"] = np.arange(len(idx))
    sites, L = meta["sites"], meta["blocks"]
    # demo exclusion (fewshot): none of the train stories equal a demonstration (audit); assert it stays so
    assert not S.fewshot_demo_pairs(idx)

    cur, strata = curves(A, idx, sites)
    S.write_csv(out / "curves.csv", cur)
    S.write_csv(out / "curves_strata.csv", strata)

    order = [("primary", S.depth(L, .75)), ("alt_50", S.depth(L, .5)), ("alt_last", L)]
    audits, chosen = [], None
    for name, k in order:
        ro, au, z = readout_at(A, idx, sites, k)
        au["name"] = name
        audits.append(au)
        if au["usable"]:
            chosen = (name, ro, au)
            break
    res = dict(model=a.model, prompt=a.prompt, blocks=L, evaluated=audits,
               chosen=None if chosen is None else dict(name=chosen[0], block=chosen[1].block, exploratory=chosen[0] != "primary"),
               status="usable" if chosen else "no_eligible_endpoint_representation_diagnostics_only")
    if chosen:
        chosen[1].save(out / "readout.npz")
        # cross-check mean-difference readout at the same endpoint
        tr = idx[idx.split == "train"]
        X = A[:, sites.index("pos_target_end"), chosen[1].block].astype(np.float64)
        u, _ = within_pair_dir(X, tr)
        mu = X[tr.row].mean(0)
        sd = float(((X[tr.row] - mu) @ u).std())
        np.savez(out / "meandiff_readout.npz", u=u, mu=mu, sd=sd)
        dv = idx[idx.split == "dev"]
        res["meandiff_cross_check_dev"] = pair_stats(dv, ((X - mu) @ u / sd)[dv.row])
        # disjoint construction halves: fit logistic on half A, mean-diff on half B and vice versa
        cons = sorted(tr.construction.unique())
        rng = np.random.default_rng(S.SEEDS["controls"])
        perm = list(rng.permutation(cons))
        halves = [perm[: len(perm) // 2], perm[len(perm) // 2:]]
        hx = []
        for h in (0, 1):
            ta = tr[tr.construction.isin(halves[h])]
            tb = tr[tr.construction.isin(halves[1 - h])]
            mean, scale, coef, b = fit_logistic(X[ta.row], ta.label.to_numpy(), C=chosen[1].C)
            ub, _ = within_pair_dir(X, tb)
            cos = float((coef / np.linalg.norm(coef)) @ ub)
            zz = ((X - mean) / scale) @ coef + b
            hx.append(dict(logistic_half=halves[h], direction_half=halves[1 - h],
                           cos_logistic_vs_direction=cos, dev=pair_stats(dv, zz[dv.row])))
        res["construction_halves"] = hx
        # out-of-fold readouts for ranking TRAIN sites in Study B: for each train construction c, a
        # fresh readout fitted on the other nine with inner grouped C selection
        oof = {}
        (out / "oof").mkdir(exist_ok=True)
        for c in cons:
            rest = tr[tr.construction != c]
            Cc, _ = choose_C(X[rest.row], rest.label.to_numpy(), rest.construction.to_numpy())
            mean, scale, coef, b = fit_logistic(X[rest.row], rest.label.to_numpy(), C=Cc)
            r_c = FrozenReadout(mean, scale, coef, b, Cc, chosen[1].block, "pos_target_end", rest.story_id.tolist())
            r_c.save(out / "oof" / f"{c}.npz")
            held = tr[tr.construction == c]
            oof[c] = dict(C=Cc, heldout=pair_stats(held, r_c.decision(X[held.row])))
        res["oof_readouts"] = oof
    S.write_json(out / "readout_audit.json", res)
    best = cur.loc[cur.groupby("site").dev_pair_acc.idxmax()][["site", "block", "dev_pair_acc", "dev_story_auroc"]]
    print(best.to_string(index=False))
    for au in audits:
        print(f"endpoint {au['name']} B{au['block']}: pairs {au['pair_correct']}/{au['pairs']} AUROC {au['story_auroc']:.3f} "
              f"cons+ {au['constructions_positive']}/{au['n_constructions']} C={au['C']} usable={au['usable']}")
    print("status:", res["status"], "wrote", out)


if __name__ == "__main__":
    main()
