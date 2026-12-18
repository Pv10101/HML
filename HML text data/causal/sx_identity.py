"""CPU, exploratory: layerwise linear accessibility of previous- and current-subject IDENTITY.

TRAIN stories only (8 recurring names; dev names are disjoint so a name classifier cannot transfer).
Leave-one-construction-out: per fold, PCA(64) + multinomial logistic regression on name labels, fitted
on the other constructions. Score = 2-way accuracy: is the classifier's logit higher for the correct
name than for the story's other name?  Targets: prior subject, current (target) subject.
Sites: pos_prior_end, pos_subject, pos_target_end; every block. Reported by condition (shift = the two
identities differ).
Output: results/<run>/identity/<model>_<prompt>.csv, figures/identity_<model>_<prompt>.png

  python -I sx_identity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

import shiftlib as S  # noqa: E402

SITES = ["pos_prior_end", "pos_subject", "pos_target_end"]


def run(m, p):
    src = S.RUN / "acts" / f"{m}_{p}"
    if not (src / "acts.npy").exists():
        return None
    meta = json.loads((src / "meta.json").read_text())
    A = np.load(src / "acts.npy", mmap_mode="r")
    idx = pd.read_csv(src / "index.csv", keep_default_na=False)
    idx["row"] = np.arange(len(idx))
    st = S.load_trainside().set_index("story_id")
    tr = idx[idx.split == "train"].copy()
    for c in ("prior_subject", "target_name", "other"):
        tr[c] = st.loc[tr.story_id, c].to_numpy()
    names = sorted(set(tr.prior_subject) | set(tr.target_name) | set(tr.other))
    nid = {n: i for i, n in enumerate(names)}
    recs = []
    for site in SITES:
        si = meta["sites"].index(site)
        for k in range(A.shape[2]):
            X = np.asarray(A[tr.row.to_numpy(), si, k], np.float32)
            for target in ("prior_subject", "target_name"):
                y = tr[target].map(nid).to_numpy()
                # the story's other candidate: names are {target_name, other}; prior_subject is one of them
                alt = (np.where(tr.prior_subject == tr.target_name, tr.other, tr.target_name) if target == "prior_subject"
                       else tr.other.to_numpy())
                alt = pd.Series(alt).map(nid).to_numpy()
                assert (alt != y).all(), "alternative equals the correct name"
                hit = np.zeros(len(tr))
                for c in tr.construction.unique():
                    te = (tr.construction == c).to_numpy()
                    if len(set(y[~te])) < 2 or not set(y[te]) <= set(y[~te]):
                        hit[te] = np.nan
                        continue
                    pca = PCA(64, random_state=0).fit(X[~te])
                    clf = LogisticRegression(C=1.0, max_iter=2000).fit(pca.transform(X[~te]), y[~te])
                    cols = {cl: j for j, cl in enumerate(clf.classes_)}
                    D = clf.decision_function(pca.transform(X[te]))
                    yc = np.array([D[i, cols[v]] if v in cols else -np.inf for i, v in enumerate(y[te])])
                    ya = np.array([D[i, cols[v]] if v in cols else -np.inf for i, v in enumerate(alt[te])])
                    hit[te] = (yc > ya).astype(float)
                for cond in ("shift", "no_shift"):
                    msk = (tr.condition == cond).to_numpy()
                    recs.append(dict(model=m, prompt=p, site=site, block=k, target=target, condition=cond,
                                     acc2=float(np.nanmean(hit[msk])), n=int(np.isfinite(hit[msk]).sum())))
    return pd.DataFrame(recs)


def main():
    out = S.RUN / "identity"
    out.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for m in ("granite2b", "mistral7b", "granite8b"):
        for p in S.PROMPTS:
            R = run(m, p)
            if R is None:
                continue
            S.write_csv(out / f"{m}_{p}.csv", R)
            fig, axes = plt.subplots(1, len(SITES), figsize=(14, 3.6), sharey=True)
            for ax, site in zip(axes, SITES):
                for (t, c), g in R[R.site == site].groupby(["target", "condition"]):
                    ax.plot(g.block, g.acc2, label=f"{t} | {c}", ls="-" if t == "prior_subject" else "--")
                ax.axhline(.5, c="k", lw=.6)
                ax.set_title(f"{m} {p} {site}")
                ax.set_xlabel("block")
                ax.set_ylim(0, 1.02)
            axes[0].set_ylabel("2-way identity acc (LOCO, train)")
            axes[-1].legend(fontsize=7)
            plt.tight_layout()
            plt.savefig(S.RUN / "figures" / f"identity_{m}_{p}.png", dpi=110)
            plt.close(fig)
            print(m, p, R[(R.site == "pos_target_end")].groupby(["target", "condition"]).acc2.max().round(2).to_dict(), flush=True)


if __name__ == "__main__":
    main()
