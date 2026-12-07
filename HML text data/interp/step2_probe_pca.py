from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CACHE_LAYERS, OUT, Meter, prompt_style

CS = [0.001, 0.01, 0.1, 1.0]


def load():
    df = pd.read_csv(OUT / "stimuli.csv")
    st = prompt_style()
    sites = {"subject": np.load(OUT / f"acts_subject_{st}.npy"),
             "final": np.load(OUT / f"acts_final_A_change_{st}.npy")}
    return df, sites


def pair_acc(df, scores, mask):
    d = df[mask].assign(s=scores[mask])
    p = d.pivot(index="pair_id", columns="condition", values="s")
    return int((p["shift"] > p["noshift"]).sum()), len(p), p


def make(kind, C):
    if kind == "probe":
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    if kind == "pca4":
        return make_pipeline(PCA(n_components=4), StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    raise ValueError(kind)


def fit_score(kind, X, y, train, C=None):
    if kind == "meandiff":
        d = X[train & (y == 1)].mean(0) - X[train & (y == 0)].mean(0)
        return X @ d, d
    m = make(kind, C).fit(X[train], y[train])
    return m.decision_function(X), m


def choose_C(kind, X, y, df):
    tr = (df.split == "train").values
    best = None
    for C in CS:
        hits = 0
        for c in df[tr].construction.unique():
            fold_tr = tr & (df.construction != c).values
            fold_te = (df.construction == c).values
            s, _ = fit_score(kind, X, y, fold_tr, C)
            hits += pair_acc(df, s, fold_te)[0]
        if best is None or hits > best[1]:
            best = (C, hits)
    return best


def main():
    df, sites = load()
    y = df.label.values
    tr, dv = (df.split == "train").values, (df.split == "dev").values
    rows = []
    with Meter("probe+meandiff+pca4 (all layers, 2 sites)"):
        for site, A in sites.items():
            for li, L in enumerate(CACHE_LAYERS):
                X = A[:, li, :]
                for kind in ("probe", "meandiff", "pca4"):
                    if kind == "meandiff":
                        C, loco = None, None
                    else:
                        C, loco = choose_C(kind, X, y, df)
                    s, model = fit_score(kind, X, y, tr, C)
                    dev_hits, n, piv = pair_acc(df, s, dv)
                    percon = {c: int((piv.loc[[p for p in piv.index if p.startswith(c)]]
                                      .eval("shift > noshift")).sum())
                              for c in df[dv].construction.unique()}
                    rec = dict(site=site, layer=L, method=kind, C=C, train_loco=loco,
                               dev=f"{dev_hits}/{n}", dev_hits=dev_hits,
                               dev_median_margin=float((piv["shift"] - piv["noshift"]).median()),
                               **{f"dev_{c}": v for c, v in percon.items()})
                    if kind == "pca4":
                        rec["pca_var_explained"] = float(model[0].explained_variance_ratio_.sum())
                    rows.append(rec)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "probe_pca_dev.csv", index=False)
    with pd.option_context("display.width", 200):
        print(res.drop(columns=["dev_hits"]).to_string(index=False))

    sub = res[(res.site == "subject") & (res.method == "probe")].copy()
    sub["is12"] = sub.layer == 12
    best = sub.sort_values(["dev_hits", "dev_median_margin", "is12"], ascending=False).iloc[0]
    choice = {"probe_layer": int(best.layer), "probe_C": float(best.C),
              "pca4_C": float(res[(res.site == "subject") & (res.method == "pca4") & (res.layer == best.layer)].C.iloc[0]),
              "site": "subject"}
    path = OUT / "frozen_choices.json"
    d = json.loads(path.read_text()) if path.exists() else {}
    d.update(choice)
    path.write_text(json.dumps(d, indent=2))
    print("\nfrozen:", choice)


if __name__ == "__main__":
    main()
