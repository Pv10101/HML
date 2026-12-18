"""CPU: exploratory cross-layer / cross-prompt representation analysis on cached activations.

Per model (and prompt where both exist):
  * cross-layer transfer: mean-difference shift direction fitted on TRAIN at block i, scored on DEV at
    block j (pair accuracy; invariant to centering), for the target subject and clause end
  * cross-prompt: zero-shot direction -> four-shot dev acts at the same block (and reverse); frozen
    zero-shot B-readout applied to four-shot dev clause-end acts (and reverse)
  * shift/order cosine and order-residualized probe curves (from probes/*/curves.csv)
Outputs: results/<run>/xlayer/<model>_*.csv and figures/xlayer_*.png

  python -I sx_xlayer.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import shiftlib as S  # noqa: E402
from sx_probes import FrozenReadout, pair_stats, within_pair_dir  # noqa: E402

SITES = ["pos_subject", "pos_target_end"]


def load(m, p):
    src = S.RUN / "acts" / f"{m}_{p}"
    if not (src / "acts.npy").exists():
        return None
    meta = json.loads((src / "meta.json").read_text())
    idx = pd.read_csv(src / "index.csv", keep_default_na=False)
    idx["row"] = np.arange(len(idx))
    return np.load(src / "acts.npy", mmap_mode="r"), idx, meta


def main():
    out = S.RUN / "xlayer"
    out.mkdir(parents=True, exist_ok=True)
    figs = S.RUN / "figures"
    figs.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summary = {}
    for m in ("granite2b", "mistral7b", "granite8b"):
        data = {p: load(m, p) for p in S.PROMPTS}
        if data["zeroshot"] is None:
            continue
        for p, dd in data.items():
            if dd is None:
                continue
            A, idx, meta = dd
            tr, dv = idx[idx.split == "train"], idx[idx.split == "dev"]
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
            for ax, site in zip(axes, SITES):
                si = meta["sites"].index(site)
                Lp1 = A.shape[2]
                dirs = [within_pair_dir(np.asarray(A[:, si, k], np.float64), tr)[0] for k in range(Lp1)]
                M = np.full((Lp1, Lp1), np.nan)
                for j in range(Lp1):
                    Xj = np.asarray(A[dv.row.to_numpy(), si, j], np.float64)
                    for i in range(Lp1):
                        M[i, j] = pair_stats(dv.assign(row=np.arange(len(dv))), Xj @ dirs[i])["pair_acc"]
                pd.DataFrame(M).to_csv(out / f"{m}_{p}_{site}_transfer.csv")
                im = ax.imshow(M, origin="lower", vmin=0, vmax=1, cmap="viridis")
                ax.set_xlabel("evaluated at block j (dev)")
                ax.set_ylabel("direction fitted at block i (train)")
                ax.set_title(f"{m} {p} {site}")
                summary[f"{m}|{p}|{site}"] = {"diag_mean": float(np.nanmean(np.diag(M)[1:])),
                                                  "offdiag_ge_0.9_frac": float(np.mean(M[1:, 1:] >= .9))}
            fig.colorbar(im, ax=axes, shrink=.8, label="dev pair accuracy")
            plt.savefig(figs / f"xlayer_{m}_{p}.png", dpi=110)
            plt.close(fig)
        # cross-prompt transfer
        if data["fewshot4"] is not None:
            rows = []
            for src_p, dst_p in (("zeroshot", "fewshot4"), ("fewshot4", "zeroshot")):
                As, idxs, meta = data[src_p]
                Ad, idxd, _ = data[dst_p]
                trs = idxs[idxs.split == "train"]
                dvd = idxd[idxd.split == "dev"]
                for site in SITES:
                    si = meta["sites"].index(site)
                    for k in range(As.shape[2]):
                        u, _ = within_pair_dir(np.asarray(As[:, si, k], np.float64), trs)
                        sc = np.asarray(Ad[dvd.row.to_numpy(), si, k], np.float64) @ u
                        own, _ = within_pair_dir(np.asarray(Ad[:, si, k], np.float64), idxd[idxd.split == "train"])
                        sc_own = np.asarray(Ad[dvd.row.to_numpy(), si, k], np.float64) @ own
                        d0 = dvd.assign(row=np.arange(len(dvd)))
                        rows.append(dict(src=src_p, dst=dst_p, site=site, block=k, transfer_pair_acc=pair_stats(d0, sc)["pair_acc"],
                                         own_pair_acc=pair_stats(d0, sc_own)["pair_acc"], cos=float(u @ own)))
                rp = S.RUN / "probes" / f"{m}_{src_p}" / "readout.npz"
                if rp.exists():
                    ro = FrozenReadout.load(rp)
                    z = ro.decision(np.asarray(Ad[dvd.row.to_numpy(), meta["sites"].index("pos_target_end"), ro.block], np.float64))
                    d0 = dvd.assign(row=np.arange(len(dvd)))
                    summary[f"{m}|frozen_readout_{src_p}->{dst_p}"] = dict(**pair_stats(d0, z),
                                                                           story_auroc=float(roc_auc_score(dvd.label, z)))
            X = pd.DataFrame(rows)
            S.write_csv(out / f"{m}_cross_prompt.csv", X)
            fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
            for ax, site in zip(axes, SITES):
                for (sp, dp), g in X[X.site == site].groupby(["src", "dst"]):
                    ax.plot(g.block, g.transfer_pair_acc, label=f"{sp}->{dp}")
                    ax.plot(g.block, g.own_pair_acc, ls=":", label=f"{dp} own")
                ax.set_title(f"{m} cross-prompt, {site}")
                ax.set_xlabel("block")
                ax.set_ylabel("dev pair acc")
                ax.set_ylim(0, 1.02)
                ax.legend(fontsize=7)
            plt.tight_layout()
            plt.savefig(figs / f"xprompt_{m}.png", dpi=110)
            plt.close(fig)
    # shift/order cosine + residualized curves from probes
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for f in sorted((S.RUN / "probes").glob("*/curves.csv")):
        c = pd.read_csv(f)
        c = c[c.site == "pos_subject"]
        axes[0].plot(c.block / c.block.max(), c.cos_shift_order, label=f.parent.name)
        axes[1].plot(c.block / c.block.max(), c.dev_pair_acc_residualized, label=f.parent.name)
    axes[0].set_title("cos(shift, order) at target subject")
    axes[1].set_title("order-residualized shift direction: dev pair acc")
    for ax in axes:
        ax.set_xlabel("relative depth")
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(figs / "shift_order_overlap.png", dpi=110)
    S.write_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
