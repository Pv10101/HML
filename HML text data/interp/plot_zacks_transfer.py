"""Plot step3b_sae_zacks.py results -> outputs/zacks_transfer.png."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from common import OUT

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"

NICE = {
    "SAE f41 x-1 (frozen)": "SAE f41 (frozen)",
    "SAE f604 x+1 (shortlist)": "SAE f604 (shortlist)",
    "SAE f1567 x-1 (shortlist)": "SAE f1567 (shortlist)",
    "SAE f7217 (control)": "SAE f7217 (control)",
    "meandiff L12 on x": "Mean-diff L12, x",
    "meandiff L12 on x_hat": "Mean-diff L12, SAE recon x̂",
    "meandiff L12 on x - x_hat": "Mean-diff L12, SAE error x − x̂",
    "meandiff L9 on x": "Mean-diff L9 (frozen probe layer)",
    "baseline: begins 'Raymond'": "Baseline: starts with “Raymond”",
    "baseline: starts sentence": "Baseline: starts a sentence",
}


def main():
    r = pd.read_csv(OUT / "zacks_sae_transfer.csv")
    r["label"] = r.score.map(NICE)
    r["is_base"] = r.score.str.startswith("baseline")
    r = r.sort_values(["is_base", "auc"], ascending=[False, True]).reset_index(drop=True)
    y = range(len(r))

    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True,
                               gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.06))

    for ax in (a, b):
        ax.axvline(0.5, color=AXIS, lw=1.2, zorder=1)
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_xlim(0.15, 0.9)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("AUC for CharacterNew (0.5 = chance)")

    # Panel A: pooled AUC with 95% bootstrap CI
    for i, row in r.iterrows():
        c = GRAY if row.is_base else BLUE
        a.plot([row.auc_lo, row.auc_hi], [i, i], color=c, lw=2, solid_capstyle="round", zorder=2)
        a.scatter(row.auc, i, s=64, color="white" if row.is_base else c, edgecolor=c, lw=2,
                  zorder=3)
        a.text(row.auc_hi + 0.012, i, f"{row.auc:.2f}", va="center", fontsize=9, color=INK2)
    a.set_yticks(list(y), r.label)
    a.set_title("All 757 clauses: AUC with 95% bootstrap CI", loc="left", fontsize=11, color=INK)

    # Panel B: within-strata AUC (surface cues held fixed); baselines are 0.5 by construction
    rb = r[~r.is_base]
    for col, c, name in (("auc_ray0_sent1", BLUE, "Sentence starts, not “Raymond” (n=338)"),
                         ("auc_ray1_sent1", ORANGE, "Sentence starts with “Raymond” (n=94)")):
        b.scatter(rb[col], rb.index, s=64, color=c, edgecolor="white", lw=2, zorder=3, label=name)
    for i, row in rb.iterrows():
        lo, hi = sorted((row.auc_ray0_sent1, row.auc_ray1_sent1))
        b.plot([lo, hi], [i, i], color=GRID, lw=2, zorder=2)
    b.set_title("Within strata: surface cues held fixed", loc="left", fontsize=11, color=INK)
    b.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK2, handletextpad=0.3)

    fig.suptitle("Synthetic-pair choices tested on Zacks et al. (2009) clauses: the layer-9 direction "
                 "transfers, the SAE features do not", x=0.01, ha="left", fontsize=12.5,
                 fontweight="semibold", color=INK)
    fig.text(0.01, 0.905, "Read at the first word of each clause, previous 3 clauses as context. "
             "Hollow gray = trivial surface-cue baselines. CharacterNew prevalence 0.30.",
             fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.2, right=0.985, top=0.83, bottom=0.11)
    out = OUT / "zacks_transfer.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
