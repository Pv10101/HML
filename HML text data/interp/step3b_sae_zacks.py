"""Transfer test: score the frozen synthetic-pair SAE choices on real Zacks (2009) clauses.

Nothing is selected here. Feature, sign, shortlist, control feature and probe layer come from
outputs/frozen_choices.json (written by step2/step3 on the synthetic train/dev pairs). Each Zacks
clause is shown with its previous 3 clauses (same story) in the same zero-shot prompt as the
synthetic cache, and the residual stream is read at the last token of the clause's first word.
Scores are oriented so higher = "shift", and evaluated against the human CharacterNew label.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from common import (CACHE_LAYERS, OUT, ROOT, JumpReLUSAE, Meter, build_prompt, load_model,
                    prompt_style, residual_hooks, token_index_for_char)

DATA_PATH = ROOT.parent / "Zacks2009-JEP-G-data copy.txt"
WINDOW = 3
LAYERS = (9, 12)
LABEL = "CharacterNew"
N_BOOT = 1000


def load_zacks() -> pd.DataFrame:
    d = pd.read_csv(DATA_PATH, sep="\t")
    d["Text"] = d["Text"].fillna("").astype(str).str.strip()
    parsed = d["Clause"].str.extract(r"^(?P<story>[A-Z])(?P<num>\d+)$")
    assert (parsed["story"] == d["Story"]).all() and d["Clause"].is_unique
    d["clause_num"] = parsed["num"].astype(int)
    d = d.sort_values(["Story", "clause_num"]).reset_index(drop=True)
    assert len(d) == 757, len(d)
    assert (d.groupby("Story").cumcount() + 1 == d.clause_num).all()
    prev_end = d.groupby("Story")["PuncTBin"].shift(1)
    d["starts_sentence"] = prev_end.fillna(1).astype(int)
    d["begins_raymond"] = d["Text"].str.lstrip("\"' ").str.match(r"Raymond\b").astype(int)
    pri = []
    for i in range(len(d)):
        lo = max(0, i - WINDOW)
        ctx = [d.Text[j] for j in range(lo, i) if d.Story[j] == d.Story[i] and d.Text[j]]
        pri.append(" ".join(ctx))
    d["prior"] = pri
    return d


def read_site(tok, text: str, offs, target: str) -> tuple[int, str]:
    tstart = text.rindex(target)
    m = re.search(r"[A-Za-z0-9]+", target)
    assert m, target
    word = m.group(0)
    return token_index_for_char(offs, tstart + m.end()), word


def cache(d: pd.DataFrame, style: str) -> np.ndarray:
    model, tok = load_model()
    n, dm = len(d), model.config.hidden_size if hasattr(model.config, "hidden_size") \
        else model.config.text_config.hidden_size
    A = np.zeros((n, len(LAYERS), dm), np.float32)
    shown = 0
    with Meter(f"zacks cache [{style}] ({n} clauses, w={WINDOW}, layers {LAYERS})"):
        for i, r in d.iterrows():
            text, ids, offs = build_prompt(tok, r.prior, r.Text, "A_change", style)
            si, word = read_site(tok, text, offs, r.Text)
            piece = tok.decode(ids[0, si]).strip()
            assert piece and word.endswith(piece), (r.Clause, word, piece)
            cap = {}
            with residual_hooks(model, cap, layers=LAYERS):
                model(input_ids=ids)
            A[i] = np.stack([cap[L][si].numpy() for L in LAYERS])
            if shown < 5:
                print(f"  {r.Clause}: site token {piece!r} (first word {word!r}) | {r.Text[:60]}")
                shown += 1
    return A


def synthetic_train(style: str):
    df = pd.read_csv(OUT / "stimuli.csv")
    acts = np.load(OUT / f"acts_subject_{style}.npy")
    return df, acts


def meandiff(df, X):
    tr = (df.split == "train").values
    y = df.label.values
    v = X[tr & (y == 1)].mean(0) - X[tr & (y == 0)].mean(0)
    return v / np.linalg.norm(v)


def shortlist_sign(df, F, j) -> int:
    tr = df[df.split == "train"].assign(v=F[(df.split == "train").values, j])
    p = tr.pivot(index="pair_id", columns="condition", values="v")
    dd = p["shift"] - p["noshift"]
    return 1 if (dd > 0).sum() >= (dd < 0).sum() else -1


def safe_auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def summarize(d: pd.DataFrame, scores: dict[str, np.ndarray]) -> pd.DataFrame:
    y = d[LABEL].values
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]
    rows = []
    for name, s in scores.items():
        rec = dict(score=name, auc=safe_auc(y, s), ap=float(average_precision_score(y, s)),
                   frac_nonzero=float((s != 0).mean()))
        b = np.array([safe_auc(y[ix], s[ix]) for ix in boots])
        rec["auc_lo"], rec["auc_hi"] = np.nanpercentile(b, [2.5, 97.5])
        for st, g in d.groupby("Story"):
            rec[f"auc_{st}"] = safe_auc(g[LABEL].values, s[g.index])
        for (br, ss), g in d.groupby(["begins_raymond", "starts_sentence"]):
            rec[f"auc_ray{br}_sent{ss}"] = safe_auc(g[LABEL].values, s[g.index])
        rows.append(rec)
    return pd.DataFrame(rows)


def main():
    style = prompt_style()
    frozen = json.loads((OUT / "frozen_choices.json").read_text())
    d = load_zacks()
    print(f"Zacks: {len(d)} clauses, {LABEL} prevalence {d[LABEL].mean():.3f} "
          f"(= AP of a random score); prompt style {style}")

    A = cache(d, style)
    np.save(OUT / "zacks_acts_subject.npy", A)
    X12 = torch.from_numpy(A[:, LAYERS.index(12)])
    X9 = A[:, LAYERS.index(9)]

    sae = JumpReLUSAE(frozen["sae_id"])
    F = sae.encode(X12)
    R = sae.decode(F)
    rel = float((((X12 - R) ** 2).sum(1) / (X12 ** 2).sum(1)).median())
    l0 = float((F > 0).float().sum(1).mean())
    print(f"SAE on Zacks first-word sites: median relMSE={rel:.3f} (synthetic {frozen['sae_relmse_trdev']}), "
          f"mean L0={l0:.1f}")

    sdf, sacts = synthetic_train(style)
    sF = sae.encode(torch.from_numpy(sacts[:, CACHE_LAYERS.index(12)])).numpy()
    Fn = F.numpy()
    feat, fsign = frozen["sae_feature"], frozen["sae_sign"]
    scores = {f"SAE f{feat} x{fsign:+d} (frozen)": Fn[:, feat] * fsign}
    for j in frozen["sae_shortlist"]:
        if j == feat:
            continue
        sg = shortlist_sign(sdf, sF, j)
        scores[f"SAE f{j} x{sg:+d} (shortlist)"] = Fn[:, j] * sg
    ctrl = frozen.get("control_feature")
    if ctrl is not None:
        scores[f"SAE f{ctrl} (control)"] = Fn[:, ctrl]
    v12 = torch.from_numpy(meandiff(sdf, sacts[:, CACHE_LAYERS.index(12)]))
    scores["meandiff L12 on x"] = (X12 @ v12).numpy()
    scores["meandiff L12 on x_hat"] = (R @ v12).numpy()
    scores["meandiff L12 on x - x_hat"] = ((X12 - R) @ v12).numpy()
    pl = frozen["probe_layer"]
    assert pl in LAYERS, pl
    scores[f"meandiff L{pl} on x"] = X9 @ meandiff(sdf, sacts[:, CACHE_LAYERS.index(pl)])
    scores["baseline: begins 'Raymond'"] = d.begins_raymond.values.astype(float)
    scores["baseline: starts sentence"] = d.starts_sentence.values.astype(float)

    per = d[["Clause", "Story", "Text", LABEL, "begins_raymond", "starts_sentence"]].copy()
    for k, s in scores.items():
        per[k] = s
    per.to_csv(OUT / "zacks_sae_scores.csv", index=False)

    res = summarize(d, scores)
    res.to_csv(OUT / "zacks_sae_transfer.csv", index=False)
    print("\nStrata sizes (begins_raymond, starts_sentence) -> n, CharacterNew rate:")
    print(d.groupby(["begins_raymond", "starts_sentence"])[LABEL].agg(["size", "mean"]).round(3).to_string())
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print("\n" + res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
