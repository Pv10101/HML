
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CACHE_LAYERS, OUT, Meter, load_model, prompt_style, residual_hooks
from step2_probe_pca import choose_C

REPO, CC_ID = "google/gemma-scope-2-270m-it", "crosscoder/layer_5_9_12_15_width_65k_l0_medium"


class CrossCoder:
    def __init__(self):
        self.sh = [load_file(hf_hub_download(REPO, f"{CC_ID}/params_layer_{i}.safetensors")) for i in range(4)]

    def encode(self, xs: torch.Tensor) -> torch.Tensor:  # xs [N, 4, 640] -> [N, 65536]
        out = []
        for i, p in enumerate(self.sh):
            pre = xs[:, i].float() @ p["w_enc"] + p["b_enc"]
            out.append(pre * (pre > p["threshold"]))
        return torch.cat(out, 1)

    def decode(self, f: torch.Tensor) -> torch.Tensor:  # -> [N, 4, 640]
        n = self.sh[0]["w_enc"].shape[1]
        rec = sum(torch.einsum("nf,fld->nld", f[:, i * n:(i + 1) * n], p["w_dec"]) for i, p in enumerate(self.sh))
        return rec + torch.stack([p["b_dec"] for p in self.sh])[None]

    def dec_norms(self, j: int) -> np.ndarray:
        n = self.sh[0]["w_enc"].shape[1]
        return self.sh[j // n]["w_dec"][j % n].norm(dim=1).numpy()


def check_recon(cc):
    model, tok = load_model()
    text = ("Raymond walked very briskly onto the school grounds. Susan went by on her bike and "
            "said hello to Raymond in a pleasant tone. Susan fell in step behind him.")
    ids = tok(text, return_tensors="pt")["input_ids"]
    cap = {}
    with residual_hooks(model, cap):
        model(input_ids=ids)
    xs = torch.stack([cap[L][1:] for L in CACHE_LAYERS], 1)
    f = cc.encode(xs)
    rec = cc.decode(f)
    rel = ((xs - rec) ** 2).sum(-1) / (xs ** 2).sum(-1)
    print("crosscoder recon relMSE per layer (prose):", rel.median(0).values.numpy().round(3),
          " L0:", float((f > 0).sum(1).float().mean()))
    causal = [[float(cc.sh[i]["w_dec"][:, l].norm()) for l in range(4)] for i in range(4)]
    print("decoder norm, shard(row) -> output layer(col):\n", np.array(causal).round(1))


def pairdiff(df, v, mask):
    d = df[mask].assign(v=v[mask]).pivot(index="pair_id", columns="condition", values="v")
    return d["shift"] - d["noshift"]


def main():
    df = pd.read_csv(OUT / "stimuli.csv")
    A = np.load(OUT / f"acts_subject_{prompt_style()}.npy")
    y = df.label.values
    tr, dv, te = [(df.split == s).values for s in ("train", "dev", "test")]
    with Meter("crosscoder (load 801 MiB + encode + select)"):
        cc = CrossCoder()
        check_recon(cc)
        F = cc.encode(torch.from_numpy(A)).numpy()
        Fr = cc.decode(torch.from_numpy(F))
        # how much of the shift signal survives reconstruction (per layer, on train mean-diff dir)
        for li, L in enumerate(CACHE_LAYERS):
            X = A[:, li]
            u = X[tr & (y == 1)].mean(0) - X[tr & (y == 0)].mean(0)
            u /= np.linalg.norm(u)
            ptr, prc = pairdiff(df, X @ u, tr), pairdiff(df, Fr[:, li].numpy() @ u, tr)
            print(f"  layer {L}: share of train paired shift signal kept by crosscoder recon "
                  f"{(prc.values @ ptr.values) / (ptr.values @ ptr.values):.2f}")
        D = np.stack([pairdiff(df, F[:, j], tr).values for j in range(F.shape[1])], 1)
        pos, neg = (D > 0).sum(0), (D < 0).sum(0)
        cons = np.abs(pos - neg)
        eff = np.abs(D.mean(0)) / (D.std(0) + 1e-6)
        short = [int(j) for j in np.lexsort((-eff, -cons))[:3]]
        rows = []
        for j in short:
            sign = 1 if pos[j] >= neg[j] else -1
            dd = pairdiff(df, F[:, j] * sign, dv)
            rows.append(dict(latent=j, enc_layer=CACHE_LAYERS[j // 16384], sign=sign,
                             train=f"{max(pos[j], neg[j])}/24", dev=f"{int((dd > 0).sum())}/12",
                             dev_hits=int((dd > 0).sum()), dev_ties=int((dd == 0).sum()),
                             dev_median=float(dd.median()),
                             dec_norm_by_layer=cc.dec_norms(j).round(2).tolist()))
        sl = pd.DataFrame(rows)
        best = sl.sort_values(["dev_hits", "dev_median"], ascending=False).iloc[0]
    print(sl.drop(columns="dev_hits").to_string(index=False))
    j, sign = int(best.latent), int(best.sign)
    fz_path = OUT / "frozen_choices.json"
    fz = json.loads(fz_path.read_text())
    fz.update({"crosscoder_id": CC_ID, "crosscoder_latent": j, "crosscoder_sign": sign})
    fz_path.write_text(json.dumps(fz, indent=2))
    dt = pairdiff(df, F[:, j] * sign, te)
    per = {c: f"{int((dt[dt.index.str.startswith(c)] > 0).sum())}/6" for c in ("C7", "C8")}
    print(f"\nFROZEN latent {j}: TEST {int((dt > 0).sum())}/12 {per}, ties {int((dt == 0).sum())}")

    # probe given the same four layers
    Xc = A.reshape(len(A), -1)
    C, loco = choose_C("probe", Xc, y, df)
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(Xc[tr], y[tr])
    s = m.decision_function(Xc)
    for nm, mask in (("dev", dv), ("test", te)):
        d = pairdiff(df, s, mask)
        print(f"4-layer concat probe (C={C}) {nm}: {int((d > 0).sum())}/{len(d)}")
    out = dict(shortlist=sl.to_dict("records"), frozen=j, test=f"{int((dt > 0).sum())}/12", test_per=per)
    (OUT / "crosscoder_results.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
