"""Stage `extract` (per model x prompt): residual states at pre-question sites, all of B0..BL.

One forward per story on the prompt truncated after the target clause (question-independent
prefix; the audit verified it is identical across the five questions). Stores float32.

Output: results/<run>/acts/<model>_<prompt>/acts.npy   [n_story, n_site, L+1, d]
        index.csv (story rows + per-story positions), meta.json (sites, prefix hashes)
acts/ is large and git-ignored.

  python -I sx_extract.py --model granite2b --prompt zeroshot
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import shiftlib as S  # noqa: E402

SITES = ["pos_prior_subject", "pos_other", "pos_target_name_poss", "pos_prior_end", "pos_pre_target",
         "pos_subject", "pos_subject_next", "pos_target_end"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    ap.add_argument("--prompt", required=True, choices=S.PROMPTS)
    a = ap.parse_args()
    out = S.RUN / "acts" / f"{a.model}_{a.prompt}"
    out.mkdir(parents=True, exist_ok=True)
    tok = S.load_tok(a.model)
    df = S.load_trainside()
    P, D, ids_all = S.positions(tok, df, a.prompt, "diff")
    model = S.load_model(a.model)
    L = S.n_blocks(model)
    d = model.config.hidden_size
    A = np.lib.format.open_memmap(out / "acts.npy.tmp", mode="w+", dtype=np.float32, shape=(len(df), len(SITES), L + 1, d))
    for i in range(len(df)):
        end = int(P.at[i, "pos_target_end"])
        ids = torch.tensor([ids_all[i][: end + 1]], device="cuda")
        st = S.forward_states(model, ids)["states"][:, 0]  # [L+1, T, d]
        pos = torch.tensor([int(P.at[i, s]) for s in SITES], device="cuda")
        A[i] = st[:, pos].permute(1, 0, 2).float().cpu().numpy()
        if i % 64 == 0:
            print(f"  {i}/{len(df)}", flush=True)
    A.flush()
    del A
    (out / "acts.npy.tmp").replace(out / "acts.npy")
    idx = pd.concat([df, P], axis=1)
    idx["length_mismatch"] = idx.pair_id.map(D.set_index("pair_id").equal_length.map(lambda x: not x))
    idx["token_aligned"] = idx.pair_id.map(D.set_index("pair_id").aligned)
    S.write_csv(out / "index.csv", idx)
    S.write_json(out / "meta.json", dict(model=S.MODELS[a.model], prompt=a.prompt, sites=SITES, blocks=L, d=d,
                                         convention="axis2: 0=E, k=after block k", env=S.env_info(),
                                         data_sha256=S.sha256_file(S.DATA / "stimuli_trainside.csv")))
    print("wrote", out)


if __name__ == "__main__":
    main()
