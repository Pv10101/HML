"""Build the confirmation lock (or a draft listing unmet prerequisites). Never reads sealed CONTENTS.

The sealed file is only hashed (bytes), as at audit time. Output:
  results/<run>/confirmation.lock.json         when every prerequisite is met
  results/<run>/confirmation.lock.draft.json   otherwise (same content + 'missing')

  python -I sx_lock.py
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shiftlib as S  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = S.RUN
CONDS = [(m, p) for m in ("granite2b", "mistral7b", "granite8b") for p in S.PROMPTS]


def sha(p):
    p = Path(p)
    return S.sha256_file(p) if p.exists() else None


def J(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def main():
    missing, conds = [], {}
    for m, p in CONDS:
        c = {}
        gate = J(RUN / "screen" / f"{m}_{p}" / "dev_gate.json")
        c["route"] = gate["route"] if gate else None
        audit = J(RUN / "audit" / m / "audit.json")
        c["answer_ids"] = dict(yes=audit["yes_id"], no=audit["no_id"]) if audit else None
        ra = J(RUN / "probes" / f"{m}_{p}" / "readout_audit.json")
        c["readout"] = dict(status=ra["status"] if ra else None, npz_sha256=sha(RUN / "probes" / f"{m}_{p}" / "readout.npz"),
                            json=J(RUN / "probes" / f"{m}_{p}" / "readout.json"))
        if not ra or ra["status"] != "usable":
            missing.append(f"{m}_{p}: usable frozen readout")
        for outcome in ("readout", "behavior"):
            f = RUN / "effects" / f"selection_{outcome}_{m}_{p}.json"
            sel = J(f)
            need = outcome == "readout" or c["route"] in ("behavior", "graded")
            c[f"site_{outcome}"] = dict(selected=sel["selected"] if sel else None, anchor=sel.get("anchor") if sel else None,
                                        sha256=sha(f), required=need)
            if need and not sel:
                missing.append(f"{m}_{p}: {outcome} site selection")
        eff = RUN / "effects" / f"interv_readout_{m}_{p}_bsite" / "effects.json"
        c["dev_readout_intervention_sha256"] = sha(eff)
        if not eff.exists():
            missing.append(f"{m}_{p}: dev readout intervention at the selected site")
        src = RUN / "acts" / f"{m}_{p}"
        c["train_acts"] = dict(index_sha256=sha(src / "index.csv"), meta_sha256=sha(src / "meta.json"),
                               acts_bytes=(src / "acts.npy").stat().st_size if (src / "acts.npy").exists() else None)
        conds[f"{m}_{p}"] = c
    for m in ("granite2b", "mistral7b"):
        if not (RUN / "audit" / f"numerics_{m}" / "summary.json").exists():
            missing.append(f"numerics audit {m}")
    if not (RUN / "confirm_smoke" / "pseudo_holdout_ok.json").exists():
        missing.append("confirmation runner (sx_confirm.py) smoke-tested on a train pseudo-holdout: NOT YET IMPLEMENTED")
    proto = RUN / "protocol.yaml"
    sealed = HERE / "data" / "sealed" / "stimuli_sealed.csv"
    lock = dict(
        created=dt.datetime.now().isoformat(timespec="seconds"), run_id=S.RUN_ID,
        note="Sealed contents never opened. Sealed file hashed only.",
        protocol_sha256=sha(proto),
        data=dict(trainside_sha256=sha(HERE / "data" / "stimuli_trainside.csv"), manifest_sha256=sha(HERE / "data" / "manifest.json"),
                  sealed_sha256=sha(sealed)),
        code={f.name: sha(f) for f in sorted(HERE.glob("*.py"))},
        models={k: dict(id=v["id"], rev=v.get("rev")) for k, v in S.MODELS.items()},
        seeds=S.SEEDS,
        controls=dict(rotated=200, random=200, shuffled_label=200, leace="rank-1, Ledoit-Wolf, floor 1e-6*max",
                      steer_alphas=[-2, -1, -0.5, 0, 0.5, 1, 2], fixed_batch="32 zero-shot / 8 four-shot, row 0 clean, batch_adjust"),
        contrasts=dict(primary_B="D = A(learned mean-ablation) - mean_j A(rotated_j) on the frozen-readout pair gap, selected site",
                       primary_A="same contrast on the signed answer gap, mean of diff and same wordings",
                       inference="10k hierarchical bootstrap (construction, then pair), seed 1731; leave-one-construction-out"),
        coverage="all sealed pairs; token-misaligned pairs reported separately (sensitivity), never silently dropped",
        conditions=conds, missing=missing)
    out = RUN / ("confirmation.lock.json" if not missing else "confirmation.lock.draft.json")
    S.write_json(out, lock)
    print(out.name, "missing:", missing)


if __name__ == "__main__":
    main()
