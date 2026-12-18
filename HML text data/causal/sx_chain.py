"""Resumable per-condition chain (run inside one GPU allocation): everything after `extract`.

  python -I sx_chain.py --model granite2b --prompt zeroshot

Steps (each skipped if its output exists and is complete; failures go to jobs/failed.tsv and the
chain continues with independent steps):
  probes -> [B] patch readout -> select readout -> interv readout @selected, @anchor -> effects
         -> [A] if screen route in {behavior, graded}: patch behavior -> select behavior
                -> interv behavior @A-selected
            always (when a B site exists): interv behavior @B-selected  (linked comparison / weak-route
            fixed comparison at the primary internal site)
            else if no B endpoint and A weak: interv behavior @anchor (secondary diagnostic)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shiftlib as S  # noqa: E402

PY = sys.executable
HERE = Path(__file__).resolve().parent


def step(name, args, done_marker: Path):
    if done_marker.exists():
        print(f"[skip] {name}: {done_marker.name} exists", flush=True)
        return True
    print(f"[run ] {name}: {' '.join(args)}", flush=True)
    t0 = time.time()
    rc = subprocess.run([PY, "-I", *args], cwd=HERE).returncode
    with open(S.RUN / "jobs" / ("chain.tsv" if rc == 0 else "failed.tsv"), "a") as f:
        f.write(f"{time.strftime('%FT%T')}\t{name}\trc={rc}\t{(time.time() - t0) / 60:.1f}min\t{' '.join(args)}\n")
    return rc == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", required=True)
    a = ap.parse_args()
    m, p = a.model, a.prompt
    eff = S.RUN / "effects"
    mp = ["--model", m, "--prompt", p]

    step("probes", ["sx_probes.py", *mp], S.RUN / "probes" / f"{m}_{p}" / "readout_audit.json")
    ra = json.loads((S.RUN / "probes" / f"{m}_{p}" / "readout_audit.json").read_text())
    L = int(json.loads((Path(S.snapshot(m)) / "config.json").read_text())["num_hidden_layers"])
    anchor = S.depth(L, .25)

    bsite = None
    if ra["status"] == "usable":
        if step("patch_readout", ["sx_patch.py", *mp, "--outcome", "readout"], eff / f"patch_readout_{m}_{p}" / "meta.json") and \
           step("select_readout", ["sx_select.py", *mp, "--outcome", "readout"], eff / f"selection_readout_{m}_{p}.json"):
            sel = json.loads((eff / f"selection_readout_{m}_{p}.json").read_text())
            bsite = sel["selected"]["block"]
            for lab, k in (("bsite", bsite), ("anchor", anchor)):
                if lab == "anchor" and k == bsite:
                    continue
                d = eff / f"interv_readout_{m}_{p}_{lab}"
                if step(f"interv_readout_{lab}", ["sx_interv.py", *mp, "--outcome", "readout", "--block", str(k), "--label", lab],
                        d / "edits_meta.json"):
                    step(f"effects_readout_{lab}", ["sx_effects.py", str(d)], d / "effects.json")
    else:
        print("[B] no eligible readout endpoint: representation diagnostics only", flush=True)

    gate = S.RUN / "screen" / f"{m}_{p}" / "dev_gate.json"
    route = json.loads(gate.read_text())["route"] if gate.exists() else "pending"
    print(f"[A] screen route: {route}", flush=True)
    targets = []
    if route in ("behavior", "graded"):
        if step("patch_behavior", ["sx_patch.py", *mp, "--outcome", "behavior"], eff / f"patch_behavior_{m}_{p}" / "meta.json") and \
           step("select_behavior", ["sx_select.py", *mp, "--outcome", "behavior"], eff / f"selection_behavior_{m}_{p}.json"):
            targets.append(("asite", json.loads((eff / f"selection_behavior_{m}_{p}.json").read_text())["selected"]["block"]))
    if bsite is not None:
        targets.append(("bsite", bsite))
    elif route not in ("behavior", "graded"):
        targets.append(("anchor", anchor))
    seen = set()
    for lab, k in targets:
        if k in seen:
            continue
        seen.add(k)
        d = eff / f"interv_behavior_{m}_{p}_{lab}"
        if step(f"interv_behavior_{lab}", ["sx_interv.py", *mp, "--outcome", "behavior", "--block", str(k), "--label", lab],
                d / "edits_meta.json"):
            step(f"effects_behavior_{lab}", ["sx_effects.py", str(d)], d / "effects.json")
    print("chain finished", flush=True)


if __name__ == "__main__":
    main()
