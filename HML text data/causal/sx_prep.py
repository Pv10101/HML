"""Per-model prep inside one GPU allocation: audit -> screen (both prompts) -> extract (both prompts).
Steps already complete are skipped; a failed audit stops the model (later stages depend on it).

  python -I sx_prep.py --model granite2b
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shiftlib as S  # noqa: E402
from sx_chain import step  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(S.MODELS))
    m = ap.parse_args().model
    aud = S.RUN / "audit" / m / "audit.json"
    gpu_done = aud.exists() and "numerics" in json.loads(aud.read_text())
    if not gpu_done:
        aud.unlink(missing_ok=True)  # CPU-only audit -> redo with GPU checks
    if not step(f"audit_{m}", ["sx_audit.py", "--model", m], aud):
        sys.exit("audit failed")
    a = json.loads(aud.read_text())
    print("audit checks:", json.dumps(a["checks"]), flush=True)
    if not a.get("all_checks_pass"):
        print("WARNING: some audit checks failed; see audit.json. Continuing: screens use only verified scoring "
              "(answer ids); patch stages must use full recomputation (already the case).", flush=True)
    ok = True
    for p in S.PROMPTS:
        ok &= step(f"screen_{m}_{p}", ["sx_screen.py", "--model", m, "--prompt", p],
                   S.RUN / "screen" / f"{m}_{p}" / "summary.json")
        ok &= step(f"extract_{m}_{p}", ["sx_extract.py", "--model", m, "--prompt", p],
                   S.RUN / "acts" / f"{m}_{p}" / "acts.npy")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
