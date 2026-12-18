"""GPU smoke test of the intervention + effects stages (1 dev pair, 3 controls), granite-2B zero-shot.
Writes under effects/*_smoke and removes nothing else.   python -I sx_smoke.py"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
common = ["--model", "granite2b", "--prompt", "zeroshot", "--block", "13", "--label", "smoke", "--limit", "1", "--n-ctrl", "3"]
for outcome in ("readout", "behavior"):
    rc = subprocess.run([PY, "-I", "sx_interv.py", *common, "--outcome", outcome], cwd=HERE).returncode
    assert rc == 0, f"interv {outcome} failed"
    d = HERE / "results" / "r01_scaleup" / "effects" / f"interv_{outcome}_granite2b_zeroshot_smoke_smoke"
    rc = subprocess.run([PY, "-I", "sx_effects.py", str(d)], cwd=HERE).returncode
    assert rc == 0, f"effects {outcome} failed"
print("SMOKE OK")
