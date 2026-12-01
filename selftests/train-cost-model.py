#!/usr/bin/env python3
"""Selftest for the external llamp `train-cost-model` (cpt-lora-dpo-trainer/scripts/train_cost_model.py).

A real run FITS a cost model and reads a census.csv, so the probe never invokes it. `--help` is SAFE:
main() raises argparse SystemExit before any read (no module-level work), so it needs no census file.
The probe asserts the DOCUMENTED interface is intact - the required positional `census` plus the fitting
flags - so a renamed/dropped one is drift -> STALE, which is what a `measured` tier exists to catch.

BOUNDARY: proves the tool is PRESENT here today, IMPORTS CLEAN, and still takes census + its flags. It
does NOT claim the model fit correctly (that needs a real census.csv).

Resolves its OWN bin (env TRAIN_COST_MODEL -> PATH -> the entry's tilde default; the CLI never passes
the bin path to a probe). Exit codes: 0 present+surface | 1 STALE (no usage, or an interface name
vanished) | 2 NO SAMPLE (the tool is absent here).
"""
import os
import shutil
import subprocess
import sys

DEFAULT = os.path.expanduser("~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/train_cost_model.py")
TOOL = os.environ.get("TRAIN_COST_MODEL") or shutil.which("train_cost_model.py") or DEFAULT
SURFACE = ("census", "--epochs", "--mfu", "--balance")

if not os.path.isfile(TOOL):
    print(f"NO SAMPLE: {TOOL} is not present on this machine - nothing to measure, not claiming a pass")
    raise SystemExit(2)
try:
    r = subprocess.run([sys.executable, TOOL, "--help"], capture_output=True, text=True, timeout=60)
except Exception as exc:
    print(f"STALE: could not run {TOOL} --help: {type(exc).__name__}")
    raise SystemExit(1)
if r.returncode != 0:
    tail = " | ".join(l.strip() for l in (r.stderr + r.stdout).splitlines()[-3:])
    print(f"STALE: {TOOL} --help exited {r.returncode}: {tail}")
    raise SystemExit(1)
help_text = r.stdout + r.stderr
missing = [s for s in SURFACE if s not in help_text]
if missing:
    print(f"STALE: {TOOL} help no longer lists: {', '.join(missing)}")
    raise SystemExit(1)
print(f"OK: {TOOL} imports clean and keeps its interface ({', '.join(SURFACE)}) - no census read, nothing fit")
