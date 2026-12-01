#!/usr/bin/env python3
"""Selftest for the external llamp `mine-st-logs` (cpt-lora-dpo-trainer/scripts/mine_st_logs.py).

A real run READS the ST logs and WRITES mined SFT files, so the probe never invokes that path.
But `--help` is SAFE: main() raises argparse SystemExit before any read or write (no module-level
work, confirmed), so it needs no logs dir and writes nothing. The probe therefore asserts the
DOCUMENTED flag surface is intact - if a flag is renamed or dropped, that is drift -> STALE, which is
what a `measured` tier exists to catch.

BOUNDARY: proves the tool is PRESENT here today, IMPORTS CLEAN, and still offers its mining flags.
It does NOT claim it mined any logs correctly (that needs the logs + would write files).

Resolves its OWN bin (the CLI runs a probe as a bare subprocess, never passes the bin path in): env
MINE_ST_LOGS -> PATH -> the entry's tilde default (no machine name baked in). Exit codes: 0 present+
surface | 1 STALE (won't print usage, or a flag vanished) | 2 NO SAMPLE (the tool is absent here).
"""
import os
import shutil
import subprocess
import sys

DEFAULT = os.path.expanduser("~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/mine_st_logs.py")
TOOL = os.environ.get("MINE_ST_LOGS") or shutil.which("mine_st_logs.py") or DEFAULT
SURFACE = ("--logs-dir", "--out-dir", "--since", "--keep-history", "--pending")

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
missing = [f for f in SURFACE if f not in help_text]
if missing:
    print(f"STALE: {TOOL} help no longer lists flags: {', '.join(missing)}")
    raise SystemExit(1)
print(f"OK: {TOOL} imports clean and keeps its mining surface ({', '.join(SURFACE)}) - no logs read, nothing written")
