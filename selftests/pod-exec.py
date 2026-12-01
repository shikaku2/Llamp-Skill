#!/usr/bin/env python3
"""Selftest for the external llamp `pod-exec` (cpt-lora-dpo-trainer/scripts/pod_exec.py).

This tool SHELLS OUT to a pod on `run`/`start`/`push`, so the probe never calls those. But unlike
the export runner, `--help` is SAFE here: `main()` builds its argparse parser and `--help` raises
SystemExit BEFORE any urllib call or `key()`, so showing usage touches no network and needs no
RUNPOD_API_KEY. That lets the probe assert more than well-formedness: it checks the DOCUMENTED
subcommand surface is all still present. If a subcommand is renamed or dropped, that is drift -> STALE
(which is exactly what a `measured` tier is for), not a silent pass.

BOUNDARY, stated honestly: this proves the tool is PRESENT here today, IMPORTS CLEAN, and still
offers status/probe/run/start/push/pull/tail/poll. It does NOT claim a live exec worked (that needs a
running pod + key, which is a different machine); the probe makes no such claim.

Resolves its OWN bin (the CLI runs a probe as a bare subprocess and never passes the bin path in):
env POD_EXEC -> PATH -> the entry's tilde default (no machine name baked in). The bin is a non-executable
0644 source, so it is run via this interpreter.

Exit codes: 0 present+full subcommand surface | 1 STALE (won't print usage, or a subcommand is gone
- do not trust the tier) | 2 NO SAMPLE (the tool is not on this machine at all - skipped, never a pass).
"""
import os
import shutil
import subprocess
import sys

DEFAULT = os.path.expanduser("~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/pod_exec.py")
TOOL = os.environ.get("POD_EXEC") or shutil.which("pod_exec.py") or DEFAULT
SURFACE = ("status", "probe", "run", "start", "push", "pull", "tail", "poll")

if not os.path.isfile(TOOL):
    print(f"NO SAMPLE: {TOOL} is not present on this machine - nothing to measure, not claiming a pass")
    raise SystemExit(2)
try:
    # `--help` is handled by argparse in main() before any urllib/key() work: safe, side-effect-free.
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
    print(f"STALE: {TOOL} help no longer lists subcommands: {', '.join(missing)}")
    raise SystemExit(1)
print(f"OK: {TOOL} imports clean and offers its full subcommand surface "
      f"({', '.join(SURFACE)}) - no live exec performed")
