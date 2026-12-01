#!/usr/bin/env python3
"""Selftest for the external llamp `cpt-lint` (cpt-lora-dpo-trainer/scripts/cpt_lint.py).

Side-effect-free measurement (same family rule as mine-st-logs.py / train-cost-model.py): the
probe never runs the tool. It proves the program is PRESENT here today and its source COMPILES.
This tool takes no argparse usage flag, so there is no safe "usage" call to make; a compile check
is the honest measured claim without executing anything.

Resolves its OWN bin: env CPT_LINT -> PATH -> the entry's tilde default (no machine name baked in).
Exit codes: 0 present+compiles | 1 STALE (file no longer compiles) | 2 NO SAMPLE (tool absent here).
"""
import os
import shutil

DEFAULT = os.path.expanduser("~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/cpt_lint.py")
TOOL = os.environ.get("CPT_LINT") or shutil.which("cpt_lint.py") or DEFAULT

if not os.path.isfile(TOOL):
    print(f"NO SAMPLE: {TOOL} is not present on this machine - nothing to measure, not claiming a pass")
    raise SystemExit(2)
src = open(TOOL, encoding="utf-8", errors="ignore").read()
try:
    compile(src, TOOL, "exec")
except SyntaxError as exc:
    print(f"STALE: {TOOL} no longer compiles: {exc}")
    raise SystemExit(1)
print(f"OK: {TOOL} compiles clean - present and well-formed here (no side effects executed)")
