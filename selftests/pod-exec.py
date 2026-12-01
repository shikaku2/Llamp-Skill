#!/usr/bin/env python3
"""Selftest for the external llamp `pod-exec` (cpt-lora-dpo-trainer/scripts/pod_exec.py).

Side-effect-free measurement (family rule): this tool shells out to a pod, so the probe NEVER runs
it. It proves the program is PRESENT here today and its source COMPILES. The tool imports
`subprocess` at module level, but the probe only COMPILES the source in-memory - it never imports
or executes it, so no command ever runs. See mine-st-logs.py for the full "never execute a
side-effecting sibling" rationale.

Resolves its OWN bin: env POD_EXEC -> PATH -> the entry's tilde default (no machine name baked in).
Exit codes: 0 present+compiles | 1 STALE (file no longer compiles) | 2 NO SAMPLE (tool absent here).
"""
import os
import shutil

DEFAULT = os.path.expanduser("~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/pod_exec.py")
TOOL = os.environ.get("POD_EXEC") or shutil.which("pod_exec.py") or DEFAULT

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
