#!/usr/bin/env python3
"""Selftest for the external llamp `mine-st-logs` (cpt-lora-dpo-trainer/scripts/mine_st_logs.py).

WHY this probe never RUNS the tool: several of these training scripts MUTATE or EXPORT on ANY
argument - `export_adapter_gguf.sh --help` (measured) ran a full 26B LoRA->GGUF conversion,
because none of them treat `--help` as a stop flag. A probe must never do the tool's real work,
so it proves only what it safely can: that the program is PRESENT here today and is SYNTACTICALLY
LOADABLE (the source compiles). That is the honest `measured` claim for a side-effecting tool,
not a claim that it computed the right answer.

Resolves its OWN bin (the CLI runs a probe as a standalone subprocess; the bin path is never passed
in): env override MINE_ST_LOGS -> PATH (via `llamp-index install --link-bins`) -> the entry's
tilde default. A tilde default is clone-portable (no machine name baked in).

Exit codes: 0 present+compiles | 1 STALE (the file no longer compiles - it changed to a broken
state, do not trust the tier) | 2 NO SAMPLE (the tool is not on this machine at all - skipped
loudly, a pass is NEVER claimed for a probe that did not run).
"""
import os
import shutil
import sys

DEFAULT = os.path.expanduser("~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/mine_st_logs.py")
TOOL = os.environ.get("MINE_ST_LOGS") or shutil.which("mine_st_logs.py") or DEFAULT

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
