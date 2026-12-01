#!/usr/bin/env python3
"""Selftest for the external llamp `train-cost-model` (cpt-lora-dpo-trainer/scripts/train_cost_model.py).

Side-effect-free measurement: this tool trains / writes cost artefacts, so the probe never runs
it. It proves only what it safely can - the program is PRESENT here today and its source COMPILES.
See mine-st-logs.py for the full rationale (several sibling scripts mutate or export on ANY
argument, including `--help`, so executing them from a probe is off-limits).

Resolves its OWN bin: env TRAIN_COST_MODEL -> PATH -> the entry's tilde default (no machine name
baked in). Exit codes: 0 present+compiles | 1 STALE (file no longer compiles) | 2 NO SAMPLE
(tool absent on this machine - skipped, never reported as a pass).
"""
import os
import shutil

DEFAULT = os.path.expanduser("~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/train_cost_model.py")
TOOL = os.environ.get("TRAIN_COST_MODEL") or shutil.which("train_cost_model.py") or DEFAULT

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
