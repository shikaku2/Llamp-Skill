#!/usr/bin/env python3
"""Selftest for the external llamp `cpt-lint` (cpt-lora-dpo-trainer/scripts/cpt_lint.py).

cpt-lint is READ-ONLY: it opens the corpus with read_text and only PRINTS findings ("style mix (not
fixed, informational)") - no write_text, no shutil, no replace. So a real lint run is SAFE, unlike the
export runner. It has no argparse: with one arg it lints that file, with none it lints its OWN default
corpus (`CPT = ROOT/"cpt.txt"`). Feeding an arbitrary/synthetic text CRASHES it (it expects a numbered-
section corpus: `min(nums)` on empty input raises), so the probe lints the tool's OWN default corpus -
the real one the repo keeps - which is the honest sample for it, exactly like the GGUF probe uses a real
.gguf rather than a synthetic header.

The measurement is "it ran to completion on its corpus and produced its report", NOT the process exit
code alone: a linter returning 1 can mean "found issues" (tool working) just as 0 does, so the probe
accepts 0 or 1 PROVIDED the report structure is present and there is NO traceback; a crash -> STALE.

BOUNDARY: proves the tool is PRESENT here, its corpus is here, and it still emits its lint report. It
does NOT claim specific findings (the corpus is the repo's own and changes with it).

Resolves its OWN bin (env CPT_LINT -> PATH -> the entry's tilde default); the corpus is located as the
tool's sibling (`<bin>/../cpt.txt`), never a machine path baked into this probe. Exit codes: 0 lint ran
and reported | 1 STALE (crashed, or no report) | 2 NO SAMPLE (tool or its corpus absent here).
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT = os.path.expanduser("~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/cpt_lint.py")
TOOL = os.environ.get("CPT_LINT") or shutil.which("cpt_lint.py") or DEFAULT

if not os.path.isfile(TOOL):
    print(f"NO SAMPLE: {TOOL} is not present on this machine - nothing to measure, not claiming a pass")
    raise SystemExit(2)
corpus = Path(TOOL).resolve().parent.parent / "cpt.txt"
if not corpus.is_file():
    print(f"NO SAMPLE: {corpus} (the tool's own corpus) is absent here - nothing to lint, not claiming a pass")
    raise SystemExit(2)
try:
    r = subprocess.run([sys.executable, TOOL, str(corpus)], capture_output=True, text=True, timeout=120)
except Exception as exc:
    print(f"STALE: could not run {TOOL}: {type(exc).__name__}")
    raise SystemExit(1)
combined = r.stdout + r.stderr
if "Traceback" in combined:
    tail = " | ".join(l.strip() for l in combined.splitlines()[-3:])
    print(f"STALE: {TOOL} crashed on its own corpus: {tail}")
    raise SystemExit(1)
missing = [lab for lab in ("sections:", "blocks:") if lab not in combined]
if missing:
    print(f"STALE: {TOOL} ran but produced no lint report (missing {', '.join(missing)})")
    raise SystemExit(1)
print(f"OK: {TOOL} lints its corpus ({corpus.name}, {corpus.stat().st_size} B) read-only and emits its report "
      f"(exit {r.returncode}: 0 clean / 1 found-issues, both a working tool)")
