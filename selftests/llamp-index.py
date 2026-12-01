#!/usr/bin/env python3
"""Selftest for the lane's own bookkeeping CLI: it RUNS the unit suite in `tests/`.

One implementation of the rules, two readers, so they can never disagree:

  * `llamp-index selftest` (the verdict the TUI sidebar counts) runs THIS probe;
  * `unittest-parallel -s . -t . -p 'test_*.py'` or plain `python3 -m unittest` (what you type)
    runs the same modules.

The probe prefers `unittest-parallel` when it is installed - the lane tests its own bookkeeping
CLI with a tool the lane indexes, which is the cheapest possible proof that the indexed recipe
works - and falls back to stdlib discovery, printing which runner answered.

Exit codes: 0 ok | 1 the CLI's behaviour drifted | 2 nothing runnable (skipped loudly, never a
pass).
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

LANE = Path(__file__).resolve().parent.parent
CLI = LANE / "bin" / "llamp-index"


def runner():
    tool = (os.environ.get("UNITTEST_PARALLEL") or shutil.which("unittest-parallel")
            or str(Path.home() / ".local" / "bin" / "unittest-parallel"))
    if os.path.isfile(tool) and os.access(tool, os.X_OK):
        return [tool, "-s", str(LANE), "-t", str(LANE), "-p", "test_*.py"], "unittest-parallel"
    return ([sys.executable, "-m", "unittest", "discover", "-s", str(LANE), "-t", str(LANE),
             "-p", "test_*.py"], "stdlib unittest (unittest-parallel not installed)")


def main() -> int:
    if not CLI.is_file():
        print(f"NO SAMPLE: the CLI under test is not there: {CLI} - skipped, NOT passed.")
        return 2
    argv, how = runner()
    r = subprocess.run(argv, cwd=str(LANE), capture_output=True, text=True, timeout=900)
    out = r.stdout + r.stderr
    ran = re.search(r"Ran\s+(\d+)\s+test", out)
    n = ran.group(1) if ran else "?"
    if r.returncode == 0:
        print(f"OK: {n} unit tests passed via {how}")
        return 0
    print(f"STALE: llamp-index unit suite failed via {how} (rc={r.returncode}):")
    for line in out.splitlines()[-28:]:
        print("  " + line)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
