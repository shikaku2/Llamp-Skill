#!/usr/bin/env python3
"""Selftest for the llamp `unittest-parallel` (parallel Python test runner, pipx-installed).

Everything runs against a THROWAWAY package with two stdlib-only test modules, in a temp dir:
nothing here imports the lane, and nothing here needs a GUI or a GPU.

What is asserted (each is a way a parallel runner quietly stops being trustworthy):

  1. Module-level discovery RUNS every module and says `OK` (rc 0) with `-s . -t . -p test_*.py`.
  2. A FAILING test in one module still makes the whole run NON-ZERO and NAMES the failing
     test id: a runner that buries failures in a green summary is worse than no runner, because
     then nobody can use its verdict at all.
  3. `-k <substring>` selects a SUBSET (fewer tests ran, and the right ones), and `-j 2` caps
     workers without changing the verdict - so the notes' `-j 4` advice for IO-heavy suites
     is not folklore.
  4. The venv's `include-system-site-packages` is REPORTED, because a GTK/pycairo suite run
     through this runner dies with `No module named gi` when that setting is off: the fix is the
     venv's setting, not the test code. Reported as a note, never a failure, since a machine
     with no system GTK cannot distinguish the two cases.

Exit codes: 0 ok | 1 the tool's behaviour drifted | 2 NOT INSTALLED here (skipped loudly, so
`selftest` shows NO SAMPLE rather than STALE).

Override: UNITTEST_PARALLEL=<path> (else PATH, else ~/.local/bin/unittest-parallel).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TOOL = (os.environ.get("UNITTEST_PARALLEL")
        or shutil.which("unittest-parallel")
        or str(Path.home() / ".local" / "bin" / "unittest-parallel"))


def find_tool() -> str:
    if os.path.isfile(TOOL) and os.access(TOOL, os.X_OK):
        return TOOL
    found = shutil.which("unittest-parallel")
    return found or ""


def package(root: Path, failing: bool = False) -> None:
    """A project that looks like the ones this runner is actually pointed at."""
    tests = root / "tests"
    tests.mkdir()
    (tests / "__init__.py").write_text('"""package marker: -s . -t . needs it"""\n', encoding="utf-8")
    (tests / "test_alpha.py").write_text(
        "import unittest\n\n\nclass Alpha(unittest.TestCase):\n"
        "    def test_one(self):\n        self.assertEqual(1, 1)\n"
        "    def test_two(self):\n        self.assertTrue(True)\n", encoding="utf-8")
    (tests / "test_beta.py").write_text(
        "import unittest\n\n\nclass Beta(unittest.TestCase):\n"
        "    def test_one(self):\n        self.assertEqual(2, 2)\n"
        "    def test_two(self):\n        self.assertTrue(True)\n", encoding="utf-8")
    if failing:
        (tests / "test_gamma.py").write_text(
            "import unittest\n\n\nclass Gamma(unittest.TestCase):\n"
            "    def test_deliberate(self):\n        self.assertEqual(1, 2)\n", encoding="utf-8")


def ran_count(out: str) -> int:
    m = re.search(r"Ran\s+(\d+)\s+test", out)
    return int(m.group(1)) if m else -1


def main() -> int:
    tool = find_tool()
    if not tool:
        print("NO SAMPLE: unittest-parallel is not installed here - "
              "pipx install unittest-parallel, or set UNITTEST_PARALLEL=<path>. "
              "Skipped, NOT passed.")
        return 2

    fails, notes = [], [f"tool: {tool}"]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        package(root)
        for label, extra, expect_rc in (("plain run", ["-s", ".", "-t", ".", "-p", "test_*.py"], 0),
                                        ("capped workers -j 2",
                                         ["-j", "2", "-s", ".", "-t", ".", "-p", "test_*.py"], 0),
                                        ("-k alpha selects a subset",
                                         ["-k", "alpha", "-s", ".", "-t", ".", "-p", "test_*.py"], 0)):
            r = subprocess.run([tool] + extra, cwd=str(root), capture_output=True, text=True, timeout=120)
            out = r.stdout + r.stderr
            if r.returncode != expect_rc:
                fails.append(f"{label}: rc={r.returncode}, expected {expect_rc}: {out.strip()[-160:]!r}")
            elif "OK" not in out:
                fails.append(f"{label}: no OK in the summary: {out.strip()[-160:]!r}")
            elif label.startswith("-k") and ran_count(out) not in (2,):
                fails.append(f"-k selection ran {ran_count(out)} tests, expected 2 of 4: {out.strip()[-120:]!r}")
            elif not label.startswith("-k") and ran_count(out) < 4:
                fails.append(f"{label}: ran {ran_count(out)} tests, expected all 4 - a module vanished")

        # failures must survive parallelism, with the failing id named
        shutil.rmtree(root / "tests")
        package(root, failing=True)
        r = subprocess.run([tool, "-s", ".", "-t", ".", "-p", "test_*.py"],
                           cwd=str(root), capture_output=True, text=True, timeout=120)
        out = r.stdout + r.stderr
        if r.returncode == 0:
            fails.append("a failing test did NOT make the run non-zero: a green verdict would be a lie")
        elif "test_deliberate" not in out:
            fails.append(f"the failing test is not NAMED in the output: {out.strip()[-200:]!r}")

        # the venv setting a GUI suite depends on: report it, never fail on it
        real = Path(os.path.realpath(tool))
        venv = real.parent.parent
        cfg = venv / "pyvenv.cfg"
        if cfg.is_file():
            inc = [ln.strip() for ln in cfg.read_text(errors="replace").splitlines()
                   if ln.strip().startswith("include-system-site-packages")]
            notes.append(f"venv: {venv} ({inc[0] if inc else 'include-system-site-packages not set'})")
            py = venv / "bin" / "python"
            if py.is_file():
                for mod in ("gi", "cairo"):
                    have_here = subprocess.run([sys.executable, "-c", f"import {mod}"],
                                               capture_output=True).returncode == 0
                    in_venv = subprocess.run([str(py), "-c", f"import {mod}"],
                                             capture_output=True).returncode == 0
                    if have_here and not in_venv:
                        notes.append(f"CAUTION: this desktop has {mod}, but the runner's venv cannot "
                                     f"import it: a {mod}/pycairo suite there dies with "
                                     f"'No module named {mod}' - fix pyvenv.cfg's "
                                     f"include-system-site-packages, not the test code")
        else:
            notes.append(f"note: {venv} has no pyvenv.cfg (not a pipx venv install?)")

    for n in notes:
        print(n)
    if fails:
        print("STALE: unittest-parallel probe failed:")
        for f in fails:
            print("  " + f)
        return 1
    print("OK: 2 modules discovered and run (all 4 tests), -j 2 and -k alpha keep the verdict and "
          "cut the subset to 2, a failing test stays non-zero AND names its id, venv visibility reported")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
