#!/usr/bin/env python3
"""Selftest for the `tmon` llamp (bin/tmon).

Measures the claims the entry makes, on a fixture it builds:

1.  `--help` stops (exit 0) and the lock beside the bin exists.
2.  `--dry-run` writes nothing and names `--no-project` + every locked requirement.
3.  Default run seeds `.testmondata`, executes BOTH tests, and the plugin set is
    HERMETIC (`plugins: testmon-2.4.2` and nothing else — a uv-managed interpreter,
    so the distro's pytest plugins stay out).
4.  With a `pyproject.toml` present, the DEFAULT run creates NO `.venv` in the
    project: the uv environment is ephemeral (the claim that makes `--no-project`
    the default).
5.  Changing ONE module — semantically neutral, `x * 2` to `x + x` — executes ONLY
    the test that ran it, in both directions. Measured by parsing pytest's `-v`
    PASSED/FAILED lines, because testmon deselects by dropping collected items, so
    pytest's summary line never says "deselected".
6.  `--all` executes both tests.
7.  A change that breaks a test exits 1, and that test is executed again by the
    NEXT selection run with no further edit (failing tests stay hot).

Exit contract: 0 verified · 1 FAILED (do not trust the bin) · 2 COULD NOT MEASURE
HERE (no uv, no bin — a fact about the machine, not about the program).

Interpreter: the probe runs with uv's own default (a managed CPython), which is
the hermetic case. Pinning `-p` to the *system* interpreter is deliberately not
probed here: on a box with distro pytest plugins installed, uv resolves that
interpreter with its system site-packages, and the suite then runs with plugins
the lock does not name.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BIN = os.path.expanduser("~/.agents/llamp/bin/tmon")


def resolve_bin() -> str | None:
    env = os.environ.get("LLAMP_TMON_BIN")
    if env and os.path.exists(env):
        return os.path.abspath(env)
    found = shutil.which("tmon")
    if found:
        return os.path.abspath(found)
    cand = os.path.join(HERE, os.pardir, "bin", "tmon")
    if os.path.exists(cand):
        return os.path.abspath(cand)
    if os.path.exists(DEFAULT_BIN):
        return DEFAULT_BIN
    return None


def run(cmd: list[str], cwd: str | None = None) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def executed(out: str) -> set[str]:
    """Nodeids pytest actually ran, from `-v` lines like `test_a.py::test_a PASSED`.

    testmon deselects by dropping collected items, so pytest's summary never says
    "deselected"; the executed set is the honest signal of what selection chose.
    """
    out_tests = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and "::" in parts[0] and parts[1] in ("PASSED", "FAILED", "ERROR"):
            out_tests.add(parts[0])
    return out_tests


def write(path: str, text: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main() -> int:
    bin_path = resolve_bin()
    if bin_path is None:
        print("NO SAMPLE: tmon bin not found (LLAMP_TMON_BIN -> PATH -> lane bin)")
        return 2
    if shutil.which("uv") is None:
        print("NO SAMPLE: uv not on PATH; tmon needs it (https://docs.astral.sh/uv/)")
        return 2

    lock = os.path.join(os.path.dirname(os.path.realpath(bin_path)), os.pardir, "venvs", "tmon.uv.lock")
    if not os.path.exists(lock):
        print(f"FAILED: lock not found beside the bin: {os.path.normpath(lock)}")
        return 1
    locked = [
        line.split("#")[0].strip()
        for line in open(lock, encoding="utf-8")
        if line.split("#")[0].strip()
    ]
    if not locked:
        print(f"FAILED: lock is empty: {os.path.normpath(lock)}")
        return 1

    pyver = f"{sys.version_info[0]}.{sys.version_info[1]}"
    both = {"test_a.py::test_a", "test_b.py::test_b"}
    work = tempfile.mkdtemp(prefix="llamp-tmon-")
    checks, notes = 0, []
    try:
        write(
            os.path.join(work, "pyproject.toml"),
            '[project]\nname = "fixture"\nversion = "0.1.0"\nrequires-python = ">=3.11"\n',
        )
        write(os.path.join(work, "m_a.py"), "def a(x):\n    return x + 1\n")
        write(os.path.join(work, "m_b.py"), "def b(x):\n    return x * 2\n")
        write(os.path.join(work, "test_a.py"), "from m_a import a\n\ndef test_a():\n    assert a(1) == 2\n")
        write(os.path.join(work, "test_b.py"), "from m_b import b\n\ndef test_b():\n    assert b(3) == 6\n")

        def tmon(*flags: str) -> tuple[int, str]:
            return run([bin_path, "-C", work, *flags])

        # 1. help stops, bin is executable
        rc, out = run([bin_path, "--help"])
        if rc != 0 or "usage: tmon" not in out:
            print(f"FAILED: --help did not stop cleanly (rc={rc})")
            return 1
        checks += 1

        # 2. dry run: no side effects, names the ephemeral mode + every lock line
        rc, out = tmon("--dry-run", "--testmon-dryprobe")
        if rc != 0:
            print(f"FAILED: --dry-run rc={rc}: {out.strip()[:200]}")
            return 1
        raw = out
        # --dry-run prints the command shell-quoted (%q), so `>`/`<` come out
        # escaped: compare against the unquoted text.
        out = out.replace("\\", "")
        missing = [req for req in locked if req not in out]
        if "--no-project" not in out or missing:
            print(f"FAILED: dry run lacks --no-project or locks {missing}: {raw.strip()[:200]}")
            return 1
        if os.path.exists(os.path.join(work, ".testmondata")) or os.path.isdir(os.path.join(work, ".venv")):
            print("FAILED: --dry-run wrote into the project")
            return 1
        checks += 1

        # 3. seed run: everything runs, DB appears, plugin set is HERMETIC
        t0 = time.time()
        rc, out = tmon("-v", "--tb=no")
        seed_s = time.time() - t0
        if rc != 0 or executed(out) != both:
            print(f"FAILED: seed run rc={rc} executed={sorted(executed(out))}: {out.strip()[-300:]}")
            return 1
        if not os.path.exists(os.path.join(work, ".testmondata")):
            print("FAILED: seed run created no .testmondata")
            return 1
        plugins = [ln for ln in out.splitlines() if ln.startswith("plugins:")]
        if plugins and [p for p in plugins[0].replace("plugins:", "").split(",") if "testmon" not in p and p.strip()]:
            print(f"FAILED: not hermetic, plugins: {plugins[0].strip()}")
            return 1
        checks += 1
        for line in out.splitlines():
            if line.startswith("tmon: "):
                notes.append(line.strip())

        # 4. no .venv in a pyproject project (the ephemeral claim)
        if os.path.isdir(os.path.join(work, ".venv")):
            print("FAILED: default run created .venv in a pyproject project")
            return 1
        checks += 1

        # 5. one module changed -> only its test runs. The mutations keep the
        #    assertions true (x*2 -> x+x), so a failure here is a selection bug,
        #    never a broken fixture.
        write(os.path.join(work, "m_b.py"), "def b(x):\n    return x + x\n")
        rc, out = tmon("-v", "--tb=no")
        if rc != 0 or executed(out) != {"test_b.py::test_b"}:
            print(f"FAILED: change in m_b selected {sorted(executed(out))} (rc={rc}): {out.strip()[-300:]}")
            return 1
        checks += 1
        write(os.path.join(work, "m_a.py"), "def a(x):\n    return 1 + x\n")
        rc, out = tmon("-v", "--tb=no")
        if rc != 0 or executed(out) != {"test_a.py::test_a"}:
            print(f"FAILED: change in m_a selected {sorted(executed(out))} (rc={rc}): {out.strip()[-300:]}")
            return 1
        checks += 1

        # 6. --all deselects nothing
        rc, out = tmon("--all", "-v", "--tb=no")
        if rc != 0 or executed(out) != both:
            print(f"FAILED: --all ran {sorted(executed(out))} (rc={rc}): {out.strip()[-300:]}")
            return 1
        checks += 1

        # 7. a breaking change exits 1, and the failing test stays hot: the next
        #    selection run re-runs it with no further edit.
        write(os.path.join(work, "m_a.py"), "def a(x):\n    return x - 99\n")
        rc, out = tmon("-v", "--tb=no")
        if rc != 1 or "test_a.py::test_a FAILED" not in out:
            print(f"FAILED: breaking change gave rc={rc}: {out.strip()[-300:]}")
            return 1
        rc, out = tmon("-v", "--tb=no")
        if rc != 1 or "test_a.py::test_a" not in executed(out):
            print(f"FAILED: previously failing test not re-run (rc={rc}), selected {sorted(executed(out))}")
            return 1
        checks += 1

        db = os.path.getsize(os.path.join(work, ".testmondata"))
        print(
            f"selftest OK: {checks} checks passed, {seed_s:.2f}s seed run, "
            f"{db} B .testmondata, locks={len(locked)}, python {pyver}"
        )
        for line in notes[:2]:
            print(f"  {line}")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
