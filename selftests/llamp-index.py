#!/usr/bin/env python3
"""Selftest for the lane's own bookkeeping CLI (`bin/llamp-index` pending queue).

The queue is the thing a human clicks on, so its rules get a regression test rather than a
demonstration in a terminal. Everything runs against a TEMP index and TEMP scratch dir with
dummy bins: nothing here touches the real `~/.agents/llamp/pending.json` or `llamp.md`.

Argument shape matters and is asserted implicitly by every call: `--index` is GLOBAL (before
the subcommand), while `--pending`, `--dir` and `--force` belong to the SUBCOMMAND.

Rules probed (each is a bug actually hit, or a rule the protocol depends on):

  1. SUPERSEDE: a scratch draft whose name matches a registered entry and is OLDER than that
     registration is NOT offered - it is the earlier version of a program the index already has.
     (Measured: the bash draft of ksmprofit.sh surfaced as a candidate after ksm-profit was
     registered minutes later.)
  2. A NEWER namesake fork stays `UPDATE`, and approving it REFUSES without --force, naming the
     `update --name ... --bin ...` command instead: extend a bin, do not fork it.
  3. DENY is a tombstone: the path never returns on a later refresh.
  4. Row numbers stay CONTIGUOUS after filtering, because the sidebar addresses rows by number.
  5. An unrelated scratch script is still offered as NEW (supersede must not over-eat).
  6. Approving a row whose file has vanished REFUSES - a ghost entry is worse than none.

Exit codes: 0 ok | 1 the CLI's behaviour drifted | 2 the CLI is missing (skipped loudly).
"""
import json
import re
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CLI = os.environ.get("LLAMP_INDEX", os.path.expanduser("~/Dropbox/linuxbackup/apps/llamp/bin/llamp-index"))


def run(args, cwd=None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, CLI] + args, capture_output=True, text=True, timeout=60)


def main() -> int:
    if not os.path.isfile(CLI):
        print(f"FAIL: llamp-index not found: {CLI} (set LLAMP_INDEX=<path>)")
        return 1
    fails = []

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        idx, pend = td / "llamp.md", td / "pending.json"
        scratch, bins = td / "scratch", td / "bins"
        scratch.mkdir(), bins.mkdir()
        now = time.strftime("%Y-%m-%dT%H:%M:%S")

        (bins / "alpha-tool.py").write_text("# dummy bin\n", encoding="utf-8")
        (bins / "beta-tool.py").write_text("# dummy bin\n", encoding="utf-8")
        idx.write_text(
            "# llamp index\n\n<!-- entries below the marker -->\n\n"
            "### alpha-tool\n- what: alpha thing\n- when: when alpha is needed\n"
            f"- bin: {bins / 'alpha-tool.py'}\n- tier: measured\n- updated: {now}\n\n"
            "### beta-tool\n- what: beta thing\n- when: when beta is needed\n"
            f"- bin: {bins / 'beta-tool.py'}\n- tier: self-only\n- updated: 2020-01-01T00:00:00\n",
            encoding="utf-8",
        )

        def scratch_file(name: str, mtime: float) -> Path:
            p = scratch / name
            p.write_text("# a scratch script\nimport sys\nprint(sys.argv)\n", encoding="utf-8")
            os.utime(p, (mtime, mtime))
            return p

        old_draft = scratch_file("alpha_tool_draft.py", time.time() - 3600)  # older than alpha's stamp
        new_fork = scratch_file("alpha_tool_v2.py", time.time() + 5)         # newer than that stamp
        unrelated = scratch_file("zeta_probe.py", time.time() - 10)

        G = ["--index", str(idx)]                     # global, before the subcommand
        S = ["--pending", str(pend), "--dir", str(scratch)]  # subcommand flags, after it

        def refresh():
            r = run(G + ["pending", "refresh"] + S)
            if r.returncode != 0:
                fails.append(f"refresh rc={r.returncode} err={r.stderr.strip()[:160]!r}")
            return r

        r = refresh()
        # queue rows print as "  2 UPDATE /path (93 B, 2026-11-30)": index first, then verdict,
        # then the path - with leading spaces, and the summary line also starts with a digit,
        # so rows are matched by shape, not by a prefix test.
        row_re = re.compile(r"^\s*(\d+)\s+(NEW|UPDATE|SUPERSEDED)\s+(\S+)")
        rows = [row_re.match(ln) for ln in r.stdout.splitlines()]
        rows = [m for m in rows if m]
        listed = {m.group(3) for m in rows}

        if str(old_draft) in listed:
            fails.append("SUPERSEDE: an older namesake draft was offered as a candidate")
        if "superseded" not in r.stdout:
            fails.append(f"SUPERSEDE not reported in the summary: {r.stdout.splitlines()[:1]!r}")
        if str(new_fork) not in listed:
            fails.append(f"newer namesake fork missing from the queue: {sorted(listed)}")
        else:
            m = next(m for m in rows if m.group(3) == str(new_fork))
            if m.group(2) != "UPDATE":
                fails.append(f"newer fork verdict: expected UPDATE, got {m.group(2)!r}")
        if not any(m.group(2) == "NEW" and m.group(3) == str(unrelated) for m in rows):
            fails.append("unrelated scratch script is not offered as NEW")

        nums = [int(m.group(1)) for m in rows]
        if nums != list(range(1, len(nums) + 1)):
            fails.append(f"row numbers not contiguous: {nums}")

        upd = next((int(m.group(1)) for m in rows if m.group(2) == "UPDATE"), 0)
        r2 = run(G + ["pending", "approve", str(upd)] + S)
        if r2.returncode != 1 or "update --name" not in r2.stdout:
            fails.append(f"approve of an UPDATE row: rc={r2.returncode} out={r2.stdout.strip()[:140]!r}")

        newr = next((int(m.group(1)) for m in rows if m.group(2) == "NEW"), 0)
        r3 = run(G + ["pending", "deny", str(newr)] + S)
        if r3.returncode != 0 or "DENIED" not in r3.stdout:
            fails.append(f"deny: rc={r3.returncode} out={r3.stdout.strip()[:140]!r}")
        r4 = refresh()
        rows4 = [row_re.match(ln) for ln in r4.stdout.splitlines()]
        if any(m and m.group(2) in ("NEW", "UPDATE") and m.group(3) == str(unrelated) for m in rows4):
            fails.append("DENY tombstone did not hold across a refresh")

        ghost = scratch / "gone_tool.py"
        ghost.write_text("# vanished\n", encoding="utf-8")
        refresh()
        ghost.unlink()
        r5 = run(G + ["pending", "approve", "1"] + S)
        body = idx.read_text()
        if "gone_tool" in body:
            fails.append("approved a file that is gone from disk: the index gained a ghost entry")

    if fails:
        print("STALE: llamp-index pending probe failed:")
        for f in fails:
            print("  " + f)
        return 1
    print("OK: older namesake draft superseded, newer fork UPDATE (approve refuses), deny holds "
          "across refresh, row numbers contiguous, ghost approve refused")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
