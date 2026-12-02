#!/usr/bin/env python3
"""The lane's bookkeeping CLI, asserted.

These are the batteries moved out of `selftests/llamp-index.py` so they can run under any
unittest runner - including `unittest-parallel`, which is itself an llamp (see the index). The
registered probe is a thin wrapper around them: ONE implementation, ONE verdict, so the sidebar's
"measured" count and `python3 -m unittest` can never disagree.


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
 11. A SYMLINK in scratch is not a candidate (measured: a tree of links into a checkout made ONE
     file look like several), and identical BYTES are ONE row - newest revision kept - so a
     `cp -r` of a repo cannot fill the queue.
 12. Bytes identical to a registered entry's `bin` or `selftest` are ALREADY INDEXED: not offered,
     so a copy of a program the index already owns cannot masquerade as NEW or even UPDATE.
 7. `install` links the lane's files but NEVER build junk (`__pycache__`, `*.pyc`, directories):
     a probe dir is globbed file-by-file, and a stray link there is a lie about the lane.
 8. `install --link-bins` puts one PATH SYMLINK behind each IN-LANE (index-relative) bin and
     leaves an in-place (`bin-external`) bin alone - the commands travel without a copy travelling.
 9. A lane blurb that no longer matches the machine's copy is reported `STALE`; `--force` swaps
     exactly that ONE section - it ends at ANY following heading, so a `###` sub-note the user
     hangs UNDER the blurb is theirs: it neither makes the lane look stale forever nor does --force
     delete it, which is where machine-specific facts belong.
 10. A probe exiting 2 is the state `NO SAMPLE` ("could not measure HERE"), never `STALE`: a
     missing sample or missing privilege says nothing about the bin, so it must not read as drift.

Exit codes: 0 ok | 1 the CLI's behaviour drifted | 2 the CLI is missing (skipped loudly).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


# The batteries take the CLI path: a clone asserts its own copy, and
# `LLAMP_INDEX=<path>` points them at a live install when there is one.
DEFAULT_CLI = str(Path(__file__).resolve().parent.parent / "bin" / "llamp-index")

def pending_battery(fails: list, CLI_src: str) -> None:
    """The pending-queue rules, asserted end-to-end against a TEMP index and scratch.

    Argument shape matters and is asserted by every call: `--index` is GLOBAL (before
    the subcommand), while `--pending`, `--dir`, `--dir` repeats and `--force` belong to the
    SUBCOMMAND.
    """
    CLI = CLI_src   # the body below is the probe, moved verbatim; it calls CLI()
    def run(args, cwd=None):
        return subprocess.run([sys.executable, CLI] + args, capture_output=True, text=True, timeout=60)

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
            f"- bin: {bins / 'beta-tool.py'}\n- tier: attested\n- updated: 2020-01-01T00:00:00\n",
            encoding="utf-8",
        )

        def scratch_file(name: str, mtime: float) -> Path:
            p = scratch / name
            # content differs per file ON PURPOSE: identical bytes are the same program, and the
            # sweep is now supposed to fold them (asserted separately below).
            p.write_text(f"# a scratch script: {name}\nimport sys\nprint(sys.argv)\n", encoding="utf-8")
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

        # ---- duplicates: pointers, copies, and a clone of something the index owns
        twin = scratch / "twin_one.py"
        twin.write_text("# a scratch script: twin\nimport sys\nprint('twin')\n", encoding="utf-8")
        twin2 = scratch / "twin_two.py"
        twin2.write_text(twin.read_text(encoding="utf-8"), encoding="utf-8")
        nowt = time.time()
        os.utime(twin, (nowt - 200, nowt - 200))       # older copy of the same bytes
        os.utime(twin2, (nowt, nowt))                  # the newer revision: the row to offer
        ptr = scratch / "points_at_twin.py"
        ptr.symlink_to(twin)                            # a link, not a program
        keeper = scratch_file("keeper_probe.py", nowt)
        clone = scratch / "alpha_clone.py"
        # the lane's OWN source, unregistered anywhere in the index: a scratch clone of it is
        # noise about a checkout, not a discovery. td/bin is the conventional code dir of an index
        # that lives at td/llamp.md, so this file is lane-owned without being an entry.
        (td / "bin").mkdir()
        (td / "bin" / "lane_tool.py").write_text("# the lane's own tool\n", encoding="utf-8")
        (scratch / "lane_tool.py").write_text("# the lane's own tool\n", encoding="utf-8")
        clone.write_text((bins / "alpha-tool.py").read_text(encoding="utf-8"), encoding="utf-8")
        r6 = refresh()
        rows6 = [m for m in (row_re.match(ln) for ln in r6.stdout.splitlines()) if m]
        listed6 = {m.group(3) for m in rows6}
        nums6 = [int(m.group(1)) for m in rows6]
        if ptr in listed6:
            fails.append("a symlink in scratch was offered as a candidate")
        if str(twin) in listed6:
            fails.append("the OLDER of two byte-identical files is the row offered "
                         "(the newest revision should win)")
        if str(twin2) not in listed6:
            fails.append(f"newer twin missing from the queue: {sorted(listed6)}")
        if str(clone) in listed6:
            fails.append("a byte-identical copy of a REGISTERED bin was offered")
        if str(scratch / "lane_tool.py") in listed6:
            fails.append("a copy of the lane's own source was offered: noise about a checkout")
        # `unrelated` was DENIED earlier on purpose (tombstone), so over-eating is checked with a
        # fresh, distinct script that must still be on the list.
        if str(keeper) not in listed6:
            fails.append("dedupe over-eat: a fresh, distinct script vanished from the queue")
        if nums6 != list(range(1, len(nums6) + 1)):
            fails.append(f"row numbers not contiguous after folding: {nums6}")
        if "symlink" not in r6.stdout or "duplicate" not in r6.stdout.lower():
            fails.append(f"the fold is silent in the summary: {r6.stdout.splitlines()[0][:140]!r}")

        ghost = scratch / "gone_tool.py"
        ghost.write_text("# vanished\n", encoding="utf-8")
        refresh()
        ghost.unlink()
        r5 = run(G + ["pending", "approve", "1"] + S)
        body = idx.read_text()
        if "gone_tool" in body:
            fails.append("approved a file that is gone from disk: the index gained a ghost entry")


def install_probe(fails: list, CLI_src: str) -> None:
    """`install` against a THROWAWAY lane and a THROWAWAY home: nothing here touches ~/.agents."""
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        lane_src, lane_dst = td / "lane", td / "home"
        (lane_src / "bin").mkdir(parents=True)
        shutil.copy(CLI_src, lane_src / "bin" / "llamp-index")
        (lane_src / "bin" / "in-lane-tool").write_text("# in the lane\n", encoding="utf-8")
        (lane_src / "bin" / "elsewhere-tool").write_text("# has its own home\n", encoding="utf-8")
        (lane_src / "selftests").mkdir()
        (lane_src / "selftests" / "in-lane-tool.py").write_text("# probe\n", encoding="utf-8")
        # build junk a real run leaves behind, and one file that must NOT be linked
        (lane_src / "selftests" / "__pycache__").mkdir()
        (lane_src / "selftests" / "__pycache__" / "in-lane-tool.cpython-312.pyc").write_bytes(b"x")
        (lane_src / "selftests" / "stray.pyc").write_bytes(b"x")

        now = time.strftime("%Y-%m-%dT%H:%M:%S")
        (lane_src / "llamp.md").write_text(
            "# llamp index\n\n<!-- entries below the marker -->\n\n"
            "### in-lane-tool\n- what: a tool the lane owns\n- when: when needed\n"
            "- bin: bin/in-lane-tool\n- tier: measured\n- updated: %s\n\n"
            "### elsewhere-tool\n- what: a tool with its own home\n- when: when needed\n"
            "- bin: %s\n- bin-external: true\n- tier: measured\n- updated: %s\n"
            % (now, lane_src / "bin" / "elsewhere-tool", now), encoding="utf-8")

        L = ["--lane", str(lane_dst / ".agents" / "llamp"),
             "--skills", str(lane_dst / ".agents" / "skills"),
             "--agents-md", str(lane_dst / ".config" / "opencode" / "AGENTS.md"),
             "--path-dir", str(lane_dst / ".local" / "bin")]
        cli = [sys.executable, str(lane_src / "bin" / "llamp-index")]
        call = lambda extra: subprocess.run(cli + ["install"] + L + extra, capture_output=True, text=True, timeout=60)

        # the blurb starts hand-written and stale, next to a section that must survive
        agents = lane_dst / ".config" / "opencode" / "AGENTS.md"
        agents.parent.mkdir(parents=True)
        agents.write_text("# notes\n\n## llamp: programs that already exist\n\nold words.\n\n"
                          "## my own section\nkeep me\n", encoding="utf-8")

        r = call(["--dry-run", "--link-bins"])
        out = r.stdout
        if "pycache" in out or "stray.pyc" in out:
            fails.append("install dry-run would link build junk into the lane")
        if "STALE" not in out or "blurb" not in out:
            fails.append(f"stale blurb not reported by a dry run: {out.strip()[-160:]!r}")
        if agents.read_text().count("keep me") != 1 or "old words." not in agents.read_text():
            fails.append("a DRY RUN wrote to AGENTS.md")

        r = call(["--link-bins"])          # no --force: refuses the stale blurb, links the rest
        if "STALE" not in r.stdout:
            fails.append("--link-bins without --force replaced the stale blurb silently")
        if (lane_dst / ".local" / "bin" / "in-lane-tool").is_symlink() is False:
            fails.append("--link-bins did not put an in-lane bin on PATH")
        elif os.path.realpath(lane_dst / ".local" / "bin" / "in-lane-tool") != \
             os.path.realpath(lane_src / "bin" / "in-lane-tool"):
            fails.append("the PATH entry is not a symlink into the lane (a copy travelled, not a link)")
        if (lane_dst / ".local" / "bin" / "elsewhere-tool").exists():
            fails.append("--link-bins linked an in-place (bin-external) bin: the lane does not own it")
        if (lane_dst / ".agents" / "llamp" / "selftests" / "__pycache__").exists():
            fails.append("install linked __pycache__ into the lane")
        if not (lane_dst / ".agents" / "llamp" / "selftests" / "in-lane-tool.py").is_symlink():
            fails.append("install did not link the probe itself")

        r = call(["--force"])
        if "REPLACED" not in r.stdout:
            fails.append(f"--force did not swap the stale blurb: {r.stdout.strip()[-140:]!r}")
        body = agents.read_text()
        if "keep me" not in body or "old words." in body:
            fails.append("the blurb swap ate the user's other section or left the old one in place")
        if "## my own section" not in body:
            fails.append("the blurb swap removed a section that followed it")

        # a `###` sub-note the user hangs UNDER the blurb is theirs: it must not make the lane
        # look stale forever, and `--force` must not delete it
        agents.write_text(agents.read_text().replace(
            "## my own section", "### my box note\nmine too\n\n## my own section", 1), encoding="utf-8")
        r = call(["--dry-run", "--link-bins"])
        if "STALE" in r.stdout:
            fails.append("a user's ### sub-note under the blurb reads as staleness")
        r = call(["--force"])
        body = agents.read_text()
        if "mine too" not in body or "keep me" not in body:
            fails.append("--force swallowed the user's ### sub-note")

        r = call(["--dry-run", "--link-bins"])
        if "STALE" in r.stdout or sum(1 for ln in r.stdout.splitlines() if "LINK" in ln):
            fails.append("install is not idempotent: a second pass still wants to link or replace")


def verdict_probe(fails: list, CLI_src: str) -> None:
    """The probe exit-code contract, asserted rather than hoped: 1 -> STALE, 2 -> NO SAMPLE."""
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        idx, binp = td / "llamp.md", td / "tool"
        binp.write_text("# dummy bin\n", encoding="utf-8")
        binp.chmod(0o755)   # the CLI checks a bin is invocable, so a non-exec fixture is BROKEN
        for code, state in ((1, "STALE"), (2, "NO SAMPLE")):
            probe = td / f"probe{code}.py"
            probe.write_text(f"import sys\nprint('cannot measure here')\nraise SystemExit({code})\n",
                             encoding="utf-8")
            now = time.strftime("%Y-%m-%dT%H:%M:%S")
            idx.write_text("# idx\n\n<!-- entries below the marker -->\n\n"
                           "### some-tool\n- what: a thing\n- when: when needed\n"
                           f"- bin: {binp}\n- selftest: {probe}\n- tier: measured\n- updated: {now}\n",
                           encoding="utf-8")
            r = subprocess.run([sys.executable, CLI_src, "--index", str(idx), "selftest"],
                               capture_output=True, text=True, timeout=60)
            # the state row is `{STATE:9s}{name}`; the human view also opens with an `index:` line
            # naming the file read, so locate the verdict row rather than assuming it is line 0.
            if not any(ln.startswith(state) for ln in r.stdout.splitlines()):
                fails.append(f"probe rc={code}: expected state {state}, got: {r.stdout[:120]!r}")
            if r.returncode != 1:
                fails.append(f"probe rc={code}: selftest exit {r.returncode}, expected 1 (needs attention)")
        # and the two verdicts must be DIFFERENT words, or "no sample" reads as drift
        one = td / "probe1.py"; one.write_text("raise SystemExit(1)\n", encoding="utf-8")
        two = td / "probe2.py"; two.write_text("raise SystemExit(2)\n", encoding="utf-8")
        outs = {}
        for code, probe in ((1, one), (2, two)):
            idx.write_text("# idx\n\n<!-- entries below the marker -->\n\n"
                           "### some-tool\n- what: a thing\n- when: when needed\n"
                           f"- bin: {binp}\n- selftest: {probe}\n- tier: measured\n- updated: x\n",
                           encoding="utf-8")
            r = subprocess.run([sys.executable, CLI_src, "--index", str(idx), "selftest", "--json"],
                               capture_output=True, text=True, timeout=60)
            outs[code] = (__import__("json").loads(r.stdout) or [{}])[0].get("state", "")
        if outs[1] == outs[2]:
            fails.append("rc=1 and rc=2 produce the same state: a missing sample would read as drift")

