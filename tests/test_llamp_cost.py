#!/usr/bin/env python3
"""`llamp-index cost`: what a session billed, and whether it used a program the index owns.

Two claims are tested, because both are the ones a token-savings measurement stands on:

  1. ATTRIBUTION PRECISION. A bin is counted only when a shell command RUNS it — the executable
     slot of a simple command, through an interpreter (`python3 bin/x.py`, `bash -c 'bin/x …'`) or
     a PATH symlink (`~/.local/bin/x`). Naming a bin inside an argument (`grep -n gguf-sections
     README.md`) is NOT reuse. Over-counting there would make reading about a tool look like using
     it, which is exactly how a fake saving gets produced.
  2. THE TOKEN ARITHMETIC. prompt-side = input + cache read + cache write; billed total adds
     output + reasoning; the lane rollup groups sessions by whether they touched an indexed bin and
     prints means recomputed by hand here.

A synthetic v2 session DB and a synthetic index in a temp dir: the real session store and the real
lane index are never opened. Exit: 0 report | 1 REFUSE (no db, not a v2 db, no token columns, no
session matched).
"""
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader
from pathlib import Path

from tests._battery import DEFAULT_CLI

LOADER = SourceFileLoader("llamp_index_cost", DEFAULT_CLI)
SPEC = spec_from_loader("llamp_index_cost", loader=LOADER)
li = module_from_spec(SPEC)
SPEC.loader.exec_module(li)

NOW = 1790000000000

INDEX_TEXT = """### gguf-sections
- what: read the sections of a GGUF
- bin: bin/gguf-sections
- tier: measured

### ksm-profit
- what: shared-memory accounting
- bin: bin/ksmprofit.py
- tier: measured
"""


def _lane(td: Path) -> Path:
    """A temp lane: an index plus the two bins it declares, so a lane path really is a path."""
    (td / "bin").mkdir()
    (td / "bin" / "gguf-sections").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    (td / "bin" / "ksmprofit.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    idx = td / "llamp.md"
    idx.write_text(INDEX_TEXT, encoding="utf-8")
    return idx


def _tool(name, **inp):
    return json.dumps({"type": "tool", "name": name, "state": {"input": inp}})


def _needle(name: str, basename: str):
    """One entry's needle, built the way cmd_cost builds them."""
    _, rx = li._lane_bins([{"name": name, "bin": f"bin/{basename}"}], "/tmp/clone/llamp.md")
    return rx[name]


def _db(td: Path, index: Path, tokens=True, name="sessions.db") -> Path:
    """Two sessions: one that RUNS an indexed bin and one that writes its own script instead.

    The reuse session also names the bin without running it, reads the bin's source, and derives
    two of its own scripts — the exact mix a real run produces, and the mix every count below has
    to separate. The deriving session additionally READS a script an earlier session left behind,
    which is reuse of old work and must never land in the derived count.
    """
    db = td / name
    con = sqlite3.connect(db)
    tok = "" if not tokens else ("tokens_input INTEGER, tokens_output INTEGER, tokens_reasoning "
                                 "INTEGER, tokens_cache_read INTEGER, tokens_cache_write INTEGER, ")
    con.executescript(f"""
        CREATE TABLE session_v2 (id TEXT PRIMARY KEY, slug TEXT, directory TEXT, title TEXT,
            agent TEXT, model TEXT, cost REAL, {tok}time_created INTEGER, time_updated INTEGER,
            time_idle INTEGER);
        CREATE TABLE session_part (message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT,
            call_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT,
            PRIMARY KEY (message_id, ordinal));
    """)
    model = json.dumps({"id": "m", "providerID": "local", "variant": "medium"})
    if tokens:
        con.execute("INSERT INTO session_v2 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("reuse", "reuse", "/scratch/A", "reuse task", "build", model, 0.5,
                     1000, 200, 50, 5000, 0, NOW, NOW + 120000, NOW + 120000))
        con.execute("INSERT INTO session_v2 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("derive", "derive", "/scratch/B", "hand-rolled task", "build", model, 0.5,
                     4000, 800, 300, 9000, 0, NOW + 1000, NOW + 301000, NOW + 301000))
    else:
        con.execute("INSERT INTO session_v2 VALUES (?,?,?,?,?,?,?,?,?,?)",
                    ("reuse", "reuse", "/scratch/A", "reuse task", "build", model, 0.5,
                     NOW, NOW, NOW))
    bin_path = str(index.parent / "bin" / "gguf-sections")
    parts = [
        ("reuse", _tool("shell", command="bin/gguf-sections --compare a.gguf b.gguf")),
        ("reuse", _tool("shell", command="bash -c 'bin/gguf-sections --help' | head -5")),
        ("reuse", _tool("shell", command="grep -n gguf-sections README.md")),
        ("reuse", _tool("read", path=bin_path)),
        ("reuse", _tool("shell", command="cat > /scratch/A/helper.py <<'PY'\nprint(1)\nPY")),
        ("reuse", _tool("write", path="/scratch/A/new_tool.py", content="print(2)\n")),
        ("derive", _tool("write", path="/scratch/B/homebrew.py", content="print(3)\n")),
        ("derive", _tool("shell", command="python3 /scratch/B/homebrew.py")),
        # A script some EARLIER session left behind: opened, never written. Reusing it must not be
        # counted as deriving it, or the whole reuse/derive distinction collapses.
        ("derive", _tool("read", path="/scratch/B/from_an_earlier_session.py")),
    ]
    for i, (sid, data) in enumerate(parts):
        con.execute("INSERT INTO session_part VALUES (?,?,?,?,?,?,?,?)",
                    (f"m{i}", sid, i, "tool", f"c{i}", NOW, NOW, data))
    con.commit()
    con.close()
    return db


def run_cli(*args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, DEFAULT_CLI, *args], capture_output=True, text=True, timeout=60)


class TestAttribution(unittest.TestCase):
    """`_called_bins` decides what counts as reuse: precision is the whole point."""

    def setUp(self):
        self.rx = {"gguf-sections": _needle("gguf-sections", "gguf-sections"),
                   "ksm-profit": _needle("ksm-profit", "ksmprofit.py")}

    def test_a_direct_call_counts(self):
        self.assertEqual(li._called_bins("bin/gguf-sections --compare a b", self.rx), {"gguf-sections"})

    def test_a_path_symlink_counts_by_basename(self):
        self.assertEqual(li._called_bins("~/.local/bin/gguf-sections --help", self.rx), {"gguf-sections"})

    def test_an_interpreter_prefix_counts_the_script_it_runs(self):
        self.assertEqual(li._called_bins("python3 bin/ksmprofit.py --rss", self.rx), {"ksm-profit"})
        self.assertEqual(li._called_bins("sudo python3 -u bin/ksmprofit.py", self.rx), {"ksm-profit"})

    def test_bash_c_counts_the_command_inside_it(self):
        self.assertEqual(li._called_bins("bash -c 'bin/gguf-sections --compare a b'", self.rx),
                         {"gguf-sections"})

    def test_naming_a_bin_in_an_argument_is_not_using_it(self):
        self.assertEqual(li._called_bins("grep -n gguf-sections README.md", self.rx), set())
        self.assertEqual(li._called_bins("echo mention of ksm-profit here", self.rx), set())

    def test_a_longer_word_containing_the_name_is_not_the_name(self):
        self.assertEqual(li._called_bins("run gguf-sections-extra.sh", self.rx), set())

    def test_every_simple_command_in_a_pipeline_is_checked(self):
        self.assertEqual(li._called_bins("cd /tmp && bin/gguf-sections x || echo failed", self.rx),
                         {"gguf-sections"})


class TestCostReport(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = Path(self._td.name)
        self.index = _lane(self.td)
        self.db = _db(self.td, self.index)

    def tearDown(self):
        self._td.cleanup()

    def _run(self, *extra):
        return run_cli("--index", str(self.index), "cost", "--db", str(self.db), *extra)

    def test_it_reports_both_sessions_with_the_hand_computed_arithmetic(self):
        r = self._run("--session", "reuse,derive")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout
        for want in ("prompt-side  6,000   billed total 6,250",
                     "prompt-side  13,000   billed total 14,100",
                     "model        local/m#medium",
                     "wall 2.0 min",
                     "tool calls 6",
                     "bins run     gguf-sections 2",
                     "bins read/edited  gguf-sections read 1",
                     "scripts derived 2  helper.py, new_tool.py",
                     "tool calls 3",
                     "scripts read (not written) 1  from_an_earlier_session.py"):
            self.assertIn(want, out, out)
        # the direct call and the bash -c call are the two runs; the grep is NOT one
        self.assertIn("gguf-sections 2", out)
        self.assertNotIn("gguf-sections 3", out)

    def test_an_explicit_id_list_keeps_the_given_order(self):
        out = self._run("--session", "derive,reuse").stdout
        self.assertLess(out.index("== derive"), out.index("== reuse"))
        out = self._run("--session", "reuse,derive").stdout
        self.assertLess(out.index("== reuse"), out.index("== derive"))

    def test_the_deriving_session_touched_no_bin(self):
        payload = json.loads(self._run("--session", "reuse,derive", "--json").stdout)
        by = {s["session_id"]: s for s in payload["sessions"]}
        self.assertEqual(by["derive"]["bins_invoked"], {})
        self.assertEqual(by["derive"]["bins_touched"], {})
        self.assertEqual(by["derive"]["scripts_derived"], ["/scratch/B/homebrew.py"])
        self.assertEqual(by["derive"]["scripts_read"], ["/scratch/B/from_an_earlier_session.py"])
        self.assertIn("scripts derived 1  homebrew.py",
                      self._run("--session", "reuse,derive").stdout)

    def test_reading_an_older_script_is_reuse_not_derivation(self):
        """The distinction the whole measurement turns on: opening last week's parser wrote nothing."""
        payload = json.loads(self._run("--session", "derive", "--json").stdout)
        row = payload["sessions"][0]
        self.assertEqual(row["scripts_derived"], ["/scratch/B/homebrew.py"])
        self.assertEqual(row["scripts_read"], ["/scratch/B/from_an_earlier_session.py"])
        roll = self._run("--session", "derive").stdout.split("---- lane rollup ----")[1]
        self.assertIn("scripts = written by that session (re-derived); read = a script it opened "
                      "but did not write", roll)
        self.assertEqual(payload["rollup"]["unused"]["mean_scripts_read"], 1.0)

    def test_the_lane_rollup_groups_by_bin_use(self):
        out = self._run("--session", "reuse,derive").stdout
        roll = out.split("---- lane rollup ----")[1]
        self.assertIn("used an indexed bin", roll)
        self.assertIn("never touched one", roll)
        self.assertIn("6,000.0", roll)     # mean prompt-side of the bin-using session
        self.assertIn("13,000.0", roll)    # mean prompt-side of the deriving session
        self.assertIn("+7,000.0 tokens per session", roll)

    def test_json_carries_the_same_numbers(self):
        r = self._run("--session", "reuse,derive", "--json")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        payload = json.loads(r.stdout)  # a banner line prepended would break this
        by = {s["session_id"]: s for s in payload["sessions"]}
        self.assertEqual(by["reuse"]["prompt_side_tokens"], 6000)
        self.assertEqual(by["reuse"]["billed_total_tokens"], 6250)
        self.assertEqual(by["reuse"]["bins_invoked"], {"gguf-sections": 2})
        self.assertEqual(by["reuse"]["bins_touched"], {"gguf-sections": {"read": 1}})
        self.assertEqual(len(by["reuse"]["scripts_derived"]), 2)
        self.assertFalse(by["derive"]["used_lane"])
        self.assertEqual(payload["rollup"]["used_an_indexed_bin"], 1)
        self.assertEqual(payload["rollup"]["never_touched_one"], 1)
        self.assertEqual(payload["rollup"]["used"]["mean_tool_calls"], 6)

    def test_dir_and_since_select_sessions(self):
        out = self._run("--dir", "/scratch/A").stdout
        self.assertEqual(out.count("\n== "), 1)
        self.assertIn("reuse task", out)
        r = self._run("--since", str(NOW + 500))
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("hand-rolled task", r.stdout)
        self.assertNotIn("reuse task", r.stdout)

    def test_no_session_matched_refuses_rather_than_printing_an_empty_report(self):
        r = self._run("--session", "nosuch")
        self.assertEqual(r.returncode, 1)
        self.assertIn("no session matched", r.stdout)

    def test_a_db_without_token_columns_refuses(self):
        db = _db(self.td, self.index, tokens=False, name="notokens.db")
        r = run_cli("--index", str(self.index), "cost", "--db", str(db))
        self.assertEqual(r.returncode, 1)
        self.assertIn("no token accounting", r.stdout)

    def test_a_non_v2_db_refuses_and_names_the_other_reader(self):
        db = self.td / "legacy.db"
        con = sqlite3.connect(db)
        con.executescript("CREATE TABLE session (id TEXT PRIMARY KEY);")
        con.commit()
        con.close()
        r = run_cli("--index", str(self.index), "cost", "--db", str(db))
        self.assertEqual(r.returncode, 1)
        self.assertIn("not a v2 session DB", r.stdout)
        self.assertIn("opencode-sleep-bridge --tokens", r.stdout)


class TestLaneBinNeedles(unittest.TestCase):
    """Index-relative bins resolve inside whoever cloned the lane, and a name with no `bin:`
    is still a needle so an entry can be matched by the word people type for it."""

    def test_relative_bins_resolve_inside_the_cloned_lane(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "bin").mkdir()
            (td / "bin" / "gguf-sections").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            (td / "bin" / "ksmprofit.py").write_text("#!/usr/bin/env python3\n", encoding="utf-8")
            idx = td / "llamp.md"
            idx.write_text(INDEX_TEXT, encoding="utf-8")
            paths, rx = li._lane_bins(li.parse_index(idx), str(idx))
            self.assertEqual(paths[os.path.realpath(str(td / "bin" / "gguf-sections"))], "gguf-sections")
            self.assertEqual(paths[os.path.realpath(str(td / "bin" / "ksmprofit.py"))], "ksm-profit")
            self.assertTrue(rx["ksm-profit"].fullmatch("ksmprofit.py"))
            self.assertIsNone(rx["ksm-profit"].fullmatch("gguf-sections"))

    def test_a_bin_field_of_dash_is_not_a_path(self):
        with tempfile.TemporaryDirectory() as td:
            idx = Path(td) / "llamp.md"
            idx.write_text("### note-only\n- bin: -\n- selftest: -\n", encoding="utf-8")
            paths, rx = li._lane_bins(li.parse_index(idx), str(idx))
            self.assertEqual(paths, {})
            self.assertTrue(rx["note-only"].fullmatch("note-only"))


if __name__ == "__main__":
    raise SystemExit(unittest.main())
