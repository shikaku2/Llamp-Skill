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
  3. THE PRICE TRANSLATION (`--rates`). The token classes do not cost the same, so pricing is a
     separate claim from counting: reasoning bills as output, a cache write bills as input unless a
     fourth (cache-creation) rate is given, no rates means NO dollars are printed (a locally served
     model bills nothing, and an invented rate would print an invented bill), and junk rates REFUSE
     before the DB is opened. The priced fixture is the battery's own reuse and create sessions, so
     the flag reproduces the figures README.md publishes instead of inventing new ones.

A synthetic v2 session DB and a synthetic index in a temp dir: the real session store and the real
lane index are never opened. Exit: 0 report | 1 REFUSE (no db, not a v2 db, no token columns, no
session matched, --rates not a list of finite non-negative numbers).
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


class TestPricing(unittest.TestCase):
    """`cost --rates input,output,cache_read[,cache_write]`: dollars per MILLION tokens.

    The fixture's counts and rates are chosen so every dollar figure is exact at the 4 decimals the
    report prints: a rounding fuzz in the price column would otherwise be indistinguishable from a
    wrong rate. The last test then runs the same code over the battery's real counts, which are the
    figures README.md publishes.
    """

    RATES3 = "0.1,0.4,0.02"
    RATES4 = "0.1,0.4,0.02,0.3"
    # (id, input, output, reasoning, cache_read, cache_write), priced at RATES3 then RATES4
    REUSE = ("reuse-session", 10_000, 1_000, 1_000, 50_000, 0)      # $0.0028 both
    DERIVE = ("derive-session", 20_000, 3_000, 2_000, 100_000, 0)   # $0.0060 both
    CACHEW = ("cache-write", 0, 0, 0, 0, 1_000_000)                 # $0.1000 / $0.3000

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.td = Path(self._td.name)
        self.index = _lane(self.td)
        self.db = self._priced_db()

    def tearDown(self):
        self._td.cleanup()

    def _priced_db(self) -> Path:
        """Three sessions: one RUNS an indexed bin, one writes its own script, one is all cache write."""
        db = self.td / "priced.db"
        con = sqlite3.connect(db)
        con.executescript("""
            CREATE TABLE session_v2 (id TEXT PRIMARY KEY, slug TEXT, directory TEXT, title TEXT,
                agent TEXT, model TEXT, cost REAL, tokens_input INTEGER, tokens_output INTEGER,
                tokens_reasoning INTEGER, tokens_cache_read INTEGER, tokens_cache_write INTEGER,
                time_created INTEGER, time_updated INTEGER, time_idle INTEGER);
            CREATE TABLE session_part (message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT,
                call_id TEXT, time_created INTEGER, time_updated INTEGER, data TEXT,
                PRIMARY KEY (message_id, ordinal));
        """)
        model = json.dumps({"id": "m", "providerID": "local", "variant": "medium"})
        for sid, inp, out, reason, cr, cw in (self.REUSE, self.DERIVE, self.CACHEW):
            con.execute("INSERT INTO session_v2 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (sid, sid, "/scratch/P", sid, "build", model, 0.0,
                         inp, out, reason, cr, cw, NOW, NOW, NOW))
        parts = [("reuse-session", _tool("shell", command="bin/gguf-sections --keys a.gguf")),
                 ("derive-session", _tool("write", path="/scratch/P/handrolled.py", content="x\n"))]
        for i, (sid, data) in enumerate(parts):
            con.execute("INSERT INTO session_part VALUES (?,?,?,?,?,?,?,?)",
                        (f"m{i}", sid, i, "tool", f"c{i}", NOW, NOW, data))
        con.commit()
        con.close()
        return db

    def _run(self, *extra):
        return run_cli("--index", str(self.index), "cost", "--db", str(self.db), *extra)

    # ---- the rate parser: this is where a wrong bill would come from ----

    def test_no_rates_means_no_invented_bill(self):
        self.assertIsNone(li._rates(""))
        self.assertIsNone(li._rates("   "))
        out = self._run("--session", "reuse-session").stdout
        self.assertNotIn("priced", out)  # a local model bills nothing: the tool invents nothing

    def test_three_rates_bill_a_cache_write_as_input(self):
        self.assertEqual(li._rates(self.RATES3),
                         {"input": 0.1, "output": 0.4, "cache_read": 0.02, "cache_write": 0.1})

    def test_a_fourth_rate_is_a_separate_cache_creation_price(self):
        r = li._rates(self.RATES4)
        self.assertEqual(r["cache_write"], 0.3)
        self.assertEqual(r["input"], 0.1)

    def test_one_rate_prices_every_class(self):
        self.assertEqual(li._rates("0.3"),
                         {"input": 0.3, "output": 0.3, "cache_read": 0.3, "cache_write": 0.3})

    def test_junk_negative_and_infinite_rates_refuse(self):
        for bad in ("0.1,cheap,0.02", "0.1,-0.4,0.02", "0.1,0.4", "0.1,0.4,0.02,0.3,0.9",
                    "0.1,inf,0.02", "nan,0.4,0.02"):
            with self.assertRaises(ValueError, msg=bad):
                li._rates(bad)
            r = self._run("--session", "reuse-session", "--rates", bad)
            self.assertEqual(r.returncode, 1, bad)
            self.assertIn("REFUSE: --rates", r.stdout, bad)

    def test_bad_rates_refuse_before_the_db_is_opened(self):
        r = run_cli("--index", str(self.index), "cost", "--db", str(self.td / "absent.db"),
                    "--rates", "not,a,rates")
        self.assertEqual(r.returncode, 1)
        self.assertIn("REFUSE: --rates", r.stdout)
        self.assertNotIn("no session DB", r.stdout)

    # ---- the arithmetic, against hand-computed exact figures ----

    def test_reasoning_bills_as_output(self):
        tok = {"input": 0, "output": 1000, "reasoning": 1000, "cache_read": 0, "cache_write": 0}
        self.assertEqual(li._usd(tok, li._rates("0,0.4,0")), 0.0008)   # 2000 generated x 0.4
        self.assertEqual(li._usd(tok, li._rates("0,0.4,0,0")), 0.0008)

    def test_a_cache_write_bills_at_the_input_rate_or_the_fourth_rate(self):
        tok = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 1_000_000}
        self.assertEqual(li._usd(tok, li._rates(self.RATES3)), 0.1)   # 1M x 0.1, the input rate
        self.assertEqual(li._usd(tok, li._rates(self.RATES4)), 0.3)   # 1M x 0.3, cache creation
        three = self._run("--session", "cache-write", "--rates", self.RATES3).stdout
        four = self._run("--session", "cache-write", "--rates", self.RATES4).stdout
        self.assertIn("priced       $0.1000  = input $0.0000 + cache read $0.0000 + cache write "
                      "$0.1000 + output+reasoning $0.0000", three)
        self.assertIn("priced       $0.3000", four)
        self.assertIn("cache write $0.3000", four)

    def test_the_cli_prints_the_bill_and_its_class_split(self):
        r = self._run("--session", "reuse-session", "--rates", self.RATES3)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        out = r.stdout
        self.assertIn("priced = tokens x --rates ($ per million: input 0.1, output+reasoning 0.4, "
                      "cache read 0.02, cache write 0.1)", out)
        self.assertIn("priced       $0.0028  = input $0.0010 + cache read $0.0010 + cache write "
                      "$0.0000 + output+reasoning $0.0008", out)
        # pricing ADDS a line: the token columns are printed exactly as they are without --rates
        self.assertIn("prompt-side  60,000   billed total 62,000", out)
        self.assertIn("input 10,000  output 1,000  reasoning 1,000", out)

    def test_the_rollup_prices_each_group_and_shows_the_dollar_gap(self):
        out = self._run("--session", "reuse-session,derive-session", "--rates", self.RATES3).stdout
        roll = out.split("---- lane rollup ----")[1]
        self.assertIn("priced", roll)                      # the column exists only with --rates
        self.assertIn("$0.0028", roll)                     # the session that ran the indexed bin
        self.assertIn("$0.0060", roll)                     # the session that wrote its own script
        self.assertIn("$+0.0032 per session", roll)
        self.assertIn("1.54M cache-read", roll)            # why money and tokens disagree
        plain = self._run("--session", "reuse-session,derive-session").stdout
        self.assertNotIn("priced", plain.split("---- lane rollup ----")[1])

    def test_json_carries_the_bill_and_the_rates_it_used(self):
        r = self._run("--session", "reuse-session,derive-session", "--rates", self.RATES4, "--json")
        payload = json.loads(r.stdout)
        self.assertEqual(payload["rates_usd_per_million_tokens"], li._rates(self.RATES4))
        by = {s["session_id"]: s for s in payload["sessions"]}
        self.assertEqual(by["reuse-session"]["priced_usd"], 0.0028)
        self.assertEqual(by["reuse-session"]["priced_by_class_usd"],
                         {"input": 0.001, "cache_read": 0.001, "cache_write": 0.0,
                          "output_reasoning": 0.0008})
        self.assertEqual(by["derive-session"]["priced_usd"], 0.006)
        self.assertEqual(payload["rollup"]["used"]["mean_priced_usd"], 0.0028)
        self.assertEqual(payload["rollup"]["unused"]["mean_priced_usd"], 0.006)
        # the class split sums to the bill, and both are the same arithmetic
        parts = by["derive-session"]["priced_by_class_usd"]
        self.assertEqual(round(sum(parts.values()), 6), 0.006)
        self.assertIn("tokens x the rates passed to --rates", payload["rollup"]["pricing_note"])
        self.assertEqual(by["reuse-session"]["cost"], 0.0)  # the DB's own column: 0 for a local model
        plain = json.loads(self._run("--session", "reuse-session", "--json").stdout)
        self.assertNotIn("priced_usd", plain["sessions"][0])
        self.assertNotIn("rates_usd_per_million_tokens", plain)
        self.assertNotIn("mean_priced_usd", plain["rollup"]["used"])

    def test_it_reproduces_the_published_battery_prices(self):
        """The real battery counts, priced at the rates README.md quotes: $0.0070 and $0.0280."""
        rates = li._rates("0.15,0.47,0.016")
        reuse = {"input": 17200, "output": 3595, "reasoning": 2098, "cache_read": 108143,
                 "cache_write": 0}
        create = {"input": 21852, "output": 10317, "reasoning": 25347, "cache_read": 497231,
                  "cache_write": 0}
        self.assertEqual(round(li._usd(reuse, rates), 4), 0.007)
        self.assertEqual(round(li._usd(create, rates), 4), 0.028)
        # and the four-treatment totals the README table prints: $0.0120 / $0.0340 / $0.0438 / $0.0669
        both = {
            "reuse": ((17200, 3595, 2098, 108143), (15691, 1315, 1842, 75936)),
            "create": ((21852, 10317, 25347, 497231), (13860, 2329, 3385, 75871)),
            "extend": ((28379, 9856, 17567, 1331984), (16640, 1184, 2215, 78921)),
            "baseline": ((17798, 13104, 13918, 384060), (24335, 11682, 37725, 1159165)),
        }
        want = {"reuse": 0.012, "create": 0.034, "extend": 0.0438, "baseline": 0.0669}
        for label, sessions in both.items():
            total = sum(li._usd({"input": i, "output": o, "reasoning": r, "cache_read": c,
                                 "cache_write": 0}, rates) for i, o, r, c in sessions)
            self.assertEqual(round(total, 4), want[label], label)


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
