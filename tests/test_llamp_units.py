#!/usr/bin/env python3
"""Unit tests for the CLI's own helpers and index edits.

`bin/llamp-index` is a source file without a `.py`, so it is loaded by path rather than imported.
Nothing here writes to the real index: every test gets a temp one, and the CLI's `--index` is GLOBAL,
so it goes before the subcommand.
"""
import importlib.util
from importlib.machinery import SourceFileLoader
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tests._battery import DEFAULT_CLI

# `bin/llamp-index` has no .py, so the extension-based finder cannot see it: give the loader
# explicitly. Its main() is behind an `if __name__ == "__main__"` guard, so importing is safe.
LOADER = SourceFileLoader("llamp_index", DEFAULT_CLI)
SPEC = importlib.util.spec_from_loader("llamp_index", loader=LOADER)
li = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(li)


def run_cli(*args, cwd=None):
    return subprocess.run([sys.executable, DEFAULT_CLI, *args], capture_output=True, text=True,
                          timeout=60, cwd=str(cwd) if cwd else None)


class TestIndexNote(unittest.TestCase):
    """The two-index split (a public skeleton beside a private full lane) makes the DEFAULT
    index ambiguous: with the CLI installed as a symlink, HERE follows the link into the repo, so
    `check`/`selftest` with no --index read the SKELETON even though the private lane sits right
    beside the CLI. The helper names which index it read and flags the neighbour - in human output
    only, never in --json."""

    def setUp(self):
        self._saved = li.INVOCATION

    def tearDown(self):
        li.INVOCATION = self._saved

    def _note(self, index_file):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            li._index_note(index_file)
        return buf.getvalue()

    def test_it_names_the_read_index(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            idx = td / "llamp.md"
            idx.write_text("### one\n- bin: bin/one.py\n", encoding="utf-8")
            li.INVOCATION = td  # the index beside the CLI IS the one read
            out = self._note(str(idx))
        self.assertIn("index:", out)
        self.assertIn(str(idx.resolve()), out)
        self.assertNotIn("different llamp.md", out)  # no false alarm when they match

    def test_a_different_neighbour_index_is_flagged(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            private = td / "llamp.md"          # beside the CLI
            read = td / "sub" / "llamp.md"     # the one actually read
            (td / "sub").mkdir()
            private.write_text("### private\n- bin: bin/p.py\n", encoding="utf-8")
            read.write_text("### public\n- bin: bin/q.py\n", encoding="utf-8")
            li.INVOCATION = td
            out = self._note(str(read))
        self.assertIn("index:", out)
        self.assertIn(str(read.resolve()), out)
        self.assertIn("different llamp.md", out)
        self.assertIn("--index", out)  # tells you how to work on the other list

    def test_json_output_stays_pure_data(self):
        # a leading "index:" line would corrupt `llamp-index check … --json | json.load(stdin)`
        c = run_cli("check", "count divisors of a number", "--json")
        json.loads(c.stdout)  # must parse, i.e. no banner prepended
        s = run_cli("selftest", "--json")
        json.loads(s.stdout)
        for r in (c, s):
            self.assertFalse(r.stdout.lstrip().startswith("index:"), r.stdout[:80])

    def test_human_check_names_the_index(self):
        r = run_cli("check", "count divisors of a number")
        first = r.stdout.splitlines()[0] if r.stdout else ""
        self.assertTrue(first.startswith("index:"), r.stdout[:200])


class TestPaths(unittest.TestCase):
    """A relative `bin:` is index-relative; absolute and `~` keep their meaning."""

    def test_relative_resolves_inside_the_index_dir(self):
        self.assertEqual(str(li.abs_path("bin/thing", "/srv/clone/llamp.md")), "/srv/clone/bin/thing")

    def test_absolute_is_untouched_and_tilde_expands(self):
        self.assertEqual(str(li.abs_path("/opt/tools/x", "/srv/clone/llamp.md")), "/opt/tools/x")
        self.assertTrue(li.abs_path("~/tools/x", "").is_absolute())
        self.assertNotIn("~", str(li.abs_path("~/tools/x", "")))

    def test_a_clone_gets_its_own_copy(self):
        home = li.abs_path("bin/gguf-sections", "/elsewhere/llamp.md")
        self.assertEqual(str(home), "/elsewhere/bin/gguf-sections")


class TestNamesAndTimes(unittest.TestCase):
    """The namesake rule is containment on a punctuation-stripped name, and registration order
    is what decides SUPERSEDED vs UPDATE."""

    def test_norm_name_strips_punctuation(self):
        self.assertEqual(li.norm_name("ksmprofit.v2.sh"), "ksmprofitv2sh")
        self.assertEqual(li.norm_name("ksm-profit"), "ksmprofit")

    def test_namesake_is_containment_not_equality(self):
        a, b = li.norm_name("ksm-profit"), li.norm_name("ksmprofit_v3_draft")
        self.assertTrue(b.startswith(a) and (b in a or a in b))

    def test_registration_time_is_an_epoch_and_garbage_is_zero(self):
        self.assertGreater(li.entry_epoch({"updated": "2026-11-30T12:00:00"}), 0.0)
        self.assertEqual(li.entry_epoch({"updated": "yesterday"}), 0.0)
        self.assertEqual(li.entry_epoch({}), 0.0)


class TestScoring(unittest.TestCase):
    """`check` weighs name > when > what, so a task sentence routes to the right entry."""

    def test_stopwords_and_short_tokens_are_dropped(self):
        t = set(li.toks("how do I count the GGUF payload bytes now"))
        self.assertIn("gguf", t)
        self.assertNotIn("how", t)
        self.assertNotIn("i", t)

    def test_name_over_when_over_what(self):
        e = {"name": "gguf-sections", "when": "count GGUF payload bytes", "what": "GGUF bytes"}
        q = {"gguf", "payload", "bytes"}
        s_name = 3.0 * len(q & set(li.toks(e["name"])))
        self.assertGreaterEqual(li.score(e, q), s_name)
        self.assertGreater(li.score(e, q), li.score({"name": "other", "when": e["when"],
                                                     "what": e["what"]}, q))

    def test_a_task_sentence_finds_gguf_sections_on_the_live_index(self):
        r = run_cli("--index", str(Path(DEFAULT_CLI).parent.parent / "llamp.md"),
                    "check", "how many bytes are in this GGUF file's tensor payload")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("gguf-sections", r.stdout)


class TestDocLines(unittest.TestCase):
    """What a script says about itself, without the shebang or a `#===` banner lying for it."""

    def test_shebang_is_skipped_and_docstring_wins(self):
        src = "#!/usr/bin/env python3\n\"\"\"Counts bytes in GGUF files.\"\"\"\nimport sys\n"
        self.assertEqual(li._doc_of(src), "Counts bytes in GGUF files.")

    def test_a_banner_does_not_become_the_doc(self):
        src = "#!/bin/sh\n##############\n## gguf byte accountant ##\n##############\n# real thing\n"
        doc = li._doc_of(src)
        self.assertTrue(doc and set(doc) != {"#", " "}, doc)
        self.assertNotIn("######", doc)

    def test_long_docstrings_are_truncated(self):
        src = "#!/usr/bin/env python3\n\"\"\"" + "word " * 200 + "\"\"\"\n"
        self.assertLessEqual(len(li._doc_of(src)), 111)


class TestProbeStates(unittest.TestCase):
    """`_probe` is the CLI's idea of "this program is there", and `good()` is the whole policy."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_exec_script_is_ok_py_without_shebang_is_ok_interp(self):
        x = self.td / "tool"; x.write_text("# hi\n"); x.chmod(0o755)
        self.assertEqual(li._probe(str(x), "")[0], "ok")
        p = self.td / "plain.py"; p.write_text("print(1)\n")
        st, res = li._probe(str(p), "")
        self.assertEqual(st, "ok-interp")

    def test_missing_and_non_script_are_not_good(self):
        self.assertEqual(li._probe(str(self.td / "nope"), "")[0], "MISSING")
        self.assertFalse(li.good("MISSING"))
        self.assertTrue(li.good("ok-interp"))


class TestIndexEdits(unittest.TestCase):
    """add/update cannot corrupt the index: refusals, relative bins stay relative, and an
    edit rewrites ONE section."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)
        self.idx = self.td / "llamp.md"
        self.idx.write_text("# llamp index\n\n<!-- entries below the marker -->\n\n"
                            "### alpha\n- what: alpha thing\n- when: when alpha needed\n"
                            f"- bin: {self.td / 'alpha.py'}\n- tier: attested\n"
                            f"- updated: {time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
        (self.td / "alpha.py").write_text("# alpha\n", encoding="utf-8")
        (self.td / "beta.py").write_text("# beta\n", encoding="utf-8")
        self.addCleanup(self._tmp.cleanup)

    def test_add_refuses_a_duplicate_name_and_says_update(self):
        r = run_cli("--index", str(self.idx), "add", "--name", "alpha", "--what", "x",
                    "--when", "y", "--bin", str(self.td / "beta.py"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("update --name alpha", r.stdout)

    def test_add_refuses_a_bin_that_is_not_there(self):
        r = run_cli("--index", str(self.idx), "add", "--name", "ghost", "--what", "x",
                    "--when", "y", "--bin", str(self.td / "absent.py"))
        self.assertEqual(r.returncode, 1)
        self.assertIn("MISSING", r.stdout)

    def test_update_rewrites_only_its_own_section(self):
        before = self.idx.read_text(encoding="utf-8")
        r = run_cli("--index", str(self.idx), "update", "--name", "alpha", "--bin",
                    str(self.td / "beta.py"))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        after = self.idx.read_text(encoding="utf-8")
        self.assertIn(f"- bin: {self.td / 'beta.py'}", after)
        self.assertNotIn(f"- bin: {self.td / 'alpha.py'}", after)   # the bin did change
        # exactly one entry still, and the marker plus header untouched: ONE section rewritten
        self.assertEqual(after.count("### "), 1)   # still ONE entry: the section was rewritten,
        # not appended to, and the header/marker lines are untouched
        self.assertEqual(after.count("<!-- entries below the marker -->"), 1)

    def test_an_in_lane_bin_stays_relative_and_not_external(self):
        (self.td / "bin").mkdir()
        (self.td / "bin" / "gamma.py").write_text("# gamma\n", encoding="utf-8")
        r = run_cli("--index", str(self.idx), "add", "--name", "gamma", "--what", "g",
                    "--when", "when g", "--bin", "bin/gamma.py", "--tier", "measured")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        body = self.idx.read_text(encoding="utf-8")
        self.assertIn("- bin: bin/gamma.py", body)          # relative: the lane owns the source
        section = body.split("### gamma")[1]
        self.assertNotIn("- bin-external: true", section)   # and it is NOT marked external
        self.assertNotIn(str(self.td), section)             # no machine path baked in
        self.assertEqual(len(li.parse_index(self.idx)), 2)


class TestRetire(unittest.TestCase):
    """`retire` (aliases unregister/remove/drop) is `add`'s counterpart: index-only, and a
    tombstone so the sweep cannot silently re-register the same program. The bin FILE never
    moves here - retired tools go to ~/archive, and a program with a canonical home is not the
    index's to delete."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)
        self.idx = self.td / "llamp.md"
        self.pend = self.td / "pending.json"
        self.idx.write_text("# llamp index\n\n<!-- entries below the marker -->\n\n"
                            "### alpha\n- what: alpha thing\n- when: when alpha needed\n"
                            f"- bin: {self.td / 'bin' / 'alpha.py'}\n- tier: attested\n"
                            f"- updated: {time.strftime('%Y-%m-%dT%H:%M:%S')}\n\n"
                            "### beta\n- what: beta thing\n- when: when beta needed\n"
                            f"- bin: {self.td / 'bin' / 'beta.py'}\n- tier: measured\n"
                            f"- updated: {time.strftime('%Y-%m-%dT%H:%M:%S')}\n", encoding="utf-8")
        (self.td / "bin").mkdir()
        for n in ("alpha", "beta"):
            (self.td / "bin" / f"{n}.py").write_text(f"# {n}\nimport sys\n", encoding="utf-8")
        self.addCleanup(self._tmp.cleanup)

    def test_retire_removes_only_its_own_section_and_keeps_the_bin_file(self):
        r = run_cli("--index", str(self.idx), "retire", "--name", "alpha",
                    "--pending", str(self.pend))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("RETIRED alpha", r.stdout)
        body = self.idx.read_text(encoding="utf-8")
        self.assertNotIn("### alpha", body)
        self.assertEqual(len(li.parse_index(self.idx)), 1)               # beta survives
        self.assertIn("# llamp index", body)                       # header + marker untouched
        self.assertIn("<!-- entries below the marker -->", body)
        self.assertIn(f"- bin: {self.td / 'bin' / 'beta.py'}", body)   # beta byte-identical
        self.assertTrue((self.td / "bin" / "alpha.py").is_file())      # INDEX-only: bin stays

    def test_the_tombstone_keys_on_the_resolved_bin_path(self):
        run_cli("--index", str(self.idx), "retire", "--name", "alpha", "--pending", str(self.pend))
        store = json.loads(self.pend.read_text(encoding="utf-8"))
        self.assertEqual(len(store["declined"]), 1)
        self.assertEqual(store["declined"][0]["path"], str(self.td / "bin" / "alpha.py"))
        self.assertIn("alpha", store["declined"][0]["reason"])

    def test_the_tombstone_suppresses_the_reoffer_that_keep_searchable_allows(self):
        # a scratch dir that is NOT the lane's own bin dir, so these are real candidates
        scratch = self.td / "scratch"
        scratch.mkdir()
        for n in ("gamma", "delta"):
            (scratch / f"{n}.py").write_text(f"# {n}\nimport sys\n", encoding="utf-8")
        # --keep-searchable: the path is NOT declined, so a lingering file CAN be offered again
        r1 = run_cli("--index", str(self.idx), "remove", "--name", "alpha", "--keep-searchable",
                     "--pending", str(self.pend))
        self.assertEqual(r1.returncode, 0)
        run_cli("--index", str(self.idx), "pending", "refresh", "--pending", str(self.pend),
                "--dir", str(scratch))
        s1 = json.loads(self.pend.read_text(encoding="utf-8"))
        self.assertEqual(s1.get("declined", []), [])       # nothing tombstoned
        # now retire (tombstone) gamma by registering then removing it is overkill; instead point
        # an entry at the scratch file and retire THAT, so the tombstone keys on gamma's path:
        run_cli("--index", str(self.idx), "add", "--name", "gamma", "--what", "g", "--when", "w",
                "--bin", str(scratch / "gamma.py"))
        run_cli("--index", str(self.idx), "retire", "--name", "gamma", "--pending", str(self.pend))
        run_cli("--index", str(self.idx), "pending", "refresh", "--pending", str(self.pend),
                "--dir", str(scratch))
        s2 = json.loads(self.pend.read_text(encoding="utf-8"))
        paths = {d["path"] for d in s2["declined"]}
        self.assertIn(str(scratch / "gamma.py"), paths)     # gamma tombstoned by the retire
        cand = {c["path"] for c in s2["candidates"]}
        self.assertNotIn(str(scratch / "gamma.py"), cand)   # and the sweep does not re-offer it
        self.assertIn(str(scratch / "delta.py"), cand)      # an untombstoned neighbour still shows

    def test_keep_searchable_removes_without_a_tombstone(self):
        r = run_cli("--index", str(self.idx), "remove", "--name", "beta", "--keep-searchable",
                    "--pending", str(self.pend))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("REMOVED beta", r.stdout)
        self.assertNotIn("### beta", self.idx.read_text(encoding="utf-8"))
        self.assertFalse(self.pend.exists())           # nothing declined: re-discoverable by design

    def test_retire_refuses_an_unknown_name(self):
        r = run_cli("--index", str(self.idx), "unregister", "--name", "ghost",
                    "--pending", str(self.pend))
        self.assertEqual(r.returncode, 1)
        self.assertIn("no llamp named ghost", r.stdout)

    def test_the_aliases_reach_the_same_handler(self):
        for verb in ("unregister", "remove", "drop"):
            r = run_cli("--index", str(self.idx), verb, "--name", "ghost", "--pending", str(self.pend))
            self.assertIn("no llamp named ghost", r.stdout, verb)


class TestProbeRunsAbsolute(unittest.TestCase):
    """An index-relative `selftest:` must be RUN by ABSOLUTE path. The popup invokes the CLI from
    the session's cwd, not the lane dir; a relative probe path there cannot be opened by python3,
    it exits 2, and the runner maps that to NO SAMPLE — so clicking "probe all" silently changes
    nothing (measured: gguf-sections and ksm-profit read NO SAMPLE from a foreign cwd until the
    probe subprocess got the absolute path)."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.other = self.td / "elsewhere"
        self.other.mkdir()
        (self.td / "selftests").mkdir()
        (self.td / "selftests" / "probe.py").write_text("print('ok')\n", encoding="utf-8")
        (self.td / "prog.py").write_text("# p\n", encoding="utf-8")
        self.idx = self.td / "llamp.md"
        self.idx.write_text("# i\n\n<!-- m -->\n\n### p\n- what: w\n- when: e\n"
                            f"- bin: {self.td / 'prog.py'}\n- selftest: selftests/probe.py\n"
                            "- tier: measured\n- updated: 2026-01-01T00:00:00\n", encoding="utf-8")

    def test_probe_runs_from_an_unrelated_cwd(self):
        # cwd = a dir with NO selftests/ in it: the old code would look for selftests/probe.py
        # HERE and fail to open it. The fix resolves against the index.
        r = run_cli("--index", str(self.idx), "selftest", "p", "--json", cwd=self.other)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rows = json.loads(r.stdout)
        self.assertEqual(rows[0]["state"], "OK",
                        f"probe did not run from a foreign cwd: {rows[0]}")

    def test_the_index_still_stores_the_relative_form(self):
        # the fix is ONLY about the subprocess; the index must stay clone-portable (relative),
        # never bake in this machine's absolute path.
        r = run_cli("--index", str(self.idx), "update", "--name", "p", "--selftest",
                    "selftests/probe.py")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        section = self.idx.read_text(encoding="utf-8").split("### p")[1]
        self.assertIn("- selftest: selftests/probe.py", section)
        self.assertTrue(any(l.startswith("- selftest:") and str(self.td) not in l
                            for l in section.splitlines()),
                        "the selftest line must stay relative (no baked-in machine path)")


class TestProbeExitContract(unittest.TestCase):
    """A probe's return code IS its claim, and the verdict surface must read each code as exactly
    that: `0` verified -> OK, `1` the check failed -> STALE (do not trust the llamp), `2` could not
    measure HERE (no sample / no privilege) -> NO SAMPLE, ranked like an unprobed row, NEVER as a
    pass. This locks the contract the SKILL and every probe docstring state, so a skipped probe can
    never be dressed up as verified and a real failure never looks 'normal'."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        (self.td / "selftests").mkdir()
        (self.td / "prog.py").write_text("# p\n", encoding="utf-8")
        self.probe = self.td / "selftests" / "probe.py"
        self.idx = self.td / "llamp.md"

    def _index_with_probe(self):
        self.idx.write_text(
            "# i\n\n<!-- m -->\n\n### p\n- what: w\n- when: e\n"
            f"- bin: {self.td / 'prog.py'}\n- selftest: selftests/probe.py\n"
            "- tier: measured\n- updated: 2026-01-01T00:00:00\n", encoding="utf-8")

    def _run(self):
        r = run_cli("--index", str(self.idx), "selftest", "p", "--json")
        rows = json.loads(r.stdout)
        return rows[0]["state"], r.returncode

    def test_probe_exiting_zero_is_OK(self):
        self._index_with_probe()
        self.probe.write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
        state, _ = self._run()
        self.assertEqual(state, "OK")

    def test_probe_exiting_one_is_STALE(self):
        self._index_with_probe()
        self.probe.write_text("import sys\nsys.exit(1)\n", encoding="utf-8")
        state, rc = self._run()
        self.assertEqual(state, "STALE")
        self.assertEqual(rc, 1, "selftest exits 1 so a failing probe is visible to CI")

    def test_probe_exiting_two_is_NO_SAMPLE_not_a_pass(self):
        self._index_with_probe()
        self.probe.write_text("import sys\nsys.exit(2)\n", encoding="utf-8")
        state, rc = self._run()
        self.assertEqual(state, "NO SAMPLE")
        self.assertNotEqual(state, "OK", "a probe that could not run here is NEVER a pass")


class TestInstallMirrorsBins(unittest.TestCase):
    """`install` must symlink EVERY in-lane bin program into the lane, not just llamp-index.
    An IN-LANE entry (`bin: bin/<name>`) resolves under `<lane>/bin/`; a peer who only gets
    llamp-index would see every other in-lane llamp render BROKEN."""

    def test_install_links_every_in_lane_bin_program(self):
        with tempfile.TemporaryDirectory() as td:
            lane = Path(td) / "lane"
            sk = Path(td) / "sk"
            ag = Path(td) / "AGENTS.md"
            ag.write_text("# my notes\n", encoding="utf-8")
            r = run_cli("install", "--lane", str(lane), "--skills", str(sk),
                        "--agents-md", str(ag))
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            repo_bin = Path(DEFAULT_CLI).resolve().parent
            seen = 0
            for f in sorted(repo_bin.iterdir()):
                if f.is_dir() or f.name.endswith((".pyc", ".pyo")):
                    continue
                link = lane / "bin" / f.name
                self.assertTrue(link.is_symlink(), f"not linked: {link}")
                self.assertEqual(link.resolve(), f.resolve(), str(f))
                seen += 1
            self.assertGreaterEqual(seen, 2, "expected more than one in-lane bin to link")
            # the bookkeeping CLI AND the actual llamp programs are all present in the lane bin dir
            names = {p.name for p in (lane / "bin").iterdir()}
            self.assertIn("llamp-index", names)
            self.assertIn("gguf-sections", names)
            self.assertIn("## llamp:", ag.read_text(encoding="utf-8"))


class TestRoundTrip(unittest.TestCase):
    """render -> parse loses nothing, and an appended entry leaves earlier lines byte-identical
    so two peers editing the same index merge cleanly."""

    def test_render_parse_roundtrip(self):
        e = {"name": "x-tool", "what": "does x", "when": "when x", "bin": "bin/x",
             "tier": "measured", "updated": "2026-11-30T00:00:00", "notes": "n",
             "selftest": "selftests/x.py", "env": "none", "bin-external": "false"}
        body = li.render([e])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "llamp.md"
            p.write_text("# i\n\n<!-- m -->\n\n" + body, encoding="utf-8")
            es = li.parse_index(p)
        self.assertEqual(len(es), 1)
        for k, v in e.items():
            self.assertEqual(es[0].get(k), v, k)

    def test_append_leaves_earlier_lines_byte_identical(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "llamp.md"
            p.write_text("# i\n\n<!-- m -->\n\n### a\n- what: a\n- when: a\n"
                         f"- bin: {td}/a\n- tier: attested\n- updated: 2026-01-01T00:00:00\n",
                         encoding="utf-8")
            before = p.read_text(encoding="utf-8")
            li._append_entry(p, {"name": "b", "what": "b", "when": "b", "bin": f"{td}/b",
                                  "tier": "attested", "updated": "2026-01-02T00:00:00"})
            after = p.read_text(encoding="utf-8")
        self.assertTrue(after.startswith(before.rstrip("\n") + "\n"), "an earlier entry was touched")


class TestCrossHarnessSeed(unittest.TestCase):
    """`seed --harness {codex,claude}` reads another agent's transcripts for scripts it WROTE.

    The transcripts are vendor-versioned and also full of things that must never surface as
    candidates: credentials, browser/VM state, and other people's vendored source. These tests
    build synthetic transcripts in a temp dir and assert the real signal is extracted while the
    junk and the format-drift garbage are dropped. The probes are pointed at the temp tree by
    overwriting the module-level CODEX_PROBES / CLAUDE_PROBES the extractors read at call time.
    """

    def _restore_probes(self):
        li.CODEX_PROBES, li.CLAUDE_PROBES = self._saved

    def setUp(self):
        self._saved = (li.CODEX_PROBES, li.CLAUDE_PROBES)
        self.addCleanup(self._restore_probes)

    def test_clean_path_rejects_format_drift_garbage(self):
        # the exact leak shapes the first cut produced: a serialized-JSON colon + escaped newline
        self.assertFalse(li._clean_path("str:\\n./restic_indicator.py"), "colon/backslash garbage must be rejected")
        self.assertFalse(li._clean_path("0:\\nfoo.py"))
        self.assertFalse(li._clean_path("a:b.py"), "a colon is not a path here")
        for ok in ("/tmp/x.py", "./x.py", "x.py", "~/x.py", "sub/dir/y.sh"):
            self.assertTrue(li._clean_path(ok), ok)

    def test_bad_candidate_denies_secrets_and_vendored_trees(self):
        for bad in ("/Users/u/.codex/auth.json", "/x/.credentials/tool.py",
                    "/ext/node_modules/pkg/bad.py", "/a/Crashpad/y.py",
                    "/c/vm_bundles/rootfs.py", "/d/cookies/token.py",
                    "/usr/lib/python3.11/multiprocessing/connection.py",
                    "/opt/app/venv/lib/site-packages/pkg/helper.py"):
            self.assertTrue(li._bad_candidate(bad), bad)
        self.assertFalse(li._bad_candidate("/Users/u/work/helper.py"))
        self.assertFalse(li._bad_candidate("./scratch.py"))

    def test_codex_extractor_finds_writes_and_drops_junk(self):
        with tempfile.TemporaryDirectory() as td:
            sess = Path(td) / "sessions"
            sess.mkdir()
            def line(payload, t="response_item"):
                return json.dumps({"payload": payload, "timestamp": "2026-01-01T00:00:00", "type": t}) + "\n"
            recs = [
                # a real file-creating tool call (arguments as a dict), and the string-args form
                {"type": "function_call", "arguments": {"path": "/tmp/real/real_script.py"}},
                {"type": "function_call", "arguments": json.dumps({"path": "/tmp/real/other_script.sh"})},
                # a shell heredoc write inside the command INPUT of a function_call
                {"type": "function_call", "arguments": {"cmd": "cat > /tmp/real/heredoc.py <<'EOF' ... EOF"}},
                # an apply_patch whose body names the file it wrote
                {"type": "function_call", "name": "apply_patch",
                 "arguments": "*** Update File: /tmp/real/patched.py\n@@\n-a\n+b"},
                # FALSE POSITIVE we are fixing: a stdlib .py path inside a TRACEBACK in a tool RESULT
                {"type": "function_call_output",
                 "output": 'Traceback (most recent call):\n  File "/usr/lib/python3.11/multiprocessing/connection.py", line 464'},
                # denied: credentials, vendored tree
                {"type": "function_call", "arguments": {"path": "/Users/u/node_modules/pkg/bad.py"}},
                {"type": "function_call", "arguments": {"path": "/Users/u/.credentials/tool.py"}},
                # drift: a message string that ONLY a serialized-blob scan would mangle into a path
                {"type": "message", "content": "note about str:\\n./restic_indicator.py"},
            ]
            (sess / "rollout.jsonl").write_text(
                "".join(line(p) for p in recs), encoding="utf-8")
            li.CODEX_PROBES = (str(td),)
            rows = {r["path"]: r for r in li._codex_candidates()}
        self.assertIn("/tmp/real/real_script.py", rows)
        self.assertIn("/tmp/real/other_script.sh", rows)
        self.assertIn("/tmp/real/heredoc.py", rows)
        self.assertIn("/tmp/real/patched.py", rows)  # apply_patch Add/Update is a real write signal
        self.assertEqual(rows["/tmp/real/patched.py"]["edits"], 1)
        self.assertNotIn("/Users/u/node_modules/pkg/bad.py", rows)
        self.assertNotIn("/Users/u/.credentials/tool.py", rows)
        # the traceback-in-output stdlib path must NOT become a candidate
        self.assertNotIn("/usr/lib/python3.11/multiprocessing/connection.py", rows)
        self.assertFalse(any(p.split("/")[-1] == "connection.py" for p in rows),
                         "a stdlib path from a tool OUTPUT leaked as a candidate")
        for p in rows:  # no garbage path survived: no colon, no backslash, no newline
            self.assertNotIn(":", p)
            self.assertNotIn("\\", p)
            self.assertNotIn("\n", p)

    def test_claude_extractor_reads_tool_use_blocks(self):
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "projects"
            proj.mkdir()
            def rec(content):
                return json.dumps({"type": "assistant",
                                   "message": {"role": "assistant", "content": content}}) + "\n"
            blocks = [
                {"type": "tool_use", "name": "Write", "input": {"file_path": "/tmp/proj/app.py", "content": "x"}},
                {"type": "tool_use", "name": "Edit", "input": {"file_path": "/tmp/proj/patched.py"}},
                {"type": "tool_use", "name": "Write", "input": {"file_path": "/tmp/proj/node_modules/z.py"}},
                {"type": "tool_use", "name": "Read", "input": {"file_path": "/tmp/proj/data.json"}},
            ]
            (proj / "s.jsonl").write_text(rec(blocks), encoding="utf-8")
            li.CLAUDE_PROBES = (str(td),)
            rows = {r["path"]: r for r in li._claude_candidates()}
        self.assertIn("/tmp/proj/app.py", rows)
        self.assertIn("/tmp/proj/patched.py", rows)
        self.assertEqual(rows["/tmp/proj/app.py"]["writes"], 1)
        self.assertEqual(rows["/tmp/proj/patched.py"]["edits"], 1)
        self.assertNotIn("/tmp/proj/node_modules/z.py", rows, "vendored tree denied")
        self.assertNotIn("/tmp/proj/data.json", rows, "only .py/.sh are seed candidates")


class TestScanScratchCheckouts(unittest.TestCase):
    """A scratch sweep must see a VENDORED tree as ONE folded directory, not as its file count.

    Measured bug: a tarball build of axolotl dropped into scratch generated 1720 of the 1768
    rows in the live queue - the sweep was offering someone else's whole source tree as
    "scripts that outlived their task". The fix prunes subtrees the way ripgrep, cloc, and
    github-linguist's vendor.yml do: a directory carrying a `.git` dir or a project manifest
    (pyproject.toml, setup.py, package.json, Cargo.toml, go.mod, ...) folds to ONE line with
    its script count, and generated dirs (`__pycache__`, `node_modules`, `venv*`, `build`,
    `dist`) are never descended into.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        s = root / "scratch"
        s.mkdir(parents=True)
        (s / "helper_task.py").write_text("# helper for a task\nimport sys\n", encoding="utf8")
        # a checkout marked by its manifest
        c = s / "proj-build"
        (c / "app").mkdir(parents=True)
        (c / "tests").mkdir()
        (c / "pyproject.toml").write_text("[project]\nname = 'proj'\n", encoding="utf8")
        (c / "app" / "main.py").write_text("def f():\n    return 1\n", encoding="utf8")
        (c / "tests" / "test_main.py").write_text("def test_f():\n    assert True\n", encoding="utf8")
        # a checkout marked only by its .git dir
        g = s / "cloned"
        (g / ".git").mkdir(parents=True)
        (g / ".git" / "config").write_text("[core]\n", encoding="utf8")
        (g / "deep.py").write_text("# deep\n", encoding="utf8")
        # generated dirs: pruned - never offered, and not checkout-folded either
        j = s / "work"
        (j / "node_modules" / "pkg").mkdir(parents=True)
        (j / "node_modules" / "pkg" / "index.py").write_text("X = 1\n", encoding="utf8")
        (j / "__pycache__").mkdir()
        (j / "__pycache__" / "gen.py").write_text("Y = 2\n", encoding="utf8")
        (j / "run_task.sh").write_text("#!/bin/sh\necho hi\n", encoding="utf8")
        # a directory symlink must be reported once as a pointer, never walked twice
        (s / "dirlink").symlink_to(j)
        self.scratch, self.work = s, j

    def tearDown(self):
        self._tmp.cleanup()

    def test_checkout_trees_are_folded_not_enumerated(self):
        cands, fold = li.scan_scratch([self.scratch], [], [], "")
        paths = {c["path"] for c in cands}
        self.assertEqual(paths, {str(self.scratch / "helper_task.py"),
                                 str(self.work / "run_task.sh")},
                         f"the sweep offered: {sorted(paths)}")
        counts = dict(fold["checkouts"])
        self.assertEqual(set(counts), {str(self.scratch / "proj-build"),
                                       str(self.scratch / "cloned")})
        self.assertEqual(counts[str(self.scratch / "proj-build")], 2)  # main.py + test_main.py
        self.assertEqual(counts[str(self.scratch / "cloned")], 1)      # deep.py, not .git/config

    def test_generated_dirs_are_pruned_and_dir_links_folded_once(self):
        cands, fold = li.scan_scratch([self.scratch], [], [], "")
        self.assertTrue(all("node_modules" not in c["path"] and "__pycache__" not in c["path"]
                            for c in cands), f"a generated dir leaked candidates: {cands}")
        self.assertTrue(all("node_modules" not in d for d, _ in fold["checkouts"]),
                        "a junk dir is not a checkout fold")
        self.assertIn(str(self.scratch / "dirlink"), fold["links"])
        # `work` sits under dirlink AND on its own path: run_task.sh must appear exactly once
        self.assertEqual(sum(1 for c in cands if c["path"] == str(self.work / "run_task.sh")), 1)

    def test_pending_refresh_reports_the_checkout_fold(self):
        with tempfile.TemporaryDirectory() as td:
            pend = Path(td) / "pending.json"
            idx = Path(td) / "llamp.md"
            idx.write_text("# llamp\n\n<!-- new entries go below this line -->\n", encoding="utf8")
            r = run_cli("--index", str(idx), "pending", "refresh", "--pending", str(pend),
                        "--dir", str(self.scratch))
            self.assertEqual(r.returncode, 0, r.stderr[-400:])
            self.assertIn("2 checkout tree(s) skipped whole (3 scripts of vendored source)",
                          r.stdout)
            store = json.loads(pend.read_text(encoding="utf8"))
            self.assertEqual(len(store["candidates"]), 2)
            self.assertEqual(len(store["folded"]["checkouts"]), 2)


if __name__ == "__main__":
    unittest.main()
