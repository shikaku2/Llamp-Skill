#!/usr/bin/env python3
"""Hygiene tests for the lane itself, not its CLI.

These are the guards that keep a PUBLIC repo public and its claims honest: no machine's paths in
the files a peer clones, no entry naming a program that is not there, no field the parser cannot
read, no file that does not compile, and a `check` that still routes a real task to a real entry.
They are cheap and they fail LOUDLY, which is the only way a username sneaking back into a doc
line gets noticed before a peer sees it.
"""
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

from tests._battery import DEFAULT_CLI

LANE = Path(DEFAULT_CLI).resolve().parent.parent
INDEX = LANE / "llamp.md"
PERSONAL = re.compile(r"/home/[A-Za-z0-9._-]+/")
PUBLIC = ["llamp.md", "README.md", "SKILL.md"]


def public_files():
    for name in PUBLIC:
        yield LANE / name
    for sub in ("bin", "selftests", "tests", "bench"):
        d = LANE / sub
        if d.is_dir():
            for f in sorted(d.rglob("*")):
                if f.is_file() and f.suffix in (".py", "", ".md", ".json") and "__pycache__" not in f.parts:
                    yield f
    tui = LANE / "opencode" / "llamp-review" / "tui.tsx"
    if tui.is_file():
        yield tui


class TestNoMachinePaths(unittest.TestCase):
    """A public lane indexes `~/…` or index-relative paths, never one person's home."""

    def test_no_personal_home_paths_in_public_files(self):
        hits = []
        for f in public_files():
            for n, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if PERSONAL.search(line):
                    hits.append(f"{f.relative_to(LANE)}:{n}: {line.strip()[:90]}")
        self.assertEqual(hits, [], "personal paths in public files:\n" + "\n".join(hits))

    def test_an_in_lane_entry_is_index_relative(self):
        """`bin-external: false` and a RELATIVE `bin:` are the same claim stated twice: an entry
        that says the lane owns the source must not bake in one machine's path. The lane's programs
        sit in `bin/` and in `bench/`; what the rule protects is relativity, not one directory name."""
        for section in INDEX.read_text(encoding="utf-8").split("### ")[1:]:
            ext = re.search(r"^- bin-external: (.*)$", section, re.M)
            raw = re.search(r"^- bin: (.*)$", section, re.M)
            if not ext or not raw or not ext.group(1).strip().lower() == "false":
                continue
            value = raw.group(1).strip()
            self.assertTrue(value.startswith(("bin/", "bench/")),
                            f"external:false but the path is not index-relative: {value!r}")
            self.assertNotRegex(value, r"^(/|~)", f"external:false yet the bin is an absolute or home path: {value!r}")
            self.assertTrue((LANE / value).exists(), f"{value}: an in-lane bin the clone does not contain")


class TestEntryFields(unittest.TestCase):
    """Every entry parses, names a program that exists, and uses only fields the parser knows."""

    def setUp(self):
        sys.path.insert(0, str(LANE / "bin"))
        from importlib.machinery import SourceFileLoader
        import importlib.util
        loader = SourceFileLoader("llamp_index", str(DEFAULT_CLI))
        spec = importlib.util.spec_from_loader("llamp_index", loader=loader)
        self.li = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.li)
        self.es = self.li.parse_index(INDEX)

    def test_the_index_parsed_something(self):
        # The public index is a SKELETON: the three examples TestCheckRouting below routes on.
        # A full private index lives elsewhere on a machine, so the floor is the skeleton's own
        # size - the point of this test is "the parser returned what is there", not "how many".
        self.assertGreaterEqual(len(self.es), 3, "the index read as empty: parser drift")

    def test_only_known_fields_appear_in_entries(self):
        keys = set()
        for line in INDEX.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^- ([a-z][a-z_-]*):", line)
            if m:
                keys.add(m.group(1))
        unknown = keys - set(self.li.FIELDS)
        self.assertEqual(unknown, set(), f"fields the parser drops: {sorted(unknown)}")

    def test_every_entry_carries_the_mandatory_fields(self):
        for e in self.es:
            for f in ("what", "when", "bin", "tier", "updated"):
                self.assertTrue((e.get(f) or "").strip(), f"{e['name']} is missing {f}")
            self.assertIn(e["tier"], ("unreviewed", "attested", "measured", "closed-form"),
                          f"{e['name']} has an unknown tier: {e['tier']!r}")

    def test_every_bin_and_selftest_resolves_on_disk(self):
        for e in self.es:
            for key in ("bin", "selftest"):
                raw = (e.get(key) or "").strip()
                if not raw or raw == "-":
                    continue
                st, resolved = self.li._probe(raw, str(INDEX))
                self.assertTrue(self.li.good(st), f"{e['name']}: {key} is {st} ({resolved})")

    def test_no_index_path_is_markdown_escaped(self):
        """`scripts/cpt\\_lint.py` is a markdown escape, not a file name: `_probe` refuses any path
        containing a backslash, so an entry written that way is permanently BROKEN and reads as a
        missing program. Paths in `llamp.md` are literal."""
        for e in self.es:
            for key in ("bin", "selftest"):
                raw = (e.get(key) or "").strip()
                self.assertNotIn("\\", raw, f"{e['name']}: {key} {raw!r} is escaped, not a path")

    def test_declared_selftests_are_the_lane_own_copies(self):
        """A probe path is index-relative, so a clone probes its own checkout: assert that shape
        rather than trusting the docs to say it."""
        for e in self.es:
            raw = (e.get("selftest") or "").strip()
            if raw:
                self.assertTrue(raw.startswith("selftests/"),
                                f"{e['name']} probe should be index-relative: {raw!r}")


class TestPythonCompiles(unittest.TestCase):
    """A lane that documents commands must at least parse: a syntax error is a broken entry."""

    def test_every_python_file_compiles(self):
        bad = []
        for sub in ("bin", "selftests", "tests"):
            d = LANE / sub
            if not d.is_dir():
                continue
            for f in sorted(d.rglob("*")):
                if f.is_file() and (f.suffix == ".py" or f.parent.name == "bin"):
                    try:
                        compile(f.read_text(encoding="utf-8"), str(f), "exec")
                    except SyntaxError as exc:
                        bad.append(f"{f.relative_to(LANE)}: {exc}")
        self.assertEqual(bad, [], "\n".join(bad))


class TestCheckRouting(unittest.TestCase):
    """`check` is the pre-task gate: a task sentence must reach the entry that answers it."""

    def check(self, task):
        r = subprocess.run([sys.executable, DEFAULT_CLI, "--index", str(INDEX), "check", task],
                           capture_output=True, text=True, timeout=60)
        return r

    def matched(self, task):
        r = self.check(task)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return r.stdout

    def test_gguf_task_finds_gguf_sections(self):
        self.assertIn("gguf-sections", self.matched("count the bytes of this GGUF file's tensor payload"))

    def test_rss_task_finds_ksm_profit(self):
        self.assertIn("ksm-profit", self.matched(
            "is this process RSS number being deflated by kernel page sharing"))

    def test_unit_test_task_finds_unittest_parallel(self):
        self.assertIn("unittest-parallel", self.matched(
            "run this project's python unit tests across all cores"))

    def test_an_unrelated_task_says_nothing_matches_rather_than_inventing_one(self):
        r = self.check("reformat the colour scheme of the desktop widget")
        self.assertEqual(r.returncode, 2, "check must refuse to guess: rc should be 2")
        self.assertIn("NO LLAMP APPLICABLE", r.stdout)


class TestTeachesTheFix(unittest.TestCase):
    """The lane must DOCUMENT, in files a peer (and the reviewing LLM) read, HOW to get out of an
    UNPROBED row: both exits named - probe it to `measured`, or retire a machine-specific one-off.
    Guards the guidance against silently drifting back to a bare verdict with no recipe."""

    def test_skill_names_both_exits_and_the_probe_contract(self):
        skill = (LANE / "SKILL.md").read_text(encoding="utf-8")
        for token in ("Is it an llamp at all?", "Exit contract", "NO SAMPLE", "STALE",
                      "well-formed", "tombstone", "retire", "--tier measured"):
            self.assertIn(token, skill, f"SKILL.md must teach {token!r}")

    def test_the_cli_no_probe_detail_names_the_action(self):
        cli = (LANE / "bin" / "llamp-index").read_text(encoding="utf-8")
        line = next(l for l in cli.splitlines() if 'found("NO PROBE"' in l)
        for token in ("no-sample", "--tier measured", "RETIRE", "machine-specific"):
            self.assertIn(token, line, f"the NO PROBE detail must suggest {token!r}")


class TestTestLayout(unittest.TestCase):
    """The layout `unittest-parallel -s . -t . -p 'test_*.py'` needs: a package, and modules
    discovery can import package-qualified."""

    def test_tests_is_a_package(self):
        self.assertTrue((LANE / "tests" / "__init__.py").is_file(),
                        "without it, -t . breaks package-qualified imports under a parallel runner")

    def test_module_names_are_discoverable(self):
        mods = sorted(p.name for p in (LANE / "tests").glob("test_*.py"))
        self.assertGreaterEqual(len(mods), 3, mods)
        # the shared harness must NOT match the discovery pattern, or it would run as a test
        # module; and the package marker has to be there for -t . to keep imports working
        helpers = [p.name for p in (LANE / "tests").glob("_*.py") if p.name != "__init__.py"]
        self.assertEqual(helpers, ["_battery.py"])
        self.assertEqual((LANE / "tests" / "test_lane_hygiene.py").name[:5], "test_")


if __name__ == "__main__":
    unittest.main()
