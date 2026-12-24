#!/usr/bin/env python3
"""Layout test for the review popup: it drives the real TUI plugin and reads what rendered.

A human surface with click handlers has to be tested AS a surface: esbuild bundles
`opencode/llamp-review/tui.tsx` with a stub for `@opencode/plugin/tui` and an injected JSX
factory, `tests/_tui_driver.mjs` calls the `/llamp` command's run() against a fixture HOME, and
the dialog tree plus the toasts come back as JSON. The plugin resolves every path through
`os.homedir()`, so pointing HOME at a throwaway lane is the same lever `install` uses.

The fixture is chosen so the ORDERING assertion means something: four declines, two of which
became REGISTERED bins after the decline (the tombstone and the index disagree), one deleted,
one on disk and unregistered. An empty queue must still open the popup: reading the installed
index and the denial history, and probing from there, is what that state is for.

The fixture's probe for the bookkeeping CLI is a STUB: the real one IS this suite, and letting
it run inside a plugin test would recurse (bundle -> driver -> selftest -> suite -> bundle).
"""
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests._battery import DEFAULT_CLI

LANE = Path(DEFAULT_CLI).resolve().parent.parent
ESBUILD = shutil.which("esbuild")
NODE = shutil.which("node")


class TestReviewPopup(unittest.TestCase):
    """Empty queue still opens the popup; declines show installed-then-denied; both probe."""

    @unittest.skipUnless(ESBUILD and NODE, "needs esbuild and node to drive the TUI plugin")

    def test_empty_queue_still_renders_and_declines_are_ordered(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            lamp = home / ".agents" / "llamp"
            (lamp / "bin").mkdir(parents=True)
            for name in ("llamp-index", "gguf-llamp", "ksmprofit.py"):
                src = DEFAULT_CLI if name == "llamp-index" else LANE / "bin" / name
                (lamp / "bin" / name).symlink_to(src)
            # a real COPY, not a symlink: the right-click retire edits the index, and it must never
            # touch the lane's real llamp.md
            index_text = (LANE / "llamp.md").read_text(encoding="utf-8")
            # The retire target is an entry THIS test injects, not one the lane happens to ship:
            # the public index is a skeleton of examples and a peer's private index is another list
            # again, so naming any of them couples this suite to lane content (measured: retiring
            # the skeleton to its 3 examples made the hardcoded target absent and the suite failed
            # on a correct lane). `other` is whatever real entry the copy does hold, so the
            # "only the clicked one left" assertion travels too.
            target = "fixture-tool"
            fbin = lamp / "bin" / "fixture_tool.py"
            fbin.write_text('#!/usr/bin/env python3\n"""fixture: exists only to be retired"""\n',
                            encoding="utf-8")
            fbin.chmod(0o755)
            shipped = [s.split("\n")[0].strip() for s in index_text.split("### ")[1:]]
            other = next((n for n in shipped if n and n != target), "")
            self.assertTrue(other, "the copied index has no entry at all: nothing to compare the retire against")
            (lamp / "llamp.md").write_text(
                index_text + "\n### fixture-tool\n"
                "- what: fixture entry this suite injects, so the retire path has a target the lane need not ship\n"
                "- when: only tests/test_tui_popup.py\n"
                f"- bin: bin/{fbin.name}\n- tier: attested\n"
                "- updated: 2026-12-01T00:00:00\n", encoding="utf-8")
            (lamp / "selftests").mkdir()
            for name in ("gguf-llamp.py", "ksm-profit.py"):
                (lamp / "selftests" / name).symlink_to(LANE / "selftests" / name)
            (lamp / "selftests" / "llamp-index.py").write_text(
                "# fixture stub: the real probe IS this suite\n"
                "print('OK: fixture probe')\n", encoding="utf-8")
            (lamp / "selftests" / "unittest-parallel.py").symlink_to(
                LANE / "selftests" / "unittest-parallel.py")
            (lamp / "venvs").mkdir()
            (lamp / "venvs" / "README.md").symlink_to(LANE / "venvs" / "README.md")

            # an install-shaped PATH under the fixture HOME, linking THROUGH the fixture lane's
            # own bin dir: realpath then lands on the SAME file as the entry's bin, which is
            # exactly what makes these two declines read as "registered later"
            (home / ".local" / "bin").mkdir(parents=True)
            (home / ".local" / "bin" / "ksmprofit.py").symlink_to(lamp / "bin" / "ksmprofit.py")
            (home / ".local" / "bin" / "gguf-llamp").symlink_to(lamp / "bin" / "gguf-llamp")

            still = lamp / "still_there.py"
            still.write_text("# declined, still on disk\nimport sys\n", encoding="utf-8")
            (lamp / "pending.json").write_text(json.dumps({
                "generated": "2026-11-30T00:00:00",
                "candidates": [],
                "declined": [
                    {"path": str(home / ".local/bin/ksmprofit.py"),
                     "when": "2026-11-29T10:00:00"},
                    {"path": str(home / ".local/bin/gguf-llamp"),
                     "when": "2026-11-28T09:00:00"},
                    {"path": str(lamp / "gone_before.py"), "when": "2026-11-27T08:00:00"},
                    {"path": str(still), "when": "2026-11-26T07:00:00"},
                ],
                "superseded": [],
                "folded": {"duplicates": [], "already_indexed": [], "pointers": []},
            }, indent=1), encoding="utf-8")

            bundle = Path(tmp) / "plugin.mjs"
            r = subprocess.run(
                [ESBUILD, str(LANE / "opencode" / "llamp-review" / "tui.tsx"),
                 "--bundle", "--platform=node", "--format=esm",
                 f"--alias:@opencode/plugin/tui={LANE / 'tests' / '_tui_shim_tui.js'}",
                 f"--inject:{LANE / 'tests' / '_tui_shim_jsx.js'}",
                 "--jsx-factory=__jsx", f"--outfile={bundle}"],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, f"esbuild: {r.stderr[:400]}")
            self.assertTrue(bundle.is_file(), "no bundle written")

            out = subprocess.run(
                [NODE, str(LANE / "tests" / "_tui_driver.mjs"), str(bundle), "--retire", target],
                # LLAMP_GGUF_FETCH=0: the fixture HOME has no pinned-model cache, so the copied
                # index's own probe would dial out for its sample from inside a plugin test. The
                # lane's rule is that no unit test opens a socket; the probe then reports NO SAMPLE,
                # which is a verdict, not a stall.
                env=dict(os.environ, HOME=str(home), LLAMP_GGUF_FETCH="0"), capture_output=True, text=True, timeout=180)
            self.assertEqual(out.returncode, 0, out.stdout[-600:] + "\n" + out.stderr[-600:])
            data = json.loads(out.stdout)
            # read the fixture's state AFTER the driver clicked: the right-click retire writes
            # through the real CLI, so the on-disk index and tombstone are the proof it ran.
            retired_index = (lamp / "llamp.md").read_text(encoding="utf-8")
            retired_pend = json.loads((lamp / "pending.json").read_text(encoding="utf-8"))

        flat = " \n".join(data["texts"])
        clicky = data["clickables"]
        after = data["toastsAfterClicks"]

        # 1. an EMPTY queue opens the popup anyway, and says what is worth looking at
        self.assertTrue(data["dialog"], "no dialog was shown for an empty queue")
        self.assertIn("pending (0)", flat)
        self.assertIn("the index and the declines below are still the view", flat)

        # 2. installed entries come before the denial history
        self.assertIn("llamps (", flat)
        self.assertLess(flat.index("llamps ("), flat.index("declined ("),
                        "the installed index must precede the archive")

        # 3. inside the declines: INSTALLED first, then plain denials, oldest first
        self.assertIn("declined (4: 2 installed since, then 2 denied)", flat)
        flags = [i for i, c in enumerate(clicky) if "REGISTERED as" in c]
        plain = [i for i, c in enumerate(clicky) if "denied 2026-11-2" in c and "REGISTERED" not in c]
        self.assertEqual(len(flags), 2, f"expected two installed-since rows: {clicky}")
        self.assertTrue(plain, f"the plain denials are missing: {clicky}")
        self.assertLess(max(flags), min(plain),
                        f"installed-since declines must sit above the settled ones: {clicky}")
        self.assertIn("gone from disk", " ".join(clicky))
        self.assertIn("~/.agents/llamp", " ".join(clicky), "paths should render with ~, not $HOME")

        # 4. probing works FROM that popup: a click on an installed-since decline runs the probe
        #    of the entry that owns it; a click on a settled decline reports and names the
        #    deliberate re-register. Neither one un-denies.
        joined = " | ".join(after)
        # the driver clicks the OLDEST installed-since decline first (gguf-llamp, denied
        # 2026-11-28), so the probe it fires is that entry's, and the verdict toast names it.
        self.assertIn("registered as gguf-llamp", joined)
        self.assertIn("stays declined forever", joined)
        self.assertIn("llamp-index add", joined)
        self.assertTrue(any(t.startswith("gguf-llamp:") for t in after),
                        f"no probe verdict toast after the click: {after}")

        # 5. right-click on an INSTALLED entry row RETIRES it (index-only + tombstone). This is
        #    add's counterpart, and the popup drives the SAME gated CLI: the fixture index loses
        #    the entry, its bin path becomes a permanent decline, and only a human `add` brings
        #    it back. Nothing here is allowed to touch the lane's real llamp.md - the fixture
        #    was a copy, which is what makes this assertion meaningful.
        self.assertIn(f"RETIRED {target}", joined)
        self.assertNotIn(f"### {target}", retired_index)
        self.assertIn(f"### {other}", retired_index)            # only the clicked one left
        self.assertIn("# llamp \u2014 small programs", retired_index)  # the header prose survives
        declined_paths = {d["path"] for d in retired_pend.get("declined", [])}
        self.assertTrue(any(target in p or target.replace("-", "_") in p for p in declined_paths),
                        f"the retired bin was not tombstoned: {declined_paths}")

        # 5b. the redraw updates the ON-SCREEN list, not just the file. The dialog is a static
        #     closure, so without a re-show the retired row would STILL be rendered and the click
        #     would look like nothing happened (its toast sits behind the opaque panel). The
        #     entry was present in the first render and must be GONE from the re-shown one.
        joined_before = " ".join(data["texts"])
        joined_after = " ".join(data["textsAfter"])
        self.assertIn(target, joined_before, "the pre-click render should show the fixture entry")
        self.assertNotIn(target, joined_after,
                        f"{target} is still on screen after the retire: the dialog did not redraw")
        # and the header count the user reads drops by one, in the live view
        import re as _re
        m1 = _re.search(r"llamps \((\d+),", joined_before)
        m2 = _re.search(r"llamps \((\d+),", joined_after)
        self.assertTrue(m1 and m2)
        self.assertEqual(int(m1.group(1)) - 1, int(m2.group(1)),
                        f"header count did not drop: {m1.group(1)} -> {m2.group(1)}")

    @unittest.skipUnless(ESBUILD and NODE, "needs esbuild and node to drive the TUI plugin")
    def test_setup_probe_never_opens_the_dialog(self):
        """The startup probe AND the idle sweep must NOT pop the review dialog open.

        Reported bug: the panel appeared on its own a few seconds after launching the TUI, and
        again after an indeterminate wait. Cause: `probeNow` (fired at setup) and `sweep` (fired on
        the idle interval) both end in `redraw()`, and `redraw` used to call `review()` unconditionally
        -> `dialog.show()` opened the panel with no click. `redraw` is now gated on an `open` flag;
        background passes refresh the SIDEBAR counters via refreshUI instead. The `--setup-only` driver
        runs cfg.setup() (which fires probeNow) and NOTHING else, then reports how many dialogs opened:
        0 with the fix, >=1 without it.
        """
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            lamp = home / ".agents" / "llamp"
            (lamp / "bin").mkdir(parents=True)
            (lamp / "bin" / "llamp-index").symlink_to(DEFAULT_CLI)
            (lamp / "llamp.md").write_text((LANE / "llamp.md").read_text(encoding="utf-8"),
                                          encoding="utf-8")
            (lamp / "selftests").mkdir()
            (lamp / "selftests" / "llamp-index.py").write_text(
                "# fixture stub probe\nprint('OK: fixture probe')\n", encoding="utf-8")
            (lamp / "pending.json").write_text(json.dumps(
                {"generated": "2026-11-30T00:00:00", "candidates": [], "declined": [],
                 "superseded": [], "folded": {"duplicates": [], "already_indexed": [],
                                              "pointers": []}}, indent=1), encoding="utf-8")

            bundle = Path(tmp) / "plugin.mjs"
            r = subprocess.run(
                [ESBUILD, str(LANE / "opencode" / "llamp-review" / "tui.tsx"),
                 "--bundle", "--platform=node", "--format=esm",
                 f"--alias:@opencode/plugin/tui={LANE / 'tests' / '_tui_shim_tui.js'}",
                 f"--inject:{LANE / 'tests' / '_tui_shim_jsx.js'}",
                 "--jsx-factory=__jsx", f"--outfile={bundle}"],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, f"esbuild: {r.stderr[:400]}")
            self.assertTrue(bundle.is_file(), "no bundle written")

            out = subprocess.run(
                [NODE, str(LANE / "tests" / "_tui_driver.mjs"), str(bundle), "--setup-only"],
                env=dict(os.environ, HOME=str(home), LLAMP_GGUF_FETCH="0"), capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stdout[-600:] + "\n" + out.stderr[-600:])
            data = json.loads(out.stdout)
            self.assertEqual(data["setupShowCount"], 0,
                             f"setup opened the dialog {data['setupShowCount']}x with no click")

    @unittest.skipUnless(ESBUILD and NODE, "needs esbuild and node to drive the TUI plugin")
    def test_sweep_never_opens_the_dialog(self):
        """The IDLE SWEEP must not pop the review dialog open either.

        The live timer fires sweep() on a 6-minute interval (SWEEP_MS), which is too long to wait
        for in a test - but the /llamp-refresh command calls the SAME sweep() directly, so driving
        it with the dialog closed exercises the identical code path. sweep() ends in redraw(), which
        is gated on `open`; a closed panel must stay closed (only its sidebar counters move). The
        driver's --sweep-only resets the dialog counter, runs sweep() via that command, and reports
        how many dialogs it opened: 0 with the fix, 1 without.
        """
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            lamp = home / ".agents" / "llamp"
            (lamp / "bin").mkdir(parents=True)
            (lamp / "bin" / "llamp-index").symlink_to(DEFAULT_CLI)
            (lamp / "llamp.md").write_text((LANE / "llamp.md").read_text(encoding="utf-8"),
                                          encoding="utf-8")
            (lamp / "selftests").mkdir()
            (lamp / "selftests" / "llamp-index.py").write_text(
                "# fixture stub probe\nprint('OK: fixture probe')\n", encoding="utf-8")
            (lamp / "pending.json").write_text(json.dumps(
                {"generated": "2026-11-30T00:00:00", "candidates": [], "declined": [],
                 "superseded": [], "folded": {"duplicates": [], "already_indexed": [],
                                              "pointers": []}}, indent=1), encoding="utf-8")

            bundle = Path(tmp) / "plugin.mjs"
            r = subprocess.run(
                [ESBUILD, str(LANE / "opencode" / "llamp-review" / "tui.tsx"),
                 "--bundle", "--platform=node", "--format=esm",
                 f"--alias:@opencode/plugin/tui={LANE / 'tests' / '_tui_shim_tui.js'}",
                 f"--inject:{LANE / 'tests' / '_tui_shim_jsx.js'}",
                 "--jsx-factory=__jsx", f"--outfile={bundle}"],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, f"esbuild: {r.stderr[:400]}")
            self.assertTrue(bundle.is_file(), "no bundle written")

            out = subprocess.run(
                [NODE, str(LANE / "tests" / "_tui_driver.mjs"), str(bundle), "--sweep-only"],
                env=dict(os.environ, HOME=str(home), LLAMP_GGUF_FETCH="0"), capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stdout[-600:] + "\n" + out.stderr[-600:])
            data = json.loads(out.stdout)
            self.assertEqual(data["sweepShowCount"], 0,
                             f"the sweep opened the dialog {data['sweepShowCount']}x with no click")

    @unittest.skipUnless(ESBUILD and NODE, "needs esbuild and node to drive the TUI plugin")
    def test_reverting_the_gate_reopens_the_dialog(self):
        """Non-vacuity: prove the setup/sweep tests above actually catch the bug.

        A check is *vacuously true* when it passes because the thing it guards never runs, so it
        would still pass with the bug present. The two tests above assert 0 dialogs open; if the
        harness silently stopped reaching probeNow/sweep, they would pass anyway. This rebuilds the
        plugin with the gate REMOVED (redraw() ungated, back to calling review() unconditionally) and
        asserts the OPPOSITE: the panel DOES reopen (>=1) on both setup and sweep. If it does not, the
        other two tests are meaningless. The gate is therefore load-bearing, not decorative.
        """
        with tempfile.TemporaryDirectory() as tmp:
            src = (LANE / "opencode" / "llamp-review" / "tui.tsx").read_text(encoding="utf-8")
            lines = src.splitlines(keepends=True)
            ungated = "".join(l for l in lines if l.strip() != "if (!open) return")
            self.assertEqual(len(lines) - len(ungated.splitlines(keepends=True)), 1,
                             "the gate line must appear exactly once (it moved? update the revert)")
            bad_tsx = Path(tmp) / "ungated.tsx"
            bad_tsx.write_text(ungated, encoding="utf-8")

            home = Path(tmp) / "home"
            lamp = home / ".agents" / "llamp"
            (lamp / "bin").mkdir(parents=True)
            (lamp / "bin" / "llamp-index").symlink_to(DEFAULT_CLI)
            (lamp / "llamp.md").write_text((LANE / "llamp.md").read_text(encoding="utf-8"),
                                          encoding="utf-8")
            (lamp / "selftests").mkdir()
            (lamp / "selftests" / "llamp-index.py").write_text("# stub\nprint('OK')\n", encoding="utf-8")
            (lamp / "pending.json").write_text(json.dumps(
                {"generated": "2026-11-30T00:00:00", "candidates": [], "declined": [],
                 "superseded": [], "folded": {"duplicates": [], "already_indexed": [],
                                              "pointers": []}}, indent=1), encoding="utf-8")

            bundle = Path(tmp) / "plugin_ungated.mjs"
            r = subprocess.run(
                [ESBUILD, str(bad_tsx), "--bundle", "--platform=node", "--format=esm",
                 f"--alias:@opencode/plugin/tui={LANE / 'tests' / '_tui_shim_tui.js'}",
                 f"--inject:{LANE / 'tests' / '_tui_shim_jsx.js'}",
                 "--jsx-factory=__jsx", f"--outfile={bundle}"],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, f"esbuild: {r.stderr[:400]}")

            for flag, key in (("--setup-only", "setupShowCount"), ("--sweep-only", "sweepShowCount")):
                out = subprocess.run(
                    [NODE, str(LANE / "tests" / "_tui_driver.mjs"), str(bundle), flag],
                    env=dict(os.environ, HOME=str(home), LLAMP_GGUF_FETCH="0"), capture_output=True, text=True, timeout=60)
                self.assertEqual(out.returncode, 0, out.stdout[-400:] + "\n" + out.stderr[-400:])
                data = json.loads(out.stdout)
                self.assertGreaterEqual(data[key], 1,
                f"ungated redraw opened {data[key]} dialogs on {flag}: the other tests are vacuous")

    @unittest.skipUnless(ESBUILD and NODE, "needs esbuild and node to drive the TUI plugin")
    def test_sidebar_pending_count_syncs_when_review_opens(self):
        """Opening the review must refresh the SIDEBAR counters, not just the dialog.

        Reported bug: the sidebar said "9 pending" while clicking showed an empty queue. The
        queue on disk WAS empty (a manual `llamp-index pending deny` in a terminal, or another
        session's sweep, changed it after this TUI instance last ran refreshUI — which only
        fires at setup / sweep / probe). review() re-read the queue for the dialog but never
        re-counted the sidebar, so the counter froze at whatever it was at startup. The driver
        opens with the fixture's EMPTY queue, writes 9 candidates, then opens the review: the
        sidebar count must equal what the dialog header shows. The second half reverts the
        marked `refreshUI() // sidebar-sync` line and asserts the mismatch (0 vs 9), so this
        test is not vacuous.
        """
        with tempfile.TemporaryDirectory() as tmp:
            def build_fixture() -> Path:
                home = Path(tmp) / "home"
                lamp = home / ".agents" / "llamp"
                (lamp / "bin").mkdir(parents=True, exist_ok=True)
                for f in (lamp / "bin" / "llamp-index", lamp / "pending.json", lamp / "llamp.md"):
                    if f.is_symlink() or f.exists():
                        f.unlink()
                (lamp / "bin" / "llamp-index").symlink_to(DEFAULT_CLI)
                (lamp / "llamp.md").write_text((LANE / "llamp.md").read_text(encoding="utf8"),
                                               encoding="utf-8")
                (lamp / "selftests").mkdir(exist_ok=True)
                (lamp / "selftests" / "llamp-index.py").write_text(
                    "# fixture stub probe\nprint('OK: fixture probe')\n", encoding="utf-8")
                (lamp / "pending.json").write_text(json.dumps(
                    {"generated": "2026-11-30T00:00:00", "candidates": [], "declined": [],
                     "superseded": [], "folded": {"duplicates": [], "already_indexed": [],
                                                   "pointers": []}}, indent=1), encoding="utf-8")
                return home

            def bundle_from(text: str, out: Path):
                src = Path(tmp) / out.name.replace(".mjs", ".tsx")
                src.write_text(text, encoding="utf-8")
                r = subprocess.run(
                    [ESBUILD, str(src), "--bundle", "--platform=node", "--format=esm",
                     f"--alias:@opencode/plugin/tui={LANE / 'tests' / '_tui_shim_tui.js'}",
                     f"--inject:{LANE / 'tests' / '_tui_shim_jsx.js'}",
                     "--jsx-factory=__jsx", f"--outfile={out}"],
                    capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 0, f"esbuild: {r.stderr[:400]}")

            def drive(bundle: Path, home: Path) -> dict:
                out = subprocess.run(
                    [NODE, str(LANE / "tests" / "_tui_driver.mjs"), str(bundle),
                     "--sidebar-sync", "9"],
                    env=dict(os.environ, HOME=str(home), LLAMP_GGUF_FETCH="0"), capture_output=True, text=True, timeout=120)
                self.assertEqual(out.returncode, 0, out.stdout[-600:] + "\n" + out.stderr[-600:])
                return json.loads(out.stdout)

            src = (LANE / "opencode" / "llamp-review" / "tui.tsx").read_text(encoding="utf-8")
            marker = "refreshUI() // sidebar-sync"
            self.assertEqual(src.count(marker), 2,
                             "review() must refresh the sidebar on open AND after the probe pass")

            # 1. as shipped: the sidebar re-counts when the review opens, and agrees with the dialog
            home = build_fixture()
            bundle_from(src, Path(tmp) / "plugin.mjs")
            data = drive(Path(tmp) / "plugin.mjs", home)
            self.assertEqual(data["sidebarPendAfterSetup"], 0, "fixture setup should start empty")
            self.assertEqual(data["sidebarPendAfterReview"], 9,
                             f"sidebar did not re-count on open: {data}")
            self.assertEqual(data["dialogHeaderPend"], 9, f"dialog header wrong: {data}")
            self.assertEqual(data["sidebarPendAfterReview"], data["dialogHeaderPend"],
                             "sidebar and dialog disagree — exactly the reported bug")

            # 2. non-vacuity: remove the marked line and the mismatch appears (0 vs 9)
            reverted = "\n".join(l for l in src.splitlines() if marker not in l)
            self.assertEqual(len(src.splitlines()) - len(reverted.splitlines()), 2)
            home2 = build_fixture()  # same tmp dir: the driver rewrites the queue per run
            bundle_from(reverted, Path(tmp) / "plugin_reverted.mjs")
            bad = drive(Path(tmp) / "plugin_reverted.mjs", home2)
            self.assertEqual(bad["dialogHeaderPend"], 9, "reverted build must still render 9 rows")
            self.assertEqual(bad["sidebarPendAfterReview"], 0,
                             f"reverted build still synced the sidebar, so test 1 is vacuous: {bad}")

    def test_the_plugin_ships_no_personal_paths(self):
        body = (LANE / "opencode" / "llamp-review" / "tui.tsx").read_text(encoding="utf-8")
        self.assertNotIn("/home/", body, "a personal home path in a public plugin")


if __name__ == "__main__":
    unittest.main()
