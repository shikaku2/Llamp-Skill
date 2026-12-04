#!/usr/bin/env python3
"""The GGUF probe's sample chooser, asserted.

`selftests/gguf-sections.py` measures its three live claims against a real file it has to PICK.
Taking the SMALLEST .gguf was the wrong rule: a legal 328 KB control vector out-smalls every
quant in the same directory, and then the live half of the probe measures one non-weight file
(measured 2026-12-04, when exactly that happened and the CLAIM - not the tool - failed). The rule
is now the smallest file AT LEAST `MIN_SAMPLE` big, with a fallback that says what it did.

These tests build both states in a temp dir with sparse files: no model, no GGUF needed on the
box, no network, and no dependency on which files a particular machine happens to own.
"""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path

LANE = Path(__file__).resolve().parent.parent
PROBE = LANE / "selftests" / "gguf-sections.py"


def load_probe():
    """Import the probe as a module: its `main()` is behind the __main__ guard, so this is safe,
    and it is how a probe helper gets asserted without running the probe."""
    loader = SourceFileLoader("gguf_probe", str(PROBE))
    spec = importlib.util.spec_from_loader("gguf_probe", loader=loader)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_gguf(path: Path, size: int) -> Path:
    """A file of exactly `size` bytes that ends .gguf, in a directory that may not exist yet.
    Sparse: the chooser asks stat for a SIZE, and a size claim needs a truthful size, not a
    truthful number of blocks (which a compressed filesystem does not give)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    with open(path, "wb") as f:
        f.truncate(size)
    return path


class TestSampleChoice(unittest.TestCase):
    def setUp(self):
        self.mod = load_probe()
        self._saved = (self.mod.SAMPLE, os.environ.get("LLAMP_GGUF_ROOTS"))
        self.mod.SAMPLE = ""
        self.tmp = Path(tempfile.mkdtemp(prefix="gguf-sample-"))
        os.environ["LLAMP_GGUF_ROOTS"] = str(self.tmp)

    def tearDown(self):
        self.mod.SAMPLE, roots = self._saved
        if roots is None:
            os.environ.pop("LLAMP_GGUF_ROOTS", None)
        else:
            os.environ["LLAMP_GGUF_ROOTS"] = roots
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_a_tiny_gguf_is_not_the_sample_when_a_weight_sized_one_exists(self):
        # The real incident, in miniature: a 328 KB control vector next to real weight files.
        tiny = make_gguf(self.tmp / "alastor-voice-cvec.gguf", 328_096)
        mid = make_gguf(self.tmp / "sub" / "quant-BF16.gguf", self.mod.MIN_SAMPLE + 4096)
        big = make_gguf(self.tmp / "quant-IQ3.gguf", self.mod.MIN_SAMPLE * 7)
        got = self.mod.find_sample()
        self.assertTrue(got, "a floor-sized GGUF exists, so the chooser must find one")
        path, size, floored = got
        self.assertEqual(path, str(mid), "the SMALLEST file at or above the floor: big enough to "
                                        "be weights, small enough to probe in a second")
        self.assertNotEqual(path, str(tiny), "a control vector must not become the only thing the "
                                            "live claims measure")
        self.assertTrue(floored, "the floor was reached, so the probe may not print a shortfall")
        self.assertGreaterEqual(size, self.mod.MIN_SAMPLE)
        self.assertEqual(size, 10_489_856, "the size reported is the chosen file's own size")

    def test_the_floor_beats_a_file_just_under_it(self):
        make_gguf(self.tmp / "under.gguf", self.mod.MIN_SAMPLE - 1)
        over = make_gguf(self.tmp / "over.gguf", self.mod.MIN_SAMPLE)
        path, size, floored = self.mod.find_sample()
        self.assertEqual((path, size, floored), (str(over), self.mod.MIN_SAMPLE, True),
                         "the boundary is at-or-above the floor, not strictly above")

    def test_with_nothing_big_enough_the_smallest_is_used_and_says_so(self):
        # A box with only small GGUFs is a legitimate state; a probe must still measure the
        # tool there instead of reporting nothing. It names the shortfall rather than let a
        # reader infer the sample's calibre from a filename.
        make_gguf(self.tmp / "b.gguf", 900_000)
        small = make_gguf(self.tmp / "a.gguf", 12_000)
        path, size, floored = self.mod.find_sample()
        self.assertEqual((path, size, floored), (str(small), 12_000, False),
                         "the fallback is the smallest, flagged as below the floor")

    def test_an_explicit_sample_outranks_the_search_and_reports_its_own_size(self):
        # LLAMP_GGUF_SAMPLE is the escape hatch: it pins the file, and its size decides whether
        # the probe says "floor reached" or names the shortfall.
        pinned = make_gguf(self.tmp / "pinned.gguf", 1_000_000)
        make_gguf(self.tmp / "big.gguf", self.mod.MIN_SAMPLE * 3)
        self.mod.SAMPLE = str(pinned)
        self.assertEqual(self.mod.find_sample(), (str(pinned), 1_000_000, False),
                         "a pinned sample wins, and a pinned sub-floor file must not read as "
                         "if the floor had been reached")

    def test_an_unreadable_pinned_sample_is_a_miss_not_a_crash(self):
        self.mod.SAMPLE = str(self.tmp / "gone.gguf")
        self.assertEqual(self.mod.find_sample(), ())


class TestMissIsASkip(unittest.TestCase):
    """The chooser returning () has to reach the probe's exit contract: 2 (NO SAMPLE, skipped),
    never 0 (which the sidebar would print as measured)."""

    def test_an_empty_root_exits_2_and_says_no_sample(self):
        with tempfile.TemporaryDirectory() as empty:
            env = dict(os.environ, LLAMP_GGUF_ROOTS=empty)
            env.pop("LLAMP_GGUF_SAMPLE", None)
            r = subprocess.run([sys.executable, str(PROBE)], capture_output=True, text=True,
                               timeout=300, env=env)
        self.assertIn("NO SAMPLE", r.stdout, r.stdout[-400:])
        self.assertEqual(r.returncode, 2, "a probe that measured no GGUF is skipped loudly, "
                                          "not a pass")
        self.assertIn("safetensors", r.stdout.lower(),
                      "the hermetic half still ran, so the verdict is only about the GGUF half")


if __name__ == "__main__":
    unittest.main()
