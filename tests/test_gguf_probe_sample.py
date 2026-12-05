#!/usr/bin/env python3
"""The GGUF probe's sample ladder, asserted.

`selftests/gguf-sections.py` measures its live claims against a real file it has to PICK, and the
ladder it now walks is:  an in-window local .gguf  ->  the pinned ggml-org test model ALREADY cached
and re-hashed (no socket)  ->  that model fetched  ->  only when the cache was empty and the fetch
failed, the best local file whatever its size, flagged  ->  NO SAMPLE, exit 2.

Two windows and one rule, both learned the hard way:
  * The WINDOW (MIN_SAMPLE .. MAX_SAMPLE). Taking the smallest .gguf was the wrong rule: a legal
    328 KB control vector out-smalls every quant in the same directory and then becomes the only
    thing the live half measures (measured 2026-12-04, when exactly that happened, and the CLAIM -
    not the tool - failed). A 90 GB checkpoint is the opposite failure: legal, in the search root,
    and `--compare` would stream its payload.
  * The cache is only usable if it is HASH-VERIFIED on every use. The probe already knows these
    files' digests; trusting a filename instead is the exact thing the probe exists to distrust.

No test here opens a socket: `find_sample(fetch=…, cache=…)` takes the fetcher and the cache dir, and
`TEST_MODELS` is monkeypatched to a fixture entry, so the download path, the digest check and the
refusals all run against bytes built in a temp dir.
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
    Sparse: the chooser asks stat for a SIZE, and a size claim needs a truthful size, not a truthful
    number of blocks (which a compressed filesystem does not give)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    with open(path, "wb") as f:
        f.truncate(size)
    return path


class Ladder(unittest.TestCase):
    """find_sample() over roots, cache and fetchers that a test controls."""

    def setUp(self):
        self.mod = load_probe()
        self._saved_models = self.mod.TEST_MODELS
        self._saved = (self.mod.SAMPLE, os.environ.get("LLAMP_GGUF_ROOTS"),
                       os.environ.get("LLAMP_GGUF_FETCH"))
        self.mod.SAMPLE = ""
        self.tmp = Path(tempfile.mkdtemp(prefix="gguf-ladder-"))
        self.roots = self.tmp / "roots"
        self.cache = self.tmp / "cache"
        os.environ["LLAMP_GGUF_ROOTS"] = str(self.roots)
        os.environ.pop("LLAMP_GGUF_FETCH", None)
        self.calls = []

    def tearDown(self):
        self.mod.TEST_MODELS = self._saved_models
        self.mod.SAMPLE, roots, fetch = self._saved
        for key, val in (("LLAMP_GGUF_ROOTS", roots), ("LLAMP_GGUF_FETCH", fetch)):
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        shutil.rmtree(self.tmp, ignore_errors=True)

    def fixture_model(self) -> dict:
        """A TEST_MODELS-shaped entry for a GGUF this test built, with the digest and byte count
        the ladder will demand. The URL is not a URL: the fetcher is injected, so nothing dials out."""
        path = self.tmp / "fixture-source.gguf"
        self.mod.build_gguf(str(path), [("a.w", [8], 0, bytes(range(32))),
                                        ("b.w", [4], 8, bytes(range(16)))],
                            [("general.architecture", "s", "llama")])
        return dict(name="fixture.gguf", url="fake://fixture.gguf",
                    sha256=self.mod.sha256_of(str(path)), bytes=os.path.getsize(str(path)),
                    tensors=2, n_kv=1, kind="llama", dtypes="F32",
                    kv_cost=0, ti_bytes=0, data_start=0, data_region=0, _src=str(path))

    def use_fixture_model(self) -> dict:
        model = self.fixture_model()
        self.mod.TEST_MODELS = (model,)
        return model

    def good_fetch(self, url, dest):
        self.calls.append(url)
        shutil.copyfile(self.mod.TEST_MODELS[0]["_src"], dest)
        return True

    def failing_fetch(self, url, dest):
        self.calls.append(url)
        return False

    def lying_fetch(self, url, dest):                       # a payload that is not the pinned one
        self.calls.append(url)
        Path(dest).write_bytes(b"GGUF" + b"\0" * 40)
        return True

    # ---- the window

    def test_a_tiny_gguf_is_not_the_sample_when_a_weight_sized_one_exists(self):
        # The real incident, in miniature: a 328 KB control vector next to real weight files.
        tiny = make_gguf(self.roots / "alastor-voice-cvec.gguf", 328_096)
        mid = make_gguf(self.roots / "sub" / "quant-BF16.gguf", self.mod.MIN_SAMPLE + 4096)
        make_gguf(self.roots / "quant-IQ3.gguf", self.mod.MIN_SAMPLE * 7)
        got = self.mod.find_sample(self.good_fetch, str(self.cache))
        self.assertTrue(got, "a floor-sized GGUF exists, so the chooser must find one")
        path, size, in_window, whence = got
        self.assertEqual(path, str(mid), "the SMALLEST file at or above the floor and under the "
                                         "ceiling: big enough to be weights, small enough to probe")
        self.assertNotEqual(path, str(tiny), "a control vector must not become the only thing the "
                                             "live claims measure")
        self.assertTrue(in_window, "the window was reached, so the probe may not print a shortfall")
        self.assertEqual(whence, "searched the local roots")
        self.assertEqual(size, 10_489_856, "the size reported is the chosen file's own size")
        self.assertEqual(self.calls, [], "a local in-window sample means no download at all")

    def test_the_window_has_two_edges_and_both_are_asserted(self):
        make_gguf(self.roots / "under.gguf", self.mod.MIN_SAMPLE - 1)
        over = make_gguf(self.roots / "over.gguf", self.mod.MIN_SAMPLE)
        got = self.mod.find_sample(self.good_fetch, str(self.cache))
        self.assertEqual((got[0], got[1], got[2]), (str(over), self.mod.MIN_SAMPLE, True),
                         "the floor is at-or-above, not strictly above")
        # The ceiling edge, in roots cleared of the floor fixture: a 10 GiB file is a checkpoint,
        # and `--compare` would stream its payload. The ladder must reach for the named test model
        # instead of measuring the giant.
        shutil.rmtree(self.roots)
        huge = make_gguf(self.roots / "checkpoint.gguf", self.mod.MAX_SAMPLE)
        self.use_fixture_model()
        got = self.mod.find_sample(self.good_fetch, str(self.cache))
        self.assertEqual(got[0], str(self.cache / "fixture.gguf"),
                         "nothing local fits the window, so the pinned model is the sample")
        self.assertIn("over the 10 GiB ceiling", got[3], got[3])
        self.assertNotEqual(got[0], str(huge))

    def test_a_sub_floor_file_only_becomes_the_sample_when_the_named_model_is_unreachable(self):
        # A box with only small GGUFs is a legitimate state, and so is a box that cannot download.
        # Then the probe measures the small file and SAYS so, instead of measuring nothing.
        make_gguf(self.roots / "b.gguf", 900_000)
        small = make_gguf(self.roots / "a.gguf", 12_000)
        self.use_fixture_model()
        path, size, in_window, whence = self.mod.find_sample(self.failing_fetch, str(self.cache))
        self.assertEqual((path, size, in_window), (str(small), 12_000, False),
                         "the fallback is the smallest, flagged as outside the window")
        self.assertIn("outside the size window", whence)
        self.assertEqual(len(self.calls), 1, "the fetch is tried before falling back, not after")

    # ---- the pinned test model, cached and fetched

    def test_a_cached_test_model_is_used_and_no_socket_step_is_taken(self):
        model = self.use_fixture_model()
        self.cache.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model["_src"], self.cache / model["name"])

        def never(url, dest):
            raise AssertionError("a verified cached sample must not trigger a download")

        path, size, in_window, whence = self.mod.find_sample(never, str(self.cache))
        self.assertEqual(path, str(self.cache / model["name"]))
        self.assertEqual(size, model["bytes"])
        self.assertTrue(in_window, "a 19 MB pinned model is inside the window by design")
        self.assertIn("cached test model, sha256 verified", whence)

    def test_a_cached_copy_that_does_not_hash_is_deleted_and_re_fetched(self):
        model = self.use_fixture_model()
        bad = self.cache / model["name"]
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_bytes(Path(model["_src"]).read_bytes()[:-1])      # right name, wrong bytes
        with tempfile.TemporaryDirectory() as quiet:                 # nothing local to fall back on
            os.environ["LLAMP_GGUF_ROOTS"] = quiet
            got = self.mod.find_sample(self.good_fetch, str(self.cache))
        self.assertIn("fetched the test model", got[3], got[3])
        self.assertEqual(self.calls, [model["url"]], "the rejected copy is replaced by one that "
                                                     "hashes, not trusted")
        self.assertTrue(self.mod.usable(got[0], model), "what the ladder hands back now hashes")

    def test_a_fetched_payload_that_does_not_hash_is_refused_and_leaves_no_sample(self):
        model = self.use_fixture_model()
        with tempfile.TemporaryDirectory() as quiet:
            os.environ["LLAMP_GGUF_ROOTS"] = quiet
            got = self.mod.find_sample(self.lying_fetch, str(self.cache))
        self.assertEqual(got, (), "a file whose digest does not match is not a sample, whatever "
                                  "its name says")
        self.assertEqual(list(self.cache.glob("*")), [], "and nothing is left behind that a later "
                                                         "run could mistake for a sample: no .part, "
                                                         "no file")

    def test_llamp_gguf_fetch_0_means_no_download_even_when_the_cache_is_empty(self):
        self.use_fixture_model()
        make_gguf(self.roots / "small.gguf", 20_000)
        os.environ["LLAMP_GGUF_FETCH"] = "0"

        def never(url, dest):
            raise AssertionError("LLAMP_GGUF_FETCH=0 forbids the fetch outright")

        got = self.mod.find_sample(never, str(self.cache))
        self.assertEqual(got[0], str(self.roots / "small.gguf"))
        self.assertFalse(got[2])
        self.assertIn("outside the size window", got[3])

    def test_llamp_gguf_fetch_0_still_uses_a_verified_cached_model(self):
        model = self.use_fixture_model()
        self.cache.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(model["_src"], self.cache / model["name"])
        os.environ["LLAMP_GGUF_FETCH"] = "0"

        def never(url, dest):
            raise AssertionError("a verified cached sample is not a download")

        got = self.mod.find_sample(never, str(self.cache))
        self.assertEqual(got[0], str(self.cache / model["name"]))
        self.assertIn("cached test model", got[3])

    # ---- the pin, and the miss

    def test_an_explicit_sample_outranks_the_search_and_reports_its_own_size(self):
        # LLAMP_GGUF_SAMPLE is the escape hatch: it pins the file and is never second-guessed,
        # though its size is still reported honestly.
        pinned = make_gguf(self.roots / "pinned.gguf", 1_000_000)
        make_gguf(self.roots / "big.gguf", self.mod.MIN_SAMPLE * 3)
        self.mod.SAMPLE = str(pinned)
        self.assertEqual(self.mod.find_sample(self.good_fetch, str(self.cache)),
                         (str(pinned), 1_000_000, False, "pinned by LLAMP_GGUF_SAMPLE"),
                         "a pinned sub-window file must not read as if the window had been reached")
        self.assertEqual(self.calls, [])

    def test_an_unreadable_pinned_sample_is_a_miss_not_a_crash(self):
        self.mod.SAMPLE = str(self.roots / "gone.gguf")
        self.assertEqual(self.mod.find_sample(self.failing_fetch, str(self.cache)), ())

    def test_nothing_at_all_returns_no_sample(self):
        self.use_fixture_model()
        with tempfile.TemporaryDirectory() as quiet:
            os.environ["LLAMP_GGUF_ROOTS"] = quiet
            self.assertEqual(self.mod.find_sample(self.failing_fetch, str(self.cache / "empty")), ())


class TestMissIsASkip(unittest.TestCase):
    """The ladder returning () has to reach the probe's exit contract: 2 (NO SAMPLE, skipped), never
    0 (which the sidebar would print as measured). FETCH=0 and an empty cache dir make that
    hermetic: the probe cannot reach the named model, so it must report the miss."""

    def test_an_empty_root_exits_2_and_says_no_sample(self):
        with tempfile.TemporaryDirectory() as empty, tempfile.TemporaryDirectory() as cache:
            env = dict(os.environ, LLAMP_GGUF_ROOTS=empty, LLAMP_GGUF_CACHE_DIR=cache,
                       LLAMP_GGUF_FETCH="0")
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
