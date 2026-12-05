#!/usr/bin/env python3
"""gguf-sections' remote mode, asserted without a network.

A URL is accepted wherever a FILE is, and the tool reads only what a GGUF's layout needs: the magic,
the KV section and the tensor-info records are one contiguous prefix, so the account closes before
the payload is reached. That is only worth claiming if the same account comes out of both reads, and
only worth testing if the test never dials out — so `parse_remote(url, head=…, rng=…)` takes its two
request shapes as arguments, and these tests serve them from fixture bytes.

The fixtures reuse the probe's `build_gguf` / `build_st`, so a GGUF and a safetensors file in a temp
dir are the same bytes whether they reach the parser through `open()` or through a fake server. The
real HTTP behaviour these fakes stand in for was measured 2026-12-04 against huggingface.co: a HEAD
with redirects not followed answers 302 carrying `x-linked-size` and a 64-hex `x-linked-etag`, and a
GET with `Range:` answers 206 with `Content-Range: bytes a-b/TOTAL`.

Truncation is the case worth the most care, and the three shapes are three different answers, each
asserted against the message the tool actually prints: a header cut inside itself ("the header does
not fit the bytes"), a header whose padding lands past EOF ("promises more than the bytes there"),
and a payload cut short, which a GGUF cannot be hard-failed on — it declares no total length — so it
warns per flat tensor exactly where the same file warns when it is truncated locally.
"""
import contextlib
import importlib.util
import io
import shutil
import struct
import subprocess
import tempfile
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path

LANE = Path(__file__).resolve().parent.parent
BIN = LANE / "bin" / "gguf-sections"
PROBE = LANE / "selftests" / "gguf-sections.py"

EXAMPLE = "https://example.invalid/f"


def load(path: str, name: str):
    loader = SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader=loader)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gg = load(BIN, "gguf_sections_under_test")
probe = load(PROBE, "gguf_probe_for_fixtures")

# The keys a parse() answer carries. `accounted` is deliberately absent: main() computes it from the
# others, so comparing it here would compare a derived number twice and prove nothing.
ACCOUNT_KEYS = ("format", "size", "n_tensors", "n_kv", "kv_cost", "ti_bytes", "align", "pad_before",
                "data_start", "data_region", "dtypes", "warnings", "n_lora", "flat_sum", "kind")
ST_KEYS = ("format", "size", "n_tensors", "params", "header_len", "data_start", "data_region",
           "declared_end", "gaps", "trailing", "warnings", "flat_sum")


def server(data: bytes, published=None, total=None, log=None):
    """(head, rng) standing in for a hub: HEAD states a size and maybe a digest, ranged GET serves
    exact slices and records what it was asked for, so a test can assert how much was transferred."""
    total = len(data) if total is None else total

    def head(url):
        return total, published, ("fake hub: a 64-hex sha256 of the served bytes" if published
                                  else "fake hub published no digest")

    def rng(url, start, end):
        if log is not None:
            log.append((start, end))
        if start >= total:
            raise SystemExit(f"{url}: asked for bytes {start}-{end} of a {total} B file")
        body = data[start:min(end, total - 1) + 1]
        return gg.checked_range(url, start, end, body)

    return head, rng


class TestRemoteGGUF(unittest.TestCase):
    """A GGUF flat enough for its tensors' sizes to be checkable (F32), with 60 KB of KV string in
    front of them so the prefix is worth fetching and the 4 MB payload behind them is not."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gguf-remote-"))
        self.path = self.tmp / "fixture.gguf"
        probe.build_gguf(str(self.path),
                         [("a.w", [8], 0, bytes(range(32))),
                          ("b.w", [16], 0, bytes(1 << 12)),
                          ("c.w", [1024, 1024], 0, bytes(4 << 20))],
                         [("general.architecture", "s", "llama"),
                          ("tokenizer.ggml.model", "s", "gpt2"),
                          ("tokenizer.ggml.pre", "s", "qwen-b"),
                          ("filler", "s", "x" * 60_000)])
        self.url = "https://example.invalid/fixture.gguf"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def fetch(self, data, published=None, log=None, cap=None):
        return gg.parse_remote(self.url, *server(data, published=published, log=log), cap=cap)

    # ---- the claim

    def test_a_remote_account_equals_the_local_one_number_for_number(self):
        """The claim the whole mode rests on: fewer bytes in, the same numbers out."""
        local = gg.parse(str(self.path))
        remote = self.fetch(bytes(self.path.read_bytes()))
        diff = {k: (local.get(k), remote.get(k)) for k in ACCOUNT_KEYS if local.get(k) != remote.get(k)}
        self.assertEqual(diff, {}, f"remote and local accounts disagree: {diff}")
        self.assertEqual(remote["size"], self.path.stat().st_size,
                         "the size a remote account states is the hub's byte count, since a reader "
                         "that fetched 1 MiB cannot stat the rest")

    # ---- what came off the server

    def test_it_fetches_a_window_and_never_the_whole_file(self):
        log = []
        data = bytes(self.path.read_bytes())
        remote = self.fetch(data, log=log)
        fetched = remote["remote"]["fetched"]
        self.assertEqual(fetched, min(len(data), gg.REMOTE_WINDOW),
                         "one window is enough here, so that is exactly what it paid for")
        self.assertLess(fetched, 1.2 * (1 << 20), "growth is bounded: a prefix is a prefix")
        self.assertLess(fetched, 0.05 * len(data), "4 MB of payload stayed where it was")
        self.assertEqual(len(log), 1, log)
        self.assertEqual(log[0], (0, fetched - 1),
                         "the first request is the window, magic included: the format check costs "
                         "no extra round-trip")

    def test_a_prefix_bigger_than_one_window_grows_in_contiguous_ranges(self):
        """A 3 MB tokenizer string does not fit the first window. The reader grows, and the growth
        has to be contiguous: a gap inside a section the parser is reading is a wrong account, not
        a partial one."""
        fat = self.tmp / "fat.gguf"
        probe.build_gguf(str(fat), [("a.w", [8], 0, bytes(range(32)))],
                         [("general.architecture", "s", "llama"), ("filler", "s", "y" * 3_000_000)])
        data = bytes(fat.read_bytes())
        log = []
        d = self.fetch(data, log=log)
        self.assertGreater(d["data_start"], gg.REMOTE_WINDOW, "this fixture is what forces a growth")
        self.assertGreaterEqual(len(log), 2, log)
        log.sort()
        cursor = 0
        for start, end in log:
            self.assertEqual(start, cursor, f"ranges must butt up against each other: {log}")
            cursor = end + 1
        self.assertEqual(cursor, d["remote"]["fetched"], "the last byte fetched is the account's")
        self.assertLess(cursor, d["data_start"] + 4096, "and it stopped just past the tensor info")

    def test_a_file_inside_one_window_is_read_by_one_request(self):
        # The other half of the same fact: a window is a ceiling on cost, not a minimum spend.
        small = self.tmp / "small.gguf"
        probe.build_gguf(str(small), [("a.w", [8], 0, bytes(range(32)))],
                         [("general.architecture", "s", "llama")])
        data = bytes(small.read_bytes())
        log = []
        d = self.fetch(data, log=log)
        self.assertEqual(d["remote"]["fetched"], len(data), "one request, the whole small file")
        self.assertEqual(len(log), 1, log)
        self.assertEqual(d["n_tensors"], 1)
        local = gg.parse(str(small))
        self.assertEqual({k: (local[k], d[k]) for k in ACCOUNT_KEYS if local[k] != d[k]}, {})

    def test_the_report_says_how_much_came_off_the_server(self):
        data = bytes(self.path.read_bytes())
        d = self.fetch(data, published="ab" * 32)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            gg.report(d)
        out = buf.getvalue()
        self.assertIn("bytes read", out)
        self.assertIn(f"of {len(data):,}", out)
        self.assertIn("ab" * 32, out, "the hub's published digest is quoted, attributed to the hub")
        self.assertIn("NOT FETCHED", out, "the payload line says what was deliberately not read")

    # ---- the cap

    def test_the_cap_bounds_the_window_so_growth_cannot_overshoot_it(self):
        data = bytes(self.path.read_bytes())
        log = []
        cap = 3000
        with self.assertRaises(SystemExit) as got:
            self.fetch(data, log=log, cap=cap)
        msg = str(got.exception)
        self.assertIn("is the cap", msg)
        self.assertIn(f"{cap:,}", msg, msg)
        self.assertTrue(log, "it did try to read, then stopped")
        self.assertLessEqual(max(end for _s, end in log) + 1, cap,
                             "the window was clamped to the cap: a cap the growth overshoots is a "
                             "suggestion, not a limit")

    def test_the_cap_is_a_number_a_user_can_move(self):
        self.assertEqual(gg.remote_cap(1 << 20), 1 << 20)
        self.assertGreater(gg.remote_cap(None), 1 << 20, "the default is generous because a prefix "
                                                         "is a prefix, and a runaway is not")

    # ---- the three shapes of a broken file

    def test_a_header_cut_inside_itself_names_the_header_not_the_read(self):
        """The prefix declares 3 tensors and 4 KV entries but the bytes stop inside it: the answer
        says which section ran out, because that is what a partial download looks like."""
        data = bytes(self.path.read_bytes())
        full = gg.parse(str(self.path))
        # Half-way through the tensor-info records, so the read stops in the middle of a tensor
        # name rather than at a tidy section edge.
        cut = data[:full["ti_start"] + full["ti_bytes"] // 2]
        with self.assertRaises(SystemExit) as got:
            self.fetch(cut)
        msg = str(got.exception)
        self.assertIn("does not fit", msg, msg)
        self.assertIn("Truncated", msg, msg)
        self.assertIn("3 tensors", msg, "it quotes the header's own declaration")

    def test_a_header_whose_padding_lands_past_eof_says_the_file_promises_too_much(self):
        # Every field zero: the header parses, its tensors begin nowhere, and the alignment padding
        # puts data_start past the file's last byte. The tool refuses the account instead of
        # reporting a negative region.
        blob = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
        with self.assertRaises(SystemExit) as got:
            self.fetch(blob)
        self.assertIn("promises more than the bytes there", str(got.exception))

    def test_a_short_payload_warns_where_the_same_local_file_warns(self):
        """A GGUF declares no total length, so a short payload cannot be a hard error remotely: the
        region is by definition `size - data_start`. What the reader CAN do is check every flat
        tensor against the room the stated size leaves it — which is the same warning a truncated
        local file gets, so the remote read does not quietly report a healthy account."""
        data = bytes(self.path.read_bytes())
        local_cut = self.tmp / "cut.gguf"
        local_cut.write_bytes(data[:len(data) - 3_000_000])
        local_warns = [w for w in gg.parse(str(local_cut))["warnings"] if "file gives" in w]
        remote = self.fetch(data[:len(data) - 3_000_000])
        self.assertTrue(local_warns, "the fixture must be flat enough for a truncation to be visible")
        self.assertTrue(remote["warnings"], "a truncated download is not reported as a clean account")
        self.assertIn("file gives", remote["warnings"][0], remote["warnings"])
        self.assertIn("c.w", remote["warnings"][0], "it names the tensor the file ran out on")

    def test_bytes_too_small_to_be_a_weight_file_are_refused(self):
        for blob, want in ((b"GG", "too small to be a weight file"),
                           (b"GGUF" + b"\0" * 10, "too small to hold a GGUF header")):
            with self.assertRaises(SystemExit) as got:
                self.fetch(blob)
            self.assertIn(want, str(got.exception), str(got.exception))

    def test_a_short_range_answer_is_refused_rather_than_parsed(self):
        with self.assertRaises(SystemExit) as got:
            gg.checked_range(self.url, 100, 199, b"\0" * 99)
        self.assertIn("Refusing to parse a partial answer", str(got.exception))
        self.assertEqual(gg.checked_range(self.url, 100, 199, b"\0" * 100), b"\0" * 100)

    def test_a_strict_reader_raises_instead_of_handing_a_missing_tail_to_struct(self):
        r = gg.StrictReader(b"1234")
        self.assertEqual(r.read(2), b"12")
        with self.assertRaises(gg.WindowExhausted) as got:
            r.read(3)
        self.assertEqual(got.exception.args[0], 2, "the position it ran out at, for the message")


class TestPublishedDigest(unittest.TestCase):
    """The one digest a remote read may quote, and the shape that disqualifies an imposter."""

    def test_a_64_hex_etag_is_a_sha256_and_is_attributed_to_the_hub(self):
        sha = "6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04"
        got, how = gg.published_digest({"x-linked-etag": f'"{sha}"'})
        self.assertEqual(got, sha, "quotes are stripped: this is the digest a full download gives")
        self.assertIn("hub", how)

    def test_a_40_hex_git_blob_hash_is_not_a_file_digest(self):
        # Measured 2026-12-04: ggml-org/tiny-llamas' README carries x-linked-etag
        # 15459fe1754ebc2245b5e71bdaa3d38e7f599656 — a git blob sha1, which hashes the blob header
        # too. Reporting it as a sha256 would be the exact kind of wrong this tool exists to avoid.
        got, how = gg.published_digest({"x-linked-etag": '"15459fe1754ebc2245b5e71bdaa3d38e7f599656"'})
        self.assertIsNone(got)
        self.assertIn("not a 64-hex sha256", how)

    def test_no_etag_says_no_etag(self):
        got, how = gg.published_digest({"content-length": "10"})
        self.assertIsNone(got)
        self.assertIn("no x-linked-etag", how)

    def test_the_size_comes_from_x_linked_size_and_a_missing_one_is_fatal(self):
        self.assertEqual(gg.stated_size(EXAMPLE, {"x-linked-size": "19077344",
                                                  "content-length": "1054"}), 19_077_344)
        self.assertEqual(gg.stated_size(EXAMPLE, {"content-length": "44"}), 44)
        with self.assertRaises(SystemExit):
            gg.stated_size(EXAMPLE, {"content-type": "text/html"})


class TestRemoteSafetensors(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="st-remote-"))
        self.path = self.tmp / "model.safetensors"
        probe.build_st(str(self.path),
                       [("a.w", "F32", [2, 2], 0, 16), ("b.w", "BF16", [3, 4], 16, 40),
                        ("c.w", "I64", [5], 40, 80)], 80, {"format": "pt"})
        self.url = "https://example.invalid/model.safetensors"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_a_remote_shard_accounts_like_a_local_one(self):
        local = gg.parse(str(self.path))
        remote = gg.parse_remote(self.url, *server(bytes(self.path.read_bytes())))
        diff = {k: (local.get(k), remote.get(k)) for k in ST_KEYS if local[k] != remote[k]}
        self.assertEqual(diff, {}, f"remote and local safetensors accounts disagree: {diff}")
        self.assertEqual(remote["remote"]["fetched"], min(local["size"], gg.REMOTE_WINDOW),
                         "this shard is smaller than one window, so one window is what it paid for")

    def test_a_big_shard_costs_its_header_and_not_its_payload(self):
        # The reason the mode exists, on the safetensors side: a 6 GB shard is a 200-byte JSON
        # question. The window here is capped by the file's size, not by the header, so the honest
        # claim is "one window, and the payload stayed home".
        fat = self.tmp / "big.safetensors"
        probe.build_st(str(fat), [("a.w", "F32", [1024, 1024], 0, 4 << 20)], 4 << 20, {"format": "pt"})
        local = gg.parse(str(fat))
        remote = gg.parse_remote(self.url, *server(bytes(fat.read_bytes())))
        self.assertGreater(local["size"], 4 << 20)
        self.assertEqual(remote["remote"]["fetched"], gg.REMOTE_WINDOW,
                         "one window, capped by REMOTE_WINDOW because the file is bigger than it")
        self.assertLess(remote["remote"]["fetched"], local["size"],
                        "a safetensors layout question is answered by 8 bytes of length plus JSON")
        self.assertEqual(remote["data_region"], local["data_region"],
                         "and the account still closes against the hub's byte count")

    def test_its_header_is_read_by_one_request_when_the_window_covers_it(self):
        log = []
        gg.parse_remote(self.url, *server(bytes(self.path.read_bytes()), log=log))
        self.assertEqual(len(log), 1, log)

    def test_a_header_bigger_than_the_window_is_fetched_whole_not_truncated(self):
        # A shard can ship a 2 MB __metadata__ blob. The reader must fetch all of it rather than
        # json.loads a slice and call it a broken file.
        fat = self.tmp / "fat.safetensors"
        probe.build_st(str(fat), [("a.w", "F32", [2], 0, 4)], 4, {"blob": "z" * 2_000_000})
        data = bytes(fat.read_bytes())
        local = gg.parse(str(fat))
        log = []
        remote = gg.parse_remote(self.url, *server(data, log=log))
        self.assertGreater(local["header_len"], gg.REMOTE_WINDOW, "this fixture forces a second fetch")
        self.assertEqual(len(log), 2, log)
        self.assertEqual(remote["header_len"], local["header_len"])
        self.assertEqual(remote["n_tensors"], 1)

    def test_a_truncated_shard_still_warns_about_tensors_past_the_end(self):
        local = gg.parse(str(self.path))
        cut = bytes(self.path.read_bytes())[:local["header_len"] + 8 + 40]
        d = gg.parse_remote(self.url, *server(cut))
        self.assertTrue(d["warnings"], "a header fetched from a server is just as capable of "
                                       "promising tensors past the end of the file")

    def test_bytes_that_are_not_a_weight_file_are_refused_as_themselves(self):
        for blob, want in ((b"# a text file, definitely not weights\n" * 10, "Not a safetensors"),
                           (b"\x08\x00\x00\x00\x00\x00\x00\x00" + b"not json at all", "not JSON")):
            with self.assertRaises(SystemExit) as got:
                gg.parse_remote(self.url, *server(blob))
            self.assertIn(want, str(got.exception), str(got.exception))


class TestCommandLine(unittest.TestCase):
    """The URL surface as a user hits it, through the real executable. Nothing here dials out: each
    case is decided before a request is made, or the refusal itself is the point."""

    def run_cli(self, *args):
        return subprocess.run([str(BIN), *args], capture_output=True, text=True, timeout=60)

    def test_same_tensors_refuses_a_url_because_it_streams_payloads(self):
        r = self.run_cli("--same-tensors", "/nonexistent-a.gguf", "https://example.invalid/b.gguf")
        out = r.stdout + r.stderr
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("no local payload to stream", out, out[:300])
        self.assertIn("--compare", out, "and it says which command does answer the question remotely")

    def test_usage_and_help_both_name_a_url_wherever_a_file_fits(self):
        # Two different strings, both user-visible: the one-line usage an argument error prints, and
        # the docstring --help prints. A reader of either has to learn the URL surface.
        err = self.run_cli()
        self.assertIn("FILE|DIR|URL", err.stdout + err.stderr)
        self.assertIn("--sha", err.stdout + err.stderr)
        help_ = self.run_cli("--help")
        self.assertEqual(help_.returncode, 0)
        self.assertIn("FILE|DIR|URL", help_.stdout, help_.stdout[:300])
        self.assertIn("a URL wherever a FILE fits", help_.stdout)

    def test_the_sha_usage_says_a_url_answers_a_different_question(self):
        # --sha hashes the payload region. A remote read never fetched the payload, so the usage
        # line has to warn about that before a script compares two incomparable digests.
        out = self.run_cli("--help").stdout + self.run_cli().stdout
        self.assertIn("WHOLE-FILE", out)

    def test_is_url_only_accepts_http_and_https(self):
        self.assertTrue(gg.is_url("http://x/y"))
        self.assertTrue(gg.is_url("https://huggingface.co/a/resolve/main/f.gguf"))
        for nope in ("/srv/models/f.gguf", "./f.gguf", "ftp://x/y", "gs://bucket/f.gguf",
                     "httpsx://huggingface.co/f.gguf"):
            self.assertFalse(gg.is_url(nope), nope)

    def test_a_url_and_a_local_file_are_told_apart_in_a_shard_row(self):
        self.assertEqual(gg.display_name("https://huggingface.co/x/resolve/main/model.safetensors"),
                         "model.safetensors")
        self.assertEqual(gg.display_name("/srv/ckpt/model-00001.safetensors"), "model-00001.safetensors")


if __name__ == "__main__":
    unittest.main()
