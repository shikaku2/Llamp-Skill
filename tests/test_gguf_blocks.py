#!/usr/bin/env python3
"""The block-geometry half of gguf-sections, asserted.

`--block-sizes` gets its numbers from three places and the tests keep each in its own lane:

  * the C reader — ggml.c's `type_traits[]` table and ggml-common.h's `static_assert`s, parsed
    from a FIXTURE pair pinned with GGUF_SECTIONS_GGML_SRC, so the assertions are about this
    repo's parser and not about whatever llama.cpp a box happens to have;
  * the measurement — what a GGUF's own tensor spans can prove (packed in (span - alignment,
    span], divided by elements), which needs no source at all;
  * the honesty rules — a dtype with no readable geometry prints candidates and says the block
    count is unobservable, and a tensor the geometry cannot explain is named rather than
    smoothed over.

Every fixture is written into a temp dir; nothing here dials out, and no assertion depends on a
llama.cpp checkout existing.
"""
import importlib.util
import io
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from fractions import Fraction
from importlib.machinery import SourceFileLoader
from pathlib import Path

LANE = Path(__file__).resolve().parent.parent
BIN = LANE / "bin" / "gguf-sections"

# A ggml-common.h small enough to read in a test and shaped like the real one: a #define whose
# body names another #define (the real file really writes IQ3S_N_SCALE = QK_K/64), and asserts
# in the real file's exact wording.
FAKE_COMMON_H = """
#define QK4_0 32
#define QK8_0 32
#define QK_K 256
#define QK_Q2_0 128
#define IQ3S_N_SCALE QK_K/64
typedef uint16_t ggml_half;
typedef uint32_t ggml_half2;
typedef struct { ggml_half d; uint8_t qs[QK4_0 / 2]; } block_q4_0;
static_assert(sizeof(block_q4_0) == sizeof(ggml_half) + QK4_0/2, "wrong q4_0 block size/padding");
typedef struct { ggml_half d; uint8_t qs[QK8_0]; } block_q8_0;
static_assert(sizeof(block_q8_0) == sizeof(ggml_half) + QK8_0, "wrong q8_0 block size/padding");
typedef struct { ggml_half d; uint8_t qs[13*(QK_K/32)]; uint8_t scales[IQ3S_N_SCALE]; } block_iq3_s;
static_assert(sizeof(block_iq3_s) == sizeof(ggml_half) + 13*(QK_K/32) + IQ3S_N_SCALE,
              "wrong iq3_s block size/padding");
typedef struct { uint8_t q[QK_K/4]; } block_never_asserted;
"""

# ggml.c's table, in the real file's shape: .blck_size names a #define, .type_size names a struct.
FAKE_C = """
static const struct ggml_type_traits type_traits[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {
        .type_size                = sizeof(float),
        .blck_size                = 1,
        .is_quantized             = false,
    },
    [GGML_TYPE_Q4_0] = {
        .type_size                = sizeof(block_q4_0),
        .blck_size                = QK4_0,
        .is_quantized             = true,
    },
    [GGML_TYPE_Q8_0] = {
        .type_size                = sizeof(block_q8_0),
        .blck_size                = QK8_0,
        .is_quantized             = true,
    },
    [GGML_TYPE_IQ3_S] = {
        .type_size                = sizeof(block_iq3_s),
        .blck_size                = QK_K,
        .is_quantized             = true,
    },
    [GGML_TYPE_Q2_0] = {
        .type_size                = sizeof(block_never_asserted),
        .blck_size                = QK_Q2_0,
        .is_quantized             = true,
    },
    [GGML_TYPE_COUNT] = {
        .type_size                = 0,
        .blck_size                = 0,
    },
};
"""


def load_bin(geom_src=None, home=None):
    """Import the bin as a module with the geometry source pinned, so the parser is what gets
    asserted rather than whichever llama.cpp happens to be installed."""
    saved = {}
    for key, val in (("GGUF_SECTIONS_GGML_SRC", geom_src), ("LLAMA_CPP_DIR", geom_src),
                     ("HOME", home)):
        saved[key] = os.environ.get(key)
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val
    try:
        loader = SourceFileLoader("gguf_blocks_bin", str(BIN))
        spec = importlib.util.spec_from_loader("gguf_blocks_bin", loader=loader)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for key, val in saved.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
    return mod


def build_gguf(path: Path, plan, align=32, kv=()):
    """GGUF v3 from [(name, dims, dtype_int, payload_bytes)]; offsets laid out the way a writer
    lays them out: each tensor starts on an `align` boundary, relative to the data region.

    A tensor whose payload is not a multiple of `align` therefore pushes its successor forward,
    and that gap lands in the FIRST tensor's span — which is exactly the padding the mode
    measures, so a fixture here can produce padding on purpose. `kv` adds header metadata, which
    moves `data_start`: two files written with different metadata hold the same tensor at
    different ABSOLUTE bytes, which is the whole reason --same-tensors prints absolutes.

    Returns (data_start, offsets), offsets relative to the data region.
    """
    def s(x):
        return struct.pack("<Q", len(x)) + x.encode()

    infos, blobs, offsets, off = b"", [], [], 0
    for i, (name, dims, dt, blob) in enumerate(plan):
        offsets.append(off)
        infos += s(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", dt) + struct.pack("<Q", off)
        # the pad a real writer puts AFTER an unaligned tensor (never after the last one: there
        # is nothing to align), so the gap belongs to this tensor's span
        gap = 0 if i == len(plan) - 1 else (-len(blob)) % align
        blobs.append(blob + b"\0" * gap)
        off += len(blob) + gap
    kvs = b""
    for key, val in kv:
        kvs += s(key) + struct.pack("<I", 8) + s(val)
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(plan)) + struct.pack("<Q", len(kv))
    pad = (-len(head) - len(kvs) - len(infos)) % align
    data_start = len(head) + len(kvs) + len(infos) + pad
    path.write_bytes(head + kvs + infos + b"\0" * pad + b"".join(blobs))
    return data_start, offsets


def packed(ne, elems, block):
    return -(-ne // elems) * block


class ReadsTheSource(unittest.TestCase):
    """The C reader, against a fixture pair this test wrote."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gguf-blocks-"))
        src = self.tmp / "ggml" / "src"
        src.mkdir(parents=True)
        (src / "ggml.c").write_text(FAKE_C)
        (src / "ggml-common.h").write_text(FAKE_COMMON_H)
        self.src = src
        self.mod = load_bin(geom_src=str(src))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_the_pair_is_found_and_named(self):
        self.assertEqual(self.mod.BLOCK_SOURCE, str(self.src))
        # GGUF_SECTIONS_GGML_SRC naming the directory itself goes through os.path.join(p, ""),
        # which leaves a trailing slash: the provenance line should print the path, not `src/`
        self.assertFalse(self.mod.BLOCK_SOURCE.endswith(os.sep))

    def test_defines_resolve_through_each_other(self):
        defs = self.mod.parse_c_defines(FAKE_COMMON_H)
        vals = self.mod.resolve_c_defines(defs)
        self.assertEqual(vals["QK_K"], 256)
        # IQ3S_N_SCALE = QK_K/64: only resolvable after QK_K is, which is what the loop is for
        self.assertEqual(vals["IQ3S_N_SCALE"], 4)

    def test_c_eval_keeps_c_integer_division(self):
        self.assertEqual(self.mod.c_eval("QK_K/16", {"QK_K": 256}), 16)
        self.assertEqual(self.mod.c_eval("QK_K/15", {"QK_K": 256}), 17)      # floor, not round
        self.assertEqual(self.mod.c_eval("sizeof(ggml_half) + QK4_0/2", {"QK4_0": 32}), 18)

    def test_c_eval_refuses_to_guess_an_unknown(self):
        # 0 would be a number a report could print; None is what makes it print as unresolvable
        self.assertIsNone(self.mod.c_eval("sizeof(block_missing)", {}))
        self.assertIsNone(self.mod.c_eval("NO_SUCH_DEFINE/2", {"QK_K": 256}))

    def test_asserts_give_block_bytes(self):
        vals = self.mod.resolve_c_defines(self.mod.parse_c_defines(FAKE_COMMON_H))
        asserts = self.mod.parse_block_asserts(FAKE_COMMON_H, vals)
        self.assertEqual(asserts["block_q4_0"], 18)
        self.assertEqual(asserts["block_q8_0"], 34)
        self.assertEqual(asserts["block_iq3_s"], 2 + 13 * 8 + 4)
        self.assertNotIn("block_never_asserted", asserts)   # no assert, so no number

    def test_traits_join_the_two_tables(self):
        vals = self.mod.resolve_c_defines(self.mod.parse_c_defines(FAKE_COMMON_H))
        traits = self.mod.parse_type_traits(FAKE_C, vals,
                                            self.mod.parse_block_asserts(FAKE_COMMON_H, vals))
        self.assertEqual(traits["F32"], (1, 4))
        self.assertEqual(traits["Q4_0"], (32, 18))
        self.assertEqual(traits["Q8_0"], (32, 34))
        self.assertEqual(traits["IQ3_S"], (256, 110))
        self.assertNotIn("COUNT", traits)                   # the sentinel is not a dtype
        # Q2_0 is in the table but its struct has no assert: elements yes, bytes no — and the
        # pair the mode publishes requires BOTH, so it is absent rather than half-resolved.
        self.assertEqual(traits["Q2_0"], (128, None))
        self.assertNotIn("Q2_0", self.mod.BLOCK_GEOMETRY)

    def test_an_absent_source_degrades_instead_of_failing(self):
        empty = self.tmp / "empty"
        empty.mkdir()
        nowhere = self.tmp / "no-home"
        nowhere.mkdir()
        # $HOME has to move too: the fallback search walks it for llama.cpp checkouts, so an
        # empty GGUF_SECTIONS_GGML_SRC on a box that HAS llama.cpp still finds one (which is the
        # right behaviour, and the reason this test needs both knobs at once).
        mod = load_bin(geom_src=str(empty), home=str(nowhere))
        # Nothing measured: no ggml.c/ggml-common.h pair, no BLOCK_SOURCE, and nothing invented —
        # except the Agention trellis fallback, which is a spec table rather than a measurement
        # (its numbers appear in no mainline source), so it survives by design. Assert exactly
        # that set: a llama.cpp checkout found through any other knob would show up as extra
        # measured entries (Q4_0, IQ3_S …) and fail here, as it did on a box with a
        # llama-cpp-turboquant tree when this test still expected {}.
        trellis = {nm: (elems, nbytes) for _num, (nm, elems, nbytes) in
                   mod.AGENTION_TRELLIS_TYPES.items()}
        self.assertEqual(mod.BLOCK_GEOMETRY, trellis)
        self.assertIsNone(mod.BLOCK_SOURCE)

    def test_an_explicit_override_beats_whatever_the_box_has(self):
        # GGUF_SECTIONS_GGML_SRC names this fixture; a real llama.cpp on the box must not win
        self.assertIn("Q4_0", self.mod.BLOCK_GEOMETRY)
        self.assertEqual(self.mod.BLOCK_GEOMETRY["Q4_0"], (32, 18))


class MeasuresTheFile(unittest.TestCase):
    """span_bounds / fit_geometry / check_geometry, and the mode built on them."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gguf-blocks-"))
        src = self.tmp / "ggml" / "src"
        src.mkdir(parents=True)
        (src / "ggml.c").write_text(FAKE_C)
        (src / "ggml-common.h").write_text(FAKE_COMMON_H)
        self.mod = load_bin(geom_src=str(src))

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def parse(self, plan, name="f.gguf"):
        path = self.tmp / name
        build_gguf(path, plan)
        return self.mod.parse(str(path))

    def test_span_bounds_bound_bytes_per_element(self):
        # one tensor: 128 elements given 72 B, alignment 32  ->  packed in (40, 72]
        lo, hi = self.mod.span_bounds([(128, 72)], 32)
        self.assertEqual(hi, Fraction(72, 128))
        self.assertEqual(lo, Fraction(41, 128))
        # a second tensor narrows the LOWER bound: its span is nearly all packed bytes
        lo2, hi2 = self.mod.span_bounds([(128, 72), (256, 144)], 32)
        self.assertEqual(hi2, Fraction(9, 16))
        self.assertGreater(lo2, lo)

    def test_fit_geometry_finds_the_block_size_and_rejects_the_impossible(self):
        # 128 elements in 72 B, alignment 32: 4 blocks of 32 have to land in (40, 72], so each is
        # 11…18 B. The UPPER end is the geometry that fits exactly; the lower end is what the
        # 32-byte alignment window leaves room for, and it is why the mode reports a range.
        self.assertEqual(self.mod.fit_geometry([(128, 72)], 32, 32), (11, 18))
        self.assertEqual(self.mod.fit_geometry([(128, 100)], 32, 32), (18, 25))
        # 64 elements per block is a DIFFERENT geometry the same file allows: 2 blocks in
        # (40, 72] is 21…36 B each. This is why elements per block cannot be read off bytes.
        self.assertEqual(self.mod.fit_geometry([(128, 72)], 32, 64), (21, 36))
        # 1 element per block needs 128 blocks, and 128 blocks of at least 1 byte cannot fit in
        # 72 B at all: no block size at that element count explains the span
        self.assertIsNone(self.mod.fit_geometry([(128, 72)], 32, 1))

    def test_check_geometry_counts_padding_per_tensor(self):
        fits, bad, pred, pad, worst, example = self.mod.check_geometry([(128, 72)], 32, 32, 18)
        self.assertEqual((fits, bad, pred, pad, worst, example), (1, 0, 72, 0, 0, None))
        fits, bad, pred, pad, worst, example = self.mod.check_geometry([(128, 90)], 32, 32, 18)
        self.assertEqual((fits, bad, pred, pad, worst), (1, 0, 72, 18, 18))
        fits, bad, pred, pad, worst, example = self.mod.check_geometry([(128, 71)], 32, 32, 18)
        self.assertEqual((fits, bad), (0, 1))
        self.assertEqual(example, (128, 71, 72))

    def test_account_closes_on_a_geometry_exact_file(self):
        d = self.parse([("a.w", [16, 8], 2, bytes(packed(128, 32, 18))),      # Q4_0
                        ("b.w", [8, 8], 8, bytes(packed(64, 32, 34))),        # Q8_0
                        ("c.w", [8], 0, bytes(32))])                          # F32
        facts = self.mod.block_geometry(d)
        self.assertEqual(facts["dtypes"]["Q4_0"]["elems_per_block"], 32)
        self.assertEqual(facts["dtypes"]["Q4_0"]["block_bytes"], 18)
        self.assertEqual(facts["dtypes"]["Q4_0"]["tensors_matching"], 1)
        self.assertEqual(facts["dtypes"]["Q4_0"]["tensors_mismatching"], 0)
        self.assertEqual(facts["dtypes"]["Q8_0"]["block_bytes"], 34)
        self.assertEqual(facts["dtypes"]["F32"]["flat"], True)
        want = packed(128, 32, 18) + packed(64, 32, 34) + 32
        self.assertEqual(facts["totals"]["predicted_packed_blocks"], want)
        self.assertEqual(facts["totals"]["sized_payload_room"], d["data_region"])
        self.assertTrue(facts["totals"]["account_closes"])

    def test_a_tensor_the_geometry_cannot_explain_is_named(self):
        # 4 bytes short of what 18 B per 32 elements needs: the region is not a rounding error
        d = self.parse([("a.w", [16, 8], 2, bytes(packed(128, 32, 18) - 4))])
        facts = self.mod.block_geometry(d)
        self.assertEqual(facts["dtypes"]["Q4_0"]["tensors_mismatching"], 1)
        self.assertEqual(facts["dtypes"]["Q4_0"]["mismatch_example"]["geometry_wants"], 72)
        self.assertFalse(facts["totals"]["account_closes"])
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.mod.block_sizes(d, [])
        out = buf.getvalue()
        self.assertIn("do not fit 32 elems / 18 B", out)
        self.assertIn("does NOT close", out)
        self.assertIn("the file and the source do not agree", out)

    def test_padding_is_measured_not_assumed(self):
        # 72 B of Q4_0, alignment 32: the next tensor starts 32 B later, so 24 B of gap belongs
        # to this tensor's span. The mode has to report that gap as padding, not fold it away.
        d = self.parse([("a.w", [16, 8], 2, bytes(packed(128, 32, 18))),
                        ("c.w", [8], 0, bytes(32))])
        facts = self.mod.block_geometry(d)
        self.assertEqual(facts["dtypes"]["Q4_0"]["payload_room"], 96)
        self.assertEqual(facts["dtypes"]["Q4_0"]["padding"], 24)
        self.assertEqual(facts["dtypes"]["Q4_0"]["largest_padding"], 24)
        self.assertTrue(facts["totals"]["account_closes"])

    def test_without_a_source_it_reports_candidates_and_invents_nothing(self):
        d = self.parse([("a.w", [16, 8], 2, bytes(packed(128, 32, 18)))])
        self.mod.BLOCK_GEOMETRY, self.mod.BLOCK_SOURCE = {}, None      # simulate no llama.cpp
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.mod.block_sizes(d, [])
        out = buf.getvalue()
        self.assertIn("NOT RESOLVED here", out)
        self.assertIn("no llama.cpp source on this box", out)
        self.assertIn("which the geometries", out)
        self.assertIn("18 B per 32 elements from 36 B per 64", out)
        self.assertNotIn("32 elems/18 B,", out)      # 32/18 is only true with a source read
        facts = self.mod.block_geometry(d)
        self.assertIsNone(facts["dtypes"]["Q4_0"]["elems_per_block"])
        self.assertTrue(facts["dtypes"]["Q4_0"]["candidate_geometries"])
        self.assertEqual(facts["totals"]["unresolved_dtypes"], ["Q4_0"])

    def test_cli_mode_and_json(self):
        path = self.tmp / "cli.gguf"
        build_gguf(path, [("a.w", [16, 8], 2, bytes(packed(128, 32, 18)))])
        env = dict(os.environ)
        env["GGUF_SECTIONS_GGML_SRC"] = str(self.tmp / "ggml" / "src")
        r = subprocess.run([sys.executable, str(BIN), "--block-sizes", str(path)],
                           capture_output=True, text=True, timeout=240, env=env)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("elems/block", r.stdout)
        self.assertIn("32", r.stdout)
        self.assertIn("the account closes", r.stdout)
        r = subprocess.run([sys.executable, str(BIN), "--json", str(path)],
                           capture_output=True, text=True, timeout=240, env=env)
        import json
        data = json.loads(r.stdout)
        self.assertIn("block_geometry", data)
        self.assertEqual(data["block_geometry"]["dtypes"]["Q4_0"]["block_bytes"], 18)


class SameTensorsAddresses(unittest.TestCase):
    """--same-tensors names the absolute byte a patch would have to write at, in each file."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gguf-blocks-"))
        src = self.tmp / "ggml" / "src"
        src.mkdir(parents=True)
        (src / "ggml.c").write_text(FAKE_C)
        (src / "ggml-common.h").write_text(FAKE_COMMON_H)
        self.mod = load_bin(geom_src=str(src))
        self.env = dict(os.environ)
        self.env["GGUF_SECTIONS_GGML_SRC"] = str(src)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_first_difference_is_reported_as_a_seekable_byte(self):
        blob = bytes(range(70))
        a = self.tmp / "a.gguf"
        b = self.tmp / "b.gguf"
        build_gguf(a, [("x.w", [4, 16], 2, blob)])
        bad = bytearray(blob)
        bad[9] ^= 0xFF
        # B carries extra metadata, so its payload starts at a DIFFERENT absolute byte: an offset
        # relative to each file's own data region would be the same number in both lines and
        # seek to the wrong place in one of them.
        build_gguf(b, [("x.w", [4, 16], 2, bytes(bad))],
                   kv=[("tokenizer.ggml.model", "gpt2")])
        da, db = self.mod.parse(str(a)), self.mod.parse(str(b))
        start_a = da["data_start"] + da["tensor_info"]["x.w"]["offset"]
        start_b = db["data_start"] + db["tensor_info"]["x.w"]["offset"]
        want_a, want_b = start_a + 9, start_b + 9
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.mod.shared_tensors(str(a), str(b), [])
        out = buf.getvalue()
        self.assertIn("first difference at tensor byte 9", out)
        self.assertIn(f"@A {want_a:,}", out)
        self.assertIn(f"@B {want_b:,}", out)
        self.assertIn(f"A byte 0x{blob[9]:02x} vs B byte 0x{bad[9]:02x}", out)
        self.assertNotEqual(want_a, want_b)      # absolute, not each file's own offset
        # the absolute byte the diff names is in the same coordinate system --tensors prints as
        # @file: a seek to @A + 9 is what a patch would have to write at
        r = subprocess.run([sys.executable, str(BIN), "--tensors", str(a)],
                           capture_output=True, text=True, timeout=240, env=self.env)
        self.assertIn(f"{start_a:,}", r.stdout)
        self.assertTrue(want_a > start_a)
        self.assertEqual(da["tensor_info"]["x.w"]["n_elems"], 64)

    def test_identical_files_are_reported_as_identical(self):
        blob = bytes(range(70))
        a, b = self.tmp / "ia.gguf", self.tmp / "ib.gguf"
        build_gguf(a, [("x.w", [4, 16], 2, blob)])
        build_gguf(b, [("x.w", [4, 16], 2, blob)])
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.mod.shared_tensors(str(a), str(b), [])
        out = buf.getvalue()
        self.assertIn("identical 1", out)
        self.assertNotIn("first difference", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
