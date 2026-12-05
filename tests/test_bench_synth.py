"""Unit tests for bench/battery.py's fixture writer — no OpenCode, no model, no socket.

The battery's ground truth comes from this writer, so a writer that mis-computed a region, or wrote
payloads that only LOOKED deterministic, would produce a battery whose "correct answers" are wrong and
whose grading quietly rewards the wrong treatment. These tests check the writer against arithmetic and
against the bytes it produced, not against itself:

  - regions close on the file's real size, and every tensor lands where the account says it lands;
  - packed sizes follow llama.cpp's block math (Q4_0: 32 elements in 18 bytes, Q8_0: in 34);
  - the tensors the follow-up facts call byte-identical ARE byte-identical when read back, and the ones
    it calls different really differ in packed size — the claim is verified, not inferred from equality
    of sizes;
  - two builds in two PROCESSES with different hash seeds produce byte-identical files. This is the
    bug the writer had: a per-tensor seed of `hash(name)` is randomized per process, so the F32 tensors
    in the two files stopped matching and "identical" became meaningless. A deterministic byte source
    keyed on `sum(name.encode())` is what the determinism test pins;
  - the planted one-byte difference lands inside the tensor it names, and it is the only byte that
    differs.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
sys.path.insert(0, str(LANE / "bench"))
import battery  # noqa: E402
import grade  # noqa: E402

SPEC = {"synth": {"architecture": "test"}}


def build(dir_: Path) -> dict:
    return battery.synth(dir_, SPEC)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_in_subprocess(seed: str) -> dict:
    """Build the fixtures in a fresh interpreter with a chosen PYTHONHASHSEED."""
    tmp = Path(tempfile.mkdtemp())
    code = (
        "import sys, json; sys.path.insert(0, sys.argv[1]); import battery; "
        "b = battery.synth(__import__('pathlib').Path(sys.argv[2]), "
        "{'synth': {'architecture': 'test'}}); "
        "print(json.dumps({'a': b['a'], 'c': b['c']}))"
    )
    proc = subprocess.run([sys.executable, "-c", code, str(LANE / "bench"), str(tmp)],
                          capture_output=True, text=True,
                          env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": seed})
    if proc.returncode != 0:
        raise AssertionError(f"subprocess build failed ({seed}): {proc.stderr[:400]}")
    import json

    out = json.loads(proc.stdout)
    out["_dir"] = tmp
    return out


class WriterAccounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.built = build(cls.tmp)

    def test_regions_close_on_the_real_file_size(self):
        for tag in ("a", "c"):
            acct = self.built[tag]
            regions = acct["header_b"] + acct["kv_b"] + acct["tensor_info_b"] + acct["pad_b"] + acct["data_b"]
            real = (self.tmp / self.built["names"][tag]).stat().st_size
            self.assertEqual(regions, real, f"{tag}: regions {regions} != file {real}")
            self.assertEqual(acct["size"], real, f"{tag}: writer claims {acct['size']}, file is {real}")
            self.assertEqual(acct["unaccounted"], 0, f"{tag}: {acct['unaccounted']} B unaccounted")

    def test_tensors_are_contiguous_and_end_at_eof(self):
        for tag in ("a", "c"):
            acct = self.built[tag]
            cursor = acct["data_start"]
            for t in acct["table"]:
                self.assertEqual(t["abs"], cursor, f"{tag}: {t['name']} lands at {t['abs']}, expected {cursor}")
                cursor += t["size"]
            self.assertEqual(cursor, acct["size"], f"{tag}: tensors end at {cursor}, file ends at {acct['size']}")

    def test_packed_sizes_follow_block_math(self):
        for t in self.built["a"]["table"]:
            elems = 1
            for d in t["dims"]:
                elems *= d
            if t["dtype"] == "F32":
                want = elems * 4
            elif t["dtype"] == "Q4_0":
                want = -(-elems // 32) * 18          # 32 elements per 18-byte block
            elif t["dtype"] == "Q8_0":
                want = -(-elems // 32) * 34
            else:
                self.fail(f"unexpected dtype {t['dtype']}")
            self.assertEqual(t["size"], want, f"{t['name']} ({t['dtype']}) packed size")

    def test_alignment_pad_is_declared_and_minimal(self):
        for tag in ("a", "c"):
            acct = self.built[tag]
            self.assertLess(acct["pad_b"], acct["alignment"])
            self.assertEqual((acct["data_start"]) % acct["alignment"], 0,
                             f"{tag}: data_start {acct['data_start']} is not aligned to {acct['alignment']}")


class GroundTruthIsVerified(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.built = build(cls.tmp)
        cls.a = (cls.tmp / cls.built["names"]["a"]).read_bytes()
        cls.c = (cls.tmp / cls.built["names"]["c"]).read_bytes()
        cls.b = (cls.tmp / cls.built["names"]["b"]).read_bytes()
        # how many shared tensors are byte-identical, MEASURED by reading the two files rather than
        # taken from the writer's claim: the facts grade against a model answer, so they rest on these
        ta, tb, tc = cls.built["a"]["table"], cls.built["b"]["table"], cls.built["c"]["table"]
        cls.pair_identical = sum(1 for x, y in zip(ta, tb)
                                 if cls.a[x["abs"]:x["abs"] + x["size"]] == cls.b[y["abs"]:y["abs"] + y["size"]])
        cls.ac_pair_identical = sum(1 for x, y in zip(ta, tc)
                                    if x["size"] == y["size"]
                                    and cls.a[x["abs"]:x["abs"] + x["size"]] == cls.c[y["abs"]:y["abs"] + y["size"]])

    def test_exactly_one_tensor_differs_between_the_mutated_pair(self):
        self.assertEqual(self.pair_identical, self.built["a"]["tensors"] - 1,
                         "the mutated pair has a different number of identical tensors than the facts claim")
        moved = [x["name"] for x, y in zip(self.built["a"]["table"], self.built["b"]["table"])
                 if self.a[x["abs"]:x["abs"] + x["size"]] != self.b[y["abs"]:y["abs"] + y["size"]]]
        self.assertEqual(moved, [self.built["mutation"]["tensor"]],
                         "the planted byte did not land inside exactly one tensor")

    def test_identical_tensors_are_byte_identical_when_read_back(self):
        ta = {t["name"]: t for t in self.built["a"]["table"]}
        tc = {t["name"]: t for t in self.built["c"]["table"]}
        checked = 0
        for name in sorted(set(ta) & set(tc)):
            x, y = ta[name], tc[name]
            same = self.a[x["abs"]:x["abs"] + x["size"]] == self.c[y["abs"]:y["abs"] + y["size"]]
            if x["size"] == y["size"]:
                # The follow-up facts call every equal-room pair byte-identical; prove it, because
                # equal room is what the writer CLAIMS, and a claim is not the bytes.
                self.assertTrue(same, f"{name}: same size but different bytes, so facts.identical is wrong")
                checked += 1
            else:
                self.assertFalse(same, f"{name}: different size yet byte-identical?")
        self.assertEqual(checked, self.built["follow"]["identical"],
                         "facts count of identical tensors does not match the bytes read back")

    def test_a_same_dtype_pair_actually_differs(self):
        ta = {t["name"]: t for t in self.built["a"]["table"]}
        tc = {t["name"]: t for t in self.built["c"]["table"]}
        quant = next(n for n in ta if ta[n]["dtype"] != "F32")
        self.assertNotEqual(ta[quant]["dtype"], tc[quant]["dtype"], "q4/q8 pair should quantize differently")
        self.assertNotEqual(self.a[ta[quant]["abs"]:ta[quant]["abs"] + ta[quant]["size"]],
                            self.c[tc[quant]["abs"]:tc[quant]["abs"] + tc[quant]["size"]],
                            f"{quant}: a Q4_0 and a Q8_0 tensor read back identical")

    def test_the_mutation_is_one_byte_inside_the_tensor_it_names(self):
        mut = self.built["mutation"]
        t = next(x for x in self.built["a"]["table"] if x["name"] == mut["tensor"])
        self.assertGreaterEqual(mut["absolute_offset"], t["abs"])
        self.assertLess(mut["absolute_offset"], t["abs"] + t["size"], "the diff is outside the named tensor")
        self.assertNotEqual(mut["byte_before"], mut["byte_after"])
        self.assertEqual(mut["tensor_relative"], mut["absolute_offset"] - t["abs"])
        differing = [i for i, (x, y) in enumerate(zip(self.a, self.b)) if x != y]
        self.assertEqual(differing, [mut["absolute_offset"]],
                         f"{len(differing)} bytes differ between the pair: {differing[:5]}")

    def test_facts_are_gradable_and_numeric(self):
        facts = battery.facts_from_synth(self.built)
        for section in ("primary", "followup"):
            self.assertIn(section, facts)
            for label, needles in facts[section]:
                self.assertIsInstance(label, str)
                self.assertTrue(needles, f"facts[{section}] {label!r} has no needles")
                for needle in needles:
                    self.assertIsInstance(needle, str)
                    self.assertTrue(needle, f"{label!r}: empty needle")
                    self.assertEqual(needle.lower(), needle, f"{label!r}: needle {needle!r} is not lower-case")
                    self.assertFalse(re.search(r"[\s,.]", needle),
                                     f"{label!r}: needle {needle!r} carries a separator the grader strips")
        for check in facts["line_checks"]:
            self.assertGreaterEqual(len(check), 3,
                                    "line_checks are [label, anchor, must-appear, wrong-labels…]; the wrong-labels list is optional")
            self.assertTrue(check[2], f"line_check {check[0]!r} has no must-appear label")
        # every primary needle must be a number the writer actually reported, so grading cannot ask
        # for a figure no correct answer could contain
        acct = self.built["a"]
        pool = {str(v) for v in (acct["size"], acct["kv_b"], acct["tensor_info_b"], acct["pad_b"],
                                 acct["data_start"], acct["data_b"], acct["tensors"])}
        pool |= {str(t["abs"]) for t in acct["table"]} | {str(t["size"]) for t in acct["table"]}
        pool |= {str(v) for v in self.built["b"].values() if isinstance(v, int)}
        pool |= {str(v) for v in self.built["c"].values() if isinstance(v, int)}
        pool |= {str(v) for v in self.built["follow"].values()}
        pool |= {str(self.built["mutation"]["absolute_offset"])}
        # the pair counts come from reading the files above, not from the writer's arithmetic
        pool |= {str(self.pair_identical), str(self.ac_pair_identical)}
        self.assertEqual(self.ac_pair_identical, self.built["follow"]["identical"],
                         "facts call a different number of identical q4/q8 tensors than the bytes show")
        self.assertIn(str(self.pair_identical), {n for _, ns in facts["primary"] for n in ns},
                      "no primary fact states the measured count of identical tensors in the mutated pair")
        for label, needles in facts["primary"]:
            for needle in needles:
                if not needle.isdigit():
                    continue  # a word needle ("unaccounted") checks prose, not a figure
                self.assertIn(needle, pool, f"{label!r} asks for {needle}, which the writer never reported")


class DeterminismAcrossProcesses(unittest.TestCase):
    def test_two_processes_write_the_same_bytes(self):
        # The whole follow-up fact set depends on the two files sharing their F32 tensors. A seed built
        # from Python's hash(name) is randomized per process, so two runs -- or a run and a grader in a
        # different process -- would disagree about which tensors are identical.
        first = build_in_subprocess("0")
        second = build_in_subprocess("1")
        for tag, fname in (("a", "q4.gguf"), ("c", "q8.gguf")):
            self.assertEqual(first[tag]["size"], second[tag]["size"], f"{fname}: sizes differ between processes")
            self.assertEqual(sha256(first["_dir"] / fname), sha256(second["_dir"] / fname),
                             f"{fname}: two processes wrote different bytes for the same spec")
        for key in ("kv_b", "tensor_info_b", "pad_b", "data_start", "data_b"):
            self.assertEqual(first["a"][key], second["a"][key], f"q4: {key} differs between processes")
        self.assertEqual([t["abs"] for t in first["a"]["table"]], [t["abs"] for t in second["a"]["table"]],
                         "per-tensor offsets are not stable across processes")
        self.assertEqual(first["a"]["table"][0]["size"], second["a"]["table"][0]["size"])


class SpecShapes(unittest.TestCase):
    def test_shipped_specs_load_and_name_their_files(self):
        import json

        for name in ("synth.json", "gguf-accounting.json"):
            spec = json.loads((LANE / "bench" / "specs" / name).read_text(encoding="utf-8"))
            self.assertIn("primary", spec["tasks"])
            self.assertIn("followup", spec["tasks"])
            self.assertIn("baseline", spec["lanes"])
            self.assertIsNone(spec["lanes"]["baseline"], "the control must be a lane-free treatment")
            for lane_name, lane in spec["lanes"].items():
                if lane is None:
                    continue
                self.assertTrue(lane.get("commit"), f"lane {lane_name} needs a commit")
                if lane.get("strip"):
                    self.assertTrue(lane.get("drop_files"),
                                    f"{lane_name}: stripping an entry without dropping its binary makes a "
                                    "create run that still has the program on PATH")
            self.assertTrue(spec["workspace_files"])
            if "synth" not in spec:
                self.assertIn("facts", spec, f"{name}: no synth and no facts means nothing to grade")

    def test_a_create_lane_drops_the_binary_it_strips(self):
        import json

        spec = json.loads((LANE / "bench" / "specs" / "synth.json").read_text(encoding="utf-8"))
        dropped = spec["lanes"]["create"].get("drop_files") or []
        self.assertIn("bin/gguf-sections", dropped,
                      "synth.json's create lane must remove the accountant the reuse lane runs")


if __name__ == "__main__":
    unittest.main()
