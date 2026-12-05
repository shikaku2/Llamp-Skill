#!/usr/bin/env python3
"""Probe for bench/battery.py: the fixtures it synthesizes are real GGUFs, and the lane's own byte
accountant agrees with the writer about every byte of them.

Why this probe exists: the battery's ground truth comes from its fixture writer, so a writer that
produced a malformed file would quietly produce a battery whose "correct answers" are wrong — and
whose reuse/baseline grading would then reward the wrong thing. This closes that loop with a second
opinion: `bin/gguf-sections` must account the same regions, list the same tensors, and locate the
deliberate corruption at the byte the writer says it is.

Env: GGUF_SECTIONS=<path> overrides the tool, as in the gguf-sections probe.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANE = HERE.parent
sys.path.insert(0, str(LANE / "bench"))
import battery  # noqa: E402

TOOL = os.environ.get("GGUF_SECTIONS") or str(LANE / "bin" / "gguf-sections")
SPEC = json.loads((LANE / "bench" / "specs" / "synth.json").read_text(encoding="utf-8"))
fails: list[str] = []


def run(args: list) -> str:
    proc = subprocess.run([TOOL] + args, capture_output=True, text=True, timeout=240)
    if proc.returncode != 0:
        fails.append(f"{' '.join([TOOL] + args)} exited {proc.returncode}: {proc.stderr[:200]}")
    return proc.stdout


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        built = battery.synth(Path(td), SPEC)
        names = built["names"]
        a, b, c = built["a"], built["b"], built["c"]
        mut = built["mutation"]

        # 1. the writer's own account closes on every file it wrote
        for tag, acct in (("a", a), ("c", c)):
            regions = (acct["header_b"] + acct["kv_b"] + acct["tensor_info_b"] + acct["pad_b"]
                       + acct["data_b"])
            if regions != acct["size"]:
                fails.append(f"{tag}: regions {regions} != file size {acct['size']}")
            if acct["unaccounted"]:
                fails.append(f"{tag}: {acct['unaccounted']} B unaccounted by the writer")
            if (Path(td) / names[tag]).stat().st_size != acct["size"]:
                fails.append(f"{tag}: writer claimed {acct['size']} B, the file is "
                             f"{(Path(td) / names[tag]).stat().st_size} B")

        # 2. the lane's accountant sees the same regions the writer wrote
        for tag, acct in (("a", a), ("c", c)):
            j = json.loads(run(["--json", str(Path(td) / names[tag])]))
            for key, want, label in (("size", acct["size"], "size"),
                                     ("n_tensors", acct["tensors"], "tensor count"),
                                     ("ti_bytes", acct["tensor_info_b"], "tensor-info bytes"),
                                     ("pad_before", acct["pad_b"], "alignment pad"),
                                     ("data_start", acct["data_start"], "data start"),
                                     ("data_region", acct["data_b"], "data region")):
                if j.get(key) != want:
                    fails.append(f"{tag}: gguf-sections {label} {j.get(key)} != writer's {want}")
            if j.get("accounted") != j.get("size"):
                fails.append(f"{tag}: gguf-sections accounted {j.get('accounted')} != size "
                             f"{j.get('size')}: the synthetic file does not close")
            if j.get("format") != "gguf":
                fails.append(f"{tag}: format {j.get('format')!r}, not gguf")

        # 3. every tensor lands where the writer said it lands
        j = json.loads(run(["--json", "--with-tensors", str(Path(td) / names["a"])]))
        table = j.get("tensor_info") or {}
        if len(table) != a["tensors"]:
            fails.append(f"--with-tensors lists {len(table)} tensors, not {a['tensors']}")
        for t in (a["table"][0], a["table"][-1]):
            got = table.get(t["name"], {}) if isinstance(table, dict) else {}
            if got.get("abs_offset", got.get("@file")) not in (None, t["abs"]):
                fails.append(f"{t['name']}: @file {got} != writer's absolute {t['abs']}")
            if got.get("dtype_name") != t["dtype"]:
                fails.append(f"{t['name']}: dtype {got.get('dtype_name')!r} != {t['dtype']}")

        # 4. the deliberate corruption is found, in the right tensor, at the byte the writer chose
        out = run(["--same-tensors", str(Path(td) / names["a"]), str(Path(td) / names["b"])])
        if "first difference at tensor byte" not in out:
            fails.append("--same-tensors on a one-byte diff reported no difference")
        rel = mut["absolute_offset"] - a["data_start"] - next(
            t["offset"] for t in a["table"] if t["name"] == mut["tensor"])
        if f"first difference at tensor byte {rel:,}" not in out:
            fails.append(f"--same-tensors did not report the diff at tensor-relative byte {rel:,}")
        if mut["tensor"] not in out:
            fails.append(f"--same-tensors did not name the corrupted tensor {mut['tensor']}")
        # the line must ALSO name the absolute byte, and it must be the one this writer wrote
        if f"@A {mut['absolute_offset']:,}" not in out:
            fails.append(f"--same-tensors did not print @A {mut['absolute_offset']:,}, the "
                         "absolute byte the fixture actually corrupted")

        # 5. the follow-up pair behaves like the task claims: same names, some identical, some not
        out = run(["--same-tensors", str(Path(td) / names["a"]), str(Path(td) / names["c"])])
        f = built["follow"]
        if f["shared_names"] != a["tensors"]:
            fails.append(f"shared names {f['shared_names']} != {a['tensors']} planned tensors")
        for label, want in (("identical", f["identical"]), ("differ", f["differ"])):
            if not any(str(want) in ln and label in ln.lower() for ln in out.splitlines()):
                fails.append(f"--same-tensors q4/q8 never stated {label} {want}")

        # 6. the generated facts are the shape grade.py consumes
        facts = battery.facts_from_synth(built)
        for section in ("primary", "followup"):
            for label, needles in facts[section]:
                if not needles or not all(isinstance(n, str) and n for n in needles):
                    fails.append(f"facts[{section}] {label!r} has empty needles")
        if len(facts["primary"]) < 6 or len(facts["followup"]) < 4:
            fails.append(f"facts too thin: {len(facts['primary'])} primary, {len(facts['followup'])} follow-up")
        json.dumps(facts)

        print(f"synthetic fixtures: {names['a']} {a['size']:,} B ({a['tensors']} tensors, "
              f"payload {a['data_b']:,} B), {names['c']} {c['size']:,} B, "
              f"{names['b']} mutated at absolute {mut['absolute_offset']:,} "
              f"(0x{mut['byte_before']:02x} -> 0x{mut['byte_after']:02x})")
        print(f"gguf-sections closes both files and finds the diff in {mut['tensor']} at "
              f"tensor-relative {rel:,}; {f['identical']} shared tensors identical, {f['differ']} not")
        print(f"facts generated: {len(facts['primary'])} primary checks, {len(facts['followup'])} "
              f"follow-up, {len(facts['line_checks'])} line check")

    if fails:
        for f in fails:
            print(f"FAIL: {f}")
        return 1
    print("OK: synthetic GGUFs close under the lane's accountant, the planted byte diff is located "
          "in the right tensor, and the generated facts are gradable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
