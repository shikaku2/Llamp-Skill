#!/usr/bin/env python3
"""Selftest for the llamp `gguf-writer` (the lane's bin/gguf-writer).

Everything here is hermetic: fixtures live in a temp directory, built one way by gguf-py (a
second, independent GGUF implementation, so the bytes this tool reads were not written by
itself) and once by hand for a custom dtype id. No model on disk is opened, nothing is served,
and a real model file never enters the claims.

  1. fixture byte-accounting closes under `gguf-sections` (size - accounted == 0) BEFORE this
     tool is trusted to rewrite a file — a fixture whose own account does not close is a fixture
     bug, and anything measured on top of it would pass vacuously
  2. subset extract: the output is readable by gguf-py's GGUFReader (not by our own parser), the
     kept tensors' payload bytes are bit-identical to the source's at @file, string/float/int KV
     entries survive, `general.split.count` becomes 0, and the tensor-name list keeps only the
     names the output actually holds
  3. extract --each --raw: one .bin per tensor, each byte-equal to its source slice, plus a report
     naming dtype and size so a raw blob is still interpretable
  4. merge min-of-two: per tensor the bytes come from the file that is SMALLER for that tensor —
     not merely the right total — they equal that source's bytes, offsets are aligned, and no two
     tensors overlap. A merge can have the correct size and the wrong bytes
  5. the required metadata edit: a string-array key that names tensors (the Agention hadamard
     `weight_names` pattern) is filtered to what the output keeps AND took from the declaring
     file. That list is a claim about how the bytes are stored, so a tensor whose bytes now come
     from elsewhere must leave it
  6. a custom dtype id (Agention trellis 144 = TQ2_T) passes through untouched: gguf-py REFUSES
     that same file (which is precisely why this tool exists), gguf-sections closes its account,
     and the copy re-declares the same id with the same bytes
  7. check_fit refuses instead of guessing: shrink a file below the room its last tensor's dtype
     requires and the tool exits naming that tensor
  8. CLI surface: --help writes nothing; a pattern matching nothing exits nonzero without writing;
     --dry-run writes nothing while still printing the plan; an unsizeable dtype is refused with
     its name, not silently padded to 0
  9. a failed write leaves NOTHING behind: the target is never created and the `.part` staging
     file is removed on any error, including Ctrl-C. `GGUF_WRITER_KEEP_PART=1` opts back in to
     keeping it, because a partial file is useful exactly when you are debugging the failure
  10. remote sources: an http(s):// SRC is parsed, unioned across comma-separated shards, read
      by Range GET, and `build_model` through a RemoteFile is byte-identical to the same build
      from the local file — all served by injected fakes over the same fixture bytes, so the
      test never dials out. The auth-header rule (hub hosts only) and the growing-window loop
      are exercised on the same fakes.
  11. align: the declared key and the physical layout are reported as separate facts; --check is
      a boolean test (exit 1 on mismatch); --to rewrites the file onto the new grid, byte-
      identically, and the printed total is the file's actual size to the byte — including the
      pad after the last tensor, which an earlier version left out of its arithmetic
  12. the relabel fast path: a file that DECLARES 32 but is physically laid out on 4096 is
      corrected by touching ≤8 header bytes, not by moving payload — tensor bytes, file size,
      and every other byte stay exactly as they were
  13. dedup: the grid arithmetic between a 32-aligned file and a 4096 relayout of ITSELF —
      identical tensors that a block-grid deduper cannot see, the identical-offset exact case,
      dtype mismatches reported as never-dedupable, --quick without reads, JSON parseable with
      nothing else on stdout, same-file and non-power-of-two refusals
  14. memory: extract, align-rewrite and dedup all run under a 96 MiB `prlimit --as` against a
      64 MiB tensor file — anything that ever `open(path).read()`s a whole file again dies here
      instead of on someone's 60 GB merge
"""

import csv
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from importlib.machinery import SourceFileLoader

# gguf-py is needed twice: as an independent WRITER of the fixtures and as an independent READER
# of this tool's output — the whole point of item 2's claims is that a foreign implementation
# validates the layout. If this interpreter lacks it, re-exec under one that has it: the lane's
# own venvs first, then the common machine-local venv locations, in a bounded discovery. If none
# is found, exit 2 — the runner's own contract maps that to "could not measure here", which is
# the truth about the environment, not a drift verdict about the bin.
try:
    import gguf  # noqa: F401
except ModuleNotFoundError:
    import glob
    here = os.path.dirname(os.path.abspath(__file__))
    cands = glob.glob(os.path.join(here, "..", "venvs", "*", "bin", "python*"))
    for pat in ("~/*venv*/bin/python*", "~/.venv*/bin/python*",
                "~/.local/share/virtualenvs/*/bin/python*"):
        cands.extend(glob.glob(os.path.expanduser(pat)))
    for py in sorted(cands):
        if not os.access(py, os.X_OK) or os.path.realpath(py) == os.path.realpath(sys.executable):
            continue
        try:
            probe = subprocess.run([py, "-c", "import gguf"], capture_output=True, timeout=30)
        except Exception:
            continue
        if probe.returncode == 0:
            os.execv(py, [py, os.path.abspath(__file__)] + sys.argv[1:])
    print("SKIP: selftest needs gguf-py (fixtures + independent reader); no interpreter on this "
          "machine provides it — install it into the interpreter that runs llamp-index, or into a "
          "venv that discovery can find (lane venvs/, ~/venv*/, ~/.venv*/)")
    raise SystemExit(2)

HERE = Path(__file__).resolve().parent
BIN = HERE.parent / "bin" / "gguf-writer"
SECTIONS = HERE.parent / "bin" / "gguf-sections"
if not BIN.exists():
    raise SystemExit(f"selftest found no bin at {BIN}")

gw = SourceFileLoader("gguf_writer_self", str(BIN)).load_module()


def fail(fails, msg):
    fails.append(msg)


def run_tool(args):
    p = subprocess.run([sys.executable, str(BIN)] + args, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def account(path):
    """gguf-sections --json, plus the leftover that must be 0 for any file this tool produced."""
    p = subprocess.run([sys.executable, str(SECTIONS), "--json", path], capture_output=True, text=True)
    if p.returncode != 0:
        return None, p.stdout + p.stderr
    d = json.loads(p.stdout)
    d["leftover"] = d["size"] - d["accounted"]
    return d, ""


def t_of(model, name):
    """(path, absolute byte, packed length) — the seek triple for one tensor."""
    dims, dt, off, si, packed, ne = model.tensors[name]
    return model.shards[si]["path"], model.shards[si]["data_start"] + off, packed


def read_bytes(path, start, n):
    with open(path, "rb") as f:
        f.seek(start)
        return f.read(n)


def gguf_read(path):
    """Open a file with gguf-py: a DIFFERENT GGUF implementation than this tool's, so a layout our
    parser likes but a foreign one refuses is a real failure rather than two parsers agreeing."""
    from gguf import GGUFReader
    return GGUFReader(path)


def field(r, key):
    """(field, decoded value) for a KV key; gguf-py 0.0.x exposes it as ReaderField.contents()."""
    f = r.fields.get(key)
    return (None, None) if f is None else (f, f.contents())


def tensor_bytes(r, name):
    """(bytes, declared n_bytes, declared dtype id) of one tensor, read through gguf-py."""
    import numpy as np
    t = {x.name: x for x in r.tensors}[name]
    return bytes(np.asarray(t.data).tobytes()), int(t.n_bytes), int(t.tensor_type)


def write_custom_gguf(path, dtype_id, elems, blob):
    """A minimal GGUF v3 written by hand, carrying a dtype id no upstream reader knows."""
    kv = [("general.architecture", gw.KV_STR, None, "qwen2"),
          ("general.name", gw.KV_STR, None, "custom-fixture"),
          ("general.alignment", gw.KV_U32, None, 32)]
    kv_bytes = b"".join(gw.enc_kv_entry(*e) for e in kv)
    ti = (gw.enc_string("custom.trellis.weight") + struct.pack("<I", 1)
          + struct.pack("<Q", elems) + struct.pack("<I", dtype_id) + struct.pack("<Q", 0))
    ti_end = 24 + len(kv_bytes) + len(ti)
    pad = (-ti_end) % 32
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 1) + struct.pack("<Q", len(kv)))
        f.write(kv_bytes)
        f.write(ti)
        f.write(b"\x00" * pad)
        f.write(blob)
        f.write(b"\x00" * ((-len(blob)) % 32))
    return path


def blob(n, salt=0):
    """Deterministic non-repeating bytes, so a payload swap between tensors cannot pass a compare."""
    return bytes(((i + 1) * 37 + 11 + salt * 7) & 0xFF for i in range(n))


def build_fixtures(tmp):
    """A and B share a base model shape and tensor names, with deliberately different dtypes so
    that "the smaller file wins" has one unambiguous answer per tensor:

      a.weight  A: F32 128 B      B: Q8_0 34 B    -> B wins, not in the rotation list
      b.weight  A: Q8_0 272 B     B: F32 1024 B   -> A wins, IS in the rotation list, stays
      c.weight  A: F32 1024 B     B: Q4_0 144 B   -> B wins, IS in the rotation list, must leave
      d.only_a  A only                             -> kept from A
      e.only_b  B only                             -> kept from B
    """
    import numpy as np
    from gguf import GGUFWriter, GGMLQuantizationType as T

    # gguf-py takes the shape of the RAW bytes when a raw_dtype is given and derives the element
    # shape from the block size, so these are packed byte counts: Q8_0 is 34 B per 32 elements,
    # Q4_0 is 18 B per 32
    RAW = {"a.weight": (T.Q8_0, [34]), "b.weight": (T.Q8_0, [272]), "c.weight": (T.Q4_0, [144])}

    def make(path, name, tensors, extra):
        w = GGUFWriter(path, "qwen2")
        w.add_block_count(2)
        w.add_name(name)
        w.add_float32("custom.test.float", 1.5)
        w.add_int32("custom.test.int", 7)
        w.add_string("custom.test.str", "keep me")
        for k, v in extra:
            if isinstance(v, bool):
                w.add_bool(k, v)
            elif isinstance(v, int):
                w.add_int32(k, v)
            elif isinstance(v, list):
                w.add_array(k, v)
            else:
                w.add_string(k, v)
        for tname, kind, data in tensors:
            if kind == "F32":
                w.add_tensor(tname, np.frombuffer(data, dtype=np.float32))
            else:
                dt, shape = RAW[tname]
                w.add_tensor(tname, np.frombuffer(data, dtype=np.uint8),
                             raw_shape=shape, raw_dtype=dt)
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    a_path = os.path.join(tmp, "A.gguf")
    b_path = os.path.join(tmp, "B.gguf")
    make(a_path, "fixture-A",
         [("a.weight", "F32", blob(128, 1)),
          ("b.weight", "Q", blob(272, 2)),
          ("c.weight", "F32", blob(1024, 3)),
          ("d.only_a", "F32", blob(64, 4))],
         [("custom.rotated_names", ["b.weight", "c.weight"]),
          ("split.count", 2), ("split.no", 1), ("split.tensors.count", 4),
          ("split.tensors", ["a.weight", "b.weight", "c.weight", "d.only_a"])])
    make(b_path, "fixture-B",
         [("a.weight", "Q", blob(34, 5)),
          ("b.weight", "F32", blob(1024, 6)),
          ("c.weight", "Q", blob(144, 7)),
          ("e.only_b", "F32", blob(64, 8))],
         [])
    return a_path, b_path


def write_declared_wrong(path):
    """A GGUF that DECLARES general.alignment = 32 but whose payload is physically laid out
    on 4096: ti_end itself on a page boundary (so a reader using the declared 32 still finds
    the data at the right byte — this file is loadable and internally coherent), and tensor
    offsets multiples of 4096. This is the file `align --to 4096` must fix by rewriting only
    the 4-byte value, not by moving payload for a label.
    """
    kv = [("general.architecture", gw.KV_STR, None, "qwen2"),
          ("general.name", gw.KV_STR, None, "declares-32-laid-out-4096"),
          ("general.alignment", gw.KV_U32, None, 32)]
    tensors = [("blk.0.attn_q.weight", [512], blob(2048, 11)),
               ("blk.1.ffn_down.weight", [2048], blob(8192, 12))]
    ti = bytearray()
    offs = []
    off = 0
    for name, dims, data in tensors:
        off += (-off) % 4096
        offs.append(off)
        off += len(data)
    for (name, dims, data), o in zip(tensors, offs):
        ti += gw.enc_string(name) + struct.pack("<I", len(dims))
        for d in dims:
            ti += struct.pack("<Q", d)
        ti += struct.pack("<I", 0) + struct.pack("<Q", o)
    kvb = b"".join(gw.enc_kv_entry(*e) for e in kv)
    pad_filler_len = (4096 - (24 + len(kvb) + len(ti) + 8 + 3 + 4 + 8)) % 4096
    kv2 = kv + [("pad", gw.KV_STR, None, "x" * pad_filler_len)]
    kvb = b"".join(gw.enc_kv_entry(*e) for e in kv2)
    assert (24 + len(kvb) + len(ti)) % 4096 == 0
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors))
                + struct.pack("<Q", len(kv2)))
        f.write(kvb)
        f.write(bytes(ti))
        for (name, dims, data), o in zip(tensors, offs):
            f.write(b"\x00" * (o - f.tell()))
            f.write(data)
        f.write(b"\x00" * ((-f.tell()) % 4096))
    return path


def main():
    tmp = tempfile.mkdtemp(prefix="gguf-writer-selftest.")
    fails = []
    try:
        a, b = build_fixtures(tmp)

        # 1. the fixtures close their own account before anything is measured on them
        for p in (a, b):
            d, err = account(p)
            if d is None:
                fail(fails, f"gguf-sections could not read fixture {os.path.basename(p)}: {err[:200]}")
                continue
            if d["leftover"] != 0:
                fail(fails, f"fixture {os.path.basename(p)} does not account: {d['leftover']} B "
                            "unaccounted — the fixture is wrong, so nothing measured on it can pass")

        # 2. subset extract, verified by an INDEPENDENT reader and a byte compare
        out = os.path.join(tmp, "subset.gguf")
        rc, o, e = run_tool(["extract", a, out, "b.weight", "d.only_a"])
        if rc != 0:
            fail(fails, f"extract exited {rc}: {(o + e)[:300]}")
        else:
            r = gguf_read(out)
            names = {t.name for t in r.tensors}
            if names != {"b.weight", "d.only_a"}:
                fail(fails, f"extract wrote tensors {sorted(names)}, expected b.weight + d.only_a")
            m, src = gw.Model(out), gw.Model(a)
            for name in ("b.weight", "d.only_a"):
                want = read_bytes(*t_of(src, name))
                got, declared, dtid = tensor_bytes(r, name)
                if got != want:
                    fail(fails, f"extracted {name} is not byte-identical to its source "
                                f"({len(got)} B read back vs {len(want)} B in the file)")
                if declared != len(want):
                    fail(fails, f"extracted {name} declares {declared} B for a {len(want)} B tensor")
                if dtid != src.tensors[name][1]:
                    fail(fails, f"extracted {name} carries dtype id {dtid}, source says "
                                f"{src.tensors[name][1]} ({gw.dtype_name(src.tensors[name][1])})")
            _, arch = field(r, "general.architecture")
            if arch != "qwen2":
                fail(fails, "extract dropped general.architecture")
            _, s = field(r, "custom.test.str")
            if s != "keep me":
                fail(fails, "extract dropped a string KV entry")
            _, fl = field(r, "custom.test.float")
            _, it = field(r, "custom.test.int")
            if float(fl) != 1.5 or int(it) != 7:
                fail(fails, f"extract changed a numeric KV entry (float {fl!r}, int {it!r})")
            _, sc = field(r, "split.count")
            _, sno = field(r, "split.no")
            _, stc = field(r, "split.tensors.count")
            if sc is None or int(sc) != 0 or sno is None or int(sno) != 0:
                fail(fails, f"shard keys survived a single-file extract "
                            f"(split.count={sc!r}, split.no={sno!r}; the fixture declared 2 and 1)")
            if stc is None or int(stc) != 2:
                fail(fails, f"split.tensors.count is {stc!r}, expected 2 (the tensors this file holds)")
            if "split.tensors" in r.fields:
                fail(fails, "extract kept split.tensors, a shard-membership list pointing at files "
                            "this output does not have")
            _, rot = field(r, "custom.rotated_names")
            rot = list(rot or [])
            if rot != ["b.weight"]:
                fail(fails, f"custom.rotated_names after subset extract is {rot}, expected "
                            "['b.weight']: c.weight was not extracted, so it must leave the list")
            d2, _ = account(out)
            if d2 and d2["leftover"] != 0:
                fail(fails, f"the GGUF this tool wrote does not account: {d2['leftover']} B off")

        # 3. --each --raw
        rdir, rep = os.path.join(tmp, "raw"), os.path.join(tmp, "raw.csv")
        rc, o, e = run_tool(["extract", a, rdir, "--each", "--raw", "--report", rep])
        if rc != 0:
            fail(fails, f"extract --each --raw exited {rc}: {(o + e)[:300]}")
        else:
            src = gw.Model(a)
            files = sorted(os.listdir(rdir))
            if len(files) != len(src.tensors):
                fail(fails, f"--each --raw wrote {len(files)} files for {len(src.tensors)} tensors")
            for name in src.tensors:
                fn = os.path.join(rdir, gw.sanitize(name) + ".bin")
                if not os.path.exists(fn):
                    fail(fails, f"--each --raw missing {os.path.basename(fn)}")
                    continue
                if read_bytes(fn, 0, os.path.getsize(fn)) != read_bytes(*t_of(src, name)):
                    fail(fails, f"--each --raw payload for {name} differs from its source slice")
            rows = list(csv.DictReader(open(rep)))
            if len(rows) != len(src.tensors) or "dtype" not in rows[0] or "packed_bytes" not in rows[0]:
                fail(fails, "--report CSV is missing a row or the dtype/size columns a raw blob needs")

        # 4/5. min-of-two merge, per tensor
        merged, mrep = os.path.join(tmp, "merged.gguf"), os.path.join(tmp, "merged.csv")
        rc, o, e = run_tool(["merge", a, b, merged, "--report", mrep])
        if rc != 0:
            fail(fails, f"merge exited {rc}: {(o + e)[:400]}")
        else:
            A, B, M = gw.Model(a), gw.Model(b), gw.Model(merged)
            expect = {}
            for name in set(A.tensors) | set(B.tensors):
                if name in A.tensors and name in B.tensors:
                    expect[name] = "A" if A.tensors[name][4] <= B.tensors[name][4] else "B"
                else:
                    expect[name] = "A" if name in A.tensors else "B"
            if set(M.tensors) != set(expect):
                fail(fails, f"merged tensor set {sorted(M.tensors)} != expected {sorted(expect)}")
            r = gguf_read(merged)                 # an independent reader accepts the layout
            for name, side in sorted(expect.items()):
                srcm = A if side == "A" else B
                want = read_bytes(*t_of(srcm, name))
                got, declared, dtid = tensor_bytes(r, name)
                if got != want:
                    fail(fails, f"merged {name} should come from {side}: gguf-py reads {len(got)} B "
                                f"and the bytes are not {side}'s tensor bytes")
                if declared != len(want):
                    fail(fails, f"merged {name} declares {declared} B for a {len(want)} B tensor")
                if dtid != srcm.tensors[name][1]:
                    fail(fails, f"merged {name} carries dtype id {dtid}, {side} declares "
                                f"{srcm.tensors[name][1]} ({gw.dtype_name(srcm.tensors[name][1])})")
                off = M.tensors[name][2]
                if off % M.align:
                    fail(fails, f"merged {name} sits at offset {off}, not {M.align}-byte aligned")
                for other, ot in M.tensors.items():
                    if other != name and not (ot[2] >= off + M.tensors[name][4]
                                              or off >= ot[2] + ot[4]):
                        fail(fails, f"merged tensors {name} and {other} overlap in the payload")
                        break
            _, name = field(r, "general.name")
            if name != "fixture-A":
                fail(fails, f"merge took the metadata base from the wrong file "
                            f"(general.name = {name!r})")
            _, rot = field(r, "custom.rotated_names")
            rot = list(rot or [])
            if rot != ["b.weight"]:
                fail(fails, f"custom.rotated_names after merge is {rot}. b.weight stays (its bytes "
                            "come from A, which declared the list); c.weight must leave, because "
                            "its bytes now come from B, which stored them differently")
            _, sc = field(r, "split.count")
            _, stc = field(r, "split.tensors.count")
            if sc is None or int(sc) != 0:
                fail(fails, f"merge left split.count={sc!r}; one output file is not a shard set")
            if stc is None or int(stc) != len(expect):
                fail(fails, f"merge wrote split.tensors.count={stc!r} for {len(expect)} tensors")
            if "split.tensors" in r.fields:
                fail(fails, "merge kept split.tensors while writing a single file")
            d2, _ = account(merged)
            if d2 and d2["leftover"] != 0:
                fail(fails, f"merged file does not account: {d2['leftover']} B off")

        # 6. custom dtype id passthrough
        custom = write_custom_gguf(os.path.join(tmp, "custom.gguf"), dtype_id=144,
                                   elems=128 * 8, blob=b"t" * (34 * 8))
        from gguf import GGUFReader
        try:
            GGUFReader(custom)
            fail(fails, "gguf-py READ a dtype-144 file — the premise for this tool's own parser "
                        "would be false, and the byte-reading claims below need re-deriving")
        except ValueError as exc:
            if "is not a valid GGMLQuantizationType" not in str(exc):
                fail(fails, f"gguf-py failed on the custom file for another reason: {exc}")
        d3, err = account(custom)
        if d3 is None:
            fail(fails, f"gguf-sections could not read the custom-dtype file: {err[:200]}")
        elif d3["leftover"] != 0:
            fail(fails, f"custom-dtype file does not account: {d3['leftover']} B off")
        m = gw.Model(custom)
        t = m.tensors["custom.trellis.weight"]
        if t[1] != 144 or t[4] != 34 * 8:
            fail(fails, f"Model read the custom tensor as dtype {t[1]} / {t[4]} B; expected 144 / "
                        f"{34 * 8} B (TQ2_T is 34 B per 128 elements)")
        if gw.dtype_name(144) != "TQ2_T":
            fail(fails, f"dtype 144 resolves to {gw.dtype_name(144)!r}, expected 'TQ2_T' — the "
                        "Agention supplemental table in gguf-sections supplies that name")
        round_trip = os.path.join(tmp, "custom-copy.gguf")
        rc, o, e = run_tool(["extract", custom, round_trip])
        if rc != 0:
            fail(fails, f"extract of a custom-dtype file failed: {(o + e)[:300]}")
        else:
            cm = gw.Model(round_trip)
            t2 = cm.tensors["custom.trellis.weight"]
            if t2[1] != 144:
                fail(fails, f"custom dtype id became {t2[1]} in the copy — ggml would dequantize "
                            "those bytes with the wrong codec")
            if read_bytes(*t_of(cm, "custom.trellis.weight")) != b"t" * (34 * 8):
                fail(fails, "custom-dtype payload bytes changed during the copy")

        # 7. an undersized tensor is refused, not guessed
        broken = os.path.join(tmp, "broken.gguf")
        shutil.copy(a, broken)
        with open(broken, "r+b") as f:
            f.truncate(os.path.getsize(broken) - 1000)
        gm = gw.Model(broken)
        last = gm.order[-1]
        try:
            gm.check_fit(last)
            fail(fails, "check_fit accepted a file truncated 1000 B past the room its last tensor's "
                        "dtype requires")
        except SystemExit as exc:
            if last not in str(exc) or "geometry" not in str(exc):
                fail(fails, f"check_fit refused without naming the tensor and the reason: {exc}")

        # 8. CLI surface
        rc, o, e = run_tool(["--help"])
        if rc != 0 or "extract" not in o:
            fail(fails, f"--help rc {rc}: {o[:120]}")
        never = os.path.join(tmp, "never.gguf")
        rc, o, e = run_tool(["extract", a, never, "no-such-tensor-*"])
        if rc == 0:
            fail(fails, "extract of a pattern matching nothing exited 0 — that would write an empty "
                        "model instead of saying nothing matched")
        if os.path.exists(never):
            fail(fails, "a no-match extract still wrote its output file")
        never2 = os.path.join(tmp, "never2.gguf")
        rc, o, e = run_tool(["merge", a, b, never2, "--dry-run"])
        if rc != 0:
            fail(fails, f"--dry-run merge exited {rc}: {(o + e)[:200]}")
        if os.path.exists(never2):
            fail(fails, "--dry-run wrote a file")
        if "DRY RUN" not in o or "metadata" not in o.lower():
            fail(fails, f"--dry-run did not print its plan and metadata note: {o[:200]}")
        # --prefer regression: a glob like `*.only_b*` is not a valid regex, and the old code
        # compiled it unguarded — every non-matching tensor raised re.PatternError instead of
        # falling through to the size rule. It must merge cleanly with a glob-prefer.
        prefer_out = os.path.join(tmp, "prefer-merge.gguf")
        rc, o, e = run_tool(["merge", a, b, prefer_out, "--prefer", "*.only_b*=b"])
        if rc != 0:
            fail(fails, f"--prefer with a glob-only (invalid-regex) pattern failed: {(o + e)[:200]}")
        else:
            PM = gw.Model(prefer_out)
            # e.only_b exists only in B anyway; the point is the run completed and min-of-two
            # still decided everything else. Check one min decision survived un-preferred:
            ab = {t: (A.tensors[t][4] <= B.tensors[t][4]) for t in set(A.tensors) & set(B.tensors)
                  if "only_" not in t}
            if any(PM.tensors[t][1] != (A.tensors[t][1] if smaller else B.tensors[t][1])
                   for t, smaller in ab.items()):
                fail(fails, "--prefer changed tensors it was not supposed to touch")
        unknown = write_custom_gguf(os.path.join(tmp, "unknown.gguf"), dtype_id=250, elems=128,
                                    blob=b"z" * 100)
        rc, o, e = run_tool(["list", unknown])
        if rc == 0:
            fail(fails, "a file carrying dtype 250 was listed instead of refused: an unknown block "
                        "size cannot be packed, and guessing would move every following tensor")
        if "no block geometry" not in (o + e):
            fail(fails, f"the refusal did not name the missing geometry: {(o + e)[:200]}")

        # 9. a failed write must not leave a half-written model on the disk. This claim exists
        #    because an interrupted 60 GB merge stranded a 47 GB .part nothing could reclaim
        dest = os.path.join(tmp, "fail-target.gguf")
        bogus = [dict(name="ghost.weight", dims=[1024], dtype=0, src_path=a,
                      src_data_start=0, src_offset=0, packed=10 * 1024 * 1024)]
        try:
            gw.build_model(dest, 3, list(A.kv), bogus, 32)
            fail(fails, "build_model accepted a spec asking for more bytes than the source file has")
        except SystemExit as exc:
            if "short read" not in str(exc):
                fail(fails, f"build_model failed for a reason other than the short read: {exc}")
        if os.path.exists(dest):
            fail(fails, "a failed write created its target GGUF")
        if os.path.exists(dest + ".part"):
            fail(fails, "a failed write left a .part behind — a large partial file nobody can "
                        "reclaim is exactly the failure this tool has caused before")
        os.environ["GGUF_WRITER_KEEP_PART"] = "1"
        try:
            gw.build_model(os.path.join(tmp, "keep.gguf"), 3, list(A.kv), bogus, 32)
        except SystemExit:
            pass
        os.environ.pop("GGUF_WRITER_KEEP_PART", None)
        if not os.path.exists(os.path.join(tmp, "keep.gguf.part")):
            fail(fails, "GGUF_WRITER_KEEP_PART=1 did not keep the partial file for debugging")

        # 10. remote sources, served by fixture bytes: no socket is opened, exactly like the
        #     gguf-sections remote tests (the two HTTP entrypoints are the only sockets, so
        #     replacing them in-process exercises the whole URL path over known-good bytes).
        data_map = {"http://fake.invalid/A.gguf": read_bytes(a, 0, os.path.getsize(a)),
                    "http://fake.invalid/custom.gguf": read_bytes(custom, 0, os.path.getsize(custom))}
        calls = {"head": 0, "range": 0, "window_max": 0}

        def fake_head(url, headers=None):
            calls["head"] += 1
            return len(data_map[url]), None, "fixture served by the selftest"

        def fake_range(url, s, e, headers=None):
            calls["range"] += 1
            calls["window_max"] = max(calls["window_max"], e - s + 1)
            body = data_map[url][s:e + 1]
            if len(body) != e - s + 1:
                raise SystemExit(f"fake hub: out-of-range ask {s}-{e}")
            return body

        real = (gw.gs.http_head, gw.gs.http_range)
        gw.gs.http_head, gw.gs.http_range = fake_head, fake_range
        try:
            url = "http://fake.invalid/A.gguf"
            if gw.auth_headers(url):
                fail(fails, "auth_headers sent an Authorization header to a non-hub host — that is "
                            "how a token leaks into a third-party CDN's logs")
            mu = gw.Model(url)
            ml = gw.Model(a)
            for name in ml.tensors:
                if mu.tensors.get(name) != ml.tensors[name]:
                    fail(fails, f"remote Model disagrees with the local file on {name}: "
                                f"{mu.tensors.get(name)!r} vs {ml.tensors[name]!r}")
                if mu.spans.get(name) != ml.spans.get(name):
                    fail(fails, f"remote span for {name} is {mu.spans.get(name)}, local is "
                                f"{ml.spans.get(name)}")
            if mu.kv != ml.kv:
                fail(fails, "remote Model read a different KV section than the local file")
            # union of two comma-separated URLs with disjoint tensor sets
            mun = gw.Model(url + ",http://fake.invalid/custom.gguf")
            if set(mun.tensors) != set(ml.tensors) | set(gw.Model(custom).tensors):
                fail(fails, "comma-separated URLs did not union into both files' tensors")
            # a RemoteFile slice equals the same slice of the local file
            rf = gw.RemoteFile(url)
            rf.seek(100)
            if rf.read(64) != read_bytes(a, 100, 64):
                fail(fails, "RemoteFile.read returned bytes the local file does not have at 100..164")
            rf.seek(rf.total)
            if rf.read(16) != b"":
                fail(fails, "RemoteFile.read past EOF returned data instead of b''")
            # a full build_model through RemoteFile == the same build from the local path, byte for byte
            names = [n for n in mu.order if n in mu.tensors][:3]
            du, dl = os.path.join(tmp, "remote-build.gguf"), os.path.join(tmp, "local-build.gguf")
            gw.build_model(du, 3, list(mu.kv), [gw.spec_from(mu, n) for n in names], mu.align)
            gw.build_model(dl, 3, list(ml.kv), [gw.spec_from(ml, n) for n in names], ml.align)
            if read_bytes(du, 0, os.path.getsize(du)) != read_bytes(dl, 0, os.path.getsize(dl)):
                fail(fails, "a model built from URL byte-ranges is not byte-identical to the same "
                            "model built from the local file — remote copy is lying")
            # the growing-window path: shrink the first window so the header must be refetched
            # until it parses, then the account must still match the one-shot parse
            r_before = calls["range"]
            saved, gw.WINDOW0 = gw.WINDOW0, 8
            try:
                mgrow = gw.Model(url)
            finally:
                gw.WINDOW0 = saved
            if calls["range"] <= r_before + 1:
                fail(fails, "shrinking the header window did not force a refetch — the growth "
                            "loop is not being exercised")
            if set(mgrow.tensors) != set(ml.tensors):
                fail(fails, "a header assembled from grown windows lost tensors")
        finally:
            gw.gs.http_head, gw.gs.http_range = real

        # 11. align: declared and physical are separate facts; --check tests; --to rewrites
        rc, o, e = run_tool(["align", a])
        if rc != 0 or "ABSENT" not in o or "NO —" not in o:
            fail(fails, f"align on the 32-default fixture: rc {rc}: {o[:220]}")
        rc, _, _ = run_tool(["align", a, "--check", "4096"])
        if rc != 1:
            fail(fails, f"--check 4096 on a 32-aligned file exited {rc}; a --check-only run is "
                        "a boolean test and must exit 1 on mismatch")
        rc, _, _ = run_tool(["align", a, "--check", "32"])
        if rc != 0:
            fail(fails, "--check 32 must accept the GGUF default (no key present == 32)")
        alout = os.path.join(tmp, "aligned4096.gguf")
        rc, o, e = run_tool(["align", a, "--to", "4096", "--out", alout, "--dry-run"])
        if rc != 0 or os.path.exists(alout) or "DRY RUN" not in o:
            fail(fails, f"align --dry-run --to exited {rc} or wrote {alout}: {(o + e)[:220]}")
        rc, o, e = run_tool(["align", a, "--to", "4096", "--out", alout])
        if rc != 0:
            fail(fails, f"align --to 4096 exited {rc}: {(o + e)[:300]}")
        M = gw.Model(alout)
        okm, whym = M.matches_align(4096)
        if not okm:
            fail(fails, f"the file align wrote still does not match 4096: {whym}")
        if M.shards[0]["data_start"] % 4096:
            fail(fails, f"aligned data region starts at {M.shards[0]['data_start']:,}, not on a page")
        r = gguf_read(alout)
        if r.alignment != 4096 or r.data_offset % 4096:
            fail(fails, f"gguf-py reads the rewritten file with alignment {r.alignment} / data "
                        f"offset {r.data_offset}")
        # regression (real bug, hit on the strata flash-next shards): --to relays THIS file's
        # tensor set, so the split keys stay as declared. Zeroing them — what a new single-file
        # output must do — made llama.cpp and strata's check_split refuse every shard of the
        # family, and the byte-patch back was possible only because the types were preserved.
        _, sc = field(r, "split.count")
        _, sno = field(r, "split.no")
        _, stc = field(r, "split.tensors.count")
        if sc is None or int(sc) != 2 or sno is None or int(sno) != 1 or stc is None or int(stc) != 4:
            fail(fails, f"align --to changed the shard keys it must leave alone "
                        f"(split.count={sc!r} split.no={sno!r} split.tensors.count={stc!r}; "
                        "fixture A declared 2 / 1 / 4)")
        if "split.tensors" not in r.fields:
            fail(fails, "align --to dropped the split.tensors membership list of a relaid shard")
        src = gw.Model(a)
        for name in src.tensors:
            want = read_bytes(*t_of(src, name))
            got, declared, _dt = tensor_bytes(r, name)
            if got != want or declared != len(want):
                fail(fails, f"align moved {name}'s payload: gguf-py reads {len(got)} B and they "
                            f"are not the source's {len(want)} bytes")
        d2, _ = account(alout)
        if d2 and d2["leftover"] != 0:
            fail(fails, f"align output does not account: {d2['leftover']} B off")
        if os.path.getsize(alout) <= os.path.getsize(a):
            fail(fails, "the 4096 relayout did not grow the file — where did the padding go")
        m = re.search(r"-> ([\d,]+) B", o)
        if not m or int(m.group(1).replace(",", "")) != os.path.getsize(alout):
            fail(fails, f"align printed a total that is not the file's size: line said "
                        f"{m.group(0) if m else 'nothing'} but the file is {os.path.getsize(alout)} B")
        before = open(alout, "rb").read()
        rc, o, _ = run_tool(["align", alout, "--to", "4096"])
        if rc != 0 or "nothing to change" not in o:
            fail(fails, f"align --to on an already-matching file: rc {rc}: {o[:200]}")
        if open(alout, "rb").read() != before:
            fail(fails, "a no-op align still rewrote the file")
        rc, o, e = run_tool(["align", alout, "--to", "3000"])
        if rc == 0 or "power of two" not in (o + e):
            fail(fails, f"--to 3000 was not refused as a non-power-of-two: {(o + e)[:200]}")

        # 12. relabel fast path: declared 32, physically 4096 → ≤8 bytes change, nothing moves
        p4096 = write_declared_wrong(os.path.join(tmp, "declared-wrong.gguf"))
        dw = gw.Model(p4096)
        ok0, why0 = dw.matches_align(4096)
        if ok0:
            fail(fails, "the relabel fixture already matches 4096 — the fixture is wrong and "
                        "everything below would pass vacuously")
        payload = {n: read_bytes(*t_of(dw, n)) for n in dw.tensors}
        shutil.copy(p4096, p4096 + ".ref")
        rc, o, _ = run_tool(["align", p4096, "--to", "4096", "--dry-run"])
        if rc != 0 or "relabel" not in o.lower():
            fail(fails, f"align --dry-run on the relabel fixture: rc {rc}: {o[:200]}")
        if open(p4096, "rb").read() != open(p4096 + ".ref", "rb").read():
            fail(fails, "the dry-run relabel wrote to the file")
        rc, o, e = run_tool(["align", p4096, "--to", "4096"])
        if rc != 0 or "relabeled in place" not in o:
            fail(fails, f"in-place relabel: rc {rc}: {(o + e)[:220]}")
        if os.path.getsize(p4096) != os.path.getsize(p4096 + ".ref"):
            fail(fails, "the relabel changed the file size — payload moved")
        now, ref = open(p4096, "rb").read(), open(p4096 + ".ref", "rb").read()
        ndiff = sum(1 for x, y in zip(now, ref) if x != y)
        if not (0 < ndiff <= 8):
            fail(fails, f"a relabel touched {ndiff} bytes; it must be at most the 8 bytes of one "
                        "integer value and at least 1 (the value changed)")
        dw2 = gw.Model(p4096)
        ok2, why2 = dw2.matches_align(4096)
        if not ok2:
            fail(fails, f"after relabel the file still does not match 4096: {why2}")
        if {n: read_bytes(*t_of(dw2, n)) for n in dw2.tensors} != payload:
            fail(fails, "payload bytes changed during a relabel that promised to move none")
        r2 = gguf_read(p4096)
        if r2.alignment != 4096 or r2.data_offset != dw.shards[0]["data_start"]:
            fail(fails, f"gguf-py reads the relabeled file at data offset {r2.data_offset}, "
                        f"alignment {r2.alignment} (expected 4096 / {dw.shards[0]['data_start']})")
        d2, _ = account(p4096)
        if d2 and d2["leftover"] != 0:
            fail(fails, f"relabeled file does not account: {d2['leftover']} B off")

        # 13. dedup: the grid arithmetic between a 32-aligned file and a 4096 relayout of itself
        y = os.path.join(tmp, "aligned-of-a.gguf")
        rc, o, e = run_tool(["extract", a, y, "--align", "4096"])
        if rc != 0:
            fail(fails, f"extract --align 4096 for the dedup fixture: {(o + e)[:200]}")
        rc, o, e = run_tool(["dedup", a, y, "--json"])
        if rc != 0:
            fail(fails, f"dedup exited {rc}: {(o + e)[:300]}")
        dd = json.loads(o)                      # must parse: --json puts nothing else on stdout
        tot = sum(t["packed"] for t in dd["identical"])
        want_tot = sum(A.tensors[n][4] for n in A.tensors)
        if dd["only_a"] or dd["only_b"] or dd["mismatches"] or dd["differing"]:
            fail(fails, f"dedup on identical content found spurious buckets: {dd['only_a']}, "
                        f"{dd['only_b']}, {len(dd['mismatches'])} mism, {len(dd['differing'])} diff")
        if len(dd["identical"]) != len(A.tensors) or tot != want_tot:
            fail(fails, f"dedup identical set is {len(dd['identical'])} tensors / {tot} B; expected "
                        f"{len(A.tensors)} / {want_tot}")
        if dd["dedupeable_now"]["identical_abs"]:
            fail(fails, f"identical tensors in different layouts report identical offsets: "
                        f"{dd['dedupeable_now']['identical_abs']} B")
        if dd["dedupeable_now"]["grid_4096"]:
            fail(fails, "a 32-aligned file and a 4096-aligned one share a 4 KiB grid — they must "
                        "not; that is the whole point of the command")
        if dd["layout_to_fix"] != [a]:
            fail(fails, f"dedup says the file to relayout is {dd['layout_to_fix']}, expected [A]")
        rc, o, _ = run_tool(["dedup", a, y])
        if "RELAYOUT UNLOCKS" not in o or "align" not in o:
            fail(fails, f"dedup's human output did not recommend the fix: {o[:240]}")
        rc, o, _ = run_tool(["dedup", a, y, "--quick", "--json"])
        dq = json.loads(o)
        if dq["verified"] or not dq["unverified"] or dq["identical"]:
            fail(fails, f"--quick must compare nothing: verified={dq['verified']}, "
                        f"identical={len(dq['identical'])}, unverified={len(dq['unverified'])}")
        y2 = os.path.join(tmp, "aligned-copy.gguf")
        shutil.copyfile(y, y2)
        rc, o, _ = run_tool(["dedup", y, y2, "--json"])
        dx = json.loads(o)
        if dx["dedupeable_now"]["identical_abs"] != tot or dx["layout_to_fix"]:
            fail(fails, f"dedup on a byte-identical pair: identical_abs {dx['dedupeable_now']['identical_abs']} (want {tot}), to-fix {dx['layout_to_fix']}")
        rc, o, _ = run_tool(["dedup", a, b, "--json"])   # the merge fixtures: 3 dtype clashes
        dm = json.loads(o)
        if dm["only_a"] != 1 or dm["only_b"] != 1 or len(dm["mismatches"]) != 3:
            fail(fails, f"dedup on the A/B merge fixtures: only_a {dm['only_a']}, only_b "
                        f"{dm['only_b']}, mismatches {len(dm['mismatches'])} (expected 1/1/3)")
        if dm["identical"]:
            fail(fails, "dedup called dtype-different tensors identical")
        drep = os.path.join(tmp, "dedup.csv")
        rc, o, e = run_tool(["dedup", a, y, "--report", drep])
        rows = list(csv.DictReader(open(drep)))
        if rc != 0 or len(rows) != len(A.tensors) or "sav_4096" not in rows[0] or "absB" not in rows[0]:
            fail(fails, f"dedup --report CSV: rc {rc}, {len(rows)} rows, cols {list(rows[0]) if rows else '—'}")
        rc, o, e = run_tool(["dedup", a, a])
        if rc == 0 or "same file" not in (o + e):
            fail(fails, f"dedup of a file against itself was not refused: {(o + e)[:160]}")
        rc, o, e = run_tool(["dedup", a, y, "--block", "300"])
        if rc == 0 or "power of two" not in (o + e):
            fail(fails, f"dedup --block 300 was not refused: {(o + e)[:160]}")

        # 14. memory: the whole file is larger than the process may ever hold. 64 MiB payload
        # under a 96 MiB RLIMIT_AS — the sin this tool exists to avoid (open(path).read())
        # turns into an immediate MemoryError instead of a 60 GB swap storm.
        pr = subprocess.run(["which", "prlimit"], capture_output=True)
        if pr.returncode == 0:
            import numpy as np
            from gguf import GGUFWriter
            pat = bytes(range(251))
            n = 64 << 20
            data = (pat * (n // len(pat) + 1))[:n]
            big = os.path.join(tmp, "mem-big.gguf")
            w = GGUFWriter(big, "qwen2")
            w.add_name("mem-big")
            w.add_tensor("big.weight", np.frombuffer(data, dtype=np.float32))
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            big2 = os.path.join(tmp, "mem-big-4096.gguf")
            for step in (["extract", big, big2], ["align", big, "--to", "4096", "--out", big2]):
                p = subprocess.run(["prlimit", "--as=100000000", "--", sys.executable, str(BIN)] + step,
                                   capture_output=True, text=True)
                if p.returncode != 0:
                    fail(fails, f"{step[0]} exceeded a 96 MiB cap on a 64 MiB file (rc "
                                f"{p.returncode}): {(p.stdout + p.stderr)[-260:]}")
            p = subprocess.run(["prlimit", "--as=100000000", "--", sys.executable, str(BIN),
                                "dedup", big, big2, "--json"], capture_output=True, text=True)
            if p.returncode != 0:
                fail(fails, f"dedup exceeded a 96 MiB cap streaming two 64 MiB files: "
                            f"{(p.stdout + p.stderr)[-260:]}")
            try:
                bj = json.loads(p.stdout)
            except json.JSONDecodeError:
                fail(fails, "dedup --json under the cap did not emit parseable JSON")
            else:
                if len(bj["identical"]) != 1 or bj["dedupeable_now"]["identical_abs"]:
                    fail(fails, f"capped dedup of two differently laid out 64 MiB files: "
                                f"{bj['dedupeable_now']}")
            big3 = os.path.join(tmp, "mem-big-4096-copy.gguf")
            shutil.copyfile(big2, big3)
            p = subprocess.run(["prlimit", "--as=100000000", "--", sys.executable, str(BIN),
                                "dedup", big2, big3, "--json"], capture_output=True, text=True)
            if p.returncode != 0:
                fail(fails, f"dedup of identical 64 MiB twins exceeded the cap: "
                            f"{(p.stdout + p.stderr)[-260:]}")
            try:
                bj = json.loads(p.stdout)
            except json.JSONDecodeError:
                fail(fails, "capped twin dedup --json was not parseable")
            else:
                if bj["dedupeable_now"]["identical_abs"] != n:
                    fail(fails, f"capped twin dedup reports identical_abs "
                                f"{bj['dedupeable_now']['identical_abs']}, want {n}")
        else:
            print("  note: prlimit not found — the memory-cap claim of this selftest was skipped")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    if fails:
        print("STALE: gguf-writer selftest failed:")
        for f in fails:
            print("  " + f)
        return 1
    print("OK: extract subset and --each --raw reproduce source bytes bit for bit (verified with "
          "gguf-py as an independent reader); min-of-two merge puts each tensor's bytes in from the "
          "file that is smaller for it, aligned and non-overlapping; per-tensor metadata lists are "
          "filtered to what the output keeps; a custom dtype id survives the copy while gguf-py "
          "refuses the same file; an undersized tensor is refused by name; --dry-run writes nothing; "
          "remote sources read by byte range and build a byte-identical model without dialing out; "
          "align checks declared vs physical alignment, rewrites byte-identically onto 4096 with a "
          "total that matches the file size to the byte, and relabels a 4-byte lie in place without "
          "moving payload; dedup computes the btrfs grid arithmetic (hidden-by-misalignment, "
          "identical-offset exact, dtype-mismatch) and prints the relayout that unlocks it; "
          "extract/align/dedup stream under a 96 MiB rlimit against 64 MiB files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
