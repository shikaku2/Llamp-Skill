#!/usr/bin/env python3
"""Selftest for the llamp `gguf-sections` (the lane's bin/gguf-sections).

Two probes, one per format the tool reads.

GGUF probe — needs a real file on this box (LLAMP_GGUF_SAMPLE / search roots):

  1. byte accounting closes:  24 + kv_cost + ti_bytes + pad_before == data_start
                              data_start + data_region          == size
     (the tool's own rule: "size - accounted = 0"; if a section parser drifts, this breaks)
  2. dtype labels resolve: every dtype number THIS sample carries must print as its ggml.h
     name. The probe holds its own transcription of the enum (the fixture pair is built from
     it), so a moved header or a renumbered enum shows up as a wrong or missing name rather
     than a silent integer. Which dtype a real file happens to hold is the file's business,
     not the claim: asserting one specific dtype would fail when someone replaces the sample
     with a legal file of another type (measured 2026-12-04: a 328 KB F32 control vector landed
     in the search root and failed a hard "must contain BF16" check that the tool itself passed
     cleanly on). The sample is still chosen by size, but with a FLOOR — the smallest file at
     least MIN_SAMPLE big, because these three claims are about a WEIGHT file: one tiny
     non-weight GGUF must not become the only thing the live half of the probe measures
  3. self-compare says the payload is identical, and a file is NOT its own hash of metadata:
     `--compare A A` must report tensor-info AND payload identical.

safetensors probe — synthesizes its own fixtures, so it runs on any box, no download:

  4. accounting closes on a healthy shard, and the numbers are the ones the fixture was
     built with (params, flat tensor bytes, 0 gaps, 0 trailing)
  5. the failure modes the format actually has are reported, not swallowed: a header whose
     last tensor points past the end of the file (half-finished download) must warn; bytes
     left between two tensors must show as gaps; a tensor whose dtype x shape does not match
     the room the header reserves must warn; an unrecognised dtype name must not count as 0
  6. a sharded checkpoint is cross-checked against its index: a mapped-but-absent tensor and
     a wrong metadata.total_size both warn
  7. a GGUF and a safetensors file refuse to be compared; a checkpoint dir hashes one digest
     per shard plus a combined one
  8. a dir that ships its tokenizer stays readable: config.json's dims survive, and a table over
     FLAT_TABLE entries is reported by its COUNT instead of flattened into --keys / --json —
     including one nested inside a small dict, where a tokenizer.json keeps 151k tokens

  9. --same-tensors on a synthesized GGUF pair: the four cases a cross-quant comparison has
     (identical / differing-with-position / same name at another dims-dtype-room / one-sided),
     and a checkpoint dir refused
  10. the ggml.h search picks the FRESHEST header even when stale checkouts outnumber it — the
     regression probe for the per-pattern candidate cap that dropped a box's live llama.cpp
     tree and printed Q2_0 as a bare `type42`
  11. a control-vector GGUF (cvector-generator's output) is accounted like any other file and
     NAMED as what it is: `kind:` comes from general.architecture, plus the note that its
     tensors are direction.<layer> F32 directions read by --control-vector, not weights

Probes 1-3 need a real .gguf; probes 4-11 build their own fixtures and always run.

Exit codes: 0 ok | 1 probe FAILED (the llamp is STALE, do not trust it) | 2 NO SAMPLE (skipped,
loudly - a pass is never claimed for a probe that did not run).

Env overrides: GGUF_SECTIONS=<path to the tool>, LLAMP_GGUF_SAMPLE=<path to any .gguf>.
"""
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

# the lane's own copy when present (a clone probes its own checkout), else PATH.
# GGUF_SECTIONS=<path> overrides.
_LANE = str(Path(__file__).resolve().parent.parent / "bin" / "gguf-sections")
TOOL = os.environ.get("GGUF_SECTIONS") or (_LANE if os.path.isfile(_LANE) else "gguf-sections")
SAMPLE = os.environ.get("LLAMP_GGUF_SAMPLE", "")


# The live half of the probe asserts things that are only interesting about a WEIGHT file:
# enough tensors to carry a dtype label, and a payload big enough that `--compare A A` streams
# something real. Taking the SMALLEST .gguf gets that backwards — a legal 328 KB control vector
# (measured 2026-12-04) out-smalls every quant sitting next to it, and would then be the only
# thing the live claims measure. So the rule is the smallest file AT LEAST MIN_SAMPLE: big
# enough to be weights, and still the SMALLEST such file, so the live half stays a second of
# work (the account reads only headers; `--compare A A` streams the payload, which on this box
# means 37 MB, not a 90 GB checkpoint dir). Nothing in the roots reaching the floor is a real
# state, so the smallest is used anyway — with the size and the shortfall printed, so a reader
# sees what was actually measured instead of inferring it from a filename.
MIN_SAMPLE = 10 * 1024 * 1024


def find_sample() -> tuple:
    """(path, size, reached_floor) for the live GGUF to probe; () when the box has none.

    LLAMP_GGUF_SAMPLE=<path> pins the file outright — the escape hatch for a box whose roots
    hold only tiny, or only enormous, GGUFs; its size still decides `reached_floor`.
    LLAMP_GGUF_ROOTS (colon-separated) REPLACES the defaults below: they are only where GGUFs
    tend to sit on a box that has any, and a peer's roots are their own. A miss is honest: the
    probe reports NO SAMPLE and exits 2, which `selftest` shows as skipped, never as passed.
    """
    if SAMPLE and os.path.exists(SAMPLE):
        try:
            s = os.path.getsize(SAMPLE)
        except OSError:
            return ()
        return SAMPLE, s, s >= MIN_SAMPLE
    env_roots = [r for r in os.environ.get("LLAMP_GGUF_ROOTS", "").split(":") if r]
    roots = env_roots if env_roots else ["/mnt/nvme/models", os.path.expanduser("~/models")]
    smallest = floored = None
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                if f.endswith(".gguf"):
                    p = os.path.join(dirpath, f)
                    try:
                        s = os.path.getsize(p)
                    except OSError:
                        continue
                    if smallest is None or s < smallest[1]:
                        smallest = (p, s)
                    if s >= MIN_SAMPLE and (floored is None or s < floored[1]):
                        floored = (p, s)
    pick = floored or smallest
    return (pick[0], pick[1], floored is not None) if pick else ()


def run(args: list) -> subprocess.CompletedProcess:
    return subprocess.run([TOOL] + args, capture_output=True, text=True, timeout=240)


def numbers(text: str) -> dict:
    out = {}
    for line in text.splitlines():
        m = re.match(r"^\s*(\w+)\s+(-?[0-9]+)\s*$", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def build_st(path: str, plan: list, data_len: int, extra_meta: dict = None) -> None:
    """Write one safetensors file from a plan.

    plan: [(name, dtype, shape, from, to)] — written as the header says, so a plan can lie on
    purpose (a `to` past the end, a gap between entries, a size that does not match dtype x
    shape). The bytes themselves are contentless: this probe is about the accountant.
    """
    hdr = {name: dict(dtype=dt, shape=list(sh), data_offsets=[frm, to])
           for name, dt, sh, frm, to in plan}
    if extra_meta:
        hdr["__metadata__"] = extra_meta
    blob = json.dumps(hdr, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        f.write(bytes(max(0, data_len)))


def warns(text: str) -> str:
    """Only the WARN lines. Checking the whole report would let a fixture's own directory name
    satisfy a message check (a directory called `truncated` proves nothing)."""
    return "\n".join(l for l in text.splitlines() if "WARN" in l)


def st_probe(tmp: str) -> tuple:
    """Returns (fails, notes). Synthesized fixtures, so it always runs."""
    fails, notes = [], []

    # ---- healthy single shard: every number here is known ahead of time
    d = os.path.join(tmp, "healthy")
    os.makedirs(d)
    #  F32 [2,2]=16 | BF16 [3,4]=24 | I64 [5]=40  -> 80 B of data, 21 elements
    build_st(os.path.join(d, "model.safetensors"),
             [("a.w", "F32", [2, 2], 0, 16), ("b.w", "BF16", [3, 4], 16, 40),
              ("c.w", "I64", [5], 40, 80)], 80, {"format": "pt"})
    n = numbers(run([d]).stdout)
    if n.get("data_start", -1) + n.get("data_region", -1) != n.get("size", -2):
        fails.append(f"safetensors accounting: data_start {n.get('data_start')} + data_region "
                     f"{n.get('data_region')} != size {n.get('size')}")
    if n.get("n_tensors") != 3:
        fails.append(f"safetensors n_tensors: {n.get('n_tensors')} != 3")
    rep = run([d]).stdout
    if "size - accounted = 0" not in rep:
        fails.append("safetensors report did not print `size - accounted = 0`")
    j = json.loads(run(["--json", d]).stdout)
    for key, want in (("n_tensors", 3), ("params", 21), ("data_region", 80), ("flat_sum", 80),
                      ("gaps", 0), ("trailing", 0), ("n_bad_size", 0)):
        if j.get(key) != want:
            fails.append(f"safetensors --json {key} = {j.get(key)} != {want}")
    if j.get("format", "").startswith("safetensors") is False:
        fails.append(f"safetensors --json format = {j.get('format')!r}")
    if j.get("accounted") != j.get("size"):
        fails.append("safetensors --json accounted != size")
    md = run(["--keys", d, "metadata", "format"]).stdout
    if "__metadata__.format = pt" not in md:
        fails.append(f"safetensors --keys did not surface the header's __metadata__: {md[:120]}")

    # ---- truncated download: the header ends c.w at 80 B, the file only gives 60
    d2 = os.path.join(tmp, "truncated")
    os.makedirs(d2)
    build_st(os.path.join(d2, "model.safetensors"),
             [("a.w", "F32", [2, 2], 0, 16), ("c.w", "I64", [5], 40, 80)], 60)
    rep = run([d2]).stdout
    if "truncated download" not in warns(rep):
        fails.append("a header pointing past the end of the file was not reported in a WARN line")
    if "size - accounted = 0" not in rep:
        fails.append("truncated-shard accounting no longer closes at region level")

    # ---- gaps + a size that does not match dtype x shape + an unknown dtype name
    d3 = os.path.join(tmp, "sloppy")
    os.makedirs(d3)
    build_st(os.path.join(d3, "model.safetensors"),
             [("a.w", "F32", [2, 2], 0, 16),          # fine
              ("b.w", "BF16", [3, 4], 20, 44),        # 4 B gap before it; 24 B room for 24 B
              ("d.w", "F32", [2, 2], 44, 56),         # 16 B claimed by shape, 12 B reserved
              ("e.w", "F8_CUSTOM", [10], 56, 66)], 66)   # dtype this reader does not size
    j = json.loads(run(["--json", d3]).stdout)
    w3 = warns(run([d3]).stdout)
    if "16 B but the header reserves 12 B" not in w3:
        fails.append("a tensor whose dtype x shape does not match its reserved room was not warned")
    if j.get("gaps") != 4:
        fails.append(f"gaps between tensors: reported {j.get('gaps')} != the 4 B left in the fixture")
    if j.get("n_bad_size") != 1:
        fails.append(f"dtype x shape vs reserved room: flagged {j.get('n_bad_size')} != 1")
    if j.get("n_quantized") != 1:
        fails.append(f"unknown dtype name counted as {j.get('n_quantized')} != 1 unknown")
    if j.get("known_sizes") is not False:
        fails.append("known_sizes was still true with an unrecognised dtype name")

    # ---- sharded checkpoint vs its index
    d4 = os.path.join(tmp, "sharded")
    os.makedirs(d4)
    build_st(os.path.join(d4, "model-00001-of-00002.safetensors"),
             [("a.w", "F32", [4, 4], 0, 64)], 64)
    build_st(os.path.join(d4, "model-00002-of-00002.safetensors"),
             [("b.w", "BF16", [2, 2], 0, 8)], 8)
    json.dump({"metadata": {"total_size": 999999},
               "weight_map": {"a.w": "model-00001-of-00002.safetensors",
                              "ghost.w": "model-00002-of-00002.safetensors"}},
              open(os.path.join(d4, "model.safetensors.index.json"), "w"))
    w4 = warns(run([d4]).stdout)
    if "no shard" not in w4:
        fails.append("index maps a tensor (ghost.w) that is in no shard: not warned")
    if "b.w" not in w4:
        fails.append("a tensor present in a shard but not mapped by the index (b.w): not warned")
    if "total_size" not in w4:
        fails.append("index metadata.total_size disagrees with the headers: not warned")
    j = json.loads(run(["--json", d4]).stdout)
    if j.get("n_tensors") != 2 or j.get("params") != 20:
        fails.append(f"checkpoint dir totals: {j.get('n_tensors')} tensors / {j.get('params')} "
                     f"params != 2 / 20")
    if len(j.get("shards") or []) != 2:
        fails.append(f"checkpoint dir --json lists {len(j.get('shards') or [])} shards != 2")

    # ---- --json drops the tensor table past 1000 tensors, and --with-tensors forces it back
    # (train_cost_model.py reads the table, so it depends on the flag, not the default)
    d5 = os.path.join(tmp, "many")
    os.makedirs(d5)
    build_st(os.path.join(d5, "model.safetensors"),
             [(f"t{i}.w", "U8", [1], i, i + 1) for i in range(1005)], 1005)
    j5 = json.loads(run(["--json", d5]).stdout)
    if not isinstance(j5.get("tensor_info"), str):
        fails.append(f"--json on a 1005-tensor file still inlined the table ({type(j5.get('tensor_info'))})")
    j5f = json.loads(run(["--json", d5, "--with-tensors"]).stdout)
    if not isinstance(j5f.get("tensor_info"), dict) or len(j5f["tensor_info"]) != 1005:
        fails.append(f"--json --with-tensors gave {j5f.get('tensor_info')!r:.80} != 1005 tensors")
    # the flag in front of the path must work too: silently dropping it prints the "omitted"
    # string, and a script that asked for the table believes it got one
    j5g = json.loads(run(["--json", "--with-tensors", d5]).stdout)
    if not isinstance(j5g.get("tensor_info"), dict) or len(j5g["tensor_info"]) != 1005:
        fails.append(f"--json --with-tensors before the path gave {j5g.get('tensor_info')!r:.80} "
                     "!= 1005 tensors: the flag was ignored rather than honoured")

    # ---- --groups rolls tensors up by part
    out = run(["--groups", d4]).stdout
    if "a.w" not in out or "tensors" not in out:
        fails.append(f"--groups did not report the groups: {out[:120]}")

    # ---- --sha: one digest per shard, plus a combined one
    out = run(["--sha", d4]).stdout
    digests = [ln.split()[0] for ln in out.splitlines() if re.match(r"^[0-9a-f]{64}", ln)]
    if len(digests) != 3:
        fails.append(f"--sha on a checkpoint dir gave {len(digests)} digests != 2 shards + combined")

    # ---- a GGUF and a safetensors file are not comparable
    gguf_min = os.path.join(tmp, "empty.gguf")
    with open(gguf_min, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQq", 3, 0, 0))
    r = run(["--compare", os.path.join(d, "model.safetensors"), gguf_min])
    if r.returncode == 0 or "cannot compare" not in (r.stdout + r.stderr):
        fails.append("--compare across formats did not refuse")

    # ---- a checkpoint dir that ships its tokenizer: the dims stay readable, and a big table is
    # answered by its COUNT instead of flattening into --keys and --json — including a table that
    # sits *inside* a small dict, which is how a BPE tokenizer.json hides 151k tokens and 151k
    # merge pairs under `model`, and why a cap that only looks at top-level dicts misses it.
    d6 = os.path.join(tmp, "with_tokenizer")
    os.makedirs(d6)
    build_st(os.path.join(d6, "model.safetensors"), [("a.w", "F32", [2, 2], 0, 16)], 16)
    json.dump({"vocab_size": 4, "hidden_size": 8, "num_hidden_layers": 2},
              open(os.path.join(d6, "config.json"), "w"))
    json.dump({f"tok{i}": i for i in range(300)}, open(os.path.join(d6, "vocab.json"), "w"))
    json.dump({"version": "1.0",
               "model": {"type": "BPE", "dropout": None,
                         "vocab": {f"tok{i}": i for i in range(300)},
                         "merges": ["a b"] * 300},
               "added_tokens": [{"id": 1, "content": "<s>", "special": True} for _ in range(9)]},
              open(os.path.join(d6, "tokenizer.json"), "w"))
    md = run(["--keys", d6]).stdout
    if "hidden_size = 8" not in md:
        fails.append("config.json dims vanished from --keys once tables shared the dir")
    if "vocab = 300 entries" not in md:
        fails.append("a 300-entry vocab.json was not reported by its count")
    if "model.vocab = 300 entries" not in md:
        fails.append("the 300-entry vocab INSIDE tokenizer.json's model dict was not named "
                     "with its count: the walk did not descend to the table")
    if "model.merges = 300 entries" not in md:
        fails.append("a 300-entry list inside a small dict was not reported by its count")
    if "model.type = BPE" not in md:
        fails.append("descending into a dict lost the small values next to its table")
    if md.count("\n") > 20:
        fails.append(f"--keys emitted {md.count(chr(10))} lines on a dir holding two 300-entry "
                     "tables: the cap is not holding")
    js = run(["--json", d6]).stdout
    j6 = json.loads(js)
    if len(j6.get("kv_values") or {}) > 20:
        fails.append(f"--json carries {len(j6.get('kv_values') or {})} metadata entries: a table "
                     "was flattened into the dump anyway")
    if len(js) > 20000:
        fails.append(f"--json is {len(js):,} bytes on a fixture with two 300-entry tables: "
                     "the tables were embedded whole rather than counted")

    notes.append("safetensors fixtures: healthy, truncated, sloppy (gaps + size mismatch + "
                 "unknown dtype), sharded-with-index, one shipping vocab.json + tokenizer.json "
                 "tables; every failure mode reported, both tables answered by count")
    return fails, notes


def build_gguf(path: str, plan: list, kv: list = ()) -> None:
    """Write a minimal GGUF v3 from a tensor plan: [(name, dims, dtype_int, payload_bytes)].

    kv is ((key, kind, value), …) with kind "s" (string) or "i" (int32); a control vector is
    only recognisable from its `general.architecture` KV, so the KV side has to be writable.
    With kv empty, n_kv = 0 (these probes are about the tensor side) and offsets are contiguous
    and payload-relative, which is how a real GGUF lays them out too — the accountant treats a
    tensor's room as the gap to the next start, so a plan with exact gaps needs no padding
    between tensors, only the alignment pad before the data region.
    """
    def s(x: str) -> bytes:
        return struct.pack("<Q", len(x)) + x.encode()

    kvb = b""
    for key, kind, val in kv:
        if kind == "s":
            kvb += s(key) + struct.pack("<I", 8) + s(val)
        else:
            kvb += s(key) + struct.pack("<I", 4) + struct.pack("<i", val)
    infos, payloads, off = b"", b"", 0
    for name, dims, dt, blob in plan:
        # GGUF strings are u64 length + bytes; tensor info is
        # name | n_dims:u32 | dims:u64[n_dims] | type:u32 | offset:u64
        infos += s(name)
        infos += struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", dt) + struct.pack("<Q", off)
        payloads += blob
        off += len(blob)
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(plan)) + struct.pack("<Q", len(kv))
    pad = (-len(head) - len(kvb) - len(infos)) % 32
    with open(path, "wb") as f:
        f.write(head + kvb + infos + b"\0" * pad + payloads)


# enum ggml_type as llama.cpp numbers it (ggml/include/ggml.h): retired numbers 4 and 5 stay
# missing, and the fixture pair is built from this list so the probe needs no llama.cpp.
_GGML_NAMES = [
    (0, "F32"), (1, "F16"), (2, "Q4_0"), (3, "Q4_1"), (6, "Q5_0"), (7, "Q5_1"), (8, "Q8_0"),
    (9, "Q8_1"), (10, "Q2_K"), (11, "Q3_K"), (12, "Q4_K"), (13, "Q5_K"), (14, "Q6_K"),
    (15, "Q8_K"), (16, "IQ2_XXS"), (17, "IQ2_XS"), (18, "IQ3_XXS"), (19, "IQ1_S"),
    (20, "IQ4_NL"), (21, "IQ3_S"), (22, "IQ2_S"), (23, "IQ4_XS"), (24, "I8"), (25, "I16"),
    (26, "I32"), (27, "I64"), (28, "F64"), (29, "IQ1_M"), (30, "BF16"), (34, "TQ1_0"),
    (35, "TQ2_0"), (39, "MXFP4"), (40, "NVFP4"), (41, "Q1_0"), (42, "Q2_0"), (43, "F8_E4M3"),
]


def enum_text(pairs) -> str:
    """One `enum ggml_type {…}` with exactly these entries."""
    body = "\n".join(f"    GGML_TYPE_{n} = {i}," for i, n in pairs)
    top = max(i for i, _ in pairs) + 1
    return f"enum ggml_type {{\n{body}\n    GGML_TYPE_COUNT = {top},\n}};\n"


# The fresh fixture header is deliberately BIGGER than any real one (the PROBE entries are
# synthetic padding for the "most entries wins" rule). That is what makes the probe box-safe:
# if some system header on some box beats it, that header has more enum entries than llama.cpp
# had in 2026-11, and a header that new names 42 Q2_0 itself — so a pass is a pass either way.
ENUM_FULL = enum_text(_GGML_NAMES + [(44 + i, f"PROBE{i}") for i in range(7)])
ENUM_STALE = enum_text([p for p in _GGML_NAMES if p[0] < 41])


def synth_gguf_probe(tmp: str) -> tuple:
    """Returns (fails, notes). Synthesized GGUFs, so this half runs on any box.

    Two things a real model file proved but only on a box that has one:

      9.  --same-tensors classifies the four cases a cross-quant comparison has — identical,
          differing (with where), same name at a different dims/dtype/room, and one-sided —
          and refuses a checkpoint dir instead of summing per-shard data_starts.
      10. the ggml.h search still picks the FRESHEST header when stale checkouts outnumber it.
          Regression probe for the cap bug measured 2026-12-02: with HOME pointed at a fixture
          holding five stale `llama.cpp-*` copies and one newer tree, a per-pattern `[:4]`
          kept the four alphabetically-first stale headers, dropped the fresh one, and a
          dtype-42 tensor printed as a bare `type42` on a box whose real header names it Q2_0.
    """
    fails, notes = [], []

    # ---- 9. --same-tensors over a matched / mismatched / one-sided fixture pair
    a_path = os.path.join(tmp, "pairA.gguf")
    b_path = os.path.join(tmp, "pairB.gguf")
    body = bytes(range(16))
    build_gguf(a_path, [("a.w", [4], 0, body),                       # identical
                        ("b.w", [4], 0, body),                       # differs at byte 5
                        ("c.w", [4], 0, body),                       # B gives it dims [2,2]
                        ("d.w", [2], 30, bytes(range(4)))])          # BF16, identical
    bad = bytearray(body)
    bad[5] ^= 0xFF
    build_gguf(b_path, [("a.w", [4], 0, body),
                        ("b.w", [4], 0, bad),
                        ("c.w", [2, 2], 0, body),
                        ("d.w", [2], 30, bytes(range(4))),
                        ("e.w", [1], 0, bytes(range(4)))])           # only in B
    r = run(["--same-tensors", a_path, b_path])
    out = r.stdout + r.stderr
    if r.returncode != 0:
        fails.append(f"--same-tensors rc={r.returncode}: {out[:200]}")
    for want in ("identical 2 (20 B read)", "differ 1 (16 B)",
                 "same name, dims/dtype/room differ : 1",
                 "present in one file only : A 0  B 1",
                 "first difference at byte 5"):
        if want not in out:
            fails.append(f"--same-tensors did not report {want!r}: {out[:300]}")
    for name, sect in (("b.w", "differing"), ("c.w", "different dims"), ("e.w", "B only")):
        if name not in out or sect not in out:
            fails.append(f"--same-tensors did not list {name} under {sect}")
    st_dir = os.path.join(tmp, "stpair")
    os.makedirs(st_dir)
    build_st(os.path.join(st_dir, "model.safetensors"),
             [("a.w", "F32", [2, 2], 0, 16)], 16)
    r = run(["--same-tensors", st_dir, a_path])
    if r.returncode == 0 or "checkpoint dir" not in (r.stdout + r.stderr):
        fails.append("--same-tensors on a checkpoint dir did not refuse with a clear message")

    # ---- 10. freshest-header choice, with HOME overridden so the fixture controls the search
    fake_home = os.path.join(tmp, "home")
    for i in "abcde":
        d = os.path.join(fake_home, "backup", f"llama.cpp-{i}", "ggml", "include")
        os.makedirs(d)
        open(os.path.join(d, "ggml.h"), "w").write(ENUM_STALE)
    d = os.path.join(fake_home, "newer", "llama.cpp", "ggml", "include")
    os.makedirs(d)
    open(os.path.join(d, "ggml.h"), "w").write(ENUM_FULL)
    q2 = os.path.join(tmp, "q2.gguf")
    build_gguf(q2, [("t.w", [8], 42, bytes(18))])       # 42 = Q2_0 in the fresh header
    env = dict(os.environ)
    env["HOME"] = fake_home
    for k in ("GGUF_SECTIONS_GGML_H", "LLAMA_CPP_DIR"):
        env.pop(k, None)
    r = subprocess.run([TOOL, "--tensors", q2], capture_output=True, text=True,
                       timeout=240, env=env)
    out = r.stdout + r.stderr
    if r.returncode != 0:
        fails.append(f"--tensors on the dtype-42 fixture rc={r.returncode}: {out[:200]}")
    elif "Q2_0" not in out:
        fails.append("the freshest ggml.h in the fixture was not chosen: dtype 42 printed "
                     f"unresolved ({out.strip().splitlines()[-1][:120] if out.strip() else ''}). "
                     "A per-pattern candidate cap is the usual cause.")
    # ---- 11. a control-vector GGUF is accounted like one and NAMED as one
    # cvector-generator writes general.architecture=controlvector + controlvector.layer_count
    # + .model_hint, and one F32 1-D `direction.<layer>` tensor per layer. The byte accountant
    # reads it correctly already; what a caller needs is to be TOLD, so 328 KB of per-layer
    # directions is not mistaken for a small quantized model.
    cv_kv = [("general.architecture", "s", "controlvector"),
             ("controlvector.model_hint", "s", "probench"),
             ("controlvector.layer_count", "i", 3)]
    cv_plan = [(f"direction.{i}", [64], 0, bytes(256)) for i in (1, 2, 3)]
    cv_path = os.path.join(tmp, "cvec.gguf")
    build_gguf(cv_path, cv_plan, cv_kv)
    r = run([cv_path])
    out = r.stdout + r.stderr
    if r.returncode != 0:
        fails.append(f"account on the control-vector fixture rc={r.returncode}: {out[:200]}")
    else:
        nums = numbers(out)
        lhs = 24 + nums.get("kv_cost", 0) + nums.get("ti_bytes", 0) + nums.get("pad_before", 0)
        if "control vector" not in out:
            fails.append("the control-vector fixture was not reported as a control vector: "
                         f"{out.splitlines()[:4]}")
        if "not a weight file" not in out:
            fails.append("the control-vector note did not say what the file is FOR "
                         "(direction.<layer> tensors, --control-vector)")
        if lhs != nums.get("data_start") or nums.get("data_start", 0) + nums.get("data_region", 0) != nums.get("size", 0):
            fails.append(f"accounting does not close on the control-vector fixture "
                         f"({lhs} vs data_start {nums.get('data_start')}, size {nums.get('size')})")
    r = run(["--keys", cv_path])
    for key, _k, _v in cv_kv:
        if key not in r.stdout:
            fails.append(f"--keys lost {key} on the control-vector fixture: {r.stdout[:200]}")
    r = run(["--tensors", cv_path])
    if r.returncode != 0 or sum(1 for n in cv_plan if n[0] in r.stdout) != len(cv_plan):
        fails.append("--tensors did not list every direction.* tensor on the control-vector fixture")
    if "kind" in run([a_path]).stdout:
        fails.append("a fixture with no general.architecture grew a `kind` line out of nothing")
    notes.append("GGUF fixtures: --same-tensors classified identical/differing/mismatched/"
                 "one-sided and located the first differing byte; five stale ggml.h copies "
                 "plus one fresh tree still resolved dtype 42 as Q2_0")
    notes.append("plus a control-vector fixture (KV + 3 direction.* F32 tensors): accounted, "
                 "named as a control vector and not a weight file, its 3 KV keys readable")
    return fails, notes


def main() -> int:
    fails = []
    if shutil.which(TOOL) is None and not os.path.isabs(TOOL):
        print(f"FAIL: tool not found on PATH: {TOOL}")
        return 1

    # the safetensors probe carries its own fixtures: it always runs, so a stale safetensors
    # side is reported STALE even on a box with no GGUF at all.
    tmp = tempfile.mkdtemp(prefix="gguf-sections-selftest-")
    try:
        st_fails, st_notes = st_probe(tmp)
        gg_fails, gg_notes = synth_gguf_probe(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if st_fails:
        print("STALE: gguf-sections safetensors probe failed:")
        for f in st_fails:
            print("  " + f)
        return 1
    if gg_fails:
        print("STALE: gguf-sections synthesized-GGUF probe failed:")
        for f in gg_fails:
            print("  " + f)
        return 1
    for n in st_notes + gg_notes:
        print(n)

    found = find_sample()
    if not found:
        print("NO SAMPLE: no .gguf found to probe \u2013 the GGUF half is skipped, NOT passed. "
              "Set LLAMP_GGUF_SAMPLE=<path> or fix the search roots. "
              "(The safetensors half did pass.)")
        return 2
    sample, sample_size, floored = found
    print(f"sample: {sample}  ({sample_size:,} B"
          + ("" if floored else f", under the {MIN_SAMPLE // 1048576} MiB floor: the roots hold "
                               "no weight-sized GGUF, so the smallest was used") + ")")

    r = run([sample])
    if r.returncode != 0:
        print(f"FAIL: section account rc={r.returncode}: {r.stderr.strip()[:200]}")
        return 1
    nums = numbers(r.stdout)
    need = ("size", "kv_cost", "ti_bytes", "pad_before", "data_start", "data_region", "n_tensors")
    missing = [k for k in need if k not in nums]
    if missing:
        print(f"FAIL: output shape changed, no numbers for: {', '.join(missing)}")
        return 1
    lhs = 24 + nums["kv_cost"] + nums["ti_bytes"] + nums["pad_before"]
    if lhs != nums["data_start"]:
        fails.append(f"accounting: 24+{nums['kv_cost']}+{nums['ti_bytes']}+{nums['pad_before']}"
                     f" = {lhs} != data_start {nums['data_start']}")
    if nums["data_start"] + nums["data_region"] != nums["size"]:
        fails.append(f"accounting: data_start {nums['data_start']} + data_region {nums['data_region']}"
                     f" != size {nums['size']}")
    if nums["n_tensors"] <= 0:
        fails.append(f"n_tensors = {nums['n_tensors']}")
    if nums["size"] != sample_size:
        fails.append(f"the account says size {nums['size']} for {sample}, but os.path.getsize says "
                     f"{sample_size}: the probe would be naming one file and measuring another")

    r2 = run(["--tensors", sample])
    if r2.returncode != 0:
        fails.append(f"--tensors rc={r2.returncode}: {r2.stderr.strip()[:160]}")
    else:
        # Sample-agnostic on purpose: every dtype this file carries must appear as a name from
        # the probe's own transcription of ggml.h, which this probe maintains independently of
        # the bin's table. An unresolved number (`type42`) or a wrong name fails here.
        want = {n for _i, n in _GGML_NAMES}
        labels = set(re.findall(r"\b(?:F\d+|I\d+|Q\d+[A-Za-z0-9_]*|IQ[0-9A-Z_]+|BF16|TQ\d_\d"
                                r"|MXFP4|NVFP4|F8_E4M3)\b", r2.stdout))
        if not labels:
            fails.append(f"--tensors printed no dtype label on {Path(sample).name}: the enum "
                         f"lookup resolved nothing (unresolved numbers print as `typeN`)")
        else:
            bad = labels - want
            if bad:
                fails.append("--tensors printed dtype names not in ggml.h's enum: "
                             + ", ".join(sorted(bad)))
            summary = set()
            for ln in r.stdout.splitlines():
                m = re.match(r"^\s*dtypes\s+(.*)$", ln)
                if m:
                    summary = set(m.group(1).split())
                    break
            if summary and summary != labels:
                fails.append(f"the dtypes summary {sorted(summary)} disagrees with the per-tensor "
                             f"labels {sorted(labels)}")

    r3 = run(["--compare", sample, sample])
    if r3.returncode != 0:
        fails.append(f"--compare rc={r3.returncode}: {r3.stderr.strip()[:160]}")
    elif "tensor payload identical: True" not in r3.stdout:
        fails.append("--compare A A did not report an identical payload")

    if fails:
        print("STALE: gguf-sections GGUF probe failed:")
        for f in fails:
            print("  " + f)
        return 1
    print(f"OK: safetensors fixtures closed and their failure modes reported; GGUF accounting "
          f"closes on {nums['size']} B, {nums['n_tensors']} tensors, payload {nums['data_region']} B, "
          f"dtype labels resolve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
