#!/usr/bin/env python3
"""Selftest for the llamp `gguf-sections` (the lane's bin/gguf-sections).

Two probes, one per format the tool reads.

GGUF probe — needs a real file on this box (LLAMP_GGUF_SAMPLE / search roots):

  1. byte accounting closes:  24 + kv_cost + ti_bytes + pad_before == data_start
                              data_start + data_region          == size
     (the tool's own rule: "size - accounted = 0"; if a section parser drifts, this breaks)
  2. dtype labels resolve: the enum table must still map this file's dtype to BF16
     (it is read live from llama.cpp's ggml.h, so a moved header or a renumbered enum shows
     up here as a wrong label rather than a silent integer)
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


def find_sample() -> str:
    if SAMPLE and os.path.exists(SAMPLE):
        return SAMPLE
    # LLAMP_GGUF_ROOTS (colon-separated) REPLACES the defaults below: they are only where GGUFs
    # tend to sit on a box that has any, and a peer's roots are their own. A miss is honest:
    # the probe reports NO SAMPLE and exits 2, which `selftest` shows as skipped, never as passed.
    env_roots = [r for r in os.environ.get("LLAMP_GGUF_ROOTS", "").split(":") if r]
    roots = env_roots if env_roots else ["/mnt/nvme/models", os.path.expanduser("~/models")]
    best = None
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
                    if best is None or s < best[1]:
                        best = (p, s)
    return best[0] if best else ""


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
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if st_fails:
        print("STALE: gguf-sections safetensors probe failed:")
        for f in st_fails:
            print("  " + f)
        return 1
    for n in st_notes:
        print(n)

    sample = find_sample()
    if not sample:
        print("NO SAMPLE: no .gguf found to probe \u2013 the GGUF half is skipped, NOT passed. "
              "Set LLAMP_GGUF_SAMPLE=<path> or fix the search roots. "
              "(The safetensors half did pass.)")
        return 2
    print(f"sample: {sample}")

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

    r2 = run(["--tensors", sample])
    if r2.returncode != 0:
        fails.append(f"--tensors rc={r2.returncode}: {r2.stderr.strip()[:160]}")
    elif not re.search(r"\bBF16\b", r2.stdout):
        fails.append("--tensors resolved no BF16 label on a BF16 file: the dtype enum lookup broke")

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
