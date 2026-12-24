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
     cleanly on). The sample is still chosen by size, but inside a WINDOW: because these three
     claims are about a WEIGHT file, one tiny non-weight GGUF must not become the only thing the
     live half measures, and neither must a 90 GB checkpoint whose payload `--compare A A` would
     have to stream
  3. --compare on real files: a file against itself says the payload is identical, and when both
     pinned test models are cached it compares the PAIR — the same 288-wide llama architecture at
     q4_0 and at q8_0 — and must report tensor-info False, payload False, and exactly the
     +7,593,984 B the two files really differ by. A self-compare proves the tool calls identical
     files identical; the pair proves it separates two real files by the right amount.

 3b. when the sample IS one of the pinned test models, every number the ladder measured with it is
     asserted: tensor count, KV count and cost, tensor-info bytes, data_start, data_region, the dtype
     set and general.architecture. A hub edit that moved one of them is a different file, and the
     honest response is a FAIL naming which number moved.

hub-token probe (probe 6, in-process, no fixture and no socket) — the gated-repo surface: HF_TOKEN
  beats the CLI cache file, the token is attached to hub hosts only and dropped on the CDN hop a
  `resolve/main` redirect names, and a 401 answered without a token says "asked anonymously" instead
  of calling the repo gated. urllib forwards Authorization across a redirect (measured on 3.14), so
  following the hops by hand is what keeps the token on the hub.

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
     a checkpoint dir refused, and the differing tensor's first difference printed as the ABSOLUTE
     @file byte in EACH file — cross-checked against the @file --tensors prints for that same
     tensor, because two files whose headers differ hold the same tensor at different bytes
  10. the ggml.h search picks the FRESHEST header even when stale checkouts outnumber it — the
     regression probe for the per-pattern candidate cap that dropped a box's live llama.cpp
     tree and printed Q2_0 as a bare `type42`
  11. a control-vector GGUF (cvector-generator's output) is accounted like any other file and
     NAMED as what it is: `kind:` comes from general.architecture, plus the note that its
     tensors are direction.<layer> F32 directions read by --control-vector, not weights

 12. (opt-in: LLAMP_GGUF_LIVE_TEST=1) the remote claims, pinned to numbers measured 2026-12-04: a
     weight file read over HTTP byte ranges gives the SAME account as a local copy; it gets there
     from about 1 MiB of a 19-27 MB file; the hub's published whole-file sha256 is the pinned digest,
     so a local file and a remote one are proved identical with nothing downloaded; and two different
     files report that difference with the payload line printing NOT MEASURED instead of guessing
     False from bytes that were never transferred. Without the flag the section prints NOT MEASURED
     and is not counted as a pass.

 13. --block-sizes on a synthesized GGUF whose quant block sizes come from a FIXTURE ggml.c +
     ggml-common.h pair pinned with GGUF_SECTIONS_GGML_SRC, so the claim is about this repo's C
     reader and not about whichever llama.cpp a box happens to have: the three block sizes are read
     (Q4_0 18 B per 32 elements, Q8_0 34/32, IQ3_S 110/256 — llama.cpp's real numbers, transcribed
     here, including a #define whose body names another); the account closes tensor by tensor on
     exact tensors; 18 B of real padding on a padded tensor is MEASURED, not folded away; a tensor
     the geometry cannot explain is NAMED and the account says it does NOT close; and with no
     readable source the mode prints the bytes per element the file proves plus the candidate
     geometries they allow, and invents no elements per block.

Probes 1-3 need a real .gguf. The ladder is: an in-window file in the search roots, then the pinned
ggml-org test model already cached and re-hashed (no socket), then that model fetched, then - only if
the cache was empty and the fetch failed - the best local file whatever its size, flagged.
Probes 4-11 and 13 build their own fixtures and always run. Probe 12 dials out only when opted in.

Exit codes: 0 ok | 1 probe FAILED (the llamp is STALE, do not trust it) | 2 NO SAMPLE (skipped,
loudly - a pass is never claimed for a probe that did not run).

Env overrides: GGUF_SECTIONS=<path to the tool>; LLAMP_GGUF_SAMPLE=<path to any .gguf> pins the
sample; LLAMP_GGUF_ROOTS=<colon-separated dirs> replaces the search roots;
LLAMP_GGUF_CACHE_DIR=<dir> is where the test model is cached (read at startup);
LLAMP_GGUF_FETCH=0 forbids the fetch, so the probe never opens a socket; LLAMP_GGUF_LIVE_TEST=1
opts in to probe 12, the only claims that dial out for information rather than for a sample.
"""
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

# the lane's own copy when present (a clone probes its own checkout), else PATH.
# GGUF_SECTIONS=<path> overrides.
_LANE = str(Path(__file__).resolve().parent.parent / "bin" / "gguf-sections")
TOOL = os.environ.get("GGUF_SECTIONS") or (_LANE if os.path.isfile(_LANE) else "gguf-sections")
SAMPLE = os.environ.get("LLAMP_GGUF_SAMPLE", "")


# The live claims are about a WEIGHT FILE, so the sample is picked by a WINDOW, not a preference:
#   under MIN_SAMPLE  - a control vector, a vocab-only file, a stub. Legal files, wrong subject:
#                       one of them out-smalls every quant in a model directory (measured
#                       2026-12-04) and would then be the only thing the live half measures.
#   over MAX_SAMPLE   - a checkpoint. The account stays cheap (headers only) but `--compare A A`
#                       streams the payload, so probing one costs minutes and tens of gigabytes.
MIN_SAMPLE = 10 * 1024 * 1024
MAX_SAMPLE = 10 * 1024 * 1024 * 1024

# Outside the window the probe reaches for samples it can name EXACTLY: ggml-org's own tiny-llamas
# test models, both measured 2026-12-04 by fetching each once and reading it with this tool.
# TWO on purpose: they are the same 288-wide llama architecture at two quantisations, which is the
# cheapest real pair a `--compare` can be shown working on — identical 57 tensor names, identical
# KV cost and tensor-info size, and the only differences are dtypes, the payload and the total
# (+7,593,984 B). One file can only ever be compared with itself.
TEST_MODELS = (
    dict(name="stories15M-q4_0.gguf",
         url="https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories15M-q4_0.gguf",
         sha256="6151b1929d7f5aa3385d9ddef3393e55587c0a55de661562322bc51dfda93a04",
         bytes=19_077_344, tensors=57, n_kv=20, kind="llama", dtypes="F32, Q4_0, Q8_0",
         kv_cost=723_777, ti_bytes=3_334, data_start=727_136, data_region=18_350_208),
    dict(name="stories15M-q8_0.gguf",
         url="https://huggingface.co/ggml-org/tiny-llamas/resolve/main/stories15M-q8_0.gguf",
         sha256="2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6",
         bytes=26_671_328, tensors=57, n_kv=20, kind="llama", dtypes="F32, Q8_0",
         kv_cost=723_777, ti_bytes=3_334, data_start=727_136, data_region=25_944_192),
)
TEST_MODEL_SHA256 = TEST_MODELS[0]["sha256"]      # named for callers that want the pinned digest
TEST_MODEL_BYTES = TEST_MODELS[0]["bytes"]        # of the first model, which is the usual sample
# $HOME-relative on purpose: a public lane may not name one machine's path. LLAMP_GGUF_CACHE_DIR
# moves it, and like every other knob here it is read at startup.
CACHE_DIR = os.environ.get("LLAMP_GGUF_CACHE_DIR") or os.path.join(os.path.expanduser("~"),
                                                                  ".cache", "llamp", "gguf-sections")


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get(url: str, dest: str) -> bool:
    """stdlib urllib into a caller-named file, kept one call wide so the ladder gets tested with a
    fake: no test in this lane opens a socket. False on any failure, saying which kind.

    The download is the PROBE's runtime behaviour, not a test's: it happens once, into a cache,
    and a box that cannot reach the hub degrades to NO SAMPLE rather than a guess.
    """
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as out:
            shutil.copyfileobj(r, out, 1 << 20)
        return True
    except Exception as exc:                      # offline, DNS, proxy, 404, captive portal
        print(f"fetch failed: {type(exc).__name__}: {exc}")
        return False


def usable(path: str, model: dict) -> bool:
    try:
        return os.path.getsize(path) == model["bytes"] and sha256_of(path) == model["sha256"]
    except OSError:
        return False


def cached_test_model(model: dict, cache: str = None) -> tuple:
    """(path, size, whence) if the pinned model is already on disk AND hashes right; () otherwise.
    Opens no socket, so it is a step a test can exercise."""
    path = os.path.join(cache or CACHE_DIR, model["name"])
    if not os.path.exists(path):
        return ()
    if usable(path, model):
        return path, os.path.getsize(path), "cached test model, sha256 verified"
    print(f"REJECTING the cached {model['name']}: it is not sha256 {model['sha256']}, re-fetching")
    os.remove(path)
    return ()


def fetch_test_model(model: dict, fetch=_http_get, cache: str = None) -> tuple:
    """Download the pinned model into the cache and rename it only after the digest matches.

    The download is the PROBE's runtime behaviour, not a test's: it happens once, and a box that
    cannot reach the hub degrades to a smaller local file or NO SAMPLE rather than a guess.
    `fetch` is a parameter so the ladder and the digest check get exercised with a fake: no test in
    this lane opens a socket. LLAMP_GGUF_FETCH=0 forbids the fetch outright.
    """
    directory = cache or CACHE_DIR
    path = os.path.join(directory, model["name"])
    part = path + ".part"
    if os.environ.get("LLAMP_GGUF_FETCH", "") == "0":
        return ()
    try:
        os.makedirs(directory, exist_ok=True)
    except OSError as exc:
        print(f"cannot write the sample cache {directory}: {exc}")
        return ()
    if not fetch(model["url"], part) or not usable(part, model):
        if os.path.exists(part):
            print(f"REJECTING the fetched {model['name']}: it is not "
                  f"sha256 {model['sha256']} ({model['bytes']:,} B)")
            os.remove(part)
        return ()
    os.replace(part, path)
    return path, os.path.getsize(path), "fetched the test model, sha256 verified"


def test_model(model: dict = None, fetch=_http_get, cache: str = None) -> tuple:
    """(path, size, whence) for one pinned ggml-org test model: the cached copy if it hashes, else
    a verified download, else (). `model` is a TEST_MODELS entry."""
    model = model or TEST_MODELS[0]
    return cached_test_model(model, cache) or fetch_test_model(model, fetch, cache)


def find_sample(fetch=_http_get, cache: str = None) -> tuple:
    """(path, size, in_window, whence) for the GGUF the live claims measure; () when there is none.

    LLAMP_GGUF_SAMPLE=<path> pins the file outright and is never second-guessed, though its size is
    still reported honestly. LLAMP_GGUF_ROOTS (colon-separated) REPLACES the default roots: they are
    only where GGUFs tend to sit on a box that has any, and a peer's roots are their own. The ladder
    is: an in-window local file, then the pinned test model already cached and verified (no socket),
    then that model fetched, then — only when the cache was empty and the fetch was refused or
    failed — the best local file whatever its size, flagged. Measuring something with the shortfall
    named beats measuring nothing; a box with neither is a miss, reported NO SAMPLE and exit 2,
    never a pass.

    `fetch` and `cache` pass through to the test-model steps: they are how the ladder and the digest
    check are exercised by a test with no socket and no real download.
    """
    if SAMPLE and os.path.exists(SAMPLE):
        try:
            s = os.path.getsize(SAMPLE)
        except OSError:
            return ()
        return SAMPLE, s, MIN_SAMPLE <= s < MAX_SAMPLE, "pinned by LLAMP_GGUF_SAMPLE"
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
    if floored is not None and floored[1] < MAX_SAMPLE:
        return floored[0], floored[1], True, "searched the local roots"

    # Nothing local fits the window. The live claims are about a WEIGHT file, so the named model
    # comes next - cache first (no socket), then a verified download - and only if neither is
    # available does a small or giant local file get used, with the shortfall in its own line.
    if smallest is None:
        why = "no .gguf in the roots"
    elif floored is not None:
        why = f"every .gguf in the roots is at least {floored[1]:,} B, over the " \
              f"{MAX_SAMPLE // 1073741824} GiB ceiling"
    else:
        why = f"the largest .gguf in the roots is {smallest[1]:,} B, under the " \
              f"{MIN_SAMPLE // 1048576} MiB floor"
    got = test_model(None, fetch, cache)
    if got:
        return got[0], got[1], True, f"{got[2]} ({why})"
    if smallest is not None:
        return smallest[0], smallest[1], False, "local, outside the size window"
    return ()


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
                 "first difference at tensor byte 5"):
        if want not in out:
            fails.append(f"--same-tensors did not report {want!r}: {out[:300]}")
    for name, sect in (("b.w", "differing"), ("c.w", "different dims"), ("e.w", "B only")):
        if name not in out or sect not in out:
            fails.append(f"--same-tensors did not list {name} under {sect}")

    # 9b. the first difference is printed as an ABSOLUTE @file byte in each file, in the same
    #     coordinate system --tensors prints as @file. The two fixtures have different headers (B
    #     carries a fifth tensor and a 2-D c.w), so their payloads start at different bytes: an
    #     offset relative to each file's own data region would print the same number twice.
    def file_at(text: str, name: str):
        for ln in text.splitlines():
            parts = ln.split()
            if parts and parts[0] == name:
                return int(parts[-1].replace(",", ""))
        return None

    at_a = file_at(run(["--tensors", a_path]).stdout, "b.w")
    at_b = file_at(run(["--tensors", b_path]).stdout, "b.w")
    m = re.search(r"first difference at tensor byte 5\s+->\s+@A ([\d,]+) \(0x[0-9a-f]+\)  "
                  r"@B ([\d,]+) \(0x[0-9a-f]+\)   A byte 0x05 vs B byte 0xfa", out)
    if not m:
        fails.append(f"--same-tensors did not print the first difference as absolute @A/@B bytes "
                     f"with the two byte values: {out[:400]}")
    elif at_a is None or at_b is None:
        fails.append("--tensors did not print an @file byte for b.w on both fixtures")
    else:
        abs_a, abs_b = (int(g.replace(",", "")) for g in m.groups())
        if (abs_a, abs_b) != (at_a + 5, at_b + 5):
            fails.append(f"--same-tensors named @A {abs_a} @B {abs_b} but --tensors puts b.w at "
                         f"@file {at_a} / {at_b}, so the byte it names is not seekable")
        if abs_a == abs_b:
            fails.append(f"--same-tensors printed the SAME absolute byte ({abs_a}) for two files "
                         "whose payloads start at different bytes: it is printing each file's own "
                         "data-relative offset, which is not seekable in the other one")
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
                 "one-sided and located the first differing byte as an absolute @file byte in "
                 "each file (matching what --tensors prints for that tensor); five stale ggml.h "
                 "copies plus one fresh tree still resolved dtype 42 as Q2_0")
    notes.append("plus a control-vector fixture (KV + 3 direction.* F32 tensors): accounted, "
                 "named as a control vector and not a weight file, its 3 KV keys readable")
    return fails, notes


# ---------------------------------------------------------------- 13. quant block geometry
#
# ggml.c's type_traits table and ggml-common.h's static_asserts, transcribed as a FIXTURE pair so
# the parser is what gets probed rather than whichever llama.cpp a box happens to have. The numbers
# below are llama.cpp's real ones (measured 2026-12-05 against a 2026-11 checkout): Q4_0 18 B per 32
# elements, Q8_0 34 B per 32, IQ3_S 110 B per 256. `QK_N_SCALE` is there to prove the resolver
# handles a #define whose body names another #define, which ggml-common.h really does write.
FAKE_COMMON_H = """
#define QK4_0 32
#define QK8_0 32
#define QK_K 256
#define QK_N_SCALE QK_K/64
typedef struct { ggml_half d; uint8_t qs[QK4_0 / 2]; } block_q4_0;
static_assert(sizeof(block_q4_0) == sizeof(ggml_half) + QK4_0/2, "wrong q4_0 block size/padding");
typedef struct { ggml_half d; uint8_t qs[QK8_0]; } block_q8_0;
static_assert(sizeof(block_q8_0) == sizeof(ggml_half) + QK8_0, "wrong q8_0 block size/padding");
typedef struct { ggml_half d; uint8_t qs[13*(QK_K/32)]; uint8_t scales[QK_N_SCALE]; } block_iq3_s;
static_assert(sizeof(block_iq3_s) == sizeof(ggml_half) + 13*(QK_K/32) + QK_N_SCALE,
              "wrong iq3_s block size/padding");
"""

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
    [GGML_TYPE_COUNT] = {
        .type_size                = 0,
        .blck_size                = 0,
    },
};
"""

# name -> (dtype int, elements, room the file gives it). Room is written as the payload bytes, so a
# fixture can hand a tensor MORE than its packed blocks (alignment padding) or LESS (a misfit).
BLOCK_PLAN = [("a.w", 2, 128, 72),      # Q4_0:   4 blocks x 18 B, exactly full
              ("b.w", 8, 64, 68),       # Q8_0:   2 blocks x 34 B
              ("c.w", 21, 256, 110),    # IQ3_S:  1 block x 110 B
              ("d.w", 0, 8, 32)]        # F32:    flat, 4 B/element


def block_probe(tmp: str) -> tuple:
    """Returns (fails, notes). `--block-sizes` on fixtures this probe wrote, with the geometry
    source pinned to a fixture pair, so the claim holds on a box with no llama.cpp at all.

      13. block geometry comes from the source and is then TESTED against the file: the mode reads
          elements-per-block out of ggml.c's type_traits and the block's byte size out of
          ggml-common.h's static_assert, and closes the account tensor by tensor — predicted packed
          blocks + alignment padding = the payload region. A tensor the geometry cannot explain is
          NAMED with its numbers instead of being smoothed over. Where no source is readable the
          mode prints what the file proves (bytes per element) plus the candidate geometries those
          bytes allow, and invents no elements-per-block.
    """
    fails, notes = [], []
    src = os.path.join(tmp, "ggmlsrc", "ggml")
    os.makedirs(os.path.join(src, "src"))
    open(os.path.join(src, "src", "ggml.c"), "w").write(FAKE_C)
    open(os.path.join(src, "src", "ggml-common.h"), "w").write(FAKE_COMMON_H)

    env = dict(os.environ)
    env["GGUF_SECTIONS_GGML_SRC"] = os.path.join(src, "src")
    for k in ("GGUF_SECTIONS_GGML_H", "LLAMA_CPP_DIR"):
        env.pop(k, None)

    def sized(name, dt, ne, room):
        # dims chosen so the element count is exact: 128 -> [4,32], 64 -> [8,8], 256 -> [4,64]
        dims = {128: [4, 32], 64: [8, 8], 256: [4, 64], 8: [8]}[ne]
        return (name, dims, dt, bytes(room))

    def block_run(path, e=None):
        return subprocess.run([TOOL, "--block-sizes", path], capture_output=True, text=True,
                              timeout=240, env=e or env)

    # ---- 13a. the exact file: every tensor is exactly its packed blocks, the account closes, and
    #           the three block sizes are the fixture's (which are llama.cpp's real ones)
    exact = os.path.join(tmp, "blocks-exact.gguf")
    build_gguf(exact, [sized(n, dt, ne, room) for n, dt, ne, room in BLOCK_PLAN])
    r = block_run(exact)
    out = r.stdout + r.stderr
    if r.returncode != 0:
        fails.append(f"--block-sizes rc={r.returncode}: {out[:300]}")
    else:
        for want in ("elems/block", "block B", "the account closes"):
            if want not in out:
                fails.append(f"--block-sizes did not print {want!r}: {out[:400]}")
        for dt, e, b in (("Q4_0", "32", "18"), ("Q8_0", "32", "34"), ("IQ3_S", "256", "110")):
            row = next((ln for ln in out.splitlines() if ln.strip().startswith(dt)), "")
            if not row or e not in row or b not in row:
                fails.append(f"--block-sizes did not read {dt} as {e} elems / {b} B from the "
                             f"fixture source: {row!r} (source: {env['GGUF_SECTIONS_GGML_SRC']})")
        if os.path.join(tmp, "ggmlsrc", "ggml", "src") not in out:
            fails.append("--block-sizes did not name which source directory it read, so a reader "
                         "cannot tell a fixture from a stale checkout")
        want_pred = 72 + 68 + 110 + 32          # the fixture's own packed blocks, by hand
        m = re.search(r"predicted packed blocks\s+([\d,]+) B", out)
        if not m or int(m.group(1).replace(",", "")) != want_pred:
            fails.append(f"--block-sizes predicted {m.group(1) if m else 'nothing'} B of packed "
                         f"blocks; the fixture's tensors hold {want_pred} B")
        m = re.search(r"alignment padding \(room minus predicted\)\s+([\d,]+) B", out)
        if not m or int(m.group(1).replace(",", "")) != 0:
            fails.append("a file whose tensors are exactly their packed blocks reported "
                         f"{m.group(1) if m else 'no'} B of padding")
    r = subprocess.run([TOOL, "--json", exact], capture_output=True, text=True, timeout=240, env=env)
    try:
        data = json.loads(r.stdout)
    except ValueError:
        fails.append(f"--json did not parse: {r.stdout[:200]}")
        data = {}
    if data:
        bg = data.get("block_geometry") or {}
        if not bg:
            fails.append("--json carries no block_geometry section")
        else:
            q4 = (bg.get("dtypes") or {}).get("Q4_0") or {}
            if (q4.get("elems_per_block"), q4.get("block_bytes")) != (32, 18):
                fails.append(f"--json block_geometry says {q4.get('elems_per_block')} elems / "
                             f"{q4.get('block_bytes')} B for Q4_0, the fixture says 32 / 18")
            if not (bg.get("totals") or {}).get("account_closes"):
                fails.append("--json says the account does not close on a geometry-exact fixture")

    # ---- 13b. padding measured, not assumed: one Q4_0 tensor given 90 B (72 packed + 18 of gap)
    padded = os.path.join(tmp, "blocks-padded.gguf")
    build_gguf(padded, [sized(n, dt, ne, room) for n, dt, ne, room in BLOCK_PLAN]
               + [sized("e.w", 2, 128, 90)])
    r = block_run(padded)
    out = r.stdout + r.stderr
    if "the largest single-tensor pad is 18 B" not in out:
        fails.append("a tensor given 18 B more than its packed blocks was not reported as 18 B of "
                     "alignment padding")
    if "the account closes" not in out:
        fails.append("the padded fixture did not close: predicted + measured padding must equal "
                     "the payload region even when a tensor carries real padding")

    # ---- 13c. a tensor the geometry CANNOT explain is named, and the account says so out loud
    bad = os.path.join(tmp, "blocks-misfit.gguf")
    build_gguf(bad, [sized("a.w", 2, 128, 70)] +
               [sized(n, dt, ne, room) for n, dt, ne, room in BLOCK_PLAN[1:]])
    r = block_run(bad)
    out = r.stdout + r.stderr
    for want in ("does NOT close", "do not fit 32 elems / 18 B", "the file and the source"):
        if want not in out:
            fails.append(f"a 70 B Q4_0 tensor (geometry wants 72 B) was not reported as "
                         f"{want!r}: {out[:400]}")

    # ---- 13d. no source on the box: the mode reports what the file proves and refuses to invent
    #           an elements-per-block. HOME moves as well because the fallback search walks it.
    empty_src = os.path.join(tmp, "no-ggml"); os.makedirs(empty_src)
    empty_home = os.path.join(tmp, "no-home"); os.makedirs(empty_home)
    env2 = dict(env)
    env2["GGUF_SECTIONS_GGML_SRC"] = empty_src
    env2["HOME"] = empty_home
    r = block_run(exact, env2)
    out = r.stdout + r.stderr
    for want in ("no llama.cpp source on this box", "NOT RESOLVED here",
                 "No number is invented for them here"):
        if want not in out:
            fails.append(f"with no readable ggml source --block-sizes did not print {want!r}: "
                         f"{out[:400]}")
    if "32 elems/18 B" in out:
        fails.append("--block-sizes printed 32 elems/18 B for a dtype whose source it could not "
                     "read: that number came from somewhere, and not from this file's bytes")
    if "which the geometries" not in out:
        fails.append("the unresolved dtype got no candidate geometries: byte counts do allow a "
                     "short list of them, and printing it is the honest half of the answer")

    notes.append("--block-sizes read Q4_0 32 elems/18 B, Q8_0 32/34 and IQ3_S 256/110 from a "
                 "fixture ggml.c + ggml-common.h pair (a #define naming another #define "
                 "included), closed the account on three exact tensors, measured 18 B of padding "
                 "on a fourth, named the one tensor the geometry could not explain, and with no "
                 "source readable printed candidates instead of inventing a block size")
    return fails, notes


def model_named(path: str):
    """The TEST_MODELS entry whose filename this is, or None. When the ladder supplied a pinned
    model, the numbers that model was measured with apply to it and are asserted below."""
    base = os.path.basename(path)
    for m in TEST_MODELS:
        if m["name"] == base:
            return m
    return None


def pinned_numbers(m: dict) -> dict:
    """The report's keys mapped to the numbers this TEST_MODELS entry was measured with on
    2026-12-04. `size` is what the report calls the file and TEST_MODELS calls `bytes`."""
    return dict(size=m["bytes"], n_tensors=m["tensors"], n_kv=m["n_kv"], kv_cost=m["kv_cost"],
                ti_bytes=m["ti_bytes"], data_start=m["data_start"], data_region=m["data_region"])


def dtypes_line(text: str) -> str:
    for ln in text.splitlines():
        m = re.match(r"^\s*dtypes\s+(.*)$", ln)
        if m:
            return m.group(1).strip()
    return ""


def bytes_read_line(text: str):
    """(fetched, total) from the report's `bytes read 1,114,112 of 19,077,344` line, or None."""
    m = re.search(r"bytes read\s+([\d,]+) of ([\d,]+)", text)
    if not m:
        return None
    return int(m.group(1).replace(",", "")), int(m.group(2).replace(",", ""))


def remote_claims() -> tuple:
    """Returns (fails, notes). The same weight file measured twice: once from a cached copy and once
    over HTTP byte ranges. Called only when LLAMP_GGUF_LIVE_TEST=1, since these are the claims that
    dial out for INFORMATION rather than for a sample.

    The claims, each pinned to a number measured 2026-12-04:
      1. a remote account equals the local one, tensor for tensor and byte for byte;
      2. it gets there from ~1 MiB of a 19-27 MB file, because the GGUF's whole layout is one
         contiguous prefix and the payload stays on the server;
      3. the hub's published whole-file sha256 is the pinned digest, so a local file and a remote
         one can be proved identical with nothing downloaded;
      4. two files that are NOT the same say so, and the payload line prints NOT MEASURED instead of
         guessing False from bytes that were never transferred.
    """
    fails, notes, paths = [], [], {}
    for m in TEST_MODELS:
        got = test_model(m)
        if not got:
            fails.append(f"the remote claims need a local {m['name']} to compare against and could "
                         "not obtain one")
            continue
        paths[m["name"]] = got[0]
        r = run([m["url"]])
        out = (r.stdout or "") + (r.stderr or "")
        if r.returncode != 0:
            fails.append(f"remote {m['name']}: account rc={r.returncode}: {out[:200]}")
            continue
        n = numbers(out)
        for key, want in pinned_numbers(m).items():
            if n.get(key) != want:
                fails.append(f"remote {m['name']}: {key} = {n.get(key)} != the pinned {want}. The "
                             "local read of the same file still gets the pinned number, so it is the "
                             "range reads or the hub's copy that changed")
        got_dts = dtypes_line(out)
        if got_dts != m["dtypes"]:
            fails.append(f"remote {m['name']}: dtypes {got_dts!r} != the pinned {m['dtypes']!r}")
        if m["sha256"] not in out:
            fails.append(f"remote {m['name']}: the hub's published sha256 is not the pinned "
                         f"{m['sha256']} — the file behind that URL is not the file measured "
                         "2026-12-04")
        br = bytes_read_line(out)
        if br is None:
            fails.append(f"remote {m['name']}: no `bytes read N of M` line, so the report does not "
                         "say how much it transferred")
        else:
            fetched, total = br
            if total != m["bytes"]:
                fails.append(f"remote {m['name']}: the hub states {total:,} B, pinned {m['bytes']:,} B")
            if fetched >= total:
                fails.append(f"remote {m['name']}: read {fetched:,} of {total:,} B, i.e. the whole "
                             "file. Byte-range reading exists to avoid that")
            if fetched > 2 << 20:
                fails.append(f"remote {m['name']}: read {fetched:,} B of {total:,} B. The prefix that "
                             "holds a GGUF's layout is small; this read did not stay small")
            notes.append(f"remote {m['name']}: accounted from {fetched:,} B of {total:,} B "
                         f"({100 * fetched // total}% pulled by byte range), and every number matches "
                         "the local file")

    q4, q8 = TEST_MODELS[0], TEST_MODELS[1]
    if q4["name"] not in paths:
        return fails, notes

    out = run(["--compare", paths[q4["name"]], q4["url"]]).stdout
    for want in ("tensor-info identical (names+dims+dtype+offsets): True",
                 "tensor payload identical: NOT MEASURED",
                 "whole-file sha256 identical: True",
                 "equal whole-file digests"):
        if want not in out:
            fails.append(f"local-vs-remote compare of the SAME file did not print {want!r}: "
                         f"{out[:400]}")
    notes.append("--compare local q4_0 vs the same file by URL: proved byte-identical from the "
                 "hub's published whole-file sha256 with nothing downloaded, and the payload line "
                 "printed NOT MEASURED rather than guessing")

    out = run(["--compare", paths[q4["name"]], q8["url"]]).stdout
    for want in ("tensor-info identical (names+dims+dtype+offsets): False",
                 "tensor payload identical: NOT MEASURED",
                 "whole-file sha256 identical: False",
                 "size difference: +7593984 B"):
        if want not in out:
            fails.append(f"local q4_0 vs remote q8_0 did not print {want!r}: {out[:400]}")
    notes.append("--compare local q4_0 vs remote q8_0: same 57 tensor names, +7,593,984 B, and the "
                 "payload verdict NOT MEASURED because those 25,944,192 B were deliberately left on "
                 "the server")
    return fails, notes


def hub_token_claims(tool: str) -> tuple:
    """Probe 6: the hub-token surface, in-process and without dialing out.

    The claims are about who gets the token and what the tool says when the hub refuses:
      1. HF_TOKEN wins over the CLI cache file, and a cache file is used when the env is empty;
      2. the token is attached to hub hosts only (huggingface.co, hf.co), never to the signed CDN
         URL a `resolve/main` redirect names;
      3. across a redirect hop the Authorization key is dropped and every other header survives;
      4. a 401 answered without a token says "asked anonymously" and refuses to call the repo
         gated (measured 2026-12-23: HF answers 401 anonymously for gated, private AND nonexistent
         repos; the 404 only arrives with a token); with a token it names the terms/`hf auth whoami`;
      5. the reason hop_headers exists at all: urllib forwards the caller's Authorization header
         across a redirect. If a future Python stops doing that, that is a NOTE, not a failure.
    """
    import importlib.util
    from importlib.machinery import SourceFileLoader
    from urllib.request import HTTPRedirectHandler

    fails, notes = [], []
    try:
        spec = importlib.util.spec_from_loader("gs_hub", SourceFileLoader("gs_hub", tool))
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    except Exception as exc:                                        # noqa: BLE001
        return [f"cannot import {tool} to read the hub-token surface: {exc!r}"], notes

    # 1. precedence
    if m.hub_token({"HF_TOKEN": " tok "}) != ("tok", "HF_TOKEN"):
        fails.append("hub_token(HF_TOKEN) did not return the trimmed token from HF_TOKEN")
    real_home = os.environ.get("HOME")
    try:
        os.environ["HOME"] = os.path.join(tempfile.mkdtemp(prefix="gs-nohome-"), "missing")
        if m.hub_token({}) != ("", ""):
            fails.append("hub_token with no HF_TOKEN and no cache file found a token anyway")
        if real_home:
            os.environ["HOME"] = real_home
            tok, src = m.hub_token({})
            notes.append(f"hub_token read {len(tok)} chars from {src!r}" if tok
                         else "no HF_TOKEN and no ~/.cache/huggingface/token on this box: the tool "
                              "asks the hub anonymously and says so")
    finally:
        if real_home:
            os.environ["HOME"] = real_home

    # 2. host gate
    hub = ("https://huggingface.co/unsloth/x/resolve/main/a.gguf", "https://hf.co/a/b/resolve/main/x",
           "https://HuggingFace.CO:443/a/b", "https://www.huggingface.co/a/b")
    cdn = ("https://cdn-lfs.hf.co/repos/aa/bb", "https://cdn-lfs-us-1.hf.co/x/y",
           "https://huggingface.co.example.com/a/b", "https://example.com/huggingface.co",
           "file:///tmp/a.gguf", "")
    for u in hub:
        if not m.is_hub_url(u):
            fails.append(f"is_hub_url said no for the hub host in {u!r}")
        if m.hub_headers(u, "T") != {"Authorization": "Bearer T"}:
            fails.append(f"hub_headers dropped the token on hub URL {u!r}")
    for u in cdn:
        if m.is_hub_url(u):
            fails.append(f"is_hub_url said yes for a non-hub host in {u!r}")
        if m.hub_headers(u, "T"):
            fails.append(f"hub_headers put a token on non-hub URL {u!r}")
    if m.hub_headers(hub[0], ""):
        fails.append("hub_headers invented an Authorization header with no token")

    # 3. one hop of the chain
    base = {"Authorization": "Bearer T", "Range": "bytes=0-15", "X-Keep": "1"}
    on = m.hop_headers(base, "https://huggingface.co/a/b/resolve/main/x.gguf")
    off = m.hop_headers(base, "https://cdn-lfs.hf.co/repos/aa/bb")
    if on.get("Authorization") != "Bearer T" or on.get("Range") != "bytes=0-15":
        fails.append(f"hop_headers on the hub hop is {on!r}; token and Range must survive")
    if "Authorization" in off or off.get("Range") != "bytes=0-15" or off.get("X-Keep") != "1":
        fails.append(f"hop_headers on a CDN hop is {off!r}; the token must be dropped, the rest kept")

    # 4. what a refusal says
    anon = m.refused("u", 401, "Unauthorized", False)
    tokd = m.refused("u", 401, "Unauthorized", True)
    if "asked anonymously" not in anon or "gated" not in anon:
        fails.append(f"a 401 answered anonymously reads {anon!r}; it must say the ask was anonymous")
    if "hf auth" not in tokd or "asked anonymously" in tokd:
        fails.append(f"a 401 with a token reads {tokd!r}; it must name the terms and hf auth whoami")
    if "no such repo/file" not in m.refused("u", 404, "Not Found", True):
        fails.append("a 404 with a token does not say the repo/file does not exist")
    if "gated" not in m.refused("u", 403, "Forbidden", True):
        fails.append("a 403 does not name the gated terms")

    # 5. urllib really does forward the header, which is why hop_headers exists
    req = urllib.request.Request("https://huggingface.co/a/b",
                                headers={"Authorization": "Bearer T"})
    try:
        new = HTTPRedirectHandler().redirect_request(req, None, 302, "Found",
                                                     {"location": "https://cdn-lfs.hf.co/x"},
                                                     "https://cdn-lfs.hf.co/x")
        fwd = bool(new is not None and new.get_header("Authorization") == "Bearer T")
    except Exception as exc:                                        # noqa: BLE001
        fwd, exc_note = False, repr(exc)
    notes.append("urllib forwards Authorization across a redirect (measured on Python %d.%d): the "
                 "tool follows hops by hand, so the hub token never reaches the CDN"
                 % sys.version_info[:2] if fwd else
                 "Python %d.%d did not forward Authorization across a redirect (%s): hop_headers is "
                 "then belt-and-braces, not the only thing keeping the token on the hub"
                 % (sys.version_info[:2], exc_note))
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
        blk_fails, blk_notes = block_probe(tmp)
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
    if blk_fails:
        print("STALE: gguf-sections block-geometry probe failed:")
        for f in blk_fails:
            print("  " + f)
        return 1
    for n in st_notes + gg_notes + blk_notes:
        print(n)

    found = find_sample()
    if not found:
        print("NO SAMPLE: no .gguf found to probe \u2013 the GGUF half is skipped, NOT passed. "
              "Set LLAMP_GGUF_SAMPLE=<path> or LLAMP_GGUF_ROOTS=…, or let the probe fetch its "
              "named test model (LLAMP_GGUF_FETCH=0 forbids that). (The safetensors half did pass.)")
        return 2
    sample, sample_size, in_window, whence = found
    print(f"sample: {sample}  ({sample_size:,} B, {whence}"
          + ("" if in_window else f" \u2013 outside the {MIN_SAMPLE // 1048576} MiB .. "
                                  f"{MAX_SAMPLE // 1073741824} GiB window, and the named test "
                                  "model could not be fetched") + ")")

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
                m2 = re.match(r"^\s*dtypes\s+(.*)$", ln)
                if m2:
                    # the summary is a comma-separated list ("F32, Q4_0, Q8_0"); the per-tensor
                    # labels are bare names. Comparing them without stripping the separators failed
                    # on the first multi-dtype sample the probe ever measured (2026-12-04).
                    summary = {tok.strip(",") for tok in m2.group(1).split() if tok.strip(",")}
                    break
            if summary and summary != labels:
                fails.append(f"the dtypes summary {sorted(summary)} disagrees with the per-tensor "
                             f"labels {sorted(labels)}")

    # 3b. --compare on two real files when the pinned pair is cached. A self-compare only proves the
    #     tool calls identical files identical; the pair proves it separates two real files by the
    #     exact amount they differ.
    m0, m1 = cached_test_model(TEST_MODELS[0]), cached_test_model(TEST_MODELS[1])
    pair = bool(m0 and m1)
    a, b = (m0[0], m1[0]) if pair else (sample, sample)
    print(f"compare: {os.path.basename(a)} vs {os.path.basename(b)} "
          + ("(the pinned pair, both cached and sha256-verified)" if pair else "(self-compared)"))
    r3 = run(["--compare", a, b])
    if r3.returncode != 0:
        fails.append(f"--compare rc={r3.returncode}: {r3.stderr.strip()[:160]}")
    elif pair:
        # measured 2026-12-04 on the pinned pair: the same 288-wide llama at q4_0 and q8_0. Same 57
        # tensor names, same 723,777 B of KV, same 3334 B of tensor-info, so everything the tool
        # separates is dtype and payload: 26,671,328 - 19,077,344 = +7,593,984 B.
        for want in ("tensor-info identical (names+dims+dtype+offsets): False",
                     "tensor payload identical: False", "size difference: +7593984 B",
                     "shape/dtype differs:"):
            if want not in r3.stdout:
                fails.append(f"--compare {TEST_MODELS[0]['name']} vs {TEST_MODELS[1]['name']} did "
                             f"not report {want!r}: {r3.stdout[:400]}")
    elif "tensor payload identical: True" not in r3.stdout:
        fails.append("--compare A A did not report an identical payload")

    # 4. when the sample IS one of the pinned test models, its measured numbers are pinned here too.
    #    A hub edit that changed the tensor count, the dtype set or the payload size is a DIFFERENT
    #    file, and the honest response is a FAIL that says which number moved.
    m = model_named(sample)
    if m:
        for key, want in pinned_numbers(m).items():
            if key == "size":
                continue                      # the sample-size cross-check above already covers it
            if nums.get(key) != want:
                fails.append(f"{m['name']}: {key} = {nums.get(key)} != the pinned {want}")
        got = dtypes_line(r.stdout)
        if got != m["dtypes"]:
            fails.append(f"{m['name']}: dtypes {got!r} != the pinned {m['dtypes']!r}")
        if f"kind          {m['kind']}" not in r.stdout:
            fails.append(f"{m['name']}: no `kind {m['kind']}` line, so general.architecture is "
                         "missing or changed and a different llama.cpp loader would read this file")

    # 5. the remote claims, opt-in: the same weight file read over HTTP byte ranges, and a local
    #    file proved identical to a remote one without transferring either payload. Opt-in because
    #    these are the only claims here that dial out for information rather than for a sample, and
    #    no unit test in this lane opens a socket either.
    if os.environ.get("LLAMP_GGUF_LIVE_TEST") == "1":
        rf, rn = remote_claims()
        fails += rf
        for line in rn:
            print(line)
    else:
        print("remote claims NOT MEASURED \u2014 opt in with LLAMP_GGUF_LIVE_TEST=1. The sample ladder "
              "may download a test model to have something to measure; reading a weight file by byte "
              "range and comparing it against a local copy is a separate claim, and it is not made "
              "silently.")

    # 6. the hub-token surface, always measured: it needs no fixture and opens no socket, and it is
    #    the half of the remote path that decides whether a refusal is explained honestly.
    hf, hn = hub_token_claims(TOOL)
    fails += hf
    for line in hn:
        print(line)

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
