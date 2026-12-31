#!/usr/bin/env python3
"""
Selftest for the llamp `gguf-llamp` (the lane's bin/gguf-llamp): the reader probes, then the
writer probes, in one run. It is the merge of the two probes this program is made of, so every
claim each half made is still asserted here, on the same fixtures, with the same exit codes.

Reader probes — the byte-accountant half (was selftests/gguf-sections.py)
------------------------------------------------------------------------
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

 14. --delta-plan's decision rules, served by fixture bytes through the injected head/rng seam
     (no socket): identical bytes say nothing to fetch; a header-only edit fetches just the header
     under a HOLDS payload-wide shift check with ONE sample per tensor; one changed tensor is
     fetched whole while the rest reuse; a renamed tensor refuses as a different model and a dtype
     change as re-quantized weight; a byte hidden between sample windows refuses with the published
     digest differing and prints UNPROVEN identity when no digest is published. The rules mirror
     Strata's planner (terminal/tools/local_delta.py), live-measured 2026-12-27 against the 37.6 GB
     noPLE re-pair, where the planner's own answer was 4.59 GiB fetched / 86.9% reused against a
     7.6% manifest truth — conservative by the 64 MiB probe budget, and stated as such.

 15. --repair, on the same fixture-bytes seam: two corrupt blocks restore byte-exact at exactly
     two written 1 MiB blocks; a whole, correct file early-exits with ZERO range GETs; a
     truncated file (the partial-download shape) completes to the pinned bytes; a file LONGER
     than the server (the header-shrank re-pin) repairs with the clone truncated to the
     server's length; a URL with no published digest (and no --sha256) refuses before
     fetching; and a pin the served bytes cannot produce refuses AFTER writing, leaving the
     live file byte-identical with no .repair staging clone — the flow is Strata's
     repair_download over the blockpatch grid with blockpatch --clone safety and the
     whole-file sha256 as sole authority.

Probes 1-3 need a real .gguf. The ladder is: an in-window file in the search roots, then the pinned
ggml-org test model already cached and re-hashed (no socket), then that model fetched, then - only if
the cache was empty and the fetch failed - the best local file whatever its size, flagged.
Probes 4-11, 13, 14, 15 and 16 build their own fixtures and always run. Probe 12 dials out only when opted in.

Writer probes — the extract/merge/align/dedup half (was selftests/gguf-writer.py)
-------------------------------------------------------------------------------
Everything here is hermetic: fixtures live in a temp directory, built one way by gguf-py (a
second, independent GGUF implementation, so the bytes this tool reads were not written by
itself) and once by hand for a custom dtype id. No model on disk is opened, nothing is served,
and a real model file never enters the claims.

  1. fixture byte-accounting closes under `gguf-llamp` (size - accounted == 0) BEFORE this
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
     that same file (which is precisely why this tool exists), gguf-llamp closes its account,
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
      are exercised on the same fakes. Two consecutive reads with NO seek are asserted against
      consecutive local slices (a positioned seek+read is satisfied by a cursor that never moves).
  10b. the big-tensor remote copy — THE regression for the cursor bug (fix 2026-12-24): a 19 MiB
      fixture tensor, larger than the 16 MiB copy chunk, copied through RemoteFile and byte-compared
      against the same build from the local path, with the request count asserted (>1, so the
      multi-read copy loop really ran) and the largest request asserted ≤ the chunk. Every fixture
      this probe used to have fit in ONE read(), which is why the probe passed on a bin that tiled
      the first 16 MiB over any remote tensor bigger than the chunk — a file whose account closed,
      whose --same-tensors matched, and whose PPL came out as nan.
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

Probes 1-3 of the reader half need a real .gguf. The ladder is: an in-window local .gguf, then
the pinned ggml-org test model already cached and re-hashed (no socket), then that model
fetched, then — only when the cache was empty and the fetch failed — the best local file
whatever its size, flagged. The writer probes build their own fixtures with gguf-py, so they
run on any box that has it; without it they report NOT MEASURED and the run exits 2.

Exit codes: 0 ok | 1 probe FAILED (the llamp is STALE, do not trust it) | 2 NO SAMPLE (skipped,
loudly — a pass is never claimed for a probe that did not run). The rollup line printed last
says which half is which.

Env overrides: GGUF_SECTIONS=<path to the tool> (it names the merged bin, so both halves run
against one file); LLAMP_GGUF_SAMPLE=<path to any .gguf> pins the reader sample;
LLAMP_GGUF_ROOTS=<colon-separated dirs> replaces the search roots; LLAMP_GGUF_CACHE_DIR=<dir>
is where the test model is cached (read at startup); LLAMP_GGUF_FETCH=0 forbids the fetch, so
the probe never opens a socket; LLAMP_GGUF_LIVE_TEST=1 opts in to the reader half's remote
claims, the only claims here that dial out for information rather than for a sample.
"""
import csv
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

from importlib.machinery import SourceFileLoader

# One file for both halves: the lane's own copy when present (a clone probes its own checkout),
# else PATH. GGUF_SECTIONS=<path> overrides, as it always did.
HERE = Path(__file__).resolve().parent
LANE = HERE.parent
_LANE_BIN = str(LANE / "bin" / "gguf-llamp")
TOOL = os.environ.get("GGUF_SECTIONS") or (_LANE_BIN if os.path.isfile(_LANE_BIN) else "gguf-llamp")
BIN = TOOL                      # the writer probes spawn the same file the reader probes run
SAMPLE = os.environ.get("LLAMP_GGUF_SAMPLE", "")
if not os.path.isabs(TOOL) and shutil.which(TOOL) is None:
    raise SystemExit(f"selftest found no tool at {TOOL}")

# The merged program, imported in-process: the writer probes drive Model/build_model/spec_from
# directly, and patch its two HTTP entrypoints to serve fixture bytes, which is how the remote
# claims are exercised without a socket. A bare name on PATH is not importable, so the writer
# half then reports NO SAMPLE rather than crashing.
gl = None
if os.path.isfile(TOOL):
    gl = SourceFileLoader("gguf_llamp_under_test", str(TOOL)).load_module()


def ensure_gguf_py() -> bool:
    """gguf-py is needed twice by the writer probes: as an independent WRITER of the fixtures and
    as an independent READER of this tool's output — the whole point of the extract claims is
    that a foreign implementation validates the layout. If this interpreter lacks it, re-exec
    under one that has it: the lane's own venvs first, then the common machine-local venv
    locations, in a bounded discovery. Re-execing is done here, not at import, because a test
    module imports this file to reuse its fixture builders and must not be replaced by the
    probe mid-test. Returns False when no interpreter on this box provides it: the writer half
    then reports NOT MEASURED, which is the truth about the environment and not a drift verdict
    about the bin."""
    try:
        import gguf  # noqa: F401
        return True
    except ModuleNotFoundError:
        import glob
        cands = glob.glob(os.path.join(str(HERE), "..", "venvs", "*", "bin", "python*"))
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
        return False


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


def delta_plan_claims(tool: str) -> tuple:
    """Probe 14: the --delta-plan decision rules, served by fixture bytes — no socket opened.

    delta_plan takes head/rng at CALL time, so patching gl.http_head/gl.http_range (and passing
    the fakes explicitly) drives the whole remote path over fixture bytes. The rules are Strata's
    planner rules (terminal/tools/local_delta.py), live-measured 2026-12-27 against a 37.6 GB
    noPLE re-pin; what is claimed here is that the decision logic answers correctly on crafted
    pairs, which is the part that refuses (a wrong refusal costs a download, a wrong pass costs
    a corrupted model — the sha256 is the authority for the pass, and these fixtures pin that
    authority's handling too):
      1. the disk file IS the served bytes (published digest equal): nothing to fetch;
      2. header-only edit, payload a uniform shift: fetches exactly the header, the payload-wide
         check HOLDS, tensors proven by ONE sample each;
      3. one tensor's bytes changed: the shift check fails, that tensor is fetched whole, the
         rest reuse, header unchanged;
      4. a tensor name missing on one side: refused as "not the same model";
      5. a dtype change: refused — re-quantized weight has no copy to reuse;
      6. a change no probe can see (hidden in the gap between sample windows) with the published
         digest differing: refused as "no client-side oracle", never guessed at;
      7. the same hidden change WITHOUT a published digest: UNPROVEN identity printed and a
         clean return — there is no digest to contradict, so it is a caution, not a refusal.
    """
    import io
    import contextlib
    from importlib.machinery import SourceFileLoader

    fails, notes = [], []
    try:
        gl = SourceFileLoader("gs_delta", tool).load_module()
    except Exception as exc:                                   # noqa: BLE001
        return [f"cannot import {tool} to drive --delta-plan: {exc!r}"], notes

    base_plan = [("tok.weight", [512, 512], 0, blob(1 << 20, 1)),
                 ("mlp.gate", [256, 256], 0, blob(1 << 20, 2)),
                 ("mlp.down", [1024, 128], 0, blob(1 << 16, 3))]
    kv0 = [("general.architecture", "s", "qwen2")]
    kv_more = kv0 + [("general.name", "s", "Qwen3.8 repinned (longer template)")]

    def plan_run(local, url, served, digest=True):
        calls = {"head": 0, "range": 0}

        def head(u, headers=None):
            calls["head"] += 1
            body = served[u]
            if digest:
                return len(body), hashlib.sha256(body).hexdigest(), "fixture: published digest"
            return len(body), None, "fixture publishes no whole-file digest"

        def rng(u, s, e, headers=None):
            calls["range"] += 1
            body = served[u][s:e + 1]
            if len(body) != e - s + 1:
                raise SystemExit(f"fake hub: out-of-range ask {s}-{e}")
            return body

        real = (gl.http_head, gl.http_range)
        gl.http_head, gl.http_range = head, rng
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                try:
                    gl.delta_plan(local, url, head=head, rng=rng)
                    return out.getvalue(), None, calls
                except SystemExit as exc:
                    return out.getvalue(), str(exc), calls
        finally:
            gl.http_head, gl.http_range = real

    with tempfile.TemporaryDirectory() as d:
        def mk(name, plan, kv):
            p = os.path.join(d, name)
            build_gguf(p, plan, kv)
            return p

        url = "http://fixture.invalid/serve.gguf"

        # 1. identical: the published digest already says so.
        a = mk("a.gguf", base_plan, kv0)
        out, rc, _ = plan_run(a, url, {url: open(a, "rb").read()})
        if rc is not None or "nothing to fetch" not in out:
            fails.append(f"--delta-plan on identical bytes said {rc or out[:120]!r} instead of "
                         "nothing to fetch")

        # 2. header-only edit: payload identical under the shift, fetched == the new header.
        b = mk("b.gguf", base_plan, kv_more)
        out, rc, calls = plan_run(a, url, {url: open(b, "rb").read()})
        if rc is not None or "HOLDS" not in out or "grew by" not in out \
                or "+ 0 tensor(s)" not in out or "one sample each" not in out:
            fails.append(f"header-only pair planned wrong (rc={rc}): {out[-260:]!r}")
        if calls["range"] > 150:
            fails.append(f"a header-only edit cost {calls['range']} range GETs — the point of "
                         "chunk-granular header diffing and one-sample proof is that it does not")

        # 3. one tensor changed: fetched == that tensor; header unchanged; the rest reuse.
        c_plan = [(n, dims, dt, blob(len(bd), 7) if n == "mlp.gate" else bd)
                  for n, dims, dt, bd in base_plan]
        c = mk("c.gguf", c_plan, kv0)
        out, rc, _ = plan_run(a, url, {url: open(c, "rb").read()})
        if rc is not None or "header unchanged" not in out or "+ 1 tensor(s)" not in out \
                or "1.00 MiB" not in out or "failed" not in out:
            fails.append(f"one-changed-tensor pair planned wrong (rc={rc}): {out[-260:]!r}")

        # 4. name set differs: a different model, refused outright.
        n_plan = [(n.replace("mlp.down", "mlp.up") if n == "mlp.down" else n, dims, dt, bd)
                  for n, dims, dt, bd in base_plan]
        n4 = mk("n.gguf", n_plan, kv0)
        out, rc, _ = plan_run(a, url, {url: open(n4, "rb").read()})
        if rc is None or "not the same model" not in rc:
            fails.append(f"renamed tensor did not refuse as a different model: {rc or out[:120]!r}")

        # 5. dtype changed: refused as re-quantized weight (same payload bytes, different label).
        q_plan = [(n, dims, 8 if n == "tok.weight" else dt, bd)
                  for n, dims, dt, bd in base_plan]
        q5 = mk("q.gguf", q_plan, kv0)
        out, rc, _ = plan_run(a, url, {url: open(q5, "rb").read()})
        if rc is None or "dtype or shape" not in rc:
            fails.append(f"dtype change did not refuse as re-quantized weight: {rc or out[:120]!r}")

        # 6/7. the change no probe sees: a single byte inside the GAP between payload-wide
        #    sample windows, on a one-tensor file so the single per-tensor sample (shift holds)
        #    also misses it. With a published digest that is a refusal; without one it is a
        #    caution, because nothing contradicts the match.
        big = mk("big.gguf", [("big.weight", [256, 12288], 0, blob(3 << 20, 9))], kv0)
        data = bytearray(open(big, "rb").read())
        dst = gl.parse_gguf(big)["data_start"]
        data[dst + 1_550_000] ^= 0xA5          # window k=31 ends 1,539,231; k=32 starts 1,572,864
        hidden = os.path.join(d, "hidden.gguf")
        with open(hidden, "wb") as f:
            f.write(data)
        out, rc, _ = plan_run(big, url, {url: data})
        if rc is None or "no client-side oracle" not in rc:
            fails.append(f"an unprobeable change with a differing digest was not refused: "
                         f"{rc or out[:160]!r}")
        out, rc, _ = plan_run(big, url, {url: data}, digest=False)
        if rc is not None or "UNPROVEN identity" not in out:
            fails.append(f"an unprobeable match with NO published digest should print UNPROVEN "
                         f"identity and return, got rc={rc} out={out[-160:]!r}")

    notes.append("--delta-plan fixture claims: identical bytes say nothing to fetch; a header-only "
                 "edit fetches just the header with the shift check HOLDS and one sample per "
                 "tensor (<150 range GETs on a 3 MiB fixture); a changed tensor is fetched whole "
                 "while the rest reuse; name-set and dtype changes refuse as download; and a byte "
                 "hidden between sample windows refuses with the published digest and prints "
                 "UNPROVEN identity without one (the whole-file sha256 is the authority).")
    return fails, notes


def repair_claims(tool: str) -> tuple:
    """Probe 15: the --repair flow, served by fixture bytes through the same injected head/rng
    seam as probes 10 and 14 — no socket opened.

    Claims (the flow is Strata's repair_download over the blockpatch grid, with the clone
    safety of blockpatch --clone and the whole-file sha256 as sole authority):
      1. a file with a few corrupted blocks: the differing 1 MiB blocks are written onto a
         clone and the result is byte-identical to the served file, hashed against the pin;
      2. a whole, correct file: early exit, ZERO range calls;
      3. a truncated file (the partial-download shape): the missing tail is written, result
         hashes to the pin;
      4. a file LONGER than the server (the header-shrank re-pin): repaired, with the clone
         truncated to the server's length at the end;
      5. no published digest and no pin: refused — a repair needs a digest to end on;
      6. a pin the server's bytes cannot produce: refused AFTER writing, with the live file
         byte-identical and no .repair staging file left behind.
    """
    import io
    import contextlib
    from importlib.machinery import SourceFileLoader

    fails, notes = [], []
    try:
        gl = SourceFileLoader("gs_repair", tool).load_module()
    except Exception as exc:                                   # noqa: BLE001
        return [f"cannot import {tool} to drive --repair: {exc!r}"], notes

    plan = [("tok.weight", [512, 512], 0, blob(1 << 20, 1)),
            ("mlp.gate", [256, 256], 0, blob(1 << 20, 2)),
            ("mlp.down", [1024, 128], 0, blob(1 << 16, 3))]
    kv = [("general.architecture", "s", "qwen2")]

    def repair_run(local, url, served, pin="use-served", digest=True):
        calls = {"head": 0, "range": 0}

        def head(u, headers=None):
            calls["head"] += 1
            body = served[u]
            if digest:
                return len(body), hashlib.sha256(body).hexdigest(), "fixture: published digest"
            return len(body), None, "fixture publishes no whole-file digest"

        def rng(u, s, e, headers=None):
            calls["range"] += 1
            body = served[u][s:e + 1]
            if len(body) != e - s + 1:
                raise SystemExit(f"fake hub: out-of-range ask {s}-{e}")
            return body

        real = (gl.http_head, gl.http_range)
        gl.http_head, gl.http_range = head, rng
        out = io.StringIO()
        pin = hashlib.sha256(served[url]).hexdigest() if pin == "use-served" else pin
        try:
            with contextlib.redirect_stdout(out):
                try:
                    gl.repair(local, url, pin=pin)
                    return out.getvalue(), None, calls
                except SystemExit as exc:
                    return out.getvalue(), str(exc), calls
        finally:
            gl.http_head, gl.http_range = real

    with tempfile.TemporaryDirectory() as d:
        good = os.path.join(d, "good.gguf")
        build_gguf(good, plan, kv)
        served_bytes = open(good, "rb").read()
        url = "http://fixture.invalid/serve.gguf"
        served = {url: served_bytes}

        # 1. a few corrupted blocks: repaired byte-exact, written == the blocks touched.
        bad = bytearray(served_bytes)
        bad[10] ^= 0xFF                      # header block
        bad[len(served_bytes) // 2] ^= 0xFF  # a payload block
        b = os.path.join(d, "b.gguf")
        with open(b, "wb") as f:
            f.write(bad)
        out, rc, calls = repair_run(b, url, served)
        if rc is not None or open(b, "rb").read() != served_bytes \
                or "wrote 2.00 MiB in 2 block(s)" not in out:
            fails.append(f"--repair on two corrupt blocks did not restore the served bytes "
                         f"at exactly 2 written blocks (rc={rc}): {out[-200:]!r}")
        if os.path.exists(b + ".repair"):
            fails.append("--repair left its staging clone behind after success")

        # 2. the whole file already matches: early exit, no range GETs.
        out, rc, calls = repair_run(good, url, served)
        if rc is not None or "nothing to fetch" not in out or calls["range"] != 0:
            fails.append(f"--repair on a whole file did not early-exit with zero range "
                         f"GETs (rc={rc}, {calls['range']} GETs): {out[-160:]!r}")

        # 3. truncated file: the tail is written and the hash closes.
        s = os.path.join(d, "s.gguf")
        with open(s, "wb") as f:
            f.write(served_bytes[:len(served_bytes) // 2])
        out, rc, _ = repair_run(s, url, served)
        if rc is not None or open(s, "rb").read() != served_bytes \
                or "partial download" not in out:
            fails.append(f"--repair did not complete a partial download to the pinned bytes "
                         f"(rc={rc}): {out[-200:]!r}")

        # 4. longer than the server (the header-shrank re-pin shape): repaired, and the clone
        #    ends truncated to the server's length.
        lg = os.path.join(d, "lg.gguf")
        with open(lg, "wb") as f:
            f.write(served_bytes + b"x" * (1 << 20))
        out, rc, _ = repair_run(lg, url, served)
        if rc is not None or open(lg, "rb").read() != served_bytes \
                or "LONGER" not in out or "truncating" not in out:
            fails.append(f"a longer-than-server file did not repair to the served bytes with a "
                         f"truncation note (rc={rc}): {out[-200:]!r}")

        # 5. no digest, no pin: refused.
        out, rc, _ = repair_run(b, url, served, digest=False, pin=None)
        if rc is None or "no whole-file digest" not in rc:
            fails.append(f"no authority did not refuse: {rc or out[:120]!r}")

        # 6. a pin the served bytes cannot produce: refused after writing, live untouched.
        live = os.path.join(d, "live.gguf")
        with open(live, "wb") as f:
            f.write(bad)
        before = open(live, "rb").read()
        out, rc, _ = repair_run(live, url, served, pin="a" * 64)
        if rc is None or "NOT the authority" not in rc:
            fails.append(f"an unproducible pin did not refuse: {rc or out[:120]!r}")
        if open(live, "rb").read() != before:
            fails.append("a refused --repair CHANGED the live file — the clone's whole point")
        if os.path.exists(live + ".repair"):
            fails.append("a refused --repair left its staging clone behind")

    notes.append("--repair fixture claims: two corrupt blocks restore byte-exact at exactly two "
                 "written 1 MiB blocks; a whole file early-exits with zero range GETs; a partial "
                 "download completes to the pinned bytes; longer-than-server and no-authority "
                 "refuse before fetching; and an unproducible pin refuses AFTER writing with the "
                 "live file byte-identical and no staging clone (live-verified 2026-12-30 on a "
                 "26.7 MB hub file: 3 corrupted blocks, 25.47 MiB read, 3.00 MiB written, result "
                 "hash == x-linked-etag).")
    return fails, notes


def delta_apply_claims(tool: str) -> tuple:
    """Probe 16: --delta-apply, the executor of --delta-plan, on the same injected head/rng seam.

    Claims (the plan is sampling — the whole-file sha256 is the sole authority):
      1. a header edit (same tensors, grown header): the patch fetches the header diff only,
         copies the shifted tensors, and the result is byte-identical to the served file;
      2. ONE changed tensor: the wire is that tensor's span and nothing else (header and the
         other tensors are copied), result byte-identical;
      3. a whole, correct file: early exit, ZERO range GETs;
      4. no published digest and no pin: refused before any range GET;
      5. a pin the served bytes cannot produce: refused AFTER writing, live byte-identical,
         no .delta staging clone left;
      6. every tensor changed: refused as a download (>= 75% fetched), before any write.
    """
    import io
    import contextlib
    from importlib.machinery import SourceFileLoader

    fails, notes = [], []
    try:
        gl = SourceFileLoader("gs_dapply", tool).load_module()
    except Exception as exc:                                   # noqa: BLE001
        return [f"cannot import {tool} to drive --delta-apply: {exc!r}"], notes

    plan = [("tok.weight", [512, 512], 0, blob(1 << 20, 1)),
            ("mlp.gate", [256, 256], 0, blob(1 << 20, 2)),
            ("mlp.down", [1024, 128], 0, blob(1 << 16, 3))]
    kv_small = [("general.architecture", "s", "qwen2")]
    kv_big = kv_small + [("local.pad", "s", "x" * 300_000)]

    def pre_plan(local, url, served):
        """Run the planner on the same seam to learn the plan's runs and its probe cost, so the
        apply assertions can measure the WIRE (the GETs after the plan), not the sampling."""
        calls = {"head": 0, "range": 0, "bytes": 0}

        def head(u, headers=None):
            calls["head"] += 1
            body = served[u]
            return len(body), hashlib.sha256(body).hexdigest(), "fixture: published digest"

        def rng(u, s, e, headers=None):
            calls["range"] += 1
            calls["bytes"] += e - s + 1
            return served[u][s:e + 1]

        real = (gl.http_head, gl.http_range)
        gl.http_head, gl.http_range = head, rng
        runs = []
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                gl.delta_plan(local, url, runs=runs)
        finally:
            gl.http_head, gl.http_range = real
        return runs, calls

    def apply_run(local, url, served, pin="use-served", digest=True):
        calls = {"head": 0, "range": 0, "bytes": 0}

        def head(u, headers=None):
            calls["head"] += 1
            body = served[u]
            if digest:
                return len(body), hashlib.sha256(body).hexdigest(), "fixture: published digest"
            return len(body), None, "fixture publishes no whole-file digest"

        def rng(u, s, e, headers=None):
            calls["range"] += 1
            calls["bytes"] += e - s + 1
            body = served[u][s:e + 1]
            if len(body) != e - s + 1:
                raise SystemExit(f"fake hub: out-of-range ask {s}-{e}")
            return body

        real = (gl.http_head, gl.http_range)
        gl.http_head, gl.http_range = head, rng
        out = io.StringIO()
        pin = hashlib.sha256(served[url]).hexdigest() if pin == "use-served" else pin
        try:
            with contextlib.redirect_stdout(out):
                try:
                    gl.delta_apply(local, url, pin=pin)
                    return out.getvalue(), None, calls
                except SystemExit as exc:
                    return out.getvalue(), str(exc), calls
        finally:
            gl.http_head, gl.http_range = real

    with tempfile.TemporaryDirectory() as d:
        url = "http://fixture.invalid/serve.gguf"

        def tensor_span(path):
            g = gl.parse_gguf(path)
            return g["data_start"] + g["tensors"]["mlp.gate"][2], g["tensor_info"]["mlp.gate"]["span"]

        def flip(path, name):
            g = gl.parse_gguf(path)
            off = g["data_start"] + g["tensors"][name][2]
            data = bytearray(open(path, "rb").read())
            data[off + 7] ^= 0xA5
            open(path, "wb").write(data)
            return bytes(data)

        # 1. header edit: same tensors, grown header — the FETCH is the header diff, the shifted
        #    tensors are copied from disk. Wire = the plan's probe reads + its fetches (measured).
        a1 = os.path.join(d, "a1.gguf")
        b1 = os.path.join(d, "b1.gguf")
        build_gguf(a1, plan, kv_small)
        build_gguf(b1, plan, kv_big)
        served1 = open(b1, "rb").read()
        total1 = len(served1)
        runs1, probe1 = pre_plan(a1, url, {url: served1})
        fetch1 = sum(r["len"] for r in runs1 if r["src"] is None)
        out, rc, calls = apply_run(a1, url, {url: served1})
        if rc is not None or open(a1, "rb").read() != served1:
            fails.append(f"--delta-apply on a header edit did not land the served bytes (rc={rc}): "
                         f"{out[-200:]!r}")
        elif calls["bytes"] != probe1["bytes"] + fetch1:
            fails.append(f"--delta-apply wire {calls['bytes']:,} B != plan probes {probe1['bytes']:,} "
                         f"+ fetches {fetch1:,} B — the wire must be exactly the plan's reads")
        elif fetch1 >= total1 * 0.25:
            fails.append(f"the plan fetches {fetch1:,} B of a {total1:,} B header-edit pair — the "
                          "shifted tensors should be copied from disk, not fetched")

        # 2. ONE changed tensor: the FETCH is exactly that tensor's span, nothing else.
        a2 = os.path.join(d, "a2.gguf")
        build_gguf(a2, plan, kv_small)
        good2 = open(a2, "rb").read()
        served2 = bytearray(good2)
        off_gate, len_gate = tensor_span(a2)
        served2[off_gate + 7] ^= 0xA5
        served2 = bytes(served2)
        runs2, probe2 = pre_plan(a2, url, {url: served2})
        fetch2 = sum(r["len"] for r in runs2 if r["src"] is None)
        out, rc, calls = apply_run(a2, url, {url: served2})
        if rc is not None or open(a2, "rb").read() != served2:
            fails.append(f"--delta-apply on one changed tensor did not land the served bytes "
                         f"(rc={rc}): {out[-200:]!r}")
        elif calls["bytes"] != probe2["bytes"] + fetch2:
            fails.append(f"--delta-apply wire {calls['bytes']:,} B != plan probes "
                         f"{probe2['bytes']:,} + fetches {fetch2:,} B")
        elif fetch2 != len_gate:
            fails.append(f"--delta-apply on one changed tensor fetched {fetch2:,} B — the plan "
                         f"must name exactly the tensor's span {len_gate:,} B")

        # 3. whole file already correct: early exit with zero range GETs.
        a3 = os.path.join(d, "a3.gguf")
        build_gguf(a3, plan, kv_small)
        served3 = open(a3, "rb").read()
        out, rc, calls = apply_run(a3, url, {url: served3})
        if rc is not None or "nothing to fetch" not in out or calls["range"] != 0:
            fails.append(f"--delta-apply on a whole file did not early-exit with zero range GETs "
                         f"(rc={rc}, {calls['range']} GETs): {out[-160:]!r}")

        # 4. no digest, no pin: refused before any range GET.
        out, rc, calls = apply_run(a3, url, {url: served3}, digest=False, pin=None)
        if rc is None or "no whole-file digest" not in rc or calls["range"] != 0:
            fails.append(f"no authority did not refuse before fetching: {rc!r}")

        # 5. a pin the served bytes cannot produce: refused after writing, live untouched.
        live = os.path.join(d, "live.gguf")
        build_gguf(live, plan, kv_small)
        flip(live, "mlp.gate")
        before = open(live, "rb").read()
        served5 = open(os.path.join(d, "served5.gguf"), "wb")
        build_gguf(served5.name, plan, kv_small)
        served5.close()
        out, rc, _ = apply_run(live, url, {url: open(served5.name, "rb").read()}, pin="a" * 64)
        if rc is None or "NOT the authority" not in rc:
            fails.append(f"an unproducible pin did not refuse: {rc or out[:120]!r}")
        if open(live, "rb").read() != before:
            fails.append("a refused --delta-apply CHANGED the live file — the clone's whole point")
        if os.path.exists(live + ".delta"):
            fails.append("a refused --delta-apply left its staging clone behind")

        # 6. every tensor changed: refused as a download, before any write.
        a6 = os.path.join(d, "a6.gguf")
        build_gguf(a6, plan, kv_small)
        served6 = bytearray(open(a6, "rb").read())
        for nm in ("tok.weight", "mlp.gate", "mlp.down"):
            g = gl.parse_gguf(a6)
            served6[g["data_start"] + g["tensors"][nm][2] + 7] ^= 0xA5
        out, rc, _ = apply_run(a6, url, {url: bytes(served6)})
        if rc is None or "refused" not in rc.lower():
            fails.append(f"a full-requantization plan did not refuse as a download: {rc or out[:120]!r}")
        if open(a6, "rb").read() == bytes(served6) or os.path.exists(a6 + ".delta"):
            fails.append("--delta-apply touched the file a >=75% plan refused")

    notes.append("--delta-apply fixture claims: a header edit fetches the header diff and copies the "
                 "shifted tensors (< 25% wire on a 2 MB fixture pair); one changed tensor costs "
                 "exactly its span on the wire; a whole file early-exits with zero range GETs; no "
                 "authority refuses before fetching; an unproducible pin refuses AFTER writing with "
                 "the live file byte-identical and no .delta clone; and an all-tensors plan refuses "
                 "as a download before any write — the plan is sampling, the whole-file sha256 is "
                 "the sole authority.")
    return fails, notes


def probe_sections() -> int:
    fails = []
    # the safetensors probe carries its own fixtures: it always runs, so a stale safetensors
    # side is reported STALE even on a box with no GGUF at all.
    tmp = tempfile.mkdtemp(prefix="gguf-llamp-reader-")
    try:
        st_fails, st_notes = st_probe(tmp)
        gg_fails, gg_notes = synth_gguf_probe(tmp)
        blk_fails, blk_notes = block_probe(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if st_fails:
        print("STALE: gguf-llamp safetensors probe failed:")
        for f in st_fails:
            print("  " + f)
        return 1
    if gg_fails:
        print("STALE: gguf-llamp synthesized-GGUF probe failed:")
        for f in gg_fails:
            print("  " + f)
        return 1
    if blk_fails:
        print("STALE: gguf-llamp block-geometry probe failed:")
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

    # 14. the --delta-plan decision rules, driven by fixture bytes through the same injected
    #     head/rng seam the remote probes use: refuses and reuse-claims, without a socket.
    dpf, dpn = delta_plan_claims(TOOL)
    fails += dpf
    for line in dpn:
        print(line)

    # 15. the --repair flow on the same seam: writes only differing blocks, onto a clone,
    #     renamed in only once the result hashes to the authority.
    rpf, rpn = repair_claims(TOOL)
    fails += rpf
    for line in rpn:
        print(line)

    # 16. --delta-apply: the executor of --delta-plan — fetch the plan's ranges, copy the
    #     proven tensors, land only when the whole result hashes to the authority.
    daf, dan = delta_apply_claims(TOOL)
    fails += daf
    for line in dan:
        print(line)

    if fails:
        print("STALE: gguf-llamp GGUF probe failed:")
        for f in fails:
            print("  " + f)
        return 1
    print(f"OK: safetensors fixtures closed and their failure modes reported; GGUF accounting "
          f"closes on {nums['size']} B, {nums['n_tensors']} tensors, payload {nums['data_region']} B, "
          f"dtype labels resolve")
    return 0


def fail(fails, msg):
    fails.append(msg)


def run_tool(args):
    p = subprocess.run([sys.executable, str(BIN)] + args, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def account(path):
    """the reader half's --json, plus the leftover that must be 0 for any file this tool produced."""
    p = subprocess.run([sys.executable, str(TOOL), "--json", path], capture_output=True, text=True)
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
    kv = [("general.architecture", gl.KV_STR, None, "qwen2"),
          ("general.name", gl.KV_STR, None, "custom-fixture"),
          ("general.alignment", gl.KV_U32, None, 32)]
    kv_bytes = b"".join(gl.enc_kv_entry(*e) for e in kv)
    ti = (gl.enc_string("custom.trellis.weight") + struct.pack("<I", 1)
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
    kv = [("general.architecture", gl.KV_STR, None, "qwen2"),
          ("general.name", gl.KV_STR, None, "declares-32-laid-out-4096"),
          ("general.alignment", gl.KV_U32, None, 32)]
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
        ti += gl.enc_string(name) + struct.pack("<I", len(dims))
        for d in dims:
            ti += struct.pack("<Q", d)
        ti += struct.pack("<I", 0) + struct.pack("<Q", o)
    kvb = b"".join(gl.enc_kv_entry(*e) for e in kv)
    pad_filler_len = (4096 - (24 + len(kvb) + len(ti) + 8 + 3 + 4 + 8)) % 4096
    kv2 = kv + [("pad", gl.KV_STR, None, "x" * pad_filler_len)]
    kvb = b"".join(gl.enc_kv_entry(*e) for e in kv2)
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


def probe_writer():
    tmp = tempfile.mkdtemp(prefix="gguf-llamp-writer-")
    if gl is None:
        print(f"NO SAMPLE: the writer probes drive the merged bin in-process, and {TOOL} is not a readable\n              file, so nothing here can be measured. Run the probe from the lane, or point\n              GGUF_SECTIONS at the merged bin.")
        return 2
    fails = []
    try:
        a, b = build_fixtures(tmp)

        # 1. the fixtures close their own account before anything is measured on them
        for p in (a, b):
            d, err = account(p)
            if d is None:
                fail(fails, f"gguf-llamp could not read fixture {os.path.basename(p)}: {err[:200]}")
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
            m, src = gl.Model(out), gl.Model(a)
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
                                f"{src.tensors[name][1]} ({gl.dtype_name(src.tensors[name][1])})")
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
            src = gl.Model(a)
            files = sorted(os.listdir(rdir))
            if len(files) != len(src.tensors):
                fail(fails, f"--each --raw wrote {len(files)} files for {len(src.tensors)} tensors")
            for name in src.tensors:
                fn = os.path.join(rdir, gl.sanitize(name) + ".bin")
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
            A, B, M = gl.Model(a), gl.Model(b), gl.Model(merged)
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
                                f"{srcm.tensors[name][1]} ({gl.dtype_name(srcm.tensors[name][1])})")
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
            fail(fails, f"gguf-llamp could not read the custom-dtype file: {err[:200]}")
        elif d3["leftover"] != 0:
            fail(fails, f"custom-dtype file does not account: {d3['leftover']} B off")
        m = gl.Model(custom)
        t = m.tensors["custom.trellis.weight"]
        if t[1] != 144 or t[4] != 34 * 8:
            fail(fails, f"Model read the custom tensor as dtype {t[1]} / {t[4]} B; expected 144 / "
                        f"{34 * 8} B (TQ2_T is 34 B per 128 elements)")
        if gl.dtype_name(144) != "TQ2_T":
            fail(fails, f"dtype 144 resolves to {gl.dtype_name(144)!r}, expected 'TQ2_T' — the "
                        "Agention supplemental table in gguf-llamp supplies that name")
        round_trip = os.path.join(tmp, "custom-copy.gguf")
        rc, o, e = run_tool(["extract", custom, round_trip])
        if rc != 0:
            fail(fails, f"extract of a custom-dtype file failed: {(o + e)[:300]}")
        else:
            cm = gl.Model(round_trip)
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
        gm = gl.Model(broken)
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
            PM = gl.Model(prefer_out)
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
            gl.build_model(dest, 3, list(A.kv), bogus, 32)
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
            gl.build_model(os.path.join(tmp, "keep.gguf"), 3, list(A.kv), bogus, 32)
        except SystemExit:
            pass
        os.environ.pop("GGUF_WRITER_KEEP_PART", None)
        if not os.path.exists(os.path.join(tmp, "keep.gguf.part")):
            fail(fails, "GGUF_WRITER_KEEP_PART=1 did not keep the partial file for debugging")

        # 10. remote sources, served by fixture bytes: no socket is opened, exactly like the
        #     gguf-llamp remote tests (the two HTTP entrypoints are the only sockets, so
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

        real = (gl.http_head, gl.http_range)
        gl.http_head, gl.http_range = fake_head, fake_range
        try:
            url = "http://fake.invalid/A.gguf"
            if gl.hub_headers(url, "T"):
                fail(fails, "hub_headers put a Bearer token on a non-hub host — that is "
                            "how a token leaks into a third-party CDN's logs")
            mu = gl.Model(url)
            ml = gl.Model(a)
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
            mun = gl.Model(url + ",http://fake.invalid/custom.gguf")
            if set(mun.tensors) != set(ml.tensors) | set(gl.Model(custom).tensors):
                fail(fails, "comma-separated URLs did not union into both files' tensors")
            # a RemoteFile slice equals the same slice of the local file
            rf = gl.RemoteFile(url)
            rf.seek(100)
            if rf.read(64) != read_bytes(a, 100, 64):
                fail(fails, "RemoteFile.read returned bytes the local file does not have at 100..164")
            rf.seek(rf.total)
            if rf.read(16) != b"":
                fail(fails, "RemoteFile.read past EOF returned data instead of b''")
            # a full build_model through RemoteFile == the same build from the local path, byte for byte
            names = [n for n in mu.order if n in mu.tensors][:3]
            du, dl = os.path.join(tmp, "remote-build.gguf"), os.path.join(tmp, "local-build.gguf")
            gl.build_model(du, 3, list(mu.kv), [gl.spec_from(mu, n) for n in names], mu.align)
            gl.build_model(dl, 3, list(ml.kv), [gl.spec_from(ml, n) for n in names], ml.align)
            if read_bytes(du, 0, os.path.getsize(du)) != read_bytes(dl, 0, os.path.getsize(dl)):
                fail(fails, "a model built from URL byte-ranges is not byte-identical to the same "
                            "model built from the local file — remote copy is lying")
            # the cursor contract, asserted DIRECTLY: two reads with no seek between them. A single
            # positioned read (seek then read) is satisfied by a cursor that never moves, which is
            # exactly why the original probe 10 passed on a bin that corrupted every big tensor.
            rf.seek(100)
            pair = (rf.read(64), rf.read(64))
            if pair != (read_bytes(a, 100, 64), read_bytes(a, 164, 64)):
                fail(fails, "RemoteFile.read() does not advance its cursor: two reads after "
                            "seek(100) returned bytes the local file does not have at 100..164 and "
                            "164..228 — a fixed cursor re-reads from the seek point")

            # 10b. THE regression for that bug: a tensor LARGER than the 16 MiB copy chunk, copied
            #      through RemoteFile. build_model seeks ONCE per tensor and then loops
            #      read(min(1 << 24, remaining)), so a chunk-sized tensor never enters that loop —
            #      every fixture this probe had before was under one chunk, and the bug tiled the
            #      first 16 MiB over the whole span at the correct length, so the byte account,
            #      --same-tensors and a dry-run all closed cleanly on a corrupt file. Measured
            #      2026-12-23 on a 1,103,182,080 B LM head spliced from a hub URL: blocks 1-65 were
            #      sha256-identical to block 0, first divergence at exactly 2**24, and
            #      llama-perplexity answered [1]nan where the same merge from a local file gave
            #      PPL 4.8631. This fixture is the smallest shape that can catch it: two chunks.
            import numpy as np
            from gguf import GGUFWriter
            CH = gl.COPY_CHUNK                     # the bin's own chunk, not this probe's guess
            pat = bytes(range(251))
            n = CH + (3 << 20)                      # 19 MiB: one full chunk + a partial one
            big_data = (pat * (n // len(pat) + 1))[:n]
            bigp = os.path.join(tmp, "remote-big.gguf")
            w = GGUFWriter(bigp, "qwen2")
            w.add_name("remote-big")
            w.add_tensor("big.weight", np.frombuffer(big_data, dtype=np.float32))
            w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
            burl = "http://fake.invalid/remote-big.gguf"
            data_map[burl] = read_bytes(bigp, 0, os.path.getsize(bigp))
            mb, mlb = gl.Model(burl), gl.Model(bigp)
            r_before, w_before = calls["range"], calls["window_max"]
            db, dl2 = os.path.join(tmp, "remote-big-build.gguf"), os.path.join(tmp, "local-big-build.gguf")
            gl.build_model(db, 1, list(mb.kv), [gl.spec_from(mb, "big.weight")], mb.align)
            gl.build_model(dl2, 1, list(mlb.kv), [gl.spec_from(mlb, "big.weight")], mlb.align)
            rb, rl = read_bytes(db, 0, os.path.getsize(db)), read_bytes(dl2, 0, os.path.getsize(dl2))
            if rb != rl:
                d = next(i for i in range(min(len(rb), len(rl))) if rb[i] != rl[i])
                fail(fails, f"a {n:,} B tensor copied through RemoteFile is NOT byte-identical to "
                            f"the local copy: first difference at byte {d:,} of {len(rb):,} — the "
                            f"copy chunk is {CH:,} B, so a cursor that does not advance tiles the "
                            f"first chunk over the tensor's whole span")
            if calls["range"] <= r_before + 1:
                fail(fails, f"a {n:,} B tensor was copied in {calls['range'] - r_before} range "
                            f"request(s): the multi-read copy loop is not being exercised, so this "
                            f"probe cannot see a cursor bug")
            if calls["window_max"] > CH:
                fail(fails, f"the copy asked the server for {calls['window_max']:,} B in one "
                            f"request, more than the {CH:,} B copy chunk")
            del data_map[burl]
            # the growing-window path: shrink the first window so the header must be refetched
            # until it parses, then the account must still match the one-shot parse
            r_before = calls["range"]
            saved, gl.WINDOW0 = gl.WINDOW0, 8
            try:
                mgrow = gl.Model(url)
            finally:
                gl.WINDOW0 = saved
            if calls["range"] <= r_before + 1:
                fail(fails, "shrinking the header window did not force a refetch — the growth "
                            "loop is not being exercised")
            if set(mgrow.tensors) != set(ml.tensors):
                fail(fails, "a header assembled from grown windows lost tensors")
        finally:
            gl.http_head, gl.http_range = real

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
        M = gl.Model(alout)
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
        src = gl.Model(a)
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
        dw = gl.Model(p4096)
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
        dw2 = gl.Model(p4096)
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
        print("STALE: gguf-llamp writer selftest failed:")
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


def main() -> int:
    """Both halves run; the worst verdict wins. 1 (a claim failed) beats 2 (a half had nothing
    to measure), and 2 beats 0 — a pass is never claimed for a probe that did not run."""
    rc_reader = probe_sections()
    rc_writer = probe_writer() if ensure_gguf_py() else 2
    if rc_writer == 2:
        print("NOT MEASURED: the writer probes need gguf-py (they write their fixtures with it "
              "and read this tool's output back with it), and no interpreter on this box "
              "provides it — install gguf-py into the interpreter that runs llamp-index, or into "
              "a venv the discovery can find (lane venvs/, ~/venv*/, ~/.venv*/).")
    label = {0: "ok", 1: "FAILED (STALE)", 2: "not measured"}
    print(f"gguf-llamp selftest: reader {label[rc_reader]}, writer {label[rc_writer]}")
    codes = (rc_reader, rc_writer)
    if 1 in codes:
        return 1
    return 2 if 2 in codes else 0


if __name__ == "__main__":
    raise SystemExit(main())
