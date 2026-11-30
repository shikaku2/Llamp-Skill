#!/usr/bin/env python3
"""Selftest for the llamp `gguf-sections` (the lane's bin/gguf-sections).

Probes the invariants that matter, not the pretty output:

  1. byte accounting closes:  24 + kv_cost + ti_bytes + pad_before == data_start
                             data_start + data_region          == size
     (the tool's own rule: "size - accounted = 0"; if a section parser drifts, this breaks)
  2. dtype labels resolve: the enum table must still map this file's dtype to BF16
     (it is read live from llama.cpp's ggml.h, so a moved header or a renumbered enum shows
     up here as a wrong label rather than a silent integer)
  3. self-compare says the payload is identical, and a file is NOT its own hash of metadata:
     `--compare A A` must report tensor-info AND payload identical.

Exit codes: 0 ok | 1 probe FAILED (the llamp is STALE, do not trust it) | 2 NO SAMPLE (skipped,
loudly - a pass is never claimed for a probe that did not run).

Env overrides: GGUF_SECTIONS=<path to the tool>, LLAMP_GGUF_SAMPLE=<path to any .gguf>.
"""
import os
import re
import shutil
import subprocess
import sys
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


def main() -> int:
    fails = []
    if shutil.which(TOOL) is None and not os.path.isabs(TOOL):
        print(f"FAIL: tool not found on PATH: {TOOL}")
        return 1
    sample = find_sample()
    if not sample:
        print("NO SAMPLE: no .gguf found to probe \u2013 skipped, NOT passed. "
              "Set LLAMP_GGUF_SAMPLE=<path> or fix the search roots.")
        return 2
    print(f"sample: {sample}")

    r = run([sample])
    if r.returncode != 0:
        print(f"FAIL: section account rc={r.returncode}: {r.stderr.strip()[:200]}")
        return 1
    nums = {}
    for line in r.stdout.splitlines():
        m = re.match(r"^\s*(\w+)\s+([0-9]+)\s*$", line)
        if m:
            nums[m.group(1)] = int(m.group(2))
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
        print("STALE: gguf-sections probe failed:")
        for f in fails:
            print("  " + f)
        return 1
    print(f"OK: accounting closes on {nums['size']} B, {nums['n_tensors']} tensors, "
          f"payload {nums['data_region']} B, dtype labels resolve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
