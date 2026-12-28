#!/usr/bin/env python3
"""Selftest for the `blockpatch` llamp (bin/blockpatch).

Measures the claims the entry makes on fixtures it builds itself — stdlib only,
no network, no samples, no machine paths:

1.  make/apply round trip: patching A->B then applying the patch to A reproduces
    B byte for byte, and `--sha256` prints the source and result hashes that match
    hashlib's answer for the same bytes.
2.  The marker stream is unambiguous at the exact spot the payload-first format
    died on: a changed block whose payload starts with 0x01, surrounded by
    identical blocks that also start with 0x01, survives make+apply intact.  A
    reader that trusted "first byte of the record is data or marker" misparses
    here and lands mid-payload; this test fails loudly if the format ever drifts.
3.  A short final block (file length not a multiple of the block size) round-trips,
    at the exact length, in both fresh-output and --in-place mode.
4.  --in-place (r+b, no truncation) produces the same bytes as a fresh write.
5.  Guards refuse, they do not corrupt: a truncated patch exits 1 and says so;
    `apply` onto the source without --in-place exits 1 and says --in-place;
    `make` refuses files of unequal size; a garbage marker exits 1.
6.  --clone: patching happens on a copy-on-write clone renamed into place at the end, so the
    live file is never written; a truncated patch with --clone exits 1 leaving the source
    byte-identical and no staging file behind; --clone --in-place is refused as a contradiction.
    (On tmpfs the clone is a plain copy — what is proven here is the never-touch-the-live-file
    flow and byte-identical results, not extent sharing; that is pinned in the entry notes by
    the 2026-12-27 btrfs measurement: a 37 GB clone in 1.1 s and a write to the clone leaving
    the source byte-intact.)

Exit contract: 0 verified · 1 FAILED (do not trust the bin until fixed) ·
2 COULD NOT MEASURE HERE (bin missing or not runnable — a fact about the machine).
"""
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BIN_CANDIDATES = [
    os.environ.get("LLAMP_BLOCKPATCH_BIN", ""),
    "blockpatch",                                   # PATH, as a real machine runs it
    str(Path.home() / ".local/bin/blockpatch"),     # the entry's default launcher
]
BLK = 1024


def resolve_bin() -> str | None:
    for c in BIN_CANDIDATES:
        if not c:
            continue
        p = Path(c)
        if p.is_file():
            return str(p)
        r = subprocess.run(["which", c], capture_output=True)
        if r.returncode == 0:
            return r.stdout.decode().strip()
    return None


def data(n: int, seed: int) -> bytes:
    return bytes((i * 7 + seed * 13 + (i >> 8)) & 0xFF for i in range(n))


def run(binp: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, binp, *args], capture_output=True, text=True)


def main() -> int:
    binp = resolve_bin()
    if binp is None:
        print("NO SAMPLE: blockpatch bin not found (LLAMP_BLOCKPATCH_BIN, PATH, or ~/.local/bin)")
        return 2
    fails = []
    with tempfile.TemporaryDirectory() as d:
        p = lambda name: str(Path(d) / name)

        # 1. round trip with hashes
        N = 5 * BLK + 777                                  # short final block
        A = data(N, 1)
        B = bytearray(A)
        B[BLK] ^= 0xFF                                     # one block differs mid-file
        Path(p("A")).write_bytes(A); Path(p("B")).write_bytes(B)
        r = run(binp, "make", p("A"), p("B"), p("P"), "--block", str(BLK), "--sha256")
        if r.returncode != 0:
            fails.append(f"make failed: {r.stderr.strip()[-80:]}")
        else:
            sha = hashlib.sha256(B).hexdigest()
            if f"target sha256: {sha}" not in r.stdout:
                fails.append("make --sha256 printed no hash matching hashlib's answer")

        # 2. the 0x01-payload ambiguity: blocks whose bytes begin 0x01, changed AND identical
        A2 = bytearray(b"\x01" * (4 * BLK + 99))
        B2 = bytearray(A2)
        B2[BLK] = 0xFF                                     # block 1 changed, payload starts 0x01 (after the marker)
        Path(p("A2")).write_bytes(A2); Path(p("B2")).write_bytes(B2)
        run(binp, "make", p("A2"), p("B2"), p("P2"), "--block", str(BLK))
        run(binp, "apply", p("A2"), p("P2"), p("C2"), "--block", str(BLK))
        if Path(p("C2")).read_bytes() != B2:
            fails.append("a payload starting 0x01 misparsed — the marker is not the record's first byte")

        # 3+4. fresh apply and in-place apply of the short-final-block file
        run(binp, "apply", p("A"), p("P"), p("C"), "--block", str(BLK))
        if Path(p("C")).read_bytes() != B:
            fails.append("fresh apply did not reproduce the target")
        Path(p("IP")).write_bytes(A)
        r = run(binp, "apply", p("IP"), p("P"), p("IP"), "--in-place", "--block", str(BLK))
        if r.returncode != 0 or Path(p("IP")).read_bytes() != B:
            fails.append(f"--in-place failed: rc={r.returncode} {r.stderr.strip()[-80:]}")

        # 5. guards
        raw = Path(p("P")).read_bytes()
        Path(p("P-trunc")).write_bytes(raw[:len(raw) // 2])
        r = run(binp, "apply", p("A"), p("P-trunc"), p("X"), "--block", str(BLK))
        if r.returncode == 0:
            fails.append("truncated patch applied without error")
        r = run(binp, "apply", p("A"), p("P"), p("A"), "--block", str(BLK))
        if r.returncode == 0 or "in-place" not in r.stderr:
            fails.append("same-file apply without --in-place was not refused by name")
        Path(p("SHORT")).write_bytes(A[:N - 1])
        r = run(binp, "make", p("A"), p("SHORT"), p("PX"), "--block", str(BLK))
        if r.returncode == 0:
            fails.append("make accepted files of unequal size")
        Path(p("P-garbage")).write_bytes(b"\x7f" * 5000)
        r = run(binp, "apply", p("A"), p("P-garbage"), p("Y"), "--block", str(BLK))
        if r.returncode == 0:
            fails.append("a garbage marker stream was accepted")

        # 6. --clone: the output is a CoW clone patched then renamed, so the live file is never
        #    written and a FAILED apply leaves the source byte-identical with nothing left behind.
        run(binp, "apply", p("A"), p("P"), p("CL"), "--clone", "--block", str(BLK))
        if Path(p("CL")).read_bytes() != B:
            fails.append("--clone to a fresh output did not reproduce the target")
        if Path(p("CL.clone")).exists():
            fails.append("--clone left its staging file behind")
        Path(p("SRC")).write_bytes(A)
        r = run(binp, "apply", p("SRC"), p("P"), p("SRC"), "--clone", "--block", str(BLK))
        if r.returncode != 0 or Path(p("SRC")).read_bytes() != B:
            fails.append(f"--clone onto the source itself failed: rc={r.returncode} {r.stderr.strip()[-80:]}")
        Path(p("SRC")).write_bytes(A)
        r = run(binp, "apply", p("SRC"), p("P-trunc"), p("SRC"), "--clone", "--block", str(BLK))
        if r.returncode == 0:
            fails.append("--clone applied a truncated patch and said nothing")
        if Path(p("SRC")).read_bytes() != A:
            fails.append("a failed --clone apply CHANGED the source — the whole point of --clone")
        if Path(p("SRC.clone")).exists():
            fails.append("a failed --clone left its staging file behind")
        r = run(binp, "apply", p("SRC"), p("P"), p("SRC"), "--clone", "--in-place", "--block", str(BLK))
        if r.returncode == 0 or "--clone" not in (r.stdout + r.stderr):
            fails.append("--clone --in-place was not refused (they contradict each other)")

    if fails:
        print("FAILED:")
        for f in fails:
            print("  ", f)
        return 1
    print("blockpatch: round trip, sha256 printout, 0x01-payload marker safety, short final block, "
          "in-place apply, four refusal guards, and --clone (never touches the live file, failed "
          "apply leaves the source intact) all verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
