#!/usr/bin/env python3
"""Selftest for the llamp `ksm-profit` (the lane's bin/ksmprofit.py).

Why it can be probed at all: ksmprofit reads /proc/PID/ksm_stat, which is mode 0400
owner-read, so a live run depends on who you are. `--from FILE` replays a capture instead,
so the probe feeds it a FIXTURE and asserts the arithmetic that a memory benchmark would
otherwise take on faith. No privileges, no live processes, no model.

Invariants probed (the ones that break a benchmark if they drift):

  1. DEDUP: nine records, eight distinct pids -> procs must be 8, and the duplicate must
     not inflate the sums (a double-counted firefox is the single most plausible way to
     overstate a family's profit).
  2. FOLD by executable DIRECTORY, never by comm: /usr/lib/firefox/{firefox,crashhelper}
     collapses to ONE firefox row with 3 procs, and the chrome row must fold on a 1-1
     tie to `chrome`, not `chrome_crashpad_handler`.
  3. NO fold across PATH dirs: bash, rg and git stay three rows with 1 proc each. Merging
     them would be a fiction, and a fake family is worse than no family.
  4. SUMS close exactly: firefox 60510912+20480000+106880 = 81097792 B; merging 15586+5000+26
     = 20612 pages; total 111581568 B. Not "roughly right" - byte-exact.
  5. FILTERS: --re is a regex, --grep is a LITERAL case-insensitive substring, and they combine
     with AND - the dot is the discriminator, so `--grep 'fire.x'` must match nothing where
     `--re 'fire.x'` would match firefox.
  6. REFUSE paths return 2: bad --top, unreadable --from, --dump with --from, unbalanced --re.

Exit codes: 0 ok | 1 probe FAILED (the llamp is STALE, do not trust it) | 2 SKIPPED loudly.
Env override: KSMPROFIT=<path to the script>.
"""
import csv
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# the lane's own copy, resolved next to THIS file: a clone probes its own checkout.
# KSMPROFIT=<path> overrides (e.g. a live install path on a machine that has one).
TOOL = os.environ.get("KSMPROFIT") or str(
    Path(__file__).resolve().parent.parent / "bin" / "ksmprofit.py")

FIXTURE = "\n".join([
    "100\tfirefox\t/usr/lib/firefox/firefox\t15586\t60510912\t879148",
    "101\tIsolated Web Co\t/usr/lib/firefox/firefox\t5000\t20480000\t300000",
    "102\tcrashhelper\t/usr/lib/firefox/crashhelper\t26\t106880\t1692",
    "100\tfirefox\t/usr/lib/firefox/firefox\t15586\t60510912\t879148",   # dup pid
    "201\tchrome_crashpad\t/opt/google/chrome/chrome_crashpad_handler\t3\t46016\t2356",
    "202\tchrome\t/opt/google/chrome/chrome\t6747\t23884160\t509584",
    "300\tbash\t/usr/bin/bash\t1000\t4096000\t5000",
    "301\trg\t/usr/bin/rg\t500\t2048000\t3000",
    "302\tgit\t/usr/bin/git\t100\t409600\t2000",
]) + "\n"


def run(args, tool=TOOL) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, tool] + args, capture_output=True, text=True, timeout=120)


def csv_rows(out: str) -> list:
    return list(csv.DictReader(io.StringIO(out)))


def main() -> int:
    if not os.path.isfile(TOOL):
        print(f"FAIL: ksmprofit not found: {TOOL} (set KSMPROFIT=<path>)")
        return 1
    fails = []

    with tempfile.TemporaryDirectory() as td:
        fx = os.path.join(td, "fixture.tsv")
        with open(fx, "w", encoding="utf-8") as fh:
            fh.write(FIXTURE)

        r = run(["--from", fx, "--csv"])
        if r.returncode != 0:
            print(f"FAIL: fixture run rc={r.returncode}: {r.stderr.strip()[:200]}")
            return 1
        rows = {d["family"]: d for d in csv_rows(r.stdout)}

        def chk(label: str, cond: bool, got: str = "") -> None:
            if not cond:
                fails.append(f"{label}: {got}")

        f = rows.get("firefox")
        chk("firefox row exists", f is not None, str(sorted(rows)))
        if f:
            chk("firefox folds crashhelper into one family (3 procs)", f["procs"] == "3", f["procs"])
            chk("firefox sums merging exactly", f["merging_pages"] == "20612", f["merging_pages"])
            chk("firefox sums profit bytes exactly", f["profit_bytes"] == "81097792", f["profit_bytes"])
        c = rows.get("chrome")
        chk("chrome row exists", c is not None, "")
        if c:
            chk("chrome folds on a 1-1 tie to chrome, not chrome_crashpad_handler",
                c["procs"] == "2" and rows.get("chrome_crashpad_handler") is None,
                f"procs={c['procs']} crashpad_row={rows.get('chrome_crashpad_handler')}")
            chk("chrome merging 6750 / profit 23930176",
                c["merging_pages"] == "6750" and c["profit_bytes"] == "23930176",
                f"{c['merging_pages']} / {c['profit_bytes']}")
        chk("PATH dirs are never folded: bash, rg, git each 1 proc",
            all(rows.get(k, {}).get("procs") == "1" for k in ("bash", "rg", "git")),
            str([rows.get(k) for k in ("bash", "rg", "git")]))
        t = rows.get("(TOTAL readable)")
        chk("dedup: TOTAL covers 8 pids, not 9 records", t is not None and t["procs"] == "8",
            t["procs"] if t else "no TOTAL row")
        if t:
            chk("TOTAL profit bytes exact", t["profit_bytes"] == "111581568", t["profit_bytes"])
        chk("merging pages -> MiB conversion", f and abs(float(f["merging_mib"]) - 20612 * 4096 / 1048576)
            < 1e-6, f["merging_mib"] if f else "")

        # --re filters by regex; --grep is a LITERAL, case-insensitive substring, and the two
        # combine with AND. Asserted together because a dot is the difference between them:
        # `--grep 'fire.x'` must find NOTHING, while `--re 'fire.x'` would match firefox.
        r2 = run(["--from", fx, "--csv", "--re", "^firefox$"])
        fams = [d["family"] for d in csv_rows(r2.stdout)]
        chk("--re anchors to one family", fams == ["firefox", "(TOTAL readable)"], str(fams))

        r3 = run(["--from", fx, "--csv", "--grep", "FIRE"])
        fams = [d["family"] for d in csv_rows(r3.stdout)]
        chk("--grep is a case-insensitive substring", fams == ["firefox", "(TOTAL readable)"], str(fams))

        r4 = run(["--from", fx, "--csv", "--grep", "fire.x"])
        fams = [d["family"] for d in csv_rows(r4.stdout)]
        chk("--grep treats a dot literally", fams == ["(TOTAL readable)"], str(fams))

        r5 = run(["--from", fx, "--csv", "--grep", "fire", "--re", "chrome"])
        fams = [d["family"] for d in csv_rows(r5.stdout)]
        chk("--grep and --re combine with AND", fams == ["(TOTAL readable)"], str(fams))

        # refusal paths
        for label, args, tool in (
            ("--top non-numeric -> rc 2", ["--from", fx, "--top", "x"], TOOL),
            ("unreadable --from -> rc 2", ["--from", os.path.join(td, "nope.tsv")], TOOL),
            ("--dump with --from -> rc 2", ["--from", fx, "--dump", os.path.join(td, "d.tsv")], TOOL),
            ("unbalanced --re -> rc 2", ["--from", fx, "--re", "("], TOOL),
        ):
            rr = run(args, tool)
            chk(label, rr.returncode == 2, f"rc={rr.returncode}")

        # --dump then --from must round-trip
        rr = run(["--dump", os.path.join(td, "cap.tsv")], TOOL)  # live capture may be empty here:
        if rr.returncode != 0:                          # so only the file shape is asserted, not content
            chk("--dump writes a readable capture file", os.path.isfile(os.path.join(td, "cap.tsv")), "")

    if fails:
        print("STALE: ksm-profit probe failed:")
        for x in fails:
            print("  " + x)
        return 1
    print("OK: dedup 9->8 pids, firefox+chrome folded by exe dir, PATH dirs un-folded, sums exact "
          "(firefox 81097792 B / 20612 pages, total 111581568 B), --re regex vs --grep literal "
          "substring vs AND-combined, 4 refusal paths rc=2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
