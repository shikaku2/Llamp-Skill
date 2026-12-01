#!/usr/bin/env python3
"""Which processes PROFIT from kernel same-page merging (KSM), and by how much.

Canonical copy: the llamp lane, apps/llamp/bin/ksmprofit.py (public repo
github.com/shikaku2/Llamp-Skill), registered in `llamp.md` as `bin: bin/ksmprofit.py` so a
clone resolves its own copy. ~/ksmprofit.py is a symlink into it; ~/ksmprofit.sh is the superseded
bash version (forced sudo, grouped by `comm`, one browser split into ~10 rows).

Why this exists: KSM credits pages that are byte-identical to another process, so the RSS
a benchmark reads is NOT the footprint that process actually pays for. Measured on a box
running a llama.cpp-family service (2026-11-29): it read 549 MB under merging vs 2,338 MB
honest with `MemoryKSM=no`, so merging hid ~1.8 GB of one process. `ksm_process_profit` IS that deflation, so this tool answers the question a
memory benchmark has to ask first: *how much of this RSS number is being credited away?*

Field units, measured live on firefox main (pid 216259, 2026-11-30):
    ksm_rmap_items      180213   map entries
    ksm_merging_pages   15586    pages, x4096   -> 63.8 MiB merged
    ksm_process_profit  60510912 BYTES credited away -> 57.7 MB, on a VmRSS of 879148 kB
    (so that process's own RSS read is ~7% light; a forked family is far worse)

light% is an UPPER BOUND on the RSS lie, not the lie itself: ksm_process_profit counts pages
credited to ANY sibling, including file-backed pages that never entered this process's VmRSS.
Measured here (2026-11-30): opencode-pty reports 209% of its own RSS, and restic has 1.72 GB
credited while its VmRSS reads 3.5 GB. Use the number to decide whether an RSS read is
trustworthy at all - not as an amount to subtract from one.

How to run a process - and its whole child tree - with NO merging, so the RSS you read is the
honest one: KSM is a per-UNIT cgroup property, so turning it off is a systemd job, not an env var.
- A long-running service: put `MemoryKSM=no` in the unit's [Service] section (this is exactly
  what the llama.cpp serving units do; measured 549 MB merged vs 2,338 MB honest).
- An ad-hoc script plus every process it forks:
      systemd-run --user -p MemoryKSM=no ./script.sh
  Use --user on an unprivileged box; the system scope needs root and answers "Access denied".
  (systemd >= 255; --collect/--pipe/--wait as usual.)
Because it is a cgroup property, the script AND every child it spawns stay in that unit's cgroup and
inherit the flag, which is why the one setting fixed a whole process FAMILY, not only the parent.
A system-wide default also exists (`DefaultMemoryKSM=` in system.conf); prefer the per-unit form
so you do not disable merging for every unit on the box.

Grouping, and why a naive per-`comm` version was wrong. `comm` is TRUNCATED to 15 chars
(`chrome_crashpad_handler` reads as `chrome_crashpad`), and both browsers rename their children
-   firefox: "Isolated Web Co", "WebExtensions", "Privileged Cont", "RDD Process",
          "Utility Process", "Socket Process", "crashhelper", "compositor", "wayland-cl", "AudioEngine"
-   chrome: comm stays "chrome" for --type=zygote / gpu-process / utility children, plus
          "chrome_crashpad_handler" and "chrome-sandbox"
so ONE browser shows up as many rows. Chrome needs no name table precisely because it does
something similar to firefox but keeps its comm stable - the fold below is name-independent:
families are folded by the DIRECTORY the executable lives in, to the program that directory
holds most often, so /usr/lib/firefox/{firefox,crashhelper} -> firefox and
/opt/google/chrome/{chrome,chrome_crashpad_handler} -> chrome. Directories on $PATH are
NEVER folded: merging bash, rg and git into one row would be a fiction, not a process family.
Records are DEDUPED by pid and SUMMED per family. The fold uses /proc/PID/exe, never comm.

Usage: ksmprofit [--dump FILE | --from FILE] [--csv] [--grep PAT] [--re REGEX]
           [--top N] [--roles]
  --dump FILE   write the per-pid records once, replay them forever with --from
  --from FILE   read a dump instead of /proc - no privileges at all (what the probe feeds it)
  --csv         machine-readable rows: family,procs,merging_pages,merging_mib,
              profit_bytes,profit_mb,rss_kb,light_pct,names
  --roles       spell out the distinct names folded into a family (default: count only)
  --grep PAT    families whose row CONTAINS PAT, literally and case-insensitively
  --re  REGEX   families whose name or exe dir matches REGEX (validated: a bad regex REFUSEs)
  --grep and --re combine with AND. --top N keeps the N most profitable of what survives.

ksm_stat is mode 0400 owner-read: a non-owner sees nothing, an ordinary user sees only their
OWN processes. This script therefore does NOT re-exec under sudo (the .sh version did, and
died on a sudo prompt here); it says so instead. `sudo ksmprofit --dump /tmp/all.tsv` captures
other users' processes, and `--from` replays that capture without privileges ever again.
Exit codes: 0 normally, 2 on a refused argument. No third-party imports.
"""
from __future__ import annotations

import csv
import os
import re
import sys
from pathlib import Path

PAGE = 4096
MB = 1048576


def read_live() -> list[dict]:
    """One record per process whose ksm_stat is readable (i.e. owned by me, or root)."""
    out = []
    for ksm in Path("/proc").glob("[0-9]*/ksm_stat"):
        pid = int(ksm.parts[2])  # Path parts are / , proc , <pid> , ksm_stat
        try:
            fields = {}
            for raw in ksm.read_text(errors="ignore").splitlines():
                key, _, val = raw.partition(" ")
                fields[key] = val
            merging = int(fields.get("ksm_merging_pages", 0))
            profit = int(fields.get("ksm_process_profit", 0))
            if not (merging or profit):
                continue
            comm = Path(f"/proc/{pid}/comm").read_text(errors="ignore").strip("\x00 \n")
            exe = os.readlink(f"/proc/{pid}/exe")
            rss_kb = 0
            for raw in Path(f"/proc/{pid}/status").read_text(errors="ignore").splitlines():
                if raw.startswith("VmRSS:"):
                    rss_kb = int(raw.split()[1])
                    break
        except OSError:
            continue  # the process exited mid-scan; that is normal, not an error
        out.append({"pid": pid, "comm": comm, "exe": exe, "merging": merging,
                    "profit": profit, "rss_kb": rss_kb})
    return out


def read_dump(path: Path) -> list[dict]:
    """Replay a capture: pid, comm, exe, merging, profit, rss_kb (rss_kb optional/old)."""
    out = []
    for line in path.read_text(errors="ignore").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 5:
            continue
        try:
            out.append({"pid": int(f[0]), "comm": f[1], "exe": f[2],
                        "merging": int(f[3]), "profit": int(f[4]),
                        "rss_kb": int(f[5]) if len(f) > 5 else 0})
        except ValueError:
            continue
    return out


def write_dump(path: Path, recs: list[dict]) -> None:
    lines = ["\t".join([str(r["pid"]), r["comm"], r["exe"], str(r["merging"]),
                        str(r["profit"]), str(r["rss_kb"])]) for r in recs]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def families(recs: list[dict]) -> tuple[dict, int, int]:
    """Dedupe by pid, fold each non-PATH executable dir to its majority program, sum."""
    pathdirs = {d for d in os.environ.get("PATH", "").split(os.pathsep) if d} | {
        "/usr/bin", "/usr/local/bin", "/bin", "/usr/sbin", "/sbin", "/usr/libexec"}
    seen, rec_by_pid = set(), {}
    dup = 0
    for r in recs:
        if r["pid"] in seen:
            dup += 1
            continue
        seen.add(r["pid"])
        rec_by_pid[r["pid"]] = r
    dir_names: dict[str, dict[str, int]] = {}
    for r in rec_by_pid.values():
        exe = r["exe"] or "?"
        base = exe.rsplit("/", 1)[-1]
        d = exe.rsplit("/", 1)[0] if "/" in exe else "?"
        r["_dir"], r["_base"] = d, base
        names = dir_names.setdefault(d, {})
        names[base] = names.get(base, 0) + 1
    fold = {}
    for d, names in dir_names.items():
        # A dir on PATH holds unrelated programs: never fold it. A private install dir
        # (/usr/lib/firefox, /opt/google/chrome) holds one program's family, so fold to the
        # name that appears most often; ties break on "how many sibling names start with it"
        # (chrome beats chrome_crashpad_handler on a 1-1 split) and then on shortest, so the
        # family is always the parent program and never one of its helpers.
        if d in pathdirs or d in ("", "?"):
            fold[d] = ""
        else:
            scored = [(c, sum(1 for o in names if o.startswith(b)), -len(b), b)
                      for b, c in names.items()]
            fold[d] = max(scored, key=lambda t: (t[0], t[1], t[2]))[3]
    agg = {}
    for r in rec_by_pid.values():
        fam = fold[r["_dir"]] or r["_base"]
        a = agg.setdefault(fam, {"procs": 0, "merging": 0, "profit": 0, "rss_kb": 0,
                                 "names": [], "dirs": set()})
        a["procs"] += 1
        a["merging"] += r["merging"]
        a["profit"] += r["profit"]
        a["rss_kb"] += r["rss_kb"]
        a["dirs"].add(r["_dir"])
        if r["_base"] not in a["names"]:
            a["names"].append(r["_base"])
    return agg, dup, len(rec_by_pid)


def main(argv: list[str]) -> int:
    dump = frm = grepf = reopf = None
    top, csvout, roles, show_total = 0, False, False, True
    i = 0  # main() receives sys.argv[1:], so the first flag is index 0
    while i < len(argv):
        a = argv[i]
        if a in ("-h", "--help"):
            print(__doc__)
            return 0
        elif a == "--dump":
            dump = argv[i + 1] if i + 1 < len(argv) else None
            if not dump:
                print("REFUSE: --dump needs a file", file=sys.stderr)
                return 2
            i += 2
        elif a == "--from":
            frm = argv[i + 1] if i + 1 < len(argv) else None
            if not frm:
                print("REFUSE: --from needs a file", file=sys.stderr)
                return 2
            i += 2
        elif a == "--csv":
            csvout, i = True, i + 1
        elif a == "--roles":
            roles, i = True, i + 1
        elif a == "--no-total":
            show_total, i = False, i + 1
        elif a == "--grep":
            grepf = argv[i + 1] if i + 1 < len(argv) else None
            if grepf is None:
                print("REFUSE: --grep needs a pattern (a literal substring; use --re for a regex)",
                      file=sys.stderr)
                return 2
            i += 2
        elif a == "--re":
            reopf = argv[i + 1] if i + 1 < len(argv) else None
            if reopf is None:
                print("REFUSE: --re needs a pattern", file=sys.stderr)
                return 2
            try:
                re.compile(reopf)
            except re.error as exc:
                print(f"REFUSE: bad --re regex ({exc})", file=sys.stderr)
                return 2
            i += 2
        elif a == "--top":
            raw = argv[i + 1] if i + 1 < len(argv) else ""
            if not raw.isdigit():
                print("REFUSE: --top needs a number", file=sys.stderr)
                return 2
            top, i = int(raw), i + 2
        else:
            print(f"REFUSE: unknown option {a} (see --help)", file=sys.stderr)
            return 2

    if dump and frm:
        print("REFUSE: --dump and --from are alternatives", file=sys.stderr)
        return 2
    if frm and not Path(frm).is_file():
        print(f"REFUSE: cannot read --from file {frm}", file=sys.stderr)
        return 2

    recs = read_dump(Path(frm)) if frm else read_live()
    if dump:
        write_dump(Path(dump), recs)
        print(f"dumped {len(recs)} record(s) -> {dump}", file=sys.stderr)
    if not recs and not frm and os.geteuid() != 0:
        print("note: no ksm_stat readable. Those files are 0400 owner-read, so only a process's"
              " owner can see its record; run as root to see other users'.", file=sys.stderr)
        return 0

    agg, dup, npids = families(recs)
    rows = []
    for fam, a in agg.items():
        light = (a["profit"] / (a["rss_kb"] * 1024) * 100) if a["rss_kb"] else 0.0
        rows.append([fam, a["procs"], a["merging"], a["merging"] * PAGE / MB, a["profit"],
                     a["profit"] / MB, a["rss_kb"], light, len(a["names"]),
                     " ".join(a["names"]), ", ".join(sorted(a["dirs"]))])
    rows.sort(key=lambda r: -r[4])
    if grepf:                       # literal substring, case-insensitive: the friendly default
        needle = grepf.lower()
        rows = [r for r in rows if needle in f"{r[0]} {r[10]}".lower()]
    if reopf:                       # regex over the family name or the exe dir
        rows = [r for r in rows if re.search(reopf, r[0]) or re.search(reopf, r[10])]
    if top:
        rows = rows[:top]
    tm = sum(a["merging"] for a in agg.values())
    tp = sum(a["profit"] for a in agg.values())
    tr = sum(a["rss_kb"] for a in agg.values())
    tot = ["(TOTAL readable)", npids, tm, tm * PAGE / MB, tp, tp / MB, tr,
           (tp / (tr * 1024) * 100) if tr else 0.0,
           len({n for a in agg.values() for n in a["names"]}), "", ""]

    if csvout:
        w = csv.writer(sys.stdout)
        w.writerow(["family", "procs", "merging_pages", "merging_mib", "profit_bytes",
                    "profit_mb", "rss_kb", "light_pct", "names", "names_list", "exe_dirs"])
        for r in rows + ([tot] if show_total else []):
            w.writerow(r)
    else:
        # one format string for the header and the rows, so the columns cannot drift apart
        rowf = "%-20s %5s %9s MB %8s MB %8s MB %5s%%  %s"
        print(f"{len(agg)} family(s) over {npids} process(es)"
              + (f", {dup} duplicate record(s) deduped" if dup else "")
              + f"  total profit {tot[5]:.1f} MB")
        print(rowf % ("FAMILY", "procs", "merged", "profit", "RSS", "light", "names"), flush=True)
        for r in rows + ([tot] if show_total else []):
            print(rowf % (r[0][:20], r[1], f"{r[3]:.1f}", f"{r[5]:.1f}", f"{r[6] / 1024:.0f}",
                          f"{r[7]:.1f}",
                          (f"{r[8]} names" if not roles else " ".join(r[9].split()[:6]))
                          + ("  <- all readable" if r[0] == "(TOTAL readable)" else f"  {r[10][:44]}")))
        print("\nlight% is an UPPER BOUND on the RSS lie, not the lie itself: ksm_process_profit\n"
              "counts pages credited to ANY sibling, including file-backed pages that never entered\n"
              "this process's VmRSS - measured here, opencode-pty reported 209% of its own RSS. Use it\n"
              "to decide whether an RSS number is trustworthy, not as a subtraction from one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
