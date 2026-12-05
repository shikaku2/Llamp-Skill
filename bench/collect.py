#!/usr/bin/env python3
"""Collect a battery's token numbers out of each run's own session DB into one table.

Every run has its own isolated DB, so this is a read of a handful of small DBs; the numbers are the
same ones `llamp-index cost` prints per session. prompt-side = input + cache read + cache write, i.e.
everything the model was shown; billed total = prompt-side + output + reasoning.

The needles come from each treatment's own lane index, except for the no-lane control, which is
measured against the full private index: that is the contamination check, because a control that ran
an indexed bin from anywhere at all would show up in its `bins run` line.

Usage: collect.py --dir <battery dir> [--spec specs/synth.json] [--cli <llamp-index>]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from battery import Battery  # noqa: E402


def rows(b: Battery, scenario: str) -> dict:
    db = b.db_path(scenario)
    if not db.exists():
        raise SystemExit(f"no DB at {db}: run `battery.py run {scenario} --dir {b.dir}` first")
    out = subprocess.run([sys.executable, str(b.cli), "--index", str(b.index_for(scenario)), "cost",
                          "--db", str(db), "--json"], capture_output=True, text=True, check=True).stdout
    for row in json.loads(out)["sessions"]:
        if row["title"] == b.title(scenario):
            return row
    raise SystemExit(f"no session titled {b.title(scenario)} in {db}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=str(Path.cwd() / "token-battery"))
    ap.add_argument("--spec", default=str(HERE / "specs" / "synth.json"))
    ap.add_argument("--repo", default=None)
    ap.add_argument("--cli", default=None)
    ap.add_argument("--meter", default=None)
    ap.add_argument("--private-index", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--provider-config", default=None)
    ap.add_argument("--fixture", action="append", default=[])
    ap.add_argument("--timeout", type=int, default=1500)
    parsed = ap.parse_args()
    parsed.fixtures = {}
    for item in parsed.fixture:
        name, _, path = item.partition("=")
        parsed.fixtures[name] = path
    b = Battery(parsed)
    table = []
    for scenario in b.order:
        r = rows(b, scenario)
        t = r["tokens"]
        table.append({
            "scenario": scenario,
            "prompt_side": r["prompt_side_tokens"],
            "billed_total": r["billed_total_tokens"],
            "input": t["input"], "cache_read": t["cache_read"], "output": t["output"],
            "reasoning": t["reasoning"], "tool_calls": r["tool_calls"], "wall_min": r["wall_minutes"],
            "bins_run": ", ".join(f"{k} {v}" for k, v in sorted((r.get("bins_invoked") or {}).items())) or "-",
            "bins_touched": ", ".join(f"{k} read{h.get('read', 0)}/written{h.get('written', 0)}"
                                      for k, h in sorted((r.get("bins_touched") or {}).items())) or "-",
            "scripts_written": ", ".join(Path(p).name for p in (r.get("scripts_derived") or [])) or "-",
            "scripts_read": ", ".join(Path(p).name for p in (r.get("scripts_read") or [])) or "-",
        })
    (b.dir / "results.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")

    hdr = (f"{'scenario':16s} {'prompt-side':>12s} {'billed':>10s} {'input':>8s} {'cache-read':>11s} "
           f"{'output':>7s} {'reason':>7s} {'tools':>5s} {'wall':>6s}  bins run | bin reads/writes | "
           f"scripts written | scripts read")
    print(hdr)
    print("-" * len(hdr))
    for r in table:
        print(f"{r['scenario']:16s} {r['prompt_side']:>12,} {r['billed_total']:>10,} {r['input']:>8,} "
              f"{r['cache_read']:>11,} {r['output']:>7,} {r['reasoning']:>7,} {r['tool_calls']:>5} "
              f"{r['wall_min']:>6}  {r['bins_run']} | {r['bins_touched']} | {r['scripts_written']} | "
              f"{r['scripts_read']}")

    def ps(scen: str) -> int:
        return sum(r["prompt_side"] for r in table if r["scenario"] == scen)

    def bt(scen: str) -> int:
        return sum(r["billed_total"] for r in table if r["scenario"] == scen)

    primaries = [s for s in b.order if not s.endswith("-follow")]
    follows = [s for s in b.order if s.endswith("-follow")]
    print()
    print("---- prompt-side tokens, both tasks per treatment ----")
    print(f"{'treatment':12s} {'primary':>11s} {'follow-up':>11s} {'both':>12s} {'billed both':>12s} "
          f"{'vs control':>11s}")
    control = sum(ps(s) for s in b.order if s.startswith("baseline"))
    for name in primaries:
        pair = [name, f"{name}-follow"]
        both = sum(ps(s) for s in pair if ps(s))
        billed = sum(bt(s) for s in pair if bt(s))
        print(f"{name:12s} {ps(name):>11,} {ps(f'{name}-follow'):>11,} {both:>12,} {billed:>12,} "
              f"{(control / both if both else 0):>10.2f}x")
    print()
    print("---- savings against the no-lane control (prompt-side tokens) ----")
    for label, group in (("primary task", primaries), ("follow-up task", follows)):
        ctrl_name = next((s for s in group if s.startswith("baseline")), None)
        if not ctrl_name:
            continue
        c = ps(ctrl_name)
        for other in group:
            if other == ctrl_name:
                continue
            v = ps(other)
            print(f"{label:14s} {other:16s} {v:>10,} vs control {c:>10,}  {c - v:>+10,} tokens  "
                  f"{(c / v if v else 0):.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
