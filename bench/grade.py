#!/usr/bin/env python3
"""Grade a battery's answers against its facts.

Grading reads the agent's whole published text (every assistant text part it emitted, in order), not
only its last message: an agent that printed the tensor table in one turn and the byte comparison in
the next has still answered the task. A number it never published anywhere is a real gap.

Facts come from `<battery dir>/facts.json` (written by `battery.py prep` when the fixtures are
synthesized, or taken from the spec's "facts" otherwise):

  {"primary":   [[label, [needle, …]], …],        # every needle must appear somewhere in the text
   "followup":  [[label, [needle, …]], …],
   "line_checks": [[label, needle_in_line, needle_in_same_line, wrong1, …], …]}

Each check is presence-of-a-number, because every ground-truth fact worth grading here is a specific
integer: a wrong region split, a missed tensor, or a guessed first-difference byte shows up as a
missing or wrong number. `line_checks` catch a label that is present but attributed wrongly — a dtype
named on a line that does not name the tensor it belongs to is a self-built enum off by one.

Usage: grade.py --dir <battery dir> [--spec specs/synth.json] [scenario …]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from battery import Battery  # noqa: E402


def norm(text: str) -> str:
    return re.sub(r"[,\s_.]", "", text).lower()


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
    ap.add_argument("scenario", nargs="*", help="default: every scenario in the spec's order")
    parsed = ap.parse_args()
    parsed.fixtures = {}
    for item in parsed.fixture:
        name, _, path = item.partition("=")
        parsed.fixtures[name] = path
    b = Battery(parsed)
    facts_file = b.dir / "facts.json"
    facts = json.loads(facts_file.read_text(encoding="utf-8")) if facts_file.exists() else b.spec.get("facts")
    if not facts:
        raise SystemExit(f"no facts: neither {facts_file} nor a \"facts\" block in {parsed.spec}")
    line_checks = facts.get("line_checks") or []

    worst = 0
    for scenario in (parsed.scenario or b.order):
        checks = facts["followup" if scenario.endswith("-follow") else "primary"]
        path = b.run_dir(scenario) / "answers" / f"{b.title(scenario)}.transcript.md"
        if not path.exists():
            print(f"{scenario:16s} (no answer file yet: {path})")
            continue
        raw = path.read_text(encoding="utf-8")
        text = norm(raw)
        hits, misses = 0, []
        for label, needles in checks:
            missing = [n for n in needles if norm(n) not in text]
            if missing:
                misses.append(f"{label} (missing {', '.join(missing)})")
            else:
                hits += 1
        if not scenario.endswith("-follow"):
            for check in line_checks:
                label, anchor, needle, *wrong = check
                lines = [ln for ln in raw.splitlines() if norm(anchor) in norm(ln)]
                if any(norm(needle) in norm(ln) for ln in lines):
                    hits += 1
                else:
                    named = sorted({w for ln in lines for w in wrong if norm(w) in norm(ln)})
                    misses.append(f"{label} (lines name {named or 'no such label'})")
        total = len(checks) + (len(line_checks) if not scenario.endswith("-follow") else 0)
        worst = max(worst, total - hits)
        print(f"{scenario:16s} {hits}/{total} facts")
        for m in misses:
            print(f"                 miss: {m}")
    return 1 if worst else 0


if __name__ == "__main__":
    sys.exit(main())
