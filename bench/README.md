# bench: measure what your lane is worth

`battery.py` runs the same task four ways in four isolated headless OpenCode sessions and reads the
token totals out of each run's own session DB:

| treatment | what the agent had |
|---|---|
| **baseline** | no lane at all: no skill, no index, no `llamp-index`, no lane bin on PATH, AGENTS.md without the llamp section |
| **create** | a lane with the relevant index entry **and its binary removed**, so the program must be written |
| **extend** | a lane at a commit where the program exists but the feature the task needs does not, so the feature must be added to it |
| **reuse** | the lane as it is now: the program already answers the task |

Each primary run is followed, in the **same workspace, lane copy and DB**, by a second task; baseline
gets one too, so the control pays its own re-derivation cost twice. The follow-up is where a lane's
advantage is largest, and it is the number a lane's value should be judged on.

This is the harness that produced the published GGUF battery (lane `REPORT.md`, four treatments × two
tasks on one local model). Nothing here needs that battery's fixtures: `specs/synth.json` synthesizes
its own weight files.

## Run it

```bash
cd <lane root>
python3 bench/battery.py prep --dir /tmp/battery --spec bench/specs/synth.json \
        --model <provider/model#variant> --provider-config ~/.config/opencode/opencode.jsonc
python3 bench/battery.py checklist --dir /tmp/battery --spec bench/specs/synth.json
for s in baseline create reuse; do            # then baseline-follow, create-follow, reuse-follow
    python3 bench/battery.py run $s --dir /tmp/battery --spec bench/specs/synth.json --timeout 1500
    python3 bench/battery.py measure $s --dir /tmp/battery --spec bench/specs/synth.json
done
python3 bench/collect.py --dir /tmp/battery --spec bench/specs/synth.json   # -> results.json + tables
python3 bench/grade.py --dir /tmp/battery --spec bench/specs/synth.json     # facts vs ground truth
```

Run the sessions **one at a time**. If your model is served locally on one decode stream, parallel
sessions queue on it and every number moves; sequential is the measurement.

A run needs `opencode` on PATH and a model your OpenCode install can actually reach — hence
`--provider-config`: each run gets its own `XDG_CONFIG_HOME`, so it sees only the config you copy in.

## The spec (every task, lane state and fact the battery uses)

A battery is one JSON file. `specs/synth.json` and `specs/gguf-accounting.json` are the two working
examples; copy one and edit it.

- `lanes`: scenario → `null` (no lane) or `{"commit": "<sha or HEAD>", "strip": "<entry name>",
  "strip_files": […], "drop_files": […]}`. `strip` removes that `### entry` from the lane copy;
  `drop_files` removes the binary too — **a create treatment without `drop_files` is a reuse run
  wearing a create label**, because the lane copy still ships the program. `extend` is optional: name
  a commit where the feature is missing, or leave the scenario out.
- `tasks`: the `primary` and `followup` prompt texts. They are pasted verbatim into every session,
  which is the whole point: only the treatment differs.
- `workspace_files`: the files copied into each run's workspace. With `synth` in the spec they are
  built by `prep`; otherwise supply them as `--fixture NAME=/path/to/file`.
- `facts` (optional): the grading checks — `[[label, [needle, …]], …]` per task, plus `line_checks`
  of the form `[label, anchor-in-line, label-that-must-appear, wrong-labels…]`. Without `facts` and
  without `synth`, `grade.py` has nothing to check: with synthesized fixtures the facts are generated
  from the writer's own accounting, so the ground truth is known by construction.

## What the numbers mean

`llamp-index cost` reads each run's DB and reports, per session: `prompt-side` (input + cache read +
cache write — everything the model was shown), `billed total` (prompt-side + output + reasoning),
tool calls, wall minutes, `bins_invoked`, `bins_touched` (read vs written), **`scripts_derived`**
(scripts the session *wrote*) and **`scripts_read`** (scripts it opened but did not write). That last
pair is the distinction the battery turns on: a session that ran last week's parser derived nothing,
and a session that wrote a new one derived everything again.

`prompt-side` is dominated by cache reads, so it tracks tool-call count more than it tracks
intelligence. Compare treatments with the same task text, and read the billed total next to it; the
ordering held in every battery run here.

Two things the split columns are for. First, **the cost is not one number**: in the battery's runs
`prompt-side` came out as exactly `input + cache read` (no cache-write metered), with cache reads 85–97 %
of it, while fresh `input` stayed within 1.4× across all four treatments. A treatment that re-reads a big
program and a treatment that writes a lot of prose have the same prompt-side total and different bodies.
Second, **dollars are a separate translation**, because the token classes do not cost the same: at a
provider's published per-MTok rates (this model, 2026-12-05: input 0.15, output 0.47 with reasoning
billing as output, cache read 0.016, cache creation 0.20) the control's 1.54 M cache-read tokens are one
third of its bill, and reuse's 7.31× token saving reads 5.56× in money. `cost` reports the counts, and
`cost --rates input,output,cache_read[,cache_write]` does that translation for you, printing a priced
line per session and a priced rollup column; pass it the rates you are actually quoted, and read the
dollars as `tokens × rate`, never as a bill. A locally served model bills nothing at all — with no
`--rates` the tool prints no dollars, which is why every figure in the report is a token figure first.

## Isolation (what makes a run's number mean anything)

- per run: `XDG_CONFIG_HOME` (AGENTS.md + provider config), `XDG_DATA_HOME` (its own DB),
  `XDG_STATE_HOME`, `TMPDIR`, and its own `HOME` — `$HOME` inside a run cannot see a real `~/.agents`
  or `~/.claude`;
- PATH contains only that treatment's lane bins, so a lane the treatment must not have is not
  reachable by name;
- lanes are `git archive` extractions of pinned commits into the battery directory: no agent can
  write to a real lane or a real index, and a lane copy a run *did* edit (the extend treatment)
  survives for its own follow-up;
- the no-lane control is measured with needles from the **full private index**: that is the
  contamination check. If a control ran an indexed bin from anywhere, its `bins_invoked` would not be
  empty;
- per-run scratch, so one run's leftover script cannot help a later run.

## What the battery does not measure

Answer quality is graded only as presence-of-a-number (`grade.py`), so it catches a wrong region split
or a mislabelled dtype but not plausible prose that happens to quote a true figure. One session per
treatment is one sample: the direction of a 3× or 12× is trustworthy, its third digit is not. A model
that writes better scripts than the lane's program would invert the ranking, and the control still
gets whatever else is installed on the machine (`/usr/bin/convert_hf_to_gguf.py` was readable in every
treatment here) — a "no lane" control is not a "no tooling" control.

## Files

- `bench/battery.py` — the harness: `prep` (lane copies, fixtures, AGENTS.md, facts) · `checklist`
  (proves the isolation held) · `run` · `measure` · `extract` · `smoke`
- `bench/collect.py` — per-session token table + savings against the control, → `results.json`
- `bench/grade.py` — facts vs each answer's whole published text
- `bench/specs/` — `synth.json` (self-contained, synthesized fixtures) and `gguf-accounting.json`
  (the published battery: pinned lane commits, hand-written facts, bring your own weight files)
- `selftests/token-battery.py` — the probe: the synthesized GGUFs close under the lane's own byte
  accountant, and the planted one-byte difference is found in the right tensor at the byte the writer
  chose
