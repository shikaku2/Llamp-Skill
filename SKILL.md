---
name: llamp
description: "llamp — an index of small programs that already exist and work (`llamp.md`), plus an optional maintenance CLI (`bin/llamp-index`). Check the index before writing any script that might already exist; offer a useful script as an llamp after a task. Prefer extending an existing llamp's bin over adding a new one."
---

# llamp: never re-derive a program that exists

An **llamp** is one entry in `llamp.md`: a `what` line, a `when` line, and the path to a program
that already exists and works. The index is plain markdown — that file *is* the lane. Programs
live in `bin/`, environments in `venvs/`.

On this machine the live index is `~/.agents/llamp/llamp.md`. It can be a symlink into the repo
checkout (one index, a plain clone) OR a real file the owner keeps outside git as a fuller private
lane, with the repo holding a smaller public skeleton. In the private-lane layout the CLI is a
symlink into the repo, so its default index follows that link to the SKELETON — `check`/`selftest`
now print `index: <file>` and warn if a different `llamp.md` sits beside them. Edit a real file in
whichever lane you mean; pass `--index` before the subcommand to name it.
Read it before writing a script that might do the same job.

## The two hooks, as habits

- **Pre-task:** read the index (or run `bin/llamp-index check "<the task you are starting>"`).
  If an entry is in scope, USE its `bin` and read that program's `--help` instead of writing code.
- **Post-task:** sweep the scratch dirs (`/tmp/opencode`, `~/.cache/opencode/tmp` — tmpfs is
  cleared at reboot, the cache dir is aged 7 d, so the window is days, not forever). If a script
  outlived its task and generalizes, add it to the index. `bin/llamp-index review` prints a
  verdict per script: `NEW` or `UPDATE <existing name>`. Deciding whether it generalizes is yours;
  the tool never promotes on your behalf.

## Entry format

One `### name` section, one field per line. Keep the field names exactly:

```markdown
### gguf-llamp
- what: read and WRITE weight files in one program — byte accountant (GGUF and safetensors: section account, KV/config metadata, tensor dims+dtype+offsets+absolute `@file` byte, payload sha256, per-tensor comparison across two files `--same-tensors`, quant block geometry `--block-sizes`), plus the writer verbs `extract`/`merge`/`frankenstein`/`list`/`align`/`dedup`; a URL works wherever a FILE does (read by byte ranges, never downloaded)
- when: any GGUF or safetensors/HF checkpoint size, completeness, splicing, quant-merge, alignment or duplicate-tensor question; before hand-writing ANY weight-file header parser
- bin: bin/gguf-llamp
- env: bin: stdlib only; selftest: its writer probes need gguf-py as an independent fixture-writer/reader — auto-discovers an interpreter that has it and re-execs, exits 2 (NO SAMPLE, not drift) if none exists
- selftest: selftests/gguf-llamp.py
- tier: measured
- notes: total file size is NOT a correctness signal; the anchor is (n_tensors, payload region).
  And a byte account that closes proves SIZE, not content: a remote copy whose cursor never
  advanced tiled the first 16 MiB over a tensor's whole span, closed at 0 leftover, matched
  --same-tensors, and the model answered [1]nan
- updated: 2026-12-02T00:00:00
```

## Rules that keep it honest

1. **Prefer editing an entry to adding one.** A new capability is usually a new *feature of an
   existing program* — the GGUF byte accountant gained `--keys`/`--tensors`/`--sha`, then
   `--same-tensors` and `--block-sizes`, and in 2026-12-24 absorbed the writer that used to
   import it (parser, block-geometry table and range reader — one copy shared by both halves);
   it never forked into six, and the two old command names are symlinks to the merged file.
2. **Never copy a program that has a canonical home.** If that home is outside the lane, index the
   path where it lives (`bin: /abs/path`, `bin-external: true`) — the original owns the bug fixes, and
   a copy forks them. If you want the program versioned instead, MOVE its home INTO the lane: keep it
   at `bin/<name>`, index it RELATIVE (`bin: bin/<name>`), and leave a symlink at the old path so the
   command keeps working and there is still one copy of the file. A merged program keeps the
   names it swallowed the same way: `~/.local/bin/gguf-sections` and `~/.local/bin/gguf-writer`
   are symlinks to `bin/gguf-llamp`, so an old command line runs the merge and the code stays
   one file. Both forms are live: `gguf-llamp` and `ksmprofit.py` are tracked in the lane
   (`~/.local/bin/gguf-llamp` and `~/ksmprofit.py` are symlinks into it), while `unittest-parallel` points at pipx's install (`~/.local/bin/unittest-parallel`,
   its venv under `~/.local/share/pipx/venvs/`), which owns its fixes: the lane indexes the command and
   vendors nothing.
3. **Probe before trusting.** A `selftest` runs the bin on a real sample and reports its own code —
   the one **Exit contract** every probe obeys: **0** verified; **1** FAILED, shown as `STALE` — do not
   use that llamp until the bin or its probe is fixed, since drift (a moved path, a renumbered enum,
   a broken build) is normal and the probe is what makes it visible; **2** COULD NOT MEASURE *HERE*,
   shown as `NO SAMPLE` — no sample file or no privilege, a fact about the machine and not about the bin:
   go get the sample (`LLAMP_GGUF_SAMPLE=<path>`, `LLAMP_GGUF_ROOTS=…`) instead of demoting a working tool.
   A probe that SEARCHES for its sample owns one more failure mode: the file it picks can change
   underneath it, and then a claim about the sample fails while the bin is fine. Name the size rule, give it a
   WINDOW rather than only a floor, and print what was measured — `selftests/gguf-llamp.py` wants a .gguf
   between 10 MiB and 10 GiB (big enough to be weights, small enough to `--compare`: a 328 KB control vector
   became the smallest file in its root and it was the CLAIM that failed; a 90 GB checkpoint is the mirror
   failure), and when nothing local fits it falls to a pinned test model instead of to whatever is there.
   Its ladder is: an in-window local file → the pinned model already cached and re-hashed → the pinned model
   fetched → only on an empty cache plus a failed fetch, the best local file whatever its size, flagged → NO
   SAMPLE. A downloaded sample is only trustworthy if it is HASH-VERIFIED on every use, and a test that wants
   the download path exercised injects a fetcher and a cache dir rather than dialing out.
   `tests/test_gguf_probe_sample.py` guards the ladder.
   An entry with no probe has a tier that is a claim, not a measurement. (This contract is *not* restated
   in the approve-time section below — read it once here.)
4. **A probe may BE the unit suite.** When the program is Python, `selftests/<name>.py` can run
   `tests/` and print the one line `selftest` expects: ONE implementation, two readers, so the
   sidebar's "measured" count and `unittest-parallel -s . -t . -p 'test_*.py'` in a terminal
   cannot disagree about what "this llamp works" means. Test the lane against ITSELF too —
   `tests/test_lane_hygiene.py` asserts no personal paths in public files, every entry's `bin`
   and `selftest` resolve, and a task sentence still routes to the right entry.
 4b. **A program that reaches the network takes its requests as ARGUMENTS.** `parse_remote(url, head=…,
   rng=…)` in a bin and `find_sample(fetch=…, cache=…)` in a probe: the real request shapes are measured
   once by hand and written into the entry's notes, and the tests then serve fixture bytes through that same
   code path — window growth, cap refusal, a published digest that is not a digest, a payload whose hash does
   not match. The live half of a probe is opt-in (`LLAMP_GGUF_LIVE_TEST=1`), and anything a run did not
   measure prints `NOT MEASURED` instead of a default verdict. A suite that needs a socket fails on a train;
   a suite that fakes one without injecting it tests nothing.
5. **Portability first: stdlib-only, no runtime.** An llamp is markdown plus an existing program. If
   a program needs an environment, its launcher names the interpreter by absolute path
   (`venvs/<name>/bin/python`), the **lock** travels and the venv never does — see `venvs/README.md`.
 5b. **A symlink is a convenience wrapper, never the portable artifact.** What git backs up and a clone
    resolves is a real file inside the lane (`bin/<name>`) or a lock (`venvs/<name>.lock`); the on-box
    command (`~/.local/bin/<name>`) is a symlink INTO that committed file, so there is one copy yet it
    is versioned. So "just symlink the script" is the wrong instinct for a tool the lane *owns*: put the
    source in `bin/` so it is backed up and clone-portable, symlink only the launcher, and record its
    environment as a `venvs/<name>.lock` (or pipx) rather than pointing at a foreign copy. Rule 2 is the
    exception: a program whose canonical home is another repo is *pointed at in place* (`bin-external:
    true`) and never copied, because a copy forks the upstream's fixes. Same for the index — edit a real
    file per lane, so a private full list is never silently the skeleton a symlink happens to name.
 5c. **A uv-ephemeral entry needs a lock and no venv:** `venvs/<name>.uv.lock` plus an `env:` note
    that *states* the command (`uv run --no-project --with <each line of the lock> …`). uv builds
    the environment per invocation in its own cache and deletes it at exit — a ~30 KB shim whose
    site-packages points into uv's content-addressed store, so package content is paid once and
    each run costs ~0.1 s (measured 2026-12-13, `tmon`). Two decisions the entry must declare,
    because uv makes them silently: `--no-project` (plain `uv run` in a directory with a
    `pyproject.toml` creates and syncs `.venv` *there*), and the interpreter (uv's managed default
    is hermetic; `--python <version>` takes the system interpreter *with its system site-packages*,
    so distro plugins join the run). Print both on every run, and probe the hermetic case.
    `llamp-index envs` looks for `<name>` + `<name>.lock` pairs, so "no venv" for such an entry is
    correct. Details: `venvs/README.md` rule 6.
6. **Tiers:** `unreviewed` (swept out of scratch, a machine registered it at your click) →
   `attested` (used once, by me) → `measured` (its selftest passes today) →
   `closed-form` (the rule is stated, inputs and units pinned). Widening a bin's parameters is a
   version bump; so is changing its `env:`, and both need a probe run before the entry is trusted again.

## The optional CLI

`bin/llamp-index` is deterministic bookkeeping only — no model calls, stdlib only:
`list check review add update selftest envs install seed recover cost pending`. It exists so the index cannot accumulate
typos (it refuses to index a `bin` or `selftest` path that is not there, and rewrites sections rather
than regenerating prose). Nothing here requires it: hand-editing `llamp.md` is a valid workflow, and a
failing probe is the real safety net.

- **`install`** wires a machine: appends the AGENTS.md blurb (idempotent), symlinks the skill and the
  lane into `~/.agents/`, keeps `venvs/` a real directory, and prints `CONFLICT` instead of touching
  anything that already exists; `--link-bins` puts one more symlink — in `--path-dir`, default
  `~/.local/bin` — behind each IN-LANE bin, so the commands are invocable without the lane owning a
  copy. Run `install --dry-run` first.
- **`seed`** bootstraps a machine that has already been used: it reads the harness session store for every
  script the model ever wrote, ranked by derivation cost, and marks each `NEW` or `UPDATE <existing>`.
  `--harness {opencode,codex,claude,all}` picks the store (OpenCode's SQLite DB is rich; Codex
  `~/.codex/sessions` and Claude Code `~/.claude/projects` carry fewer tool records, so their yield is
  thin and best-effort, and credentials / browser-VM state / vendored source under those roots are denied).
  The DB knows what was *written*, not what is *general* — so seed hands the judgement over (a triage
  prompt, or `--llm '<cmd>'` with candidates on stdin) and never writes the index itself.
- **`recover <path>`** rebuilds a script the scratch clock deleted: the DB keeps every `write` content
  and every `edit` diff, so replaying them in time order restores the last state the model had. It
  reports how many edits applied and how many missed — a partial reconstruction is never called exact.
- **`cost`** measures the claim the whole lane rests on: did having the program already there change
  what the session billed? For each session it reads the billed tokens out of the DB (prompt-side =
  input + cache read + cache write, everything the model was shown; billed total adds output +
  reasoning) and answers the index-specific half: which indexed bins the session actually **ran**,
  which ones it merely read or edited, and which scripts it derived from scratch instead — reported as two
separate lists, `scripts_derived` (a `write`, `edit` or a shell redirect created it) and `scripts_read`
(it opened an existing script and ran it): the whole reuse-versus-re-derive question turns on that
split, and `--json` prints full paths for each. Attribution
  is strict on purpose — only the executable slot of a shell command counts, so `grep -n gguf-llamp
  README.md` is not reuse and reading a bin's source is not running it; over-counting there is how a
  fake saving gets produced. The rollup groups the sessions by bin use and prints, per group, the mean
  prompt-side tokens beside the mean scripts derived and scripts read, then the gap between the groups,
  with the caveat beside it: the gap means anything only if the compared sessions are the same task,
  model and variant — which is what `bench/battery.py` arranges for you (see below). OpenCode's v2 DB only — a legacy store is refused and pointed at the token-meter entry
  (`opencode-sleep-bridge --tokens`), which is where plain per-session accounting, session-to-session
  deltas, and instruction hashes live. `cost` is the half that needs the INDEX; without the index it
  has nothing to compare the session against.
- **`pending refresh / approve N / deny N / clear`** is the queue that UI or a human acts on. `refresh`
  is the scratch sweep written to `~/.agents/llamp/pending.json` (declines and already-indexed bins are
  filtered inside the sweep, so a refused script is never offered again and `review` cannot drift from
  the queue). The sweep walks scratch like ripgrep walks a repo: a directory whose own files mark it a
  project (a `.git` dir, or a `pyproject.toml` / `setup.py` / `package.json` manifest) folds to ONE
  reported line with its script count, and generated dirs (`__pycache__`, `node_modules`, `venv*`,
  `build`, `dist`) are never descended — a checkout dropped in scratch is noise, not work (measured:
  one build dir produced 1720 of a 1768-row queue). `approve N` registers row N at tier `unreviewed` — the `what` is the script's own doc line,
  the `when` says where it was seen, and it REFUSES an `UPDATE`-verdict row with the `update --name …
  --bin …` command to run instead: extend a bin, do not fork it. `deny N` is a tombstone.
  A scratch script that NAMES a registered entry and predates its registration is reported
  `SUPERSEDED`, not offered: it is the earlier draft of a program the index already has (measured:
  a bash draft of `ksmprofit.sh` surfaced after the `ksm-profit` llamp was registered minutes
  later). A namesake NEWER than the registration is `UPDATE` — a real extend candidate.

## What a lane is worth: `bench/battery.py`

`cost` measures sessions you happened to run. `bench/battery.py` arranges the comparison instead of
hoping for one: the same task text, run four ways in four isolated headless OpenCode sessions —
**baseline** (no lane at all: no skill, no index, no lane bin on PATH), **create** (the index entry
*and its binary* removed, so the program must be written), **extend** (the lane at a commit where the
program exists but the feature the task needs does not), **reuse** (the lane as it is). Each primary
run is followed by a second task in the same workspace and DB, baseline included.

```bash
python3 bench/battery.py prep --dir /tmp/battery --spec bench/specs/synth.json --model <…>
python3 bench/battery.py checklist --dir /tmp/battery   # proves the isolation held
python3 bench/battery.py run baseline --dir /tmp/battery    # then measure, then baseline-follow, …
python3 bench/collect.py --dir /tmp/battery && python3 bench/grade.py --dir /tmp/battery
```

Read the ratios against the control, and read `scripts_derived` beside them: that is the difference
between a session that ran last week's parser and one that wrote a new one from scratch. Two rules
decide whether the number means anything — **run the sessions one at a time** (concurrent runs on one
served decode queue contend, and every figure moves), and **a create treatment must drop the binary,
not only the index entry** (a lane copy that still ships the program is a reuse run wearing a create
label). `bench/README.md` states the isolation, the spec format, and what the battery cannot measure.

## Choosing an llamp: two judgement passes at approve time

The sweep surfaces every script the model ever wrote; it cannot know which deserve the index. Both
judgements are human/LLM, made at the `approve` prompt — the CLI never makes them for you.

1. **Is it an llamp at all?** An llamp is a *durable, reusable pointer*, not a one-off run. Deny it
   (pending `deny`, or `retire --name` on one already indexed — both leave a tombstone so the sweep
   will not re-offer it) when the default behaviour hardcodes THIS box's paths (`/mnt/…`, `/workspace-global/…`,
   a pinned model pack); when it MUTATES or EXPORTS on any argument (measured: `export_adapter_gguf.sh
   --help` ran a full 26B LoRA->GGUF conversion, because none of these tools treat `--help` as a stop
   flag); or when there is no second likely caller. A `~/…` tilde default is fine — an absolute
   machine path in the *run* path is not. `gguf-llamp`/`ksm-profit`/`unittest-parallel` pass this gate
   (tilde or relative homes, no export on `--help`, each with a second likely caller); the export runner
   did not, and was retired.
2. **Probe it to `measured`** — only for entries that pass the gate. Declare `- selftest: selftests/<name>.py`.
   A probe resolves its OWN bin (env override -> PATH -> the entry's tilde default), because `selftest`
   runs it as a bare subprocess and never passes the bin path in; it must obey the **Exit contract** in
   rule 3 above (do not restate it). A probe MAY be a minimal well-formed check — compile the source
   in-memory, `bash -n`, or a `--help` that stops — *when running the tool has side effects*: the honest
   claim is then "present and well-formed here today," and the probe's docstring must state that boundary
   (it never dresses a presence check up as a computed answer). Then raise it deliberately once the probe
   passes: `llamp-index update --name <name> --selftest … --tier measured`. **A passing probe alone does
   NOT raise the tier** — the raise is the human act.

## The human surface (optional TUI plugin)

`opencode/llamp-review/tui.tsx` puts the lane in the TUI sidebar — `LLAMP 27 skills · 3 llamps
(3 measured) · 0 pending` — and a click opens three sections, in the order the work happens:
**pending** first (left-click approve, right-click deny), then the **index** itself (one line per
entry: probe state, tier, bin; left-click re-probes that entry, right-click RETIRES it — `retire --name`
is index-only + tombstone: the section leaves `llamp.md`, the bin file stays where its canonical home
put it, and the resolved bin path is declined so the sweep cannot re-register it), then **declined**
(dimmed, but clickable: a click probes the entry that owns the path when there is one, else reports
whether the file survives; it never un-denies). It never edits `llamp.md`: each click calls `llamp-index pending
approve|deny N`, the same gate you would type. It can also run probes — `llamp-index selftest
--json` is deterministic fixtures with zero model calls, 2.5 s for this three-entry skeleton — which is
what lets the sidebar say "3 llamps, **3** measured" honestly. Verdicts cache for 20 s while `llamp.md` is
unchanged and re-run after any approve. The CLI's machine states (OK / NO PROBE / STALE / BROKEN /
NO SAMPLE) stay in `--json`; the panel re-labels them and lets COLOUR say *act on this* vs *fine as is*:
**PROBE OK** (green, a probe passed here) / **UNPROBED** (amber — the entry declared no probe, NORMAL
for an `attested` tool, never a fault; raise it to `measured` with a probe per rule 3) / **NO SAMPLE**
(amber — a probe exists but this machine could not run it; go get the sample) / **BROKEN** and **STALE**
(red — the only real faults). The tier column is coloured too: green for `measured`/`closed-form`, a calm
MUTED for `attested`, FAINT for `unreviewed`. The UI refuses to dress a claim up as a measurement. The
sweep NEVER runs while a
turn is in flight (`session.execution.started` sets a busy flag; the idle gate needs 3 minutes
of quiet), because a script written earlier in the same task is a draft, not a candidate.

Wire it in `~/.config/opencode/cli.json` (TUI plugins live there, not in `opencode.jsonc`):

```json
"plugins": ["/path/to/apps/llamp/opencode/llamp-review"]
```

Slash commands reach the same actions without a mouse: `/llamp`, `/llamp-refresh`, `/llamp-probe`,
`/llamp-approve N`, `/llamp-deny N`, `/llamp-retire NAME`.


