# Llamp Skill

An **llamp** is a small program that already exists and works, indexed in one line of markdown
so the next person — or the next model — never re-derives it.

The premise is cheap: the expensive artefact is not the index, it is the *derivation*. A model that
has to write a byte accountant for a file format it has already written a byte accountant for spends
the whole time again, and the second copy is usually the sloppier one. So the lane keeps three
things together:

| part | what it is | travels? |
|---|---|---|
| `llamp.md` | the index — one `### name` section per llamp, one field per line | **yes**, it is plain markdown |
| `bin/` | the programs, or paths to them where they already have a canonical home | source yes, binaries no |
| `venvs/` | environments, created from `venvs/<name>.lock` | **lock only** — a venv hardcodes absolute paths, so copying one yields an env that points at another machine |
| `SKILL.md` | the protocol: check the index before writing code, offer a script after using it | yes — install it as a skill |
| `tests/` | unit tests for the bookkeeping CLI, for the lane's own hygiene, and for the probes' helpers (which file a probe measures, for instance) | yes — and they run under `unittest-parallel`, which is itself an entry |

No runtime, no dependency, no service. **llamp is markdown plus the programs it points at.**

## What it is worth, measured

One task — byte-account two weight files, then a second pair — run four ways in four isolated headless
sessions on one local model, with the tokens read out of each run's own session DB
(`bench/battery.py`, spec `bench/specs/gguf-accounting.json`):

| treatment | what the agent had | prompt-side, task 1 | task 2 | both | vs control | facts right |
|---|---|---:|---:|---:|---:|---|
| **reuse** | the indexed program already answers it | 125,343 | 91,627 | 216,970 | **7.31× cheaper** | 12/12 + 7/7 |
| **create** | the entry *and its binary* removed, so the program gets written | 519,083 | 89,731 | 608,814 | 2.60× cheaper | 11/12 + 7/7 |
| **extend** | the program there, the needed feature not, so the feature gets added | 1,360,363 | 95,561 | 1,455,924 | 1.09× cheaper | 11/12 + 7/7 |
| **baseline** | no lane: no skill, no index, no bin on PATH | 401,858 | 1,183,500 | 1,585,358 | — | 11/12 + 7/7 |

### The same sessions, split by token class

`prompt-side` is not one thing. In these eight sessions it is **exactly `input + cache read`** — no
cache-write was ever metered — so the headline column is "tokens the model saw fresh" plus "tokens it
was shown again":

| treatment | input | cache read | output + reasoning | cache read, share of prompt-side | prompt-side per tool call |
|---|---:|---:|---:|---:|---:|
| **reuse** | 32,891 | 184,079 | 8,850 | 85 % | 14,464 |
| **create** | 35,712 | 573,102 | 41,378 | 94 % | 24,352 |
| **extend** | 45,019 | 1,410,905 | 30,822 | 97 % | 29,118 |
| **baseline** | 42,133 | 1,543,225 | 76,429 | 97 % | 32,354 |

Both tasks per treatment; `bench/collect.py` writes the per-session rows — input, cache read, output,
reasoning, tool calls, wall minutes — into the run's `results.json`, so every figure above is one `json`
read away from the DB that produced it. What the split shows that the prompt-side column cannot:

- **How much the model had to read barely moved** — 32.9k–45.0k fresh input tokens across all four
  treatments, a 1.4× spread. A lane does not make the model read less; it makes one context get re-shown
  fewer times. 85–97 % of every session's prompt-side is cache reads, and the entire 7.3× lives there.
- **Round-trips cost context twice over.** Cache-read per tool call: ~12.3 k in the reuse pair against
  ~31.5 k in the control's. Fewer calls *and* a smaller context per call — two multiplications, which is
  where the big ratios come from.
- **The written side moves too, and it is where flailing shows.** Output + reasoning: 8,850 for reuse vs
  76,429 for the control; the control's follow-up spent 37,725 tokens *reasoning* against 11,682 written.
  And `extend` — the most expensive session in tokens — wrote less output than `create` did (11,040 vs
  12,646), because its cost was re-reading a 1,010-line program 43 times rather than composing text.

What the numbers actually say:

- **Reuse is the cheap case, and it is also the correct one**: 3.21× fewer prompt-side tokens on the
  task itself, 8 tool calls instead of 18, and the only treatment that answered every fact. It ran the
  indexed bin 5 times and derived nothing.
- **Re-derivation is not a one-time cost.** The control wrote its parser (401,858), and on the second
  task wrote five more scripts, because the first one was scratch-space debris 42 minutes gone — its
  follow-up is the most expensive session in the battery and 12.9× the reuse run's.
- **A lane you build pays once.** Creating the missing program cost 117,225 tokens *more* than the
  control on the first task, then 13.2× *less* on the second: both tasks together still came out 2.60×
  cheaper than the control, and afterwards the program exists.
- **Extending is the expensive treatment** — 0.30× the control's tokens on the task — and it is the only
  one that leaves the lane better than it found it: 12 runs, 1 read, 10 writes, an in-place edit of the
  existing program (950 → 1010 lines) with its probe still passing. Judge a lane by its follow-up
  column: 89–96k for every treatment that left a program behind, 1,183,500 for the one that left nothing.

### What the same tokens would have cost

The battery ran on a locally served quant of the model, which bills nothing. Priced at OpenRouter's
published rates for the hosted model, read 2026-12-05 (reasoning bills as output there):

| token class | $ / M tokens |
|---|---:|
| input | 0.15 |
| output (and reasoning) | 0.47 |
| cache read | 0.016 |
| cache read, 5 min | 0.016 |
| cache creation, 5 min | 0.20 |

| treatment | input | cache read | output + reasoning | **both tasks** | cheaper than control, dollars | cheaper than control, tokens |
|---|---:|---:|---:|---:|---:|---:|
| **reuse** | $0.0049 | $0.0029 | $0.0042 | **$0.0120** | **5.56×** | 7.31× |
| **create** | $0.0054 | $0.0092 | $0.0194 | **$0.0340** | 1.97× | 2.60× |
| **extend** | $0.0068 | $0.0226 | $0.0145 | **$0.0438** | 1.53× | 1.09× |
| **baseline** | $0.0063 | $0.0247 | $0.0359 | **$0.0669** | — | — |

- **Money compresses the saving, because the biggest token class is the cheapest one.** A cache read is
  $0.016 against $0.15 for fresh input and $0.47 for output — 9.4× and 29× cheaper. The 1.54 M cache-read
  tokens that make the control look catastrophic are $0.0247 of its $0.0669. Reuse's 7.31× in tokens is a
  5.56× in dollars.
- **Which treatment is expensive depends on which meter you read.** In tokens `extend` is 1.09× —
  break-even. Priced, it is 1.53× cheaper than the control, because its cost is cache reads (97 % of its
  tokens, 52 % of its dollars) and cache reads are the cheap class. A lane whose bill is *re-reading a big
  program* is a different bill from one whose bill is *writing a lot of prose*, and only the split says
  which one you have.
- **Cache creation never fired in these runs**, so the $0.20 / M line has nothing to multiply: prompt-side
  equals input + cache read exactly in all eight sessions. If a provider meters the first write of a cached
  prefix instead of folding it into input, price the input column at 0.20 rather than 0.15 — every session
  rises by 0.05 × its input ($0.0007–$0.0014 here; the control's two tasks go $0.0669 → $0.0690, and the
  ratios barely move).
- Rates move, and this is plain `tokens × rate`: no request fees, no batch discount, no provider markup.
  Each dollar figure is `input×0.15 + cache_read×0.016 + (output + reasoning)×0.47`, all per million, from
  the counts in `results.json` — so it is reproducible arithmetic on measured counts, not a bill.
  `llamp-index cost --session … --rates 0.15,0.47,0.016` prints exactly these figures straight out of
  each run's own session DB, which is how this table was checked.

Caveats, stated rather than hidden: one session per treatment (`n=1` — the direction of a 7× is
trustworthy, its third digit is not); prompt-side is 85–97 % cache reads — exactly `input + cache read`
here — so the column tracks tool-call count as much as cleverness; the dollar figures are one provider's
published rates as of 2026-12-05 applied to measured counts, and rates move; the comparison is only valid
because every session got the same task text, model and variant; and *no lane* is not *no tooling* — a
system-installed converter was readable to the control too. `bench/README.md` lists what else the battery
cannot measure.

## Install — recommended: let the CLI wire the machine

```bash
git clone https://github.com/shikaku2/Llamp-Skill.git ~/apps/llamp
python3 ~/apps/llamp/bin/llamp-index install --dry-run   # see exactly what it would do
python3 ~/apps/llamp/bin/llamp-index install              # do it
```

`install` appends the AGENTS.md blurb (idempotent — a machine that already has it reports `ok`, it
never duplicates), symlinks the skill into `~/.agents/skills/llamp/SKILL.md` and the lane into
`~/.agents/llamp/`. **They are symlinks: one copy of every file, so index edits are commits in the
checkout and a peer's pull is your update.** `venvs/` is created as a *real* directory, because
environments never travel. A target that exists and is not that link prints `CONFLICT` and is left
alone until `--force`. On a box that keeps its own fuller `llamp.md` as a real file beside the repo's
public skeleton, that is the CONFLICT it is protecting: never run `--force` there, or the private list
is replaced by the skeleton link it was guarding.

`--link-bins` additionally puts a PATH symlink (in `--path-dir`, default `~/.local/bin`) behind every
IN-LANE bin, named after the file — `gguf-llamp`, `ksmprofit.py` — so the commands are invocable
on a machine that has never seen this repo, still without the lane holding a second copy of them.
A program may carry more than one name on that same file: `gguf-sections` and `gguf-writer` are
symlinks to `bin/gguf-llamp`, so an old command line runs the merged program and the code stays
one copy.
What `install` does is symlinks plus one appended blurb: it copies nothing, rewrites no config file,
and prints what it refuses. That blurb is the lane's generic wording — **your machine's own facts go
in a section of your own**, and the blurb swap stops at the next heading of any level, so a `###`
sub-note you hang under it is never overwritten and never makes the lane look stale. Verify with
`llamp-index selftest`.

Doing it by hand is still fine — point your harness at `SKILL.md`, keep `llamp.md` where you like.

## Seeding a machine that has already been used

A lane on a box that has been worked on for a month should not start empty: the derivations already
happened, and the session logs know about them. `seed` mines the harness session DB for every script
it ever wrote, ranked by derivation cost (`bytes × times touched`), and cross-checks each against the
index for `NEW` vs `UPDATE`:

```bash
llamp-index seed --top 25
llamp-index seed --db ~/.local/share/opencode/opencode.db --json
llamp-index seed --harness all          # opencode + codex (~/.codex) + claude (~/.claude)
llamp-index seed --llm 'your-cli-model'    # candidates arrive as JSON on stdin
```

Three honest limits, printed by the tool itself:

- **Three harnesses, unevenly rich.** OpenCode's SQLite DB (`session_part` tool rows: `write`, `edit`,
  and shell commands that redirect a heredoc into a `.py`/`.sh`) is the rich source. Codex
  (`~/.codex/sessions/**/rollout-*.jsonl`) and Claude Code (`~/.claude/projects/**`) are read too, but
  their transcripts carry far fewer tool records, so their yield is thin and best-effort. Credentials,
  browser/VM state, and other people's vendored source under those roots are denied by name and never
  surfaced. Because the formats are vendor-versioned, a probe that stops finding tool records is a schema
  change (handle as `NO SAMPLE`), never a claim the agent wrote nothing. For any other SQLite store pass
  `--db`; for anything else fall back to the scratch sweep (`review`).
- **The DB knows what was written, not what is general.** Without `--llm`, seed prints a triage prompt
  and draft `add` lines with `<FILL …>` holes for a model to fill; with `--llm`, the model's `what`/`when`
  lines are shown as suggestions and **still never written**. Seeding is a gate, not an autocommit.
- **`git-tracked` candidates are flagged.** They are already versioned, so indexing them is for *discovery*;
  untracked scratch is the urgent case, because the scratch clock (7 d here) is running on it.

**Gone is not unrecoverable.** `session_part` stores every `write` call's full content and every `edit`
call's `oldString`/`newString`, and nothing in that store is aged away: the storage layer has no age-based
delete (its pragmas are WAL, `synchronous=NORMAL`, `busy_timeout` — no auto-vacuum), and tmpfiles ages
`~/.cache` entries, not `~/.local/share/opencode`. So `llamp-index recover <path>` replays those parts in
`time_created` order and rebuilds a file the scratch clock deleted — 1 write + 15 edits of a status-digest
script came back **exact** (15 applied, 0 missed, compiles clean). Working-tree snapshots exist as well
(`~/.local/share/opencode/snapshot/<project>/<worktree>`), but they cover project trees, not scratch, so
for a script written to a temp dir the DB is the route.

Then read `SKILL.md` — it carries the pre-task hook (screen the task against the index) and the
post-task hook (sweep scratch for a script worth promoting).

## Measuring what the lane saved

`cost` answers the question a lane exists to answer, with numbers from the harness's own session DB:
*did running a program the index already owns cost fewer tokens than re-deriving one?*

```bash
llamp-index cost --limit 10                              # the 10 most recent sessions
llamp-index cost --session ses_x,ses_y --json            # the exact pairs you are comparing
llamp-index cost --dir ~/experiments --since 1764000000000   # epoch ms
llamp-index cost --session ses_x,ses_y --rates 0.15,0.47,0.016,0.20   # the same counts, priced
```

Per session it prints the billed token columns, two sums, and the reuse evidence:

- **prompt-side** = `input + cache read + cache write` — everything the model was shown, which is where
  a context-injecting lane does its damage or its good. **billed total** adds `output + reasoning`.
  OpenCode stores these as cumulative per-session columns: there are no per-turn usage rows in the DB,
  so a session is one number, not a curve.
- **`--rates input,output,cache_read[,cache_write]`** adds a priced line per session and a priced column
  to the rollup: dollars, at the rates you pass, each in dollars per **million** tokens. Reasoning bills
  as output (that is how the published per-class rates are written); a cache *write* bills as input unless
  a fourth rate — a cache-creation price — is given; one value prices every class. Without the flag no
  dollars are printed at all: a locally served model bills nothing, and a rate invented by the tool would
  print an invented bill. The bill is split by class so "what is this money made of" is answerable per
  session, and the rates are echoed in `--json` beside the figures they produced. What the DB's own
  `cost` column holds is what OpenCode recorded (0.0000 for a local model) — never this translation.
  This is the arithmetic behind the priced table at the top of this file: run over the battery's eight
  sessions with `--rates 0.15,0.47,0.016` it prints $0.0070 + $0.0051 (reuse), $0.0280 + $0.0060 (create),
  $0.0385 + $0.0054 (extend) and $0.0215 + $0.0454 (the control); summed before rounding those pairs are
  $0.0120, $0.0340, $0.0438 and $0.0669, the four totals in that table.
- **`bins run`** — indexed bins the session *executed*, matched at the executable slot of each simple
  command (`bin/gguf-llamp …`, `python3 bin/x.py`, `~/.local/bin/x`, and the command inside
  `bash -c '…'`). Naming a bin in an argument (`grep -n gguf-llamp README.md`) or reading its source
  is reported separately, never as reuse: that precision is the difference between a measured saving and
  a fabricated one. **`scripts derived`** counts the `.py`/`.sh` files the session wrote for itself;
  **`scripts read`** counts the ones it opened and ran without writing — the pair is the whole
  reuse-versus-re-derive question in two columns.
- A **lane rollup** groups the sessions into *used an indexed bin* vs *never touched one* and prints each
  group's mean prompt-side tokens beside its mean scripts derived and read, then the gap, next to the
  caveat that decides whether the gap means anything: the compared sessions must be the same task, the
  same model, the same variant. `cost` reports those columns; it does not guarantee them.

`cost` reads OpenCode's v2 DB (`session_v2` + `session_part`) and refuses everything else with a pointer
to the token-meter entry (`opencode-sleep-bridge --tokens`), which is the general reader: either schema,
session-to-session delta tables, and instruction hashes (proof that a session actually saw a given
AGENTS.md). `cost` is kept separate because it is the half that needs the INDEX open — without it there
is nothing to compare the session against.

### Arranging the comparison: `bench/battery.py`

`cost` measures sessions you happened to run. The battery arranges the comparison instead of hoping one
showed up: **one task text, four treatments, four isolated headless sessions** — no lane at all; a lane
missing the program *and its binary*; a lane at a commit missing the feature the task needs; the lane as
it is now — each primary followed by a second task in the same workspace and DB, the control included.
It then reads the token columns out of each run's own DB and grades each answer's published text against
ground truth it either generated (synthesized weight files) or was told (a spec's `facts`).

```bash
python3 bench/battery.py prep --dir /tmp/battery --spec bench/specs/synth.json --model <provider/model>
python3 bench/battery.py checklist --dir /tmp/battery --spec bench/specs/synth.json
python3 bench/battery.py run baseline --dir /tmp/battery --spec bench/specs/synth.json
python3 bench/battery.py measure baseline --dir /tmp/battery --spec bench/specs/synth.json
# … create, reuse, and the three -follow runs, ONE AT A TIME …
python3 bench/collect.py --dir /tmp/battery --spec bench/specs/synth.json
python3 bench/grade.py --dir /tmp/battery --spec bench/specs/synth.json
```

`bench/README.md` documents the spec format, the isolation that makes a run's number mean something
(per-run XDG dirs and `HOME`, PATH holding only that treatment's lane bins, `git archive` copies of
pinned commits so no agent can reach a real lane or index), and what the battery deliberately does not
measure. `selftests/token-battery.py` is its probe: the fixtures it synthesizes must close under the
lane's own byte accountant, with the planted one-byte difference found in the right tensor at the byte
the writer chose.

## The index format

See [`llamp.md`](llamp.md) — the fields are `what`, `when`, `bin`, `env`, `selftest`, `tier`,
`notes`, `updated`. The full contract is in `SKILL.md`; the four rules that matter most:

1. **Prefer editing an entry to adding one.** A new capability is usually a new feature of an
   existing program. The GGUF byte accountant below gained `--keys`, `--tensors`, `--sha` and
   `--compare`; it never forked into four llamps.
2. **Never copy a program that has a canonical home** — index the path where it lives, unless the
   lane IS going to be its home: then keep the source at `bin/<name>` and index it RELATIVE
   (`bin: bin/gguf-llamp`), which is versioned and clone-portable. Copying is the only wrong move,
   and then two files own the same bug fix.
3. **Every entry should have a `selftest`:** a script that runs the bin on a real sample and fails
   loudly. Path drift, a renumbered dtype enum, a broken build — the probe is what turns "this llamp
   is stale" from a guess into a fact. An entry without a probe has a tier that is a claim.
4. **Portability first:** stdlib-only programs. If an entry needs an environment, its launcher names
   the interpreter by absolute path and the lock, not the tree, is committed.

Tiers: `attested` → `measured` (probe passes today) → `closed-form` (the rule is stated, inputs
and units pinned).

## The exemplar: `gguf-llamp`

One program for weight files: a byte accountant (GGUF **and** HuggingFace safetensors, one file
or a sharded checkpoint dir) plus the extract/merge/align/dedup writer that shares that
accountant's parser. It answers the questions that cost the most re-derivation: how many bytes
are header vs KV metadata vs tensor-info vs padding vs payload; which section grew between two
exports of "the same" weights; is the tensor payload actually identical; is a big download whole
(its header ends a tensor past the end of the file, or leaves bytes unused between tensors); and
how to cut the tensors you asked for out of a 60 GB file, locally or over a URL, without
transferring the rest.
Its whole lesson is in one line of the index:

> total file size is **not** a correctness signal — it moves with model-card strings. The anchor is
> the pair `(n_tensors, payload region)`.

Seven throwaway scanners were hand-written before it existed — the last three while working out
`--block-sizes` (a GGUF header reader, a `type_traits[]` extractor, a C `static_assert` evaluator),
which is the usual shape of the lesson: the third one needed the first two again. Its `selftest`
re-checks the accounting identities (`24 + kv + tensor-info + padding == data_start`,
`data_start + payload == size`) and the dtype-enum lookup on a real GGUF, on synthesized safetensors
fixtures re-checks the failure modes a half-finished download actually produces, and on synthesized
GGUFs re-checks the two comparison modes — `--same-tensors` naming a difference at the absolute
`@file` byte of each file, and `--block-sizes` reading block geometry from a fixture `ggml.c` +
`ggml-common.h` pair and then testing it against the file's own spans. So a drift in the tool shows
up here instead of in someone's wrong conclusion.

The writer half joined the same file in 2026-12-24 (it used to import the reader for the parser, the
block-geometry table and the range reader — two files owning the same three things is two files
owning the same bug fix), and the merge is also where the lane's second hard lesson lives:

> a byte account that closes proves the **size** of what it accounted, not the **content** — and a
> probe whose biggest tensor fits in one `read()` cannot see a cursor bug.

A `RemoteFile` that read its position and never moved it tiled a remote tensor's first 16 MiB over
its whole span, at the correct length: the account closed at 0 leftover, `--same-tensors` matched,
the dry-run looked clean, and the merged model answered `[1]nan`. The probe now copies a tensor
*larger than the copy chunk* through the remote path and byte-compares it against the local build
(probe 10b), because that is the only shape the bug can show up in.

### Two `bin:` forms, both live here

| form | meaning | examples |
|---|---|---|
| `bin: bin/ksmprofit.py` — RELATIVE to the index | the lane owns the source: versioned in this repo, and a clone resolves it inside its own checkout. The command on the box is a **symlink** into the lane, so there is still exactly one copy of the file | `gguf-llamp` (`~/.local/bin/gguf-llamp` → `bin/gguf-llamp`, with `gguf-sections` and `gguf-writer` as second names on the same file), `ksm-profit` (`~/ksmprofit.py` → `bin/ksmprofit.py`) |
| `bin: /abs/path` (or `~/…`) with `bin-external: true` | the program has a home the lane does not own; the index records that path, and the original owns its bug fixes | `unittest-parallel` (`bin: ~/.local/bin/unittest-parallel`) — pipx owns the command *and* its venv, so the lane indexes where it lives and vendors nothing |

`llamp-index selftest` proves the first form survives a clone: copy this repo to a fresh directory
and run `--index <clone>/llamp.md selftest` — both in-lane bins resolve against the index, not against
this machine, and both probes pass there.

## Optional: `bin/llamp-index`

Deterministic bookkeeping only — stdlib, zero model calls — so the index cannot quietly accumulate
rumours: `add`/`update` refuse to name a `bin` or `selftest` that is not on disk, `check` screens a
task against the index's own `what`/`when` lines, `review` sweeps scratch and says `NEW` or
`UPDATE <existing>`, `selftest` reports `OK / NO SAMPLE / NO PROBE / STALE / BROKEN`, `pending refresh/approve N/deny N/clear`
holds the queue a human or the sidebar acts on.

Hand-editing `llamp.md` is a completely valid workflow; the CLI is a convenience, and a passing
probe — not the tool — is the safety net.

## Scratch is the input: the queue and the sidebar

A script written in session A is invisible to session B unless something swept the scratch dirs
in between — and the 7-day `tmpfiles` clock started when you wrote it, not when you indexed it. So
`llamp-index pending refresh` walks `/tmp/opencode` and `~/.cache/opencode/tmp`, drops declines and
already-indexed bins, and writes `~/.agents/llamp/pending.json`. `opencode/llamp-review/tui.tsx` shows
the counts in the sidebar (`LLAMP 27 skills · 3 llamps (3 measured) · 0 pending`) and a click opens
three sections, in the order the work happens:

| section | what a click does |
|---|---|
| **pending** (first) | left-click approves row N, right-click denies it — `pending approve/deny N` |
| **llamps** (then) | one line per entry — probe state, tier, bin — left-click re-probes, right-click retires it (`retire --name`: index-only, bin stays, path declined) |
| **declined** (last) | dimmed; left-click probes the entry that owns the path, else reports whether the file survives — a click never un-denies |

Approving registers the script at tier `unreviewed` — the `what` is its own doc line and the `when`
says where it was seen, which stops the clock without pretending a human named the task family.
Denying is permanent. Both call the same gated CLI a human would type; the plugin never edits `llamp.md`.
Retiring a *registered* entry (`retire` = `unregister`/`remove`/`drop`) is `add`'s counterpart: it drops
the section, leaves the bin FILE where its canonical home put it (retired tools go to `~/archive`, the
index never deletes someone's program), and declines the resolved bin path so the sweep cannot silently
re-register it. `--keep-searchable` skips the tombstone, so a script still sitting in scratch can be
offered again. Re-adding is always a deliberate `add`.

The plugin can run probes, and does: `llamp-index selftest --json` is deterministic subprocess
fixtures with **zero model calls**, measured 2.5 s for this 3-entry skeleton (three probes, one of
them running against a real 37 MB GGUF on the box), so the sidebar can honestly say "3 llamps, **3** measured"
instead of "3 llamps". Verdicts are cached 20 s while `llamp.md` is
unchanged and re-run after any approve, so the numbers on screen belong to the index on screen.
Two panel states mean "unverified", and the UI refuses to dress either up as a measurement: `UNPROBED`
(amber — the entry never declared a probe, so its tier is a claim; the CLI's `--json` still calls this
`NO PROBE`) and `NO SAMPLE` (amber — a probe exists but exits **2**: it could not measure *here* — no
sample file, no privilege — which says nothing about the bin). The CLI's machine states (`OK`/`NO PROBE`/`NO
SAMPLE`/`STALE`/`BROKEN`) stay in `--json`; the panel only re-labels and colours them: `NO PROBE`→`UNPROBED`
and `OK`→`PROBE OK`, green for `PROBE OK` and the `measured`/`closed-form` tiers, amber for `UNPROBED`/`NO
SAMPLE`, red only for real faults `BROKEN`/`STALE`. Sorted attention-first: `BROKEN`/`STALE`, then `NO
SAMPLE`/`UNPROBED`, then `PROBE OK`.

Four rules that only matter once you use this for a week, all regression-tested in
`selftests/llamp-index.py`:

- **A mid-task draft is not a candidate.** The sweep never runs while a turn is in flight, and a
  scratch script that *names* a registered entry but predates that entry's registration is reported
  `SUPERSEDED` instead of offered — it is the earlier version of a program the index already has.
  (Measured: the bash draft of `ksmprofit.sh` surfaced as a suggestion minutes before `ksm-profit`
  was registered from a Python rewrite of it.) A namesake NEWER than the registration is `UPDATE`:
  a genuine extend candidate, and approving it still refuses with the `update --name …` command.
- **A candidate is identified by its bytes, not its path.** A symlink in scratch is a pointer, so
  it is never offered (the file it points at is judged once, on its own path); identical bytes are
  ONE row, the newest revision winning; and anything byte-identical to a registered entry's `bin`,
  its `selftest`, or the lane's own `bin/`/`selftests/`/`opencode/` source is `ALREADY INDEXED`.
  Without this, a `cp -r` of the lane and a tree of symlinks into it filled the queue with twelve
  rows of copies of six files (measured, 2026-11-30) and every one of them looked like work to do.
- **Row numbers stay contiguous after filtering**, because the sidebar addresses rows by number.

Register it in `~/.config/opencode/cli.json` (TUI plugins live there, not in `opencode.jsonc`):

```json
"plugins": ["/path/to/apps/llamp/opencode/llamp-review"]
```

## Testing the lane

Two readers, one implementation: `tests/` holds the unit tests, and the registered probe
`selftests/llamp-index.py` is a thin wrapper that runs them and prints the one line `selftest`
expects. So the sidebar's "measured" count and the suite you run by hand can never disagree.

```bash
# the indexed recipe, from the project root (the -s . -t . shape keeps package-qualified imports
# working in a separate worker process, which is why tests/__init__.py is not decoration)
unittest-parallel -s . -t . -p 'test_*.py'

# the fallback for one module, or one failing test
python3 -m unittest tests.test_llamp_units
```

Measured on this box: 153 tests, 22.9 s under the parallel runner and 39.3 s serial. The wall time is
the TUI module's (its 5 tests bundle the plugin with esbuild and take 22.8 s alone; the runner overlaps
them with the other 148, which cost 16.5 s serial) — and the lane therefore tests its own bookkeeping
CLI with a program the lane indexes, which is the cheapest proof that the recipe in the entry's notes is
real. What the suite covers:

| module | covers |
|---|---|
| `test_llamp_rules.py` | the protocol batteries: supersede, UPDATE-refusal, deny tombstones, byte-identity folding, install semantics, probe verdict vocabulary |
| `test_llamp_units.py` | the helpers: index-relative path resolution, namesake containment, scoring weights, doc-line extraction, `_probe` states, `add`/`update` refusals and section rewrites |
| `test_lane_hygiene.py` | the lane against itself: no personal `~/home/…` paths in public files, every entry's `bin`/`selftest` resolves, only known fields appear, every file compiles, and `check` still routes a real task sentence to the right entry |
| `test_tui_popup.py` | the review popup tested AS a surface: esbuild bundles the real `opencode/llamp-review/tui.tsx`, a driver runs `/llamp` against a fixture HOME, and the rendered dialog tree, the toasts, the row ordering and the empty-queue state come back as JSON |
| `test_gguf_probe_sample.py` | the GGUF probe's sample ladder: a weight-sized file wins over a smaller non-weight GGUF, both window edges are asserted (at-or-above the floor, and a 10 GiB checkpoint loses to the pinned test model), a verified cached model is used without any socket step, a cached copy that does not hash is rejected and re-fetched, a fetched payload that does not hash leaves nothing behind, `LLAMP_GGUF_FETCH=0` forbids the download but not a verified cache, a pinned sample outranks the search, an unreadable pin is a miss rather than a crash, and an empty root exits 2 (NO SAMPLE) instead of 0 |
| `test_gguf_remote.py` | the bin's URL mode, served from fixture bytes by injected `head`/`rng`: a remote GGUF account equals the local one number-for-number while fetching 65 KiB of a 4 MB file; one request for a file inside the window and contiguous, gapless ranges when the prefix grows past it; the transfer cap clamps the window instead of being overshot; a published digest is trusted only in 64-hex form and a 40-hex git blob hash is refused; the three shapes of a broken file print the three different messages; `--same-tensors` refuses a URL and says which command answers remotely |
| `test_llamp_cost.py` | the token meter: a v2 fixture DB (or a real one via `--db`) yields per-session prompt-side and billed totals, `bins_invoked` matched only at a shell command's executable slot (`grep -n gguf-llamp README.md` is not reuse), `bins_touched` split read vs written, `scripts_derived` written vs `scripts_read` opened-only, the used/unused rollup with both script columns, and the three refusals (no session matched, no token accounting, a legacy store pointed at `opencode-sleep-bridge --tokens`) |
| `test_gguf_blocks.py` | `--block-sizes`, each source of a number kept in its own lane: the C reader against a fixture `ggml.c` + `ggml-common.h` pair (defines resolving through each other, C floor division, an unknown `sizeof` or `#define` yielding None rather than 0, a block struct with no `static_assert` staying out of the table rather than half-resolved); the measurement (`span_bounds`, the block sizes a given element count allows, padding counted per tensor); the honesty rules (no source on the box lists candidate geometries and invents no elements per block, and a tensor the geometry cannot explain is named while the account says it does NOT close); and `--same-tensors` naming a difference at the absolute `@file` byte of each file, differing between two fixtures whose headers differ |
 | `test_bench_synth.py` | the battery's fixture writer, with no OpenCode and no model: regions close on the real file size and tensors run contiguous to EOF; packed sizes follow llama.cpp's block math (Q4_0 32 elements per 18 B, Q8_0 per 34); the tensors the generated facts call identical ARE byte-identical read back, and the planted one-byte difference lands inside exactly one tensor; two builds in two processes with different `PYTHONHASHSEED` write byte-identical files (the randomized-`hash(name)` seed this writer had, which made "identical" meaningless); and every fact needle is a figure the writer actually reported |

No test in the lane opens a socket. The remote path is asserted through `parse_remote(url, head=…, rng=…)`,
which takes its two request shapes as arguments, and the probe's ladder through an injected fetcher and
cache dir; the real HTTP behaviour they stand in for was measured against huggingface.co and is stated in
the entry's notes. What a probe does claim live is opt-in (`LLAMP_GGUF_LIVE_TEST=1`) and otherwise prints
`NOT MEASURED`, the same rule the bin follows when it deliberately left a payload on a server.

`test_lane_hygiene.py` is the guard that keeps a public repo public: a username sneaking back into a
doc line fails a test rather than ending up on a peer's clone. It found a real bug when it was
written: `add`/`update` compared the bin against the CLI's OWN `bin/` dir instead of the index being
edited, so `--bin bin/x` on a foreign `--index` wrote a self-contradicting pair
(`bin: bin/x` + `bin-external: true`) — clone portability was quietly broken for anyone whose
lane lived elsewhere. `test_gguf_probe_sample.py` is the guard for the other kind of drift: a probe
whose live claims silently stop measuring what they claim to, because the file it picked changed
underneath it.

## Why the checks are dumb on purpose

Scoring by token overlap against the index's own lines beats an embedding router at this scale, and
it dodges a measured failure mode: with a router, mis-routes grew 4 → 27 as the entry set grew 25 →
240 at a fixed threshold. Names that a model can read are a better index than vectors when there are
tens of entries, not thousands.

MIT — see [LICENSE](LICENSE).

---

<sub>…because "llamp" is secretly a lamp.</sub>

![a lamp](lamp.jpg)
