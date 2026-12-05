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
IN-LANE bin, named after the file — `gguf-sections`, `ksmprofit.py` — so the commands are invocable
on a machine that has never seen this repo, still without the lane holding a second copy of them.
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

## The index format

See [`llamp.md`](llamp.md) — the fields are `what`, `when`, `bin`, `env`, `selftest`, `tier`,
`notes`, `updated`. The full contract is in `SKILL.md`; the four rules that matter most:

1. **Prefer editing an entry to adding one.** A new capability is usually a new feature of an
   existing program. The GGUF byte accountant below gained `--keys`, `--tensors`, `--sha` and
   `--compare`; it never forked into four llamps.
2. **Never copy a program that has a canonical home** — index the path where it lives, unless the
   lane IS going to be its home: then keep the source at `bin/<name>` and index it RELATIVE
   (`bin: bin/gguf-sections`), which is versioned and clone-portable. Copying is the only wrong move,
   and then two files own the same bug fix.
3. **Every entry should have a `selftest`:** a script that runs the bin on a real sample and fails
   loudly. Path drift, a renumbered dtype enum, a broken build — the probe is what turns "this llamp
   is stale" from a guess into a fact. An entry without a probe has a tier that is a claim.
4. **Portability first:** stdlib-only programs. If an entry needs an environment, its launcher names
   the interpreter by absolute path and the lock, not the tree, is committed.

Tiers: `attested` → `measured` (probe passes today) → `closed-form` (the rule is stated, inputs
and units pinned).

## The exemplar: `gguf-sections`

A byte accountant for weight files — GGUF **and** HuggingFace safetensors, one file or a sharded
checkpoint dir — that answers the questions that cost the most re-derivation: how many bytes
are header vs KV metadata vs tensor-info vs padding vs payload; which section grew between two
exports of "the same" weights; is the tensor payload actually identical; is a big download whole
(its header ends a tensor past the end of the file, or leaves bytes unused between tensors).
Its whole lesson is in one line of the index:

> total file size is **not** a correctness signal — it moves with model-card strings. The anchor is
> the pair `(n_tensors, payload region)`.

Four throwaway scanners were hand-written before it existed. Its `selftest` re-checks the accounting
identities (`24 + kv + tensor-info + padding == data_start`, `data_start + payload == size`) and the
dtype-enum lookup on a real GGUF, and on synthesized safetensors fixtures re-checks the failure modes
a half-finished download actually produces, so a drift in the tool shows up here instead of in
someone's wrong conclusion.

### Two `bin:` forms, both live here

| form | meaning | examples |
|---|---|---|
| `bin: bin/ksmprofit.py` — RELATIVE to the index | the lane owns the source: versioned in this repo, and a clone resolves it inside its own checkout. The command on the box is a **symlink** into the lane, so there is still exactly one copy of the file | `gguf-sections` (`~/.local/bin/gguf-sections` → `bin/gguf-sections`), `ksm-profit` (`~/ksmprofit.py` → `bin/ksmprofit.py`) |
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

Measured on this box: 104 tests, 22.4 s under the parallel runner and 31.5 s serial. The wall time is
the TUI module's (its 5 tests bundle the plugin with esbuild and take 22.2 s alone; the runner
overlaps them with the other 99, which cost 9.3 s serial) — and the lane therefore tests its own
bookkeeping CLI with a program the lane indexes, which is the cheapest proof that the recipe in
the entry's notes is real. What the suite covers:

| module | covers |
|---|---|
| `test_llamp_rules.py` | the protocol batteries: supersede, UPDATE-refusal, deny tombstones, byte-identity folding, install semantics, probe verdict vocabulary |
| `test_llamp_units.py` | the helpers: index-relative path resolution, namesake containment, scoring weights, doc-line extraction, `_probe` states, `add`/`update` refusals and section rewrites |
| `test_lane_hygiene.py` | the lane against itself: no personal `~/home/…` paths in public files, every entry's `bin`/`selftest` resolves, only known fields appear, every file compiles, and `check` still routes a real task sentence to the right entry |
| `test_tui_popup.py` | the review popup tested AS a surface: esbuild bundles the real `opencode/llamp-review/tui.tsx`, a driver runs `/llamp` against a fixture HOME, and the rendered dialog tree, the toasts, the row ordering and the empty-queue state come back as JSON |
| `test_gguf_probe_sample.py` | the GGUF probe's sample ladder: a weight-sized file wins over a smaller non-weight GGUF, both window edges are asserted (at-or-above the floor, and a 10 GiB checkpoint loses to the pinned test model), a verified cached model is used without any socket step, a cached copy that does not hash is rejected and re-fetched, a fetched payload that does not hash leaves nothing behind, `LLAMP_GGUF_FETCH=0` forbids the download but not a verified cache, a pinned sample outranks the search, an unreadable pin is a miss rather than a crash, and an empty root exits 2 (NO SAMPLE) instead of 0 |
| `test_gguf_remote.py` | the bin's URL mode, served from fixture bytes by injected `head`/`rng`: a remote GGUF account equals the local one number-for-number while fetching 65 KiB of a 4 MB file; one request for a file inside the window and contiguous, gapless ranges when the prefix grows past it; the transfer cap clamps the window instead of being overshot; a published digest is trusted only in 64-hex form and a 40-hex git blob hash is refused; the three shapes of a broken file print the three different messages; `--same-tensors` refuses a URL and says which command answers remotely |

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
