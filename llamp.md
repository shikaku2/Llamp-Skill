# llamp — small programs the model should never re-derive

An **llamp** is one entry below: a short `what`/`when` description plus the path of a program
that already exists and works. Read this index before writing a new script that does the same job.
The index is the shareable part (plain markdown); the programs live in `bin/`, the unit tests in
`tests/` (run them with `unittest-parallel -s . -t . -p 'test_*.py'`, an entry below), environments
in `venvs/` — a venv is never copied or committed, its lock file is.

This lane needs no runtime: the index is markdown and the entries point at programs that already
exist. Repo: https://github.com/shikaku2/Llamp-Skill (this file, `SKILL.md`, and the optional CLI).
Paths in entries are one machine's install paths — on another, index yours. An IN-LANE
entry (`bin: bin/<name>`) needs nothing: it resolves inside a clone of this repo.

The CLI below is optional bookkeeping; hand-editing this file is a valid workflow. What makes it
safe is not the CLI but the probes: an entry whose `selftest` fails must not be trusted.

```bash
bin/llamp-index check "<the task you are about to start>"   # pre-task: is an llamp applicable?
bin/llamp-index list                                     # the whole index, compact
bin/llamp-index selftest [name]                          # is an llamp still telling the truth?
bin/llamp-index review --dir /tmp/opencode ~/.cache/opencode/tmp   # post-task: promotion candidates
bin/llamp-index add --name … --what … --when … --bin … [--selftest …] [--env …] [--tier …]
bin/llamp-index update --name … [--what …] [--bin …] [--selftest …] [--notes …]
bin/llamp-index retire --name … [--keep-searchable]   # = unregister/remove/drop: index-only, bin stays, path declined
bin/llamp-index install [--dry-run] [--force]   # wire a machine: AGENTS.md blurb + skill + lane links
bin/llamp-index seed [--db …] [--top N] [--llm '<cmd>']  # initial seeding from a session DB
```

**Prefer `update` to `add`.** A new capability is a new *feature of an existing llamp* unless the
job is genuinely different (the GGUF byte accountant gaining `--keys`/`--tensors`/`--sha` extended
one program; it did not fork into four). `add` refuses a name that already exists and says so.

Tier ladder on each entry: `self-only` (used once, by me) → `measured` (its selftest passes here
today) → `closed-form` (the rule is stated, inputs/units pinned). `selftest` is not optional decoration:
a failing probe is reported as **STALE** and the entry must not be trusted until fixed; a probe that exits 2 (`NO SAMPLE`) could not measure *this* machine - no sample, no privilege - which says nothing about the bin, so supply the sample rather than demote the entry.

---

### gguf-sections
- what: GGUF byte accountant — section account (header/KV/tensor-info/padding/payload), KV metadata keys, tensor dims+dtype+offsets, payload sha256, two-file comparison
- when: any GGUF correctness or size question; before hand-writing ANY GGUF byte scanner (four throwaway scanners preceded it)
- bin: bin/gguf-sections
- env: none (stdlib only; it reads the live ggml enum header at `GGUF_SECTIONS_GGML_H` if present)
- selftest: selftests/gguf-sections.py
- tier: measured
- notes: total file size is NOT a correctness signal (it moves with model-card strings); the anchor is the pair (n_tensors, payload region). Bug fixes are edited in place in that file, not copied.
- updated: 2026-11-30T18:11:40
- bin-external: false



<!-- new entries go below this line; keep the field list exactly as above, one line per field -->

### mine-st-logs
- what: mines (prompt -> response) SFT pairs from the SillyTavern request journals, read-only source
- when: building or refreshing an SFT/CPT corpus from chat journals; before writing another journal parser
- bin: ~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/mine_st_logs.py
- tier: self-only
- notes: family: scripts/build_mix.py assembles the file this mines - the pair is the corpus pipeline, extend one before forking either
- updated: 2026-11-30T16:23:18
- bin-external: true

### train-cost-model
- what: cost model for a training rerun: FLOPs, wall hours and dollars from tokens x params x steps
- when: before starting or re-pricing a training run, to decide whether it is worth its bill
- bin: ~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/train_cost_model.py
- tier: self-only
- updated: 2026-11-30T16:23:18
- bin-external: true

### cpt-lint
- what: lints cpt.txt before it becomes a CPT corpus: every token of every row is trained, so a stray header or blank row becomes a label
- when: any CPT corpus edit; before a CPT run reaches its first billed step
- bin: ~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/cpt_lint.py
- tier: self-only
- updated: 2026-11-30T16:23:18
- bin-external: true

### pod-exec
- what: one RunPod REST v2 POST /v2/pods/{id}/exec call with the retries the API needs on 502/503/504
- when: driving a pod from a script, when an API-only workflow replaces SSH
- bin: ~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/pod_exec.py
- tier: self-only
- updated: 2026-11-30T16:23:18
- bin-external: true

### export-adapter-gguf
- what: exports a pod-pulled PEFT adapter directory as a GGUF LoRA with pod-local paths scrubbed from metadata, then verifies with gguf-sections
- when: any turn-this-adapter-into-a-GGUF step
- bin: ~/Dropbox/linuxbackup/apps/cpt-lora-dpo-trainer/scripts/export_adapter_gguf.sh
- tier: self-only
- notes: pairs with llamp gguf-sections for the identity check; anchor is (n_tensors, payload region), never file size
- updated: 2026-11-30T16:23:18
- bin-external: true

### ksm-profit
- what: KSM profit accountant: per-family kernel same-page-merging totals - pids deduped, merging pages, profit bytes credited away, RSS, and the light% ceiling on how much an RSS read is lying; families folded by executable directory, PATH dirs never folded
- when: before trusting an RSS/pmap number for any memory benchmark or service-footprint read; any process with a sibling that shares its code (browsers, forked servers, one binary run many times); read together with VmRSS under MemoryKSM=no
- bin: bin/ksmprofit.py
- env: none (stdlib only; ksm_stat is 0400 owner-read, so capture other users' once with --dump and replay with --from)
- selftest: selftests/ksm-profit.py
- tier: measured
- notes: supersedes ~/archive/ksmprofit.sh, which forced sudo (dies on a prompt) and grouped by comm, whose 15-char truncation split one browser into ~10 rows. Measured 2026-11-30 here: firefox 16 procs 386.5 MB credited, chrome 47 procs 329.9 MB, restic 1 proc 1.72 GB. light% is an UPPER bound, not the lie: opencode-pty reported 209% of its own VmRSS. To run ONE command, or a script and its whole child tree, with merging off: `systemd-run --user -p MemoryKSM=no <command>` - a transient SERVICE unit; read it back with `systemctl --user show <unit> -p MemoryKSM`, which prints `MemoryKSM=no` (measured 2026-11-30, systemd 262 here). The `--scope` variant (`systemd-run --user --scope -p MemoryKSM=no …`) FAILS on this build: 'Unknown assignment: MemoryKSM=no' - the property is service-only, so the service form is the one that works, and its RSS then follows the same honest-reading rules as a MemoryKSM=no service (measured on the arc trio: 549 MB under merging vs 2,338 MB honest).
- updated: 2026-11-30T20:30:36
- bin-external: false


### unittest-parallel
- what: runs Python test modules in parallel worker processes: about 2x faster than serial on suites of more than one module
- when: running the unit tests of any Python project; before hand-writing a shell loop or a make target to fan tests out
- bin: ~/.local/bin/unittest-parallel
- selftest: selftests/unittest-parallel.py
- tier: measured
- notes: pipx owns this install (~/.local/share/pipx/venvs/unittest-parallel): never vendor it into the lane, and its venv is NOT the lane's venvs/. Recipe: run from the project root with -s . -t . -p 'test_*.py' so package-qualified imports (tests.test_x) keep working and the project's own tests/__init__.py setup still runs. Needs a package: tests/__init__.py must exist, or -t . breaks the imports in a separate worker process. Narrow with -k SUBSTRING or -p test_module.py; cap workers with -j 4 when the suite spawns real subprocesses or is IO-heavy; --level class/test for finer splits; -v per test, -f fail-fast, --coverage when numbers are wanted. FALL BACK to plain python3 -m unittest for ONE module or one failing test, and re-run SERIALY before trusting a failure that only appears under parallelism (shared module-level state, setUpModule ordering, global monkey-patching). GUI gotcha: a GTK/pycairo suite dies in this runner with 'No module named gi' or 'cairo' when its venv cannot see system site-packages - the setting to check is that venv's pyvenv.cfg (include-system-site-packages = true), NOT the test code.
- updated: 2026-11-30T20:07:22
- bin-external: true

