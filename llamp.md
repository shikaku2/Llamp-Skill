# llamp — small programs the model should never re-derive

An **llamp** is one entry below: a short `what`/`when` description plus the path of a program
that already exists and works. Read this index before writing a new script that does the same job.
The index is the shareable part (plain markdown); the programs live in `bin/`, environments in
`venvs/` — a venv is never copied or committed, its lock file is.

This lane needs no runtime: the index is markdown and the entries point at programs that already
exist. Repo: https://github.com/shikaku2/Llamp-Skill (this file, `SKILL.md`, and the optional CLI).
Paths in entries are this box's install paths — on another machine, index yours.

The CLI below is optional bookkeeping; hand-editing this file is a valid workflow. What makes it
safe is not the CLI but the probes: an entry whose `selftest` fails must not be trusted.

```bash
bin/llamp-index check "<the task you are about to start>"   # pre-task: is an llamp applicable?
bin/llamp-index list                                     # the whole index, compact
bin/llamp-index selftest [name]                          # is an llamp still telling the truth?
bin/llamp-index review --dir /tmp/opencode ~/.cache/opencode/tmp   # post-task: promotion candidates
bin/llamp-index add --name … --what … --when … --bin … [--selftest …] [--env …] [--tier …]
bin/llamp-index update --name … [--what …] [--bin …] [--selftest …] [--notes …]
bin/llamp-index install [--dry-run] [--force]   # wire a machine: AGENTS.md blurb + skill + lane links
bin/llamp-index seed [--db …] [--top N] [--llm '<cmd>']  # initial seeding from a session DB
```

**Prefer `update` to `add`.** A new capability is a new *feature of an existing llamp* unless the
job is genuinely different (the GGUF byte accountant gaining `--keys`/`--tensors`/`--sha` extended
one program; it did not fork into four). `add` refuses a name that already exists and says so.

Tier ladder on each entry: `self-only` (used once, by me) → `measured` (its selftest passes here
today) → `closed-form` (the rule is stated, inputs/units pinned). `selftest` is not optional decoration:
a failing probe is reported as **STALE** and the entry must not be trusted until fixed.

---

### gguf-sections
- what: GGUF byte accountant — section account (header/KV/tensor-info/padding/payload), KV metadata keys, tensor dims+dtype+offsets, payload sha256, two-file comparison
- when: any GGUF correctness or size question; before hand-writing ANY GGUF byte scanner (four throwaway scanners preceded it)
- bin: /home/aaron/.local/bin/gguf-sections
- env: none (stdlib only; it reads the live ggml enum header at `GGUF_SECTIONS_GGML_H` if present)
- selftest: /home/aaron/.agents/llamp/selftests/gguf-sections.py
- tier: measured
- notes: total file size is NOT a correctness signal (it moves with model-card strings); the anchor is the pair (n_tensors, payload region). Bug fixes are edited in place in that file, not copied.
- updated: 2026-11-30T00:00:00

<!-- new entries go below this line; keep the field list exactly as above, one line per field -->
