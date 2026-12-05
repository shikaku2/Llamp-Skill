# llamp — small programs the model should never re-derive

An **llamp** is one entry below: a short `what`/`when` description plus the path of a program
that already exists and works. Read this index before writing a new script that does the same job.
The index is the shareable part (plain markdown); the programs live in `bin/` (and `bench/`, for the
harnesses that measure the lane), the unit tests in
`tests/` (run them with `unittest-parallel -s . -t . -p 'test_*.py'`, an entry below), environments
in `venvs/` — a venv is never copied or committed, its lock file is.

This lane needs no runtime: the index is markdown and the entries point at programs that already
exist. Repo: https://github.com/shikaku2/Llamp-Skill (this file, `SKILL.md`, and the optional CLI).
Paths in entries are one machine's install paths — on another, index yours. An IN-LANE
entry (`bin: bin/<name>`, or `bin: bench/<name>` for the harnesses) needs nothing: it resolves inside
a clone of this repo.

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
bin/llamp-index cost [--db …] [--session IDS] [--limit N]  # what a session billed, and whether it ran an llamp
python3 bench/battery.py prep --spec bench/specs/synth.json  # four treatments of one task, isolated sessions
```

**Prefer `update` to `add`.** A new capability is a new *feature of an existing llamp* unless the
job is genuinely different (the GGUF byte accountant gaining `--keys`/`--tensors`/`--sha` extended
one program; it did not fork into four). `add` refuses a name that already exists and says so.

Tier ladder on each entry: `attested` (used once, by me) → `measured` (its selftest passes here
today) → `closed-form` (the rule is stated, inputs/units pinned). `selftest` is not optional decoration:
a failing probe is reported as **STALE** and the entry must not be trusted until fixed; a probe that exits 2 (`NO SAMPLE`) could not measure *this* machine - no sample, no privilege - which says nothing about the bin, so supply the sample rather than demote the entry.

---

### gguf-sections
- what: byte accountant + metadata reader for weight files — GGUF **and** safetensors (one file, or a sharded checkpoint dir read through its index): section account where every byte is attributed, KV/config metadata keys, tensor dims+dtype+offsets+`@file` absolute byte (`data_start + offset`, the byte an in-place patch writes at), per-part rollup (`--groups`, plus which layers differ in shape from their neighbours), payload sha256, two-file comparison (`--compare` whole-file; `--same-tensors A B [SUBSTR]` per-tensor byte-for-byte across two files whose layouts differ, streamed in 2 MiB chunks, and for each differing tensor the ABSOLUTE `@file` byte of its first difference in EACH file plus the two byte values there), and quant block geometry (`--block-sizes`: bytes per element measured from a tensor's own span, elements-per-block and block bytes read from llama.cpp source on the box, the account closed tensor by tensor); format detected from the magic, never the extension, and `general.architecture` reported as `kind:`; **a URL wherever a FILE fits** — a weight file on a server is accounted by HTTP byte ranges of its header prefix (a 19 MB GGUF from ~1.1 MB, a sharded checkpoint from its JSON headers) and never downloaded, and a published whole-file sha256 lets `--compare` prove a local file identical to a remote one with nothing transferred
- when: any GGUF **or safetensors/HF checkpoint** size, completeness, or "is this download whole" question; the anatomy of a checkpoint before deciding whether a model fits a card; before hand-writing ANY weight-file header parser (seven throwaway scanners preceded it); before writing a byte patch into one quant, to check the same patch lands on identical bytes in another (and at which absolute byte in each file the patch belongs); what is in a 20 GB file before deciding to download it; when a quantized file's bytes-per-element number has to be MEASURED from the file and cross-checked against the source that defines its block size
- bin: bin/gguf-sections
- env: none (stdlib only; the ggml enum header is read from `GGUF_SECTIONS_GGML_H` or `LLAMA_CPP_DIR` if set, else a bounded search that parses at most CANDIDATE_CAP=40 candidate headers and keeps the one with the most enum entries; `--block-sizes` then reads `ggml.c` + `ggml-common.h` from `GGUF_SECTIONS_GGML_SRC` or `LLAMA_CPP_DIR`, else the src dir of the tree whose `ggml.h` won, else the same bounded `$HOME` search)
- selftest: selftests/gguf-sections.py
- tier: measured
- notes: total file size is NOT a correctness signal (it moves with model-card strings); the anchor is the pair (n_tensors, payload region). For safetensors the informative numbers are trailing (the header's declared end vs the file), gaps between tensors, and dtype x shape vs the room the header reserves — `header + data == size` is trivially true and proves nothing. A config JSON dict or list over FLAT_TABLE (256) entries is answered by its COUNT instead of its contents, so a checkpoint's 151k-token vocab stays readable and `--json` stays small; the count is what a reader or a script wants, the tokens are not. `--json` inlines the per-tensor table up to 1000 tensors and says so above that; a script that needs the table passes `--with-tensors`. Quantized GGUF block sizes are not hardcoded, not vendored and not downloaded: a GGUF stores a dtype NUMBER and the geometry behind that number lives in llama.cpp's source, so `--block-sizes` reads `ggml.c`'s `type_traits[]` (`.blck_size = QK4_0`, `.type_size = sizeof(block_q4_0)`) and `ggml-common.h`'s own compiler-checked line (`static_assert(sizeof(block_q4_0) == sizeof(ggml_half) + QK4_0/2)`), resolving the `#define`s in dependency order because the real file writes bodies that name another define (`IQ3S_N_SCALE = QK_K/64`); a block struct with no assert stays out of the table rather than getting a guessed number, and a C type not in the width map makes its expression unresolvable instead of 0 bytes. Measured 2026-12-05 on a 2026-11 tree: 34 dtypes resolved — Q4_0 18 B per 32 elements, Q8_0 34/32, Q6_K 210/256, IQ3_S 110/256. The file half is MEASURED, which is what makes the mode a test instead of a lookup: a tensor's span is its packed blocks plus the 0..alignment-1 pad before the next tensor, so packed lies in (span - alignment, span], and over a real model's tensors that bound collapses to an exact fraction — 41/128 for IQ2_S, 49/128 for IQ3_XXS, 105/128 for Q6_K — exactly what the source numbers produce; predicted packed blocks + measured alignment padding then equals the payload region tensor by tensor (a 5.68 GB Q6_K file and a 13.2 GB IQ3_XXS one both close with 0 B of padding, a 288-wide q4_0 closes at 18,350,208 B), and a tensor the geometry cannot explain is NAMED with its numbers while the account says out loud that it does NOT close. With no readable source the mode prints the bytes per element the file proves plus the candidate geometries those bytes allow, and invents no elements per block: byte counts cannot separate 18 B per 32 elements from 36 B per 64, because such a file is byte-identical. Offsets in both formats are payload-relative, so the seekable number is `data_start + offset` — that is the `@file` column, and the byte a patch seeks. Two gotchas the selftest pins: (1) a whole-file `--compare` on two quants of one model answers False to everything even when most shared tensors are byte-identical; `--same-tensors` is the mode that says which ones, and it caught a real surprise — a 17-of-25 identical match on one layer where the 8 mismatches revealed the pair is a *different variant* (different expert count), not one model at two quants. (2) the candidate-header cap must bound the TOTAL list, never per pattern: per-pattern `[:4]` returned the alphabetically-first stale checkouts, dropped the live tree, and printed a dtype whose name the freshest header had (Q2_0) as a bare `type42`. The byte `--same-tensors` reports as the first difference is exact against `cmp`, and it is printed as the ABSOLUTE `@file` byte in each file (`@A`/`@B`), because two quants of one model start their payloads at different bytes and only the absolute one is seekable: on a deliberately damaged copy of a 47 GB shard `cmp` stopped at byte 20,394,332,929 and the tool named `blk.22.hc_ffn_down.weight` at byte 3,276,800 — `data_start 11,024,256 + offset 20,380,031,872 + 3,276,800` — having read 6.25 MiB, not 94 GB. `--with-tensors` works on either side of the path. A GGUF that declares `general.architecture` is answered with a `kind:` line, and a **control-vector** GGUF is named as one (cvector-generator's per-layer `direction.<layer>` F32 file, read by `--control-vector`, not a weight file) — added 2026-12-04 after a 328 KB cvec landed in a model directory.  Its probe names its own sample rule instead of leaving it implicit, and the rule is a WINDOW (MIN_SAMPLE 10 MiB .. MAX_SAMPLE 10 GiB) walked as a ladder: an in-window local .gguf, else the pinned test model already cached and re-hashed (no socket), else that model fetched, else — only when the cache was empty and the fetch failed — the best local file whatever its size, flagged `outside the size window`, else NO SAMPLE and exit 2. A floor alone was not enough: a sub-window local file must not beat the named model, because the live claims are about a WEIGHT file, and a 90 GB checkpoint is the opposite failure (`--compare would stream its payload`). Pinned: ggml-org/tiny-llamas `stories15M-q4_0` (19,077,344 B) and `stories15M-q8_0` (26,671,328 B), whose tensors, dtypes, kv_cost, ti_bytes, data_start and data_region the probe asserts number-for-number; both cached under `~/.cache/llamp/gguf-sections` (`LLAMP_GGUF_CACHE_DIR`) and sha256-VERIFIED on every use — the cache is only a cache if it is hashed, since a verified cached copy costs no socket and a lying one gets deleted and re-fetched. `LLAMP_GGUF_FETCH=0` forbids the socket while cached copies stay usable; `LLAMP_GGUF_SAMPLE` pins a file; `LLAMP_GGUF_ROOTS` sets the roots. Its live claims are opt-in (`LLAMP_GGUF_LIVE_TEST=1`) and otherwise print `NOT MEASURED` rather than passing silently. Bug fixes are edited in place in that file, not copied.
  Remote reads, added 2026-12-04: a URL is accepted wherever a FILE is — except `--same-tensors`, which streams both payloads and therefore refuses a URL and names the command that DOES answer remotely. Worth the code because a GGUF keeps its whole anatomy in one contiguous prefix: measured against huggingface.co/ggml-org/tiny-llamas, the 19,077,344 B q4_0 accounts from 1,114,112 B (kv_cost 723777, ti_bytes 3334, data_start 727136, data_region 18350208, 57 tensors — byte-identical to the local account), and a safetensors shard costs its 8-byte length plus its JSON header. Two request shapes, both measured rather than assumed: HEAD with redirects NOT followed (the 302 itself carries `x-linked-size` and `x-linked-etag`; the CDN's 206 does not repeat the etag, so size and digest come from the HEAD and content from the ranges) and GET with `Range:` following redirects (206 + `Content-Range: bytes a-b/TOTAL`; an out-of-range ask answers 416). A published etag is believed only in 64-hex form and always attributed to the hub: the same repo's 29-byte README carries a 40-hex git blob sha1, which hashes the blob header too and is not a file digest. `--compare` with either side a URL prints payload `NOT MEASURED` instead of a guessed False, and its one free payload verdict is equal WHOLE-file digests. `--sha URL` prints the hub's whole-file digest, labelled a different quantity from the payload-region hash `--sha` measures. REMOTE_HEADER_CAP = 16 MiB (`GGUF_SECTIONS_MAX_REMOTE_BYTES`) and it clamps the window as the window grows, so a cap cannot be overshot. A broken file has three shapes and three answers, all asserted: a header cut inside itself ("the header still does not fit it … Truncated GGUF"), alignment padding past EOF ("the header promises more than the bytes there"), and a short payload — which a GGUF cannot be hard-failed on, because it declares no total length, so it warns per flat tensor exactly where the same file warns when truncated locally. `parse_remote(url, head=…, rng=…)` takes its two request shapes as arguments and `StrictReader` refuses a short read before `struct` can mistake missing bytes for zeros, so `tests/test_gguf_remote.py` drives the whole remote path from fixture bytes and NO unit test in this lane opens a socket.
- updated: 2026-12-05T02:07:08
- bin-external: false



<!-- new entries go below this line; keep the field list exactly as above, one line per field -->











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


### token-battery
- what: measures what a lane is worth — runs one task four ways in isolated headless OpenCode sessions (no lane at all; a lane missing the program AND its binary; a lane at a commit missing the feature; the lane as it is) and reads each run's billed tokens out of that run's own session DB, then grades each answer's whole published text against ground truth: prompt-side vs billed tokens, bins run vs bins read vs scripts derived, and a savings ratio against the no-lane control
- when: before claiming a lane or an llamp saved anything, before arguing which entry to keep, and whenever the answer to "how do you know?" is a memory rather than a table; also to re-check a lane after a big change
- bin: bench/battery.py
- env: none (stdlib only; needs `opencode` on PATH and a model the OpenCode install can reach, since each run gets its own XDG_CONFIG_HOME and sees only the provider config you copy in)
- selftest: selftests/token-battery.py
- tier: measured
- notes: A battery is a spec (bench/specs/*.json): lanes (commit + strip + drop_files), the two task texts, workspace files, and the facts to grade. `specs/synth.json` is self-contained — `prep` synthesizes GGUF fixtures whose ground truth is known by construction, so facts are generated rather than hand-written; `specs/gguf-accounting.json` is the published battery (three real weight files supplied with `--fixture`, pinned lane commits). Isolation is the measurement: per-run XDG dirs and HOME, PATH holding only that treatment's lane bins, `git archive` copies of pinned commits so no agent can touch a real lane or index, per-run scratch, and the control metered against the FULL index as the contamination check (an empty `bins run` line proves nothing leaked). Two rules that decide whether a number means anything: **a create treatment must drop the BINARY, not only the index entry** — a lane copy that still ships the program is a reuse run wearing a create label; and **run the sessions one at a time** — concurrent runs on one served decode queue on each other and every number moves. Each primary is followed by a second task in the same workspace and DB (the control too): a lane that was built or extended pays once and then bills like the reuse run, and the follow-up is where the difference is largest. Measured battery, 2026-12-04, one local model, n=1 per treatment: reuse 3.21x cheaper prompt-side than no-lane (125,343 vs 401,858) and the only treatment that answered every fact; creating the missing program cost 117,225 tokens MORE than the control (519,083) while buying a permanent answer — its follow-up cost 12.5x less than the control's; extending the existing program cost 3.39x the control's tokens and was the only treatment that touched the lane (12 runs, 1 read, 10 writes) while staying 11/12 correct. Caveats the harness states rather than hides: prompt-side is cache-read-dominated so it tracks tool-call count; grading is presence-of-a-number, not prose quality; one session per treatment is one sample; and "no lane" is not "no tooling" — a system-installed converter was readable in every treatment including the control.
- updated: 2026-12-05T00:00:00
- bin-external: false

