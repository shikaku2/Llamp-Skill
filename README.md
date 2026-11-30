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

No runtime, no dependency, no service. **llamp is markdown plus the programs it points at.**

## Install

```bash
git clone https://github.com/shikaku2/Llamp-Skill.git llamp
# as a skill for any harness that reads .agents/skills:
cp -r llamp ~/.agents/skills/llamp          # or symlink it
```

Then read `SKILL.md` — it carries the pre-task hook (screen the task against the index) and the
post-task hook (sweep scratch for a script worth promoting).

## The index format

See [`llamp.md`](llamp.md) — the fields are `what`, `when`, `bin`, `env`, `selftest`, `tier`,
`notes`, `updated`. The full contract is in `SKILL.md`; the four rules that matter most:

1. **Prefer editing an entry to adding one.** A new capability is usually a new feature of an
   existing program. The GGUF byte accountant below gained `--keys`, `--tensors`, `--sha` and
   `--compare`; it never forked into four llamps.
2. **Never copy a program that has a canonical home** — index the path where it lives. Copying forks
   it, and then two files own the same bug fix.
3. **Every entry should have a `selftest`:** a script that runs the bin on a real sample and fails
   loudly. Path drift, a renumbered dtype enum, a broken build — the probe is what turns "this llamp
   is stale" from a guess into a fact. An entry without a probe has a tier that is a claim.
4. **Portability first:** stdlib-only programs. If an entry needs an environment, its launcher names
   the interpreter by absolute path and the lock, not the tree, is committed.

Tiers: `self-only` → `measured` (probe passes today) → `closed-form` (the rule is stated, inputs
and units pinned).

## The exemplar: `gguf-sections`

A GGUF byte accountant that answers the questions that cost the most re-derivation: how many bytes
are header vs KV metadata vs tensor-info vs padding vs payload; which section grew between two
exports of "the same" weights; is the tensor payload actually identical. Its whole lesson is in one
line of the index:

> total file size is **not** a correctness signal — it moves with model-card strings. The anchor is
> the pair `(n_tensors, payload region)`.

Four throwaway scanners were hand-written before it existed. Its `selftest` re-checks the accounting
identities (`24 + kv + tensor-info + padding == data_start`, `data_start + payload == size`) and the
dtype-enum lookup, so a drift in the tool shows up here instead of in someone's wrong conclusion.
Its path in `llamp.md` is that box's install path — index yours.

## Optional: `bin/llamp-index`

Deterministic bookkeeping only — stdlib, zero model calls — so the index cannot quietly accumulate
rumours: `add`/`update` refuse to name a `bin` or `selftest` that is not on disk, `check` screens a
task against the index's own `what`/`when` lines, `review` sweeps scratch and says `NEW` or
`UPDATE <existing>`, `selftest` reports `OK / NO PROBE / STALE`.

Hand-editing `llamp.md` is a completely valid workflow; the CLI is a convenience, and a passing
probe — not the tool — is the safety net.

## Why the checks are dumb on purpose

Scoring by token overlap against the index's own lines beats an embedding router at this scale, and
it dodges a measured failure mode: with a router, mis-routes grew 4 → 27 as the entry set grew 25 →
240 at a fixed threshold. Names that a model can read are a better index than vectors when there are
tens of entries, not thousands.

MIT — see [LICENSE](LICENSE).
