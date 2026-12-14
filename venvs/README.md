# venvs — never copied, always recreated

An environment here is a **build artifact**, not content. A venv hardcodes absolute paths in
`pyvenv.cfg` and in every script shebang, so copying or committing one produces an environment
that points at another machine and fails in ways that look like the tool being broken.

Rules:

1. The **lock travels**, the venv does not: `venvs/<name>.lock` (a pinned requirements list).
   Create the env from it:
   ```bash
   uv venv ~/.agents/llamp/venvs/<name> && uv pip install -p ~/.agents/llamp/venvs/<name>/bin/python -r ~/.agents/llamp/venvs/<name>.lock
   ```
   Fallback without uv: `python3 -m venv ~/.agents/llamp/venvs/<name> && ~/.agents/llamp/venvs/<name>/bin/pip install -r ~/.agents/llamp/venvs/<name>.lock`
2. **A llamp's program names its interpreter by absolute path** —
   `~/.agents/llamp/venvs/<name>/bin/python …` — never bare `python`. That path *is* the
   dependency declaration; there is nothing to resolve at run time.
3. Anything declared in `llamp.md` as `env: <name>` must have a matching venv **and** lock.
   `bin/llamp-index envs` checks that, flags a venv whose `pyvenv.cfg` home no longer exists,
   and prints the recreate recipe.
4. Prefer stdlib-only programs (the way `gguf-sections` and this toolchain stay portable). A
   venv should be the exception, and `uv run --with '<dist>' …` is the no-persist alternative.
5. Never place venvs on paths that vanish: `~/.cache/opencode/tmp` is aged to 7 d
   (`e %C/opencode/tmp - - - 7d` in `~/.config/user-tmpfiles.d/99-cache-clean.conf`),
   `/tmp` is RAM-backed tmpfs cleared at reboot, and `/tmp/opencode` is on it. They belong here, on real disk.
6. **The uv-ephemeral kind: `venvs/<name>.uv.lock`, no venv at all.** A program in this kind runs
   `uv run --no-project --with <each line of the lock> …`, and uv assembles the environment per
   invocation, in its own cache, and deletes it at exit. Measured on 2026-12-13 (`tmon`): the
   per-run environment is a ~30 KB shim venv whose `site-packages` is one `.pth` pointing into
   uv's content-addressed store, so the package content is paid **once** (7.9 MB unpacked for
   pytest + coverage + pytest-testmon) and each run costs ~0.1 s; `uv run --offline` works once
   cached. The lock travels, the environment never does — same rule as rule 1, with no directory
   to recreate. Two facts a program in this kind must declare to its user:
   - `--no-project` is what keeps it ephemeral. Plain `uv run` in a directory containing a
     `pyproject.toml` creates and syncs `.venv` **there** and installs the project's own
     dependencies — a durable artifact in the user's tree, and a different mode (offer it
     explicitly, as `tmon --project-env`, for when the project's deps are the point).
   - The interpreter is a *choice*: uv's default resolves a uv-managed CPython (hermetic — the
     measured probe run showed `plugins: testmon-2.4.2` and nothing else), while `--python 3.14`
     selects the system interpreter *with its system site-packages*, so distro pytest plugins
     (typeguard, hypothesis, pytest-cov, asyncio, mock, …) join the run silently. Print the
     interpreter and package versions on every run; a probe should assert the hermetic case.
   An `env:` note naming this kind is free-form prose, not a venv name: `bin/llamp-index envs`
   looks for `<name>` + `<name>.lock` pairs, so it reports such an entry as "no venv" by design.
