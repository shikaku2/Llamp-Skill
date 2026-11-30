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
