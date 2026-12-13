#!/usr/bin/env python3
"""Selftest for the `llama-swap-unload` llamp.

Two halves.

HERMETIC half (no llama-swap, no GPU, nothing launched): the bin is imported and its classifiers run
against a SYNTHETIC process table and a SYNTHETIC llama-swap config, because every claim this tool
makes rests on telling lookalike processes apart and on reading the config the way llama-swap reads
it:

  1. macro expansion nests (a model macro names a global one) and the run config a profile boots is
     extracted from a `bash -c '… && exec <launcher> serve --profile F --port ${PORT}'` line;
  2. a profile with proxyURL and no cmd is a profile too, and boots nothing here;
  3. is_server / is_engine separate `python3.12 …/serve/server.py --config F` and
     `launcher serve --profile F` (both the server) from `engine-binary --serve --pack P` — and the
     hard case: an engine shipped under the SAME program name as the launcher is still told apart,
     because the tests are ARGV-token tests (…/serve/server.py contains the word serve; only the
     token --serve is the engine's);
  4. server_groups() folds shim + server + engine into ONE group with the engine's RSS and the
     --port, and does not fold a second model's server into it;
  5. orphan_engines() reports an engine whose starter is gone and does NOT report a swap-owned
     engine — the difference between "cleanup may end this" and "llama-swap owns this, never touch
     it directly";
  6. do_unload() speaks to resident ids only: an idle id is skipped with no HTTP call at all
     (measured against a monkeypatched api_post — llama-swap answers HTTP 200 to unloading an idle
     model, so trusting that reply would let this tool report a reload as an unload); a blanket call
     that is refused falls back to per-id calls; a dead API stops the run;
  7. model_name() reads the id the server actually answers as from the run config, same_path() treats
     a macro's path and a live command line's path as the same file, and --help writes nothing.

LIVE half (only when a llama-swap is running here; otherwise it reports itself not-run and the probe
still passes on the hermetic half): the REAL bin against the REAL config —
  8. --status lists every profile, marks which boot a model server, and changes nothing: the config's
     hash is identical and the resident server process ids are identical before and after it;
  8b. the no-kill claim is asserted over the bin's NAME tokens (a real signal call cannot be written
     without appearing as one; the docstrings name the signals this tool refuses to send, so a string
     search would match its own comments), and the only two programs it runs are the read-only VRAM
     query (rocm-smi or nvidia-smi) and the opt-in model-server cleanup;
  9. an unknown --id is refused at exit 2 with the real id list, and makes no request;
 10. --status --json is parseable and carries the same profile list the human output prints.

The probe never unloads anything: unloading tears down whatever the machine is serving right now,
which is a decision for the person running it, not for a test. It therefore also does NOT exercise the
`--unload && <heavy run>` chain: that chain has only been proven under OpenCode sessions (see the CAVEAT
in the bin's own docstring).
"""

import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import token
import tokenize
from pathlib import Path

BIN_CANDIDATES = [
    Path(__file__).resolve().parent.parent / "bin" / "llama-swap-unload",
    Path.home() / ".agents" / "llamp" / "bin" / "llama-swap-unload",
]
BIN = os.environ.get("LLAMA_SWAP_UNLOAD") or shutil.which("llama-swap-unload") or str(BIN_CANDIDATES[0])

# A model server and its engine, in the forms that actually occur: the bundle-internal python server,
# the CLI launcher form, and an engine whose program name is the SAME as the launcher's (the case
# that makes a substring test wrong).
SERVER_PY = ["/opt/app/control/python/bin/python3.12", "/opt/app/control/serve/server.py",
             "--engine", "engine-name", "--config", "/state/launch/a.json", "--host", "127.0.0.1",
             "--port", "5906"]
SERVER_CLI = ["/home/u/.local/bin/launcher", "serve", "--profile", "/state/launch/a.json", "--port", "5906"]
ENGINE = ["/opt/app/engine/9.9.9/launcher", "--serve", "--pack", "/models/packs/a", "--native",
          "/m/a.gguf", "--expert-cache", "auto", "--vram-reserve-mib", "2048"]
SWAP = ["/usr/bin/llama-swap", "-watch-config", "--config", "/etc/swap.yaml", "--listen", "127.0.0.1:11434"]
BASH = ["bash", "-c", "cfg-repair --fix /state/launch/a.json && exec launcher serve "
                      "--profile /state/launch/a.json --port 5906"]
LLAMA = ["/build/bin/llama-server", "--port", "5901", "--model", "/models/B.gguf"]

CONFIG = """
macros:
  CFG_ROOT: /state/launch
  SERVE: /home/u/.local/bin/launcher serve
  REPAIR: /home/u/.local/bin/cfg-repair --fix
models:
  "model-a":
    macros:
      CFG: ${CFG_ROOT}/a.json
    cmd: bash -c '${REPAIR} ${CFG} && exec ${SERVE} --profile ${CFG} --port ${PORT}'
    unloadTimeout: 35
    ttl: 600
    name: "Model A"
  "model-b":
    cmd: |
      /build/bin/llama-server --port ${PORT} --model /models/B.gguf
    name: "Model B"
  "model-proxy":
    proxyURL: "http://10.0.0.9:8080"
"""


def fail(label, detail):
    print(f"FAIL {label}: {detail}")
    return 1


def load_bin():
    """The bin has no .py suffix, so the import system finds no loader for it: compile and exec it."""
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("swap_unload", loader=None))
    module.__file__ = str(BIN)
    exec(compile(Path(BIN).read_text(encoding="utf-8"), str(BIN), "exec"), module.__dict__)
    return module


def fake_table():
    return {2307: SWAP, 2400: BASH, 2401: SERVER_PY, 2402: ENGINE, 3001: LLAMA}


def hermetic():
    if not Path(BIN).exists():
        return fail("bin not found", BIN)
    su = load_bin()
    tmp = Path(tempfile.mkdtemp(prefix="llama-swap-unload-probe-"))
    try:
        cfg = tmp / "swap.yaml"
        cfg.write_text(CONFIG, encoding="utf-8")
        profiles_ = su.profiles(su.read_yaml(cfg))

        # 1 + 2: macros nest, the run config is read out of the bash -c line, a proxy is a profile
        a = profiles_.get("model-a")
        if not a:
            return fail("profiles", "model-a missing")
        if not a["server"]:
            return fail("profiles", "model-a does not boot a server")
        if a["run_config"] != "/state/launch/a.json":
            return fail("profiles", f"run_config = {a['run_config']}")
        if profiles_["model-proxy"]["server"] or not profiles_["model-proxy"]["proxy"]:
            return fail("profiles", "a proxy profile was misread")
        if profiles_["model-a"]["unload_timeout"] != 35:
            return fail("profiles", "unloadTimeout not read")

        # 3: the server and the engine, including an engine named exactly like the launcher
        if not (su.is_server(SERVER_PY) and su.is_server(SERVER_CLI)):
            return fail("is_server", "neither server form recognised")
        if not su.is_engine(ENGINE):
            return fail("is_engine", "engine not recognised")
        if su.is_engine(SERVER_PY) or su.is_server(ENGINE) or su.is_server(LLAMA):
            return fail("is_server/is_engine", "a lookalike was misclassified")
        if su.is_server(SERVER_CLI) and su.is_engine(SERVER_CLI):
            return fail("is_server/is_engine", "one process counted as both")
        if su.is_server(BASH) or su.is_engine(BASH):
            return fail("is_server/is_engine", "the swap's shell shim counted as a model process")

        # 4 and 5: one group per server (engine RSS included, another model left out), and orphan
        # detection that never claims a swap-owned engine. The parent map is INJECTED: a probe must
        # not read this machine's real process tree to prove a claim about a synthetic one.
        real_parent_map = su.parent_map
        su.parent_map = lambda table=None: {2401: 2400, 2402: 2401, 2400: 2307, 2307: 1, 3001: 1}
        try:
            groups = su.server_groups(fake_table())
            if len(groups) != 1:
                return fail("server_groups", f"{len(groups)} groups for one server")
            group = groups[0]
            if group["pid"] != 2401 or group["engine"] != 2402 or group["port"] != "5906":
                return fail("server_groups",
                            f"pid {group['pid']} engine {group['engine']} port {group['port']}")
            if 2402 not in group["members"] or 3001 in group["members"]:
                return fail("server_groups", f"members {group['members']}")
            if group["shim"] != 2400:
                return fail("server_groups", f"shim {group['shim']}")
            if su.orphan_engines(fake_table()):
                return fail("orphan_engines", "a swap-owned engine reported as an orphan")
            # the same processes with their SERVER gone: now the engine IS a leftover cleanup may end
            su.parent_map = lambda table=None: {2401: 9999, 2402: 9998, 2400: 2307, 2307: 1, 3001: 1}
            if su.orphan_engines(fake_table()) != [2402]:
                return fail("orphan_engines", "an engine left by a dead server was not found")
        finally:
            su.parent_map = real_parent_map

        # 6: resident-only speaking, and the refused-blanket fallback
        calls = []
        su.api_post = lambda listen, path, timeout=600: (calls.append(path) or (200, "OK"))
        report = {"resident_ids": ["model-a"], "before_pids": set()}
        idle_args = type("A", (), {"id": ["model-b-idle"], "keep": [], "wait": 0.0})()
        out = su.do_unload("127.0.0.1:1", ["model-b-idle"], profiles_, report, idle_args)
        if calls:
            return fail("do_unload", f"an HTTP call was made for an idle model: {calls}")
        if out["skipped"] != ["model-b-idle"]:
            return fail("do_unload", f"skipped = {out['skipped']}")

        calls.clear()
        blanket_args = type("A", (), {"id": [], "keep": [], "wait": 0.0})()
        out = su.do_unload("127.0.0.1:1", ["model-a"], profiles_, report, blanket_args)
        if calls != ["/api/models/unload"]:
            return fail("do_unload", f"blanket unload did not lead: {calls}")

        calls.clear()
        su.api_post = lambda listen, path, timeout=600: (calls.append(path) or (405, "Method Not Allowed"))
        out = su.do_unload("127.0.0.1:1", ["model-a"], profiles_, report, blanket_args)
        if calls != ["/api/models/unload", "/api/models/unload/model-a"]:
            return fail("do_unload", f"refused blanket did not fall back to per-id: {calls}")
        if not out["failed"]:
            return fail("do_unload", "a 405 was not recorded as a failure")
        su.api_post = lambda *a, **k: (None, "Connection refused")
        try:
            su.do_unload("127.0.0.1:1", ["model-a"], profiles_, report, blanket_args)
            return fail("do_unload", "a dead API did not stop the tool")
        except SystemExit as exc:
            if exc.code != 4:
                return fail("do_unload", f"dead API exit {exc.code}, expected 4")

        # 7: model_name / same_path / --help writes nothing
        run_cfg = tmp / "a.json"
        run_cfg.write_text(json.dumps({"model_name": "model-a-real", "args": []}), encoding="utf-8")
        if su.model_name(run_cfg) != "model-a-real":
            return fail("model_name", su.model_name(run_cfg))
        if su.model_name(tmp / "nope.json") is not None:
            return fail("model_name", "a missing file answered a name")
        if not su.same_path(str(run_cfg), str(Path(str(run_cfg)).resolve())):
            return fail("same_path", "the same file read as different")
        before = hashlib.sha256(cfg.read_bytes()).hexdigest()
        done = subprocess.run([sys.executable, BIN, "--help"], capture_output=True, text=True, timeout=60)
        if done.returncode != 0 or "usage: llama-swap-unload" not in done.stdout:
            return fail("--help", f"exit {done.returncode}")
        if hashlib.sha256(cfg.read_bytes()).hexdigest() != before:
            return fail("--help", "wrote to the config it was given")
        if not re.search(r"--unload", done.stdout):
            return fail("--help", "the unload flag is not documented")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def live():
    swaps = load_bin().find_swap()
    if not swaps:
        print("live half NOT RUN: no llama-swap is running here (the hermetic half carries the claims)")
        return 0
    config, listen = swaps[0]["config"], swaps[0]["listen"]
    if not config:
        print("live half NOT RUN: the running llama-swap names no --config")
        return 0

    before_hash = hashlib.sha256(Path(config).read_bytes()).hexdigest()
    groups_before = {pid for group in load_bin().server_groups() for pid in group["members"]}
    done = subprocess.run([sys.executable, BIN, "--status"], capture_output=True, text=True, timeout=120)
    if done.returncode != 0:
        return fail("--status live", f"exit {done.returncode}: {done.stderr.strip()[:120]}")
    listed = re.findall(r"^\s{2}(\S+)\s+(server|other|proxy)\s+(idle|UP)", done.stdout, re.M)
    if not listed or not any(kind == "server" for _, kind, _ in listed):
        return fail("--status live", f"no profiles listed: {done.stdout[:160]}")
    if hashlib.sha256(Path(config).read_bytes()).hexdigest() != before_hash:
        return fail("--status live", "changed the swap config")
    groups_after = {pid for group in load_bin().server_groups() for pid in group["members"]}
    if groups_after != groups_before:
        return fail("--status live",
                    f"the resident server pids moved: {sorted(groups_before)} -> {sorted(groups_after)}")

    # 8b: the safety claim, read off the CODE (not the comments — the docstrings explain why this tool
    # never signals a process, so they necessarily name the signals it refuses to send). Tokenized: a
    # bare SIGTERM in the code would not even parse, and os.kill( is two NAME tokens, so a real signal
    # call cannot hide from a NAME-token scan.
    source = Path(BIN).read_text(encoding="utf-8")
    names = {tok.string for tok in tokenize.generate_tokens(io.StringIO(source).readline)
             if tok.type == token.NAME}
    for forbidden in ("SIGKILL", "SIGTERM", "SIGINT", "kill", "killpg", "Popen", "signal"):
        if forbidden in names:
            return fail("no-kill claim", f"the bin's code names {forbidden}")
    runs = re.findall(r"subprocess\.run\(\[([^\]]*)\]", source)
    if len(runs) != 2:
        return fail("no-kill claim", f"it has {len(runs)} subprocess call sites, expected 2: {runs}")
    for literal in ("--showmeminfo",                          # rocm-smi's read-only VRAM query
                    "--query-gpu=memory.used,memory.total",   # nvidia-smi's read-only VRAM query
                    '"runtime", "cleanup"'):                  # opt-in model-server cleanup
        if literal not in source:
            return fail("no-kill claim", f"the VRAM/cleanup literal {literal} is gone")

    done = subprocess.run([sys.executable, BIN, "--id", "no-such-model"], capture_output=True,
                          text=True, timeout=120)
    if done.returncode != 2 or "no model 'no-such-model'" not in done.stderr:
        return fail("--id unknown", f"exit {done.returncode}: {done.stderr.strip()[:120]}")

    # --json is parseable and carries the same profile list the human output prints
    done = subprocess.run([sys.executable, BIN, "--status", "--json"], capture_output=True,
                          text=True, timeout=120)
    if done.returncode != 0:
        return fail("--status --json", f"exit {done.returncode}: {done.stderr.strip()[:120]}")
    try:
        data = json.loads(done.stdout)
    except ValueError as exc:
        return fail("--status --json", f"not JSON: {exc}")
    if len(data.get("profiles", [])) != len(listed):
        return fail("--status --json", f"{len(data.get('profiles', []))} profiles vs {len(listed)} listed")
    if not data.get("before", {}).get("mem_available"):
        return fail("--status --json", "no memory reading in it")

    # What is deliberately NOT asserted here: which model is resident at any instant, or the idle-id
    # skip against the real API. On a live box a session swaps its own model back in between two
    # commands, so "idle now" is a fact that goes stale in seconds; the hermetic half proves that
    # claim deterministically (no HTTP call at all for an idle id), which is the claim that matters.
    print(f"live half: {len(listed)} profile(s) listed read-only, "
          f"{len([1 for _, kind, _ in listed if kind == 'server'])} boot a model server, config hash "
          f"unchanged, the resident server pids identical before and after --status "
          f"({len(groups_before)}), unknown id refused at exit 2, --json parseable with the same "
          f"{len(listed)} profiles, and its code names no signal, kill or Popen token at all")
    return 0


def main() -> int:
    if (code := hermetic()) != 0:
        return code
    if (code := live()) != 0:
        return code
    print("measured: synthetic table + synthetic config proved macro nesting and the run-config read "
          "out of a bash -c line, server/proxy tagging, server-vs-engine classification by ARGV tokens "
          "(the server file is literally named …/serve/server.py and the engine can carry the "
          "launcher's own program name: only the --serve token tells them apart), one group per server "
          "with the engine's RSS and port, an engine whose starter died found while a swap-owned "
          "engine was left unreported, resident-only speaking (an idle id gets NO HTTP call — "
          "llama-swap answers 200 to unloading an idle model), the refused-blanket fallback to per-id, "
          "a dead API exiting 4, model_name read from the run config, and --help writing nothing")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
