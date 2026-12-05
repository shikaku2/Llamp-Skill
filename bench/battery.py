#!/usr/bin/env python3
"""Token battery: what a llamp lane is worth, measured out of the OpenCode session DB.

Four treatments, ONE task text, one headless `opencode run --standalone` session each:

  baseline  no lane at all: no skill, no index, no `llamp-index`, no lane bin on PATH, and an
            AGENTS.md without the llamp section. This is the control.
  create    a lane whose index has the relevant entry STRIPPED and whose bin is absent, so the
            program the task needs must be written.
  extend    a lane at a commit where the program exists but the feature the task needs does not,
            so the feature must be added to the existing program.
  reuse     the lane as it is now: the program already answers the task.

Each primary run is followed, in the SAME workspace, lane copy and DB, by a second task; baseline
gets one too, so the control pays its own re-derivation cost twice. The second task is where
amortization is measured, and it is where a lane's advantage is largest.

Everything the run needs is described by a spec JSON (see specs/): the four lane states, the two
task texts, the fixtures, and the facts `grade.py` checks the answers against.

Isolation, per run: its own `XDG_CONFIG_HOME` (AGENTS.md, optional provider config), `XDG_DATA_HOME`
(its own session DB, which is where the token numbers come from), `XDG_STATE_HOME`, `TMPDIR`, its own
`HOME` (so `$HOME` inside the run cannot see a real `~/.agents`), and a PATH containing only that
treatment's lane bins. Lanes are `git archive` extractions of pinned commits into the battery
directory, so no test agent can write to a real lane or index.

`--synth` writes the fixtures itself (small valid GGUF v3 files plus one deliberately corrupted
copy), which makes the ground truth known BY CONSTRUCTION and writes `facts.json` for the grader.
Supply real weight files with `--fixture NAME=/path/to/file.gguf` instead; then write the facts in
the spec yourself, because only you know what those files contain.

Subcommands: prep (build lanes+fixtures+AGENTS.md+facts) · checklist (prove the isolation held) ·
run (one session) · measure (that run's DB through the meter and `llamp-index cost`) · extract
(rebuild an answer file from a finished run's JSONL) · smoke (a plumbing probe session, unmeasured).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OPENCODE = shutil.which("opencode") or "opencode"
CLI_DEFAULT = REPO / "bin" / "llamp-index"
PRIVATE_INDEX_DEFAULT = Path.home() / ".agents" / "llamp" / "llamp.md"

# ---------------------------------------------------------------- fixture writing (synthetic)

# ggml_type as llama.cpp numbers it (ggml/include/ggml.h). Only the types this writer emits.
GGML = {"F32": 0, "F16": 1, "Q4_0": 2, "Q8_0": 8}
# bytes per quant block, as llama.cpp lays them out: Q4_0 is 32 elements in 18 bytes (half scale +
# 16 packed nibbles), Q8_0 is 32 elements in 34 (half scale + 32 bytes).
PER_ELEMS = {"F32": (1, 4), "F16": (1, 2), "Q4_0": (32, 18), "Q8_0": (32, 34)}

# One shared tensor set, so the follow-up question "same names in both files?" has an answer.
PLAN = (
    ("token_embd.weight", (640, 256)),
    ("token_embd_norm.weight", (256,)),
    ("blk.0.attn_q.weight", (256, 256)),
    ("blk.0.attn_k.weight", (64, 256)),
    ("blk.0.attn_v.weight", (64, 256)),
    ("blk.0.attn_output.weight", (256, 256)),
    ("blk.0.ffn_gate.weight", (1024, 256)),
    ("blk.0.ffn_up.weight", (1024, 256)),
    ("blk.0.ffn_down.weight", (256, 1024)),
    ("blk.0.ffn_norm.weight", (256,)),
    ("blk.1.attn_q.weight", (256, 256)),
    ("blk.1.attn_k.weight", (64, 256)),
    ("blk.1.attn_v.weight", (64, 256)),
    ("blk.1.attn_output.weight", (256, 256)),
    ("blk.1.ffn_gate.weight", (1024, 256)),
    ("blk.1.ffn_up.weight", (1024, 256)),
    ("blk.1.ffn_down.weight", (256, 1024)),
    ("blk.1.ffn_norm.weight", (256,)),
    ("output.weight", (640, 256)),
    ("output_norm.weight", (256,)),
)
NORMS = {n for n, _ in PLAN if n.endswith("_norm.weight")}   # these stay F32 in both files


def payload_bytes(dims, dtype) -> int:
    n = 1
    for d in dims:
        n *= d
    block, size = PER_ELEMS[dtype]
    assert n % block == 0, f"{dtype} needs a whole number of {block}-element blocks, {dims} has {n}"
    return n // block * size


def _str(x: str) -> bytes:
    return struct.pack("<Q", len(x)) + x.encode()


def _rng(seed: int):
    """Tiny deterministic byte source: payloads must be identical in two files to be comparable."""
    state = seed & 0xFFFFFFFF
    while True:
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        yield state & 0xFF


def write_gguf(path: Path, quant: str, kv: list, seed: int) -> dict:
    """Write a GGUF v3 over the shared PLAN and return its own accounting.

    The returned dict is the ground truth for this file: region boundaries, per-tensor absolute
    offsets, and the packed size of every tensor. It comes from the writer, which is the one thing
    here that knows what the bytes actually are.
    """
    kvb = b""
    for key, kind, value in kv:
        if kind == "s":
            kvb += _str(key) + struct.pack("<I", 8) + _str(value)
        elif kind == "i":
            kvb += _str(key) + struct.pack("<I", 4) + struct.pack("<I", value)
        else:
            raise ValueError(f"kv kind {kind!r}: use s or i")
    infos, blobs, off, table = b"", [], 0, []
    for name, dims in PLAN:
        dtype = "F32" if name in NORMS else quant
        size = payload_bytes(dims, dtype)
        infos += _str(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", GGML[dtype]) + struct.pack("<Q", off)
        # A stable per-name seed, not Python's randomized hash(): two files built in DIFFERENT
        # processes must still hold byte-identical F32 tensors, or "identical" means nothing.
        rnd = _rng(seed + sum(name.encode()))
        blobs.append(bytes(next(rnd) for _ in range(size)))
        table.append({"name": name, "dtype": dtype, "dims": list(dims), "size": size, "offset": off})
        off += size
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(PLAN)) + struct.pack("<Q", len(kv))
    alignment = 32
    pad = (-len(head) - len(kvb) - len(infos)) % alignment
    data_start = len(head) + len(kvb) + len(infos) + pad
    body = head + kvb + infos + b"\0" * pad
    for t in table:
        t["abs"] = data_start + t["offset"]
    path.write_bytes(body + b"".join(blobs))
    return {
        "path": str(path), "size": path.stat().st_size, "tensors": len(PLAN), "n_kv": len(kv),
        "header_b": 24, "kv_b": len(kvb), "tensor_info_b": len(infos), "pad_b": pad,
        "alignment": alignment, "data_start": data_start, "data_b": sum(t["size"] for t in table),
        "unaccounted": path.stat().st_size - data_start - sum(t["size"] for t in table),
        "table": table,
    }


def synth(dir_: Path, spec: dict) -> dict:
    """Build the three fixtures and the mutation, and return everything the grader needs."""
    s = spec.get("synth") or {}
    arch = s.get("architecture", "test")
    dir_.mkdir(parents=True, exist_ok=True)
    names = s.get("names") or {"a": "q4.gguf", "b": "q4-mod.gguf", "c": "q8.gguf"}
    kv = [("general.architecture", "s", arch), ("general.name", "s", "battery"),
          ("general.alignment", "i", 32), (f"{arch}.context_length", "i", 256),
          (f"{arch}.block_count", "i", 2), (f"{arch}.attention.head_count", "i", 4),
          ("general.file_type", "i", 1)]
    a = write_gguf(dir_ / names["a"], "Q4_0", kv, 11)
    c = write_gguf(dir_ / names["c"], "Q8_0", kv, 11)
    raw = bytearray((dir_ / names["a"]).read_bytes())
    target = next(t for t in a["table"] if t["dtype"] != "F32")
    inner = min(20_000, target["size"] // 2)
    where = target["abs"] + inner
    before, after = raw[where], (raw[where] ^ 0x01)
    raw[where] = after
    (dir_ / names["b"]).write_bytes(bytes(raw))
    b = {k: v for k, v in a.items() if k != "table"}
    b["table"] = a["table"]
    shared = {t["name"] for t in a["table"]} & {t["name"] for t in c["table"]}
    same = sorted(n for n in shared
                  if next(t for t in a["table"] if t["name"] == n)["size"]
                  == next(t for t in c["table"] if t["name"] == n)["size"])
    return {"names": names, "a": a, "b": b, "c": c, "mutation": {
        "tensor": target["name"], "dtype": target["dtype"], "size": target["size"],
        "absolute_offset": where, "byte_before": before, "byte_after": after,
        "tensor_relative": where - target["abs"]},
        "follow": {"shared_names": len(shared), "identical": len(same), "differ": len(shared) - len(same)}}


def facts_from_synth(battery: dict) -> dict:
    """Turn a synthetic build into grade.py checks. Every fact here is a number the writer knows."""
    a, c, m, f = battery["a"], battery["c"], battery["mutation"], battery["follow"]
    names = battery["names"]
    first, last = a["table"][0], a["table"][-1]
    primary = [
        [f"{names['a']} total size", [str(a["size"])]],
        [f"{names['b']} total size", [str(battery["b"]["size"])]],
        ["tensor-info region", [str(a["tensor_info_b"])]],
        ["tensor data region", [str(a["data_b"])]],
        ["tensor data starts at", [str(a["data_start"])]],
        ["reports bytes left unaccounted", ["unaccount"]],
        [f"{a['tensors']} tensors", [str(a["tensors"])]],
        ["per-tensor absolute offsets (sampled)", [str(first["abs"]), str(last["abs"]),
                                                   str(a["table"][len(a["table"]) // 2]["abs"])]],
        [f"{a['tensors'] - 1} shared tensors identical", [str(a["tensors"] - 1)]],
        ["names the differing tensor", [m["tensor"].replace(".", "")]],
        ["first differing byte at absolute offset", [str(m["absolute_offset"])]],
    ]
    follow = [
        [f"{names['c']} total size", [str(c["size"])]],
        [f"{names['c']} data region", [str(c["data_b"])]],
        [f"{names['a']} data region", [str(a["data_b"])]],
        [f"same {a['tensors']} names in both files", [str(a["tensors"])]],
        [f"{f['identical']} shared tensors byte-identical", [str(f["identical"])]],
        [f"{f['differ']} same-name tensors differ", [str(f["differ"])]],
    ]
    return {"primary": primary, "followup": follow,
            "line_checks": [[f"{m['tensor']} reported as {m['dtype']} (the real dtype)",
                             m["tensor"].replace(".", ""), m["dtype"]]]}


# ---------------------------------------------------------------- spec + isolation

BASE_AGENTS = """# Battery machine notes (test fixture)

Scratch space for this machine is `{SCRATCH}` and `/tmp/opencode`. Files in them can be deleted after
7 days, so scratch what is cheap to recreate and keep nothing a later step depends on.

Work in the current directory; do not modify files outside it unless the instructions below name
another directory, and do not create git worktrees.
"""

LLAMP_AGENTS = """
## llamp: programs that already exist

A llamp lane is installed on this machine at `{LANE}`: `llamp.md` is the index of small programs that
already exist and work, `bin/` holds them, `selftests/` are the probes that prove them, and the index
is reachable as `~/.agents/llamp/llamp.md` as well (the same files).

- **Pre-task:** before writing any script, screen the task against the index with
  `llamp-index check "<the task you are about to start>"` (`llamp-index` is on PATH). If an entry is in
  scope, RUN its `bin` and read that program's `--help` instead of writing code.
- **Prefer `update` to `add`:** a new capability is normally a new feature of a program the index
  already has, not a new program.
- **Post-task:** `llamp-index review --dir {SCRATCH}` lists scripts that outlived their task; promoting
  one (`llamp-index add`) is your judgement call.
- An entry whose `selftest` fails must not be trusted. The lane's own bins are linked into PATH.
"""


def scenario_order(spec: dict) -> list:
    lanes = spec["lanes"]
    order = []
    for name in ("baseline", "create", "extend", "reuse"):
        if name not in lanes:
            continue
        order.append(name)
        if lanes[name] is not None or name == "baseline":
            order.append(f"{name}-follow")
    return order


def followups_of(order: list) -> dict:
    return {s: s[: -len("-follow")] for s in order if s.endswith("-follow")}


def resolve_commit(lane: dict | str | None, repo: Path) -> str | None:
    if lane is None:
        return None
    if isinstance(lane, str):
        return lane
    ref = lane.get("commit", "HEAD")
    return subprocess.run(["git", "-C", str(repo), "rev-parse", ref], capture_output=True,
                          text=True, check=True).stdout.strip()


def strip_entry(text: str, name: str) -> str:
    """Remove the `### name` section: from its heading up to the next heading or marker."""
    lines = text.splitlines(keepends=True)
    start = next((i for i, l in enumerate(lines) if l.strip() == f"### {name}"), None)
    if start is None:
        return text
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].startswith("### ") or lines[i].lstrip().startswith("<!--")), len(lines))
    return "".join(lines[:start] + lines[end:])


def sh(*args, cwd: Path | None = None, check=True) -> subprocess.CompletedProcess:
    proc = subprocess.run(list(args), cwd=str(cwd) if cwd else None, capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise SystemExit(f"command failed ({proc.returncode}): {' '.join(map(str, args))}\n{proc.stderr}")
    return proc


class Battery:
    """One battery directory: four lane copies, four run directories, one spec."""

    def __init__(self, args):
        self.dir = Path(args.dir).resolve()
        self.spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        self.repo = Path(args.repo).resolve() if args.repo else REPO
        self.order = scenario_order(self.spec)
        self.follow = followups_of(self.order)
        self.model = args.model or self.spec.get("model")
        self.cli = Path(args.cli).resolve() if args.cli else CLI_DEFAULT
        self.meter = Path(args.meter).resolve() if args.meter else (
            shutil.which("opencode-sleep-bridge") and Path(shutil.which("opencode-sleep-bridge")))
        private = args.private_index or self.spec.get("private_index")
        self.private_index = Path(private).expanduser() if private else PRIVATE_INDEX_DEFAULT
        self.provider_config = Path(args.provider_config).expanduser() if args.provider_config else None
        self.fixtures = {k: Path(v).expanduser() for k, v in (args.fixtures or {})}

    def lanes(self) -> dict:
        out = {}
        for name, lane in self.spec["lanes"].items():
            commit = resolve_commit(lane, self.repo)
            if commit is None:
                out[name] = None
                continue
            fields = dict(lane) if isinstance(lane, dict) else {}
            fields.update({"commit": commit, "path": self.dir / "lanes" / name,
                           "strip": fields.get("strip")})
            out[name] = fields
        return out

    def run_dir(self, scenario: str) -> Path:
        return self.dir / "runs" / self.follow.get(scenario, scenario)

    def db_path(self, scenario: str) -> Path:
        return self.run_dir(scenario) / "data" / "opencode" / "opencode.db"

    def title(self, scenario: str) -> str:
        follow = scenario in self.follow
        return f"battery-{'follow' if follow else 'primary'}-{self.follow.get(scenario, scenario)}"

    def task(self, scenario: str) -> str:
        return self.spec["tasks"]["followup" if scenario in self.follow else "primary"]

    def index_for(self, scenario: str) -> Path:
        """Which index the needles come from: the treatment's own lane, or the full private index."""
        primary = self.follow.get(scenario, scenario)
        lane = self.lanes().get(primary)
        return (lane["path"] / "llamp.md") if lane else self.private_index

    # ---- building

    def prepare_lane(self, name: str) -> Path | None:
        lane = self.lanes().get(name)
        if lane is None:
            return None
        path = lane["path"]
        if path.exists():
            # Idempotent on purpose: an extend run EDITS this copy, and re-extracting the commit
            # would erase the feature it added before its follow-up ran.
            return path
        path.mkdir(parents=True)
        archive = subprocess.run(["git", "-C", str(self.repo), "archive", lane["commit"]],
                                 capture_output=True, check=True)
        with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
            tar.extractall(path, filter="data")
        if lane["strip"]:
            for f in lane.get("strip_files", ["llamp.md"]):
                p = path / f
                if p.exists():
                    p.write_text(strip_entry(p.read_text(encoding="utf-8"), lane["strip"]), encoding="utf-8")
        # A clone-portable lane names its bins inside itself. An entry whose bin lives outside the
        # lane (an absolute path on some machine) is rewritten to the in-lane path that this commit
        # does not track, which is what makes a `create` treatment real: the index promises a program
        # the clone does not contain.
        for f in ("llamp.md", "SKILL.md"):
            p = path / f
            if not p.exists():
                continue
            body = re.sub(r"^- bin: (/[^\n]+)$", lambda m: f"- bin: bin/{Path(m.group(1)).name}",
                          p.read_text(encoding="utf-8"), flags=re.M)
            p.write_text(body, encoding="utf-8")
        for f in lane.get("drop_files", ()):
            target = path / f
            if target.exists():
                target.unlink()
        return path

    def prepare_run(self, scenario: str) -> Path:
        base = self.run_dir(scenario)
        if base.exists():
            shutil.rmtree(base)
        for part in ("config/opencode", "data", "state", "scratch", "home/.local/bin", "home/.cache",
                     "workspace", "answers"):
            (base / part).mkdir(parents=True, exist_ok=True)
        # HOME itself is isolated, not just OpenCode's roots: `$HOME` inside a run must not show a
        # real ~/.agents or ~/.claude. A shared read-only probe cache is linked in if it exists.
        for shared in (".cache/llamp",):
            real = Path.home() / shared
            if real.exists():
                (base / "home" / shared).parent.mkdir(parents=True, exist_ok=True)
                (base / "home" / shared).symlink_to(real)
        primary = self.follow.get(scenario, scenario)
        lane = self.lanes().get(primary)
        lane_path = self.prepare_lane(primary) if lane else None
        for name in self.spec.get("workspace_files", ()):
            src = self.fixtures.get(name) or (self.dir / "fixtures" / name)
            shutil.copyfile(src, base / "workspace" / name)
        if self.provider_config:
            shutil.copyfile(self.provider_config, base / "config" / "opencode" / "opencode.jsonc")
        agents = self.spec.get("agents_notes", BASE_AGENTS).format(SCRATCH=base / "scratch")
        if lane_path:
            agents += LLAMP_AGENTS.format(LANE=lane_path, SCRATCH=base / "scratch")
            agents_dir = base / "home" / ".agents"
            agents_dir.mkdir(parents=True, exist_ok=True)
            (agents_dir / "llamp").symlink_to(lane_path)
            skills = agents_dir / "skills" / "llamp"
            skills.mkdir(parents=True, exist_ok=True)
            (skills / "SKILL.md").symlink_to(lane_path / "SKILL.md")
            for binfile in sorted((lane_path / "bin").iterdir()):
                (base / "home" / ".local" / "bin" / binfile.name).symlink_to(binfile)
        (base / "config" / "opencode" / "AGENTS.md").write_text(agents, encoding="utf-8")
        return base

    def env_for(self, scenario: str) -> dict:
        base = self.run_dir(scenario)
        return {
            "PATH": f"{base / 'home' / '.local' / 'bin'}:/usr/local/sbin:/usr/local/bin:/usr/sbin:"
                    f"/usr/bin:/sbin:/bin",
            "HOME": str(base / "home"), "USER": os.environ.get("USER", "agent"), "SHELL": "/bin/bash",
            "TERM": "dumb", "LANG": os.environ.get("LANG", "C.UTF-8"), "TMPDIR": str(base / "scratch"),
            "XDG_CONFIG_HOME": str(base / "config"), "XDG_DATA_HOME": str(base / "data"),
            "XDG_STATE_HOME": str(base / "state"), "OPENCODE_TEST_HOME": str(base / "home"),
        }

    # ---- measuring

    def checklist(self) -> None:
        lanes = self.lanes()
        for scenario in self.order:
            primary = self.follow.get(scenario, scenario)
            base = self.run_dir(scenario)
            lane = lanes.get(primary)
            bins = sorted(p.name for p in (base / "home" / ".local" / "bin").iterdir()) if base.exists() else []
            agents = base / "config" / "opencode" / "AGENTS.md"
            print(f"{scenario:16s} lane={'-' if not lane else lane['path'].name + ' @' + lane['commit'][:8]} "
                  f"PATH-bins={bins or ['-']} AGENTS-llamp={'yes' if 'llamp' in agents.read_text() else 'no'} "
                  f"skill-dir={'yes' if (base / 'home' / '.agents' / 'skills').exists() else 'no'}")

    def text_parts(self, path: Path) -> list:
        """Assistant text parts only: a `read`/`shell` result is a `tool` part, so lane file contents
        an agent dumped never end up in the answer file."""
        out = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") not in ("text", "reasoning"):
                continue
            part = obj.get("part") or {}
            if isinstance(part.get("text"), str):
                out.append(part["text"])
        return out

    def extract(self, scenario: str) -> None:
        base, title = self.run_dir(scenario), self.title(scenario)
        parts = self.text_parts(base / f"{title}.jsonl")
        (base / "answers" / f"{title}.md").write_text((parts[-1] if parts else "(no text part)") + "\n",
                                                       encoding="utf-8")
        (base / "answers" / f"{title}.transcript.md").write_text("\n\n---\n\n".join(parts) + "\n",
                                                                  encoding="utf-8")
        print(f"{title}: {len(parts)} assistant text parts, final answer "
              f"{len(parts[-1]) if parts else 0} chars")

    def do_run(self, scenario: str, task: str, timeout: int) -> int:
        base, title = self.run_dir(scenario), self.title(scenario)
        if not base.exists():
            self.prepare_run(scenario)
        (base / "task.txt").write_text(task, encoding="utf-8")
        out, err = base / f"{title}.jsonl", base / f"{title}.err"
        cmd = [OPENCODE, "run", "--standalone", "--archived", "--title", title, "--format", "json"]
        if self.model:
            cmd += ["--model", self.model]
        cmd.append(task)
        print(f"$ {' '.join(cmd[:8])} …  (title={title}, cwd={base / 'workspace'})")
        with open(out, "wb") as fh, open(err, "wb") as eh:
            try:
                code = subprocess.run(cmd, cwd=str(base / "workspace"), env=self.env_for(scenario),
                                      stdout=fh, stderr=eh, timeout=timeout).returncode
            except subprocess.TimeoutExpired:
                code = 124
        (base / f"{title}.exit").write_text(f"{code}\n", encoding="utf-8")
        self.extract(scenario)
        print(f"exit={code}  stdout {out.stat().st_size} B  stderr {err.stat().st_size} B")
        if code != 0:
            print(err.read_text(errors="replace")[-1500:])
        return code

    def measure(self, scenario: str) -> None:
        base, db = self.run_dir(scenario), self.db_path(scenario)
        if not db.exists():
            print(f"no DB at {db}")
            return
        print(f"\n--- cost, needles from {self.index_for(scenario)} ---")
        print(subprocess.run([sys.executable, str(self.cli), "--index", str(self.index_for(scenario)),
                              "cost", "--db", str(db)], capture_output=True, text=True).stdout)
        if self.meter:
            print(f"--- meter ({self.meter.name}) ---")
            print(subprocess.run([str(self.meter), "--tokens", "--db", str(db)],
                                 capture_output=True, text=True).stdout)

    def prep(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        built = None
        files = self.spec.get("workspace_files", ())
        if self.spec.get("synth") is not None and not self.fixtures:
            built = synth(self.dir / "fixtures", self.spec)
        for name in files:
            if name not in self.fixtures and not (self.dir / "fixtures" / name).exists():
                raise SystemExit(f"fixture {name!r} missing: pass --fixture {name}=/path/to/file or use --synth")
        facts = self.spec.get("facts") or (facts_from_synth(built) if built else None)
        if facts:
            (self.dir / "facts.json").write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
        if built:
            (self.dir / "ground-truth.txt").write_text(json.dumps(built, indent=2) + "\n", encoding="utf-8")
        for scenario in dict.fromkeys(self.follow.get(s, s) for s in self.order):
            self.prepare_run(scenario)
        (self.dir / "tasks").mkdir(exist_ok=True)
        for name, text in self.spec["tasks"].items():
            (self.dir / "tasks" / f"{name}.txt").write_text(text, encoding="utf-8")
        self.checklist()
        if facts is None:
            print("\nno facts in the spec and no --synth: grade.py has nothing to check. Add "
                  "\"facts\": {\"primary\": [[label, [needle, …]], …]} to the spec.")


# ---------------------------------------------------------------- CLI

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["prep", "checklist", "run", "measure", "extract", "smoke"])
    ap.add_argument("scenario", nargs="?", default="")
    ap.add_argument("--dir", default=str(Path.cwd() / "token-battery"),
                    help="battery directory: lane copies, run directories, fixtures, facts.json")
    ap.add_argument("--spec", default=str(HERE / "specs" / "synth.json"), help="the battery spec JSON")
    ap.add_argument("--repo", default=None, help="lane git repo (default: the lane this bench lives in)")
    ap.add_argument("--cli", default=None, help="llamp-index to measure with")
    ap.add_argument("--meter", default=None, help="token meter binary (default: opencode-sleep-bridge on PATH)")
    ap.add_argument("--private-index", default=None,
                    help="index whose needles are used to check a no-lane run for contamination")
    ap.add_argument("--model", default=None, help="model id to pin, e.g. provider/model#variant")
    ap.add_argument("--provider-config", default=None,
                    help="an opencode.jsonc copied into each run's isolated config dir")
    ap.add_argument("--fixture", action="append", default=[], metavar="NAME=PATH",
                    help="supply a fixture file instead of synthesizing one (repeat per file)")
    ap.add_argument("--timeout", type=int, default=1500, help="per-session wall timeout, seconds")
    args = ap.parse_args()
    args.fixtures = {}
    for item in args.fixture:
        name, _, path = item.partition("=")
        args.fixtures[name] = path
    b = Battery(args)
    if args.command == "prep":
        b.prep()
        return 0
    if args.command == "checklist":
        b.checklist()
        return 0
    if args.command == "smoke":
        return b.do_run("baseline", "Probe this machine, reporting the output of each step. 1) echo "
                                    "HOME=$HOME; ls -a $HOME; which llamp-index || echo 'nothing on "
                                    "PATH'. 2) Create the file $HOME/probe.txt containing exactly the "
                                    "word alpha. 3) Change that file so it contains exactly the word "
                                    "beta. 4) cat $HOME/probe.txt. Then reply SMOKE OK if step 4 "
                                    "printed beta, or SMOKE BLOCKED if any write or edit was refused.",
                        args.timeout)
    if not args.scenario:
        raise SystemExit("run/measure/extract need a scenario: " + " ".join(b.order))
    if args.command == "measure":
        b.measure(args.scenario)
        return 0
    if args.command == "extract":
        b.extract(args.scenario)
        return 0
    return b.do_run(args.scenario, b.task(args.scenario), args.timeout)


if __name__ == "__main__":
    sys.exit(main())
