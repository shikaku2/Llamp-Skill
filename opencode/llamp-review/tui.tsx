// llamp: sidebar counters + the human surface for the promotion queue and the index.
// Local OpenCode V2 TUI plugin (tui.tsx at the dir root is the local-plugin
// convention; registered from ~/.config/opencode/cli.json -> "plugins", NOT opencode.jsonc).
//
// Why this exists: a script you wrote in session A is invisible to session B unless something
// swept the scratch dirs in between, and the 7-day tmpfiles clock started when you wrote it, not
// when you indexed it. So the sweep runs on session idle (zero model calls) and this dialog is
// where a human decides. Nothing here edits llamp.md: every click calls the same gated CLI
// `llamp-index pending approve|deny N` you would type yourself.
//
//   * Sidebar: `LLAMP 27 skills · 6 llamps (1 measured) · 3 pending (1 declined)`. Left-button
//     UP opens the review. Braille swirl = a sweep or a probe run in flight.
//   * Review has THREE sections, in the order the work happens:
//       PENDING  first -- left-click approve, right-click deny (a permanent tombstone).
//       LLAMPS   next -- the INSTALLED entries: probe state + tier + bin, left-click re-probes
//       that entry, RIGHT-click RETIRES it (`llamp-index retire --name`, index-only + tombstone):
//       the entry leaves the index, its bin file is left in place, and its resolved bin path is
//       declined so the sweep will not silently re-register it. Sorted attention-first: BROKEN/STALE,
//       then NO PROBE/NO SAMPLE, then OK. Right-click is the same "permanent, human-only" gesture the
//       pending rows use, and only a human typing `add` can bring an entry back.
//       DECLINED last -- INSTALLED ones FIRST, then plain denials: a declined path that is
//       now a registered bin is the tombstone and the index disagreeing, and that is exactly
//       what deserves the top of the list. Both kinds are clickable: a click PROBEs the entry
//       that owns the path when there is one, otherwise it reports whether the file is still
//       on disk and names the deliberate `llamp-index add` that would re-register it. A click
//       never un-denies: only a human typing `add` can undo a decline.
//     The popup opens even with an EMPTY queue: reading the installed index and the denial
//     history, and probing from there, is the point of that state.
//   * Probes are run by `llamp-index selftest --json`: deterministic subprocess fixtures,
//     ZERO model calls, measured 1.4 s for the whole index today (the CLI's probe IS its
//     37-test unit suite), so the sidebar can honestly say "8 llamps, 3 measured"
//     and to re-run after any approve: the numbers you are looking at belong to the index
//     you are looking at.
//     you are looking at belong to the index you are looking at.
//   * An UPDATE-verdict row REFUSES approval and prints the `update --name ... --bin ...`
//     command to run instead: extend a bin, do not fork it.
//   * Commands: /llamp (review) · /llamp-refresh (sweep now) · /llamp-probe (probe all now) ·
//     /llamp-approve N · /llamp-deny N · /llamp-retire NAME (remove a registered entry: index-only
//     + tombstone, the bin file itself is never touched).
//   * Everything resolves through $HOME, so one file works on a peer's machine after
//     `llamp-index install`.
import fs from "node:fs"
import os from "node:os"
import { execFile } from "node:child_process"
import { promisify } from "node:util"
import { Plugin } from "@opencode/plugin/tui"

const HOME = os.homedir()
const LAMP = `${HOME}/.agents/llamp`
const BIN = `${LAMP}/bin/llamp-index`
const INDEX = `${LAMP}/llamp.md`
const PENDING = `${LAMP}/pending.json`
const IDLE_MS = 3 * 60_000 // sweep only while the session is idle: a script you are
// still writing is not a promotion candidate, and mid-turn work is rude even at 0.2 s.
const SWEEP_MS = 6 * 60_000
const PROBE_MS = 20_000 // verdicts are cheap but not free: cached while the index is unchanged
const SPIN = ["⠉", "⠙", "⠸", "⢰", "⣀", "⣄", "⠆", "⠃"] // braille: two dots rotating, 8 stops

// Display vocabulary + colour. The CLI's machine states (OK / NO PROBE / ...) stay in the JSON
// for machines; the human surface re-labels them and lets COLOUR say "act on this" vs "fine as it
// is". Green = verified, amber = a normal unverified state (nothing wrong), red = a real problem.
const COL = { green: "#4fa065", amber: "#c9a13a", red: "#c85a4a" } // chosen to read on the panel's black
// UNPROBED is exactly what it sounds like: the entry declared no probe. That is NORMAL for a
// attested script, so it is amber (unverified), never red. NO SAMPLE is amber too, but a
// different word: a probe EXISTS and this machine could not run it (no sample, no privilege).
const VERDICT: Record<string, [string, string]> = {
  "OK": ["PROBE OK", COL.green],
  "NO PROBE": ["UNPROBED", COL.amber],
  "STALE": ["STALE", COL.red],
  "BROKEN": ["BROKEN", COL.red],
  "NO SAMPLE": ["NO SAMPLE", COL.amber],
}
// tier colour, a claim ladder read straight off the word. `measured` / `closed-form` are claims
// that a probe backs today -> green. `attested` ("used once, by me", the honest default) is NOT a
// shortfall, so it sits in the calm MUTED tone, never red. `unreviewed` (an entry `approve` just
// registered from a docstring guess, before anyone refined the `when` or added a probe) is the
// FAINTEST rung: the only one that faintly means "still a hint, refine me."
const tierColor = (t: string, theme: any): string =>
  t === "measured" || t === "closed-form" ? COL.green
  : t === "attested" ? theme.text.muted
  : t === "unreviewed" ? theme.text.faint
  : theme.text.base

const run = promisify(execFile)
// `selftest --json` EXITS 1 whenever an entry needs attention - that IS its purpose - and a
// promise-wrapped execFile REJECTS on any non-zero code, so `out` comes back null and the
// sidebar renders an EMPTY index. Its stdout is still the FULL verdict list, so swallow the
// exit code and read the output: otherwise one BROKEN external bin makes the popup say "0
// llamps", the reverse of attention-first. Measured: a lane whose external bins live under
// a home that is not this one shows zero rows unless the code is ignored.
const cli = async (args: string[]): Promise<string> => {
  try {
    const out = await run(BIN, args)
    return out.stdout
  } catch (err) {
    const anyErr = err as { stdout?: string } | undefined
    return typeof anyErr?.stdout === "string" ? anyErr.stdout : ""
  }
}

const statOf = (p: string): string => {
  try {
    const s = fs.statSync(p)
    return `${s.size}:${s.mtimeMs}`
  } catch {
    return ""
  }
}
const exists = (p: string): boolean => statOf(p) !== ""

// Skills the harness can see: ~/.agents/skills plus ~/.claude/skills, deduped by name.
const countSkills = (): number => {
  const seen = new Set<string>()
  for (const d of [`${HOME}/.agents/skills`, `${HOME}/.claude/skills`]) {
    try {
      for (const e of fs.readdirSync(d)) if (fs.statSync(`${d}/${e}`).isDirectory()) seen.add(e)
    } catch {}
  }
  return seen.size
}
// Fallback entry count if the CLI is missing: the `### name` headings in the index.
const countEntries = (): number => {
  try {
    return (fs.readFileSync(INDEX, "utf8").match(/^### /gm) ?? []).length
  } catch {
    return 0
  }
}

type Row = {
  i: number
  path: string
  verdict: string
  doc: string
  overlap: string
  size: number
  mtime: string
}
const readQueue = (): { rows: Row[]; decl: number; gen: string; fold: number;
  declined: { path: string; when: string }[] } => {
  try {
    const q = JSON.parse(fs.readFileSync(PENDING, "utf8"))
    return {
      rows: (q.candidates ?? []).map((c: any) => ({
        i: c.i,
        path: c.path,
        verdict: c.verdict,
        doc: c.doc ?? "",
        overlap: c.overlap ?? "",
        size: c.size ?? 0,
        mtime: c.mtime ?? "",
      })),
      decl: (q.declined ?? []).length,
      gen: q.generated ?? "",
      // what the sweep refused to count twice: symlinks, byte-identical copies of the same
      // script, copies of a registered bin / selftest / the lane's own source, and WHOLE
      // checkout trees of vendored source (a repo dropped in scratch is noise, not work).
      fold: ((q.folded?.duplicates?.length ?? 0) + (q.folded?.already_indexed?.length ?? 0)
             + (q.folded?.pointers?.length ?? 0) + (q.folded?.checkouts?.length ?? 0)) || 0,
      declined: (q.declined ?? []).map((d: any) => ({ path: d.path, when: d.when ?? "" })),
    }
  } catch {
    return { rows: [], decl: 0, gen: "", fold: 0, declined: [] }
  }
}

// `llamp-index selftest --json` IS the index plus its measurement, in one call:
// {name,tier,bin,state,detail} per entry, state = OK | NO SAMPLE | NO PROBE | STALE | BROKEN.
const EMPTY_PROBES = { stamp: "", t: 0, rows: [] as any[] }
let probes = { ...EMPTY_PROBES }

const probeAll = async (force: boolean) => {
  const stamp = statOf(INDEX)
  if (stamp === "" || !exists(BIN)) return probes
  if (!force && probes.stamp === stamp && Date.now() - probes.t < PROBE_MS) return probes
  const out = await cli(["--index", INDEX, "selftest", "--json"])
  if (!out.trim()) return probes // keep the last verdicts rather than showing an empty index
  try {
    probes = { stamp, t: Date.now(), rows: JSON.parse(out) }
  } catch {}
  return probes
}
// One entry, fresh: the per-row click, and the only way a tier legitimately rises.
const probeOne = async (name: string) => {
  const out = await cli(["--index", INDEX, "selftest", name, "--json"])
  if (!out.trim()) return null
  try {
    const r = JSON.parse(out)[0]
    if (r) {
      probes = { ...probes, t: Date.now(), rows: probes.rows.map((e: any) => (e.name === r.name ? r : e)) }
    }
    return r
  } catch {
    return null
  }
}

// Section rank inside the index: an entry that needs attention is the work, so it sits
// above the ones that merely await a probe, which sit above the settled ones -- the same
// pending-first rule the sections themselves use.
// NO SAMPLE (the probe could not measure here: no sample, no privilege) ranks with NO PROBE:
// both mean "unverified", neither is a verdict that the bin is broken.
const rankOf = (s: string): number => (s === "OK" ? 2 : s === "NO PROBE" || s === "NO SAMPLE" ? 1 : 0)
const cmpName = (a: any, b: any): number => String(a.name).localeCompare(String(b.name))
// Which entry, if any, OWNS a path? The declined list needs this: a script can be declined and
// LATER registered by hand, and then the tombstone and the index disagree - which is exactly what
// belongs at the TOP of that list. Comparison is after realpath, and `bin`/`selftest` values are
// expanded the way the CLI expands them, so `~`, absolute and index-relative forms all match.
const indexEntries = (): { name: string; bin: string; selftest: string }[] => {
  try {
    const body = fs.readFileSync(INDEX, "utf8")
    const out: { name: string; bin: string; selftest: string }[] = []
    for (const sec of body.split("\n### ").slice(1)) {
      const grab = (k: string): string => {
        const m = sec.match(new RegExp("^- " + k + ":[ \t]*(.*)$", "m"))
        return (m ? m[1].trim() : "").replace(/^"|"$/g, "")
      }
      const name = (sec.match(/^(\S+)/) ?? ["", ""])[1]
      if (name) out.push({ name, bin: grab("bin"), selftest: grab("selftest") })
    }
    return out
  } catch {
    return []
  }
}
const expandPath = (v: string): string => {
  if (!v) return ""
  const home = v.startsWith("~") ? v.replace(/^~(?=\/|$)/, HOME) : v
  return home.startsWith("/") ? home : `${LAMP}/${home}`   // index-relative: the lane owns it
}
const entryForPath = (target: string): string => {
  const real = (q: string): string => {
    try {
      return fs.realpathSync(q)
    } catch {
      return ""
    }
  }
  const want = real(target)
  if (!want) return ""
  for (const e of indexEntries()) {
    for (const v of [e.bin, e.selftest]) {
      if (!v) continue
      if (real(expandPath(v)) === want) return e.name
    }
  }
  return ""
}
// The interesting half of a long bin path is the end: …/apps/<project>/scripts/
// scripts/train_cost_model.py should read `…scripts/train_cost_model.py`, not its first 34 characters.
const clipTail = (s: string, n: number): string =>
  (s.length > n ? `…${s.slice(-(n - 1))}` : s).replace(HOME, "~")

export default Plugin.define({
  id: "llamp-review",
  setup(context) {
    const [state, updateState] = context.storage.memory("llamp", {
      initial: { skills: 0, entries: 0, measured: 0, pend: 0, decl: 0, spin: "" },
    })

    let sweeping = false
    let probing = false
    let busyTurn = false // a turn is in flight: the sweep stays away
    let spinTimer: ReturnType<typeof setInterval> | null = null
    let lastActivity = Date.now()
    let lastSweep = 0
    let reopenLeft = 0
    let explicitClose = false
    let reopening = false
    let open = false // IS the review dialog CURRENTLY showing? redraw() must not pop it open
    let dialogShownAt = 0
    let redrawing = false // a programmatic re-show after an action, not a user close
    let lastNote = ""    // the last action's result, shown INLINE so a covered toast cannot hide it

    let busy = 0 // ANY llamp work in flight (sweep or probe): one timer, shared, ref-counted
    const startSpin = () => {
      busy++
      if (!spinTimer) {
        spinTimer = setInterval(() => {
          // frames derive from the clock, so a dropped render never freezes a glyph
          const f = SPIN[((Date.now() / 200) | 0) % SPIN.length]
          updateState((d) => {
            if (d.spin !== f) d.spin = f
          })
        }, 200)
      }
    }
    const stopSpin = () => {
      busy = Math.max(0, busy - 1)
      if (busy > 0 || !spinTimer) return
      clearInterval(spinTimer)
      spinTimer = null
      updateState((d) => {
        d.spin = ""
      })
    }

    const refreshUI = () => {
      const q = readQueue()
      updateState((d) => {
        d.skills = countSkills()
        d.entries = probes.rows.length || countEntries()
        d.measured = probes.rows.filter((e: any) => e.state === "OK").length
        d.pend = q.rows.length
        d.decl = q.decl
      })
    }

    const sweep = async () => {
      if (sweeping || !exists(BIN)) return
      sweeping = true
      startSpin()
      lastSweep = Date.now()
      const out = await run(BIN, ["--index", INDEX, "pending", "refresh"]).catch(() => null)
      sweeping = false
      if (!out) {
        stopSpin()
        context.ui.toast.show({ title: "llamp", message: "pending refresh failed (queue left as it was)", variant: "error" })
        return
      }
      refreshUI()
      const n = readQueue().rows.length
      if (n > 0) {
        lastNote = `${n} candidate(s) out of scratch — the 7-day clock is running`
        context.ui.toast.show({
          title: "llamp",
          message: `${n} candidate(s) out of scratch — /llamp to review; the 7-day clock is running`,
          variant: "warning",
        })
      } else {
        lastNote = "swept scratch: nothing new to promote"
      }
      redraw()
      stopSpin()
    }

    const probeNow = async () => {
      if (probing || !exists(BIN)) return
      probing = true
      startSpin()
      await probeAll(true)
      probing = false
      refreshUI()
      lastNote = `re-measured every probe (${probes.rows.length} entries)`
      redraw()
      stopSpin()
    }

    const cliPending = (op: string, n?: number | string) => {
      const args = ["--index", INDEX, "pending", op]
      if (n !== undefined) args.push(String(n))
      return run(BIN, args).catch(() => null)
    }

    const act = async (op: "approve" | "deny", n: number) => {
      if (!exists(BIN)) return
      const before = readQueue()
      const row = before.rows.find((r) => r.i === n)
      if (!row) {
        context.ui.toast.show({
          title: "llamp",
          message: `no pending row ${n} (rows: ${before.rows.map((r) => r.i).join(" ") || "none"} — refresh renumbers)`,
          variant: "warning",
        })
        return
      }
      const out = await cliPending(op, n)
      if (!out) {
        context.ui.toast.show({ title: "llamp", message: `llamp-index pending ${op} ${n} failed`, variant: "error" })
        return
      }
      const line = (out.stdout || "").trim().split("\n")[0] || "(no output)"
      lastNote = line
      if (op === "deny") {
        context.ui.toast.show({ title: "llamp", message: line.slice(0, 130), variant: "warning" })
      } else if (line.startsWith("REFUSE")) {
        // the extend-don't-fork rule, at the click site: an UPDATE-verdict row names
        // the bin to extend, so the human can type the real command.
        context.ui.toast.show({ title: "llamp", message: line.slice(0, 190), variant: "warning" })
      } else {
        context.ui.toast.show({ title: "llamp", message: line.slice(0, 130), variant: "success" })
      }
      redraw()
    }

    // A click in the DECLINED section. It can never un-deny - declines are tombstones by policy
    // - so the most it does is (a) run the probe of the entry that owns the path, when one exists,
    // which is how a tier legitimately rises, or (b) report whether the file is still on disk and
    // name the deliberate `llamp-index add` that would re-register it.
    const declineNote = (path: string) => {
      const name = entryForPath(path)
      if (name) {
        lastNote = `${clipTail(path, 54)} is declined AND registered as ${name} — probing that entry`
        context.ui.toast.show({ title: "llamp",
          message: `${clipTail(path, 54)} is declined AND registered as ${name} - probing that entry`,
          variant: "warning" })
        void reprobe(name)
        return
      }
      const st = statOf(path)
      const stem = path.replace(/^.*\//, "").replace(/\.(py|sh)$/, "").toLowerCase()
      if (!st) {
        lastNote = `${clipTail(path, 54)}: gone from disk — the tombstone is all that remembers it`
        context.ui.toast.show({ title: "llamp",
          message: `${clipTail(path, 54)}: gone from disk - the tombstone is all that remembers it`,
          variant: "warning" })
        redraw()
        return
      }
      lastNote = `${clipTail(path, 54)} stays declined forever — re-register deliberately with llamp-index add`
      context.ui.toast.show({ title: "llamp",
        message: `${clipTail(path, 54)} (${st.split(":")[0]} B, still on disk) stays declined forever - `
               + `re-register deliberately: llamp-index add --name ${stem} --what "..." `
               + `--when "..." --bin ${path}`,
        variant: "warning" })
      redraw()
    }

    const reprobe = async (name: string) => {
      const r = await probeOne(name)
      if (!r) {
        context.ui.toast.show({ title: "llamp", message: `selftest ${name} failed`, variant: "error" })
        return
      }
      refreshUI()
      lastNote = `${name}: ${r.state} — tier ${r.tier}`
      context.ui.toast.show({
        title: "llamp",
        message: `${name}: ${r.state} — tier ${r.tier}${r.state === "OK" ? ` · ${r.detail}` : ` · ${r.detail}`.slice(0, 120)}`,
        variant: r.state === "OK" ? "success" : "warning",
      })
      redraw()
    }

    // The index-changing counterpart of approve/deny: retire a REGISTERED entry. Index-only +
    // tombstone, by policy - the entry leaves llamp.md, the bin FILE stays where its canonical
    // home put it (retired tools go to ~/archive; never delete someone's program from the index),
    // and the resolved bin path becomes a decline so the sweep cannot silently re-register it.
    // Re-add is a human act: `llamp-index add`, or the deliberate re-register the popup names.
    const retire = async (name: string) => {
      if (!exists(BIN)) return
      const out = await cli(["--index", INDEX, "retire", "--name", name])
      const line = (out || "").trim().split("\n")[0] || `llamp-index retire --name ${name} failed`
      const done = line.startsWith("RETIRED") || line.startsWith("REMOVED")
      lastNote = line
      context.ui.toast.show({ title: "llamp", message: line.slice(0, 190),
        variant: done ? "success" : "error" })
      redraw()
    }

    const review = async () => {
      if (!exists(BIN)) {
        context.ui.toast.show({
          title: "llamp",
          message: `no llamp-index at ${BIN} — clone the repo, then run llamp-index install`,
          variant: "error",
        })
        return
      }
      const q = readQueue()
      // Sync the sidebar counters from the SAME fresh read that feeds the dialog: the queue can
      // change on disk between refreshes (another session's sweep, a manual `llamp-index pending`
      // in a terminal). Opening the review IS the moment the human checks the truth, so the
      // sidebar must agree with what the dialog shows — measured bug: a stale "9 pending" sidebar
      // over a queue that review() read as empty.
      refreshUI() // sidebar-sync: the dialog's fresh queue read re-counts the sidebar too
      startSpin()
      await probeAll(false)
      stopSpin()
      refreshUI() // sidebar-sync: again after probeAll, so measured reflects the fresh verdicts
      // No early return: with an empty queue this IS the useful view - the installed entries,
      // the denial history, and the place from which probing is triggered. The only state worth
      // a toast is a lane with nothing anywhere, and even that shows the dialog.
      const nothing = q.rows.length === 0 && probes.rows.length === 0 && q.declined.length === 0
      // A decline is not always settled: the path may have become a registered bin SINCE the
      // click that declined it. Split them, and list the contradiction FIRST - same rule the
      // rest of the dialog uses, work before archive - then the plain denials, oldest first.
      const declines = q.declined.map((d) => ({ path: d.path, when: d.when,
                                                entry: entryForPath(d.path),
                                                here: statOf(d.path) !== "" }))
      const dInstalled = declines.filter((d) => d.entry)
                                 .sort((a, b) => cmpName({ name: a.entry } as any, { name: b.entry } as any))
      const dPlain = declines.filter((d) => !d.entry)
                             .sort((a, b) => String(a.when).localeCompare(String(b.when)))
      if (!reopening) reopenLeft = 1
      explicitClose = false
      reopening = false
      open = true // from here on the dialog IS up, so redraw() may refresh it
      const es = probes.rows.slice().sort((a: any, b: any) => rankOf(a.state) - rankOf(b.state) || cmpName(a, b))
      const measured = es.filter((e: any) => e.state === "OK").length
      const head = `llamp  ${es.length} entries (${measured} measured) · ${q.rows.length} pending · `
                 + `${q.decl} declined`
      context.ui.dialog.show(
        () => {
          // Esc closes only while this dialog's component is alive: the layer
          // registers inside the render and is disposed with it.
          context.keymap.layer(() => ({
            mode: "global",
            commands: [
              {
                id: "llamp.close",
                run: () => {
                  explicitClose = true
                  context.ui.dialog.clear()
                },
                bind: "escape",
              },
            ],
          }))
          return (
            <box width="100%" height="100%" paddingLeft={1} paddingRight={1} backgroundColor="#000000">
              <text fg={context.theme.text.base} flexShrink={0}>{head}</text>
              <text fg={context.theme.text.muted} flexShrink={0}>
                {nothing
                  ? `  nothing pending, nothing indexed, nothing declined: llamp-index seed, then /llamp-refresh`
                  : `  pending: left-click approve · right-click deny  |  `
                  + `entry: left-click re-probe · right-click retire  |  `
                  + `declined: left-click probe-or-report  |  queue generated ${q.gen || "never"}`}
              </text>
              {/* the dialog's opaque panel sits over the app area, so a toast fired while it is
                  open is covered. The last action's result is echoed here instead: it is IN the
                  dialog, so the click is never invisible. */}
              {lastNote ? (
                <text fg={context.theme.text.base} flexShrink={0}>{`  → ${lastNote.slice(0, 150)}`}</text>
              ) : null}

              {/* the lists scroll; the header and the buttons below do not, so a long index
                   never pushes the buttons off-screen (measured: 9 pending + 9 llamps + 1
                   decline overflowed the dialog and the footer buttons vanished). */}
              <scrollbox style={{ flexGrow: 1, flexBasis: 0, minHeight: 0 }}>
              {/* ---- pending first: this is the work ---- */}
              {q.rows.length > 0 ? (
                <text fg={context.theme.text.base} selectable={false}>
                  {`— pending (${q.rows.length})${q.fold ? ` · ${q.fold} copy/pointer fold(s) not worth a click` : ""} —`}
                </text>
              ) : (
                <text fg={context.theme.text.muted} selectable={false}>
                  {`— pending (0) — queue empty (the sweep runs on idle): the index and the `
                   + `declines below are still the view`}
                </text>
              )}
              {q.rows.map((r) => (
                <box
                  key={"p" + r.i}
                  height={r.overlap ? 3 : 2}
                  paddingLeft={1}
                  backgroundColor="#000000"
                  onMouseDown={(event: any) => {
                    if (event.button === 0) {
                      lastActivity = Date.now()
                      void act("approve", r.i)
                    } else if (event.button === 2) {
                      lastActivity = Date.now()
                      void act("deny", r.i)
                    }
                  }}
                  onMouseUp={(event: any) => {
                    // Match OpenCode's own inner dialog box (ui/dialog.tsx): without
                    // stopping the up-event's bubble, approve()'s write reconciles the
                    // rows between down and up, the up-event resolves to the full-screen
                    // backdrop, and its handler closes the popup under the click.
                    event.stopPropagation?.()
                  }}
                >
                  <text fg={context.theme.text.base}>
                    {`#${r.i} ${r.verdict}  ${r.path}  (${r.size} B, ${r.mtime})`}
                  </text>
                  <text fg={context.theme.text.muted}>
                    {`   ${(r.doc || "(no docstring/leading comment)").slice(0, 78)}`}
                  </text>
                  {r.overlap ? (
                    <text fg={context.theme.text.faint}>
                      {`   extend, do not fork: llamp-index update --name ${r.overlap} --bin ${r.path}`}
                    </text>
                  ) : null}
                </box>
              ))}

              {/* ---- then the index itself, attention-first ---- */}
              <text fg={context.theme.text.base} selectable={false}>
                {`— llamps (${es.length}, ${measured} measured) —`}
              </text>
              {/* A compact legend so an UNPROBED row teaches its own fix (the SKILL is the long
                  form; this line is the at-a-glance one, shown only when something is unprobed). */}
              {es.some((e: any) => e.state === "NO PROBE" || e.tier === "unreviewed" || e.tier === "attested") ? (
                <text fg={context.theme.text.faint} selectable={false}>
                  {"  UNPROBED: add a probe (0 ok/1 stale/2 no-sample) then --tier measured, or retire if machine-specific"}
                </text>
              ) : null}
              {es.map((e: any) => (
                <box
                  key={"e" + e.name}
                  height={1}
                  flexDirection={"row"}
                  paddingLeft={1}
                  backgroundColor="#000000"
                  onMouseDown={(event: any) => {
                    if (event.button === 0) {
                      lastActivity = Date.now()
                      void reprobe(String(e.name))
                    } else if (event.button === 2) {
                      // right-click retires: the same permanent, human-only gesture the pending
                      // rows use for deny. Index-only; a human `add` is the only way back.
                      lastActivity = Date.now()
                      void retire(String(e.name))
                    }
                  }}
                  onMouseUp={(event: any) => {
                    event.stopPropagation?.()
                  }}
                >
                  <text fg={context.theme.text.base}>{`  ${e.name.padEnd(20)}`}</text>
                  <text fg={VERDICT[e.state]?.[1] ?? context.theme.text.muted}>{(VERDICT[e.state]?.[0] ?? e.state).padEnd(9)}</text>
                  <text fg={tierColor(e.tier, context.theme)}>{String(e.tier).padEnd(11)}</text>
                  <text fg={context.theme.text.faint}>{clipTail(String(e.bin), 36)}</text>
                </box>
              ))}

              {/* ---- declines, INSTALLED first: a tombstone that points at a registered bin
                   is two parts of the lane disagreeing, so it outranks the settled history.
                   Clickable - probe-or-report - but a click can never un-deny. ---- */}
              {declines.length > 0 ? (
                <text fg={context.theme.text.base} selectable={false}>
                  {`— declined (${declines.length}: ${dInstalled.length} installed since, then `
                   + `${dPlain.length} denied) —`}
                </text>
              ) : null}
              {dInstalled.map((d) => (
                <box
                  key={"di" + d.path}
                  height={1}
                  paddingLeft={1}
                  backgroundColor="#000000"
                  onMouseDown={(event: any) => {
                    if (event.button === 0) {
                      lastActivity = Date.now()
                      void declineNote(d.path)
                    }
                  }}
                  onMouseUp={(event: any) => {
                    event.stopPropagation?.()
                  }}
                >
                  <text fg={context.theme.text.base}>
                    {`  ⚑ ${clipTail(d.path, 52)}  denied ${d.when} · REGISTERED as ${d.entry}`}
                  </text>
                </box>
              ))}
              {dPlain.map((d) => (
                <box
                  key={"dp" + d.path}
                  height={1}
                  paddingLeft={1}
                  backgroundColor="#000000"
                  onMouseDown={(event: any) => {
                    if (event.button === 0) {
                      lastActivity = Date.now()
                      void declineNote(d.path)
                    }
                  }}
                  onMouseUp={(event: any) => {
                    event.stopPropagation?.()
                  }}
                >
                  <text fg={context.theme.text.faint}>
                    {`    ${clipTail(d.path, 52)}  denied ${d.when}${d.here ? "" : "  (gone from disk)"}`}
                  </text>
                </box>
              ))}

              </scrollbox>
              <box
                paddingLeft={1}
                flexShrink={0}
                onMouseDown={(event: any) => {
                  if (event.button === 0) {
                    explicitClose = true // a deliberate close must never re-open
                    context.ui.dialog.clear()
                  }
                }}
              >
                <text fg={context.theme.text.base} selectable={false}>
                  {"[ ✕ close ]"}
                </text>
              </box>
              <box
                paddingLeft={1}
                flexShrink={0}
                onMouseDown={(event: any) => {
                  if (event.button === 0) {
                    lastActivity = Date.now()
                    void sweep()
                  }
                }}
              >
                <text fg={context.theme.text.base} selectable={false}>
                  {"[ sweep now ]"}
                </text>
              </box>
              <box
                paddingLeft={1}
                flexShrink={0}
                onMouseDown={(event: any) => {
                  if (event.button === 0) {
                    lastActivity = Date.now()
                    void probeNow()
                  }
                }}
              >
                <text fg={context.theme.text.base} selectable={false}>
                  {"[ probe all ]"}
                </text>
              </box>
            </box>
          )
        },
        () => {
          // a re-show after an action is not a user close: swallow the on-close so the reopen
          // guard does not fire a SECOND, spurious review() on top of the one redraw just did.
          if (redrawing) { redrawing = false; return } // a re-show, not a close: the dialog stays open
          open = false // a real dismissal: nothing is on screen until review()/the reopen guard runs
          // The 1-second guard cpu-arc needed, for the same two reasons: the OPENING
          // click's mouse-up lands on the brand-new backdrop (mitigated by opening on
          // mouse-UP, not down), and a row click's write reconciles the rows mid-click,
          // so the up-event resolves to the backdrop. A close within a second that was
          // not an explicit ✕/Esc re-opens once: free, the queue and index are on disk.
          const anchor = Math.max(lastActivity, dialogShownAt)
          if (!explicitClose && reopenLeft > 0 && Date.now() - anchor < 1000) {
            reopenLeft--
            reopening = true
            void review()
          }
        },
      )
      context.ui.dialog.set({ size: "large", centered: true })
      dialogShownAt = Date.now()
    }

    // A visible change IS the feedback. The dialog's content is a static closure (read at show
    // time), so after an action edits llamp.md / pending.json the on-screen list would otherwise
    // keep showing the old rows and the click would look like it did nothing — and its toast is
    // covered by the panel anyway. Re-showing re-reads the queue, re-measures the index, and
    // updates the header counts, so the row that was approved/denied/retired simply moves or goes.
    const redraw = () => {
      // Only re-show an ALREADY-open dialog: a user action (approve/deny/retire/re-probe) just
      // changed disk while the review panel was on screen. A background pass - the setup probe
      // (probeNow at launch) or the idle sweep - MUST NOT pop the panel open. That was the bug:
      // both end with redraw(), so review() opened the dialog on its own, seconds after launch and
      // again after each idle sweep. The sidebar counters are refreshed independently by refreshUI(),
      // which every background pass already calls, so a closed panel simply updates the counters.
      if (!open) return
      redrawing = true
      void review()
    }

    context.keymap.layer(() => ({
      mode: "global",
      commands: [
        {
          id: "llamp.review",
          title: "Review the llamp queue and index",
          group: "llamp",
          slash: { name: "llamp" },
          palette: true,
          run: () => void review(),
        },
        {
          id: "llamp.refresh",
          title: "Sweep the scratch dirs now (zero model calls)",
          group: "llamp",
          slash: { name: "llamp-refresh" },
          run: () => void sweep(),
        },
        {
          id: "llamp.probe",
          title: "Run every llamp probe now (tier is a claim until a probe passes)",
          group: "llamp",
          slash: { name: "llamp-probe" },
          run: () => void probeNow(),
        },
        {
          id: "llamp.approve",
          title: "Register pending row N as an llamp (tier unreviewed)",
          group: "llamp",
          slash: { name: "llamp-approve", arguments: true },
          run: (input: any) => void act("approve", Number(input)),
        },
        {
          id: "llamp.deny",
          title: "Decline pending row N forever (tombstone)",
          group: "llamp",
          slash: { name: "llamp-deny", arguments: true },
          run: (input: any) => void act("deny", Number(input)),
        },
        {
          id: "llamp.retire",
          title: "Remove a REGISTERED entry from the index (its bin stays, its path is declined)",
          group: "llamp",
          slash: { name: "llamp-retire", arguments: true },
          run: (input: any) => void retire(String(input ?? "").trim()),
        },
      ],
    }))

    // Any turn in flight is activity, and it also has to be INVISIBLE to the sweep: a script
    // written minutes earlier in the SAME turn is a draft, not a candidate (measured: the
    // bash draft of ksmprofit.sh, which became the registered ksm-profit llamp moments
    // later, surfaced as a promotion suggestion because the sweep ran mid-task).
    const turnOn = context.data.on("session.execution.started", () => {
      busyTurn = true
      lastActivity = Date.now()
    })
    const turnEnd = context.data.on("session.execution.succeeded", () => {
      busyTurn = false
      lastActivity = Date.now()
    })
    const turnFail = context.data.on("session.execution.failed", () => {
      busyTurn = false
      lastActivity = Date.now()
    })
    const turnStop = context.data.on("session.execution.interrupted", () => {
      busyTurn = false
      lastActivity = Date.now()
    })

    const timer = setInterval(() => {
      if (busyTurn) return // never sweep mid-turn
      if (Date.now() - lastActivity > IDLE_MS && Date.now() - lastSweep > SWEEP_MS) void sweep()
    }, 20_000)

    refreshUI()
    // NO sweep at launch: a session that opens finds yesterday's scripts queued by the FIRST
    // idle tick (3 min), not by a sweep that races whatever task is running now. A probe pass
    // at setup is safe - it runs the INDEX's own probes, never a scratch draft - and it is
    // what puts "N measured" in the sidebar without being asked.
    void probeNow()

    context.ui.slot({
      append: "sidebar.content",
      render: () => {
        const s = typeof state === "function" ? (state as any)() : state
        const label = `LLAMP ${s.skills} skills · ${s.entries} llamps (${s.measured} measured) · ${s.pend} pending${s.decl ? ` (${s.decl} declined)` : ""}`
        const head = s.spin ? `${s.spin} working  ` : ""
        return (
          <box
            paddingLeft={1}
            paddingRight={1}
            // OPEN ON MOUSE-UP, not down: the dialog's backdrop spans the whole terminal,
            // so a down-opened popup is closed by the SAME click's up-event before the
            // user can react. Opening on up consumes that up BEFORE the popup exists.
            onMouseUp={(event: any) => {
              if (event.button === 0) {
                lastActivity = Date.now()
                void review()
              }
            }}
          >
            <text fg={context.theme.text.base} selectable={false}>
              {`${head}${label}`.trim()} (click: /llamp)
            </text>
          </box>
        )
      },
    })

    return () => {
      clearInterval(timer)
      if (spinTimer) clearInterval(spinTimer)
      turnOn()
      turnEnd()
      turnFail()
      turnStop()
    }
  },
})
