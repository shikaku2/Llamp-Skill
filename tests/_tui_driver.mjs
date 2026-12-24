// Drives the llamp review plugin headless: loads the bundled plugin, calls the /llamp
// command's run(), and prints the dialog tree plus the toasts its click handlers produced,
// as JSON, for `tests/test_tui_popup.py` to assert on.
//
// argv: [node, this file, <plugin bundle>, --retire NAME]   and HOME must point at the fixture lane
// (the plugin resolves everything through os.homedir(), which is the same trick `install`
// uses, so no path is hardcoded here).
import fs from "node:fs"
import os from "node:os"
import { pathToFileURL } from "node:url"
import { setTimeout as sleep } from "node:timers/promises"

const mod = await import(pathToFileURL(process.argv[2]).href)
const cfg = mod.default

const cmds = []
const toasts = []
let dialog = null
let showCount = 0 // how many times ANYTHING called dialog.show(); setup MUST NOT, only a click/slash
let memoryState = null // the sidebar counters object: --sidebar-sync reads it to see whether
// opening the review re-read the queue (a stale "N pending" over a queue that review() read empty).

const context = {
  theme: { text: { base: "base", muted: "muted", faint: "faint" } },
  storage: {
    memory: (_k, o) => {
      const d = { ...o.initial }
      memoryState = d
      return [() => d, (f) => f(d)]
    },
  },
  keymap: {
    layer: (fn) => {
      cmds.push(fn())
      return () => {}
    },
  },
  data: { on: () => () => {} },
  ui: {
    slot: () => {},
    toast: { show: (o) => { toasts.push(o.message) } },
    dialog: {
      show: (open) => { showCount++; dialog = open() },
      clear: () => {},
      set: () => {},
    },
  },
}

cfg.setup(context)

// --setup-only: reproduce the reported bug. cfg.setup() fires the startup probeNow(), which
// used to end with redraw() -> review() -> dialog.show(), so the panel popped itself open a few
// seconds after launch (and again after every idle sweep). Setup alone MUST open NOTHING: only a
// click or a /llamp call may. Wait past the setup probe, then report how many dialogs opened.
if (process.argv[3] === "--setup-only") {
  let w = 0
  while (showCount === 0 && w < 8000) { await sleep(250); w += 250 }
  console.log(JSON.stringify({ setupShowCount: showCount, waitedMs: w }, null, 1))
  process.exit(0)
}

// --sweep-only: cover the IDLE SWEEP's code path WITHOUT waiting 6 real minutes. The idle
// timer (SWEEP_MS = 6 min) just calls sweep(); the /llamp-refresh command calls that SAME
// sweep() directly. Reset the counter first so we measure ONLY what the sweep opened: with the
// dialog closed, a sweep must open 0 dialogs (it ends in redraw(), which is gated on `open`).
// Pre-fix it called review() -> dialog.show() and opened 1.
if (process.argv[3] === "--sweep-only") {
  const refresh = cmds.flatMap((c) => (c && c.commands) || []).find((c) => c.id === "llamp.refresh")
  showCount = 0 // isolate the sweep from the startup probe cfg.setup() already ran
  if (refresh) refresh.run()
  let w = 0
  while (showCount === 0 && w < 8000) { await sleep(250); w += 250 }
  console.log(JSON.stringify({ sweepShowCount: showCount, waitedMs: w }, null, 1))
  process.exit(0)
}

// --sidebar-sync: reproduce the reported bug. The sidebar's "N pending" is only recomputed by
// refreshUI(), which used to run at setup / sweep / probe — NEVER when the review opened. So a
// queue that changed on disk after setup (another session swept, or a manual `llamp-index pending`
// run in a terminal) left the sidebar stale while the freshly-read dialog showed nothing: the
// reported "says 9 pending, clicking shows nothing". The driver lets setup read the EMPTY fixture
// queue, THEN writes 9 candidates, THEN opens the review. With the fix the sidebar count equals
// what the dialog shows; pre-fix the sidebar keeps its stale 0.
if (process.argv[3] === "--sidebar-sync") {
  const want = Number(process.argv[4] ?? 9)
  // Let the SETUP pass (refreshUI at setup + the probeNow subprocess) finish BEFORE mutating
  // the queue: otherwise its late refreshUI could re-count the new candidates on its own and
  // the reverted build would falsely pass. 2 s covers a stub-probed fixture comfortably.
  await sleep(2000)
  const pendingPath = `${os.homedir()}/.agents/llamp/pending.json`
  const q = JSON.parse(fs.readFileSync(pendingPath, "utf8"))
  const before = memoryState ? memoryState.pend : null // what setup's refreshUI saw: the empty fixture queue
  q.candidates = Array.from({ length: want }, (_, k) => ({
    i: k + 1, path: `${os.homedir()}/.cache/scratch/sync_${k}.py`, verdict: "NEW",
    doc: "fixture candidate for the sidebar-sync check", overlap: "", size: 100, mtime: "2026-12-10",
  }))
  q.generated = "2026-12-10T00:00:00"
  fs.writeFileSync(pendingPath, JSON.stringify(q, null, 1))
  const review0 = cmds.flatMap((c) => (c && c.commands) || []).find((c) => c.id === "llamp.review")
  if (!review0) { console.log(JSON.stringify({ error: "no llamp.review command registered" })); process.exit(1) }
  review0.run()
  let w = 0
  while (dialog === null && w < 40_000) { await sleep(250); w += 250 }
  const all = []
  const walkText = (n) => {
    if (typeof n === "string") { all.push(n); return }
    if (Array.isArray(n)) { n.forEach(walkText); return }
    if (n && typeof n === "object") Object.values(n).forEach((v) => { if (v && typeof v !== "function") walkText(v) })
  }
  walkText(dialog)
  const header = all.find((t) => t.includes("pending") && t.includes("llamp")) ?? ""
  const m = header.match(/(\d+) pending/)
  console.log(JSON.stringify({
    sidebarPendAfterSetup: before,
    sidebarPendAfterReview: memoryState ? memoryState.pend : null,
    dialogHeaderPend: m ? Number(m[1]) : null,
    waitedMs: w,
  }, null, 1))
  process.exit(0)
}

const review = cmds.flatMap((c) => (c && c.commands) || []).find((c) => c.id === "llamp.review")
if (!review) {
  console.log(JSON.stringify({ error: "no llamp.review command registered" }))
  process.exit(1)
}
review.run()

// the popup opens after a probe pass (~1.4 s), which `run()` fires and forgets
let waited = 0
while (dialog === null && waited < 40_000) {
  await sleep(250)
  waited += 250
}

const texts = []
const clickables = []
const walk = (n) => {
  if (typeof n === "string") {
    texts.push(n)
    return
  }
  if (Array.isArray(n)) {
    n.forEach(walk)
    return
  }
  if (n && typeof n === "object") {
    const attrs = n.attrs || {}
    const kids = n.children || []
    if (typeof attrs.onMouseDown === "function") {
      // a clickable row's label lives in DESCENDANT <text> nodes, not in its direct children
      const below = []
      const collect = (x) => {
        if (typeof x === "string") below.push(x)
        else if (Array.isArray(x)) x.forEach(collect)
        else if (x && typeof x === "object") Object.values(x).forEach((v) => {
          if (v && typeof v !== "function") collect(v)
        })
      }
      kids.forEach(collect)
      clickables.push({ attrs, text: below.join(" ") })
    }
    Object.values(n).forEach((v) => {
      if (v && typeof v === "object") walk(v)
    })
  }
}
walk(dialog)

const flagRow = clickables.find((c) => c.text.includes("REGISTERED as"))
const plainRow = clickables.find((c) => c.text.includes("denied 2026-11-26"))
// the entry to retire is named by the caller (--retire NAME), never hardcoded: the suite injects
// its own fixture entry, so which entries the lane ships is not this driver's business.
const rIdx = process.argv.indexOf("--retire")
const retireTarget = rIdx > 0 && process.argv[rIdx + 1] ? process.argv[rIdx + 1] : "fixture-tool"
const entryRow = clickables.find((c) => c.text.includes(retireTarget))
const before = toasts.length
if (flagRow) flagRow.attrs.onMouseDown({ button: 0 })
if (plainRow) plainRow.attrs.onMouseDown({ button: 0 })
// right-click an INSTALLED entry row: index-only retire + tombstone, the same permanent
// human-only gesture pending rows use for deny. The fixture names its target so no decline row
// races a probe of the same name.
if (entryRow) entryRow.attrs.onMouseDown({ button: 2 })

// re-walk the dialog AFTER the actions: the redraw must have replaced it, so the retired entry is
// gone from the ON-SCREEN list (not merely from disk) — this is the "looks like nothing happened"
// fix, and the only way to tell it from a change that only touched the file.
//
// The retire ends in probeAll(true) -> redraw(), so the re-show is ASYNCHRONOUS and its cost is
// the lane's probe cost, not this driver's: the probes run in subprocesses and a merged probe
// (reader + writer halves in one run) takes seconds. A fixed sleep here measured the plugin against
// a stopwatch and failed on a lane whose probes are simply slower. So: poll the rendered text until
// the retired row is gone, bounded, and report how long the redraw took — a redraw that never
// happens is still a failure, it is just a failure with a number attached.
const textsAfter = []
const walkAfter = (n) => {
  if (typeof n === "string") { textsAfter.push(n); return }
  if (Array.isArray(n)) { n.forEach(walkAfter); return }
  if (n && typeof n === "object") {
    Object.values(n).forEach((v) => { if (v && typeof v === "object") walkAfter(v) })
  }
}
const walkAll = () => { textsAfter.length = 0; walkAfter(dialog); return textsAfter.join(" ") }
let redrawMs = 0
while (redrawMs < 20_000) {
  if (!walkAll().includes(retireTarget)) break
  await sleep(250)
  redrawMs += 250
}
walkAll() // the state this suite asserts on: whatever the dialog rendered last

console.log(JSON.stringify({
  dialog: dialog !== null,
  waitedMs: waited,
  redrawMs,
  texts,
  textsAfter,
  clickables: clickables.map((c) => c.text.slice(0, 140)),
  toastsAfterClicks: toasts.slice(before),
  retireTarget, entryRowFound: entryRow !== undefined,
}, null, 1))
process.exit(0)
