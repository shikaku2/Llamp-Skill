// Drives the llamp review plugin headless: loads the bundled plugin, calls the /llamp
// command's run(), and prints the dialog tree plus the toasts its click handlers produced,
// as JSON, for `tests/test_tui_popup.py` to assert on.
//
// argv: [node, this file, <plugin bundle>, --retire NAME]   and HOME must point at the fixture lane
// (the plugin resolves everything through os.homedir(), which is the same trick `install`
// uses, so no path is hardcoded here).
import { pathToFileURL } from "node:url"
import { setTimeout as sleep } from "node:timers/promises"

const mod = await import(pathToFileURL(process.argv[2]).href)
const cfg = mod.default

const cmds = []
const toasts = []
let dialog = null
let showCount = 0 // how many times ANYTHING called dialog.show(); setup MUST NOT, only a click/slash

const context = {
  theme: { text: { base: "base", muted: "muted", faint: "faint" } },
  storage: {
    memory: (_k, o) => {
      const d = { ...o.initial }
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
await sleep(3200) // the decline probes AND the retire's probeAll(true) re-measure

// re-walk the dialog AFTER the actions: the redraw must have replaced it, so the retired entry is
// gone from the ON-SCREEN list (not merely from disk) — this is the "looks like nothing happened"
// fix, and the only way to tell it from a change that only touched the file.
const textsAfter = []
const walkAfter = (n) => {
  if (typeof n === "string") { textsAfter.push(n); return }
  if (Array.isArray(n)) { n.forEach(walkAfter); return }
  if (n && typeof n === "object") {
    Object.values(n).forEach((v) => { if (v && typeof v === "object") walkAfter(v) })
  }
}
walkAfter(dialog)

console.log(JSON.stringify({
  dialog: dialog !== null,
  waitedMs: waited,
  texts,
  textsAfter,
  clickables: clickables.map((c) => c.text.slice(0, 140)),
  toastsAfterClicks: toasts.slice(before),
  retireTarget, entryRowFound: entryRow !== undefined,
}, null, 1))
process.exit(0)
