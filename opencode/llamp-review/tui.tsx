// llamp: sidebar counters + human approve/deny queue for scratch promotion.
// Local OpenCode V2 TUI plugin (tui.tsx at the dir root is the local-plugin
// convention; registered from ~/.config/opencode/cli.json -> "plugins").
//
// This is the "never re-derive" idea of cpu-arc applied to scratch: a script you
// wrote in session A is invisible to session B unless something swept the scratch
// dirs in between, and the 7-day tmpfiles clock started when you wrote it, not when
// you indexed it. So the sweep runs on its own (idle, every few minutes, ZERO
// model calls) and this UI is the surface a human acts on. Promotion is still only
// ever `llamp-index pending approve N` -- the UI calls the same gated CLI a human
// would, it never edits llamp.md itself.
//
//   * Sidebar row: `LLAMP 23 skills · 6 llamps · 3 pending (1 declined)`. Click
//     (left-button UP) opens the review. Braille swirl = the sweep running now.
//   * Review is a CUSTOM dialog, like cpu-arc's: the built-in select resolves+closes
//     on click, which is why approvals got stuck there. Left-click a row = approve
//     (registers it at tier `unreviewed`); right-click the SAME row = deny (a
//     permanent tombstone: that path is never offered again). ✕ or Esc closes.
//   * Rows whose sweep verdict is UPDATE show the overlap and the CLI REFUSES an
//     approve of them with the `update --name ... --bin ...` command to run instead
//     -- extend an existing bin, do not fork it.
//   * Commands: /llamp (review) · /llamp-refresh (sweep now) ·
//     /llamp-approve N · /llamp-deny N.
//   * Everything reads $HOME, so the same file works on a peer's machine after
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
const IDLE_MS = 3 * 60_000 // sweep only while the session is idle
const SWEEP_MS = 6 * 60_1000 // ...and at most once per 6 minutes
const SPIN = ["⠉", "⠙", "⠸", "⢰", "⣀", "⣄", "⠆", "⠃"] // braille: two dots rotating, 8 stops

const run = promisify(execFile)

const exists = (p: string): boolean => {
  try {
    return fs.statSync(p).isFile()
  } catch {
    return false
  }
}

// llamp entries in the index: the `### name` headings, not a byte count.
const countEntries = (): number => {
  try {
    return (fs.readFileSync(INDEX, "utf8").match(/^### /gm) ?? []).length
  } catch {
    return 0
  }
}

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

type Row = { i: number; path: string; verdict: string; doc: string; overlap: string; size: number; mtime: string }

const readQueue = (): { rows: Row[]; decl: number; gen: string } => {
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
    }
  } catch {
    return { rows: [], decl: 0, gen: "" }
  }
}

export default Plugin.define({
  id: "llamp-review",
  setup(context) {
    const [state, updateState] = context.storage.memory("llamp", {
      initial: { skills: 0, entries: 0, pend: 0, decl: 0, spin: "", done: [] as string[] },
    })

    let sweeping = false
    let spinTimer: ReturnType<typeof setInterval> | null = null
    let lastActivity = Date.now() // a sweep while you are mid-turn would steal nothing,
    // but it would also sweep a script you are still writing; idle is both polite and correct.
    let lastSweep = 0
    let reopenLeft = 0
    let explicitClose = false
    let reopening = false
    let dialogShownAt = 0

    const startSpin = () => {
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
      if (!spinTimer) return
      clearInterval(spinTimer)
      spinTimer = null
      updateState((d) => {
        d.spin = ""
      })
    }

    const cli = (op: string, n?: number | string) => {
      const args = ["--index", INDEX, "pending", op]
      if (n !== undefined) args.push(String(n))
      return run(BIN, args).catch(() => null)
    }

    const refreshUI = () => {
      const q = readQueue()
      updateState((d) => {
        d.entries = countEntries()
        d.skills = countSkills()
        d.pend = q.rows.length
        d.decl = q.decl
      })
    }

    const sweep = async () => {
      if (sweeping || !exists(BIN)) return
      sweeping = true
      startSpin()
      lastSweep = Date.now()
      const out = await cli("refresh")
      sweeping = false
      stopSpin()
      if (!out) {
        updateState((d) => {
          d.spin = ""
        })
        context.ui.toast.show({
          title: "llamp",
          message: "llamp-index pending refresh failed (queue left as it was)",
          variant: "error",
        })
        return
      }
      refreshUI()
      const q = readQueue()
      if (q.rows.length > 0) {
        context.ui.toast.show({
          title: "llamp",
          message: `${q.rows.length} candidate(s) from scratch — /llamp to review, 7-day clock is running`,
          variant: "warning",
        })
      }
    }

    const act = async (op: "approve" | "deny", n: number) => {
      if (!exists(BIN)) return
      const before = readQueue()
      const row = before.rows.find((r) => r.i === n)
      if (!row) {
        context.ui.toast.show({
          title: "llamp",
          message: `no pending row ${n} (rows: ${before.rows.map((r) => r.i).join(" ") || "none"} — refresh to renumber)`,
          variant: "warning",
        })
        return
      }
      const out = await cli(op, n)
      if (!out) {
        context.ui.toast.show({ title: "llamp", message: `llamp-index pending ${op} ${n} failed`, variant: "error" })
        return
      }
      const line = (out.stdout || "").trim().split("\n")[0] || `(no output)`
      if (op === "deny") {
        context.ui.toast.show({ title: "llamp", message: line.slice(0, 120), variant: "warning" })
      } else if (line.startsWith("REFUSE")) {
        // the extend-don't-fork rule surfacing in the UI: an UPDATE-verdict row
        // names the bin to extend, so the human can type the real command.
        context.ui.toast.show({ title: "llamp", message: line.slice(0, 180), variant: "warning" })
      } else {
        context.ui.toast.show({ title: "llamp", message: line.slice(0, 120), variant: "success" })
        updateState((d) => {
          if (!d.done.includes(row.path)) d.done = [...d.done, row.path]
        })
      }
      refreshUI()
    }

    const review = () => {
      const q = readQueue()
      if (!exists(BIN)) {
        context.ui.toast.show({
          title: "llamp",
          message: `no llamp-index at ${BIN} — clone the repo and run llamp-index install`,
          variant: "error",
        })
        return
      }
      if (q.rows.length === 0) {
        context.ui.toast.show({ title: "llamp", message: `queue empty (${q.decl} declined forever)` })
        return
      }
      if (!reopening) reopenLeft = 1
      explicitClose = false
      reopening = false
      const entries = countEntries()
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
          const header = `llamp  ${entries} entries · ${q.rows.length} pending · ${q.decl} declined  left-click approve · right-click deny · ✕ close`
          return (
            <box width="100%" height="100%" paddingLeft={1} paddingRight={1} backgroundColor="#000000">
              <text fg={context.theme.text.base}>{header}</text>
              <text fg={context.theme.text.muted}>
                {`  queue generated ${q.gen || "never"} — approve registers tier "unreviewed", then refine --when and add a probe`}
              </text>
              {q.rows.map((r) => (
                <box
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
                    // stopping the up-event's bubble, the approve's state write reconciles
                    // the rows between down and up, the up resolves to the full-screen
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
              <box
                paddingLeft={1}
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
            </box>
          )
        },
        () => {
          // The same 1-second guard cpu-arc needed, for the same two reasons: the
          // OPENING click's mouse-up lands on the brand-new backdrop (mitigated by
          // opening on mouse-UP, not down), and a row click's state write makes the
          // up-event resolve to the backdrop mid-reconcile. A close within a second
          // that was not an explicit ✕/Esc re-opens once, free from disk.
          const anchor = Math.max(lastActivity, dialogShownAt)
          if (!explicitClose && reopenLeft > 0 && Date.now() - anchor < 1000) {
            reopenLeft--
            reopening = true
            review()
          }
        },
      )
      context.ui.dialog.set({ size: "large", centered: true })
      dialogShownAt = Date.now()
    }

    context.keymap.layer(() => ({
      mode: "global",
      commands: [
        {
          id: "llamp.review",
          title: "Review llamp promotion candidates from scratch",
          group: "llamp",
          slash: { name: "llamp" },
          palette: true,
          run: review,
        },
        {
          id: "llamp.refresh",
          title: "Sweep the scratch dirs now (zero model calls)",
          group: "llamp",
          slash: { name: "llamp-refresh" },
          run: () => void sweep(),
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
      ],
    }))

    // Any turn touching the scratch dirs counts as activity: don't sweep a script
    // that is still being written, and don't sweep mid-turn.
    const stopExec = context.data.on("session.execution.succeeded", () => {
      lastActivity = Date.now()
    })

    const timer = setInterval(() => {
      if (Date.now() - lastActivity > IDLE_MS && Date.now() - lastSweep > SWEEP_MS) void sweep()
    }, 20_000)

    refreshUI()
    // one sweep soon after launch, once the session has been idle 3 minutes: a
    // session that opens in the morning finds yesterday's scripts already queued.
    void sweep()

    context.ui.slot({
      append: "sidebar.content",
      render: () => {
        const s = typeof state === "function" ? (state as any)() : state
        const label = `LLAMP ${s.skills} skills · ${s.entries} llamps · ${s.pend} pending${s.decl ? ` (${s.decl} declined)` : ""}`
        const head = s.spin ? `${s.spin} sweeping  ` : ""
        return (
          <box
            paddingLeft={1}
            paddingRight={1}
            // OPEN ON MOUSE-UP, not down: the dialog's backdrop spans the whole
            // terminal, so a down-opened popup is closed by the SAME click's up-event
            // before the user can react. Opening on up consumes that up BEFORE the
            // popup exists, so the race is removed rather than patched over.
            onMouseUp={(event: any) => {
              if (event.button === 0) {
                lastActivity = Date.now()
                review()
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
      stopExec()
    }
  },
})
