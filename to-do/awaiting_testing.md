# Awaiting user testing

Outstanding MANUAL TEST items from phases whose implementation is complete
(the phase files themselves have been recorded in `CHANGELOG.md` and removed).
Nothing here needs implementation — these are tasks for the user to verify at
runtime.

Workflow: tick an item the moment the user confirms it. If a test FAILS, file
it in `bugs.md` (or as a backlog/phase item per the kind rules), annotate the
line with the bug number, and tick it here (the follow-up is tracked
elsewhere). Delete a section once all its boxes are ticked.

## Suggested order after the 2026-11 upstream merge

This ledger has built up over months and most of it is unrelated to the merge.
After absorbing 2057 upstream commits the highest-signal items are the ones
whose code the merge actually rewrote, so test in this order:

1. ~~**Phase 72** — the merge smoke tests.~~ DONE 2026-12-02: all passed, so
   the merge itself is no longer the thing to suspect.
2. **Bugs #83 and #84** — #84 confirmed; #83 is monitored for want of a
   notebook with no cell ids.
3. **The areas the merge rewrote underneath existing features:**
   * Bugs #69 / #70 — table rendering. The Jupyter migration rewrote
     `outputs/table.rs`'s imports (the datatable types moved crates).
   * Phase 67, bug #77, phase 56 — anything scrolling. Upstream replaced gpui's
     list scroll model (`logical_scroll_top` → `scroll_anchor`) and the fork's
     helpers were ported onto it.
   * Phase 69, bugs #74 / #75 / #79 — notebook restore and save-as. The
     workspace persistence struct gained fields and `pane.rs` save-as was a
     conflict.
4. Everything else, which the merge is unlikely to have touched.

## Phases awaiting confirmation (detail lives in the phase file)

These are implementation-complete and marked `⚠️ AWAITING USER TESTING` in
`to-do/`; their test steps are in the phase file itself. Listed here so this
stays the one place to see everything needing a look.


## Bug fixes awaiting confirmation

Pointer list so there's ONE place to see everything needing a test. The full
detail (symptom, analysis, fix) lives in `bugs.md`; these stay at
`fix attempted - untested` there until confirmed. When the user confirms: tick
here, add a one-line entry to `CHANGELOG.md`, and delete the bug's `bugs.md`
entry. If a fix failed, leave the bug open with the new finding and keep it
listed here.

- [ ] Bug #87 — shift-enter. ANSWERED 2026-12-02: focus is correct, the new
      cell IS the focused one. So the complaint is the cell moving out of VIEW,
      which matches an item declined in August. The open question is now whether
      the user wants that decision revisited, not a diagnostic.
- [ ] Bug #86 — Interrupt. CONFIRMED a real defect 2026-12-04: `time.sleep(20)`
      survived ~50 interrupts and finished clean, so nothing reaches the kernel.
      ONE test now decides the cause: restart Zed completely, and make the very
      first interrupt of that session be on a fresh kernel running
      `time.sleep(20)`. Works = the ignore-CTRL+C attribute being inherited by
      kernels spawned after an earlier interrupt. Fails = the kernelspec's
      `ipython kernel` entry point.
- [ ] Bug #85 — Does the "Unable to remove the file to be replaced" toast only
      appear for NOTEBOOK saves, never for `.py` or other text files? And did it
      happen before the upstream merge? Those two answers pick the fix.
- [ ] Bug #83 — MONITORED (user 2026-11-23 has no notebook without cell ids to
      hand, so this is unverified rather than confirmed). Open a `.ipynb` whose
      cells have no `id` fields (or any v4.5
      notebook that previously warned about quirks): it should open, repaired,
      rather than failing with "unsupported notebook format". Check
      `zed: open log` for "Repairing notebook cell IDs".
- [ ] Bug #82 — Windows build prints "Failed to copy conpty.dll". Check
      `zed: open log` for "Terminal will work with reduced functionality" to
      confirm whether the fallback is in use, and look in
      `target/release/build/zed-<hash>/out/conpty/` to see what the downloaded
      package actually contains. Upstream's code, low impact, no fix attempted.
- [ ] Bug #15 — Soak test: use command-mode shortcuts across focus changes
      (click away to another pane/panel and back, close and reopen a notebook).
      Shortcuts should never stop responding. The on_focus part was already
      reported working 2026-07-09; this is the remaining desync watch.
- [ ] Bug #64 — FIX FAILED 2026-08-11 (`f8`/`shift-f8` still don't move between
      failed cells even though the strip counts them). No new fix yet: the next
      step is establishing whether the action dispatches at all. Low priority —
      two failed cells only happen if you make them happen.

- [ ] Bug #69 — SECOND fix (the first was wrong). Display a DataFrame with
      column titles long enough to have wrapped before (`Column_number_10` and
      up): no title wraps its last character, at any table width. The table's
      text may look very slightly different in size — it now renders at the
      buffer font size, which is what its column widths were always measured
      against.
- [ ] Bug #70 — A table with a long text column (e.g. paths): every column's
      left edge is a straight vertical line down the whole table, regardless of
      how long individual values are.

- [ ] Bug #74 — Dirty a notebook, quit Zed, delete the file from disk, reopen:
      the notebook comes back (with the unsaved changes it was holding) instead
      of the tab silently disappearing. It will be blank-plus-your-changes,
      since the file itself is gone.

- [ ] Bug #77 — Page-wise follow with OUTPUT-producing cells (the DataFrame
      notebook that broke it): the running cell now stays on screen as the cells
      above it grow. Watch for the trade-off: scrolling the running cell fully
      off screen during a run pulls the view back, because the check is now
      continuous. Scrolling while it stays partly visible is fine, and a cell
      taller than the viewport can be scrolled through freely.


- [ ] Bug #34 — soak test (no direct repro known): create/save/reopen
      notebooks normally over a few sessions; the same file should never
      end up open in two tabs again. (Cause found by inspection: stale
      entry id after save defeated the already-open dedup.)
- [ ] Bug #50 — Open a workspace folder, then (a) also have another root that
      you delete, or (b) create an UNSAVED notebook/buffer and then delete the
      whole workspace folder. Quit and relaunch → the session should restore:
      surviving roots come back, and unsaved items are recovered even if their
      folder is gone (no more whole-session loss over a deleted path).

## Phase 65 — Rust (evcxr) build chatter must not look like errors

Implemented 2026-08-06, archived 2026-12-07 once the open question was
answered: the user confirmed (2026-12-07, with the caveat that it had been a
while) that the `ERROR:` entries were in the CONSOLE/log of a debug run, not in
a cell's output block. That matches the code analysis exactly, so the
pattern-matching filter the phase held in reserve was dropped rather than built
— evcxr sends build chatter as ordinary `stream` messages and errors only via
`error` messages, so there is nothing to filter.

What was fixed: the kernel process reader in `native_kernel.rs` tagged every
stderr line `log::Level::Error`. evcxr puts ALL build output on stderr, so a
perfectly successful Rust cell wrote a screenful of `ERROR kernel: …` into
Zed's log. Kernel stderr now logs at INFO as `kernel stderr: …`, and the
death-diagnostics tail keys off the stream a line arrived on rather than its
log level, so a dead kernel still quotes its last words. Genuine failures still
log at ERROR from the process-exit path.

**These tests need a working evcxr kernel.** The last log from this user showed
Python kernels only, so if evcxr is not installed these cannot be run — in which
case the honest options are to install it, or to accept the change on the code
analysis and tick these off unverified. Say which; do not leave them pending
forever.

- [ ] Run a Rust cell that compiles cleanly: the compile progress appears as
      ordinary (non-red) output, or not at all — no `ERROR:` entries, in the
      cell OR in `zed: open log`.
- [ ] Run a Rust cell with a genuine compile error: it is shown as an error,
      the cell goes red, and the kernel-strip failure count picks it up.
- [ ] Run a Rust cell that emits a `warning:` — it reads as a warning/normal
      output, not an error.
- [ ] Python cells are unaffected: a Python `print` to stderr still looks
      exactly as it did, and Python exceptions still render as errors.

## Phase 71 — Line numbers per notebook cell

Implemented 2026-12-04 (`504e481b`), archived 2026-12-07. Settings chain,
per-cell and per-notebook overrides, `l` / `shift-l` in command mode, gutter
decorations suppressed. Survived the 2026-12-07 upstream merge (repl tests 71).

- [ ] With both settings off (the default), cells look exactly as they do now.
- [ ] `shift-l` in command mode turns numbers on for the whole notebook; the
      setting also works from the settings UI and `settings.json`.
- [ ] `l` toggles the focused cell only, and overrides the notebook-wide setting
      in both directions (on when the notebook is off, and off when it is on).
- [ ] Numbers appear for both code and markdown cells while editing, and the
      cell's text does not jump sideways when they are toggled.
- [ ] No breakpoint dots, runnable arrows or git markers appear in the cell
      gutter alongside the numbers.

Expected, not a defect: turning numbers on widens the cell and pushes the code
right, as in Jupyter and VS Code — reserving the column permanently would indent
every notebook by default. A defect WOULD be the numbers and the notebook's own
gutter reading as one double-wide margin.

## Phase 56 — Notebook cell-list scrollbar

Implemented 2026-07-23, polished 2026-07-30, archived 2026-12-07. The phase file
is gone; this is the whole remaining ledger for it.

Two rounds of feedback were already acted on. The first attempt added
`thumb_color` / `thumb_padding` knobs and a lighter, padded thumb, which read as
TOO THIN; the fix was `.style(ScrollbarStyle::Editor)` so it matches the
editor's scrollbar (wider, full-width thumb, no side gaps). Both tests below are
re-confirmations after that change, so the older "still needs work" note no
longer describes the current build.

- [ ] Open a notebook — a vertical scrollbar is visible on the cell list (per
      your scrollbar visibility setting), sits to the LEFT of the right control
      bar rather than behind it, tracks scroll position, and drags to scroll.
- [ ] The thumb now matches the editor's scrollbar in width and has no empty
      space either side.

Known limitation, not a test failure: the list is virtualized and unmeasured
cells count as 0 px, so thumb size and position are approximate until cells are
measured by scrolling, then converge. Same root as bug #45.

## Phase 44 — Build the user-level Windows installer locally

Kind: new feature (fork release engineering). Implementation (the three
`script/bundle-windows.ps1` fixes + `docs/fork/windows-installer-build.md`)
is done; these tests need the user's Windows machine. If a build step fails,
file it in `bugs.md`, annotate the failing line, and tick it here.

- [ ] Follow `docs/fork/windows-installer-build.md` from scratch: the bundle
      completes and produces `target/Zed-x86_64.exe`. Note wall-clock time and
      disk used (feeds phase 47's runner sizing).
- [ ] Run the installer WITHOUT admin rights: no UAC prompt; installs under
      `%LOCALAPPDATA%\Programs\Zed Dev`; Start-menu entry, optional desktop
      icon, and `zed` on the user PATH all work; SmartScreen's unsigned-installer
      warning is the expected cost (note what it looks like).
- [ ] The installed fork build opens and runs a Jupyter notebook end-to-end;
      uninstall from per-user Apps & Features cleans up.

## Phase 48 — Select a newly-created kernel immediately

Kind: change to existing behaviour — if the new behaviour didn't take effect,
say so and it gets fixed in place (not archived-and-refiled).

- [x] With kernel A already selected and running, Create Env (venv or conda):
      the NEW env shows as the notebook's selected kernel immediately (top
      strip, "Starting"), NOT kernel A. Run a cell during the build → it goes
      Pending and kernel A does NOT start/run it; once the env is ready the
      new kernel launches and the held cell(s) run on it. (This is the
      behaviour that was missing — previously it fell back to A.)
- [ ] Build FAILURE (e.g. a conda name that can't solve) → the selection
      reverts (no longer shows the half-made env) and any cell held during the
      build returns to Idle (not stuck Pending); the failure toast still shows.
- [x] Not regressed: creating from the "Select Kernel" (no-kernel) state still
      works as before; and picking a DIFFERENT kernel from the picker WHILE an
      env is building switches to that kernel (the building env no longer
      auto-steals the selection when it finishes).

## Phase 39 — Conda environment creation from the kernel picker

Kind: new feature — once confirmed present and basically working, refinements
and defects become new backlog/bug items.

- [ ] On a machine WITH conda (or mamba/micromamba) on PATH: the kernel
      picker's "Create Python Environment" prompt now shows a "Create Conda
      Env…" button. Choosing it opens a name modal; entering a name creates
      the env (`conda create -y -n <name> python ipykernel`), shows a
      progress toast, then selects it and runs the queued cell. The kernel
      persists across a restart (registered kernelspec).
- [ ] The venv fast path is unchanged: Enter still creates the workspace
      `.venv`; "Choose Location…" still works.
- [ ] On a machine WITHOUT conda on PATH: no "Create Conda Env…" button
      appears (only the venv options).
- [ ] Error surfacing: give the name of an env that can't solve, or a bad
      name — the failure toast shows conda's error rather than failing
      silently. (Also: no project folder open + conda present → the conda
      option still appears and works.)

## Phase 24 — Cell operations polish

- [x] Paste Cell Above: the COMMAND works (confirmed via the palette,
      2026-07-14). The `ctrl-shift-v` / `cmd-shift-v` keybind conflicted with an
      existing panel binding and was REMOVED at the user's request — command +
      menu entry remain, no replacement keybind for now.
- [x] Delete the only cell → replaced with a fresh empty cell; undo restores
      the original. CONFIRMED 2026-07-14.
- [x] Smart arrows: edit-mode up/down cross cell boundaries at the first/last
      line. CONFIRMED 2026-07-14.
- [ ] Completion-popup check (not yet tested): with a completions dropdown open
      in a cell, up/down should navigate the dropdown's entries — not jump
      between cells. (That's what the popup caveat means: the `!menu` gate is
      supposed to hand up/down to the popup while it's open.)

## Phase 5 — Create Python environments from the kernel picker

- [ ] No Python on PATH: clicking "Create Python Environment" shows a clear
      error toast (instead of failing silently). (Needs a machine/session
      where `python3`/`python` isn't on PATH.)

## Phase 73 — Kernels get the project environment, and a `.env` file

Kind: **mixed**. Part 1 is a CHANGE (kernels already had an environment, just
the wrong one) so if a shell variable still does not reach a kernel the item
stays open and gets fixed in place. Part 2 is a NEW feature, so once it works
refinements become new items.

Implementation verified as far as a machine can: `./script/clippy` clean across
the workspace, 69 repl tests pass including the layering and dotenv-parsing
ones. What is left needs a real kernel.

- [x] **The reported case.** CONFIRMED 2026-12-02 — "the env implementation
      worked perfectly". The notebook that failed now authenticates and makes
      real API calls.
- [ ] A variable set only in `.envrc` (direnv) reaches a kernel. NOT yet
      confirmed: the reported case was delivered by the `.env` half, so part 1
      (the shell/direnv environment) has not actually been exercised. Worth one
      check, since it is the half that fixes launching from a shortcut with no
      `.env` present.
- [x] A variable set only in `.env` at the worktree root reaches a kernel.
      CONFIRMED 2026-12-02 — this is what delivered the reported case, since
      `APS_CLIENT_ID` lives in the user's `.env`.
- [ ] Precedence holds: shell/direnv < `.env` < the `env` block in a
      `kernel.json`.
- [ ] `"env_file": ""` reads no file; a missing `.env` is silent, and a `.env`
      that exists but cannot be read warns once with the path.
- [ ] Nothing secret appears in `zed: open log` after a kernel launch — only
      counts of variables applied, never names or values from the `.env`.
- [ ] The setting appears in Settings → REPL & Notebooks → Notebook as
      "Env File".
- [ ] Not regressed: a kernel still launches in a window with no project open.

## Phase 70 — Notebook keyboard and control corrections

Kind: **change to existing behaviour** — if any of these still behave the old
way, the change did not take effect: say so and it gets fixed in place, NOT
refiled as a new item.

- [ ] In a notebook, `ctrl-n` makes a new file and `ctrl-p` opens the file
      finder, as they do everywhere else.
- [ ] Cell navigation is unchanged: `up`/`down` in command mode move the
      selection and reveal the whole cell; while EDITING, up/down still cross
      into the previous/next cell at the first/last line. (This is the part most
      worth a real look — cell navigation was rewired onto its own actions to
      free those keys.)
- [ ] Neither key does anything odd while EDITING a cell — they should behave as
      they do in any editor.
- [ ] Start editing a cell, then click Run All: the notebook leaves edit mode
      and the run starts. `ctrl-shift-enter` from inside a cell does the same.
- [ ] The other sidebar controls still do NOT throw you out of a cell you are
      editing (phase 64's behaviour, deliberately kept).
- [ ] Known and accepted: `tab`/`shift-tab` in command mode no longer step
      between cells (they only did so as a side effect of the collision being
      fixed). Flag it if you actually used them.

## Phase 68 — Kernel strip states and the Run All timer reset

Kind: **mixed** — item 1 is a change to existing behaviour (if the strip still
says "Starting" during a build, say so and it gets fixed in place), item 2 is a
new opt-in setting.

- [ ] Create an environment: the strip reads "Creating…" (spinning) for the
      whole build, then switches to "Starting" when the kernel actually
      launches, then "Idle". The picker's own row is unchanged, and its failure
      to refresh when the build finishes is still bug #58.
- [ ] While that build runs, check the rest of the strip reads sensibly. One
      thing to eyeball in particular: with `notebook_show_kernel_uptime` on and
      a kernel ALREADY running when you start the build, the strip shows the new
      env's name with the OLD kernel's uptime beside it. That is truthful (the
      old kernel really is still up) but may read oddly — say if it does and it
      becomes its own item. Nothing starts an uptime clock for a kernel that
      doesn't exist yet, which was the hazard worth checking.
- [ ] With `notebook_show_execution_time` on and
      `notebook_reset_execution_time_on_run_all` ON: run some cells
      individually, note the tally, then Run All — it restarts from zero and
      ends as the cost of that pass.
- [ ] Same with the new setting OFF (the default): Run All adds to the existing
      tally exactly as before.
- [ ] Run Above / Run Below / running a multi-cell selection never reset the
      tally, whichever way the setting is set. (Covered by a unit test too, but
      worth one runtime check.)
- [ ] The setting appears in Settings → REPL & Notebooks → Notebook as "Reset
      Execution Time On Run All".

## Phase 69 — Notebooks behave like text files on disk

Kind: **mixed**. Tested 2026-08-11 — most of it works; the failures became bugs
#74, #75 and #76 and are tracked there.

- [x] Loose notebook restores after a restart. FAILED 2026-08-11 — still not
      restored. Cause found and re-fixed; tracked as bug #79.
- [x] Deleting the file in Explorer strikes the tab title through. CONFIRMED
      2026-08-11.
- [ ] With `"close_on_file_delete": true`, the same deletion closes the notebook
      tab when it has no unsaved changes; with unsaved changes it stays open and
      closing it prompts. (Not reported on — the setting is off by default, so
      it needs turning on first.)
- [x] Unsaved changes to a saved notebook survive a quit. CONFIRMED 2026-08-11.
- [x] Saving then quitting gives back the SAVED version, not the older unsaved
      copy. CONFIRMED 2026-08-11 — this was the stale-content trap.
- [x] Conflict when the file was edited elsewhere. FAILED 2026-08-11 — the
      cached version opened with no notification at all. Filed as bug #76; the
      flag may well be set and simply invisible until you save, which is the
      first thing to check there.
- [ ] A large notebook with image outputs stays responsive while typing. Still
      untested — the DataFrames used so far don't exercise it. What matters is a
      notebook whose OUTPUTS are heavy (`df.plot()` or any matplotlib figure,
      several of them, so the file is megabytes of base64), then typing in a
      cell with unsaved changes pending. The encode now runs for every dirty
      notebook, not just untitled ones.
- [x] Not regressed: untitled notebooks still restore with their cells.
      CONFIRMED 2026-08-11 — though they came back looking clean, which is bug
      #75.
- [x] A blank untitled notebook does NOT restore. Confirmed 2026-08-11 and
      explicitly accepted by the user as not an issue: nothing is stored for it
      because there is nothing worth storing.

Known and deliberate (user decision 2026-08-11): a notebook deleted BETWEEN
sessions restores blank with no strikethrough, because generic session restore
never marks a missing file as deleted. `.md` behaves the same way. Note this is
DIFFERENT from bug #74, where the tab didn't come back at all.

## Phase 67 — Page-wise follow mode

Kind: **new feature** (a SECOND follow mode; the existing one is untouched and
still the default). Once it is confirmed present and basically working, any
refinement becomes a new backlog/bug item rather than reopening this.

Turn it on with `"repl": { "notebook_follow_mode": "page" }` in settings (or
Settings → REPL & Notebooks → Notebook → Follow Mode), then switch
"Follow Running Cell" on in the notebook's control sidebar. Every test below
needs BOTH.

- [ ] With the setting left at its default (`minimal`) follow mode behaves
      exactly as before — each running cell re-pinned near the top.
- [x] In `page` mode with a notebook that fits on screen: Run All never moves
      the viewport, and the selection walks down the cells. CONFIRMED
      2026-08-11.
- [ ] With a longer notebook: the viewport holds still while execution walks
      down the cells that are on screen, then jumps a whole page when execution
      passes the fold — the newly-reached cell becomes the TOP of the viewport,
      and it holds still again for that page.
- [ ] The last jump stops with the final cell visible instead of scrolling the
      tail of the notebook up into blank space.
- [ ] A cell taller than the viewport pins its top and overflows (no attempt to
      fit it), and execution carries on normally afterwards.
- [ ] Clicking into a cell to edit during a run turns Follow Running Cell OFF —
      the sidebar toggle visibly flips — and the selection stops moving, so
      your cursor is left alone. Turning it back on jumps to the running cell.
- [ ] Worth a look while testing (the user's own prediction, phase 67 design):
      because each running cell sits at or above the fold with room below it,
      its status footer and the start of its output should usually be on
      screen — except for the last cell on a page and cells taller than the
      viewport. If that holds, the deferred "anchor on the status footer"
      backlog item is largely covered; if it doesn't, say so.
