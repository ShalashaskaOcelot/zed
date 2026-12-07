# Bugs

Status values: `open` | `fix attempted - untested` | `fixed - confirmed`.
Never attempt a further fix while a bug is `fix attempted - untested`.
When `fixed - confirmed`, add a one-line entry to `CHANGELOG.md` and DELETE the
bug's entry here (there is no archive dir; the CHANGELOG + commit is the record).

---

## 9. Notebook never reports itself dirty

- **Status:** open
- **Symptom:** (found in code review) Structural/metadata changes (add/move
  cells, outputs) don't mark the notebook modified, so closing may not
  prompt to save.
- **Analysis:** `NotebookItem::is_dirty` (the ProjectItem impl) is hardcoded
  `false` with a TODO (`notebook_ui.rs:1921-1924`). NOTE (phase 4): the
  workspace `Item::is_dirty` for `NotebookEditor` (`notebook_ui.rs:2200`)
  already returns `has_structural_changes() || has_content_changes()`, so
  cell add/delete/move/convert and edits DO mark the tab dirty and prompt on
  close. The remaining `NotebookItem::is_dirty` stub may be dead/irrelevant —
  confirm whether anything consults it before "fixing" it.
- **Fix attempted:** none
- **Tested:** n/a

## 12. "Clear all outputs" sometimes needed several presses

- **Status:** open (not reproduced)
- **Symptom:** (user 2026-07-08) One instance where "Clear all outputs" had to
  be pressed ~5 times before it worked. Not reproducible so far.
- **Analysis:** none yet. Low-priority note; investigate only if it recurs.
- **Fix attempted:** none
- **Tested:** n/a

## 15. Notebook keyboard shortcuts get stuck (focus/mode desync)

- **Status:** fix attempted - untested
- **Symptom:** (user 2026-07-08) Intermittently, command-mode shortcuts
  (delete, add, convert, copy/paste, undo) stop firing. In the stuck state
  there is NO cursor and NO characters appear (so it is NOT edit mode), and
  pressing Escape does not recover it. Recovery required selecting another
  cell, pressing Escape, navigating back, then the shortcut worked. Also seen:
  `b` sometimes doesn't even select/focus the new cell (stays on the old one),
  other times it does. So it's a focus/mode desync, not a specific action bug —
  it's very likely the underlying cause of the "undo/copy/paste not working"
  reports too (the `z`/`c`/`v` keys simply don't dispatch when stuck).
- **Analysis:** command-mode keybindings require BOTH `notebook_mode == command`
  AND the notebook (or a descendant) focused. These can desync: `select_cell_by_id`
  sets `Edit` on any editor focus, and focus can be lost entirely (e.g. after
  clicking toolbar buttons / popovers) with nothing bringing it back — Escape
  is only bound in the notebook contexts, so if focus is fully off the notebook
  it can't recover. Needs runtime debugging to pin the exact focus-loss
  trigger(s).
- **Fix attempted (2026-07-08), partial/mitigations:**
  1. `cx.on_focus` on the notebook root handle → force `notebook_mode = Command`
     whenever the notebook itself gains focus, keeping mode synced to focus.
  2. `a`/`b`/+ now stay in command mode (bug #13) so adding a cell no longer
     drops you into edit unexpectedly.
  3. Bound Escape → `EnterCommandMode` in the base `NotebookEditor` context
     (not just edit mode) as a recovery path — works whenever the notebook is
     still in the focus chain.
  These may not fully fix the "focus fully lost" case (where nothing in the
  notebook is focused); that likely needs returning focus to the notebook after
  toolbar-button / popover interactions. Kept OPEN.
- **Update (user 2026-07-09):** "Your fix on focus seems to have worked, mark
  that down but keep it open as an ongoing observation." The on_focus mode-sync
  mitigation appears effective; keeping the bug OPEN as an ongoing observation
  in case the "focus fully lost" edge recurs. If it does, capture the exact
  action that dropped focus (the reporter wasn't sure of the trigger this time).
- **Tested:** partially — the on_focus fix seems to work; kept open as an
  ongoing observation for the rarer full-focus-loss case.

## 14. Saving overwrites external changes without warning

- **Status:** open
- **Symptom:** (user 2026-07-08) If the .ipynb changed on disk while open in
  Zed and you have unsaved notebook changes, saving from Zed silently
  overwrites the on-disk (external) changes with no warning/confirmation.
- **Analysis:** Phase 9 surfaces the conflict on the RELOAD side (a toast when
  the file changes on disk under unsaved changes) but the SAVE side
  (`Item::save`, `notebook_ui.rs`) unconditionally `fs.atomic_write`s. It needs
  a save-time conflict check: before writing, compare the on-disk content (or
  the retained buffer's `has_conflict` / mtime) against what we loaded, and if
  it changed, prompt to overwrite / cancel / diff. Requires a confirm dialog,
  so it's its own chunk of work. Data-loss risk → medium-high.
- **Fix attempted (2026-07-11, phase 14):** a `disk_changed_externally` flag is
  set when the external-change conflict is detected (the phase-9 toast path);
  while set, `Item::save` shows an Overwrite/Cancel prompt and only writes on
  Overwrite. Flag clears on reload or confirmed overwrite. A Reload button on
  the conflict toast + a "Reload Notebook" command were added alongside.
- **Tested:** no — needs user confirmation (see phase 14 checklist)

## 16. Queued cell output misrouted when a run spans kernel selection/launch

- **Status:** open (needs runtime instrumentation)
- **Symptom:** (user 2026-07-10) With no kernel selected, the user ran cells 1
  and 2 (which brought up the kernel picker), selected a kernel, then ran cell
  3. Cells 1 and 2 ran, cell 2 errored — but cell 2's error output appeared in
  **cell 3's** output area, not cell 2's. Does NOT reproduce when the kernel is
  already selected before running; only when the queued cells straddle the
  kernel selection/launch boundary. User's hunch: "3 was queued before 1 had
  completed."
- **Analysis so far (what has been RULED OUT):**
  - Routing is by `parent_header.msg_id → execution_requests[msg_id] → cell`
    (`notebook_ui.rs` `route`), and each `ExecuteRequest.into()` gets a UNIQUE
    `msg_id` (jupyter-protocol `JupyterMessage::new` → `Uuid::new_v4()`), so a
    simple msg_id collision is not the cause.
  - The queued-cell flush (`launch_kernel` ready branch:
    `for cell_id in take(pending_executions) { execute_cell(cell_id) }`) sends
    in order and records `execution_requests.insert(msg_id, cell_id)` per
    iteration, so the recorded mapping looks correct on paper.
  - `promote_awaiting_cells` preserves order; the manually-run cell 3 is
    appended after, so the drain order is [1, 2, 3].
  - Not the batch/`run_queue` path (these were individual runs, so
    `active_run_cell` is None).
  - NOTE anomaly: `JupyterMessage::new` also generates a fresh `session` id PER
    message when there is no parent, so every execute request uses a DIFFERENT
    session. Unusual (normally one session per client); shouldn't cross-wire by
    msg_id, but worth checking whether iopub attribution is affected.
- **Leading remaining hypotheses:** (a) a race between `route()` handling
  incoming iopub messages and `execution_requests` being mutated during the
  rapid back-to-back flush; (b) the kernel attaching the wrong parent under the
  per-message-session quirk; (c) a display/index issue where the output lands
  on the cell at a stale index. Needs targeted logging of the actual
  `msg_id ↔ cell_id` map and the misrouted error's `parent_header` at runtime.
- **Fix attempted:** none directly (the obvious cause is ruled out; a
  speculative fix would be premature). HOWEVER, phase 17 (2026-07-11) made two
  changes to the same span-kernel-selection path that plausibly resolve or at
  least reshape this: (1) the focus-grab that dismissed the kernel picker and
  DROPPED awaiting cells is gone — cells queued before/after selection now
  survive in order; (2) outputs are now cleared and attributed at each cell's
  own `execute_input`, so an output can no longer land on a cell whose state
  was stale from the queue-time clear. Debug logging was added around
  promote/dismiss/flush (`log::debug`, scope `repl`) to capture the queue
  contents if it recurs.
- **Tested:** no — re-test the original repro (queue 2 cells pre-selection,
  1 post, second cell errors) after phase 17 lands.

## 17. One-off shift-enter focus jump on a brand-new notebook

- **Status:** open (not reproduced)
- **Symptom:** (user 2026-07-11) On the FIRST run in a freshly-created notebook:
  added an import line to the first cell, pressed shift-enter to execute. It
  advanced down, created a new cell (expected, since it was the last cell), then
  jumped focus BACK to the first cell. Could not recreate; a second attempt
  behaved normally.
- **Analysis:** likely a focus/selection race specific to the just-created
  single-cell notebook — `run_and_advance`'s last-cell branch does
  `add_code_block` (which selects the new cell in command mode via
  `add_code_cell_at` → `enter_command_mode`) and then `enter_command_mode`
  again; combined with the async execute/notify and the `cx.on_focus` mode-sync
  handler, selection may momentarily bounce. Overlaps with the phase-11 /
  bug #15 focus work. Watch for recurrence; capture the cell count and whether
  a kernel was attached if it happens again.
- **Fix attempted:** none
- **Tested:** n/a

## 18. Executing a notebook doesn't mark it dirty (external save discards runs)

- **Status:** open
- **Symptom:** (user 2026-07-11) Opened the same .ipynb in Zed and VS Code.
  In Zed, executed the first 3 cells but did NOT change any cell content. Edited
  the file in VS Code and saved. Zed auto-reloaded and LOST the execution
  state, because with no content edits Zed didn't consider itself dirty and so
  treated the disk version as authoritative. A notebook whose execution
  outputs / counts have changed should count as modified (VS Code stores
  execution metadata in the JSON, so the in-memory and on-disk versions do
  differ).
- **Analysis:** `is_dirty` = `has_structural_changes() || has_content_changes()`
  — neither accounts for outputs / execution_count having changed since load.
  The external-change handler (`handle_external_change`) auto-reloads when not
  dirty. Relates to phase 14 (save-conflict) and phase 9 (reload).
- **Fix attempted (2026-07-11):** new `execution_state_changed` flag on the
  notebook, OR'd into `Item::is_dirty`. Set whenever execution state mutates:
  submitting/queueing a run, kernel messages routed to a cell (outputs /
  counts), clear-cell-outputs, clear-all-outputs, and the restart counter
  reset. Cleared by `mark_as_saved` (save persists the state) and
  `reload_cells_from_notebook` (state now matches disk). Result: an
  executed-but-unedited notebook counts as dirty → an external save now shows
  the conflict toast instead of silently auto-reloading over the run results,
  and the tab dirty-dot/save-prompt reflect execution state too.
- **Refined (same day, from self-review before user testing):** (1) the flag
  is only set for kernel messages that change savable content (stream/display/
  result/input/error) — Status busy/idle broadcasts no longer re-dirty a
  just-saved notebook; (2) new `last_saved_disk_text` records exactly what we
  last wrote/loaded, and `handle_external_change` recognizes our OWN save by
  comparing against it BEFORE the dirty check — otherwise saving during a
  long-running cell (outputs arriving between the write and the file-watcher
  event) raised a spurious conflict toast for our own save.
- **Tested:** dirty tracking CONFIRMED by user 2026-07-11 (bug fixed). One
  follow-up defect noted → see bug #19 (an Overwrite save didn't dismiss the
  conflict toast). Otherwise confirmed.

## 27. One-off "changed on disk" toast on save (post-#21 fix)

- **Status:** open (not reproduced)
- **Symptom:** (user 2026-07-14) With the notebook open ONLY in Zed, one save
  raised the "notebook changed on disk — reload or overwrite" toast. Closing
  and reopening Zed cleared it and it did not recur. No other info available.
- **Analysis:** none yet. Bug #21's content-compare guard is confirmed working
  for the metadata-save repro, so this is a different (or racier) path — e.g.
  outputs arriving between serialize and the watcher event making the
  in-memory notebook genuinely differ from the just-written disk state, which
  would fail the value-equality guard and hit the is_dirty branch. WATCH ITEM:
  if it recurs, capture what was running/dirty at the time of save.
- **Fix attempted:** none
- **Tested:** n/a

## 29. Notebook kernel matching never works for WSL-authored notebooks

- **Status:** open (low priority; pre-existing, surfaced by the phase-25 review)
- **Symptom:** (adversarial code review, 2026-07-14) A notebook authored in
  JupyterLab inside WSL saves `metadata.kernelspec.name = "python3"`, but the
  saved-kernel matching (both `remembered_kernel_spec`'s fallback from phase 6
  and phase 25's pre-selection) can never match the WSL kernel — and a
  same-named Windows-local kernel can silently steal the match instead.
- **Analysis:** `KernelSpecification::name()` (`kernels/mod.rs`) returns the
  DISPLAY name (e.g. "Python 3 (ipykernel)") for the `WslRemote` variant only;
  every other variant returns the real kernelspec name. So `"python3"` never
  equals the WSL spec's `name()`. Notebooks round-trip fine WITHIN Zed (we
  write `spec.name()` back into the metadata on launch), but externally-authored
  WSL notebooks miss, and a Windows-local kernel dir named `python3` matches
  first. Fix direction: make `WslRemote`'s `name()` return the kernelspec dir
  name like the other variants — but audit the display sites first (labels use
  `name()` too), or match on both name fields.
- **Fix attempted:** none
- **Tested:** n/a

## 34. The same notebook file can end up open in multiple tabs

- **Status:** fix attempted - untested (plausible cause found by inspection;
  original trigger was never reproduced)
- **Symptom:** (user 2026-07-16) `Untitled.ipynb` was somehow open in THREE
  tabs at once (screenshot). Opening the file again correctly returned to one
  of the already-open tabs, and after closing two of the three the bug could
  not be recreated. Opening the same file must never create a second
  independent view of it.
- **Analysis (code inspection):** the pane's already-open dedup compares the
  incoming path's CURRENT `ProjectEntryId` against the ids each open tab
  advertises. `NotebookItem` captured its entry id ONCE at open and never
  refreshed it — but notebook save rewrites the .ipynb via `fs.atomic_write`
  (temp file + rename), which can replace the worktree entry under a NEW id.
  After such a save the open tab advertises a stale id, the next open of the
  same path resolves the new id, nothing matches, and a duplicate tab opens
  (each further save/open can repeat this → 3 tabs). Also explains why
  opening "again" dedups fine most of the time (no id churn between opens).
- **Fix attempted (2026-07-16):** `NotebookItem::entry_id` now resolves the
  entry id LIVE from the project by path (falling back to the cached id if
  the project/entry is gone), so the dedup comparison always sees the current
  id. The original trigger was never reproduced, so this is a
  best-explanation fix — treat a recurrence as this fix having failed.
- **Tested:** no — can only be soak-tested: work normally (create/save/reopen
  Untitled notebooks); if the same file never opens twice again over a few
  sessions, call it fixed.

## 41. Text/table output doesn't use the output block's full width

- **Status:** open (pre-existing; NOT a regression — never fully solved.
  Confirmed by user 2026-07-16.)
- **Symptom:** (user 2026-07-16, phase 40 round 2) The output block is now the
  cell's full width (copy/open-in-buffer controls sit at the right edge), but
  the CONTENT only reaches roughly the middle: text output "ends in the
  middle", and DataFrame/table output shows stretched columns whose cell text
  is truncated. So the box is full width but the content isn't.
- **Analysis (code inspection, 2026-07-16):** two distinct causes.
  1. TEXT (stream/plain/error → `TerminalOutput`): the display-only terminal
     grid is a FIXED size — `terminal_size()` builds it at
     `max_columns` (default 128) × `max_lines` (32); content beyond scrolls
     into history. `with_renderable_cells` reads that fixed-width grid, so the
     painted text can never exceed 128 columns regardless of how wide the box
     is (on a wide monitor 128 cols ≈ half). Phase 40 widened the CONTAINER
     (`outputs.rs` dropped the `max_width` cap for notebooks) but not the grid.
     Fix direction: size the terminal grid's COLUMN count to the output box's
     pixel width (keep rows at `max_lines` so the vertical-scroll cap is
     unchanged), resizing in the canvas prepaint where the real bounds are
     known and re-rendering once when the column count changes. Risk: alacritty
     reflow interacts with the fixed 32-row screen + scrollback; needs GUI
     iteration (can't be verified headless).
  2. TABLE (rich HTML → `TableView`, `outputs/table.rs`): columns stretch to
     fill the full width but cell text is truncated instead of shown/scrolled.
     Separate component; likely a column-measurement/`text_ellipsis` issue.
- **Fix attempted:** none yet (deliberately not a 3rd blind attempt — this is
  GUI-dependent and phase 40 already failed twice on it). Needs a focused,
  build-and-test pass with the user.
- **Tested:** n/a

## 42. Output text selection isn't cleared when clicking into another cell to edit

- **Status:** open (phase 37 follow-up; minor)
- **Symptom:** (user 2026-07-16) After drag-selecting output text, clicking
  another cell in COMMAND mode (its gutter/border) or empty space DOES clear
  the highlight, but clicking directly into another cell to enter EDIT mode
  leaves the previous output's selection highlighted.
- **Analysis:** the deselect is driven by a window-level mousedown handler on
  each output (`outputs/plain.rs`): a click outside the output's bounds while
  it has a selection clears it. Clicking into another cell's editor is outside
  those bounds, so it should hit that branch — but the editor likely consumes
  the mousedown (capture/stop-propagation) before the global bubble handler
  runs, or the ensuing focus/edit-mode re-render drops the handler first.
  Needs GUI debugging to confirm which. Cosmetic only (copy/cut still correct;
  the stale highlight clears on the next click).
- **Fix attempted:** none
- **Tested:** n/a

## 43. Embedded (non-notebook) terminal text is too large

- **Status:** open (needs the user to pin when it changed)
- **Symptom:** (user 2026-07-16) The built-in Zed terminal (e.g. the pwsh
  panel, screenshot) started rendering with very large text "a few commits
  ago". User prefers small terminal text. This is the EMBEDDED terminal, not
  notebook output.
- **Analysis (code inspection, 2026-07-16):** unrelated to the REPL's
  `terminal_size` (that only sizes notebook/inline-REPL output, in
  `crates/repl/`). The embedded terminal's font comes from
  `TerminalElement::rem_size` = `ThemeSettings::buffer_font_size * 1.125`
  (a fixed UI-scale factor, `terminal_view/src/terminal_element.rs:839-857`),
  unless overridden by the `terminal.font_size` setting
  (`terminal/src/terminal_settings.rs`). NOTE: the fork's own history since
  the 2026-07-08 fork point does NOT touch `crates/terminal_view`, terminal
  font handling, or the font-settings defaults (`git log 950ec7943f..HEAD`
  over those paths shows only phase 37's unrelated `clear_selection`), so
  this most likely arrived via an upstream sync or a `buffer_font_size` /
  theme / zoom change rather than fork work.
- **Workaround (shared with user):** set an explicit size in settings.json,
  e.g. `"terminal": { "font_size": 12 }`, or lower `buffer_font_size`
  (the terminal scales off it when `terminal.font_size` is unset).
- **Next step:** have the user note the rough commit/date it changed (or
  whether it followed an upstream merge / settings edit) so the cause can be
  bisected; confirm whether `terminal.font_size` is set in their config.
- **Fix attempted:** none
- **Tested:** n/a

## 44. Rust (evcxr) kernel stuck Busy on a second "Run All" — all cells left Pending

- **Status:** open (needs a rust kernel + runtime instrumentation to confirm)
- **Symptom:** (user 2026-07-16, seen on TWO devices) Using the evcxr Rust
  kernel (NOT python): run the whole notebook to completion, then — without
  restarting the kernel — hit Run All again. The kernel goes/stays "Busy" and
  every cell just sits Pending; nothing executes. Restarting the Rust kernel
  fixes it, but that wipes all kernel state. Not reported with ipykernel.
- **Analysis (hypothesis, code inspection):** the batch runner
  (`advance_run_queue`, `notebook_ui.rs`) submits the next cell only once the
  current cell's `ExecuteReply` arrives and `active_run_cell` is cleared (in
  `route`); `advance_run_queue` early-returns while `active_run_cell.is_some()`.
  If evcxr's status/reply messages differ from ipykernel's — e.g. the last
  cell of the first batch never yields a clean `ExecuteReply` / `status: idle`
  that Zed recognises — then after the first Run All completes, `active_run_cell`
  (and/or the kernel's `execution_state`, which drives the "Busy" indicator)
  is left stuck. The second Run All then queues everything but
  `advance_run_queue` never advances (active cell still "set"), so all cells
  stay Pending and the strip shows Busy. evcxr is known to diverge from the
  ipykernel status/heartbeat conventions, which fits the rust-only report.
- **Investigation needed:** with a rust kernel, log the shell `ExecuteReply`
  and iopub `status` (busy/idle) `parent_header.msg_id`s across a full Run All,
  and check `active_run_cell` / `execution_state` after it "completes". Confirm
  whether evcxr sends idle/reply for the final cell and whether Zed clears
  `active_run_cell`. Likely fix: make batch/kernel-idle detection robust to a
  missing/late final reply (e.g. clear `active_run_cell` on `status: idle` as a
  fallback, or reconcile the queue when the kernel returns to idle).
- **Fix attempted:** none
- **Tested:** n/a

## 49. Files opened/saved outside the workspace aren't removed from the panel when deleted externally

- **Status:** open (low priority — user-facing symptom resolved by phase 53;
  only a latent watching gap remains)
- **Symptom:** (user 2026-07-21) A notebook saved outside the workspace shows as
  a standalone root in the panel (see phase for the "don't add external saves to
  the workspace" change). Deleting that file from the OS file manager does not
  remove it from Zed's panel: one entry got renamed to the Windows Recycle Bin
  artifact `$RVIBBRG.ipynb` (a rename event was seen) and another
  (`test2.ipynb`) just stayed. Files INSIDE the workspace disappear from the
  panel immediately on external delete.
- **Analysis (hypothesis):** these external files live in single-file worktrees.
  Single-file-worktree file-watching / entry-removal appears not to handle
  deletion (or a Recycle-Bin rename) the way a normal directory worktree does.
  Likely shared Zed behavior, not notebook-specific. Needs investigation of
  single-file worktree fs-event handling in `crates/worktree`. May become moot
  for the notebook flow once external saves no longer create visible worktrees
  (the Zed-wide behavior change), but the underlying watching gap is separate.
- **Update (post phase 53):** the reported SYMPTOM is resolved — external saves
  no longer add a visible single-file-worktree root to the panel, and
  externally-OPENED files were always in an INVISIBLE worktree (not shown in the
  panel), so there is no longer a stuck panel entry to fail to remove. What
  remains is a latent gap (a single-file worktree may not react to its root file
  being deleted/renamed on disk), but it has no current user-visible symptom in
  the save/open flow. Downgraded to low priority; fix only if a concrete symptom
  reappears (would be a `crates/worktree` fs-event investigation).
- **Fix attempted:** none (symptom addressed indirectly by phase 53)
- **Tested:** n/a

## 50. Whole workspace/session lost after deleting externally-saved files

- **Status:** fix attempted - untested
- **Symptom:** (user 2026-07-21) After saving files outside the workspace (which
  were added as single-file worktree roots — see #49) and then deleting them
  externally, closing and reopening Zed restored NO session at all — the open
  workspace was lost. User couldn't test with unsaved work open. User suspects
  the stale external entries corrupted the workspace session rather than a
  phase-52 issue (phase 52 restore had been working).
- **Root cause (code inspection, high confidence):** the whole-workspace
  restore gate is all-or-nothing on path existence.
  `WorkspaceDb::all_paths_exist_with_a_directory` (`persistence.rs:2001-2014`)
  loops the workspace's serialized root paths and `return false` the moment ONE
  path's `fs.metadata` is `None` (deleted). The restore callers
  (`recent_project_workspaces_ungrouped:2044`, `last_workspace`/its helper
  `:2155`, `last_session_workspace_locations:2204`) then DROP the entire
  workspace when it returns false. The user's workspace location was
  `[rust-data-analysis (dir), Desktop/test.ipynb (file), Desktop/test2.ipynb
  (file)]` — the external files were added to the location by save-as (the
  phase-53 bug). Deleting them made one path missing → the whole workspace
  (including the real folder) was excluded from restore = total session loss.
  NOT a phase-52 issue: this gate runs on the workspace LOCATION before any item
  is deserialized, so `NotebookEditor::deserialize` is not implicated (and
  per-item deserialize errors are isolated, like the editor's). Phase 53
  (external saves no longer add roots) removes the main TRIGGER going forward,
  but the underlying all-or-nothing gate remains a robustness gap for any
  multi-root workspace where one root later disappears (e.g. an unplugged drive).
- **Fix direction (Zed-core, needs care — several callers):** instead of
  rejecting the whole workspace when a path is missing, FILTER the missing paths
  out and restore the workspace from the survivors as long as at least one
  directory remains; only skip entirely when nothing usable survives. Must
  thread the filtered path set through the callers (they currently build
  `RecentWorkspace`/`SessionWorkspace` with the full `paths`) without breaking
  workspace identity/dedup (note the existing `identity_paths` vs `paths`
  split). Add a unit test: a location with one missing file + one present dir
  restores with just the dir.
- **Fix attempted:** in `last_session_workspace_locations` (`persistence.rs`),
  replaced the all-or-nothing `paths.is_empty() || all_paths_exist_with_a_directory`
  gate with a new `existing_paths` filter: each restored session workspace keeps
  only its surviving root paths, and is ALWAYS restored (even with zero surviving
  roots, as an empty location) so its unsaved, DB-stored items are recovered
  rather than discarded with a deleted folder. Covers both facets the user
  raised: (1) a multi-root workspace with one dead root restores the survivors;
  (2) unsaved items survive even when every folder is gone. Added unit test
  `test_session_restore_drops_missing_roots_keeps_survivors`. The recent-projects
  UI list (`recent_project_workspaces_ungrouped`) intentionally still hides
  fully-dead projects; `garbage_collect_workspaces`'s 7-day deletion is mitigated
  because a restored workspace rejoins the current session (so it's not GC'd).
- **Tested:** unit test passes; runtime untested — see `awaiting_testing.md`.

## 52. Pane nav buttons (new / split / zoom) flicker at times

- **Status:** open
- **Symptom:** (user 2026-07-30, third screenshot) The pane toolbar buttons at
  the top-right — new file, split pane, zoom-in — randomly flicker/redraw at
  times while a notebook is open.
- **Analysis (hypothesis, unconfirmed):** likely re-render churn — the notebook
  emits frequent `cx.notify()` (kernel status ticks, execution-state changes,
  follow-scroll) which can drive the surrounding pane toolbar to repaint. Could
  also be pre-existing Zed behaviour unrelated to the notebook. Needs runtime
  investigation: does it flicker only during kernel activity / execution, or at
  idle too? Does it happen with a non-notebook item?
- **Fix attempted:** none
- **Tested:** n/a

## 55. Workspace venvs unavailable to notebooks opened from outside the workspace

- **Status:** open
- **Symptom:** (user 2026-07-30) With a workspace open that contains a `.venv`,
  open a notebook from OUTSIDE that workspace (e.g. dragged in from the
  Desktop). The kernel picker offers only "global" interpreters — the
  workspace's `.venv` is missing, even though that workspace is open.
- **Expected:** any venv in the currently-open workspace should be selectable
  for any open notebook, regardless of where the notebook file lives.
- **Analysis (to investigate):** kernel/toolchain discovery appears to be scoped
  to the notebook's OWN worktree. A notebook opened from outside the project
  gets its own (invisible, single-file) worktree whose root is the file's
  directory, so a `.venv` in the real project worktree is out of scope. Look at
  how `repl::kernels` enumerates Python toolchains (the `Preparing Python kernel
  for toolchain` path) and which worktree/project it queries; it likely needs to
  consider ALL visible project worktrees rather than just the notebook's.
- **Fix attempted:** none
- **Tested:** n/a

## 59. External notebooks are not restored on restart (reopen as empty "Untitled")

- **Status:** open
- **Symptom:** (user 2026-07-30) Save notebooks to a path OUTSIDE the workspace
  (e.g. the Desktop), then quit and reopen Zed. The external notebooks are NOT
  restored — instead two EMPTY "Untitled" notebooks open in their place. The
  startup log shows no attempt to load the external paths at all.
- **Analysis (hypothesis, needs confirming):** likely a direct consequence of
  phase 53. Session restore persists the workspace's VISIBLE roots; an
  out-of-project file now lives in an INVISIBLE single-file worktree, which is
  not persisted as a root. On restart the item's stored worktree id resolves to
  nothing, so the notebook deserializes with no path — i.e. an untitled
  notebook. Before phase 53 these files became visible roots, so they did come
  back (but as unwanted panel roots — the very thing phase 53 removed).
  The goal is BOTH: restored as open tabs, still not panel roots. That means the
  item's serialization must carry the ABSOLUTE PATH rather than relying on a
  worktree id that no longer survives, and restore must re-create the invisible
  worktree for it. Check `NotebookEditor`'s `SerializableItem` impl
  (`serialize`/`deserialize`, `notebook/persistence.rs`) and how the workspace
  restores items whose worktree is gone. NOTE: plain TEXT files saved outside
  the project probably have the same problem — worth testing both.
- **Fix attempted:** none
- **Tested:** n/a

## 57. Notebook scrollbar overlaps the cell's left margin gutter

- **Status:** open
- **Symptom:** (user 2026-07-30, screenshot) The cell-list scrollbar (phase 56)
  is drawn over the cell's left margin, so that margin can no longer be clicked
  to select the cell in command mode. Two related notes: (a) clicking the OTHER
  margins doesn't select the cell either (user expected it would — may be
  pre-existing/by design, confirm); (b) clicking far down the scrollbar track
  does not jump the view there the way a normal scrollbar does.
- **Analysis (to investigate):** the scrollbar is attached to the cell-list
  column, whose right edge apparently sits over the cell's margin rather than
  outside it. Either inset the list content by the scrollbar's reserved width,
  or move the scrollbar outside the cell's margin. The track-click-to-jump
  behaviour is a `ui::Scrollbars` feature (`ScrollbarStyle::Editor` reserves the
  track) — check whether the notebook's list needs a reserved track for the
  track-click hit area to exist.
- **Fix attempted:** none (user: "happy with the shape, it's just weirdly
  positioned")
- **Tested:** n/a

## 58. Kernel picker's "Creating…" row doesn't refresh when the build finishes

- **Status:** open
- **Symptom:** (user 2026-07-30, phase 49 testing) While an environment is being
  created the picker correctly shows a greyed "Creating <name>…" row. When the
  build COMPLETES, that row does not update in place — it stays as "Creating…"
  until the picker is closed and reopened, at which point the real kernel entry
  appears.
- **Analysis (to investigate):** phase 49's design intended the row to be
  replaced live ("Leaving the picker open across completion updates it
  correctly"). The picker's list is presumably built once when opened and not
  re-rendered on the notebook's completion notification. Look at how
  `KernelPickerDelegate` gets its entries and whether the notebook's
  build-completion path notifies/refreshes the open picker (vs only updating the
  notebook itself).
- **Re-confirmed (user 2026-08-06, phase 64 testing, screenshot):** still
  happening after phase 64's row restyle — the strip shows the new env as
  "Idle" (built, running) while the open picker's row still reads "Creating
  environment…". Phase 64 deliberately only touched the row's LOOK, so this is
  unchanged, not a regression. Note the picker DOES now rebuild its entries when
  `ReplStore` updates (bug #20's observer) — so the likely gap is that finishing
  a build updates the NOTEBOOK's `creating_kernel_name` without the open
  picker's captured `creating` value being refreshed, since that value is
  passed into the delegate at build time and re-injected on every rebuild
  (`build_entries_with_creating`). Start there.
- **Fix attempted:** none
- **Tested:** n/a

## 64. `f8` / `shift-f8` cell-error navigation appears to do nothing

- **Status:** fix attempted - untested
- **Symptom:** (user 2026-08-06, testing phase 60) The failure indicator and
  its click-to-jump work, but pressing `f8` / `shift-f8` "doesn't appear to do
  anything". (User caveat: "I don't know that it's necessary anyway" — the
  clickable indicator covers the common case, so this is low priority.)
- **Analysis:** two independent causes, both plausible for what was seen.
  1. **Edit mode shadows the binding.** Phase 60 bound `f8`/`shift-f8` in the
     `NotebookEditor` context only
     (`assets/keymaps/default-{linux,macos}.json`). With the cursor inside a
     cell the focus path is `NotebookEditor > NotebookCellEditor > Editor`, and
     the stock `Editor` bindings `editor::GoToDiagnostic` /
     `GoToPreviousDiagnostic` match at the deeper `Editor` node, so they win —
     the notebook actions never fire. Only command mode (focus on the notebook
     itself) ever reached them.
  2. **A single failure is a visual no-op.** `next_failed_index` wraps, so with
     exactly ONE failed cell that is already selected — which is precisely the
     state after clicking the "1 cell failed" button — both directions resolve
     back to that same cell and re-reveal it, i.e. nothing moves. Correct, but
     indistinguishable from "the key does nothing".
- **Fix attempted (2026-08-06):** bound `f8`/`shift-f8` in the
  `NotebookEditor > NotebookCellEditor > Editor` context too, so they override
  the editor's diagnostic navigation inside notebook cells and work in edit
  mode as well as command mode (same override pattern the existing `up`/`down`
  cross-cell bindings use there). Cause 2 is by design and left alone.
- **Tested (user 2026-08-11): FAILED.** With two cells deliberately failed the
  strip correctly reads "2 cells failed", but `f8` / `shift-f8` still do not
  move between them. The previous fix (binding them in the base
  `NotebookEditor` context so they work from edit mode) was therefore not the
  whole story — or not the story at all. Next step is to establish whether the
  action DISPATCHES at all (log in `next_error`/`previous_error`) before
  changing any more bindings; if it dispatches, the fault is in
  `next_failed_index`/`reveal_error_cell`, not in the keymap.
- **Priority note (user 2026-08-11):** low. Getting two failed cells at once is
  artificial — a batch run stops at the first failure, so more than one failure
  only happens if you run failing cells individually on purpose. Worth fixing
  for correctness, not worth prioritising.


## 65. Follow mode lands mid-cell on a very long cell

- **Status:** open (not yet diagnosed — do NOT attempt a fix on a guess)
- **Symptom:** (user 2026-08-06) With follow-running-cell on, a Run All mostly
  follows correctly, but on one PARTICULARLY LONG cell the viewport ended up in
  the MIDDLE of the cell — neither its top nor its bottom/status footer
  visible. ~90% of cells were framed correctly.
- **Note on what follow mode actually does:** it pins the running cell near the
  TOP of the viewport (`follow_scroll_to` → `ListState::scroll_to_item_near_top`
  with a viewport-scaled margin; phase 51 moved it there deliberately). It does
  NOT anchor on the cell's bottom or its status footer — that idea is the
  DEFERRED backlog item "Alternative follow running cell modes"; the
  bottom-aligned reveal belongs to Go-to-error (phase 60). So "landed
  mid-cell" is wrong against the top-pinning behaviour too, whichever framing
  we eventually choose.
- **Leading hypothesis (unverified):** the same unmeasured-height problem as
  bug #45 and the scrollbar backlog item. `scroll_to_item_near_top` walks
  BACKWARDS from the target while the accumulated height stays under `margin`,
  to include a little preceding context. An unmeasured item contributes
  `px(0.)` to the height tree, so during a Run All down a large notebook the
  walk can pass over several zero-height neighbours and anchor much further up
  (or, once those items are measured on the next layout, the anchor that was
  chosen no longer means what it meant) — leaving the viewport somewhere other
  than the running cell's top. A long cell is the most likely to expose it
  because its own growth (streaming output) re-measures the tree mid-scroll.
- **What would pin it down (ask the user for this before fixing):** does it
  still happen if the notebook is scrolled top-to-bottom ONCE first (so every
  cell is measured) and then Run All is used? If it stops reproducing, it is
  the unmeasured-height cause; if it still happens on a fully measured
  notebook, the anchor arithmetic itself is wrong for cells taller than the
  viewport.
- **Fix attempted:** none
- **Tested:** n/a

## 69. Column titles wrap their last character

- **Status:** fix attempted - untested
- **Symptom:** (user 2026-08-06, re-confirmed with screenshots 2026-08-11) A
  DataFrame column title wraps its final character onto a second line —
  `Column_number_10` renders as `Column_number_1` + `0` while the
  one-character-shorter `Column_number_9` beside it fits fine. Happens at any
  table width, including one with room to spare.
- **First fix attempt (2026-08-06) — WRONG LAYER, kept anyway:** headers render
  SEMIBOLD but every column was measured at regular weight, so each was a few
  pixels short of its own title. Measuring headers semibold is correct and is
  still in place, but it was not the cause — the second screenshot shows the
  wrap surviving it.
- **Actual cause (2026-08-11):** the table renders at a DIFFERENT FONT SIZE from
  the one it measures with. `TableView::new` measures every column with
  `ThemeSettings::buffer_font_size`, but the rendered table only sets the
  buffer font FAMILY (`ui`'s `font_buffer` sets `font_family` and nothing else,
  `typography.rs:13`) — the size stayed whatever the surrounding output block
  gave it. Every glyph then rendered a fraction wider than it was measured, and
  the error accumulates with the length of the string: invisible on a 15-
  character title, just past the ~6px of padding slack on a 16-character one.
  That is exactly the observed 9-vs-10 threshold.
- **Fix attempted (2026-08-11):** pin the rendered text size to the measured one
  (`.text_size(buffer_font_size)` alongside `.font_buffer(cx)`), so measurement
  and rendering agree by construction.
- **Tested:** no — needs user confirmation.


## 71. A cell being edited stops accepting input when scrolled out of view

- **Status:** open (not diagnosed — do NOT guess a fix)
- **Symptom:** (user 2026-08-06) With a cell in EDIT mode, scroll the notebook
  so that cell leaves the viewport (e.g. to check a variable name further up).
  Typing does nothing, and command keybindings don't work either. The cell
  cannot be run. Scrolling it back into view restores everything. Does NOT
  happen in command mode.
- **Analysis:** almost certainly the cell list's virtualization. `list()` only
  renders items near the viewport, so a scrolled-away cell's editor element
  stops being painted; gpui drops focus for an element that is no longer in the
  tree, which takes the keyboard with it. The notebook's own key context is
  still mounted, which is why command mode is unaffected — its bindings live on
  the notebook, while edit-mode input needs the cell EDITOR to hold focus.
  Needs confirming against how `list` handles focused-but-unrendered items
  before choosing between: keeping the focused cell rendered (an "always render
  the focused item" exception in the list), restoring focus when it scrolls
  back, or refusing to let the viewport leave the edited cell.
- **Fix attempted:** none
- **Tested:** n/a

## 73. "Failed to trash" toast after a successful delete

- **Status:** open
- **Symptom:** (user 2026-08-11, screenshot, Windows) Deleting a file from the
  project panel works — the file goes to the Recycle Bin and leaves the tree —
  but a red toast says "Failed to trash 1 of 1 file."
- **Repro CONFIRMED by the user on Windows, 2026-08-11.** The analysis below is
  still code inspection — this container is headless Linux with no desktop
  trash — but the symptom is confirmed, so the Windows branch is the one to
  fix. Still unknown, and worth noting next time it happens: whether it fires
  for EVERY file or only some (that separates a failing metadata lookup from an
  item that never reached the bin). the deletion genuinely
  succeeded; the error is about UNDO METADATA, not about deleting.
  - `Fs::trash` (`fs/src/fs.rs:801`) calls `trash::delete_with_info`, which
    demands the backend describe WHERE in the bin the file landed so the panel
    can offer undo (the fork-visible `TrashedEntry` / `Change::Trashed` path).
  - On Windows (`trash-rs` `windows.rs:40-108`) the item IDs are collected by a
    `PostDeleteItem` sink, then each is looked up with `get_trash_item_by_id`
    AFTER `PerformOperations` — and **a failed lookup is only `warn!`ed and
    skipped**. If the list ends up empty, `delete_with_info` (`lib.rs:118-122`)
    returns `Err("delete_with_info did not return trash item information")`,
    with the file already in the Recycle Bin.
  - Linux has the same hole for a file not on the home-trash mount
    (`freedesktop.rs:67-80`: `item` stays `None`, nothing is pushed).
  - `ProjectPanel::resolve_delete_entry` (`project_panel.rs:2086-2098`) maps any
    `Err` to `DeleteEntryOutcome::Failed`, which raises the toast
    (`show_remove_failure_toast`, `:2711`).
- **Fix direction (not yet attempted):** trashing and describing-the-trashed-
  thing are separate outcomes. Have `Fs::trash` return
  `Result<Option<TrashedEntry>>` — `Ok(None)` meaning "trashed, but we cannot
  describe it, so no undo entry for this one" — and treat that as success in the
  panel. Only a genuine `Err` should count as a failure. Check the other
  `Fs::trash` callers (`git_ui/src/git_panel.rs:1906` and `:2107`) at the same
  time. Note this is upstream code in `fs.rs`, so keep the change minimal.
- **Fix attempted:** none
- **Tested:** n/a

## 74. A notebook deleted while Zed is closed doesn't restore at all

- **Status:** fix attempted - untested
- **Symptom:** (user 2026-08-11, testing phase 69) Dirty a notebook, quit Zed —
  the unsaved changes are stored — then delete the file from disk and reopen
  Zed. The notebook does not come back at all: no tab, and the unsaved changes
  it was holding are gone. Expected (matching a text file) is that it restores
  with the cached content.
- **Analysis (2026-08-11):** nothing to do with the deletion path — with the
  file gone, `NotebookItem::try_open` fails before it can build anything.
  `Project::open_buffer` deliberately returns an EMPTY buffer for a path with no
  entry (`buffer_store.rs:665`, `DiskState::New`), so the notebook parses fine;
  but `try_open` then did
  `project.entry_for_path(&path, cx).map(|e| e.id).context("Entry not found")?`
  and a deleted file has no worktree entry, so the whole open errored. Session
  restore's per-item `log_err` (`persistence/model.rs:388`) swallowed it and
  dropped the tab.
- **Fix attempted (2026-08-11):** the entry id is now optional, which it already
  was in `NotebookItem` — it is only a FALLBACK for `entry_id()`, which
  re-resolves from the path on every call (bug #34). Nothing needed it to be
  present at open time.
- **Tested:** no — needs user confirmation.

## 76. Restoring unsaved changes over a file edited elsewhere says nothing

- **Status:** open
- **Symptom:** (user 2026-08-11, testing phase 69) Dirty a notebook in Zed, quit
  Zed, edit the same file in another editor and save, then reopen Zed. The
  cached unsaved version opens with no notification at all — nothing says the
  file on disk has moved on underneath it.
- **Analysis (2026-08-11):** phase 69 stores the file's `mtime` and, on restore,
  sets `disk_changed_externally` when disk no longer matches it
  (`restore_unsaved_notebook`) — pinned by
  `test_restored_unsaved_notebook_flags_a_stale_base`. But that flag is only
  ever SURFACED at save time (bug #14's Overwrite/Cancel prompt); nothing tells
  the user at restore. So the reported symptom is consistent with the mechanism
  working correctly and simply being invisible until you try to save.
  **Unresolved, and the thing to check first:** save the restored notebook and
  see whether the Overwrite/Cancel prompt appears. If it does, this is purely a
  missing notification (show the existing conflict toast at restore time). If it
  does not, the mtime comparison itself is failing on a real restore and the
  unit test is passing for a case that doesn't occur — likely the stored mtime
  is `None` because the notebook's buffer had no `saved_mtime` when serialized.
- **Fix attempted:** none — the two causes need different fixes and the check
  above separates them.
- **Tested:** n/a

## 77. Page-wise follow loses the running cell once outputs appear

- **Status:** fix attempted - untested
- **Symptom:** (user 2026-08-11, testing phase 67) With
  `notebook_follow_mode: "page"`, a notebook of plain `time.sleep(1)` cells
  follows perfectly. Add cells that produce OUTPUT (a DataFrame display) and the
  running cell drifts out of the viewport: it was inside the page when the page
  was chosen, then the cells above it grew as their output arrived and pushed it
  off the bottom. `minimal` mode is unaffected.
- **Analysis (2026-08-11):** the user's own diagnosis is right and the cause is
  structural. `follow_reveal` decided where the page should sit ONCE, when a
  cell started running, from the heights measured at that moment — and the
  output that will grow the cells above does not exist yet. Nothing can be
  predicted at run start, so a one-shot decision cannot be correct. (The index
  anchor keeps the page's TOP stable while items above it grow, which is why
  the page itself doesn't drift; what drifts is everything below the growing
  cell, including the cell being followed.)
- **Fix attempted (2026-08-11):** the page is now re-checked every frame
  (`maintain_page_follow`, called from `cell_list` so it reads the heights the
  last layout measured) rather than once per cell. `follow_reveal` in page mode
  now only moves the selection. The visibility test also gained a case for a
  cell TALLER than the viewport — any part visible counts — so a tall running
  cell can't drag the viewport back to its top every frame and stop you
  scrolling through its own output.
- **Known trade-off to watch for when testing:** because the check now runs
  continuously, scrolling the running cell completely off screen DURING a run
  will pull the view back. Scrolling while it stays partly on screen is fine.
  Say so if that reads as fighting you — the alternative is to suppress the
  correction after a manual scroll, which needs a scroll-origin signal.
- **Tested:** no — needs user confirmation.

## 78. Three-digit execution counts wrap in the cell gutter

- **Status:** fix attempted - untested
- **Symptom:** (user 2026-08-11, screenshot) An execution count of 100 or more
  renders as `[169` with the closing bracket wrapped onto a second line.
- **Analysis:** the gutter's control column is `GUTTER_WIDTH - 7` = 23px wide
  and the text wraps to fit it. `[169]` needs roughly 26px at `text_xs`.
- **Fix attempted (2026-08-11):** `GUTTER_WIDTH` 30 → 38 (so the column is 31px)
  and the count no longer wraps. Four digits will still not fit; the user
  explicitly accepted that rather than push every cell's content further right.
- **Tested:** no — needs user confirmation.

## 81. `d d` does not delete a cell

- **Status:** open (under investigation)
- **Symptom:** (user 2026-08-12) In command mode, `d d` does nothing. Ruled out
  by the user: the keyboard itself (delete works in File Explorer) and the
  notebook context generally — `b`, `shift-enter`, `ctrl-enter`, `enter` and
  `esc` all work, so the notebook is focused and `notebook_mode == command` is
  active.
- **Analysis so far (code inspection 2026-08-12, cause NOT yet established):**
  the binding and the handler both exist and both look right —
  `"d d": "notebook::DeleteCell"` in the command-mode context of every keymap,
  the action is registered
  (`.on_action(cx.listener(|this, action, window, cx| this.delete_cell(...)))`),
  and `delete_cell` itself is reached by other routes (the cell toolbar's Delete
  and the `More options` menu entry both call it directly). No single-`d`
  binding exists anywhere in the keymaps to swallow the first keystroke.
  What is distinctive about the ones that fail: `d d` is a CHORD, and every
  binding the user confirmed working is a single key. `i i`
  (`notebook::InterruptKernel`) is the only other chord in the notebook keymap.
- **Diagnostic to run first:** does `i i` interrupt a running kernel? If it also
  does nothing, the fault is chord dispatch in this context (and the fix is
  likely a keymap/context question, not a notebook one). If `i i` works, the
  fault is specific to `DeleteCell` and the handler path is where to look —
  note `delete_cell` returns early when `effective_selection()` is empty, which
  would look exactly like "nothing happened".
- **Fix attempted:** none — the two branches above need different fixes.
- **Tested:** n/a

## 82. Windows build cannot bundle conpty.dll / OpenConsole.exe

- **Status:** open (upstream's code, not the fork's; low impact)
- **Symptom:** (user 2026-11-23, first Windows build after the upstream merge)
  `cargo build --release` prints two warnings and carries on:
  `Failed to copy conpty.dll from ...\out\conpty\runtimes/win-x64/native/conpty.dll:
  The system cannot find the path specified. (os error 3)`, and the same for
  `OpenConsole.exe`. Zed compiles and runs.
- **Impact:** NOT fatal and not a merge defect. `check_for_conpty_dll`
  (`crates/zed/src/main.rs:2533`) tries `LoadLibraryW("conpty.dll")` at startup
  and, when it fails, logs "Failed to load conpty.dll. Terminal will work with
  reduced functionality." Zed falls back to the ConPTY that ships with Windows,
  so the built-in terminal works but without whatever the newer bundled build
  adds. Confirm by looking for that warning in `zed: open log`.
- **Analysis:** this is NOT a compile artifact, which is why "it should have
  been produced earlier in the build" does not apply. `crates/zed/build.rs`
  DOWNLOADS a NuGet package from GitHub at build time
  (`Microsoft.Windows.Console.ConPTY.1.25.260710002-preview.nupkg`), extracts it
  with `Expand-Archive`, then copies two files out of the extracted tree. The
  download and extract steps emit their own `cargo::warning` on failure and
  neither appeared, so both reported success and the expected path simply is not
  where the script looks — most likely the preview package's internal layout
  differs from `runtimes/win-x64/native/`, or the download produced a file that
  "extracted" without being the real package.
- **Arrived with the upstream merge:** upstream added this conpty bundling after
  the 2026-07-08 fork point, so this is the first build that could hit it.
  Upstream's own TODO in `build.rs` notes the URL is pinned to a PREVIEW build
  "until Microsoft finally decides to publish v1.26", which is exactly the kind
  of pin that rots.
- **Next step (cheap):** look in
  `target/release/build/zed-<hash>/out/conpty/` and see what the archive
  actually contains. If the DLL is there under a different path, the fix is a
  one-line path change in `build.rs`; if the directory is empty or holds an HTML
  error page, the download is being blocked or redirected.
- **Fix attempted:** none
- **Tested:** n/a

## 83. Notebooks with spec quirks refuse to open after the upstream merge

- **Status:** fix attempted - untested
- **Symptom:** (found by inspection 2026-11-23, while chasing the merge's
  dead-code warnings) A `.ipynb` with v4.5 spec violations — MISSING CELL IDS
  being the common one, which plenty of tools emit — fails to open with
  "unsupported notebook format" instead of being repaired and opened.
- **Introduced by the upstream merge (phase 72), not by upstream.** `nbformat`
  3.0 added a `Notebook::V4QuirksMode` variant and made the enum
  `#[non_exhaustive]`. Resolving the merge added a catch-all arm to
  `parse_notebook_text` so an unknown format would fail loudly. That looked
  right, but `V4QuirksMode` is NOT an unknown format and NOT an error: the
  library returns `Ok(V4QuirksMode(..))` for exactly these files.
- **Why the existing repair path did not save it:** `parse_notebook_text`
  repairs missing cell ids only in the `Err(_)` branch of `parse_notebook`.
  Under nbformat 1.2 those files errored, so the repair ran. Under 3.0 they
  succeed as `V4QuirksMode`, so the repair is skipped and the catch-all rejects
  them. The behaviour therefore regressed silently on a dependency bump.
- **Fix attempted (2026-11-23):** `parse_notebook_text` now ends in upstream's
  own `upgrade_notebook`, which handles every variant including
  `V4QuirksMode(notebook) => notebook.repair()` (logging the quirks it fixed).
  That function already existed in the file but was left unused by the merge —
  it was one of the six dead-code warnings.
- **Tested:** no — open a notebook whose cells have no `id` fields.

## 85. Notebook save reports "Unable to remove the file to be replaced" (Windows)

- **Status:** open (not yet reproduced here — Windows-only, no fix attempted)
- **Symptom:** (user 2026-11-23, seen a couple of times) Saving shows an error
  toast, `ERROR [workspace::notifications] Unable to remove the file to be
  replaced. (0x80070497)`, but the file DOES save. `0x80070497` is Win32 error
  1175, `ERROR_UNABLE_TO_REMOVE_REPLACED`, raised when a replace-the-destination
  write cannot get rid of the original.
- **Which save path (established by inspection 2026-11-23):** it has to be the
  NOTEBOOK save. The two write paths behave differently:
  * `Fs::save` — regular text files, and upstream's save-through-the-project
    path — does `File::create(path)`, i.e. truncate and write in place. No
    temp file, no replace, so it cannot produce this error.
  * `Fs::atomic_write` writes a `NamedTempFile` beside the destination and
    `persist()`s it over the original. That is the replace step that returns
    1175.
  In production code `atomic_write` has exactly two callers: the notebook save
  (`notebook_ui.rs`, three sites) and the kernel connection file
  (`native_kernel.rs` / `wsl_kernel.rs`). The connection file is written to a
  fresh uuid path each launch, so there is no original to remove and it cannot
  raise this. That leaves the notebook save.
- **Cause: another process holding a handle at the moment of the replace.**
  Narrowed by the user 2026-11-23: `C:\Users\SamKirby\Dev` is EXCLUDED from
  Defender, so AV is out. They had the same folder — and probably the same file
  — open in VS Code at the time, which is the best remaining candidate: VS Code
  keeps file watchers and editor handles on open documents, and a held handle is
  exactly what makes `ReplaceFile` fail to remove the original. That also
  explains why it is intermittent (it needs the other editor to have the file
  open) and why it "saves anyway" (the replace lands, the tidy-up fails).
- **PRE-EXISTING, not caused by the upstream merge** — confirmed by the user
  2026-11-23, who believes they saw it before the merge. Consistent with the
  code: `atomic_write` is upstream's and unchanged, and the fork's notebook save
  predates the merge. The user has also never noticed it on a `.py` file, which
  matches the analysis above, since only the notebook save uses `atomic_write`.
- **Implication for the fix:** if the trigger is a second editor holding the
  file, a bounded retry will often NOT clear it — the other process may hold the
  handle indefinitely. That moves option 2 (upstream's save-through-the-project
  path, which never replaces a file) ahead of option 1, and means any retry
  should be short and then surface a message naming the likely cause rather than
  retrying for long.
- **Fix options, in preference order:**
  1. Bounded retry with a short backoff around the `persist` in the notebook
     save. This is the standard mitigation for AV/indexer contention on Windows,
     and it is the smallest change. Needs care not to swallow genuine failures —
     retry only on 1175 (and arguably 32, `ERROR_SHARING_VIOLATION`).
  2. Adopt upstream's save-through-the-project path, DEFERRED by phase 72. It
     routes through `Fs::save`, which never replaces a file, so this class of
     error disappears. That is now a SECOND argument for un-deferring it, on top
     of remote-project support — see the deferral note in `CHANGELOG.md`.
  * **Do NOT simply swap `atomic_write` for `save`/`write` in the notebook
    path.** A notebook is one JSON blob; truncate-and-write means a failure
    part-way through leaves a truncated, unparseable notebook. The atomic write
    is what stops a failed save destroying the file, so trading it away to
    silence a toast would swap a cosmetic error for a data-loss risk.
- **Fix attempted:** none
- **Tested:** n/a

## 86. Interrupt waits for a blocking call to finish instead of cutting it short

- **Status:** open — and the symptom is now SHARPER than first reported, which
  may split this into two problems (see the 2026-12-02 update)
- **Symptom:** (user 2026-11-23, during the phase-72 merge testing) Interrupting
  a cell no longer stops it immediately: a `time.sleep(10)` interrupted after a
  second runs the full ten seconds. The fork's intent (commit `0ad52d7f9e`,
  "Interrupt kernels with an OS signal instead of a control message") is that
  interrupt is INSTANT even for blocking C calls.
- **NOT caused by the upstream merge** (verified by diffing `util/process.rs`
  and `kernels/native_kernel.rs` across the merge): the only interrupt-related
  change in the whole merge is the fallback message's type path moving from
  `runtimelib::InterruptRequest` to `jupyter_protocol::InterruptRequest`. The
  OS-signal path, `Child::spawn_interruptible`, the Windows CTRL_C console
  event and the `interrupt_mode` dispatch are all untouched, and
  `native_kernel.rs` still prefers the signal unless the kernelspec declares
  `interrupt_mode: "message"`.
- **Prime suspect — the kernel itself refuses Ctrl-C.** The user's own log from
  the same session contains, from the kernel's stdout:
  `NOTE: When using the 'ipython kernel' entry point, Ctrl-C will not work.`
  IPython prints that when the kernel is launched through the `ipython kernel`
  entry point rather than `python -m ipykernel_launcher`. In that mode the
  kernel does not install the OS-level handler that makes a console CTRL_C wake
  a blocking call, so the fork can send a perfectly good signal and the kernel
  will ignore it — which looks exactly like "interrupt waits".
  Note the fork's OWN synthesised kernelspecs all use
  `python -m ipykernel_launcher` (`kernels/mod.rs`, `native_kernel.rs:583`), so
  a kernel in the bad form is a REGISTERED kernelspec from
  `jupyter kernelspec list`, not one the fork built.
- **Update 2026-12-02, and it changes the picture.** The user interrupted a
  long walk several times. The WORK did stop: a tally that had been climbing
  continuously stopped changing the moment interrupt was hit, and never moved
  again. But the CELL never left the running state — the elapsed timer kept
  counting up past 23, 24, 25 minutes with the spinner still going.
  So "interrupt does nothing" is wrong. Something reached the kernel and halted
  the work; what did not happen is the cell being told the execution ended.
  That points at a SECOND and arguably worse bug: a cell stuck in Running after
  an interrupt. Consider which of these is really being chased:
  * The kernel never sent (or Zed never routed) the reply that ends the
    execution — an `ExecuteReply` with `status: "error"` / `"aborted"`, or the
    `Status: idle` that should follow. Check the log for iopub traffic after the
    interrupt, and whether the kernel strip goes back to Idle even though the
    CELL does not.
  * The user's code runs the walk with `concurrency=4`, so worker threads are
    involved. A `KeyboardInterrupt` is delivered to the MAIN thread only; if the
    main thread is blocked joining workers, the kernel can stay busy with the
    visible work already stopped — which would match this exactly and would NOT
    be a Zed bug at all.
  Tell these apart before touching the interrupt code: if the kernel strip
  reads Idle while the cell reads Running, it is Zed; if the strip also reads
  Busy, the kernel really is still busy and the fork is reporting it correctly.
- **ANSWERED 2026-12-02: the strip read BUSY.** So the "stuck in Running" half
  is NOT a Zed bug and needs no fix — the kernel genuinely was still busy and
  the cell showed Running because that was true. Zed was right and the display
  was honest.
  It also explains the long walk: that cell runs with `concurrency=4`, and
  CPython delivers `KeyboardInterrupt` to the MAIN thread only. The visible work
  stopped (the tally froze) while worker threads, or a main thread blocked
  joining them, kept the kernel busy. Nothing in the fork can change that; it is
  how Python threading and interrupts work.
- **CONFIRMED 2026-12-04 — this is a real defect.** A cell containing only
  `time.sleep(20)` on an idle kernel, interrupted about FIFTY times, much of it
  in the first five seconds: it ran the full 20.0s and finished with a tick, not
  a `KeyboardInterrupt`. A clean completion means no interrupt reached Python at
  all — this is not a case of the signal arriving and being handled badly.
- **PRIME SUSPECT: the ignore-CTRL+C attribute is INHERITED BY CHILD
  PROCESSES.** `send_ctrl_c` (`util/process.rs`) protects Zed from the event it
  is about to broadcast by calling `SetConsoleCtrlHandler(None, true)`, and does
  so through a `OnceLock`, i.e. permanently, from the first interrupt onward.
  The code comments acknowledge the permanence but not the inheritance. Win32
  documents it plainly: with a NULL handler routine, "a TRUE value causes the
  calling process to ignore CTRL+C input ... **This attribute of ignoring or
  handling CTRL+C is inherited by child processes.**"
  So the sequence is:
  1. Zed starts; a kernel spawned now inherits NORMAL CTRL+C handling.
  2. The first interrupt of the session sets the ignore attribute on Zed —
     permanently. That kernel still responds, because it was spawned earlier.
  3. Every kernel spawned AFTER that — a restart, a second notebook, a kernel
     switch — inherits "ignore CTRL+C" and is deaf to `CTRL_C_EVENT` for the
     rest of the Zed session.
  That fits the evidence exactly, including why interrupt once seemed to work:
  the user had interrupted and restarted kernels repeatedly before this test, so
  the kernel under test was spawned after the attribute was set.
- **MAJOR NARROWING 2026-12-07 — the console-event path is the defect.** With
  the evcxr Rust kernel, a 20-second sleep was interrupted cleanly about 7
  seconds in. That kernel's kernelspec declares `"interrupt_mode": "message"`,
  so its interrupt goes down the control channel; Python's ipykernel defaults to
  `signal`, which is the Windows console-event path. Same notebook UI, same
  action, same `Session::interrupt`, opposite outcomes.
  That clears a lot at once: the action wiring, `Session::interrupt`,
  `kernel.interrupt()` and the message-based control-channel path all work. What
  does not work is `send_ctrl_c`. It does NOT yet separate the two candidate
  causes below — the inherited ignore flag and the `ipython kernel` entry
  point — because both live on that same path.
- **This also makes the second gap the most valuable fix**, independent of which
  cause wins. The message path is proven to work on this machine, and the
  fallback to it currently fires only when `send_ctrl_c` returns `Err`. A kernel
  that receives the console event and ignores it is indistinguishable from
  success, so the working path is never tried. Sending the control-channel
  `interrupt_request` whenever the kernel is still busy a moment after the
  signal would fix the symptom whichever sub-cause is responsible, and is worth
  doing even after the root cause is found.
- **DECISIVE TEST, two minutes:** restart Zed completely, and make the VERY
  FIRST interrupt of the session be on a fresh kernel running `time.sleep(20)`
  — no earlier interrupt, no kernel restart beforehand. If that one works, the
  inheritance is the bug and everything else here is a red herring. If it
  ALSO fails, the attribute is innocent and the `ipython kernel` entry point
  below is the live suspect.
- **Likely fix, if the test confirms it:** install a real no-op handler routine
  instead of `None`/TRUE. A process with an actual handler is not "ignoring"
  CTRL+C, and handler ROUTINES are not inherited — only the ignore disposition
  is — so Zed would still survive the event while children keep normal
  handling. Avoid the obvious alternative of setting and clearing the attribute
  around each send: that reintroduces exactly the window the current comment
  says it was made permanent to avoid.
- **A second, independent gap worth fixing either way:** the message-based
  fallback only fires when `send_ctrl_c` returns an ERROR. A kernel that
  receives the event and ignores it is indistinguishable from success, so
  nothing else is ever tried. "Sent" is not "had any effect". Whatever the
  cause here, a kernel that is still busy a moment after the signal should get
  the control-channel `interrupt_request` as well.
- **What is still genuinely unverified**, and it is the ORIGINAL claim: whether
  the fork's OS-signal interrupt still cuts short a simple blocking call. Both
  observations so far are explained by other causes — one by worker threads,
  and the earlier one possibly by the kernel announcing in the log that it was
  launched via the `ipython kernel` entry point, where Ctrl-C does not work.
  **One test settles it:** a cell containing nothing but `time.sleep(30)`, on
  an otherwise idle kernel, interrupted once after a second or two. If it stops
  straight away the fork's instant interrupt is intact and this bug is only ever
  going to be about kernels and threads. If it runs the full thirty seconds,
  there is a real regression and the two diagnostics above apply.
- **The two diagnostics that classify the ORIGINAL report:**
  1. Search the log for `failed to interrupt kernel via OS signal`. PRESENT
     means the signal path itself broke and this is a real fork bug. ABSENT
     means the signal was sent fine and the kernel ignored it.
  2. Check the selected kernel's `kernel.json` argv. `ipython kernel -f
     {connection_file}` is the bad form; `python -m ipykernel_launcher -f
     {connection_file}` is the good one.
- **If it is the kernelspec,** the fix is not in the interrupt code: either
  prefer/repair the launcher form when the fork registers or adopts a spec, or
  surface a warning when the selected kernel announces that Ctrl-C will not
  work, so this is diagnosable without reading the log.
- **Fix attempted:** none — the two branches need different fixes.
- **Tested:** n/a

## 87. shift-enter advances but the destination cell loses focus

- **Status:** open — but NOT a focus bug. See the 2026-12-02 answer: this is
  almost certainly the item the user DECLINED on 2026-08-11, now hurting enough
  to be reported as a defect. Their call whether to revive it.
- **Symptom:** (user 2026-12-02, reproducible) `shift-enter` runs the current
  cell and advances, but the cell it lands on is knocked out of focus. The user
  first thought it needed the executed cell to have OUTPUT, then retracted that:
  it happens with no output too, and in all four combinations — markdown →
  code, code → code, code → markdown, markdown → markdown.
- **PRE-EXISTING, not from the upstream merge** (verified 2026-12-02):
  `run_and_advance`, `advance_in_command_mode` and `apply_post_run_landing` are
  byte-unchanged across the merge, and so is the raw `selected_cell_index`
  assignment below.
- **The path, for whoever picks this up:** `run_and_advance` executes the cell,
  then either `add_code_block` (last cell) or `advance_in_command_mode`, then
  `apply_post_run_landing`. The landing step re-reads
  `repl.notebook_run_landing_mode` and calls `enter_edit_mode` or
  `enter_command_mode`, each of which focuses something — so focus is set TWICE
  per shift-enter, once by the advance and once by the landing.
- **One concrete oddity found by inspection:** `advance_in_command_mode` sets
  `self.selected_cell_index += 1` DIRECTLY rather than going through
  `set_selected_index`, so unlike every other navigation path it skips
  `collapse_selection()`. Whether that is the cause or just untidy is not yet
  established — do not "fix" it blind.
- **ANSWER 2026-12-02 — focus is fine.** Asked whether the keyboard still acts
  on the new cell, the user confirmed the new cell IS the focused one and the
  old one definitely is not. So nothing is losing focus; "out of focus" meant
  out of VIEW. The cell is correctly selected and focused, and then leaves the
  viewport.
- **That makes this the item declined on 2026-08-11**, recorded in `backlog.md`
  as "keeping the SELECTED cell still while a cell above it grows (shift-enter
  runs a cell, its output appears and pushes the newly-selected cell out of
  view)", judged then as more effort than it was worth.
  **Why it also happens with no output, which is what made it look like a new
  bug:** growth above the selection is not only output. A cell that has just run
  gains or changes its status footer (the `✓ 0ms · 13:45:53` line), and a
  markdown cell switches from editor to rendered. Both change the height of the
  cell ABOVE the newly-selected one, which is the same mechanism. That is why
  it shows up in all four cell-type combinations.
- **If it is revived**, the analysis is already in the backlog entry: the list
  anchors by item index and paints downward, so growth below the anchor
  displaces everything after it; holding the selected cell still needs a
  NEGATIVE `ListOffset::offset_in_item`, which gpui has no notion of. The cheap
  alternative noted there is to minimally reveal the selected cell after a
  height change.
- **Superseded diagnostics** (kept only to show what was ruled out):
  1. After the jump, does the KEYBOARD still act on the new cell — does `b` add
     a cell, do the arrow keys move? If YES this is only the selection
     INDICATOR being wrong and the hunt is in rendering. If NO, focus really is
     lost and the hunt is in the focus calls above.
  2. What is `repl.notebook_run_landing_mode` set to? On `edit` (or `remember`
     from edit mode) the landing focuses the new cell's EDITOR, which is a
     different code path from `command`, and would also open the possibility
     that this is bug #71's mechanism — a cell editor that stops being painted
     loses the keyboard.
- **Related, and possibly the same thing:**
  * Bug #17 is a one-off, never-reproduced shift-enter focus jump on a
    brand-new notebook. This report is reproducible and general, so if #87 is
    diagnosed, check whether it explains #17 and fold it in.
  * Bug #71 is a cell in edit mode losing input when scrolled out of view, with
    virtualization as the suspected cause.
- **Fix attempted:** none
- **Tested:** n/a

## 88. WSL kernel discovery logs ERROR spam with no diagnostic content

**Status:** fix attempted - untested

**Fix 2026-12-07.** The per-distro branch in `wsl_kernel_specifications` now
logs at `debug!` with the distro name, the exit status and the trimmed stderr,
instead of a bare `error!` naming nothing. "jupyter is not installed in this
distro" is the ordinary state of a WSL distro, not a failure, so it no longer
reaches the log at default level at all; the spawn-failure branch (WSL absent)
went the same way. The parse-failure branch stays loud because jupyter running
and emitting something unparseable IS unexpected — but as `warn!`, since
discovery carries on without that distro.

Tidied while there, both called out in the original entry: the response was
being parsed TWICE, once to match `Ok` and again to get the `Err` for the
message, and the `if let Ok(..) else if let Err(..)` pair became a plain
`match`. The `output.is_err()`-then-`unwrap()` pattern a few lines above is
unrelated to this branch and left alone.

Found 2026-12-07 in a user's debug-run log, which carried NINE copies of:

    ERROR [repl::kernels::wsl_kernel] wsl_kernel_specifications command failed

Pre-existing fork code, untouched by the upstream merge (confirmed by diffing
`crates/repl/src/kernels/wsl_kernel.rs` across it).

Three separate faults in one line (`wsl_kernel.rs`, in the per-distro task of
`wsl_kernel_specifications`):

1. **Wrong severity.** The branch fires when `jupyter kernelspec list --json`
   exits non-zero inside a distro — overwhelmingly because jupyter is not
   installed there. That is the normal state of a WSL distro, not an error.
   A user with two distros and no jupyter gets errors on every discovery pass
   forever. Should be `debug!`, or `info!` at the very most.
2. **No diagnostic content.** The message names no distro, no exit status and
   no stderr, so it cannot distinguish "jupyter is not installed" from "the
   distro is broken" from "bash -l failed". Nine identical lines say nothing
   about which distro, or whether it was nine distros or one distro nine times.
3. **Repeats per discovery pass.** Discovery runs several times during startup
   (and again on refresh), multiplying the noise. Worth logging a given
   distro's absence of jupyter once per session rather than once per pass.

The sibling branches have the same shape: the parse-error branch does include
the error and JSON, but also at `error!`, and the spawn-failure branch is
likewise `error!` for what is usually just "WSL is not installed".

**Fix direction:** drop to `debug!` for the expected cases, and include the
distro name plus `output.status` and a trimmed `stderr` so the line is worth
reading when it does matter.

**Not a notebook-functionality bug** — nothing misbehaves, it is purely log
noise. It earns its entry because the log is the first thing read when a real
kernel problem is being chased, and nine false errors at the top of it are
actively misleading.

**Noticed while here, not part of this bug:** `wsl_kernel_specifications` does
`output.is_err()` then `output.unwrap()` a few lines later. It cannot panic as
written, but it is the pattern `CLAUDE.md` rules out; a `let Ok(output) = ...
else` would say the same thing without the unwrap.

