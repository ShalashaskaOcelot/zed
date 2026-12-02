# Backlog

Non-phased suggestions and to-do items that are NOT yet scheduled. Move an item
into a `phase_<n>.md` when it is scheduled (and delete it from here); never
implement directly from here. Completed and scheduled work is not tracked here —
see the phase files, `CHANGELOG.md`, and git history. Roughly ordered
high → low within each group.

## PARKED — do NOT auto-promote (user 2026-08-06)

Items in this section are excluded from the "keep 5 phases in rotation" rule.
They must NOT be promoted into a phase to replenish the runway — not even if
that leaves the count at 2. Promote one ONLY when the user asks for it by name.
Everything here is the fork's release-engineering track, which the user has
explicitly parked for a while.

The entries below were full phase files (45, 46, 47), all with ZERO tasks
implemented, moved back here on 2026-08-06. The upstream-merge one (was phase
46) was unparked on 2026-11-20 at the user's explicit request and is now
`phase_72.md`; the other two remain parked. The summaries keep what matters;
the complete task-by-task detail is in the deleted files — see commit `4174e8b`
(and the phase-43 discovery findings in commit `8f9a5d3dc5`) if one is revived.

- **Fork auto-update from the Gitea releases feed** (was phase 45; change to
  existing behaviour). Installed fork builds should update from the user's
  Gitea — never zed.dev — or have updates cleanly disabled with an
  explanation. Key facts: ONE choke point builds and parses the update check,
  `AutoUpdater::get_release_asset` (`crates/auto_update/src/auto_update.rs`),
  and remote-server downloads flow through it too; Gitea's
  `/api/v1/repos/{owner}/{repo}/releases` is GitHub-compatible with the
  existing `http_client::github` structs (which require `tag_name`,
  `prerelease`, `assets`, `tarball_url`, `zipball_url` to be present); the
  updater does no checksum/signature verification, so unsigned fork installers
  update fine over OS-trusted TLS; on Windows the release asset must BE the
  Inno installer (run `/verysilent /update=true`). Release scheme decided:
  channel `stable`, tags `v<version>` with the PATCH bumped from a high offset
  (upstream `0.196.x` → fork `0.196.100`…) because the comparator STRIPS
  semver pre-release suffixes, so `-fork.1` cannot work. Gate the whole thing
  on a compile-time `ZED_FORK_UPDATE_GITEA_BASE`; unset ⇒ upstream behaviour
  untouched. Depends on an installer to update (phase 44, built) and on
  releases actually being published (the Drone item below).
- **Drone pipeline: tag → Windows installer → Gitea release** (was phase 47;
  new feature). A pushed release tag should produce a Drone build on the user's
  Windows runner that runs `script/bundle-windows.ps1` and attaches the
  installer to that tag's Gitea release. Key facts: everything Zed's CI adds on
  top of a local bundle is either Zed-Industries-only (signing, Sentry,
  telemetry seeds, winget) or replaceable, and with `CI` unset the bundle script
  skips it cleanly; `.github/workflows/*` are xtask-generated and stay
  GitHub-only, so `.drone.yml` is a NEW fork-owned file that upstream can never
  conflict with; the runner must be an EXEC runner on Windows (the toolchain
  makes Windows containers impractical) with VS 2022 Build Tools (MSVC x64 +
  Spectre + CMake), Windows 11 SDK 10.0.26100, Inno Setup 6, rustup, long paths
  enabled, no `RUSTFLAGS`, ~100 GB disk (200+ if `target/` persists) and a
  RAM-heavy final link. Cheapest thing to verify FIRST: whether a Gitea
  pull-mirror sync actually fires Drone tag events on the user's versions — if
  not, fall back to a Drone cron pipeline that polls for new `v*` tags. Token
  scoped to the one repo; exclude `target/` from AV scanning or builds crawl.

## Medium priority

- **Kernels do not get the project environment, and nothing reads `.env`**
  (user 2026-12-02). A notebook that works in VS Code fails in Zed with
  `ConfigurationError: client_id must be provided or set the APS_CLIENT_ID
  environment variable`, and the only workaround is to set the variables with
  `$env:` in a terminal and launch Zed from that same terminal.

  **Why VS Code works:** its Python extension has a `python.envFile` setting
  that defaults to `${workspaceFolder}/.env`, reads that file, and injects the
  variables into the environment of the Python processes it launches, kernels
  included. It is a documented feature, not an accident.

  **What Zed does instead (verified by inspection 2026-12-02):** the kernel
  command is built in `native_kernel.rs` and applies ONLY `kernelspec.env`, the
  `env` block inside `kernel.json`. Everything else is inherited from Zed's own
  process environment — which is exactly why launching Zed from a prepared
  terminal works and launching it from a shortcut does not.

  **The gap is bigger than `.env`.** Zed already computes a per-directory
  environment in `project/src/environment.rs` (the login-shell environment plus
  direnv, controlled by the `load_direnv` setting). Terminals, the debugger,
  the LSP store, the git store and the agent servers all consume it. **The
  `repl` crate does not reference `ProjectEnvironment` anywhere.** So a kernel
  today misses the shell environment and `.envrc` as well as `.env`.

  Two pieces of work, in this order:
  1. **Launch kernels with the project environment.** This is the real fix and
     brings shell env + direnv for free, matching every other subprocess Zed
     starts. Look at how `terminals.rs` resolves it
     (`resolve_directory_environment`) and do the same before building the
     kernel command. Note the environment resolution is ASYNC, and kernel launch
     is already async, so this should fit.
  2. **Then add `.env` support**, which is genuinely new — Zed reads dotenv
     files nowhere, not even for terminals. Worth deciding whether it belongs in
     the REPL (notebook-scoped, like VS Code's `python.envFile`) or in the
     project environment (so terminals get it too). The latter is more useful
     and more invasive; the former is closer to what the user asked for.
     Either way it needs a setting for the path, defaulting to the worktree's
     `.env`, and it must NOT log the values — a `.env` holds secrets.

- VS Code-style inline cell controls for `# %%` cells in a `.py` file (user
  2026-11-23, with a VS Code screenshot). Above each `# %%` marker VS Code
  renders a small affordance above each cell. The fork wants FOUR entries, in
  VS Code's style and this order (user 2026-11-23):
  `Run Cell | Run Above | Run Cell & Below | Debug Cell`
  — i.e. VS Code's row with `Run Cell & Below` added as the fourth, between
  Run Above and Debug. Zed currently
  offers only the toolbar menu (Run Line / Run Selection) and
  `ctrl-shift-enter`, which runs one cell and moves down — so there is no way to
  run many cells at once in a script, and no way to run everything above the
  cursor to get the environment into shape first. **Run Above is the one that
  matters most**, because it is the direct answer to bug #84's symptom: landing
  part-way down a file and needing everything before it to have run.
  The notebook already has `RunCellsAbove` / `RunCellAndBelow` actions; the work
  is surfacing equivalents for script cells, which upstream's REPL does not do.
  Check whether `runnable_ranges` (`repl_editor.rs`) can already enumerate the
  cells above the cursor before designing anything.

## Low priority

- Re-audit dependencies AFTER phase 72 lands, then patch only the residue (user
  2026-11-20, from a `cargo audit` showing 72 advisories + 51 warnings).
  **Do not blanket `cargo update` on this fork.** Two reasons, both established
  on 2026-11-20:
  * Most advisories are in UPSTREAM's dependency tree and upstream bumps them
    routinely, so merging clears a large share for free. The audit should be
    re-run against the post-merge tree, because the current list is largely a
    list of "how far behind upstream we are".
  * `Cargo.lock` is the single worst merge-conflict hotspot, so a big local
    lockfile diff is work that gets thrown away at merge time anyway.
  When patching the residue, pin individual crates (`cargo update -p <crate>
  --precise <version>`) rather than updating everything, and triage by
  reachability — an editor is not a web server, so e.g. the `ammonia` XSS
  advisories matter only where the fork actually sanitises untrusted HTML.
  **Always finish with `cargo tree -d`.** A duplicate of a crate that appears in
  a public API signature is a build break, not just bloat: this is exactly what
  broke the 2026-11-20 build attempt (`jupyter-websocket-client` 1.1.0 declared
  an UNBOUNDED `async-tungstenite >=0.29.1`, which floated to 0.35 while the
  workspace pinned 0.31, so the two could not exchange a `WebSocketStream`).
  Upstream's jwc 3.0.1 bounds it to `>=0.33, <0.36`, which is better but still
  wider than the workspace's `0.33` pin — so the same split can recur.



- Exec timer: per-cell accounting so a re-run REPLACES that cell's contribution
  (user 2026-08-06). Instead of one accumulator, hold
  `HashMap<CellId, Duration>` of the last duration MEASURED THIS SESSION per
  cell and display the sum (+ the live cell's elapsed). Re-running a cell
  overwrites its entry instead of adding to it, so the total stays "what it
  currently costs to produce this notebook" after editing and re-running part
  of it. The user also wanted deleted cells to stop counting: that falls out
  for FREE if the sum is computed by walking `cell_order` and looking each id
  up (prune-on-read) — no delete/undo/cut bookkeeping needed. Cheaper to build
  than the user expected, but it redefines the number: today (and with the
  Run-All-reset option) it means "time this session spent computing"; this
  makes it "cost to reproduce the notebook as it stands". The two agree right
  after a Run All, which is why this largely subsumes the Run-All-reset option
  — if this is ever built, replace the setting pair with ONE enum
  (`session` | `notebook`) rather than stacking a third boolean. User is
  unsure it is worth it; parked here until the simpler option has been lived
  with.
- Arch Linux distribution (user 2026-07-16, explicitly deferred — "long
  finger"): proper pacman-managed install, i.e. a self-hosted pacman repo
  the user's machines can pull from, or an AUR package (paru-manageable).
  No AppImages. Needs the Linux bundle (`script/bundle-linux`) plus
  PKGBUILD/repo tooling, and updates handed to pacman (build with
  `ZED_UPDATE_EXPLANATION` so in-app auto-update stays off for the pacman
  build). Was gated behind the Windows work, which is now PARKED — so this is
  parked in practice too until the user revives that track.
- Upstream the fork's two generic changes as PRs to zed-industries/zed to
  permanently shrink the merge-conflict surface (phase 43 discovery):
  gpui `scroll_to_reveal_item_top_aligned` (`crates/gpui/src/elements/list.rs`)
  and `util::process` `spawn_interruptible`/Windows interrupt plumbing
  (`crates/util/src/process.rs`).

- Notebook-aware copy/paste with a separate notebook clipboard (user 2026-07-30):
  copying cells should paste as FULL CELLS (structure, types, outputs) into
  another notebook, but as PLAIN CODE — no JSON — into a normal text file or
  outside Zed. VS Code does this with two clipboards: an internal notebook
  clipboard holding the rich cell data, and the system clipboard holding just
  the code. Mirror that: keep the existing rich snapshot for notebook→notebook
  (phase 7/27 machinery) and additionally put a plain-text rendering on the
  SYSTEM clipboard. **Improvement over VS Code the user specifically wants:**
  when producing that plain-text form, prefix every line of a MARKDOWN cell with
  `# ` so pasting a mix of code and markdown cells into a `.py` yields valid
  Python with the prose as comments. (VS Code leaves markdown uncommented, so
  any non-heading markdown becomes a syntax error.)
- Setting to swap the right control sidebar for a VS Code-style TOP control bar
  (user 2026-07-30). Requirements the user gave:
  * A top version of the control bar, which ABSORBS the existing top-right
    kernel cluster (so there aren't two kernel indicators in the same place) and
    makes the sidebar's kernel selector redundant — remove it in this mode
    (note: that sidebar selector is also the one that crashes, bug #54).
  * Remove the right sidebar entirely in this mode.
  * With the sidebar gone, the cell-list scrollbar moves to the true right edge
    and renders properly (relates to bug #57 — the scrollbar currently overlaps
    the cell margin because the sidebar occupies that space).
  * A setting to choose between the two layouts.
  **Reference design (user 2026-08-12, screenshots): the `.py` REPL top bar.**
  The user considers it "perfect" as a starting point — copy its layout rather
  than inventing one. What it already has: the kernel name, version and venv
  marker on the right (`Python 3.11.15 (venv)`) with the breadcrumb path on the
  left, and an icon row beside it. It is already a KERNEL PICKER (any
  REPL-capable file gets one), so that part does not need building — some of it
  is simply hidden until the file has a kernel. Its overflow menu carries
  Run Line, Interrupt, Clear Outputs, **Shut Down Kernel**, Restart Kernel and
  View Sessions; the user specifically wants **Shut Down Kernel** carried over,
  which the notebook's sidebar does not currently offer at all.
  What that bar does NOT have, and a notebook version needs adding: follow
  running cell, go to running cell, the failure indicator and its `f8`
  navigation, and the notebook-only run controls (Run All / Run Above / Run
  Below). Worth checking whether the notebook can reuse the same element rather
  than growing a parallel implementation — see where the `.py` bar is built
  (the REPL/editor toolbar path) before committing to a new one.

- Accurate notebook scrollbar via full measurement (user 2026-07-30). The
  scrollbar thumb is wrong on open and SHRINKS as you scroll: a notebook that
  looked ~3 viewports long read as ~20+ once scrolled to the end.
  **Cause (confirmed):** the cell list is virtualized and an UNMEASURED item
  contributes `px(0.)` to the height tree (`gpui/src/elements/list.rs`,
  `ListItem::Unmeasured` summary). Total content height is therefore massively
  underestimated until items are laid out, and grows as you scroll — so the
  thumb shrinks. This is the SAME root cause as bug #45 (End landing short), and
  the user's diagnosis of that bug was right: End was effectively jumping to the
  end of the MEASURED content, then further each press as more got measured.
  (#45 itself is fixed — End now uses the index-anchored `scroll_to_end`, which
  walks backwards from the last item and so is immune to heights. This item is
  only about the SCROLLBAR being honest.)
  **Lever that already exists:** `ListState::measure_all()` — its own doc says
  "useful for ensuring that the scrollbar size is correct instead of based on
  only rendered elements". Already used by csv_preview, settings_ui and pickers.
  Applying it to the notebook's `cell_list` should give a correct thumb.
  **Cost / the setting the user suggested:** `measure_all` LAYS OUT every item
  on first layout (it does not paint them all), so it is O(cells) work on open —
  noticeable for a large notebook with heavy outputs, but much cheaper than full
  rendering. Do it as the user proposed: measure everything by DEFAULT, with a
  setting (e.g. `notebook_dynamic_render`, default off) to fall back to
  measure-as-you-scroll on low-power machines. Verify open time on the user's
  large Rust notebooks before settling the default.
- Alternative "follow running cell" modes (user 2026-07-31). Follow mode
  currently pins each cell near the TOP of the viewport as it starts
  (`follow_scroll_to`, called from `advance_run_queue` in `notebook_ui.rs`),
  which means you watch the cell's SOURCE — the part you already wrote and the
  least informative part while it runs. What you actually want to watch is the
  execution status and the output being produced.
  **The anchor is the STATUS LINE, not the output (user 2026-07-31, with
  screenshots).** This is not a head-vs-tail-of-output question — the user
  ruled that out. What the framing has to deliver is:
  * that there IS output accumulating (the notebook is visibly working), and
  * the cell's status/runtime footer — the `Running… 10.2s` / `✓ 51.9s` line
    that sits between the source and the output — so you can tell a cell that
    is still running with no output yet from one that has completed or failed.
  The wanted framing is the bottom of the source, the status footer, and the
  first chunk of output all on screen at once. Today's top-aligned framing
  shows only source, giving no signal that the notebook is even still alive.
  Implement by anchoring the reveal on the status footer rather than the cell
  top (`follow_scroll_to`), leaving a little source above it and as much output
  below as fits. Decide what to do when a cell is taller than the viewport —
  the footer is the priority, source above it is the first thing to sacrifice.
  Same underlying complaint as the reveal-target note in the cell-error
  navigation item above; whatever is chosen here should inform that, since both
  are "scroll so the USEFUL part is on screen". The user notes the proposed
  failure indicator in the top kernel strip would partly cover the
  "is-it-still-running" gap, but not fully — this is still worth doing.
  **Priority: explicitly deferred by the user (2026-07-31) — not needed now.**
  **PAGE-WISE FOLLOW is now PHASE 67** (promoted 2026-08-06 with the user's
  answers: added as a SECOND mode rather than replacing this one, selection
  follows execution, entering edit mode turns follow off, a taller-than-viewport
  cell pins its top and overflows). What remains in THIS item is only the
  status-footer anchor described above — a different framing question, still
  deferred.
- Filter the save-as dialog to `.ipynb` for notebooks (investigated and
  deferred in phase 66, 2026-08-10). The dialog is pre-filled with
  `Untitled.ipynb` and phase 66 made the chosen path always END with `.ipynb`
  (`Item::adjust_save_as_path`), so this is now COSMETIC — a user can no longer
  produce an unopenable file, they can only see every file type listed while
  choosing where to put a notebook. The cost is not: gpui's platform trait
  (`gpui/src/platform.rs:180`) takes no filter argument, so adding one means
  changing the trait plus SIX implementations (macos, windows, linux/ashpd,
  web, test, visual_test), the in-app fallback picker
  (`open_path_prompt`), `Workspace::prompt_for_new_path`, and every caller —
  all in files upstream actively develops, i.e. real merge-conflict surface for
  a cosmetic win. Do NOT half-do it for one platform. If it is ever picked up,
  the natural shape is an `Option<FileFilter>` on `prompt_for_new_path`
  threaded from `Item`, defaulting to no filter so every existing caller is
  unaffected.
- Live hot-exit serialization for notebooks (noted while building phase 69,
  2026-08-11). Notebook contents now reach the DB on two occasions: once when
  the item is added to a pane, and at close time for a dirty item (plus on save,
  to clear stale content). `Editor` also serializes on every edit, because its
  `should_serialize` sees `BufferEdited` — so a text buffer survives a CRASH
  and a notebook does not. Closing that gap means emitting the notebook's `()`
  event per edit, which is the expensive path deliberately avoided in phase 69:
  every emission runs `to_notebook(cx)` on the main thread (a deep clone of all
  cells INCLUDING outputs) up to five times a second, and a notebook with image
  outputs is megabytes. Worth doing only with a cheaper snapshot — e.g. cloning
  cell text without outputs and merging outputs from the last full encode — or
  a longer debounce of its own. Graceful quit is already covered, so this is
  crash-safety only.
- Restarting a kernel should go Restarting → Idle, not Restarting → Starting →
  Idle (user 2026-08-11, confirming bug #72). "Restarting" already covers both
  halves of the operation — killing the old process and starting the new one —
  so dropping into "Starting" afterwards is a redundant flicker that makes a
  restart look like two separate events. A fresh start (no previous kernel)
  should still show Starting. Small: the restart path needs to hold its own
  status until the kernel reports ready, rather than handing over to the
  generic launch status partway through.
- **DECLINED 2026-08-11 — do not re-propose:** keeping the SELECTED cell still
  while a cell above it grows (shift-enter runs a cell, its output appears and
  pushes the newly-selected cell out of view). The user judged it more effort
  than it is worth. Analysis, if it ever comes back: the list anchors by item
  index and paints downward, so growth below the anchor displaces everything
  after it; anchoring to the selected cell without moving the view needs a
  NEGATIVE `ListOffset::offset_in_item`, which gpui has no notion of. The cheap
  alternative is to minimally reveal the selected cell after a height change.
- Add `smooth_scrolling` to the GUI settings UI (user 2026-07-30). Phase 54
  added the setting to `default.json`, the schema and the docs, but NOT to the
  settings UI — so it's JSON-only today. It belongs in the existing **Editor →
  "Scrolling"** section (`crates/settings_ui/src/page_data.rs:1811`), right
  alongside its siblings `scroll_sensitivity`, `mouse_wheel_zoom` and
  `fast_scroll_sensitivity`, which all already have entries there — so its
  absence is a genuine gap, not an upstream convention. It is a GENERAL editor
  setting (it affects every file, not just notebooks), so it does not belong on
  the REPL & Notebooks page. Small: one `SettingsPageItem` with a
  `json_path: Some("smooth_scrolling")` + pick/place pair following the
  `mouse_wheel_zoom` boolean exactly. NOTE: `page_data.rs` is a known
  upstream-merge hotspot (phase 46) — keep the addition minimal and adjacent to
  the related entries.
