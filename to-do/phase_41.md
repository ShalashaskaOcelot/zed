# Phase 41 — Cell grouping

Kind: **new feature**. ⚠️ AWAITING USER TESTING — implementation complete
2026-12-07. Promoted from the
backlog (the LAST backlog item) to keep 5 phases in rotation after phase 33
completed. User priority: LOW ("rarely used") — if fresher backlog items
arrive before this starts, consider re-backlogging it in favour of a phase
built from those.

Group contiguous cells so they can be collapsed/expanded and acted on as a
unit — the notebook equivalent of code folding for sections (typically headed
by a markdown cell).

Primary files: `crates/repl/src/notebook/notebook_ui.rs`,
`crates/repl/src/notebook/cell.rs`.

## Tasks

- [x] Define grouping semantics: a markdown HEADING cell implicitly heads a
      group that runs until the next heading of equal/higher level (JupyterLab
      "collapsible headings" model — no new metadata needed, works with
      existing notebooks).
- [x] Collapse/expand a group from the heading cell (gutter chevron +
      keyboard shortcut in command mode); collapsed groups render the heading
      plus a "N cells hidden" placeholder.
- [x] Persist collapsed state in cell metadata the way JupyterLab does
      (`jupyter.outputs_hidden`-style key; match JupyterLab's actual key so
      state round-trips between clients).
- [x] Run-group action: run all cells in the group (reuses the sequential
      run queue from phase 10).

## How it was built (2026-12-07)

**Hidden cells keep their index.** The obvious implementation — splice hidden
cells out of the list — was rejected. The list closure indexes `cell_order`
directly, and 74 other sites in `notebook_ui.rs` assume list index equals
`cell_order` index: the selection, `selected_indices`, the run queue, the undo
stack. Renumbering around holes is exactly how the phase's own stated risk
("selection/navigation must skip hidden cells without corrupting the
bookkeeping") would have come true. Instead a hidden cell stays in the list at
its own index and renders an empty `div`, so no index anywhere changes meaning.

**Hiding is computed in one pass**, not per cell. `refresh_hidden_cells` walks
the notebook once with a stack of the collapsed heading levels in force; a
heading first ENDS any heading at its own level or shallower, then is itself
hidden if a deeper collapsed heading still applies. That is what makes nesting
work. `MarkdownCell::heading_level` reads the cached `source` rather than
rebuilding the text from its rope, because this runs for every cell every frame.

**The metadata key was verified, not guessed.** `jp-MarkdownHeadingCollapsed`,
read out of `@jupyterlab/cells` 4.2.5: a TOP-LEVEL cell metadata key, not one
under `jupyter`. JupyterLab writes `true` when collapsed and DELETES the key
when expanded rather than writing `false`, and Zed now matches that — writing
`false` would add a key JupyterLab never writes, so every expand would show as
a spurious diff in anyone else's notebook. The classic extension's
`heading_collapsed` is read for older notebooks but never written.

**Deviation from the plan:** the chevron is on the "N cells hidden" summary row
rather than in the cell's gutter. The gutter already carries the run button and
accent bar, and a second control there would crowd it; the summary row is where
the eye already goes, and clicking it expands. If the gutter is wanted instead,
that is a new item, not a reopening of this one.

**Not done, deliberately:** structural edits (delete/paste/move) do not
auto-expand a collapsed section first. What IS handled is the case that strands
a user — `set_selected_index` reveals a hidden cell before selecting it, so go
to error, go to running cell and follow mode all open the section they land in.
The structural-edit case is listed below and should become its own item if it
bites.

## Risks / gaps

- Selection/navigation must skip hidden cells without corrupting
  `selected_indices`/`cell_order` bookkeeping (multi-select, move up/down).
- Cell operations (delete/paste/undo) on a collapsed group need defined
  behaviour — simplest v1: auto-expand before structural edits.

## Verification

- [x] clippy clean; `cargo test -p repl` passes (72).

## User tests (runtime)

- [ ] `c` on a markdown heading in command mode collapses its section; the
      cells vanish and a "N cells hidden" row appears under the heading.
- [ ] Clicking that row expands the section again.
- [ ] Up/down arrows step OVER a collapsed section rather than stalling on
      cells that draw nothing.
- [ ] Nesting: collapsing `# A` also hides a `## B` inside it; collapsing
      `## B` alone hides only B's own cells, and `# C` after it is unaffected.
- [ ] `shift-r` runs exactly the selected heading's section, in order, and
      stops at the next heading of equal or shallower level.
- [ ] State survives save and reopen, and a notebook collapsed in Zed opens
      collapsed in JupyterLab (and vice versa).
- [ ] Expanding a section and saving does NOT leave a
      `jp-MarkdownHeadingCollapsed: false` key in the .ipynb — the key should
      be gone entirely.
- [ ] A cell inside a collapsed section that errors or runs reveals its
      section rather than leaving you staring at a collapsed heading.
