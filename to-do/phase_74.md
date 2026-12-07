# Phase 74 — Markdown cells share the code cells' width

Kind: **change to existing behaviour** — the deliverable IS the change, so this
stays open until the user confirms markdown actually lines up with code.

Requested by the user 2026-12-07 with a screenshot. Promoted straight from the
request rather than parked, since the runway was below the floor of 5.

## The problem

A markdown cell runs edge to edge while a code cell sits in an inset, bordered
card. Prose is therefore visibly wider than the code above and below it, and the
column of cells has no common left or right edge — the eye has nothing to track
down the page.

## Where the width comes from (code inspection 2026-12-07)

`CodeCell::render` (`cell.rs`) builds its row as:

    h_flex().w_full().pr_6().gap(DynamicSpacing::Base08)
      .child(gutter)                       // w = GUTTER_WIDTH (38px)
      .child(div().py_1p5().w_full().child(
          div().py_3().px_5().rounded_lg().border_1()
               .bg(editor_background)      // the card
               .child(editor)))

So a code cell's text is inset by the gutter, the flex gap, the card's `px_5`,
and the row's `pr_6` on the right. `MarkdownCell::render` has the gutter but
none of the horizontal padding, which is the whole discrepancy.

## Tasks

- [ ] Give markdown the same horizontal box as code: same gutter, same flex
      gap, same left and right content insets, so rendered markdown starts and
      ends on exactly the same x as code text.
- [ ] Do NOT give markdown the card's border or background — those should stay
      specific to code cells. Only the geometry is shared.
- [ ] Factor the shared measurements rather than copying the literals, so the
      two cannot drift apart again. One place that both render paths read.
- [ ] Apply the same box to the markdown EDITOR (edit mode), not just the
      rendered output — otherwise text shifts sideways when entering edit mode.
- [ ] Check raw cells, which share this layout and would otherwise be the one
      kind left edge to edge.
- [ ] `./script/clippy` clean and `cargo test -p repl` passes.

## User tests (runtime)

- [ ] Rendered markdown starts and ends on the same left/right edge as the code
      in the cells above and below it.
- [ ] Entering edit mode on a markdown cell does not shift its text sideways.
- [ ] Markdown still has NO code-cell border or background box around it.
- [ ] A long markdown paragraph wraps at the code width rather than the window
      width.
- [ ] Raw cells line up too.

## Risks / gaps

- Markdown containing wide content (tables, images, long code fences) now has
  less room; check one of each rather than only prose.
- The notebook's own gutter and the cell's selection background must still span
  the full row — only the CONTENT inset changes, not the row.
