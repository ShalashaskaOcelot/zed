# Phase 74 — Markdown cells share the code cells' width

⚠️ AWAITING USER TESTING — implemented 2026-12-07.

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

- [x] Give markdown the same horizontal box as code: same gutter, same flex
      gap, same left and right content insets, so rendered markdown starts and
      ends on exactly the same x as code text.
- [x] Do NOT give markdown the card's border or background — those should stay
      specific to code cells. Only the geometry is shared.
- [x] Factor the shared measurements rather than copying the literals, so the
      two cannot drift apart again. One place that both render paths read.
- [x] Apply the same box to the markdown EDITOR (edit mode), not just the
      rendered output — otherwise text shifts sideways when entering edit mode.
- [x] Check raw cells, which share this layout and would otherwise be the one
      kind left edge to edge.
- [x] `./script/clippy` clean and `cargo test -p repl` passes (72).

## User tests (runtime)

- [ ] Rendered markdown starts and ends on the same left/right edge as the code
      in the cells above and below it.
- [ ] Entering edit mode on a markdown cell does not shift its text sideways.
- [ ] Markdown still has NO code-cell border or background box around it.
- [ ] A long markdown paragraph wraps at the code width rather than the window
      width.
- [ ] Raw cells line up too.

## How it was built (2026-12-07)

One function, `cell_content_box`, now owns the horizontal geometry, and all
four render paths go through it — the code card, the markdown editor, rendered
markdown, and raw cells. The bug was precisely that markdown used `p_3` while
code used `px_5` plus a 1px border, so the two could drift; now they cannot
without changing one place.

The 1px border is kept on the non-code cells with
`border_color(border_transparent)` rather than dropped. It occupies real width,
so markdown drawn without one would sit a pixel inboard of the code beside it —
the geometry has to include it even though nothing is drawn. Markdown and raw
cells get no border colour and no background; the card look stays code-only.

Raw cells also had `pr_2` on their row where every other cell kind had `pr_6`,
so they were wider on the right as well. Now `pr_6` like the rest.

**Uncertainty worth flagging at test time.** By code inspection the gap was
`px_5` + 1px against `p_3`, about 9px a side. The screenshot that prompted this
looked like a bigger difference than that. If markdown and code still do not
line up after this change, the remaining delta has a second cause that static
reading did not reveal — say so rather than assuming this fixed it, and it
becomes its own item.

## Risks / gaps

- Markdown containing wide content (tables, images, long code fences) now has
  less room; check one of each rather than only prose.
- The notebook's own gutter and the cell's selection background must still span
  the full row — only the CONTENT inset changes, not the row.
