# Speakerdesk Style Book

One job, one component. One property, one short scale. Every visible surface in
`speakerdesk/templates/index.html` and `speakerdesk/static/style.css` must stay on
these scales and pass `tests/style_book_browser.cjs`.

## 1. Grid and Spacing (4px Swiss Baseline)

All gaps, margins, and paddings snap to a 4px grid. No odd intermediate values
(`3px`, `5px`, `7px`, `9px`, `10px`, `11px`, `14px`, `15px`, `17px`, `19px`, `22px`,
`25px`, `30px`, `35px`).

| Token | Value | Use |
| --- | --- | --- |
| `--space-1` | `4px` | Micro gaps (chip padding, chevron offset, inline cluster) |
| `--space-2` | `8px` | Default inline gap (icon + text, row buttons, compact padding) |
| `--space-3` | `12px` | Toolbar cluster gap, field internal padding, popover padding |
| `--space-4` | `16px` | Panel, card, inspector, and section padding |
| `--space-5` | `20px` | Dialog vertical rhythm and pane horizontal padding |
| `--space-6` | `24px` | Header horizontal padding, dialog padding, major section breaks |
| `--space-8` | `32px` | Empty-state and standalone-note outer padding |

Breakpoints tested on every pass: `390px` (phone), `820px` (tablet), `1100px`,
`1440px`, `1920px`, plus `600px` short desktop height.
- Below `720px`, the sidebar collapses to a `48px` rail and expands as a fixed
  overlay drawer so `<main>` keeps full usable width without horizontal overflow.
- Transcript layout switches cleanly at `@container transcript (width < 600px)`
  using `--name-col: 10.5rem` (per `7009de9` so "Speaker unassigned" never clips).

## 2. Typography (6 Sizes, 3 Weights, Grid-Locked Line Heights)

Fonts: `--sans` (`"DM Sans", "Segoe UI", system-ui, sans-serif`) for UI and
reading prose; `--display` (`Newsreader, Georgia, serif` on Montréal, `--sans` on
other palettes) for `h1`, `h2`, `.brand`, `#note-title`, and `.library-group > summary`.
Weights: `400` (regular), `500` (medium), `600` (semibold) only.

| Token | Size | Line height | Use |
| --- | --- | --- | --- |
| `--text-xs` | `11px` | `16px` (`1` in avatars) | Keycaps, avatar initials, micro indicators |
| `--text-sm` | `12px` | `16px` (`18px` prose) | Timestamps, metadata, field labels, counts, badges, status notes, compact buttons |
| `--text-base` | `14px` | `20px` | Standard UI chrome, sidebar items, buttons, menus, inputs, selects, speaker names, setting rows |
| `--text-lg` | `16px` | `24px` | Reading and writing prose (transcript passages, note editor), sidebar group headings, setup card title |
| `--text-xl` | `20px` | `28px` | Brand wordmark, all modal/dialog titles (`h2`), `#note-title`, narrow `h1` |
| `--text-2xl` | `24px` | `32px` | Page headings (`#empty h1`, `#recording-name`) |

All times, durations, counts, and numeric inputs use `font-variant-numeric: tabular-nums`.

## 3. Color, Shades, Opacity, and Elevation

Five palettes (`montreal`, `cave`, `aurora`, `ember`, `canopy`) each define six
`light-dark()` primitives: `--paper`, `--sidebar`, `--ink`, `--muted`, `--brand`,
`--line`. Speaker avatars and dots use the eight distinct `--voice` hues
(`[data-color="0".."7"]`).

Derived semantic tokens (no raw hex literals outside palette definitions):
- `--on-brand`: `light-dark(#fff, var(--sidebar))`
- `--accent`: `color-mix(in srgb, var(--brand) 13%, var(--sidebar))`
- `--hover`: `color-mix(in srgb, var(--ink) 6%, var(--sidebar))`
- `--hover-strong`: `color-mix(in srgb, var(--ink) 11%, var(--sidebar))`
- `--red`: `light-dark(#af2639, #ff9990)`
- `--record-dot`: `light-dark(#ffd4cc, #7a1826)` (high-contrast dot inside `.primary` across all palettes)
- `--backdrop`: `light-dark(#101d3240, #00000073)`
- `--shadow-sm`: `0 2px 8px var(--shadow)`
- `--shadow-md`: `0 6px 20px var(--shadow)`
- `--shadow-lg`: `0 16px 48px var(--shadow)`

Opacity scale (4 values only): `1` (default), `0.7` (keycap on `.primary`),
`0.5` (disabled quiet/secondary controls), `0.35` (off audio meter). Disabled
`.primary` and `.danger` buttons use solid muted surface (`opacity: 1`,
`background: var(--hover)`, `border-color: var(--line)`, `color: var(--muted)`)
so labels remain legible.

## 4. Radii (5 Steps)

| Token | Value | Use |
| --- | --- | --- |
| `--radius-sm` | `4px` | Keycaps, inline tags, range tracks, meter bars |
| `--radius-md` | `8px` | Buttons, inputs, selects, sidebar rows, transcript rows, inline callouts |
| `--radius-lg` | `12px` | Popover menus, cards (`.setup-card`, `.identity-suggestion`), toasts |
| `--radius-xl` | `16px` | All modal dialogs (`.settings-card`, `dialog.people-dialog`) |
| `--radius-pill` | `9999px` | Avatars, status dots, switches, circular play button, pill chips (`#follow-live`, `.review-action`) |

## 5. Icons (4 Box Sizes + Optical Normalization)

Stroke width defaults to `1.8` on Lucide's `24×24` grid. Width and height are
always equal (never distorted).

| Token | Box | Use |
| --- | --- | --- |
| `--icon-xs` | `12px` | Status dots (`#recording-dot`, `#start-meeting` dot), `.seek` play arrow, privacy lock |
| `--icon-sm` | `14px` | Disclosure chevrons, select carets, speaker pencil, footer license icon |
| `--icon-md` | `16px` | All standard UI icons (sidebar, toolbars, buttons, menus, passage actions, player, settings, close `×`) |
| `--icon-lg` | `24px` | Brand mark (`.brand svg`) only |

Optical balancing: Lucide glyphs with smaller visual footprints receive subtle
optical scaling (`scale(1.12)` on `plus`, `x`, `arrow-down`; `scale(1.06)` on
`mic`), while filled stop `square` inside `.danger` scales to `0.76` so solid
and stroke peers at the same semantic level share equal visual weight.

Alignment: Every single-line icon + text pair shares one vertical center
(`|iconCenterY - textCenterY| < 1px` measured).

## 6. Shared Components (One Job, One Component)

- **Buttons (3 heights):** `sm` (`28px`, compact inline passage & icon actions),
  `md` (`36px`, standard toolbar, sidebar, footer, menu, and dialog actions),
  `lg` (`40px`, primary form submit CTAs). Variants: `.primary`, `.quiet`,
  `.danger`, `.icon-button`, `.text-button`.
- **Selects:** Uniform `32px`/`36px` height, `--radius-md`, `1px solid var(--line)`,
  `cursor: pointer`, and hover feedback across Settings, passage retry, live
  language, playback speed, and speaker picker.
- **Modals:** `.settings-card` and every `dialog.people-dialog` share `--radius-xl`,
  `--shadow-lg`, `--backdrop`, `20px` title (`h2`), `32×32px` close `.icon-button`,
  and `24px` horizontal padding (`16px` on `<= 460px`).
- **Popovers & Toasts:** `.menu-sheet`, `#export-tools`, `.processing-info`, and
  `#notice` size to their content (`width: fit-content`, bounded `max-width`) and
  never span empty screen width.
- **Headers & Disclosures:** `#processing-summary` keeps visible button affordance
  even when displaying status text; interactive buttons inside `.processing-info`
  use accent styling distinct from passive status copy. Every disclosure `<summary>`
  outside `.tool-menu` shares one rotating triangle indicator (`::before`).
- **Inspector & Phone Player:** All text actions inside `.speaker-pane` share the
  `12px` inspector scale. Below `460px` container width, `.player-panel` switches
  to a two-row grid so `#scrub` retains full track width (`>= 120px`).
- **Contrast:** Body and UI text meet WCAG AA (`>= 4.5:1`; `>= 3.0:1` for `>= 20px`
  headings) across all five palettes in both light and dark modes.

## 7. Motion, Interaction, Surface Clarity, and Formats

- **Motion:** `--duration-fast: 120ms`, `--ease: cubic-bezier(0.2, 0, 0, 1)` for
  hover and disclosure feedback only. Saved content renders immediately with zero
  replay animation. `@media (prefers-reduced-motion: reduce)` removes transitions
  and smooth scrolling.
- **No-wrap controls:** Only plain prose wraps. Every button, summary, tab, chip,
  badge, label, and keycap enforces `white-space: nowrap` (truncating or scrolling
  when tight; parent containers may wrap rows).
- **Hover and touch parity:** Every clickable element (`button`, `a`, `summary`,
  `select`, `[role=switch]`, `.file-button`, `.import-button`, `.transcript-search`)
  uses `cursor: pointer` and produces a visible `:hover` state. Controls hidden at
  rest on hover pointers (`opacity: 0`) remain visible under `@media (hover: none)`
  and `:focus-within`.
- **Surface simplicity:** Keep controls self-evident and avoid surface tutorial
  prose; secondary explanations live on hover (`title`) or inside collapsed help
  (retaining required platform/consent notices).
- **Live state truth:** Running imports (`preparing`, `queued`, `processing`) show
  their active status in the library (never creation time) and hide `Resume
  transcription` / `Transcribe`. `#active-meeting` hides immediately when viewing
  the active live recording.
- **Formats:**
  - Scannable times (playback, transcript gutter, live language epoch): `MM:SS`.
  - Exact audio anchors (inspector hints, voice clips, note markers, tooltips): `MM:SS.mmm`.
  - Collapsed sample-exact diagnostics: `MM:SS.dddd` (intentional per `ed99e4b`).
  - Sizes: `< 1 GB` -> integer `MB`; `>= 1 GB` -> `1` decimal `GB` (ceiling for
    download quotes, rounded for disk size).
