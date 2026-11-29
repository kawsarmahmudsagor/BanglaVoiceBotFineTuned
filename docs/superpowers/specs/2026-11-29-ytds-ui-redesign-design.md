# YTDS UI redesign: standalone Studio + shared dark design system

Date: 2026-11-29. Status: approved by the user (no further review requested).

## 1. Goal

- `/studio` becomes the user-facing app: ONE standalone page, no dashboard sidebar.
- The current pages (Jobs, Review, Dataset, Settings) become the **dashboard** at `/` (hash routes, unchanged).
- Both get a modern, dark-first visual design from one shared design system.
- The processing progress view (after "Prepare TTS dataset") becomes a visual pipeline stepper with live stats, not text.
- No backend behaviour change. No pipeline change. Every current feature keeps working.

## 2. Routing

- `main.tsx` renders `StudioApp` when `location.pathname` (trailing slashes stripped) is `/studio`; otherwise the dashboard `App`.
- Dashboard nav: remove the "Studio" hash page; add an "Open Studio" link to `/studio` (opens in the same tab).
- `#/studio` hash (old bookmarks) on the dashboard redirects to `/studio`.
- Studio overflow menu (⋯) has: theme toggle, "Dashboard" link to `/`.
- The backend already serves `index.html` at `/studio` and `/studio/`.

## 3. Design system ("night edit suite")

Tokens in `src/styles/tokens.css`. Dark is the default; light remaps the same token names under
`:root[data-theme="light"]` and under `@media (prefers-color-scheme: light) { :root:not([data-theme="dark"]) }`.
Theme setting stays `system | light | dark`, key `ytds.theme`; system follows the OS.

Dark values:

| token | value | use |
|---|---|---|
| `--bg` | `#12141B` | page |
| `--surface` | `#1A1D27` | panels |
| `--surface-2` | `#242836` | raised, inputs |
| `--line` | `#343A4C` | borders |
| `--ink` | `#E8EAF2` | text |
| `--muted` | `#9AA1B5` | secondary text (≥4.5:1 on `--surface`) |
| `--accent` | `#F2A93B` | marigold: primary buttons, playhead, active step, focus ring |
| `--accent-ink` | `#1A1203` | text on accent |
| `--model-a` | `#F2A93B` | model A (same as accent) |
| `--model-b` | `#7EA6FF` | model B |
| `--deleted` | `#F0656E` | deleted ranges (hatched) |
| `--ok` | `#56D39B` | approved, kept, done |
| `--warn` | `#F5C451` | needs review |
| `--danger` | `#FF6B76` | errors, destructive |

Light values: `--bg #F3F4F8`, `--surface #FFFFFF`, `--surface-2 #ECEEF4`, `--line #D5D9E3`, `--ink #161925`,
`--muted #545B6E`, `--accent #B86E00`, `--accent-ink #FFFFFF`, `--model-a #B86E00`, `--model-b #2F5FD0`,
`--deleted #C9303B`, `--ok #1C8A5A`, `--warn #8A6100`, `--danger #C21F2E`.

Radii: `--r-sm 6px` (inputs, chips), `--r-md 10px` (cards), `--r-lg 16px` (stage, dialogs). Spacing 4/8/12/16/24/32/48.
Shadows only on raised overlays (menus, dialogs), not on every card.

Type (Google Fonts link in `index.html`, system fallbacks so it works offline):
- UI: **Hind Siliguri** 400/500/600 (Bangla + Latin). Base 15px, line-height 1.5.
- Transcripts: **Noto Serif Bengali** 400/500, 20px, line-height 1.7 — the transcript is the hero of a review card.
- Timecodes and counters only: **JetBrains Mono** 500, `font-variant-numeric: tabular-nums`.
- Sentence case everywhere; no all-caps labels.

Icons: `src/components/Icon.tsx`, one inline-SVG component (`<Icon name=… />`, 20px, `aria-hidden`, stroke
`currentColor`, Lucide-style paths) — no new npm dependency, no emoji. Icon-only buttons carry `aria-label`.

Motion: 150–220 ms ease-out transitions on user actions only. The one ambient animation is the progress
screen's active-step pulse and ring. `prefers-reduced-motion: reduce` disables both (final state shown).

CSS files: `tokens.css` (tokens + base), `components.css` (btn, input, select, chip, pill, card, dialog,
menu, progressbar, table, notice), `studio.css`, `dashboard.css`. `theme.css` is removed. Imports in `main.tsx`.

Quality floor: visible focus ring (2px `--accent`), 4.5:1 text contrast, 40px min hit targets, layout works
from 375px (Studio rail becomes a drawer below 900px), no horizontal page scroll.

## 4. Studio layout

```
┌ YTDS Studio  [Dataset ▾]  [+ New dataset]                [Export dataset] [⋯] ┐
├ Import ─ Edit ─ Preview ─ Prepare ─ Review ─ Export ──────────────────────────┤  step header
│ Videos   │                                                                    │
│ ▸ vid 1  │             stage (changes with step)                              │
│   12/40  │                                                                    │
│ + Add    │                                                                    │
└──────────┴────────────────────────────────────────────────────────────────────┘
```

- **Top bar**: product name, dataset select, "New dataset" (popover form: name, speaker; same API call as today),
  "Export dataset" button (opens Export step for the dataset), overflow menu.
- **Step header**: the six steps are a real sequence, shown as a connected stepper for the selected video.
  Current step lit in accent, finished steps in `--ok`, future steps muted. Steps are display + navigation only
  where navigation is valid (Edit ↔ Preview while `awaiting_cut`; Review/Export when `done`).
- **Video rail** (left, 280px): list of the dataset's Studio videos: title (Bangla-capable), duration, status chip,
  `approved/total` once done. Bottom: add card — URL field + Add button, and drop zone / "Choose file" (same upload
  as today with progress bar).
- **Stage**: by step:
  - `Import`: empty state ("Paste a YouTube link or drop a video to start.") or upload/fetch progress.
  - `Edit`: large video (16:9, `--r-lg`), transport row (timecode `cur / dur`, Split (S), Delete segment, Restore,
    Live preview toggle), then the segment timeline with waveform-like track: kept segments in `--surface-2`,
    deleted in `--deleted` with diagonal hatch, playhead marigold. RangeEditor (Delete from / Delete to + rows)
    sits below in a collapsible "Exact times" section. Primary button: "Preview edited video".
  - `Preview`: EditedPlayer with the virtual timeline; summary "Deleted m:ss · Remaining m:ss"; buttons
    "Back to editing" and primary "Prepare TTS dataset".
  - `Prepare`: progress screen (§5).
  - `Review`: clip grid (§6).
  - `Export`: dataset export panel (§7).
- All behaviour of the current CutPanel / EditedPlayer / SegmentTimeline / useSkipLoop / RangeEditor is kept.

Step derivation — pure function `studioStep(video, upload, view): Step` in `src/studio/steps.ts`:
- uploading or status `fetching` → `import`
- `awaiting_cut` → `edit` or `preview` (local view state)
- `queued` / `running` / `failed` / `skipped` → `prepare`
- `done` → `review`, or `export` when the user opened it
- no video selected → `import`

## 5. Progress screen (Prepare step)

`src/studio/progressModel.ts` (pure, tested) maps the 11 backend stages to six user steps:

| step | label | stages | weight |
|---|---|---|---|
| fetch | Get video | download, cut | 5 |
| clean | Clean audio | separate | 15 |
| speech | Find speech | pieces | 5 |
| transcribe | Transcribe | transcribe_a, transcribe_b | 45 |
| punct | Punctuate | punctuate_pieces | 15 |
| build | Build clips | group, quality, select, punctuate | 15 |

- A step's fraction = mean of its stages' fractions (done = 1; else `progress.done/total`; else 0).
- Overall % = Σ weight·fraction / 100, rounded; 100 only when every stage is done.
- Step state: `done` (all stages done), `active` (contains `currentStage` and status running/queued),
  `failed` (contains currentStage and status failed), `stopped` (status skipped), `waiting`.
- GPU line from currentStage: separate → "Vocal separation model", transcribe_a → "Model A (Qwen)",
  transcribe_b → "Model B (Whisper)", quality → "Quality model", punctuate_pieces / punctuate → "LLM (gemma)";
  other stages → no GPU line.

Component `PrepareProgress` (`src/studio/PrepareProgress.tsx`):
```
     ╭──────╮   Preparing "<title>"                    ETA 6:40
     │ 62 % │   On GPU: Model B (Whisper)
     ╰──────╯   Pieces 184   Kept 31   Dropped 4
  ● Get video ........... done
  ● Clean audio ......... done
  ◉ Transcribe   A ███████████ 184/184 pieces   B ██████░░░ 120/184 pieces
  ○ Punctuate
  ○ Build clips
  [kept/dropped clip strip]                                     [Stop]
```
- Ring: SVG circle, stroke `--accent`, animates `stroke-dashoffset` (CSS transition 400 ms). `role="progressbar"`
  with `aria-valuenow`.
- Vertical stepper: connector line fills `--ok` for done steps; active node pulses (2 s, reduced-motion off).
  Active step shows its sub-bars: per-stage bar with `n/N pieces|clips` (same units as ProgressRow) or `%`.
  Transcribe shows A bar in `--model-a`, B bar in `--model-b`.
- Stats: pieces = progress.transcribe_a.total when known; kept / dropped from VideoState; ETA from `eta_s`.
- Clip strip: a row of small ticks, one per kept (`--ok`) and dropped (`--muted`) clip, max 120 ticks (scaled).
- Failed: step shows error text + "Retry"; skipped: "Stopped" + "Resume" (same API calls as today).
- Done: ring shows 100 %, then the Studio auto-advances to Review (existing reload behaviour).
- Data: existing `useJobEvents` live VideoState; falls back to StudioVideo.stages when live has no entry.

## 6. Review step

- `StudioReview` restyled as a responsive card grid (1 column < 900px, 2 columns ≥ 1280px).
- Filter chips at top: Needs review (default), Approved, Rejected, All — with counts; plus "Approve all
  visible"? **No** (manual approval rule stays: each clip approved by the user individually).
- ReviewCard: play button + mini waveform, timecodes in mono, transcript in Noto Serif Bengali (editable textarea
  styled as the same text), source badge "Model A" / "Model B" in model colours, reason chip, actions:
  Approve (primary/ok), Reject (ghost danger), "Use model A/B text" when the other text differs.
- All ReviewCard behaviour (edit save, approve/reject, model swap, keyboard handling) unchanged; the dashboard
  Review page uses the same restyled card.

## 7. Export step (in Studio)

- `ExportPanel` (`src/studio/ExportPanel.tsx`): dataset stats (clips kept, hours, unreviewed count from
  `getStats`), "Export dataset" button → `exportDataset`, 409 unreviewed → existing `UnreviewedDialog` flow,
  progress from the WebSocket `export` stage, summary via existing `summaryText`. Reuses Dataset page helpers
  (move `summaryText`, `unreviewedOf`, `UnreviewedDialog`, `formatHours`, `plural` to `src/exportHelpers.tsx`
  and import them in both places).

## 8. Dashboard

- Same tokens and components. Sidebar nav (icons + labels), top bar with dataset picker, as today.
- Jobs: ProgressRow strip cells use step colours (done `--ok`, active `--accent`, idle `--surface-2`).
- Review, Dataset, Settings: restyled via shared components, no behaviour change.

## 9. Testing

- Existing tests stay green; update only label/selector changes that the redesign causes.
- New unit tests: `progressModel` (fractions, weights, states, GPU line), `studioStep`, route choice in
  `main` (`pickApp(pathname)`), `PrepareProgress` render (ring value, active step sub-bars, failed retry button),
  `ExportPanel` (409 → dialog), dashboard `#/studio` redirect.
- `npm test`, `npm run typecheck`, `npm run build` must pass. Backend untouched (`uv run pytest -q -m "not gpu"`
  still green).

## 10. Delivery

- Branch `feat/ui-redesign` in worktree `.claude/worktrees/ytds-studio`; merge to main locally; rebuild
  `frontend/dist` on the live checkout; the live 8765 server serves the new build (no restart needed for static
  files, restart anyway to be safe). Push only with the user's OK.
