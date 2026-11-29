# YTDS UI Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Standalone `/studio` user app and a dashboard at `/`, both on one modern dark-first design system, with a visual pipeline progress screen.

**Architecture:** `main.tsx` picks `StudioApp` or the dashboard `App` by pathname. Shared tokens/components CSS replace `theme.css`. Studio code moves from `pages/Studio.tsx` into `src/studio/` (shell, step header, rail, stages, progress, export). Pure logic (`progressModel`, `studioStep`, `pickApp`) is unit-tested.

**Tech Stack:** React 18, TypeScript 5.8, Vite 6, Vitest 3 + Testing Library, plain CSS. No new npm packages.

**Spec:** `docs/superpowers/specs/2026-11-29-ytds-ui-redesign-design.md`

## Global Constraints

- All paths below are relative to `youtube-tts-dataset/frontend/`.
- No backend change. No new npm dependency. No emoji icons.
- Token names and hex values exactly as spec §3. Fonts: Hind Siliguri (UI), Noto Serif Bengali (transcripts), JetBrains Mono (timecodes/counters only).
- Sentence case; no all-caps labels; no `→` in button text.
- Existing behaviour of CutPanel/EditedPlayer/SegmentTimeline/useSkipLoop/RangeEditor/ReviewCard/StudioReview/Dataset export is preserved; existing tests change only where a label/selector changed, never to drop an assertion of behaviour.
- New-pipeline clips are never auto-approved; no "approve all" control.
- Verification for every task: `npm test`, `npm run typecheck`, `npm run build` all pass.
- Never run GPU tests. Never touch the main checkout or its `var/`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

- Narrow screens (375px): Studio rail becomes a drawer; timeline and transport wrap; no horizontal scroll.
- Light theme: every token remapped; marigold on white uses the darker `#B86E00`.
- Reduced motion: ring transition and pulse disabled.
- Dataset switch while a video is processing: stage shows the new dataset, no stale progress (keep the existing seq/datasetRef guards).
- Old bookmark `#/studio` on the dashboard goes to `/studio`.

---

### Task 1: Design system foundation, icons, route split

**Files:**
- Create: `src/styles/tokens.css`, `src/styles/components.css`, `src/styles/dashboard.css`, `src/styles/studio.css` (empty placeholder with a header comment; filled in Task 2), `src/components/Icon.tsx`, `src/routes.ts`, `src/__tests__/routes.test.ts`
- Modify: `index.html` (fonts link: Hind Siliguri 400;500;600, Noto Serif Bengali 400;500, JetBrains Mono 500; title "YTDS"), `src/main.tsx`, `src/App.tsx`, `src/__tests__/currentPage.test.ts`
- Delete: `src/theme.css` (after porting every class it defines that is still used — grep `className` usages)

**Interfaces:**
- Produces: `pickApp(pathname: string): "studio" | "dashboard"` in `src/routes.ts` (`/studio`, `/studio/` → studio; else dashboard). `Icon` component: `export function Icon({ name, size = 20, className }: { name: IconName; size?: number; className?: string })`, `IconName` union including at least: `play, pause, scissors, trash, undo, eye, upload, link, plus, check, x, download, settings, list, film, chevronDown, more, sun, moon, monitor, alert, refresh, stop, sparkles, cpu, waveform, external`.
- Produces CSS component classes used by later tasks: `.btn`, `.btn--primary`, `.btn--ghost`, `.btn--danger`, `.btn--ok`, `.btn--small`, `.btn--icon`, `.input`, `.select`, `.field`, `.chip`, `.chip--on`, `.pill pill--<status>` (fetching, awaiting_cut, queued, running, done, failed, skipped), `.card`, `.notice`, `.notice--error`, `.bar` / `.bar__fill`, `.menu`, `.dialog`, `.empty`, `.muted`, `.num` (mono tabular), `.visually-hidden`, `.bn-serif` (Noto Serif Bengali transcript text).

- [ ] **Step 1: Failing test** `routes.test.ts`: `pickApp("/studio")`, `pickApp("/studio/")` → `"studio"`; `pickApp("/")`, `pickApp("/index.html")`, `pickApp("/studios")` → `"dashboard"`.
- [ ] **Step 2: Run** `npx vitest run src/__tests__/routes.test.ts` → FAIL.
- [ ] **Step 3: Implement** `routes.ts`; `main.tsx` renders `<StudioApp/>` for studio else `<App/>`. Until Task 2 exists, `StudioApp` is created as `src/studio/StudioApp.tsx` that renders the existing `Studio` page wrapped in a minimal top bar with its own dataset loading (move the dataset list/selection/theme logic from `App.tsx` into a shared hook `src/useDatasets.ts` exporting `useDatasets()` → `{datasets, dataset, datasetId, selectDataset, reloadDatasets, onDatasetCreated, loadError}` and `src/useTheme.ts` exporting `useTheme()` → `[theme, cycleTheme]`, keys `ytds.dataset`, `ytds.theme` unchanged).
- [ ] **Step 4: Dashboard** `App.tsx`: remove the studio page from `PAGES`; nav items get icons; add "Open Studio" link (`href="/studio"`, icon `external`). If hash is `#/studio` (or `#studio`), `window.location.replace("/studio")`. `currentPage()` no longer returns "studio" (update `currentPage.test.ts`: `/studio` path now handled by `pickApp`; hash `studio` → falls back to "jobs" in `currentPage`, redirect tested by a new test asserting `location.replace` called).
- [ ] **Step 5: Tokens + components CSS** per spec §3 (dark default, light remaps, focus ring, reduced-motion base rule, 40px min hit target on `.btn`/`.input`/`.select`). Port all classes from `theme.css` still referenced by pages/components into `components.css` / `dashboard.css` (dashboard shell: `.app`, `.nav`, `.nav__link`, `.main`, `.topbar`, tables, ProgressRow `.prow`/`.strip`, review/dataset/settings page classes) restyled to the new tokens; keep class names so markup changes stay minimal. Import order in `main.tsx`: tokens, components, dashboard, studio.
- [ ] **Step 6: Verify** `npm test`, `npm run typecheck`, `npm run build` → PASS.
- [ ] **Step 7: Commit** `feat(ytds-ui): dark design system, icon set, standalone /studio route`.

### Task 2: Studio shell — top bar, step header, video rail, edit & preview stages

**Files:**
- Create: `src/studio/StudioApp.tsx` (replace Task 1 stub), `src/studio/TopBar.tsx`, `src/studio/StepHeader.tsx`, `src/studio/VideoRail.tsx`, `src/studio/EditStage.tsx` (the current `CutPanel`, both edit and preview steps), `src/studio/steps.ts`, `src/__tests__/steps.test.ts`; fill `src/styles/studio.css`
- Modify: move remaining logic of `src/pages/Studio.tsx` into the studio files, then delete `src/pages/Studio.tsx`; update `src/__tests__/Studio.test.tsx` imports/labels (behaviour assertions kept).

**Interfaces:**
- Produces: `type Step = "import" | "edit" | "preview" | "prepare" | "review" | "export"`; `studioStep(video: StudioVideo | null, uploading: boolean, view: "edit" | "preview", wantExport: boolean): Step` (rules spec §4). `STEP_ORDER: Step[]` and `STEP_LABEL: Record<Step, string>` = Import, Edit, Preview, Prepare, Review, Export.
- `EditStage` props: `{ datasetId: string; video: StudioVideo; view: "edit" | "preview"; onView: (v: "edit" | "preview") => void; onStarted: () => void }` — view state lifted to StudioApp so the step header reflects it.
- StudioApp renders the `prepare` stage via a placeholder that Task 3 replaces with `PrepareProgress` (until then keep the existing stage list markup), and the `review` stage with existing `StudioReview`, `export` stage placeholder text until Task 4.

- [ ] **Step 1: Failing test** `steps.test.ts`: null video → import; uploading → import; fetching → import; awaiting_cut + view edit → edit; awaiting_cut + preview → preview; queued/running/failed/skipped → prepare; done → review; done + wantExport → export; `wantExport` on a non-done video is ignored (running + wantExport → prepare).
- [ ] **Step 2: Run** → FAIL. **Step 3:** implement `steps.ts`. **Step 4:** run → PASS.
- [ ] **Step 5: Build the shell** per spec §4: top bar (product name "YTDS Studio", dataset select, New dataset popover form, Export dataset button sets wantExport for the selected done video — disabled when the dataset has no done video, overflow menu with theme toggle + "Dashboard" link `/`), step header (connected stepper, aria-current="step" on current, clickable only for valid moves: edit↔preview while awaiting_cut, review↔export while done), video rail (list + add card with URL form + drop zone/choose file + upload progress), stage container. Below 900px the rail is a drawer toggled by a "Videos" button. Keep all data logic from the old page (seq guards, polling, live signature reload, duplicate 409 handling, upload). Edit stage visuals per spec §4 (large video, transport row with icons, hatched deleted segments, marigold playhead, "Exact times" `<details>` containing RangeEditor).
- [ ] **Step 6: Verify** all three commands → PASS. **Step 7: Commit** `feat(ytds-ui): studio shell with step header, video rail, restyled edit and preview`.

### Task 3: Prepare progress screen

**Files:**
- Create: `src/studio/progressModel.ts`, `src/studio/PrepareProgress.tsx`, `src/__tests__/progressModel.test.ts`, `src/__tests__/PrepareProgress.test.tsx`
- Modify: `src/studio/StudioApp.tsx` (use PrepareProgress for the prepare step), `src/styles/studio.css`

**Interfaces:**
- Produces in `progressModel.ts`:
  - `type StepKey = "fetch" | "clean" | "speech" | "transcribe" | "punct" | "build"`
  - `PROGRESS_STEPS: { key: StepKey; label: string; stages: Stage[]; weight: number }[]` (values spec §5 table)
  - `stageFraction(v: Pick<VideoState, "stages" | "progress">, s: Stage): number` (0..1)
  - `overallPercent(v): number` (integer; 100 only when all stages done)
  - `stepState(v: Pick<VideoState, "stages" | "progress" | "status" | "currentStage">, key: StepKey): "done" | "active" | "failed" | "stopped" | "waiting"` — `stopped` for the step containing currentStage when status skipped (other unfinished steps `waiting`)
  - `gpuTenant(stage: Stage | null): string | null` (labels spec §5)
- `PrepareProgress` props: `{ video: VideoState; onRetry: () => void; onStop: () => void; busy?: boolean }`. StudioApp builds the VideoState from the live entry or, if absent, from StudioVideo (`progress: {}`, `currentStage: first unfinished stage`, `eta_s: null`, `kept: clips.kept`, `dropped: clips.dropped`).

- [ ] **Step 1: Failing tests** `progressModel.test.ts`: all stages done → 100 and every step done; nothing done → 0; download+cut done only → 5; transcribe_a done + transcribe_b progress 50/100 with earlier stages done → 5+15+5+45·0.75 = 58.75 → 59; currentStage transcribe_b running → transcribe active, punct waiting; failed on separate → clean failed; skipped on pieces → speech stopped; `gpuTenant("transcribe_b") === "Model B (Whisper)"`, `gpuTenant("group") === null`.
  `PrepareProgress.test.tsx`: ring `role="progressbar"` with `aria-valuenow` = overallPercent; active transcribe step shows two sub-bars labelled "Model A" and "Model B" with text `120/184 pieces`; failed video shows its error and a "Retry" button that calls onRetry; running shows "Stop" calling onStop; kept/dropped numbers shown.
- [ ] **Step 2: Run** → FAIL. **Step 3:** implement model + component per spec §5 (SVG ring with CSS `stroke-dashoffset` transition, vertical stepper with connector, active pulse via CSS keyframes disabled under reduced motion, stats row in mono, clip strip ≤120 ticks scaled). **Step 4:** run → PASS.
- [ ] **Step 5: Verify** all three commands. **Step 6: Commit** `feat(ytds-ui): visual pipeline progress for Prepare step`.

### Task 4: Review grid, ReviewCard restyle, Studio export

**Files:**
- Create: `src/exportHelpers.tsx` (moved `summaryText`, `unreviewedOf`, `UnreviewedDialog`, `formatHours`, `plural` from `pages/Dataset.tsx`), `src/studio/ExportPanel.tsx`, `src/__tests__/ExportPanel.test.tsx`
- Modify: `src/components/StudioReview.tsx`, `src/components/ReviewCard.tsx`, `src/pages/Dataset.tsx` (import helpers), `src/studio/StudioApp.tsx`, `src/styles/studio.css`, `src/styles/components.css`, tests importing moved helpers.

**Interfaces:**
- `ExportPanel` props: `{ dataset: DatasetSummary }`. Uses `getStats`, `exportDataset`, `useJobEvents` export progress, exactly as the Dataset page export section does (read it and mirror its flow, including skip-unreviewed retry).

- [ ] **Step 1: Failing test** `ExportPanel.test.tsx`: renders kept clips/hours from mocked `getStats`; clicking "Export dataset" with `exportDataset` rejecting `ApiError(409, {unreviewed: 3})` opens the dialog mentioning 3; choosing skip calls `exportDataset` again with the skip flag the Dataset page uses.
- [ ] **Step 2: Run** → FAIL. **Step 3:** move helpers, implement ExportPanel, wire Studio export step (+ "Back to review"). **Step 4:** run → PASS.
- [ ] **Step 5: Restyle review** per spec §6: StudioReview filter chips with counts and card grid; ReviewCard visual structure (play button + waveform, mono timecodes, `.bn-serif` transcript, model badge with `--model-a`/`--model-b`, reason chip, Approve `.btn--ok`, Reject ghost danger, "Use model X text"). Markup changes keep the accessible names existing tests use, or update the tests' selectors only.
- [ ] **Step 6: Verify** all three commands. **Step 7: Commit** `feat(ytds-ui): review grid, restyled review card, export inside Studio`.

### Task 5: Dashboard pages restyle + docs

**Files:**
- Modify: `src/pages/Jobs.tsx`, `src/components/ProgressRow.tsx`, `src/pages/Review.tsx`, `src/pages/Dataset.tsx`, `src/pages/Settings.tsx`, `src/styles/dashboard.css`, `youtube-tts-dataset/README.md` (UI section: `/studio` user app, `/` dashboard)

- [ ] **Step 1:** Restyle per spec §8 using shared components: page headers, card sections, tables with sticky header and row hover, ProgressRow strip colours (done `--ok`, active `--accent`, idle `--surface-2`), status pills, Settings form layout two-column ≥ 900px. No behaviour change.
- [ ] **Step 2:** README update.
- [ ] **Step 3: Verify** all three commands. **Step 4: Commit** `feat(ytds-ui): dashboard restyle on the shared design system`.
