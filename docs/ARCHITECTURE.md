# Gaze Reader — Architecture & Module Contracts

Gaze Reader is a browser app (plus a Chrome extension) that watches your eyes through
the webcam while you read and **turns the page — scrolls — when you reach the bottom**.
**Dewey**, a tiny nerd avatar, sits in the corner reading along with you.

Everything runs locally. Video never leaves the device. The MediaPipe face-landmarker model file
(data, ~3.8 MB) ships with the app and the extension: `scripts/fetch-face-model.mjs` downloads it
at build time into `public/mediapipe/models/` and refuses a file whose SHA-256 isn't the pinned
one, and `faceTracker.ts` loads it from the app's own origin (`FACE_LANDMARKER_MODEL_PATH`),
falling back to Google's storage only when the server says that copy is missing (not when it
can't be reached or answers with an error: that is reported as `model-load-failed`). The built web
app carries a Content-Security-Policy meta tag (vite.config.ts): scripts from the app's own files,
WebAssembly and the hashed inline theme script only.

```
 camera ─► FaceLandmarker ─► EyeFeatures ─► GazeModel (ridge regression, calibrated)
                                                   │
 mouse ───────────────────────────────┐            ▼
 simulated reader (demo) ─────────────┴──► GazeSample stream (One Euro smoothed)
                                                   │
                         FixationDetector ◄────────┘
                                │ Fixation
                         LineTracker (HMM over the visible text lines, return-sweep aware,
                                │      learns vertical drift)            ▲
                                │ LineEstimate                           │ LineLayout
                         PageEndDetector ──► decision ──► ScrollController ──► ReaderView
                                                                         (measureLines)
            EventBus (typed, src/core/events.ts) connects everything ──► Dewey, HUD, debug overlay
```

Lighting (webcam only, see "Lighting robustness" under *As built*):

```
 FeatureFrame.lighting (17 numbers, ~6.7 Hz) ─► LightingWatch ─┬─► 'lighting-state' (1 Hz: flags, distance)
                                                                └─ changed / restored vs calibration ─┐
 EyeFeatures.openness + .squint, predicted y ─► AppearanceMonitor ── lid step ────────────────────────┤
                                                                                                      ▼
                              LineTracker.appearanceChangedAt(t) ◄── 'appearance-changed' { t: onset }
 light changed, or |driftY| ≥ 1.5 lines for 20 s ─► quick 5-dot refresh offer (rate-limited, at a pause)
```

## Ground rules for every module

* **Contracts**: `src/types.ts` is the single source of truth for shared types. Do not edit it.
  If a contract is insufficient, add a local helper type in your own file and say so in your
  final report — the integrator reconciles.
* **Only write files you own** (table below). Read anything.
* **Language**: TypeScript, `strict`, no `any` (use `unknown` + narrowing). ES2022, DOM lib.
  `verbatimModuleSyntax` is on → use `import type { … }` for type-only imports.
  Relative imports without extensions (`'../types'`).
* **Time** is `performance.now()` ms. **Positions** are viewport CSS px (clientX/Y space).
* **Styling**: modules that render UI must be *self-contained* — inject their own `<style>`
  (CSS in a TS string) into the mount root (works in `document.head` or a `ShadowRoot`). Never rely
  on `src/styles/app.css`. Prefix every class with `gr-` (`CSS_PREFIX`). Use `Z` from
  `src/core/constants.ts` for z-index. Put `data-gr-ignore` (`IGNORE_ATTR`) on every UI root so
  line measurement skips it. Respect `prefers-reduced-motion`. Support light & dark (read CSS custom
  properties with fallbacks; see "Theme tokens" below).
* **Mountable**: UI components take `mount(parent: HTMLElement | ShadowRoot)` so the extension can
  put them in a shadow root.
* **Storage**: use `readJSON/writeJSON` from `src/core/storage.ts` (never-throwing wrappers). Keys are
  auto-prefixed with `gazeReader.`.
* **Settings**: read via a `getSettings: () => AppSettings` callback; react to the `settings-changed`
  event. Request changes by emitting `settings-patch`. Never write settings storage yourself.
* **No new npm dependencies.** Installed: `@mediapipe/tasks-vision@1.0.1`, `jszip`, `pdfjs-dist@6`,
  `vite@8`, `vitest@5`, `typescript@7`, `jsdom`, `@types/chrome`.
* **Tests**: vitest. Put tests next to code as `*.test.ts`. Pure-logic tests run in node; DOM tests
  start with `// @vitest-environment jsdom`. jsdom has no layout — mock `getClientRects` /
  `getBoundingClientRect` when needed.
* **Checks** (run from `C:\Users\lance\Documents\gaze-reader`):
  `npx tsc --noEmit -p tsconfig.json` (errors in files you don't own are not yours — other agents are
  writing concurrently) and `npx vitest run <your paths>`.
* Privacy: no analytics, no remote logging, no network calls except the model URL constant
  (and user-requested book URLs in the reader).

### Theme tokens (CSS custom properties on `:root`, set by the app shell; always provide fallbacks)

`--gr-bg`, `--gr-fg`, `--gr-muted`, `--gr-accent`, `--gr-accent-fg`, `--gr-surface`, `--gr-border`,
`--gr-shadow`, `--gr-font-reading`, `--gr-font-ui`. `data-theme` on `<html>` is one of
`light | sepia | dark` (the shell resolves `auto`).

## Shared foundation (already written — do not modify)

| File | Exports |
|---|---|
| `src/types.ts` | All shared contracts |
| `src/core/events.ts` | `createEventBus(): EventBus` |
| `src/core/settings.ts` | `DEFAULT_SETTINGS`, `sanitizeSettings(x)`, `createSettingsStore(bus, {persist?, initial?}): SettingsStore` (`get`, `update`, `reset`; listens to `settings-patch`) |
| `src/core/storage.ts` | `readJSON`, `writeJSON`, `removeKey` |
| `src/core/constants.ts` | `STORAGE_PREFIX`, `CSS_PREFIX`, `Z`, `FACE_LANDMARKER_MODEL_URL`, `MEDIAPIPE_WASM_DIR`, `IGNORE_ATTR`, `BUDDY_NAME` |
| `src/signal/oneEuro.ts` | `OneEuroFilter`, `OneEuroFilter2D` (`filter(x, y, tMs): Point`, `reset()`, `setParams()`), `GAZE_ONE_EURO` |

## Module ownership & exact public APIs

### A · Face & gaze sources — `src/gaze/{camera,faceTracker,features,headPose,webcamGazeSource,mouseGazeSource}.ts`

```ts
// features.ts — pure, unit-tested
export const FEATURE_NAMES: readonly string[];
export interface LandmarkLike { x: number; y: number; z: number }
export interface BlendshapeLike { categoryName: string; score: number }
export function extractEyeFeatures(
  landmarks: readonly LandmarkLike[],            // 478 MediaPipe face landmarks (with iris)
  blendshapes: readonly BlendshapeLike[] | null,
  transformMatrix: readonly number[] | null,     // 4x4 column-major facial transformation matrix
): EyeFeatures | null;
export function frameQuality(f: EyeFeatures | null): number; // 0..1

// headPose.ts — pure
export function headPoseFromMatrix(m: readonly number[]): HeadPose;

// faceTracker.ts
export class TrackerError extends Error { readonly code: TrackerErrorCode; constructor(code, message?) }
export interface CameraFeatureSourceOptions {
  wasmBaseUrl?: string;      // default: new URL(MEDIAPIPE_WASM_DIR, document.baseURI).href
  modelAssetPath?: string;   // default: FACE_LANDMARKER_MODEL_URL
  delegate?: 'GPU' | 'CPU';  // default GPU, automatic fallback to CPU on failure
  video?: HTMLVideoElement;  // optional element to render into; otherwise one is created (hidden)
}
export class CameraFeatureSource implements FeatureSource {
  constructor(opts?: CameraFeatureSourceOptions);
  start(): Promise<void>;    // idempotent; rejects with TrackerError
  stop(): void;              // stops tracks, cancels loop; keeps the loaded model for fast restart
  onFrame(cb): Unsubscribe;
  readonly running: boolean;
  readonly video: HTMLVideoElement | null;   // for the camera preview
  readonly fps: number;                      // processed frames per second (EMA)
  readonly lastLandmarks: readonly LandmarkLike[] | null; // for preview overlays
}

// webcamGazeSource.ts — FeatureSource + GazeModel → GazeSample
export class WebcamGazeSource implements GazeSource {
  readonly kind: 'webcam';
  constructor(opts: { features: FeatureSource; getModel: () => GazeModel | null; filter?: Partial<OneEuroParams> });
  start(); stop(); onSample(cb); readonly running: boolean;
}
// Emits one GazeSample per FeatureFrame. valid=false when: no face, blink > 0.5, no model, prediction
// null. Smoothing: OneEuroFilter2D; reset the filter after >300 ms of invalid frames.
// confidence = frame.quality (0 when invalid). Does NOT own the FeatureSource lifecycle
// (start() only subscribes; the controller starts/stops the camera).

// mouseGazeSource.ts
export class MouseGazeSource implements GazeSource {
  readonly kind: 'mouse';
  constructor(opts?: { noisePx?: () => number; target?: Window; hz?: number });
}
// Emits at `hz` (default 30) from the last pointer position + Gaussian noise (Box–Muller),
// valid=false when the pointer has left the window or before the first move.
```

Feature-engineering guidance (from the MediaPipe 478-point mesh; indices refer to the subject's
anatomical sides): iris centers **468** (right eye) and **473** (left eye); right eye corners **33**
(outer) / **133** (inner), lids **159** (upper) / **145** (lower); left eye corners **362** (inner) /
**263** (outer), lids **386** / **374**. For each eye, project the iris onto the corner axis → `u`
(0 = inner … 1 = outer, normalized by eye width) and the perpendicular offset relative to the lid
midpoint → `v` (normalized by eye width); lid aperture → `open`. Add head pose (yaw, pitch, roll,
tx, ty, tz), face scale and blendshapes `eyeLookUp/Down/In/Out_{Left,Right}` and
`eyeBlink_{Left,Right}` when present (fill 0 when blendshapes are missing so the vector length stays
constant). Mirror nothing: features are in raw image space; the model learns the mapping.

**Vertical gaze must not come from the lids** (revised in 1.1, after beta testers saw lamps shift
the reading position). Vertical gaze is the hard axis for webcams, and 1.0 let the model read it
mostly from lid aperture, lid-referenced `v` and `eyeBlink`. But light moves the lids: bright
light or glare narrows the aperture by about 0.75 mm at 1,200 lux (mostly the upper lid), dim light
widens it. A 10 % narrowing moved 1.0's predictions 0.8–5.5 lines down in simulation. The gaze
features are now corner-referenced iris features with a 5-point iris centre (mean of 468 + 469–472,
473 + 474–477): `u5` along the corner axis, `vc5` from the corners' midpoint along the down-normal
(`rightU5, rightVc5, leftU5, leftVc5, meanU5, meanVc5`, appended to FEATURE_NAMES). The lid-driven
or superseded features (`eyeBlinkLeft/Right, rightOpen, leftOpen, rightLidY, leftLidY, rightV,
leftV, meanV, rightU, leftU, meanU`, `GAZE_EXCLUDED_FEATURES`) are still extracted (blink gating,
the eyelid monitor, diagnostics) but get exactly zero weight. `eyeLook*` stay; the head's pose (`yaw,
pitch, roll, tx, ty, tz, faceScale`) is excluded too (see *Head pose* below). A 10 %
squint now moves the gaze 0.2–1.1 lines with the simulator's default 60/40 lower/upper-lid split.
When the upper lid alone drops (the typical light response above), it moves 0.5–2.8 lines (1.0:
1.7–5.5). The residual comes from the `eyeLook*` scores' lid coupling, and the reading layer's
drift tracking and the accuracy check / quick refresh absorb it. Cross-validated calibration error
is equal or better in every simulated world, but per-frame vertical spread rose in 4 of 5 (e.g. W1
24.7 → 30.0 px) (bench/lighting). `EyeFeatures.squint` carries MediaPipe's eyeSquint score for the
eyelid monitor, never the model.

**Head rotation is not a gaze feature** (revised after 1.1). The eye corners sit close to the
eyeball's centre of rotation in depth, so the corner-referenced iris vector in the image already
measures where the eyes point relative to the camera, head turn included. During calibration the
head turns only tenths of a degree, so ridge weights on yaw and pitch were fitted to noise, and a
reader who later sat with their chin 4° lower read 1.5–2.3 lines low; a 4° turn moved the gaze
70–122 px. `yaw` and `pitch` are therefore in `GAZE_EXCLUDED_FEATURES`: the same chin drop now
moves the gaze 0.9–1.4 lines, the turn ≈ 43 px, and cross-validated calibration error is equal or
better in all five worlds (bench/lighting/posture.bench.test.ts; guards in
tests/lightingRobustness.test.ts).

**Head pose is not a gaze feature at all, and distance is corrected by geometry** (revised again
after that). The same argument holds for roll and head position (`tx, ty, tz, faceScale`): the
reader keeps still while calibrating, so their weights were fitted to millimetres of movement and
then applied to centimetres. Sitting 3 cm to one side moved the gaze 0.8–1.1 lines; leaning 6 cm in
or back 0.6–1.2, 10 cm about 2. They are all in
`GAZE_EXCLUDED_FEATURES` now, and the one posture change whose effect is known is applied after the
regression (`DepthCompensation` in calibrationModel.ts). The eye features are normalized by the
eye's width, so they measure an angle (between where the eyes point and the line from the eye to
the camera) that doesn't depend on distance; with the camera in the screen's plane the point looked
at is distance × that angle away from the camera. The ridge maps learn that product at the
calibration distance, so

    gaze = camera + (distance now / distance at calibration) × (ridge prediction − camera)

with the ratio read from `faceScale / cos(yaw)` (calibration's median over the current frame's,
clamped to 0.7–1.4) and the camera taken to be 36 px above the middle of the top edge of the screen
the window is on (`screen.availLeft/availTop/width`, less the browser chrome, which the model's
screen space leaves out; above the middle of the viewport when there is no usable screen). A
sideways or vertical move needs no correction: the reference line moves with the head. In
simulation the 6 cm lean now moves the gaze 0.14–0.28 lines, 10 cm 0.13–0.19, 3 cm sideways
0.17–0.24, a 4° tilt 0.16–0.23 (0.5–0.7), and cross-validated calibration error fell in all five
worlds (1.14–1.48 → 1.07–1.24 lines); with the camera assumed 4 cm from where it is, the leans
still cost only 0.3–0.7. End to end (`npm run eval`, Balanced, 33 simulated hours) unintended
turns fell from 4.3 to 1.6 an hour, missed pages from 16.4 % to 13.2 %, and fixations on the
reader's line rose from 74.9 % to 83.3 %. Not corrected: head pitch and yaw (a 4° chin drop still
moves the gaze about a line, through the small depth offset between the eye corners and the
eyeball's centre, which differs between people and can't be learned from a still head), and a
camera that isn't near the top of the screen being read. Models saved before this carry no `depth`
entry and keep predicting as they did until the reader recalibrates.

MediaPipe 1.0.1 facts (verified in `node_modules/@mediapipe/tasks-vision/vision.d.ts`):
`FilesetResolver.forVisionTasks(basePath)`, `FaceLandmarker.createFromOptions(fileset,
{ baseOptions: { modelAssetPath, delegate }, runningMode: 'VIDEO', numFaces: 1,
outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true })`,
`detectForVideo(video, timestampMs)` → `{ faceLandmarks: NormalizedLandmark[][], faceBlendshapes:
Classifications[] (categories[]: {categoryName, score}), facialTransformationMatrixes: Matrix[]
({rows, columns, data: number[]}) }`. Timestamps passed to `detectForVideo` must strictly increase.
The WASM loader is injected with a `<script>` tag on the main thread (so it cannot run in an
extension content script — the extension uses an offscreen document). Drive the loop with
`video.requestVideoFrameCallback` when available, else `requestAnimationFrame`; skip frames when
the video time hasn't advanced.

**Head gestures** (`src/gaze/headGestures.ts`, setting `headGestures`, off by default). A pure
`HeadGestureDetector.update({ t, features })` is fed every camera frame by the controller
(`watchHeadGestures`, only while reading: not during calibration, under a dialog or in a hidden
tab) and returns `'turn-right' | 'turn-left' | 'brows-up' | null`, which the controller runs as
`page-forward`, `page-back` and `toggle-autoscroll`, with a toast naming what it understood. It
reads `EyeFeatures.headPose` and the optional `EyeFeatures.browRaise` (mean of MediaPipe's
browInnerUp / browOuterUp scores, never a gaze-model input). A turn is yaw leaving a running
resting pose by ≥ 12° within 450 ms and returning (to 5°, or 35 % of its peak) within 1 s, with
pitch and roll under 70 % of the yaw peak, the face's centre and size steady (a tracker hopping to
another face moves both), at least two frames well out, 300 ms of rest before and 700 ms since the
last gesture; it is reported 150 ms after the return, unless the head swings on to the other side
(a shake). Eyebrows: 0.3 above their running resting level for 600 ms. Negative yaw is the
reader's right (headPose.ts). Thresholds come from synthetic gestures and from the simulated
readers of bench/endtoend (tests/headGestures.test.ts: no gesture in any scenario); they have not
been tuned on recordings of people. The extension doesn't feed it yet.

### B · Calibration — `src/gaze/{ridge,calibrationModel}.ts`, `src/ui/calibrationOverlay.ts`

```ts
// ridge.ts — pure linear algebra, unit-tested
export function ridgeFit(X: number[][], y: number[], lambda: number): { weights: number[]; bias: number };
// calibrationModel.ts
export interface TrainOptions { viewport?: { width: number; height: number }; lambdas?: number[] }
export function trainGazeModel(samples: CalibrationSample[], opts?: TrainOptions): { model: GazeModel; report: CalibrationReport };
export function evaluateModel(model: GazeModel, samples: CalibrationSample[]): CalibrationReport;
export function deserializeGazeModel(json: SerializedGazeModel): GazeModel | null; // null if invalid/incompatible
export function saveCalibration(model: GazeModel): void;   // writeJSON('calibration.v1', …)
export function loadCalibration(): GazeModel | null;
export function clearCalibration(): void;
export function qualityFromError(errorPx: number, viewportHeight: number, linePitchPx?: number): CalibrationQuality; // pitch default 41.8 px
```
Model: standardize features (z-score from training data), neutralize `GAZE_EXCLUDED_FEATURES`
(standardized value forced to 0 in training and prediction), expand with degree-2 terms for the
strongest gaze features (iris `u5`/`vc5`, lookUp/Down), then two independent
ridge regressions (x, y), then the distance compensation (scale about the camera, see *Head pose*
above) and the quick refresh's affine adjustment, both in screen space. The model kind is `gr-ridge-poly2-iris5`; 1.0 models are rejected on
load and `calibrationUpgradeNeeded(json)` / `savedCalibrationNeedsUpgrade()` tell the app to ask
for one recalibration. Every model stores a `CalibrationEnvironment`: the lighting signature built
while the dots were shown, and an eyelid `AppearanceBaseline` (openness as a Theil–Sen line in the
target's height, robust residual SD, squint median/SD). A quick refresh (`refineGazeModel`)
replaces it: the refresh re-fits the offset under today's light. When `devicePixelRatio` has
changed since calibration, the overlay fits the refresh twice, with the predictions scaled by the
zoom ratio (`rescaledForZoom`) and as they are (a monitor of another pixel density), and keeps the
one with the smaller leave-one-dot-out error. `measureOffset(model, samples)`
is the accuracy check's measurement (mean signed prediction − target over the dots). Choose λ by **leave-one-target-out** cross-validation over a λ grid. Robustness:
drop samples with blink > 0.5 and per-target outliers (> 2.5 MAD) before fitting. `predict`
returns viewport px compensated for window moves since calibration (store `window.screenX/Y` at
train time; subtract the delta). Serialize everything needed (means, stds, weights, feature-length,
viewport, screen offset, trainedAt, `depth`: reference face scale, camera point, feature indices; `pose`: see below). Reject deserialization when the feature length changed.

**Shared gaze model** (`src/gaze/gazePrior.ts`, `TrainOptions.prior`, setting `realFaceModel`, off
by default, web app only). A linear model fitted on photographs of other people
(`realFaceWeights.json`: 24 named features plus the head's place in the picture, tx ÷ tz and
ty ÷ tz, standardized, to two outputs: the direction of gaze as tangents from the camera). With a
prior, `trainGazeModel` writes those two outputs into the vector's `tx` and `ty` slots (which the
personal regression never reads otherwise), neutralizes every other feature and fits a plain
ridge with no squared terms: a straight line from the shared answer to the screen. Outlier
rejection, the blink filter, distance compensation, pose compensation, `refineGazeModel` and the
accuracy check run on that model unchanged. The resolved prior (indices, not names) is serialized
with the model as `prior`; a model whose saved prior fails validation is void, since its ridge
maps mean nothing without it. A frame the prior cannot answer (no distance, a non-finite input)
predicts `null`. The weights are fitted by `bench/realdata/shared.ts` on all 15 people of
MPIIFaceGaze and `bench/realdata/simcross.bench.test.ts` checks the committed file against a
fresh fit; they are CC BY-NC-SA 4.0, not MIT. Measured on those photographs only
(`docs/REAL_DATA.md`); the simulator's faces disagree, so the regression gates say nothing for or
against it, and `src/gaze/gazePrior.test.ts` tests the mechanism on a toy eye.

**Head-pose compensation** (`PoseCompensation`, `fitPoseCompensation`, `headPose.cameraAnglesInHead`).
The eye features measure the iris against the eye corners, and the corners sit a few millimetres
in front of the eyeball's centre of rotation: when the head turns or moves across the camera's
view with the eyes on the same word, the corners shift against the eyeball as the camera sees
them, and the iris seems to have moved. The effect is linear in the direction of the camera as
seen from the head (two angles, from the pose matrix as camera = −Rᵀt, so one quantity covers a
turn of the head and a move of it), and its size depends on the face, so it is measured: in the
overlay's head-movement step the reader keeps their eyes on one dot and nods, turns and tilts.
`fitPoseCompensation(model, samples)` fits, by least squares with one free constant per target and
axis, a 2×2 gain (px per radian of those two angles, applied to the ridge output before the
distance scaling) and a roll gain (a tilt rotates the measured gaze about the camera; undone by
rotating back). A direction is learned only if the head moved at least 1.5° in it (half the
10th–90th percentile range), frames that don't fit are dropped once (2.5 MAD), and the fit is kept
only if it explains a fifth of what the prediction did, measured on quarter-second means so
tracker noise doesn't hide it. The correction follows the pose to 1.5× the largest movement it
was fitted on (20° at most) and holds beyond. A fresh model carries the reference pose with zero
gains; `refineGazeModel` keeps the gains. Nothing checks that the eyes stayed on the dot: a
reader whose eyes travel with the head teaches a wrong gain, which is why the step can be
skipped and the README says how to undo it.

```ts
// calibrationOverlay.ts
export interface CalibrationOverlayOptions {
  features: FeatureSource;           // already started by the caller
  bus: EventBus;
  video?: HTMLVideoElement | null;   // for the positioning preview
  mode?: 'quick' | 'standard';       // quick = 5 points (bias refresh of a saved model), standard = full grid
  baseModel?: GazeModel | null;      // for quick mode
}
export class CalibrationOverlay implements Mountable {
  constructor(opts: CalibrationOverlayOptions);
  mount(parent: HTMLElement | ShadowRoot): void;
  run(): Promise<{ model: GazeModel; report: CalibrationReport } | null>; // null = cancelled (Esc)
  cancel(): void;
  destroy(): void;
}
```
Head-movement step (standard mode, after training and before validation; `headStep: false`
leaves it out, **S** or its button skips it): `headMovement()` runs as a 'targets' phase so pause,
face-lost, Esc and a changed window behave as for the dots; three movements of `headMoveMs` each
with `headSettleMs` discarded at the start, the instruction placed just under the dot.
`CalibrationResult.headStep` says what was learned or why not.

Flow: (1) positioning — mirrored video preview with a face-oval guide, live feedback (too far / too
close / off-center / too dark / face not found) using `EyeFeatures.faceScale`/`faceCenter`/quality;
"Start" enabled when good. (2) targets — standard mode uses a 3 × 4 grid (x = 10/50/90 %, y =
8/36/64/92 %) plus 1 extra center point, in shuffled order; each target is an animated dot that
shrinks over ~1.6 s; discard the first ~450 ms (saccade latency + settling), collect the rest;
retry a target if < 8 valid samples. (3) train. (4) validate — 4 new points (not grid points),
compute error, show results: mean error in px and as "≈ N lines at your text size" (use 22 px ×
1.9 line-height = 41.8 px if unknown), quality badge, buttons **Use it** / **Redo**. Emit
`calibration` events for every phase so Dewey can coach. Esc cancels. Full-viewport overlay with
z-index `Z.calibration`; hide the cursor during targets; big, high-contrast, accessible.

### C · Reading intelligence — `src/signal/fixations.ts`, `src/reading/{lineTracker,lineConfidence,pageEndDetector,simulatedReader}.ts`, `src/ui/{debugOverlay,gazeDot}.ts`

```ts
// fixations.ts — online dispersion (I-DT) detector tuned for noisy webcam gaze
export interface FixationOptions { maxDispersionPx: number; minDurationMs: number; maxGapMs: number }
export class FixationDetector {
  constructor(opts?: Partial<FixationOptions>);
  push(s: GazeSample): { completed: Fixation | null; current: Fixation | null };
  reset(): void;
}
export function classifySaccade(prev: Fixation, next: Fixation, layout: LineLayout | null, line?: TextLine | null, opts?: { ignoreDy?: boolean }): SaccadeKind;

// lineTracker.ts — HMM forward filter over the lines of the current layout
export interface LineTrackerOptions { sigmaYLines: number; driftRate: number; maxDriftLines: number }
export class LineTracker {
  constructor(opts?: Partial<LineTrackerOptions>);
  setLayout(layout: LineLayout, reason: LayoutChangeReason): void; // remap posterior by docTop
  onFixation(f: Fixation): LineEstimate;
  onSample(s: GazeSample): LineEstimate | null; // cheap update of progressX from the live gaze
  afterPageTurn(resumeLineIndex: number): void;  // prior on the resume line; re-anchors the drift
  appearanceChangedAt(t: number): void;          // the gaze bias may have jumped at t: keep the line, re-learn the drift
  reset(opts?: { keepDrift?: boolean; calibrated?: boolean }): void;
  readonly estimate: LineEstimate | null;        // a TrackedLineEstimate (σ_y, excursions, drift belief range, gain)
}

// lineConfidence.ts — does the tracker know the reader's line? (the pill's "Unsure of your line")
export interface LineConfidenceOptions { weight: number; enter: number; enterAfterMs: number; exit: number; exitAfterMs: number; minShownMs: number; maxStepMs: number }
export class LineConfidenceWatch {
  constructor(opts?: Partial<LineConfidenceOptions>);
  push(e: LineEstimate): boolean; // each completed fixation's estimate; excursions and estimates without a line are ignored
  readonly unsure: boolean;       // smoothed probability < 0.45 for 10 s of reading; clears ≥ 0.6 for 5 s, shown ≥ 15 s
  readonly smoothed: number | null;
  reset(): void;                  // new source, calibration or book
}

// pageEndDetector.ts
export interface PageEndInput { t: number; gaze: GazeSample | null; estimate: LineEstimate | null; layout: LineLayout | null }
export interface PageEndOptions { sensitivity: Sensitivity; glanceDownToTurn: boolean }
export class PageEndDetector {
  constructor(opts?: Partial<PageEndOptions>);
  configure(opts: Partial<PageEndOptions>): void;
  update(input: PageEndInput): PageEndDecision;    // call on every gaze sample
  notifyScrolled(t: number): void;                  // any scroll (auto or manual) starts a cooldown
  reset(): void;
}

// simulatedReader.ts — a synthetic reader for demo mode and tests
export interface SimulatedReaderOptions {
  getLayout: () => LineLayout | null;
  wpm?: () => number; noisePx?: number; driftPx?: number; hz?: number; seed?: number;
}
export class SimulatedReaderSource implements GazeSource { readonly kind: 'simulated'; constructor(opts: SimulatedReaderOptions); }
export function simulateReading(layout: LineLayout, opts: { wpm?: number; noisePx?: number; driftPx?: number; hz?: number; seed?: number; startLine?: number; endLine?: number; lingerMs?: number }):
  { samples: GazeSample[]; truth: { t: number; lineIndex: number }[]; lastLineEndT: number };

// debugOverlay.ts / gazeDot.ts
export class DebugOverlay implements Mountable { constructor(opts: { bus: EventBus; getSettings: () => AppSettings }); setVisible(v: boolean): void;
  showDecision(d: PageEndDecision): void; showAppearance(info: AppearanceDebugInfo | null): void; }
export class GazeDot implements Mountable { constructor(opts: { bus: EventBus; getSettings: () => AppSettings; correctDrift?: boolean }); setVisible(v: boolean): void; }
// Follows LineEstimate.driftY until the first pinned estimate (lineIndex ≥ 0, probability ≥ PINNED_MIN_PROBABILITY),
// then holds the last pinned drift while the tracker is unsure; reset() starts that over.
export class DriftCorrection { noteEstimate(e: Pick<LineEstimate, 't' | 'driftY' | 'probability' | 'lineIndex'>): void; reset(): void; offsetAt(t): number; correct(s: GazeSample): GazeSample }
```

**Reading model (the heart of the app).** Webcam gaze is accurate horizontally (~2–4°) but poor
and drifty vertically, so we don't trust `y` alone. We exploit the structure of reading:
fixations march left→right along a line in small forward saccades (~7–9 characters), with
occasional short regressions, then a **return sweep** — a large leftward saccade landing at the
start of the *next* line. The LineTracker is a hidden Markov model whose hidden state is "which
visible line is being read":

* *State*: (line, drift). The vertical bias of the gaze signal is part of the hidden state, on a
  grid of ±`maxDriftLines` (default **5 lines**, 81 bins of 0.125 lines; 1.0 had ±1.5, which a
  lamp's squint exceeds, and then the tracker locked onto the wrong line and "learned" a drift that
  fit it). "Line 7 with +0.5 lines of drift" and "line 8 with −0.5" stay separate hypotheses until
  the page tells them apart (the top of the page, a paragraph gap, a short line, a return sweep).
  The drift is the offset at the viewport's centre; a learned vertical *gain* (below) adds the part
  that grows with the distance from it. `driftY` in the estimate is the offset at the most likely
  line (drift + gain share); `TrackedLineEstimate` also gives the 2–98 % belief range
  (`driftLowY/driftHighY`, at that line), `driftSdY` and `gain`. Drift lives only in the reading
  layer; GazeSample is never modified (the gaze dot and Dewey's eyes subtract `driftY` for display).
* *Emission*: `N(y − drift − gain·u; line.centerY, σ_y²)` (+ a small floor), `u` = the line's
  distance below the viewport's centre in lines, with `σ_y = sigmaYLines × linePitch` (default 0.9,
  adapted from the residuals of confident fixations only while the drift is pinned, clamped 0.4–3
  lines), times a horizontal plausibility factor (penalize x far outside the line's [left, right] —
  matters for short last lines of paragraphs).
* *Line transition*, chosen by the saccade kind between consecutive fixations. While σ_y ≤ 0.5
  lines the labels are trusted (`READING_TRANSITIONS`, close to what reading does in the end-to-end
  simulator): forward → stay 0.975 / next 0.015 / prev 0.005; regression → stay 0.86 / next 0.1
  (the sweep off a short line) / prev 0.03; return-sweep → next 0.92 / next+1 0.02 / stay 0.04 /
  prev 0.005. From σ_y 0.5 to 1 line they blend into the leakier `LINE_TRANSITIONS` (forward → stay
  0.886 / next 0.073 / prev 0.031; regression → stay 0.877 / prev 0.082 / next 0.031;
  **return-sweep → next 0.75 / next+1 0.08 / stay 0.07 / prev 0.03**), because noise mislabels
  saccades. Jump → 60 % uniform + 40 % where dy points. The remainder is spread uniformly (≤ 1 % for
  forward and regression, so a vertical step mid-line isn't cheaply explained as skipping lines).
  A jump *down* while the eyes keep moving along the line is 30 % treated as the bias stepping; a
  look away and straight back is rolled back as an excursion.
* *Line ends*: a return sweep starts near the end of the line it leaves (95 % within 0.23 of the
  column), so each line it may have left is weighed by how close to its end the last fixation was
  (Gaussian fall-off beyond 0.22 of the column, σ 0.1, floor 0.05); a move from the end of a line
  shorter than 0.8 of the column that lands in the left 0.3 of it is a sweep 70 % of the time
  whatever its label. Both need the gaze's x: where sweeps land gives a sideways offset (EMA 0.2 of
  landing − 0.11 of the column), and the evidence fades out from 0.1 to 0.2 of the column of it.
* *Drift transition*: a slow random walk (driftRate × 0.8 lines per fixation: 0.06 at the default
  driftRate 0.075; 1.0 and 1.1 used 0.15) plus a small chance of a sudden shift, and while σ_y ≤ 0.5
  lines a 10 % share of a faster walk (0.25 lines per fixation, fading out by σ_y 1 line): leaning in
  or settling back moves the offset faster than the slow walk can follow. While the gain is
  still unknown the walk is faster (its variance gets 0.3 × the gain's: 0.08 lines per fixation at
  a fresh start, back to ≈ 0.06 once a page or two have pinned the gain), so the drift can follow a
  stretch the gain hasn't learned yet. Fresh start: N(0, 0.5 lines) with 30 % spread uniformly
  (calibration is usually right, but the light may differ from calibration); right after a new
  calibration (`reset({ calibrated: true })`, which the app and the extension use then) the
  Gaussian alone.
* *Gain*: webcam gaze is often stretched or squashed about the middle of the screen — the reader
  sits nearer or further back than at calibration, so the top reads high and the bottom low (or the
  reverse); the accuracy check calls it "off near the top and bottom". A two-state Kalman filter
  (offset at the centre, gain; prior: no gain, SD 0.1; clamped to ±0.3) learns it from the raw
  residuals of fairly confident fixations (line ≥ 60 % sure, drift SD ≤ 1 line, not past the first
  or last line, not a sweep or a jump), from how the offset changes as the reader moves down the
  page and across page turns. Its offset may jump by 1 line at a page turn, 3 at an appearance
  change, and by as much as the line model's own drift when that moves ≥ 1.5 lines (a re-read of
  which line the reader is on): a wrong page must not read as a gain. The line model takes the
  gain in steps of a drift bin at the furthest line, shifting every (line, drift) hypothesis so that
  what it predicts at its own line stays put. Kept by `reset({ keepDrift })` and through appearance
  changes, forgotten by a full reset. Why it exists: without it the drift's random walk had to follow
  a gain error's y-dependent drift (0.15 lines per line at 15 %), so the walk had to be fast — and a
  fast walk lets "line k − 3 with +3 lines of drift" explain unstructured, gapless text as well as
  "line k, no drift" (spurious drifts, early and missed turns in steady light).
* *Layout changes*: on scroll/resize, carry the posterior across by matching `docTop`; on
  `page-turn`, `afterPageTurn(resume)` puts the prior on the resume line and **re-anchors the drift**
  (80 % of the belief reset to uniform), so a drift learned on a wrong line, or one a stretch not
  yet learned carries wrongly from the bottom of the page to the top, can't survive turns; on
  `content` (another text size, new text) the line is found again from the top of the page, and the
  drift belief is **rescaled to the new line pitch** (5 % fresh prior): the gaze offset is a distance
  on the screen, so it is fewer lines of larger text.
* *Appearance changes*: `appearanceChangedAt(t)` (the camera saw the light or the eyelids change):
  at the first fixation starting at or after `t` the tracker keeps the line, resets the drift to
  90 % uniform and classifies that saccade on dx only (its dy belongs to the sensor).
* *Excursions*: fixations well off the text for every drift in the 2–98 % belief range don't move
  the reading state.
* `reset({ keepDrift })`: a new book with the same gaze source and calibration keeps the learned
  drift (softened) and gain; a new calibration starts over.
* `progressX` = (x − line.left)/(line.right − line.left) clamped 0..1 using the latest fixation or
  (in `onSample`) the smoothed gaze when valid.

Measured on the simulator (src/reading/offsets.test.ts guards, bench/reading scoreboard, 168 page
turns per row): constant offsets of ±2 to ±4 lines keep 94–99.6 % of fixations on the true line
with no early or missed turns (1.0: 0–5 %, every turn early or missed from ±2 lines); steps of ±2
to ±4 lines with the appearance event reported 2.3 s late 98.6–99.2 %, no bad turns; no offset 99.6 %; a 15 % stretch
or squash about the centre 97.8 / 94.4 %, no bad turns (before the gain: 91.4 / 92.1 %, and 80 %
right after a turn, now 97.0 / 94.5 %). Horizontal offsets of ±200 px miss 5 / 3 turns (was 22 / 11).

On the app's gapless layouts, gain + slow drift against 1.1 (driftRate 0.15, no gain), as
on-line % and early / unsafe / missed turns of 168:

| row | 1.1 | now |
|---|---|---|
| app, long ¶ · noise 1.2 | 84.4 %, 0 / 1 / 2 | 93.5 %, 0 / 0 / 0 |
| app, long ¶ · no offset | 93.5 %, 0 / 0 / 1 | 99.1 %, 0 / 0 / 0 |
| app, long ¶ · noise 1.4 | 77.2 %, 0 / 2 / 7 | 86.7 %, 0 / 1 / 2 |
| app · noise 1.6 | 76.8 %, 0 / 1 / 10 | 79.8 %, 0 / 0 / 8 |
| one ¶ · noise 1.2 | 69.3 %, 0 / 5 / 6 | 83.3 %, 0 / 1 / 3 |
| one ¶ · harsh | 69.7 %, 0 / 7 / 2 | 81.6 %, 0 / 3 / 1 |
| app, long ¶ · constant +2 | 73.7 %, 3 / 20 / 0 | 76.6 %, 2 / 18 / 0 |
| app, long ¶ · constant +3 | 63.1 %, 21 / 26 / 0 | 74.5 %, 17 / 27 / 0 |
| app · constant +3 | 90.9 %, 1 / 2 / 0 | 92.9 %, 0 / 0 / 0 |

Known limits: on long gapless paragraphs a constant +2 / +3 still turns most *first* pages early —
"the reader started 3 lines down, no offset" fits a fresh page as well as "line 0, 3 lines of
offset", and only the bottom of the page tells them apart (the next pages are fine); a 15 %
stretch on long gapless paragraphs is still mostly lost (≈ 50 % on the line); under correlated
noise (harsh) the slower walk turns 1–2 pages of 168 one line early in three gapped rows that had
none.

**Page-end detection.** Let `L` = last fully visible line. Fire when any holds (and all guards pass):
1. **line-tracker**: `posterior[L] ≥ θp` and `progressX ≥ θx` held for ≥ `dwell` ms — or the
   tracker was confidently on `L` and then a return-sweep-like leftward saccade happens
   (finished the line, looking for the next one that isn't there) → fire immediately.
2. **bottom-dwell** (fallback when the HMM is unsure): `(gaze.y − driftY) ≥ L.top − 0.25·pitch`
   and `gaze.x` in the right half of the column for ≥ `Tzone` ms.
3. **glance-down** (if enabled): gaze at/below `viewport.bottom − 0.2·pitch` (off-screen below
   counts) for ≥ `Tglance` ms — an intentional "turn the page" gesture. On text it needs a line
   estimate, and counts only a look down that began ≤ 1500 ms after the gaze was at the end of `L`:
   2 valid samples in a row across rule 2's zone (x from the middle of `L` to `zoneRight`,
   drift-corrected y from `L.top − 0.5·pitch` down to `zoneBottom`, so a last line read a little low
   still counts; an end seen during a look below the page makes it one from the end). In page mode
   (`PageEndInput.pageMode`) any look down counts.

| preset | θp | θx | dwell | Tzone | Tglance | cooldown |
|---|---|---|---|---|---|---|
| relaxed | 0.70 | 0.85 | 600 | 1800 | 800 | 2200 |
| balanced | 0.55 | 0.70 | 350 | 1200 | 600 | 1800 |
| eager | 0.45 | 0.55 | 200 | 800 | 450 | 1400 |

Guards: cooldown after any scroll; ≥ 60 % valid samples over the last 1000 ms, and ≥ 8 of them
(`MIN_TRACKING_HZ` = 7 a second: fixations end at gaps over 150 ms, so slower tracking finds none;
the web app's slow-camera message uses the same rate); ≥ 4 fixations
on the page or ≥ 2500 ms since the last turn (glance-down exempt); never fire during a scroll
animation (the controller doesn't call `update` then). `targetLineIndex` = the tracker's line if
it is ≥ L−1, else L.

**Simulator.** Fixations along each line: first landing ~3–5 chars in, saccades ~N(7.5, 2) chars
(char width = line width / charCount), durations ~N(225, 60) ms clamped 100–500 scaled to hit
`wpm` (≈ 6 chars/word), 10 % short regressions, return sweeps with undershoot + small corrective
saccade, 30–40 ms saccade transitions, Gaussian noise `noisePx` on every sample, slow vertical
drift up to `driftPx`, then One Euro smoothing. `SimulatedReaderSource` follows the live layout: it
remembers the `docTop` of the last line it read; when the layout's `scrollTop` changes it resumes
at the first line whose `docTop` is below that; when it reaches the last fully visible line it
lingers near its end (re-fixating, occasionally glancing left/down) until the page turns. Seeded
PRNG (mulberry32) for determinism.

**Required tests** (vitest, node): fixation detection on clean/noisy traces; HMM line accuracy
≥ 80 % of fixations on the true line with noise σ = 0.75 pitch and 0.5-pitch drift; end-to-end
`simulateReading → FixationDetector → LineTracker → PageEndDetector` over ≥ 20 seeds: fires within
1500 ms after the true end of the last line for *balanced*, never fires before the reader reaches
the last two lines, never fires with invalid (face-lost) samples, and relaxed fires no earlier than
eager.

Debug overlay (full-viewport canvas, pointer-events none, `Z.debugOverlay`): raw + smoothed gaze
trail, current fixation circle, last ~8 fixations with saccade-kind colors, measured line boxes
tinted by posterior, drift-corrected gaze marker, bottom-dwell/glance zones, and a small text panel
(line, p, progressX, driftY, σ_y, drift belief range, lighting flags and signature distance, the
eyelid monitor's residual z, the last appearance change and accuracy check, last decision detail).
Throttle drawing to rAF. Gaze dot: small, soft, semi-transparent circle following the smoothed gaze
**minus the line tracker's drift** (what the reader sees matches the reading layer; hidden when
invalid), through a display-only `DotStabilizer`: moves within 30 px of the dot (fixational jitter
of the webcam gaze) are followed with a 300 ms time constant, moves of 80 px or more (a reading
saccade) with 25 ms and for 120 ms after, so the dot rests on the word and hops with the eyes. The
reading layer never sees it (a heavier One Euro filter in the pipeline was tried and costs missed
turns: minCutoff 0.3–0.6 Hz missed 28–42 of 168 turns at noise 1.6 vs 10). Dewey's eyes get the same drift-corrected gaze (the app hands his Buddy a bus view,
`correctedGazeBus`, whose 'gaze' listeners receive corrected samples).

### D · Reader — `src/reader/{sanitize,bookLoader,epub,pdf,library,readerView,lineGeometry,scrollController}.ts`

```ts
// sanitize.ts
export function sanitizeHtml(html: string, opts?: { baseUrl?: string }): string;
// allowlist: p, br, hr, h1-h6, em, i, strong, b, u, s, sub, sup, small, blockquote, q, cite,
// ul, ol, li, dl, dt, dd, pre, code, span, div, section, article, figure, figcaption, table, thead,
// tbody, tr, th, td, a (href http/https/# only, rel=noopener, target=_blank), abbr, time.
// Strip everything else (script, style, iframe, img, svg, forms, on* attributes, style attributes,
// javascript:/data: URLs). Keep id attributes only in sanitized form (prefix "gr-src-").

// bookLoader.ts
export async function loadBookFromFile(file: File): Promise<Book>;       // .txt .md .markdown .html .htm .xhtml .epub .pdf
export function loadBookFromText(text: string, opts?: { title?: string; format?: 'txt' | 'md' | 'html'; source?: Book['source'] }): Book;
export async function loadBookFromUrl(url: string): Promise<Book>;       // fetch; clear error if CORS blocks
export interface SampleBookInfo { id: string; title: string; author: string; blurb: string; file: string }
export async function listSampleBooks(): Promise<SampleBookInfo[]>;      // fetch('samples/index.json')
export async function loadSampleBook(id: string): Promise<Book>;         // markdown file → Book
export function markdownToHtml(md: string): string;                     // small, safe subset: headings, paragraphs, emphasis, lists, blockquotes, hr, code
export function countWords(text: string): number;
export function hashId(text: string): string;                           // stable id (FNV-1a 64 → base36)

// epub.ts / pdf.ts
export async function parseEpub(data: ArrayBuffer): Promise<Omit<Book, 'source' | 'addedAt'>>;  // JSZip: container.xml → OPF → spine → XHTML → sanitize
export async function parsePdf(data: ArrayBuffer): Promise<Omit<Book, 'source' | 'addedAt'>>;   // pdfjs-dist text extraction → paragraphs (dynamic import so pdf.js loads only when needed)

// library.ts — IndexedDB (db "gazeReader", stores "books", "progress"); in-memory fallback if IDB unavailable
export async function saveBook(book: Book): Promise<void>;
export async function getBook(id: string): Promise<Book | null>;
export async function listBooks(): Promise<Array<Pick<Book, 'id' | 'title' | 'author' | 'wordCount' | 'format' | 'addedAt'> & { fraction: number; lastReadAt: number | null }>>;
export async function deleteBook(id: string): Promise<void>;
export async function saveProgress(pos: ReadingPosition): Promise<void>;
export async function getProgress(bookId: string): Promise<ReadingPosition | null>;

// lineGeometry.ts — generic; also used by the extension on arbitrary pages
export interface MeasureOptions {
  root: Element;                 // subtree to measure
  viewport: Rect;                // visible reading area (viewport px)
  scrollTop: number;             // scroller.scrollTop (or window.scrollY)
  scrollHeight: number; clientHeight: number;
  marginPx?: number;             // include lines this far outside the viewport (default 0.5 × viewport height)
}
export function measureLines(opts: MeasureOptions): LineLayout;
// TreeWalker over text nodes; prune subtrees whose bounding rect misses viewport±margin and anything
// inside [data-gr-ignore]/hidden elements; Range.getClientRects() per text node; merge rects into
// lines by vertical overlap; charCount ≈ text length distributed by rect width; docTop =
// (top − viewport.top) + scrollTop; fullyVisible = inside viewport. linePitch = median center
// delta. Must run in < 8 ms for a 150k-word book (prune aggressively; measure only near viewport).

// scrollController.ts
export interface ScrollControllerOptions { scroller: HTMLElement | Window; bus: EventBus; getSettings: () => AppSettings }
export class ScrollController {
  constructor(opts: ScrollControllerOptions);
  computeTarget(layout: LineLayout, targetLineIndex: number, overlapLines: number): number;
  turnPage(layout: LineLayout | null, targetLineIndex: number, opts: { auto: boolean; reason: string }): Promise<void>;
  pageBack(layout: LineLayout | null): Promise<void>;
  undo(): Promise<boolean>;                 // return to the position before the last turn
  scrollTo(top: number, durationMs?: number): Promise<void>;
  atEnd(): boolean;
  readonly animating: boolean;
  readonly pagesTurned: number;
  readonly lastTurnAt: number;
  destroy(): void;
}
```
Scroll target: the line placed at the top is `lines[L − overlap + 1]` where L = `targetLineIndex`
(overlap 0 → the first unread line goes to the top); new scrollTop = that line's `docTop −
0.35·pitch`, clamped to [0, max]. If that isn't at least one pitch forward (or the line doesn't
exist), fall back to `scrollTop + clientHeight − (overlap + 1)·pitch`. Animate with rAF and an
ease-in-out curve over `scrollDurationMs` (instant under `prefers-reduced-motion`); a user
wheel/touch/key during the animation cancels it. Emit `page-turn` at start and keep an undo stack
(max 20).

```ts
// readerView.ts
export class ReaderView {
  constructor(opts: { mount: HTMLElement; bus: EventBus });
  open(book: Book, position?: ReadingPosition | null): void;   // renders chapters; restores position
  close(): void;
  applySettings(s: AppSettings): void;   // font size/family, line height, column width
  measureLayout(): LineLayout;           // measureLines over the content, viewport = scroller rect
  getPosition(): ReadingPosition | null; // fraction + nearest paragraph anchor
  progress(): number;                    // 0..1
  onScroll(cb: () => void): Unsubscribe; // raw scroll events
  readonly scroller: HTMLElement;        // the scroll container (overflow-y: auto)
  readonly content: HTMLElement;
  readonly book: Book | null;
}
```
Rendering: a centered column (`max-width: <columnWidthCh>ch`), chapter headings, paragraphs get ids
`c{chapter}-p{n}`, generous bottom padding (≈ 60 % of the viewport) so the last lines of the book can
still be scrolled to the top, and an "End of book" marker. Reading typography CSS lives in
`src/reader/reader.css.ts` (exported string, injected once).

**Scanned PDFs** (`ocr.ts`, `pdf.ts: pagesToRecognize / recognizePages`). When at least half of a
PDF's pages have no text of their own, those pages are drawn by pdf.js (about 200 dpi) and read by
Tesseract (tesseract.js, LSTM-only core and the `best_int` English data, in up to three workers).
All three of its files are served from the app's own origin (`scripts/copy-ocr-assets.mjs` →
`public/ocr`), loaded only then, and allowed by the content policy as they are (a worker and
WebAssembly from 'self'). Each recognized line becomes one `PdfTextItem`, so paragraphs, headings,
running heads and the pages view's line boxes come from the same code as for a PDF with text. A
crooked scan is straightened first: the page's tilt is the median slope of its long lines'
baselines, the items are given on the straightened page (indents and line gaps are told from
them), and `PdfPageText.skew` lets `layoutPdfPages` put the boxes back where the lines are in the
picture. Junk at a line's ends (a page edge read as "|") is trimmed with its box, and type-size
estimates within 14 % of the page's median are taken to be the median. `ParseOptions.onProgress`
and `signal` carry progress to the library screen and Cancel back. Not in the Artifact build
(its frame can't load the engine) or the extension.

**The pages view of a PDF** (`pdf.ts`, `pdfStore.ts`, `ReaderView.openPages`). A PDF's text is
still extracted into a Book (the text view, and what the library stores). Beside it, `parsePdf`
keeps a `PdfSource`: the file's bytes and, per page, `PdfPageLayout { width, height, columns,
lines: PdfLineBox[] }` from the same row and column grouping the text reconstruction uses
(`layoutPdfPages`, pure). The loader hands it out once by the parsed book's id (`takePdfSource`);
the controller stores it under the library's id in a database of its own (`pdfStore.ts`,
`gazeReaderPdf`: megabytes per book, and no schema upgrade of the library's data; validated on
read; kept in memory for the session when IndexedDB is missing or full; at most 64 MB per file).
Removing the book deletes it; when that fails (`deletePdfSource` resolves false), the "Removed"
message says that the PDF is still there and offers to try again.

`ReaderView.openPages(book, source, position)` renders one `section.gr-pdf-page` per page (its
aspect ratio from the page size): a `<canvas>` that `PdfDocumentHandle.render` draws when an
IntersectionObserver sees the page within 1.5 view heights (one page at a time, at most 6 kept,
redrawn 180 ms after the width changes, annotations and scripts off), and over it one absolutely
positioned `div.gr-pdf-line` per line, in page-relative percentages, its font size in container
query units and its text stretched to the line's width. The text is transparent, never
`opacity: 0` or `visibility: hidden`, because **the line elements are what `measureLines`
measures**: the reading pipeline is unchanged and follows a PDF page's lines as it follows any
DOM text, and positions are anchored to them (`pg3-l12`) like paragraphs. Pages with
`columns: true` or no lines get no line elements (lines of two columns share heights, which the
line model's top-to-bottom order can't represent): nothing fires there by itself, and a badge in
the page's corner says to use a key or a gesture. The controller chooses the view per book
(`localStorage` `pdfView.<id>`, default text), switches with the `toggle-pdf-view` command (V, a
top-bar button shown only when a source is kept) by rendering the other view at the same fraction
and starting the session over, and closes the pdf.js document with the session. A switch has a
sequence number of its own (`viewSeq`), so it never calls off a book that is loading; a book that
finishes opening wins over a switch in flight. Picking the open PDF's file again stores its source
and leaves the reader where they are. Not in the Artifact build (its content policy blocks a
document's embedded fonts).

### E · Dewey the buddy — `src/buddy/{buddy,avatar,quips,styles}.ts`

```ts
export class Buddy implements Mountable {
  constructor(opts: { bus: EventBus; getSettings: () => AppSettings });
  mount(parent: HTMLElement | ShadowRoot): void;
  say(text: string, opts?: { priority?: SpeechPriority; durationMs?: number; mood?: BuddyMood }): void;
  setMood(mood: BuddyMood): void;
  lookAt(p: Point | null): void;   // viewport px; null = look at the reader
  destroy(): void;
}
export const QUIPS: Record<string, readonly string[]>; // quips.ts
```
A charming SVG nerd (~120×150 px): messy hair with a cowlick, **big round glasses with lens
glints**, pupils behind the lenses that **follow the reader's gaze** (from `gaze` events, rAF
throttled, max ~3 px travel), freckles, bow tie, argyle sweater vest, pocket protector with pens,
holding a tiny book whose page flips on every `page-turn`. Moods change brows/mouth/eyes: idle,
reading (eyes scan with the reader), happy, excited, thinking, worried, sleepy (Zzz), celebrating
(bounce + sparkles). Idle life: breathing, random blinks (2–6 s), occasional glasses push-up.

Behavior (subscribe to the bus): `page-turn` → flip book + occasional short reaction; `tracking-state`
no-face ≥ 3 s → worried "I can't see you…", back → relieved; no valid gaze 60 s → sleepy;
`calibration` phases → coaching lines; `book-opened` → greeting; `book-progress` milestones (25/50/75 %)
and every 10 pages; `book-finished` → celebrate; `break-due` → 20-20-20 eye-rest reminder;
`buddy-say` → speak; click → small menu (Pause/Resume auto-scroll, Recalibrate, Fun fact, Settings,
Hide Dewey) emitting `command` events, and `buddy-poke`. Draggable; snaps to the nearest corner and
emits `settings-patch { buddyCorner }`. Chattiness gates speech: quiet = high priority only; normal =
+ normal (≤ 1 unprompted remark per 45 s while reading); chatty = + low (fun facts). Speech bubble:
short (≤ 90 chars), auto-dismiss, `aria-live="polite"`, never covers the reading column center
(bubble opens toward the screen edge side). Hidden when `buddyEnabled` is false. Respects
reduced motion. Quips must be **factually accurate** (eye movements, reading science, books,
libraries), nerdy, kind, never snarky about reading speed.

### F · App shell — `index.html`, `src/main.ts`, `src/app/controller.ts`, `src/ui/{topbar,libraryScreen,settingsPanel,cameraPreview,toast,helpDialog,onboarding}.ts`, `src/styles/app.css`

The controller wires everything (see diagram) and owns lifecycle:
* Bus + settings store; theme tokens on `<html>` (`data-theme`, resolving `auto` via
  `prefers-color-scheme`).
* Screens: **Library** (open file via picker/drag-drop, paste text, open URL, sample books,
  recent books with progress, delete) and **Reader** (ReaderView + top bar + Dewey).
* Gaze source management (webcam | mouse | simulated), switching at runtime. Webcam path:
  onboarding/privacy explainer → `CameraFeatureSource.start()` → saved calibration via
  `loadCalibration()` else `CalibrationOverlay.run()` → `WebcamGazeSource`. Camera errors →
  friendly message + offer mouse or demo mode.
* Per gaze sample: `emit('gaze')` → `FixationDetector.push` → on completed fixation
  `LineTracker.onFixation` (+ `emit('fixation')`, `emit('line-estimate')`); `LineTracker.onSample`;
  `PageEndDetector.update` → on trigger and `autoScroll` and not animating and not at end:
  `emit('page-end')`, `ScrollController.turnPage(layout, targetLineIndex, {auto: true, reason})`,
  then re-measure, `LineTracker.setLayout(layout, 'page-turn')`,
  `LineTracker.afterPageTurn(resume)` where resume = index of the first line whose docTop > the
  target line's old docTop, `PageEndDetector.notifyScrolled(t)`. At the end of the book →
  `book-finished` once.
* Layout re-measure: on open, after scroll settles (debounced ~120 ms; manual scrolls also call
  `notifyScrolled` and `setLayout(…, 'scroll')`), resize, settings affecting typography. Emit `layout`.
* Tracking state derivation: `tracking` / `no-face` (invalid > 1 s) / `poor` (low confidence) /
  `unsure` (the line tracker unsure of the line for ~10 s of reading: `LineConfidenceWatch`, fed
  each fixation's estimate under the webcam, reset with the pipeline) / `paused` / `off` / `error`;
  emit `tracking-state` on change. The first `unsure` of a session also shows a hint toast (Space
  turns the page; light or a recalibration helps).
* Progress: save position (debounced), `book-progress` every ~5 s with fraction, words read,
  WPM (words advanced ÷ active reading minutes), pages turned, minutes reading. Break timer →
  `break-due`.
* Commands (from bus, keyboard, top bar, Dewey): Space/PageDown = page forward, Shift+Space/PageUp =
  back, U = undo last turn, P = pause/resume auto-scroll, C = recalibrate, A = check accuracy,
  D = debug overlay, G = gaze dot, S = settings, L = library, ? = help, Esc = close panels.
* Lighting and eyelids (webcam): see "Lighting robustness" under *As built*.
* Top bar: title, progress, tracking status pill (camera-on indicator!), source switch, pause,
  recalibrate, settings, library; auto-hides while reading, reappears on pointer near top.
* Settings panel: all `AppSettings`, grouped (Eye tracking, Page turning, Reading, Dewey, Advanced).
* Camera preview: small mirrored thumbnail with landmark dots, toggled by `showCameraPreview`.
* Onboarding (first run): what it does, privacy promise, choose webcam / mouse / demo.

### G · Chrome extension — `extension/**`, `scripts/build-extension.mjs`

MV3 extension "Gaze Reader" that brings auto-scroll + Dewey to any web page (online books,
articles). MediaPipe can't run in a content script (its loader injects a `<script>` into the page's
main world), so:
* **Offscreen document** (`offscreen.html`, reason `USER_MEDIA`) runs `CameraFeatureSource` with
  `wasmBaseUrl = chrome.runtime.getURL('mediapipe/wasm/')` and streams `FeatureFrame`s over a
  runtime Port.
* **Camera permission** must first be granted to the extension origin in a normal tab
  (`setup.html`, which explains why and calls `getUserMedia` once). Offscreen docs can't show prompts.
* **Service worker** (`background.ts`, module): action click / popup toggle → inject the content
  script into the active tab (`chrome.scripting`), create/close the offscreen doc, relay frames from
  offscreen to the tab(s) that are active.
* **Content script** (`content.ts`, bundled as IIFE): shadow-DOM host (`data-gr-ignore`) containing
  Dewey, gaze dot, debug overlay and `CalibrationOverlay`; `RemoteFeatureSource implements
  FeatureSource` over the Port; model training + calibration happen in-page (saved in
  `chrome.storage.local`); reading pipeline identical to the app; `measureLines` over the page's
  main content (`findMainContent(document)` — pick the element with the most paragraph text);
  `ScrollController` on `window` (or the main scrollable ancestor).
* **Popup**: on/off for this tab, source (webcam / mouse), sensitivity, recalibrate, Dewey on/off.
* Build: `scripts/build-extension.mjs` runs Vite's JS API for each entry (content → IIFE; background,
  offscreen, popup, setup) into `dist-extension/`, copies `manifest.json`, icons and the MediaPipe
  WASM (`scripts/copy-mediapipe-wasm.mjs dist-extension/mediapipe/wasm`). `extension/tsconfig.json`
  extends the root with `types: ["chrome", "vite/client"]`. Manifest CSP: extension pages
  `script-src 'self' 'wasm-unsafe-eval'; object-src 'self'`.

### H · Sample books — `public/samples/{index.json,*.md}`

Two original works (no copyrighted text): a friendly non-fiction guide to how eyes read and a short
story starring Dewey. Enough length for many page turns.

### I · Integration

After A–H: one integrator runs `npm run typecheck`, `npm test`, `npm run build`, `npm run build:ext`,
fixes seams with minimal edits, and writes `README.md`.

**As built.** Every documented signature above holds. The deviations that were accepted are all
additive, and each module's header comment explains its own. The ones that cross module
boundaries:

* `TrackerError` lives in `camera.ts` (re-exported by `faceTracker.ts`). `FEATURE_NAMES` has 33
  entries (27 in 1.0, plus the six 5-point iris features) and is append-only; the 12 lid-driven or
  superseded ones, and head yaw and pitch, are extracted but excluded from the gaze model (see
  *Vertical gaze must not come from the lids* and *Head rotation is not a gaze feature*). Blinks are gated over time by `BlinkGate` (`webcamGazeSource.ts`):
  a short high score, or a collapsed lid aperture, is a blink. Sustained moderate scores are
  lowered lids from reading low on the screen, and they stay valid. Calibration uses the same
  gate and passes `maxBlink = 0.85` to training, so the bottom rows are learned rather than
  extrapolated.
* `deserializeGazeModel`/`loadCalibration` take `unknown` plus `{ featureLength, featureNames }`,
  and `trainGazeModel` returns `{ model, report, diagnostics }`. A prediction is rejected as a
  tracking glitch only when an *eye* feature is more than 10 calibration SDs out. Head pose and
  distance are exempt: a reader who sits differently later is not a glitch.
* `PageEndDetector` refinements, tuned on the simulator: rule 1 needs the reader to have *entered*
  L; a leaky dwell rides out blinks; it fires only on valid samples; the zones are drift-corrected,
  with an unpinned drift (line probability < 0.6 or drift SD > 0.5 pitch) clamped to ±1.5 pitches, so
  a spurious drift in steady light can't move the zones by more than that.
  After a trigger, rules 1 and 2 wait for the gaze to come back up the page, so a resting mouse or
  gaze can't page through the book. Bottom-dwell ignores gaze more than a line below the page
  (that is glance-down's gesture, which the reader can switch off). `notifyScrolled` must be
  called on every scroll.
* `lineGeometry` folds glyph-sized fragments that overlap a line into it. Chrome reports an
  `initial-letter` drop cap half a line above its first line.
* The `poor` tracking state (app and extension) needs the smoothed confidence to stay low for
  2.5 s. Lowered lids on the last lines of every page dip it briefly, and that shouldn't flash a
  warning each time.
* The extension keeps pause per tab and uses `Alt+Shift+<key>` shortcuts on web pages. It stores
  `extDevicePixelRatio` with the calibration so that one model works at any site zoom.
* Extension **page mode** (`extension/src/pageMode.ts`) handles pages without measurable text
  (canvas and image readers). `PageModeMonitor` switches a tab's session to page mode when fewer
  than 3 readable lines (≥ 8 chars) have been measured in and within half a screen of the view for
  2 s, and back as soon as 3 are in view. It polls on the session's 1 s tick while text is scarce.
  In page mode the layout is `buildPseudoLayout`: evenly spaced pseudo-lines over the largest
  canvas or image in view, or a central column. The PageEndDetector gets `estimate: null`, so only
  glance-down and bottom-dwell can fire. Page turns follow the extension-only setting
  `gr.ext.v1.pageTurn` (`auto | scroll | keys`, not part of `AppSettings`): `resolvePageTurn`
  scrolls in text mode, and in page mode it scrolls when the scroller can move at least half a
  screen. Otherwise `pressPageKeys` dispatches ArrowRight + PageDown (or ArrowLeft + PageUp)
  keydown/keyup to the focused element. Those events are untrusted, so this is best effort. In
  page mode, `findPageModeScroller` also considers the box around the page picture.
  `PageState.pageMode` tells the popup.
* When a running camera stops, the offscreen document checks the camera permission before
  reporting why (`cameraLossCode`). Revoking the permission ends the track, which otherwise looks
  like `camera-in-use`. The setup page announces a new grant again if the permission was revoked
  while it was open.
* A second build target, `artifact` (`npm run build:artifact`), runs the app inside a claude.ai
  Artifact frame. `__GR_TARGET__` is a Vite `define` read only through `src/core/target.ts`
  (`IS_ARTIFACT`), so each build tree-shakes the other's code. In the artifact build the MediaPipe
  import, the camera bring-up and the preloads are dead code; `gazeSource` defaults to
  `simulated` and `sanitizeSettings` refuses `webcam`; the pdf.js worker is a published file named
  by a document-relative URL; and `HostThemeWatcher` (`src/app/hostTheme.ts`) lets "auto" follow
  the host's `data-theme` stamp while telling it apart from the app's own writes.
  `scripts/artifact-html.mjs` assembles and checks the content-only page.
* **Lighting robustness (1.1).** Light moves the lids, and 1.0 read vertical gaze from them. The
  fix has four layers:
  - *Features and model* (`features.ts`, `calibrationModel.ts`): lid-free vertical gaze, the
    stored `CalibrationEnvironment`, `measureOffset`, the upgrade check (see above).
  - *Camera side* (`src/gaze/lighting.ts`, `faceTracker.ts`): a `LightingProbe` in
    `processFrame` reads a few landmark-defined regions of the frame (`VideoFrame.copyTo`, or one
    small canvas) about 6.7 times a second, reduces them to `LightingStats` (17 numbers, never
    pixels) and attaches them to that `FeatureFrame`. `LightingMonitor` turns them into coaching
    flags (`dark` judged from the sclera, so skin tone doesn't matter; `overexposed`, `glare`,
    `backlit`, `side-lit`, `unstable`). `LightingWatch` compares a rolling 10-s
    `LightingSignature` (six ratio components) with the calibration's: "changed" after 5 s at a
    distance ≥ 1.0, "restored" after 5 s ≤ 0.7, with an onset estimate; "changed-again" when, while
    changed, the light moves as far again from the last report (a lamp, then the overhead light off).
    A change that a page-brightness change accounts for (`screenExplainsChange`) is not reported, but
    only once the caller passes screen luminances (`setReference(…, lum)`, `setScreenLuminance`),
    which neither the app nor the extension does yet.
    `AppearanceMonitor` (`src/gaze/appearance.ts`) watches lid openness and eyeSquint against the
    calibration's `AppearanceBaseline`, at the height a lid-free model says the reader looks, and
    reports steps (a light switched on: confirmed in ≈ 2.3 s, backdated to the onset).
  - *Calibration overlay*: lighting coaching while positioning, a signature while the dots show,
    and a `'check'` mode (5 dots measured with `evaluateModel`; "Correct it" applies a refresh
    fitted on the same dots, "Done" leaves the model). A check run starts with
    `calibration {phase: 'start', message: 'check'}` (Dewey then skips calibration coaching; a
    'point' or 'training' means a real calibration took over). Quick and check runs emit
    `accuracy-check` with the mean offset, `offsetXFrac` and `maxDotYLines` (the worst dot: the
    symmetric dots cancel a scale error in the mean). The verdict (badge, words, suggested
    action) is `offsetVerdict` in `src/app/offsetWords.ts`, shared with the toast after "Done"
    (`accuracyCheckView`) so the two can't disagree: on target needs the mean within half a line
    and every dot within 1 line; a dot 1.5 lines off is worth correcting, 2 lines is "Drifted".
    When the correction would still leave a dot a line off (leave-one-dot-out), "Full
    calibration" is the suggested action.
  - *Reading layer*: the ±5-line drift state, re-anchoring and `appearanceChangedAt` (see the
    reading model above).

  The web app's controller wires them (the extension's page session does the same in
  `extension/src/conditions.ts` and `touchUp.ts`): it subscribes to the camera's frames, feeds
  `LightingWatch` (reference: `model.environment.lighting`) and `AppearanceMonitor` (baseline:
  `model.environment.appearance`; gaze height = the model's predicted y / calibration viewport
  height), and emits `lighting-state` about once a second from its 250-ms heartbeat. A lids step
  or a lighting "changed"/"changed-again"/"restored" becomes one `appearance-changed` (`AppearanceChangeFilter`
  merges reports whose onsets are within 6 s: the lids see a change seconds before the lighting
  signature does), and every `appearance-changed` reaches `lineTracker.appearanceChangedAt(t)`.
  After a quick refresh or an applied check correction the app emits `appearance-changed` with
  reason `'refresh'` (keep the line, re-learn the offset); a full calibration resets the tracker
  (`reset({ calibrated: true })`).
  Refreshes are recognised by an unchanged ridge core (`sameRidgeCore`). The drift is kept across
  book opens while the gaze source and calibration stay the same (`driftOwnerKey`,
  `reset({ keepDrift: true })`); a different source mid-book re-learns it.

  Guidance (`GuidanceGate`, `DriftWatch`, `SustainedFlags` in `src/app/logic.ts`): a lighting
  change, or |driftY| ≥ 1.5 lines pinned for 20 s, earns an offer of the quick 5-dot refresh (a
  Dewey line and a toast "The light changed — a quick 5-dot refresh keeps page turns accurate
  [Refresh now] [Not now]"). It waits for a page turn or a 2.5-s pause in reading, and comes at
  most every 10 min, twice per book, never within 3 min of a correction or 20 s of opening a book,
  and not for 30 min after "Not now". A changed light is a standing reason, not a one-shot
  trigger: while `changedSinceCalibration` holds and the episode hasn't been offered, the offer is
  re-requested every lighting tick, so a closed gate only delays it; one offer per episode (reset
  on "restored", a new reference, or a camera restart). Back-lit, glare or dark flags held for 8 s
  get one coaching line per book (a toast when Dewey is hidden or set to 'quiet'). A 1.0
  calibration found at start-up is explained once ("I've learned to handle changing light better
  — please recalibrate once"): on that visit the web app asks first (a "Please recalibrate once"
  toast with Calibrate / Use my mouse / Watch a demo) instead of starting the dots, as the
  extension does; later visits calibrate right away. The accuracy check (A, Settings,
  `check-accuracy`) runs the overlay in `'check'` mode and sums the result up in a toast and a
  Dewey line (`accuracyCheckView`, the overlay's verdict).

* **Diagnostics recorder** (`src/app/diagnostics.ts`, web app only). Settings → Advanced →
  "Record tracking diagnostics (no video)" keeps up to 10 minutes in memory: every feature frame
  (vector, quality, blink, openness, squint, head pose, lighting without the skin-tone-dependent
  `faceLuma` / `faceLin`), every gaze sample with whether
  the pipeline consumed it, every call the controller makes into the reading layer in call order
  (layouts with their line boxes, resume lines, resets, scroll cooldowns, appearance changes),
  compact line estimates, fixations, page-end decisions, page turns, lighting/appearance/accuracy
  events, the model JSON and report, the settings and the environment (browser, screen, device
  pixel ratio, camera track settings and the track's label — usually the camera model with its USB
  ids — but no deviceId/groupId; disclosed in PRIVACY.md). "Stop and download" saves JSON; a top-bar
  chip shows while it records. `bench/replay/replay.ts` re-executes a recording through the
  current reading layer (open loop: the recorded layouts) and reports drift, confidence, replayed
  vs recorded page turns and lighting events; `GR_REPLAY=file.json npm run bench -- bench/replay`.
  A recording made with the same modules replays exactly (src/app/diagnostics.test.ts). Hidden in
  the Artifact build.
