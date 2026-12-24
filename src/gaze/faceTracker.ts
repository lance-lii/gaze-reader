import type { FaceLandmarkerOptions, FilesetResolver } from '@mediapipe/tasks-vision';
import { FACE_LANDMARKER_MODEL_PATH, FACE_LANDMARKER_MODEL_URL, MEDIAPIPE_WASM_DIR } from '../core/constants';
import { IS_ARTIFACT } from '../core/target';
import type { EyeFeatures, FeatureFrame, FeatureSource, LightingStats, Unsubscribe } from '../types';
import {
  cameraSupportError,
  openCamera,
  settleWithin,
  toTrackerError,
  TrackerError,
  type CameraHandle,
  type OpenCameraOptions,
} from './camera';
import type { EyeNetRunner } from './eyeNetRunner';
import { extractEyeFeatures, frameQuality, type BlendshapeLike, type LandmarkLike } from './features';
import { LightingProbe, type LightingBackend, type LightingProbeLike, type LightingSource } from './lighting';
import { blockMediapipeTelemetry } from './mediapipeTelemetry';

export { TrackerError } from './camera';

export type Delegate = 'GPU' | 'CPU';

// ───────────────────────────── MediaPipe seams ─────────────────────────────

type WasmFileset = Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>;

/** The part of a FaceLandmarkerResult we read (the real result type is assignable). */
export interface FaceResultLike {
  readonly faceLandmarks: readonly (readonly LandmarkLike[])[];
  readonly faceBlendshapes?: readonly { readonly categories: readonly BlendshapeLike[] }[];
  readonly facialTransformationMatrixes?: readonly { readonly data: readonly number[] }[];
}

export interface FaceLandmarkerLike {
  detectForVideo(input: TexImageSource, timestampMs: number): FaceResultLike;
  close(): void;
}

/** The subset of `@mediapipe/tasks-vision` we use; injectable for tests. */
export interface VisionModuleLike {
  FilesetResolver: { forVisionTasks(basePath?: string): Promise<WasmFileset> };
  FaceLandmarker: {
    createFromOptions(fileset: WasmFileset, options: FaceLandmarkerOptions): Promise<FaceLandmarkerLike>;
  };
}

export interface LandmarkerConfig {
  wasmBaseUrl: string;
  modelAssetPath: string;
  delegate: Delegate;
  /**
   * Where to get the model when `modelAssetPath` isn't there. The default configuration points
   * `modelAssetPath` at the app's own copy and this at Google's: the app's copy is missing only
   * when it was never fetched (a dev server started offline), and tracking should still work then.
   */
  fallbackModelAssetPath?: string;
}

/** A loaded landmarker, shareable between sources. */
export interface LandmarkerHandle {
  /** May change from 'GPU' to 'CPU' if the GPU keeps failing at runtime. */
  readonly delegate: Delegate;
  /**
   * Runs detection. The timestamp handed to MediaPipe is `timeMs` rounded,
   * bumped so it is strictly greater than every earlier one for this
   * landmarker (MediaPipe rejects repeats, even across sources).
   */
  detect(input: TexImageSource, timeMs: number): FaceResultLike;
  close(): void;
}

/** Consecutive runtime failures on the GPU before we rebuild on the CPU (~1 s at 30 fps). */
const GPU_FAILURE_LIMIT = 30;

class ManagedLandmarker implements LandmarkerHandle {
  private lastTimestamp = -Infinity;
  private consecutiveFailures = 0;
  private demotion: 'idle' | 'pending' | 'failed' = 'idle';
  private closed = false;

  constructor(
    private inner: FaceLandmarkerLike,
    private current: Delegate,
    private readonly createCpu: () => Promise<FaceLandmarkerLike>,
  ) {}

  get delegate(): Delegate {
    return this.current;
  }

  detect(input: TexImageSource, timeMs: number): FaceResultLike {
    if (this.closed) throw new Error('The face landmarker has been closed.');
    const wanted = Number.isFinite(timeMs) ? Math.round(timeMs) : 0;
    // Never hand MediaPipe a non-finite or negative time, even on the first call.
    const ts = Math.max(wanted, this.lastTimestamp + 1, 0);
    this.lastTimestamp = ts;
    try {
      const result = this.inner.detectForVideo(input, ts);
      this.consecutiveFailures = 0;
      return result;
    } catch (err) {
      if (++this.consecutiveFailures >= GPU_FAILURE_LIMIT) this.demoteToCpu();
      throw err;
    }
  }

  /** A lost WebGL context makes every GPU detection throw; the CPU path keeps working. */
  private demoteToCpu(): void {
    if (this.current !== 'GPU' || this.demotion !== 'idle' || this.closed) return;
    this.demotion = 'pending';
    console.warn('[gaze] Face tracking keeps failing on the GPU; switching to the CPU.');
    this.createCpu().then(
      (cpu) => {
        if (this.closed) {
          cpu.close();
          return;
        }
        const old = this.inner;
        this.inner = cpu;
        this.current = 'CPU';
        this.consecutiveFailures = 0;
        this.demotion = 'idle';
        closeQuietly(old);
      },
      (err: unknown) => {
        this.demotion = 'failed';
        console.warn('[gaze] CPU fallback failed too.', err);
      },
    );
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    closeQuietly(this.inner);
  }
}

function closeQuietly(landmarker: FaceLandmarkerLike): void {
  try {
    landmarker.close();
  } catch {
    /* already gone */
  }
}

export interface LandmarkerLoader {
  /** Cached per (wasm base, model, delegate): restarts are instant. Rejects with TrackerError('model-load-failed'). */
  load(cfg: LandmarkerConfig): Promise<LandmarkerHandle>;
  /** Closes and forgets every cached landmarker. Only call once no source is running. */
  dispose(): void;
}

function landmarkerOptions(modelAssetPath: string, delegate: Delegate): FaceLandmarkerOptions {
  return {
    baseOptions: { modelAssetPath, delegate },
    runningMode: 'VIDEO',
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  };
}

/**
 * `cfg.modelAssetPath`, or the fallback when the server says there is no such file. Asked with a
 * HEAD request, so a missing copy costs one small request instead of a failed start. (A dev server
 * answers unknown paths with its HTML page: that is not a model either.) A check that fails any
 * other way (offline, a server error, HEAD refused) says nothing about the copy, so the copy is
 * used, and loading it succeeds or reports the failure: PRIVACY.md promises that only an app
 * without a model of its own asks Google for one.
 */
async function usableModelPath(cfg: LandmarkerConfig): Promise<string> {
  const fallback = cfg.fallbackModelAssetPath;
  if (!fallback || fallback === cfg.modelAssetPath || typeof fetch !== 'function') return cfg.modelAssetPath;
  try {
    const res = await fetch(cfg.modelAssetPath, { method: 'HEAD' });
    const missing = res.ok ? /text\/html/i.test(res.headers.get('content-type') ?? '') : res.status === 404 || res.status === 410;
    if (!missing) return cfg.modelAssetPath;
  } catch {
    return cfg.modelAssetPath; // unreachable, not missing
  }
  console.warn('[gaze] This copy of the app has no face model of its own; fetching it from Google’s model storage instead.');
  return fallback;
}

/** FilesetResolver joins `${base}/${file}`, so a trailing slash would double up. */
const normalizeBase = (url: string): string => url.replace(/\/+$/, '');

export function createLandmarkerLoader(importVision: () => Promise<VisionModuleLike>): LandmarkerLoader {
  const cache = new Map<string, Promise<LandmarkerHandle>>();

  async function create(cfg: LandmarkerConfig): Promise<LandmarkerHandle> {
    const base = normalizeBase(cfg.wasmBaseUrl);
    let vision: VisionModuleLike;
    let fileset: WasmFileset;
    try {
      vision = await importVision();
      fileset = await vision.FilesetResolver.forVisionTasks(base);
    } catch (err) {
      throw new TrackerError('model-load-failed', "Couldn't load the face-tracking runtime.", { cause: err });
    }
    const modelPath = await usableModelPath(cfg);
    const make = (delegate: Delegate): Promise<FaceLandmarkerLike> => {
      // Covers injected loaders too: no landmarker is built without the telemetry guard.
      if (!IS_ARTIFACT) blockMediapipeTelemetry();
      return vision.FaceLandmarker.createFromOptions(fileset, landmarkerOptions(modelPath, delegate));
    };

    try {
      return new ManagedLandmarker(await make(cfg.delegate), cfg.delegate, () => make('CPU'));
    } catch (err) {
      if (cfg.delegate !== 'GPU') throw new TrackerError('model-load-failed', undefined, { cause: err });
      console.warn('[gaze] GPU face tracking is unavailable; falling back to the CPU.', err);
    }
    try {
      return new ManagedLandmarker(await make('CPU'), 'CPU', () => make('CPU'));
    } catch (err) {
      throw new TrackerError('model-load-failed', undefined, { cause: err });
    }
  }

  return {
    load(cfg) {
      const key = `${normalizeBase(cfg.wasmBaseUrl)}|${cfg.modelAssetPath}|${cfg.delegate}`;
      let pending = cache.get(key);
      if (!pending) {
        const p = create(cfg);
        cache.set(key, p);
        // Forget failures so the next attempt (e.g. after going back online) retries.
        p.catch(() => {
          if (cache.get(key) === p) cache.delete(key);
        });
        pending = p;
      }
      return pending;
    },
    dispose() {
      for (const p of cache.values()) p.then((h) => h.close(), () => undefined);
      cache.clear();
    },
  };
}

// The Artifact build can't load MediaPipe (its CSP blocks the model and the WASM),
// so it leaves the library out altogether: the constant branch tree-shakes the import.
const defaultLoader = createLandmarkerLoader(() =>
  IS_ARTIFACT
    ? Promise.reject(new TrackerError('model-load-failed', 'Face tracking isn’t part of this version of Gaze Reader.'))
    : // MediaPipe's built-in usage logging would POST to Google every minute; refuse it first.
      (blockMediapipeTelemetry(), import('@mediapipe/tasks-vision')),
);

function defaultWasmBaseUrl(): string {
  const base = typeof document !== 'undefined' ? document.baseURI : globalThis.location?.href;
  return new URL(MEDIAPIPE_WASM_DIR, base).href;
}

/** The app's own copy of the face model, next to the page (see FACE_LANDMARKER_MODEL_PATH). */
function defaultModelUrl(): string {
  const base = typeof document !== 'undefined' ? document.baseURI : globalThis.location?.href;
  return new URL(FACE_LANDMARKER_MODEL_PATH, base).href;
}

function resolveLandmarkerConfig(opts: Pick<CameraFeatureSourceOptions, 'wasmBaseUrl' | 'modelAssetPath' | 'delegate'>): LandmarkerConfig {
  const common = { wasmBaseUrl: opts.wasmBaseUrl ?? defaultWasmBaseUrl(), delegate: opts.delegate ?? ('GPU' as const) };
  // Served with the app, from its own origin; Google's copy only if that one is missing.
  return opts.modelAssetPath !== undefined
    ? { ...common, modelAssetPath: opts.modelAssetPath }
    : { ...common, modelAssetPath: defaultModelUrl(), fallbackModelAssetPath: FACE_LANDMARKER_MODEL_URL };
}

/** Loads (or returns the cached) shared landmarker. */
export function loadFaceLandmarker(cfg: LandmarkerConfig): Promise<LandmarkerHandle> {
  return defaultLoader.load(cfg);
}

/**
 * Starts downloading and compiling the model ahead of time (e.g. while the
 * onboarding screen explains the camera) so start() is quick. Never rejects or
 * throws; resolves false if the model can't be loaded.
 */
export function preloadFaceLandmarker(
  opts: Pick<CameraFeatureSourceOptions, 'wasmBaseUrl' | 'modelAssetPath' | 'delegate'> = {},
): Promise<boolean> {
  let cfg: LandmarkerConfig;
  try {
    cfg = resolveLandmarkerConfig(opts);
  } catch {
    return Promise.resolve(false); // no usable base URL for the default WASM path (e.g. about:blank)
  }
  return defaultLoader.load(cfg).then(
    () => true,
    () => false,
  );
}

/** Frees every cached landmarker (WASM + WebGL memory). Only call once no source is running. */
export function disposeFaceLandmarkers(): void {
  defaultLoader.dispose();
}

// ──────────────────────────────── Frame drivers ───────────────────────────────

const HAVE_CURRENT_DATA = 2;
const FRAME_INTERVAL_MS = 1000 / 30;
const WATCHDOG_IDLE_MS = 250;
/** No callback from rVFC/rAF for this long → the timer takes over. */
const DRIVER_STALL_MS = 500;
const MODEL_LOAD_TIMEOUT_MS = 60_000;
const FPS_ALPHA = 0.1;
/** Frame-interval bounds for the fps estimate: a 240 Hz ceiling, and one stall can't dominate it for long. */
const MIN_FRAME_INTERVAL_MS = 1000 / 240;
const MAX_FRAME_INTERVAL_MS = 1000;

type Cancel = () => void;

/**
 * Fires once per new frame the compositor receives (Chromium, Safari, Firefox 132+), with the time
 * the frame was captured (or, where the browser doesn't say, presented) on the performance.now()
 * clock, when it reports one.
 */
function driveByVideoFrames(video: HTMLVideoElement, tick: (capturedAt?: number) => void): Cancel {
  let active = true;
  let handle = 0;
  const step = (_now?: number, metadata?: Partial<Pick<VideoFrameCallbackMetadata, 'captureTime' | 'presentationTime'>>): void => {
    if (!active) return;
    handle = video.requestVideoFrameCallback(step);
    const at = metadata?.captureTime ?? metadata?.presentationTime;
    tick(typeof at === 'number' && Number.isFinite(at) ? at : undefined);
  };
  handle = video.requestVideoFrameCallback(step);
  return () => {
    active = false;
    video.cancelVideoFrameCallback(handle);
  };
}

function driveByAnimationFrames(tick: () => void): Cancel {
  if (typeof requestAnimationFrame !== 'function') return () => undefined;
  let active = true;
  let handle = 0;
  const step = (): void => {
    if (!active) return;
    handle = requestAnimationFrame(step);
    tick();
  };
  handle = requestAnimationFrame(step);
  return () => {
    active = false;
    cancelAnimationFrame(handle);
  };
}

/**
 * rVFC and rAF stop when nothing is being painted — a display:none preview, an
 * unrendered offscreen document. A slow timer notices and polls at ~30 Hz until
 * the primary driver comes back. (Background tabs throttle timers anyway.)
 */
function driveByWatchdog(isStalled: () => boolean, tick: () => void): Cancel {
  let active = true;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const loop = (): void => {
    if (!active) return;
    const stalled = isStalled();
    if (stalled) tick();
    if (active) timer = setTimeout(loop, stalled ? FRAME_INTERVAL_MS : WATCHDOG_IDLE_MS);
  };
  timer = setTimeout(loop, WATCHDOG_IDLE_MS);
  return () => {
    active = false;
    clearTimeout(timer);
  };
}

interface TrackProcessorLike {
  readonly readable: ReadableStream<VideoFrame>;
}
type TrackProcessorCtor = new (init: { track: MediaStreamTrack; maxBufferSize?: number }) => TrackProcessorLike;

/**
 * Pulls frames straight from the track (Chromium's MediaStreamTrackProcessor),
 * independent of rendering. Returns null when unsupported. `onStreamEnd` runs
 * if the stream closes or errors on its own (not after cancel), so the caller
 * can fall back to another driver.
 */
function driveByTrackProcessor(
  track: MediaStreamTrack,
  onFrame: (frame: VideoFrame) => void,
  onStreamEnd: () => void,
): Cancel | null {
  const Ctor = (globalThis as unknown as { MediaStreamTrackProcessor?: unknown }).MediaStreamTrackProcessor;
  if (typeof Ctor !== 'function') return null;
  let reader: ReadableStreamDefaultReader<VideoFrame>;
  try {
    reader = new (Ctor as TrackProcessorCtor)({ track, maxBufferSize: 2 }).readable.getReader();
  } catch {
    return null;
  }
  let active = true;
  void (async () => {
    while (active) {
      let chunk: ReadableStreamReadResult<VideoFrame>;
      try {
        chunk = await reader.read();
      } catch {
        break;
      }
      if (chunk.done) break;
      const frame = chunk.value;
      try {
        if (active) onFrame(frame);
      } finally {
        // Unclosed frames exhaust the camera's buffer pool and stall capture.
        frame.close();
      }
    }
    if (active) onStreamEnd();
  })();
  return () => {
    active = false;
    reader.cancel().catch(() => undefined);
  };
}

function isExtensionPage(): boolean {
  const protocol = globalThis.location?.protocol ?? '';
  return /^(chrome|moz|safari-web)-extension:$/.test(protocol);
}

const CAMERA_ENDED_MESSAGE = 'The camera stopped sending video. It may have been unplugged or taken by another app.';

// ───────────────────────────── CameraFeatureSource ─────────────────────────────

export interface CameraFeatureSourceOptions {
  /** Default: new URL(MEDIAPIPE_WASM_DIR, document.baseURI).href */
  wasmBaseUrl?: string;
  /** Default: the app's own copy (FACE_LANDMARKER_MODEL_PATH), else FACE_LANDMARKER_MODEL_URL. */
  modelAssetPath?: string;
  /** Default 'GPU', with automatic fallback to the CPU. */
  delegate?: Delegate;
  /** Element to play the camera into (e.g. a preview); otherwise a hidden one is created. */
  video?: HTMLVideoElement;
  /** Extra camera constraints, merged over the defaults (640×480 @ 30 fps, front camera). */
  constraints?: MediaTrackConstraints;
  /**
   * Keep processing while the document is not rendered (the extension's
   * offscreen document), pulling frames with MediaStreamTrackProcessor where
   * available. Default: true on extension pages, false elsewhere.
   */
  backgroundProcessing?: boolean;
}

/** Injection seams (tests, alternative runtimes). */
export interface FaceTrackerDeps {
  openCamera(opts: OpenCameraOptions): Promise<CameraHandle>;
  loadLandmarker(cfg: LandmarkerConfig): Promise<LandmarkerHandle>;
  now(): number;
  /**
   * Builds the lighting probe (once, at the first session); null turns
   * lighting measurement off. Default: a LightingProbe.
   */
  createLightingProbe(): LightingProbeLike | null;
}

interface Session {
  readonly camera: CameraHandle;
  readonly landmarker: LandmarkerHandle;
  lastVideoTime: number;
  lastDriverTickAt: number;
  /** Time stamped on the last frame processed (frame times never run backwards). */
  lastFrameT: number;
  readonly cancels: Cancel[];
}

/**
 * A frame's capture time is used as its time when it is this recent at most: older means the
 * clocks don't agree (or the frame sat in a queue through a stall), and "now" is the better guess.
 */
const MAX_CAPTURE_LAG_MS = 250;

const NO_FACE = (t: number): FeatureFrame => ({ t, faceFound: false, features: null, quality: 0 });

/**
 * Webcam → MediaPipe Face Landmarker → EyeFeatures, one FeatureFrame per new
 * video frame. Everything stays on the device.
 */
export class CameraFeatureSource implements FeatureSource {
  private readonly opts: CameraFeatureSourceOptions;
  private readonly deps: FaceTrackerDeps;
  private readonly frameListeners = new Set<(frame: FeatureFrame) => void>();
  private readonly errorListeners = new Set<(err: TrackerError) => void>();

  /** Bumped by every stop(); an in-flight start() that sees a newer value backs out. */
  private generation = 0;
  private starting: Promise<void> | null = null;
  /** Cancels the in-flight attempt's wait for the model. */
  private startAbort: AbortController | null = null;
  private pendingCamera: CameraHandle | null = null;
  private session: Session | null = null;

  /**
   * EMA of the interval between processed frames, ms. Averaging intervals (not
   * instantaneous rates, whose mean is inflated by jitter) keeps fps unbiased.
   */
  private frameIntervalEma = 0;
  private lastFrameAt: number | null = null;
  private landmarks: readonly LandmarkLike[] | null = null;
  private error: TrackerError | null = null;
  private frameErrorLogged = false;
  /** undefined until the first session; null when off or after it failed. */
  private lightingProbe: LightingProbeLike | null | undefined = undefined;
  /** The eye-picture network's runner, when the host set one. */
  private eyeNet: EyeNetRunner | null = null;

  constructor(opts: CameraFeatureSourceOptions = {}, deps: Partial<FaceTrackerDeps> = {}) {
    this.opts = { ...opts };
    this.deps = {
      openCamera: deps.openCamera ?? openCamera,
      loadLandmarker: deps.loadLandmarker ?? loadFaceLandmarker,
      now: deps.now ?? (() => performance.now()),
      createLightingProbe: deps.createLightingProbe ?? (() => new LightingProbe()),
    };
  }

  get running(): boolean {
    return this.session !== null;
  }

  /**
   * Has every frame pass through an eye-picture network on its way to the listeners (the frame
   * then carries `features.eyeNet` when the network answered in time); null goes back to
   * delivering frames as they are. The runner stays the caller's to dispose of.
   */
  setEyeNet(runner: EyeNetRunner | null): void {
    this.eyeNet = runner;
  }

  /** The element the camera plays in (for previews); null when stopped and self-created. */
  get video(): HTMLVideoElement | null {
    return this.session?.camera.video ?? this.pendingCamera?.video ?? this.opts.video ?? null;
  }

  /** Processed frames per second (EMA); decays toward 0 if frames stop arriving. */
  get fps(): number {
    if (!this.session || this.lastFrameAt === null || !(this.frameIntervalEma > 0)) return 0;
    const fps = 1000 / this.frameIntervalEma;
    const since = this.deps.now() - this.lastFrameAt;
    return since > 2 * this.frameIntervalEma ? Math.min(fps, 1000 / since) : fps;
  }

  /** Landmarks of the latest frame with a face (normalized image coords), for preview overlays. */
  get lastLandmarks(): readonly LandmarkLike[] | null {
    return this.landmarks;
  }

  /** The most recent start or runtime failure; cleared by the next start(). */
  get lastError(): TrackerError | null {
    return this.error;
  }

  /** The delegate in use while running. */
  get delegate(): Delegate | null {
    return this.session?.landmarker.delegate ?? null;
  }

  /** The browser's id for the camera in use (to notice a switch to another one); null when off or not reported. */
  get deviceId(): string | null {
    try {
      return this.session?.camera.track.getSettings?.().deviceId || null;
    } catch {
      return null;
    }
  }

  /** How lighting is measured ('off' when unsupported or after a failure); null before the first session. */
  get lightingBackend(): LightingBackend | null {
    return this.lightingProbe === undefined ? null : (this.lightingProbe?.backend ?? 'off');
  }

  onFrame(cb: (frame: FeatureFrame) => void): Unsubscribe {
    this.frameListeners.add(cb);
    return () => {
      this.frameListeners.delete(cb);
    };
  }

  /** Failures after a successful start (camera unplugged or taken over). The source has already stopped. */
  onError(cb: (err: TrackerError) => void): Unsubscribe {
    this.errorListeners.add(cb);
    return () => {
      this.errorListeners.delete(cb);
    };
  }

  /**
   * Opens the camera and loads the model (in parallel). Idempotent: concurrent
   * calls share one attempt. Rejects with a TrackerError. If stop() is called
   * before it finishes, the promise resolves without starting (check `running`).
   */
  start(): Promise<void> {
    if (this.session) return Promise.resolve();
    if (this.starting) return this.starting;
    const attempt = this.doStart(++this.generation).finally(() => {
      if (this.starting === attempt) this.starting = null;
    });
    this.starting = attempt;
    return attempt;
  }

  /** Releases the camera and cancels the loop. The loaded model stays cached for a fast restart. */
  stop(): void {
    this.generation++;
    this.starting = null;
    this.startAbort?.abort();
    this.startAbort = null;
    this.pendingCamera?.stop();
    this.pendingCamera = null;
    const s = this.session;
    this.session = null;
    if (s) {
      for (const cancel of s.cancels) {
        try {
          cancel();
        } catch {
          /* keep tearing down */
        }
      }
      s.camera.stop();
    }
    try {
      this.lightingProbe?.reset(); // closes a frame clone still being copied
    } catch {
      this.lightingProbe = null;
    }
    this.frameIntervalEma = 0;
    this.lastFrameAt = null;
    this.landmarks = null;
    this.frameErrorLogged = false;
  }

  private async doStart(gen: number): Promise<void> {
    this.error = null;
    // stop() aborts this: it releases a camera granted after the stop (an open
    // permission prompt itself can't be withdrawn) and ends the model wait.
    const abort = new AbortController();
    this.startAbort = abort;
    const settle = (): void => {
      if (this.startAbort === abort) this.startAbort = null;
    };

    // With the real camera, fail fast here rather than downloading the model for nothing.
    const unsupported = this.deps.openCamera === openCamera ? cameraSupportError() : null;
    if (unsupported) {
      settle();
      throw this.fail(unsupported);
    }

    // The model download is the slow part; overlap it with the permission prompt.
    let model: Promise<LandmarkerHandle>;
    try {
      model = this.deps.loadLandmarker(resolveLandmarkerConfig(this.opts));
    } catch (err) {
      settle();
      throw this.fail(new TrackerError('model-load-failed', undefined, { cause: err }));
    }
    model.catch(() => undefined); // awaited below; don't flag it if the camera fails first

    let camera: CameraHandle;
    try {
      camera = await this.deps.openCamera({ video: this.opts.video, constraints: this.opts.constraints, signal: abort.signal });
    } catch (err) {
      if (gen !== this.generation) return;
      settle();
      throw this.fail(toTrackerError(err));
    }
    if (gen !== this.generation) {
      camera.stop();
      return;
    }
    this.pendingCamera = camera;

    // A camera unplugged during the (possibly long) model download would
    // otherwise start a session that never delivers a frame or an error.
    const track = camera.track;
    const onEnded = (): void => abort.abort(new TrackerError('camera-in-use', CAMERA_ENDED_MESSAGE));
    track.addEventListener('ended', onEnded);
    let landmarker: LandmarkerHandle;
    try {
      if (track.readyState === 'ended') onEnded();
      landmarker = await settleWithin(
        model,
        MODEL_LOAD_TIMEOUT_MS,
        () => new TrackerError('model-load-failed', 'Loading the face-tracking model timed out. Check your connection and try again.'),
        abort.signal,
      );
    } catch (err) {
      camera.stop();
      if (gen !== this.generation) return;
      this.pendingCamera = null;
      settle();
      throw this.fail(err instanceof TrackerError ? err : new TrackerError('model-load-failed', undefined, { cause: err }));
    } finally {
      track.removeEventListener('ended', onEnded);
    }
    if (gen !== this.generation) {
      camera.stop();
      return;
    }
    this.pendingCamera = null;
    settle();
    this.beginSession(camera, landmarker);
  }

  private fail(err: TrackerError): TrackerError {
    this.error = err;
    return err;
  }

  private beginSession(camera: CameraHandle, landmarker: LandmarkerHandle): void {
    const s: Session = { camera, landmarker, lastVideoTime: -1, lastDriverTickAt: this.deps.now(), lastFrameT: Number.NEGATIVE_INFINITY, cancels: [] };
    this.session = s;
    if (this.lightingProbe === undefined) {
      try {
        this.lightingProbe = this.deps.createLightingProbe();
      } catch {
        this.lightingProbe = null;
      }
    }

    const onEnded = (): void => this.handleTrackEnded(s);
    camera.track.addEventListener('ended', onEnded);
    s.cancels.push(() => camera.track.removeEventListener('ended', onEnded));

    const background = this.opts.backgroundProcessing ?? isExtensionPage();
    if (background) {
      const cancel = driveByTrackProcessor(
        camera.track,
        (frame) => this.processFrame(s, frame),
        // The processor gave out while the session lives on: keep frames coming from the video element.
        () => {
          if (this.session === s) this.driveFromVideo(s);
        },
      );
      if (cancel) {
        s.cancels.push(cancel);
        return;
      }
    }
    this.driveFromVideo(s);
  }

  private driveFromVideo(s: Session): void {
    const tick = (capturedAt?: number): void => {
      s.lastDriverTickAt = this.deps.now();
      this.processFrame(s, undefined, capturedAt);
    };
    s.lastDriverTickAt = this.deps.now();
    const video = s.camera.video;
    s.cancels.push(
      typeof video.requestVideoFrameCallback === 'function' ? driveByVideoFrames(video, tick) : driveByAnimationFrames(tick),
      driveByWatchdog(
        () => this.deps.now() - s.lastDriverTickAt > DRIVER_STALL_MS,
        () => this.processFrame(s),
      ),
    );
  }

  private processFrame(s: Session, frame?: VideoFrame, capturedAt?: number): void {
    if (this.session !== s) return;

    let input: TexImageSource;
    let aspectRatio: number;
    if (frame) {
      if (!(frame.displayWidth > 0 && frame.displayHeight > 0)) return;
      input = frame;
      aspectRatio = frame.displayWidth / frame.displayHeight;
    } else {
      const video = s.camera.video;
      if (video.readyState < HAVE_CURRENT_DATA || !(video.videoWidth > 0 && video.videoHeight > 0)) return;
      // Several drivers may fire for the same frame; process each frame once.
      if (video.currentTime === s.lastVideoTime) return;
      s.lastVideoTime = video.currentTime;
      input = video;
      aspectRatio = video.videoWidth / video.videoHeight;
    }

    // When the picture was taken, not when this code got round to it: main-thread work (a page
    // turn, a book being parsed) otherwise becomes jitter in the spacing of the frames, which the
    // gaze filter and the fixation detector read as jitter in the gaze.
    const now = this.deps.now();
    let t = capturedAt !== undefined && capturedAt <= now && now - capturedAt <= MAX_CAPTURE_LAG_MS ? capturedAt : now;
    if (t <= s.lastFrameT) t = Math.max(now, s.lastFrameT + 0.001);
    s.lastFrameT = t;
    let result: FaceResultLike;
    try {
      result = s.landmarker.detect(input, t);
    } catch (err) {
      // One bad frame (or a GPU hiccup) must not kill tracking.
      if (!this.frameErrorLogged) {
        this.frameErrorLogged = true;
        console.warn('[gaze] Face detection failed on a frame; continuing.', err);
      }
      this.landmarks = null;
      this.deliver(s, NO_FACE(t));
      return;
    }
    this.frameErrorLogged = false;
    this.updateFps(t);

    const landmarks = result.faceLandmarks?.[0];
    if (!landmarks || landmarks.length === 0) {
      this.landmarks = null;
      this.deliver(s, NO_FACE(t));
      return;
    }
    this.landmarks = landmarks;
    const features = extractEyeFeatures(
      landmarks,
      result.faceBlendshapes?.[0]?.categories ?? null,
      result.facialTransformationMatrixes?.[0]?.data ?? null,
      { aspectRatio },
    );
    const quality = frameQuality(features);
    // `frame` is still open here: the track-processor driver closes it after this returns.
    const lighting = features ? this.measureLighting(frame ?? s.camera.video, landmarks, features, quality, t) : undefined;
    const out: FeatureFrame = lighting ? { t, faceFound: true, features, quality, lighting } : { t, faceFound: true, features, quality };
    const net = this.eyeNet;
    if (!net || !features) {
      this.deliver(s, out);
      return;
    }
    // Still the frame the landmarks are of: the runner takes its picture of the eyes before this returns.
    const width = frame ? frame.displayWidth : s.camera.video.videoWidth;
    const height = frame ? frame.displayHeight : s.camera.video.videoHeight;
    try {
      net.submit(frame ?? s.camera.video, width, height, landmarks, out, (f) => {
        if (this.session === s) this.emit(f);
      });
    } catch (err) {
      // The network is an extra: tracking never depends on it.
      this.eyeNet = null;
      console.warn('[gaze] The eye-picture network failed on a frame; continuing without it.', err);
      this.emit(out);
    }
  }

  /**
   * A frame on its way to the listeners. With an eye-picture network running, frames with
   * nothing to ask it still take their turn behind the ones it is being asked about.
   */
  private deliver(s: Session, frame: FeatureFrame): void {
    const net = this.eyeNet;
    if (!net) {
      this.emit(frame);
      return;
    }
    try {
      net.submit(s.camera.video, 0, 0, [], frame, (f) => {
        if (this.session === s) this.emit(f);
      });
    } catch {
      this.eyeNet = null;
      this.emit(frame);
    }
  }


  /**
   * A few times a second, lighting statistics from the frame MediaPipe just
   * saw (see lighting.ts). Cheap on the frames it skips. A probe that throws is
   * dropped for good: tracking never depends on it.
   */
  private measureLighting(
    source: LightingSource,
    landmarks: readonly LandmarkLike[],
    features: EyeFeatures,
    quality: number,
    t: number,
  ): LightingStats | undefined {
    const probe = this.lightingProbe;
    if (!probe) return undefined;
    try {
      probe.maybeMeasure(source, landmarks, features, quality, t);
      return probe.take();
    } catch (err) {
      this.lightingProbe = null;
      try {
        probe.dispose();
      } catch {
        /* already broken */
      }
      console.warn('[gaze] Lighting measurement failed; continuing without it.', err);
      return undefined;
    }
  }

  private updateFps(t: number): void {
    if (this.lastFrameAt !== null) {
      const dt = t - this.lastFrameAt;
      if (dt > 0) {
        const interval = Math.min(Math.max(dt, MIN_FRAME_INTERVAL_MS), MAX_FRAME_INTERVAL_MS);
        const ema = this.frameIntervalEma;
        this.frameIntervalEma = ema > 0 ? ema + FPS_ALPHA * (interval - ema) : interval;
      }
    }
    this.lastFrameAt = t;
  }

  private handleTrackEnded(s: Session): void {
    if (this.session !== s) return;
    const err = this.fail(new TrackerError('camera-in-use', CAMERA_ENDED_MESSAGE));
    this.emit(NO_FACE(this.deps.now()));
    this.stop();
    for (const cb of [...this.errorListeners]) {
      try {
        cb(err);
      } catch (listenerErr) {
        console.error('[gaze] onError listener threw', listenerErr);
      }
    }
  }

  private emit(frame: FeatureFrame): void {
    for (const cb of [...this.frameListeners]) {
      try {
        cb(frame);
      } catch (err) {
        console.error('[gaze] onFrame listener threw', err);
      }
    }
  }
}
