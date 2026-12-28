/**
 * The app shell's brain: wires the gaze sources, the reading pipeline, the
 * reader, Dewey and the chrome together, and owns every lifecycle.
 *
 *   source ─► gaze ─► FixationDetector ─► LineTracker ─► PageEndDetector ─► ScrollController
 *
 * Methods are grouped by concern: lifecycle · screens · books · session &
 * progress · pipeline · page turning · layout · sources · calibration ·
 * tracking state · commands & settings · DOM events.
 */
import { CSS_PREFIX, pinchZoomed } from '../core/constants';
import { createEventBus } from '../core/events';
import { createSettingsStore, type SettingsStore } from '../core/settings';
import { readJSON, removeKey, writeJSON } from '../core/storage';
import { APP_VERSION, FULL_APP_URL, IS_ARTIFACT } from '../core/target';
import type {
  AppEvents,
  AppSettings,
  Book,
  BuddyMood,
  CalibrationReport,
  CommandName,
  EventBus,
  FeatureFrame,
  GazeModel,
  GazeSample,
  GazeSource,
  GazeSourceKind,
  LayoutChangeReason,
  LightingFlag,
  LineEstimate,
  LineLayout,
  PageEndDecision,
  ReadingPosition,
  SpeechPriority,
  Unsubscribe,
} from '../types';
import { Buddy, chattinessAllows } from '../buddy/buddy';
import { QuipPicker, type QuipKey } from '../buddy/quips';
import { BUDDY_CLASS } from '../buddy/styles';
import { AppearanceMonitor } from '../gaze/appearance';
import {
  asRidgeGazeModel,
  clearCalibration,
  currentChromeTop,
  loadCalibration,
  modelChromeTop,
  modelZoomChanged,
  saveCalibration,
  savedCalibrationNeedsUpgrade,
} from '../gaze/calibrationModel';
import { EyeNetRunner } from '../gaze/eyeNetRunner';
import { forgetStoredEyeNet, loadStoredEyeNet, sameEyeNet, storeEyeNet, type StoredEyeNet } from '../gaze/eyeNetStore';
import { CameraFeatureSource, preloadFaceLandmarker } from '../gaze/faceTracker';
import { FEATURE_NAMES } from '../gaze/features';
import { REAL_FACE_PRIOR } from '../gaze/gazePrior';
import { LightingWatch, parseLightingSignature } from '../gaze/lighting';
import { MouseGazeSource } from '../gaze/mouseGazeSource';
import { WebcamGazeSource } from '../gaze/webcamGazeSource';
import { isTrackedLineEstimate } from '../reading/lineTracker';
import { LineConfidenceWatch } from '../reading/lineConfidence';
import { listSampleBooks, loadBookFromFile, loadBookFromText, loadBookFromUrl, loadSampleBook, type SampleBookInfo } from '../reader/bookLoader';
import { LibraryError, deleteBook, findLibraryBook, getBook, getProgress, listBooks, saveBook, saveProgress } from '../reader/library';
import type { PdfDocumentHandle, PdfSource } from '../reader/pdf';
import { deletePdfSource, getPdfSource, hasPdfSource, savePdfSource } from '../reader/pdfStore';
import type { PagesSource } from '../reader/readerView';
import { ReaderView } from '../reader/readerView';
import { ScrollController } from '../reader/scrollController';
import { LineTracker } from '../reading/lineTracker';
import { MIN_TRACKING_HZ, PageEndDetector } from '../reading/pageEndDetector';
import { SimulatedReaderSource } from '../reading/simulatedReader';
import { FixationDetector } from '../signal/fixations';
import { accuracyRecordingFileName } from '../gaze/accuracyTest';
import type { AccuracyTestOverlay } from '../ui/accuracyTestOverlay';
import { CalibrationOverlay, type AccuracyCheckResult, type CalibrationFrames, type CalibrationMode } from '../ui/calibrationOverlay';
import { CameraPreview } from '../ui/cameraPreview';
import { DEWEY_FULL_APP_LINE, FULL_APP_LABEL, WEBCAM_UNAVAILABLE_TEXT, WEBCAM_UNAVAILABLE_TITLE } from '../ui/fullApp';
import { DebugOverlay } from '../ui/debugOverlay';
import { DriftCorrection, GazeDot } from '../ui/gazeDot';
import { HelpDialog } from '../ui/helpDialog';
import { LibraryScreen } from '../ui/libraryScreen';
import { Onboarding, hasCompletedOnboarding } from '../ui/onboarding';
import { SettingsPanel } from '../ui/settingsPanel';
import { Toaster, type ToastAction } from '../ui/toast';
import { HeadGestureDetector, type HeadGesture } from '../gaze/headGestures';
import { Topbar } from '../ui/topbar';
import {
  AppearanceChangeFilter,
  BreakTimer,
  DriftWatch,
  GuidanceGate,
  PINNED_MAX_DRIFT_SD_LINES,
  PINNED_MIN_PROBABILITY,
  ProgressMeter,
  ReadingClock,
  SHORTCUTS,
  SustainedFlags,
  TYPICAL_WPM,
  TrackingStateMachine,
  accuracyCheckView,
  calibrationFitsViewport,
  calibrationOriginFits,
  cameraErrorInfo,
  cameraStoppedInfo,
  coachFlag,
  computeWpm,
  correctedGazeBus,
  driftOwnerKey,
  errorMessage,
  faceTrackerUnsupportedInfo,
  firstFullyVisibleIndex,
  formatLines,
  formatMinutes,
  formatPercent,
  lastFullyVisibleIndex,
  minutesLeft,
  previewCorner,
  resolveTheme,
  resumeLineIndex,
  sameRidgeCore,
  sameStatus,
  shortcutFor,
  shouldIgnoreShortcut,
  textEndsOnScreen,
  trackerErrorCode,
  webAssemblyUsable,
  type CameraErrorInfo,
  type SourcePhase,
  type TrackingStatus,
} from './logic';
import {
  DiagnosticsRecorder,
  RECORDED_EVENTS,
  describeEnvironment,
  downloadJson,
  downloadRecording,
  videoTrackOf,
  type PipelineControl,
} from './diagnostics';
import { HostThemeWatcher } from './hostTheme';

type Screen = 'library' | 'reader';

/** Why the webcam must not (re)start on its own until the reader asks for it again. */
type WebcamHold = { reason: 'failed'; detail: string } | { reason: 'uncalibrated' };

interface ReadingSession {
  readonly book: Book;
  readonly clock: ReadingClock;
  readonly meter: ProgressMeter;
  readonly breaks: BreakTimer;
  lastProgressEmitAt: number;
  finished: boolean;
  undos: number;
}

const HEARTBEAT_MS = 250;
const PROGRESS_EVERY_MS = 5000;
const HIDDEN_STOP_MS = 60_000;
/** No camera frame for this long while it runs and the tab is visible: it froze (after the laptop slept, a muted track). */
const CAMERA_STALL_MS = 5000;
/** A camera that stops again this soon after being restarted on its own is reported, not restarted… */
const CAMERA_RESTART_MIN_GAP_MS = 60_000;
/** …and so is one that was already restarted this many times in this long (it keeps stopping). */
const CAMERA_RESTARTS_PER_WINDOW = 2;
const CAMERA_RESTART_WINDOW_MS = 10 * 60_000;
/**
 * After this long below MIN_TRACKING_HZ frames a second (the rate the page-end detector needs to
 * follow the lines, and below which it holds every turn) the reader is told why pages don't turn…
 */
const SLOW_CAMERA_MS = 5000;
/** …and told again when it happens again after the camera was fast enough, at most this often. */
const SLOW_CAMERA_REPEAT_MS = 10 * 60_000;
/** How long a calibration waits for the eye-picture network's worker to read its file. */
const EYE_NET_START_WAIT_MS = 1500;
const SCROLL_SETTLE_MS = 120;
const SAVE_POSITION_MS = 1000;
const ESTIMATE_EMIT_MS = 100;
/** Reading counts as active while gaze was valid this recently… */
const ACTIVE_GAZE_WINDOW_MS = 5000;
/** …or the reader touched the keyboard / wheel / pointer this recently (camera off). */
const ACTIVE_INPUT_WINDOW_MS = 60_000;
const POOR_HINT_AFTER_MS = 8000;
const PRELOAD_DELAY_MS = 2500;
/** Artifact build: how long Dewey lets a new reader settle in before mentioning the full app. */
const FULL_APP_MENTION_DELAY_MS = 20_000;
/** A touch-up offer that found no quiet moment for this long is dropped (the next trigger may raise it again). */
const OFFER_TTL_MS = 120_000;
/** LightingWatch's hold before "back to the calibration's light" is declared (its default). */
const LIGHTING_HOLD_MS = 5000;
/** The eyelid monitor's state reaches the debug panel at most this often. */
const APPEARANCE_DEBUG_MS = 250;
/** Remembers that the "tracker upgraded, please recalibrate once" explanation was given. */
const UPGRADE_EXPLAINED_KEY = 'calibrationUpgradeExplained.v1';
/** The browser's id for the camera the saved calibration was made with, and others the reader chose to read with: `{ deviceId, accepted? }`. */
const CALIBRATION_CAMERA_KEY = 'calibrationCamera.v1';
/** Per book (the id follows): which view of a PDF the reader chose, and that the pages view was pointed out once. */
const PDF_VIEW_PREFIX = 'pdfView.';
const PDF_VIEW_OFFERED_PREFIX = 'pdfViewOffered.';

/** The view this reader last chose for a PDF: its text unless they asked for its pages. */
function pdfViewOf(bookId: string): 'pages' | 'text' {
  return readJSON<unknown>(`${PDF_VIEW_PREFIX}${bookId}`, null) === 'pages' ? 'pages' : 'text';
}

/** An opened PDF: what the pages view shows, and the file handle to close afterwards. */
interface OpenPdfPages {
  handle: PdfDocumentHandle;
  source: PagesSource;
}
/** What Undo brings back after a book was removed from the library. */
interface RemovedBook {
  book: Book;
  progress: ReadingPosition | null;
  /** A PDF's original; null also when it could not be read. */
  pdf: PdfSource | null;
}
/** What the status pill says while page turns wait for the reader's choice after a camera switch. */
const CAMERA_HOLD_REASON = 'Page turns wait: this isn’t the camera you calibrated with. Press C to recalibrate, or P for the choices.';

/** What a calibration run did to the model. */
type CalibrationOutcome = 'standard' | 'refresh' | 'unchanged';

/** Why the reader is offered a 5-dot touch-up. */
interface TouchUpOffer {
  reason: 'lighting' | 'drift';
  since: number;
  /** Drift offers: how far off, and which way (+1 = reads low). */
  lines?: number;
  direction?: number;
}

const TYPOGRAPHY_KEYS: readonly (keyof AppSettings)[] = ['fontSizePx', 'lineHeight', 'fontFamily', 'columnWidthCh'];
const OVERLAY_KEYS: readonly (keyof AppSettings)[] = ['showGazeDot', 'showDebugOverlay', 'showCameraPreview', 'buddyCorner', 'buddyEnabled'];
/** When several re-measures coalesce, the strongest reason wins. */
const MEASURE_PRIORITY: Readonly<Record<LayoutChangeReason, number>> = {
  scroll: 0,
  content: 1,
  resize: 2,
  'page-turn': 3,
  initial: 4,
};

/** Warms up the face tracker. The Artifact build has none: there it does nothing, and the loader tree-shakes away. */
function preloadTracker(): void {
  if (!IS_ARTIFACT) void preloadFaceLandmarker();
}

/** Named timeouts, so every pending timer can be found and cleared. */
class Timers {
  private readonly ids = new Map<string, ReturnType<typeof setTimeout>>();

  set(name: string, fn: () => void, ms: number): void {
    this.clear(name);
    this.ids.set(
      name,
      setTimeout(() => {
        this.ids.delete(name);
        fn();
      }, ms),
    );
  }

  clear(name: string): void {
    const id = this.ids.get(name);
    if (id !== undefined) clearTimeout(id);
    this.ids.delete(name);
  }

  clearAll(): void {
    for (const id of this.ids.values()) clearTimeout(id);
    this.ids.clear();
  }
}

function hasFiles(e: DragEvent): boolean {
  return e.dataTransfer?.types.includes('Files') ?? false;
}

export class AppController {
  readonly bus: EventBus;
  private readonly store: SettingsStore;
  private readonly root: HTMLElement;
  private readonly ac = new AbortController();
  private readonly timers = new Timers();
  private readonly unsubs: Unsubscribe[] = [];
  private started = false;
  private destroyed = false;

  // Views
  private readonly screens: HTMLElement;
  private readonly readerScreen: HTMLElement;
  private readonly library: LibraryScreen;
  private readonly topbar: Topbar;
  private readonly reader: ReaderView;
  private readonly settingsPanel: SettingsPanel;
  private readonly help: HelpDialog;
  private readonly onboarding: Onboarding;
  private readonly toasts: Toaster;
  private readonly preview: CameraPreview;
  private readonly buddy: Buddy;
  private gazeDot: GazeDot;
  /** True while the dot is forced on for the demo (it's rebuilt when this flips). */
  private gazeDotForced = false;
  private readonly debug: DebugOverlay;
  private screen: Screen = 'library';
  private readonly darkQuery: MediaQueryList | null;
  /** Artifact build only: the host frame's theme stamp, which "auto" follows. */
  private readonly hostTheme: HostThemeWatcher | null;

  // Books & reading pipeline
  private readonly fixations = new FixationDetector();
  private readonly lineTracker = new LineTracker();
  private readonly pageEnd: PageEndDetector;
  private scroll: ScrollController | null = null;
  private layout: LineLayout | null = null;
  private session: ReadingSession | null = null;
  /** The open PDF's file, while its own pages are shown (the pages view draws from it). */
  private pdfDoc: PdfDocumentHandle | null = null;
  /** The open book is a PDF whose original file is kept: it can be shown as pages or as text. */
  private pdfAvailable = false;
  /** Stops the "Open from URL" download in flight, if any. */
  private openAbort: AbortController | null = null;
  /** Date.now() of the last heartbeat with a book open (the eye-break timer's wall clock). */
  private lastHeartbeatWall: number | null = null;
  /** The pinch-zoom notice has been shown for the pinch in progress. */
  private pinchExplained = false;
  private openSeq = 0;
  /** Switches of a PDF's view, counted apart from openSeq: V must not call off a book that is loading. */
  private viewSeq = 0;
  private samples: readonly SampleBookInfo[] | null = null;
  private hasRecent = false;
  private turning = false;
  /** Where the forward turn in flight is heading (from its `page-turn` event); null otherwise. */
  private turnTarget: number | null = null;
  /** U pressed while a forward turn was still sliding: undo it as soon as it lands. */
  private pendingUndo = false;
  private scrollSettling = false;
  private pipelineWasBlocked = false;
  private lastEstimateEmitAt = Number.NEGATIVE_INFINITY;
  private pendingMeasure: LayoutChangeReason | null = null;
  private contentObserver: ResizeObserver | null = null;

  // Gaze sources
  private sourceKind: GazeSourceKind | null = null;
  private source: GazeSource | null = null;
  private offSample: Unsubscribe | null = null;
  /** Bumped by every source change; async bring-ups that see a newer value back out. */
  private sourceGen = 0;
  private camera: CameraFeatureSource | null = null;
  private offCameraError: Unsubscribe | null = null;
  /** performance.now() of the last camera frame (with or without a face); the stall watch reads it. */
  private lastCameraFrameAt = Number.NEGATIVE_INFINITY;
  /** A camera frame has arrived since the 'calibrating' phase began (see watchCamera). */
  private cameraFrameSeen = false;
  /** When the camera was restarted on its own, in the last CAMERA_RESTART_WINDOW_MS. */
  private cameraRestarts: number[] = [];
  private slowCameraSince: number | null = null;
  private slowCameraShownAt = Number.NEGATIVE_INFINITY;
  /** The camera has been fast enough since the slow-camera message was last shown (or it never was). */
  private slowCameraRecovered = true;
  /** undefined = not loaded from storage yet. */
  private model: GazeModel | null | undefined = undefined;
  private savedCalibration = false;
  private calibration: CalibrationOverlay | null = null;
  /** The eye-picture network kept in this browser (undefined until first asked for; see eyeNetStore.ts). */
  private eyeNetFile: StoredEyeNet | null | undefined = undefined;
  /** Its worker, while the camera is on. */
  private eyeNetRunner: EyeNetRunner | null = null;
  /** The accuracy test's rounds of dots, while they are up (after its calibration). */
  private accuracyTest: AccuracyTestOverlay | null = null;
  /** The frames of the last full calibration finished in this session: what the accuracy test records. */
  private calibrationFrames: CalibrationFrames | null = null;
  /** The mode of the calibration overlay that is open (see calibrate). */
  private calibrationMode: CalibrationMode | null = null;
  /** A calibration the camera stopped in the middle of: the restart opens it again (see recoverCamera). */
  private resumeCalibration: CalibrationMode | null = null;
  /**
   * The webcam running isn't the one the calibration was made with (its id): automatic page turns
   * wait until the reader recalibrates or chooses to keep reading on the old calibration.
   */
  private cameraHold: string | null = null;
  private forceCalibration = false;
  private webcamHold: WebcamHold | null = null;
  private hiddenLong = false;
  private readonly introduced = new Set<GazeSourceKind>();

  // Tracking state
  private readonly tracking = new TrackingStateMachine();
  /** Whether the line tracker knows the reader's line (the pill's "Unsure of your line"). */
  private readonly lineConfidence = new LineConfidenceWatch();
  private phase: SourcePhase = 'off';
  private phaseDetail: string | undefined;
  private status: TrackingStatus | null = null;
  private pillKey = '';
  private poorHintShown = false;
  private unsureHintShown = false;
  private lastValidGazeAt = Number.NEGATIVE_INFINITY;
  private lastInputAt = Number.NEGATIVE_INFINITY;

  // Loops & misc
  private heartbeatId: ReturnType<typeof setInterval> | null = null;
  private heartbeatCount = 0;
  private progressRaf = 0;
  private dragDepth = 0;
  private greeted = false;
  /** Artifact build: Dewey has mentioned (or is about to mention) the full app. */
  private fullAppMentioned = false;
  private lastError = { key: '', at: 0 };

  // Lighting & eyelid appearance (webcam only), and the guidance they lead to
  private readonly lightingWatch = new LightingWatch();
  private readonly appearance = new AppearanceMonitor(null);
  private readonly headGestures = new HeadGestureDetector();
  private offCameraFrames: Unsubscribe | null = null;
  private lightingState: AppEvents['lighting-state'] | null = null;
  private lastAppearanceDebugAt = Number.NEGATIVE_INFINITY;
  private readonly changeFilter = new AppearanceChangeFilter();
  private readonly sustainedFlags = new SustainedFlags();
  private readonly driftWatch = new DriftWatch();
  private readonly guidance = new GuidanceGate();
  private pendingOffer: TouchUpOffer | null = null;
  /**
   * The quick refresh was offered for the current "light changed since calibration" episode.
   * Until then the changed light is a standing reason to offer it, re-requested every lighting
   * tick, so a gate that was closed when the light changed (a book still settling in, a recent
   * calibration) only delays the offer. Cleared when the light is back, the reference changes or
   * the camera stops.
   */
  private lightingEpisodeOffered = false;
  private pendingCoach: LightingFlag | null = null;
  /** The saved calibration was made by an older tracker: explained once, then calibrate. */
  private upgradePending = false;
  private readonly quips = new QuipPicker();
  /** What the line tracker's learned drift belongs to (driftOwnerKey). */
  private driftOwner: string | null = null;
  /** The drift-corrected gaze Dewey's eyes follow (the gaze dot corrects itself). */
  private readonly driftCorrection = new DriftCorrection();
  /** Latest phase announced by the calibration overlay (tells "Done" from a cancel). */
  private lastCalibrationPhase: AppEvents['calibration']['phase'] | null = null;
  private lastReport: CalibrationReport | null = null;

  // Diagnostics
  private readonly recorder: DiagnosticsRecorder;

  constructor(root: HTMLElement) {
    this.root = root;
    this.bus = createEventBus();
    this.store = createSettingsStore(this.bus);
    const getSettings = (): AppSettings => this.store.get();
    const settings = getSettings();
    this.darkQuery = typeof matchMedia === 'function' ? matchMedia('(prefers-color-scheme: dark)') : null;
    // Before our first data-theme write: whatever is on <html> now is the Artifact host's stamp.
    this.hostTheme = IS_ARTIFACT
      ? new HostThemeWatcher(document.documentElement, () => {
          if (!this.destroyed) this.applyTheme();
        })
      : null;

    root.replaceChildren();
    root.classList.add('gr-app');

    // Screens (made inert while a dialog is open).
    this.screens = document.createElement('div');
    this.screens.className = 'gr-screens';
    this.library = new LibraryScreen({
      onOpenFile: (file) => void this.openFromFile(file),
      onOpenText: (text, title) => void this.openFromText(text, title),
      onOpenUrl: (url) => void this.openFromUrl(url),
      onCancelOpen: () => this.cancelOpen(),
      onOpenSample: (id) => void this.openSample(id),
      onOpenBook: (id) => void this.openSaved(id),
      onDeleteBook: (id, title) => void this.removeBook(id, title),
      onRetrySamples: () => void this.loadSamples(),
      onCommand: (name) => this.bus.emit('command', { name }),
    });
    this.library.mount(this.screens);

    this.readerScreen = document.createElement('div');
    this.readerScreen.className = 'gr-reader-screen';
    this.readerScreen.hidden = true;
    this.topbar = new Topbar({
      bus: this.bus,
      getSettings,
      onSelectSource: (kind) => this.selectSource(kind),
      onExplainStatus: (text) => this.toasts.show({ id: 'status', message: text, durationMs: 6000 }),
    });
    this.topbar.mount(this.readerScreen);
    const stage = document.createElement('div');
    stage.className = 'gr-reader-stage';
    this.readerScreen.appendChild(stage);
    this.screens.appendChild(this.readerScreen);
    root.appendChild(this.screens);

    this.reader = new ReaderView({ mount: stage, bus: this.bus });
    this.reader.applySettings(settings);
    this.pageEnd = new PageEndDetector({ sensitivity: settings.sensitivity, glanceDownToTurn: settings.glanceDownToTurn });

    this.recorder = new DiagnosticsRecorder({ onLimit: () => this.onRecordingLimit() });

    // Floating layers, bottom to top.
    this.preview = new CameraPreview({ onHide: () => this.hidePreview() });
    this.debug = new DebugOverlay({ bus: this.bus, getSettings });
    this.gazeDot = this.createGazeDot();
    // Dewey's eyes follow the gaze where the reading layer believes it is (drift-corrected).
    this.buddy = new Buddy({ bus: correctedGazeBus(this.bus, (s) => this.driftCorrection.correct(s)), getSettings });
    this.toasts = new Toaster();
    this.onboarding = new Onboarding({ bus: this.bus, onClose: () => this.syncModalState() });
    this.settingsPanel = new SettingsPanel({
      bus: this.bus,
      getSettings,
      hasSavedCalibration: () => {
        this.currentModel();
        return this.savedCalibration;
      },
      onForgetCalibration: () => this.forgetCalibration(),
      onRecalibrate: () => this.recalibrate(),
      onCheckAccuracy: () => this.runCommand('check-accuracy'),
      ...(IS_ARTIFACT ? {} : { onAccuracyTest: () => void this.runAccuracyTest() }),
      onShowHelp: () => this.runCommand('show-help'),
      onReplayIntro: () => {
        this.closePanels();
        void this.runOnboarding();
      },
      onClose: () => this.syncModalState(),
      // Downloads don't exist in the Artifact frame.
      ...(IS_ARTIFACT
        ? {}
        : {
            diagnostics: {
              status: () => ({
                recording: this.recorder.recording,
                elapsedMs: this.recorder.elapsedMs,
                limitMs: this.recorder.limitMs,
                hasData: this.recorder.hasData,
              }),
              start: () => this.startRecording(),
              stop: () => this.stopRecording(true),
              download: () => this.downloadRecording(),
            },
            eyeNet: {
              status: () => this.eyeNetStatus(),
              load: (text: string) => this.loadEyeNetFile(text),
              remove: () => this.removeEyeNetFile(),
            },
          }),
    });
    this.help = new HelpDialog({ onClose: () => this.syncModalState() });
    for (const layer of [this.preview, this.debug, this.gazeDot, this.buddy, this.toasts, this.onboarding, this.settingsPanel, this.help]) {
      layer.mount(root);
    }

    this.bindBus();
    this.bindDom();
    this.applyTheme();
    this.updateOverlays();
    this.refreshTracking(performance.now());
  }

  // ─────────────────────────────── Lifecycle ───────────────────────────────

  /** Shows the library, loads samples and recent books, and runs the first-run intro. */
  async start(): Promise<void> {
    if (this.started || this.destroyed) return;
    this.started = true;
    this.showScreen('library');
    const samplesReady = this.loadSamples();
    void this.refreshRecent();
    if (!hasCompletedOnboarding()) {
      await this.runOnboarding(samplesReady);
    } else {
      this.greetLibrary();
      this.schedulePreload();
    }
  }

  /** Surfaces an error to the reader (used by the global error handlers in main.ts). */
  reportError(code: string, message: string): void {
    if (!this.destroyed) this.bus.emit('error', { code, message });
  }

  destroy(): void {
    if (this.destroyed) return;
    this.savePositionNow();
    this.destroyed = true;
    this.store.dispose?.();
    this.openAbort?.abort();
    this.openAbort = null;
    this.sourceGen++;
    this.teardownSource();
    this.recorder.discard();
    this.camera = null;
    this.stopHeartbeat();
    this.timers.clearAll();
    if (this.progressRaf) cancelAnimationFrame(this.progressRaf);
    this.progressRaf = 0;
    this.unobserveContent();
    this.hostTheme?.destroy();
    this.ac.abort();
    for (const off of this.unsubs.splice(0)) off();
    this.scroll?.destroy();
    this.scroll = null;
    this.session = null;
    this.reader.destroy();
    for (const c of [this.help, this.settingsPanel, this.onboarding, this.toasts, this.buddy, this.gazeDot, this.debug, this.preview, this.topbar, this.library]) {
      c.destroy();
    }
    this.bus.clear();
    this.root.replaceChildren();
    this.root.classList.remove('gr-app');
    const html = document.documentElement;
    delete html.dataset.screen;
    delete html.dataset.buddyCorner;
    delete html.dataset.buddy;
  }

  // ──────────────────────────────── Screens ────────────────────────────────

  private showScreen(screen: Screen): void {
    this.screen = screen;
    const reading = screen === 'reader';
    if (reading) this.library.hide();
    else this.library.show();
    this.readerScreen.hidden = !reading;
    this.root.dataset.screen = screen;
    // The reader is a fixed, full-viewport scroller; the page itself must not scroll under it.
    document.documentElement.dataset.screen = screen;
    this.topbar.setAutoHide(reading);
    this.updateOverlays();
  }

  private modalOpen(): boolean {
    return this.settingsPanel.isOpen || this.help.isOpen || this.onboarding.isOpen;
  }

  private syncModalState(): void {
    const blocking = this.modalOpen() || this.calibration !== null || this.accuracyTest !== null;
    this.screens.inert = blocking;
    // A closing dialog may have nowhere to hand focus back to (e.g. a button in
    // another dialog that just closed); keep keyboard paging working.
    const active = document.activeElement;
    if (!blocking && this.session && this.screen === 'reader' && (!active || active === document.body)) this.focusReader();
  }

  /** Closes the settings drawer and help; returns whether anything was open. */
  private closePanels(): boolean {
    const wasOpen = this.settingsPanel.isOpen || this.help.isOpen;
    this.help.close();
    this.settingsPanel.close();
    this.syncModalState();
    return wasOpen;
  }

  private applyTheme(): void {
    const s = this.store.get();
    const theme = resolveTheme(s.theme, this.darkQuery?.matches ?? false, this.hostTheme?.theme ?? null);
    const html = document.documentElement;
    if (this.hostTheme) this.hostTheme.write(theme);
    else html.dataset.theme = theme;
    html.dataset.readingFont = s.fontFamily;
    html.style.colorScheme = theme === 'dark' ? 'dark' : 'light';
    const bg = getComputedStyle(html).getPropertyValue('--gr-bg').trim();
    if (bg) {
      let meta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]');
      if (!meta) {
        meta = document.createElement('meta');
        meta.name = 'theme-color';
        document.head.appendChild(meta);
      }
      meta.content = bg;
    }
  }

  private greetLibrary(): void {
    if (this.greeted) return;
    this.greeted = true;
    this.timers.set(
      'greet',
      () => {
        if (this.session) return;
        this.bus.emit('buddy-say', {
          text: this.hasRecent ? 'Welcome back! Your books are right where you left them.' : "Hi, I'm Dewey! Pick a book and I'll read along.",
          priority: 'normal',
          mood: 'happy',
        });
      },
      700,
    );
  }

  private async runOnboarding(samplesReady: Promise<void> = Promise.resolve()): Promise<void> {
    const pending = this.onboarding.run();
    this.syncModalState();
    const choice = await pending;
    this.syncModalState();
    if (this.destroyed) return;
    if (!choice) {
      this.focusLibraryIfLost();
      this.greetLibrary();
      return;
    }
    if (choice === 'webcam') preloadTracker();
    this.selectSource(choice);
    if (this.session) return;
    // Get them reading straight away, with the guide to how reading eyes work.
    await samplesReady;
    const first = this.samples?.[0];
    if (first && !this.session && !this.destroyed) await this.openSample(first.id);
    else {
      this.focusLibraryIfLost();
      this.greetLibrary();
    }
  }

  /** A dialog that opened on page load has nowhere to hand focus back to; land on the library's primary action. */
  private focusLibraryIfLost(): void {
    if (this.screen !== 'library') return;
    const a = document.activeElement;
    // Checked before the browser's focus fixup, while activeElement may still be the now-hidden Skip or Next button.
    if (!(a instanceof HTMLElement) || a === document.body || a.closest('[hidden]')) this.library.focusPrimary();
  }

  // ───────────────────────────────── Books ─────────────────────────────────

  private async loadSamples(): Promise<void> {
    this.library.setSamples({ status: 'loading' });
    try {
      const samples = await listSampleBooks();
      if (this.destroyed) return;
      this.samples = samples;
      this.library.setSamples({ status: 'ready', samples });
    } catch (err) {
      console.warn('[app] could not load the sample books', err);
      if (!this.destroyed) this.library.setSamples({ status: 'error', message: 'The sample books could not be loaded.' });
    }
  }

  private async refreshRecent(): Promise<void> {
    try {
      const entries = await listBooks();
      if (this.destroyed) return;
      this.hasRecent = entries.length > 0;
      this.library.setRecent(entries);
    } catch (err) {
      console.warn('[app] could not list saved books', err);
    }
  }

  private openFromFile(file: File): Promise<boolean> {
    // Cancellable: a scanned PDF's text recognition can take minutes.
    this.openAbort?.abort();
    const abort = new AbortController();
    this.openAbort = abort;
    return this.openWith(`Opening “${file.name}”…`, (onProgress) => loadBookFromFile(file, { signal: abort.signal, onProgress }), 'file').finally(() => {
      if (this.openAbort === abort) this.openAbort = null;
    });
  }

  private openFromText(text: string, title: string | null): Promise<boolean> {
    // The loader detects the format (text, Markdown or HTML) and a title when none is given.
    return this.openWith(
      'Preparing your text…',
      async () => loadBookFromText(text, { ...(title ? { title } : {}), source: 'paste' }),
      'paste',
    );
  }

  private openFromUrl(url: string): Promise<boolean> {
    let host = url;
    try {
      host = new URL(url).hostname;
    } catch {
      /* keep the raw text */
    }
    this.openAbort?.abort();
    const abort = new AbortController();
    this.openAbort = abort;
    return this.openWith(`Fetching from ${host}…`, (onProgress) => loadBookFromUrl(url, { signal: abort.signal, onProgress }), 'url').finally(() => {
      if (this.openAbort === abort) this.openAbort = null;
    });
  }

  /** Cancel in the library (the URL form, or beside the busy note): stop the download or the text recognition and give the library back. */
  private cancelOpen(): void {
    const abort = this.openAbort;
    if (!abort) return;
    this.openAbort = null;
    this.openSeq++; // whatever that request still returns is no longer wanted
    abort.abort();
    this.library.setBusy(null);
  }

  private openSample(id: string): Promise<boolean> {
    return this.openWith('Opening the sample…', () => loadSampleBook(id));
  }

  private openSaved(id: string): Promise<boolean> {
    return this.openWith('Opening…', async () => {
      const book = await getBook(id);
      if (!book) throw new Error('That book is no longer saved on this device.');
      return book;
    });
  }

  /**
   * Loads a book with a busy indicator; only the most recent request wins. `origin` names the
   * library control that started it, so a failure is explained right there (and stays) instead
   * of in a toast far from the form.
   */
  private async openWith(label: string, load: (onProgress: (message: string) => void) => Promise<Book>, origin?: 'url' | 'paste' | 'file'): Promise<boolean> {
    const seq = ++this.openSeq;
    const fromLibrary = this.screen === 'library';
    const cancellable = origin === 'url' || origin === 'file';
    this.library.setBusy(label, cancellable);
    let busyToast = this.screen === 'reader' ? this.toasts.show({ id: 'opening', message: label, durationMs: 0 }) : null;
    // What a long load says it is doing (reading a scanned PDF's pages) replaces the label.
    const onProgress = (message: string): void => {
      if (seq !== this.openSeq || this.destroyed) return;
      this.library.setBusy(message, cancellable);
      if (busyToast) busyToast = this.toasts.show({ id: 'opening', message, durationMs: 0 });
    };
    try {
      const book = await load(onProgress);
      if (seq !== this.openSeq || this.destroyed) return false;
      await this.openBook(book, seq);
      this.library.resetForms();
      return true;
    } catch (err) {
      if (seq !== this.openSeq || this.destroyed) return false;
      console.warn('[app] could not open the book', err);
      if (origin && fromLibrary && this.screen === 'library') {
        this.library.showOpenError(origin, errorMessage(err));
      } else {
        // Stays until dismissed: the explanation can be long, and nothing else holds it open.
        this.toasts.show({ id: 'open-failed', tone: 'error', title: 'Couldn’t open that book', message: errorMessage(err), durationMs: 0 });
      }
      return false;
    } finally {
      if (busyToast) this.toasts.dismiss(busyToast);
      if (seq === this.openSeq && !this.destroyed) this.library.setBusy(null);
    }
  }

  private async openBook(book: Book, seq: number): Promise<void> {
    // A PDF that was just read from a file: its original, for the pages view (collected under the
    // id the parser gave the book, before that id may change below).
    const freshPdf = book.format === 'pdf' ? await this.collectPdfSource(book.id) : null;
    // Opened before, maybe rendered differently by an earlier version (a new id): keep that entry
    // and its reading position instead of adding a second copy.
    try {
      const known = await findLibraryBook(book);
      if (known && known.id !== book.id) book = { ...book, id: known.id, addedAt: known.addedAt };
    } catch {
      /* the library is a convenience: open the book anyway */
    }
    if (this.session?.book.id === book.id) {
      const pagesNote = freshPdf ? await this.keepPdfOfOpenBook(book.id, freshPdf) : '';
      if (seq !== this.openSeq || this.destroyed) return;
      // Closed to the library while its original was being stored: open it like any other file.
      if (this.session?.book.id === book.id) {
        this.toasts.show({ id: 'already-open', message: `“${book.title}” is already open.${pagesNote}` });
        return;
      }
    }
    // Saving and restoring progress are conveniences: failures must not block reading.
    try {
      await saveBook(book);
    } catch (err) {
      console.warn('[app] could not save the book to the library', err);
      // Reading goes on, but say so: otherwise the book is simply missing from the library next time.
      this.toasts.show({
        id: 'library-save',
        tone: 'warn',
        message: `${err instanceof LibraryError ? err.message : 'This book couldn’t be saved to your library.'} You can read it now, but it won’t be in your library next time.`,
        durationMs: 12_000,
      });
    }
    let position: ReadingPosition | null = null;
    try {
      position = await getProgress(book.id);
    } catch {
      position = null;
    }
    // A PDF's own pages: kept with a book just read, or from an earlier visit; shown when this
    // reader chose the pages view for this book.
    let pdfAvailable = false;
    let pages: OpenPdfPages | null = null;
    if (book.format === 'pdf') {
      if (freshPdf) await savePdfSource(book.id, freshPdf).catch(() => false);
      pdfAvailable = freshPdf !== null || (await hasPdfSource(book.id).catch(() => false));
      if (pdfAvailable && pdfViewOf(book.id) === 'pages') pages = await this.loadPdfPages(book.id, freshPdf);
    }
    if (seq !== this.openSeq || this.destroyed) {
      pages?.handle.destroy();
      return;
    }

    this.endSession();
    this.closePanels();
    // Show the reader before rendering: position restore needs a laid-out scroller.
    this.showScreen('reader');
    try {
      this.renderBook(book, position, pages);
      this.pdfAvailable = pdfAvailable;
    } catch (err) {
      try {
        this.reader.close();
      } catch {
        /* already broken */
      }
      // endSession() above closed the previous book, but its gaze source (possibly the
      // camera) is still running. The library has no status pill, so stop it here.
      this.topbar.setBook(null);
      document.title = 'Gaze Reader';
      this.showScreen('library');
      this.syncSource();
      void this.refreshRecent();
      throw err;
    }
    this.startSession(book, position);
    if (freshPdf?.recognized && !pages) this.explainRecognizedPdf(freshPdf.recognized, pdfAvailable);
    else if (pdfAvailable && !pages) this.offerPdfPages(book);
  }

  /**
   * The open PDF was picked again: keep its original, which may be missing (V asks for the file then),
   * without losing the reader's place. Returns what to add to the "already open" message. A newer
   * request to open a book only makes that message unwanted: it may fail, and this PDF stays open.
   */
  private async keepPdfOfOpenBook(bookId: string, fresh: PdfSource): Promise<string> {
    const missing = !this.pdfAvailable;
    const stored = await savePdfSource(bookId, fresh).catch(() => false);
    const available = stored || (await hasPdfSource(bookId).catch(() => false));
    if (!available || !missing || this.destroyed || this.session?.book.id !== bookId) return '';
    this.pdfAvailable = true;
    this.topbar.setPdfView(this.reader.view);
    this.toasts.dismiss('pdf-pages'); // it may still say to open the file again
    return stored ? ' V now shows its original pages.' : ' V now shows its original pages, until you close Gaze Reader: this browser couldn’t store the file.';
  }

  /** Puts the book on screen: a PDF's own pages when they were asked for and could be opened, its text otherwise. */
  private renderBook(book: Book, position: ReadingPosition | null, pages: OpenPdfPages | null): void {
    if (!pages) {
      this.reader.open(book, position);
      return;
    }
    this.pdfDoc = pages.handle;
    try {
      this.reader.openPages(book, pages.source, position);
    } catch (err) {
      this.pdfDoc = null;
      pages.handle.destroy();
      throw err;
    }
  }

  /** The original of a PDF the loader has just parsed (pdf.js and its helpers load only for PDFs). */
  private async collectPdfSource(bookId: string): Promise<PdfSource | null> {
    try {
      const { takePdfSource } = await import('../reader/pdf');
      return takePdfSource(bookId);
    } catch {
      return null;
    }
  }

  /** Opens the kept original of a PDF for drawing its pages; null (with a message) when that fails. */
  private async loadPdfPages(bookId: string, fresh: PdfSource | null = null): Promise<OpenPdfPages | null> {
    try {
      const source = fresh ?? (await getPdfSource(bookId));
      if (!source) return null;
      const { openPdfDocument } = await import('../reader/pdf');
      const handle = await openPdfDocument(source.bytes);
      return {
        handle,
        source: { pages: source.pages, render: (i, canvas, width, ratio) => handle.render(i, canvas, width, ratio), cancel: (canvas) => handle.cancel(canvas) },
      };
    } catch (err) {
      console.warn('[app] could not open the PDF’s pages', err);
      this.toasts.show({ id: 'pdf-pages', tone: 'warn', message: 'This PDF’s original pages couldn’t be opened, so here is its text.' });
      return null;
    }
  }

  /** Once per book: a PDF opens as text (the best page turning); say that its own pages are a key away. */
  /** A scanned PDF whose text was just read off its pictures: say so (it will have mistakes), and where the pictures are. */
  private explainRecognizedPdf(pages: number, pdfAvailable: boolean): void {
    writeJSON(`${PDF_VIEW_OFFERED_PREFIX}${this.session?.book.id ?? ''}`, 1); // this says it; not the general note as well, next time
    this.toasts.show({
      id: 'pdf-pages',
      message: `This PDF is scanned pages. Its text was read off the ${pages === 1 ? 'picture' : `${pages} pictures`} on this device, so expect the odd wrong letter.${pdfAvailable ? ' The pages themselves are one key away: V.' : ''}`,
      ...(pdfAvailable ? { actions: [{ label: 'Show the pages', primary: true, run: () => void this.togglePdfView() }] } : {}),
      durationMs: 14_000,
    });
  }

  private offerPdfPages(book: Book): void {
    const key = `${PDF_VIEW_OFFERED_PREFIX}${book.id}`;
    if (readJSON<unknown>(key, null) !== null) return;
    writeJSON(key, 1);
    this.toasts.show({
      id: 'pdf-pages',
      message: 'This PDF is shown as plain text, which the eye tracker follows best. Its original pages, with figures and layout, are one key away: V.',
      actions: [{ label: 'Show the pages', primary: true, run: () => void this.togglePdfView() }],
      durationMs: 12_000,
    });
  }

  /** V, or the top bar's button: the open PDF as its own pages, or back to its text. The reader keeps their place. */
  private async togglePdfView(): Promise<void> {
    const session = this.session;
    if (!session || this.calibration || this.turning) return;
    const book = session.book;
    if (book.format !== 'pdf' || !this.pdfAvailable) {
      this.toasts.show({
        id: 'pdf-pages',
        message:
          book.format === 'pdf'
            ? 'The original pages of this PDF aren’t kept on this device. Open the file again to see them.'
            : 'Only PDFs have original pages to switch to.',
      });
      return;
    }
    const next = this.reader.view === 'pages' ? 'text' : 'pages';
    const seq = ++this.viewSeq;
    const pages = next === 'pages' ? await this.loadPdfPages(book.id) : null;
    // A book that finished opening meanwhile has a session of its own, and stays.
    if (seq !== this.viewSeq || this.destroyed || this.session !== session) {
      pages?.handle.destroy();
      return;
    }
    if (next === 'pages' && !pages) return; // loadPdfPages said why
    // The same place in the other view: by how far through the book it is (the two views have
    // different paragraphs to anchor to).
    const at = this.reader.getPosition();
    const position: ReadingPosition | null = at ? { bookId: book.id, fraction: at.fraction, updatedAt: Date.now() } : null;
    writeJSON(`${PDF_VIEW_PREFIX}${book.id}`, next);
    this.toasts.dismiss('pdf-pages');
    this.endSession();
    try {
      this.renderBook(book, position, pages);
    } catch (err) {
      console.warn('[app] could not switch the PDF’s view', err);
      this.reader.open(book, position);
    }
    this.pdfAvailable = true;
    this.startSession(book, position);
    if (position) void saveProgress(position).catch(() => undefined);
  }

  private closeBook(): void {
    const session = this.session;
    const pages = this.scroll?.pagesTurned ?? 0;
    this.endSession();
    this.topbar.setBook(null);
    document.title = 'Gaze Reader';
    this.showScreen('library');
    this.syncSource();
    void this.refreshRecent();
    this.library.focusPrimary();
    if (session && pages > 0) {
      this.bus.emit('buddy-say', {
        text: pages === 1 ? 'One page further than before. Nice!' : `${pages} pages this time. Lovely reading!`,
        priority: 'normal',
        mood: 'happy',
      });
    }
  }

  private async removeBook(id: string, title: string): Promise<void> {
    // Where the removed card sat, so keyboard focus stays in the list instead of jumping to the top.
    const cards = [...this.library.el.querySelectorAll('.gr-card--book')];
    const index = Math.max(0, cards.findIndex((c) => c.contains(document.activeElement)));
    let book: Book | null = null;
    let progress: ReadingPosition | null = null;
    let pdf: PdfSource | null = null;
    let pdfLeft = false;
    try {
      [book, progress] = await Promise.all([getBook(id), getProgress(id)]);
      // A PDF's original goes with the book, and comes back with Undo.
      if (book?.format === 'pdf') pdf = await getPdfSource(id).catch(() => null);
      await deleteBook(id);
      pdfLeft = !(await deletePdfSource(id)) && book?.format === 'pdf';
      removeKey(`${PDF_VIEW_PREFIX}${id}`);
      removeKey(`${PDF_VIEW_OFFERED_PREFIX}${id}`);
    } catch (err) {
      console.warn('[app] could not remove the book', err);
      this.toasts.show({ tone: 'error', message: `Couldn’t remove “${title}”.` });
      return;
    }
    await this.refreshRecent();
    if (!(document.activeElement instanceof HTMLElement) || document.activeElement === document.body) this.library.focusRecent(index);
    this.announceRemoval(id, title, pdfLeft, book ? { book, progress, pdf } : null);
  }

  /** Says that a book was removed; `pdfLeft`: its PDF is still on the device, and can be deleted from here. */
  private announceRemoval(id: string, title: string, pdfLeft: boolean, removed: RemovedBook | null): void {
    this.toasts.show({
      id: `removed:${id}`,
      ...(pdfLeft
        ? { tone: 'warn', message: `Removed “${title}” from your library, but its PDF file couldn’t be deleted from this device.` }
        : { message: `Removed “${title}” from this device.` }),
      actions: [
        ...(removed ? [{ label: 'Undo', primary: true, run: () => void this.restoreBook(removed) }] : []),
        ...(pdfLeft ? [{ label: 'Delete the PDF', run: () => void this.retryPdfRemoval(id, title, removed) }] : []),
      ],
      // Long enough for a keyboard or screen-reader user to reach Undo (WCAG 2.2.1).
      durationMs: 20_000,
    });
  }

  /** Tries again to delete the original of a removed PDF, unless the book is back (Undo, or its file opened again). */
  private async retryPdfRemoval(id: string, title: string, removed: RemovedBook | null): Promise<void> {
    let pdfLeft = true;
    try {
      // This may delete the only copy: when it couldn't be read at the removal, read it now, for Undo.
      if (removed && !removed.pdf) removed = { ...removed, pdf: await getPdfSource(id) };
      // An open book counts too: the library may not have been able to save it.
      if (this.session?.book.id === id || (await getBook(id))) return;
      pdfLeft = !(await deletePdfSource(id));
    } catch (err) {
      console.warn('[app] could not tell whether the book is back; keeping its PDF', err);
    }
    if (!this.destroyed) this.announceRemoval(id, title, pdfLeft, removed);
  }

  private async restoreBook({ book, progress, pdf }: RemovedBook): Promise<void> {
    try {
      await saveBook(book);
      if (progress) await saveProgress(progress);
      if (pdf) await savePdfSource(book.id, pdf);
    } catch (err) {
      console.warn('[app] could not restore the book', err);
      this.toasts.show({ tone: 'error', message: `Couldn’t restore “${book.title}”.` });
    }
    await this.refreshRecent();
  }

  // ──────────────────────────── Session & progress ────────────────────────────

  private startSession(book: Book, position: ReadingPosition | null): void {
    this.scroll = new ScrollController({ scroller: this.reader.scroller, bus: this.bus, getSettings: () => this.store.get() });
    this.session = {
      book,
      clock: new ReadingClock(),
      meter: new ProgressMeter(book.wordCount),
      breaks: new BreakTimer(),
      lastProgressEmitAt: performance.now(),
      finished: false,
      undos: 0,
    };
    this.layout = null;
    // Same source and calibration as the last book: keep the vertical offset already learned.
    this.resetPipeline('auto');
    this.guidance.startSession(performance.now());
    this.driftWatch.reset();
    this.pendingOffer = null;
    this.pendingCoach = null;
    this.topbar.setBook(book);
    this.topbar.setPdfView(this.pdfAvailable ? this.reader.view : null);
    document.title = `${book.title} · Gaze Reader`;
    this.focusReader();
    this.bus.emit('book-opened', {
      id: book.id,
      title: book.title,
      author: book.author,
      wordCount: book.wordCount,
      resumed: (position?.fraction ?? 0) > 0.001,
    });
    this.observeContent();
    this.scheduleMeasure('initial', 50);
    this.updateProgressUi();
    this.startHeartbeat();
    // The simulated reader remembers where it was in the previous book; start it afresh.
    if (this.sourceKind === 'simulated') {
      this.sourceGen++;
      this.teardownSource();
    }
    this.syncSource();
  }

  /** Saves and forgets the current book without changing screens. */
  private endSession(): void {
    if (!this.session) return;
    this.savePositionNow();
    this.emitProgress(performance.now());
    this.session = null;
    this.stopHeartbeat();
    for (const name of ['save-position', 'scroll-settle', 'measure', 'poor-hint', 'resize-hint']) this.timers.clear(name);
    this.pendingMeasure = null;
    this.unobserveContent();
    this.scroll?.destroy();
    this.scroll = null;
    this.turning = false;
    this.pendingUndo = false;
    this.scrollSettling = false;
    this.reader.close();
    this.pdfDoc?.destroy();
    this.pdfDoc = null;
    this.pdfAvailable = false;
    this.topbar.setPdfView(null);
    this.layout = null;
    // The line tracker keeps its drift for the next book (startSession decides whether it fits).
    this.resetPipeline('none');
    this.pendingOffer = null;
    this.toasts.dismiss('touch-up');
  }

  private focusReader(): void {
    const scroller = this.reader.scroller;
    if (!scroller.hasAttribute('tabindex')) scroller.tabIndex = -1;
    scroller.focus({ preventScroll: true });
  }

  private startHeartbeat(): void {
    this.lastHeartbeatWall = null;
    if (this.heartbeatId === null) this.heartbeatId = setInterval(this.heartbeat, HEARTBEAT_MS);
  }

  private stopHeartbeat(): void {
    if (this.heartbeatId !== null) clearInterval(this.heartbeatId);
    this.heartbeatId = null;
  }

  private readonly heartbeat = (): void => {
    const now = performance.now();
    // Background tabs throttle camera frames to about 1 Hz, which would read as
    // "face lost" (and worry Dewey). Hold the state until the tab is visible again.
    if (!document.hidden) this.refreshTracking(now);
    this.recorder.tick(); // stops a recording at its time limit (onRecordingLimit)
    const session = this.session;
    if (!session) return;
    if (!document.hidden) {
      this.watchCamera(now);
      this.tickLighting(now);
      this.pollGuidance(now);
    }
    const s = this.store.get();
    const active = this.isActivelyReading(now);
    const dt = session.clock.tick(now, active);
    session.meter.update(this.reader.progress(), session.clock.minutes);
    // By the wall clock (Date.now keeps running while the machine sleeps; performance.now may not).
    const wall = Date.now();
    const elapsed = this.lastHeartbeatWall === null ? dt : wall - this.lastHeartbeatWall;
    this.lastHeartbeatWall = wall;
    if (session.breaks.tick(dt, active, s.breakIntervalMin, s.breakReminders, elapsed)) this.breakDue(session);
    if (now - session.lastProgressEmitAt >= PROGRESS_EVERY_MS) this.emitProgress(now);
    if (++this.heartbeatCount % 4 === 0) this.updateProgressUi();
  };

  private isActivelyReading(now: number): boolean {
    if (document.hidden || this.screen !== 'reader' || this.modalOpen() || this.calibration) return false;
    return now - this.lastValidGazeAt < ACTIVE_GAZE_WINDOW_MS || now - this.lastInputAt < ACTIVE_INPUT_WINDOW_MS;
  }

  private emitProgress(now: number): void {
    const session = this.session;
    if (!session) return;
    session.lastProgressEmitAt = now;
    const fraction = Math.min(1, Math.max(0, this.progressNow() || 0));
    const minutes = session.clock.minutes;
    this.bus.emit('book-progress', {
      fraction,
      wordsRead: Math.round(fraction * session.book.wordCount),
      wpm: computeWpm(session.meter.wordsAdvanced, session.meter.minutesAtLastAdvance),
      pagesTurned: this.scroll?.pagesTurned ?? 0,
      minutesReading: Math.round(minutes * 10) / 10,
    });
  }

  private scheduleProgressUi(): void {
    if (this.progressRaf) return;
    this.progressRaf = requestAnimationFrame(() => {
      this.progressRaf = 0;
      this.updateProgressUi();
    });
  }

  private updateProgressUi(): void {
    const session = this.session;
    if (!session) return;
    const fraction = this.progressNow();
    const wpm = computeWpm(session.meter.wordsAdvanced, session.meter.minutesAtLastAdvance) ?? TYPICAL_WPM;
    const left = formatMinutes(minutesLeft(fraction, session.book.wordCount, wpm));
    this.topbar.setProgress(fraction, formatPercent(fraction), fraction >= 0.995 || !left ? '' : `${left} left`);
  }

  /**
   * How far through the book the reader is. A book that has been read to its end is at 100 % while
   * its end is on screen, wherever the scroller happens to be: the last page of a book can't
   * scroll to the bottom (the text ends, the page doesn't), and a book that fits on one screen
   * can't scroll at all, so by scroll position alone a finished book read "0 %" or "94 %" and came
   * back in the library as one to continue.
   */
  private progressNow(): number {
    const fraction = this.reader.progress();
    return this.session?.finished && this.onLastPage(this.layout) ? 1 : fraction;
  }

  private breakDue(session: ReadingSession): void {
    this.bus.emit('break-due', { minutesReading: Math.round(session.clock.minutes) });
    // Dewey delivers the reminder; without him, a toast does.
    if (!this.store.get().buddyEnabled) {
      this.toasts.show({
        id: 'break',
        title: 'Time for an eye break',
        message: 'Look at something about 6 metres (20 feet) away for 20 seconds.',
        durationMs: 15_000,
      });
    }
  }

  private finishBook(): void {
    const session = this.session;
    if (!session || session.finished) return;
    session.finished = true;
    this.bus.emit('book-finished', {
      title: session.book.title,
      minutesReading: Math.round(session.clock.minutes),
      pagesTurned: this.scroll?.pagesTurned ?? 0,
    });
    this.savePositionNow();
    this.emitProgress(performance.now());
    this.updateProgressUi();
    this.toasts.show({
      id: 'finished',
      tone: 'success',
      title: 'The end!',
      message: `You finished “${session.book.title}”.`,
      actions: [{ label: 'Back to the library', primary: true, run: () => this.closeBook() }],
      durationMs: 12_000,
    });
  }

  private scheduleSavePosition(): void {
    this.timers.set('save-position', () => this.savePositionNow(), SAVE_POSITION_MS);
  }

  private savePositionNow(): void {
    if (!this.session) return;
    let pos: ReadingPosition | null = null;
    try {
      pos = this.reader.getPosition();
      if (pos) pos = { ...pos, fraction: Math.max(pos.fraction, this.progressNow()) };
    } catch {
      pos = null;
    }
    if (!pos) return;
    saveProgress(pos).catch((err: unknown) => console.warn('[app] could not save reading progress', err));
  }

  // ──────────────────────────────── Pipeline ────────────────────────────────

  private readonly onSample = (s: GazeSample): void => {
    if (!this.session || s.source !== this.sourceKind) return;
    this.bus.emit('gaze', s);
    this.tracking.push(s);
    // A mouse source keeps emitting valid samples from a pointer left resting, so it is no proof
    // anyone is there; real pointer movement counts as input instead (see bindDom).
    if (s.valid && s.source !== 'mouse') this.lastValidGazeAt = s.t;

    if (this.pipelineBlocked()) {
      this.pipelineWasBlocked = true;
      this.recorder.gaze(s, false);
      return;
    }
    this.recorder.gaze(s, true);
    if (this.pipelineWasBlocked) {
      // Don't let a fixation straddle a pause (dialog, scroll, calibration).
      // (A recording replays this from the samples' "fed" flags.)
      this.pipelineWasBlocked = false;
      this.fixations.reset();
    }

    const { completed } = this.fixations.push(s);
    if (completed) {
      this.bus.emit('fixation', completed);
      const estimate = this.lineTracker.onFixation(completed);
      this.bus.emit('line-estimate', estimate);
      this.recorder.estimate(estimate, true);
      this.lastEstimateEmitAt = s.t;
      this.onReadingEstimate(estimate);
    }
    const live = this.lineTracker.onSample(s);
    if (live && s.t - this.lastEstimateEmitAt >= ESTIMATE_EMIT_MS) {
      this.bus.emit('line-estimate', live);
      this.recorder.estimate(live, false);
      this.lastEstimateEmitAt = s.t;
    }
    const decision = this.pageEnd.update({ t: s.t, gaze: s, estimate: this.lineTracker.estimate, layout: this.layout });
    if (this.debug.visible) this.debug.showDecision(decision);
    if (decision.trigger) this.onPageEnd(decision);
  };

  /** A fixation was placed on a line: note reading (guidance waits for pauses) and watch the drift. */
  private onReadingEstimate(e: LineEstimate): void {
    if (e.lineIndex < 0) return;
    this.guidance.noteReading(e.t);
    if (this.sourceKind !== 'webcam') return;
    this.lineConfidence.push(e);
    const pitch = this.layout?.linePitch ?? NaN;
    const sd = isTrackedLineEstimate(e) ? (e.driftSdY ?? NaN) : NaN;
    const pinned = e.probability >= PINNED_MIN_PROBABILITY && !(sd > PINNED_MAX_DRIFT_SD_LINES * pitch);
    if (this.driftWatch.push(e.t, e.driftY, pitch, pinned)) {
      this.requestOffer({ reason: 'drift', since: e.t, lines: this.driftWatch.peakLines, direction: this.driftWatch.direction });
    }
  }

  /** The reading model only sees samples while the text is still and the reader is looking at it. */
  private pipelineBlocked(): boolean {
    return (
      this.layout === null ||
      this.phase !== 'running' ||
      this.screen !== 'reader' ||
      document.hidden ||
      this.turning ||
      this.scrollSettling ||
      (this.scroll?.animating ?? false) ||
      this.calibration !== null ||
      this.modalOpen() ||
      this.pinchBlocked()
    );
  }

  /** Pinch-zoomed: the reading model waits (see pinchZoomed), and the reader is told why, once per pinch. */
  private pinchBlocked(): boolean {
    const zoomed = pinchZoomed();
    if (zoomed && !this.pinchExplained && this.sourceKind !== null) {
      this.toasts.show({
        id: 'pinch-zoom',
        tone: 'warn',
        message: 'The page is pinch-zoomed, so what you look at isn’t where the text was measured. Pages won’t turn by themselves until you pinch back out.',
        durationMs: 9000,
      });
    }
    this.pinchExplained = zoomed;
    return zoomed;
  }

  /**
   * Resets fixations and the page-end detector, and the line tracker as asked:
   *  - 'none' keeps it (and its learned drift);
   *  - 'auto' starts it over but keeps the drift when it was learned with the same gaze source
   *    and calibration (reopening a book), otherwise starts from "calibration is about right";
   *  - 'fresh' always starts over (a new calibration): the light is the calibration's, so the
   *    drift prior drops its "the light may differ" uniform share (reset({ calibrated: true })).
   */
  private resetPipeline(tracker: 'none' | 'auto' | 'fresh'): void {
    this.fixations.reset();
    this.pageEnd.reset();
    // Even with the tracker kept (an in-place refresh), its confidence belongs to the old gaze model.
    this.lineConfidence.reset();
    let keepDrift = false;
    const calibrated = tracker === 'fresh';
    if (tracker !== 'none') {
      const owner = this.currentDriftOwner();
      keepDrift = tracker === 'auto' && owner !== null && owner === this.driftOwner;
      this.lineTracker.reset(keepDrift ? { keepDrift: true } : calibrated ? { calibrated: true } : {});
      this.driftOwner = owner;
      this.driftWatch.reset();
    }
    this.recordInput({ k: 'pipeline-reset', t: performance.now(), full: tracker !== 'none', keepDrift, ...(calibrated ? { calibrated } : {}) });
    this.pipelineWasBlocked = false;
    this.lastEstimateEmitAt = Number.NEGATIVE_INFINITY;
    // A book just opened, or a calibration just ended: the reading layer has nothing to go on yet,
    // so whatever the reader looks at first (the phone, the keyboard) waits out a cooldown.
    this.notifyScrolled();
  }

  /** Who the drift learned from here on belongs to: the source that is (or will be) running, and its calibration. */
  private currentDriftOwner(): string | null {
    const kind = this.sourceKind ?? this.store.get().gazeSource;
    return driftOwnerKey(kind, kind === 'webcam' ? this.currentModel()?.trainedAt : null);
  }

  /** A different gaze source (or calibration) took over mid-book: keep the line, re-learn the offset. */
  private adoptDriftOwner(): void {
    const owner = this.currentDriftOwner();
    if (owner === this.driftOwner) return;
    this.driftOwner = owner;
    this.driftWatch.reset();
    const t = performance.now();
    this.lineTracker.appearanceChangedAt(t);
    this.recordInput({ k: 'appearance', t, at: t });
  }

  private resetFixations(unblock: boolean): void {
    this.fixations.reset();
    if (unblock) this.pipelineWasBlocked = false;
    this.recordInput({ k: 'fixations-reset', t: performance.now(), unblock });
  }

  /**
   * Starts the page-end detector's cooldown (every scroll, automatic or not). `undone`: the scroll
   * took back a page turn, and the reader may now finish the page without looking up it first.
   */
  private notifyScrolled(undone = false, resumeBottom?: number): void {
    const t = performance.now();
    if (undone) this.pageEnd.notifyUndone(t);
    else this.pageEnd.notifyScrolled(t, resumeBottom);
    this.recordInput(undone ? { k: 'scrolled', t, undone: true } : resumeBottom !== undefined ? { k: 'scrolled', t, resumeBottom } : { k: 'scrolled', t });
  }

  private recordInput(entry: PipelineControl): void {
    if (this.recorder.recording) this.recorder.input(entry);
  }

  // ────────────────────────────── Page turning ──────────────────────────────

  private onPageEnd(decision: PageEndDecision): void {
    const scroll = this.scroll;
    if (!scroll || this.turning || scroll.animating) return;
    // The reader has reached the last line of the book. The reader view keeps
    // generous padding below the text, so the scroller isn't "at the end" yet,
    // but turning would only show a blank page with nothing left to read.
    // Pausing auto-scroll stops page turns, not the finale: a reader who paged
    // through by hand still finished the book.
    if (scroll.atEnd() || this.onLastPage(this.layout)) {
      this.finishBook();
      this.notifyScrolled();
      return;
    }
    // Paused, or held after a camera switch until the reader chooses (see checkCamera).
    if (!this.store.get().autoScroll || this.cameraHeld()) return;
    void this.turnPage({ auto: true, reason: decision.reason, decision });
  }

  private async pageForward(): Promise<void> {
    const scroll = this.scroll;
    if (!scroll || !this.session) return;
    if (this.turning) {
      // Pressed again mid-turn: the reader is ahead of the animation, so land it now.
      if (scroll.animating && this.turnTarget !== null) void scroll.scrollTo(this.turnTarget, 0);
      return;
    }
    if (scroll.atEnd()) {
      this.finishBook();
      return;
    }
    // Measure afresh: while a manual scroll settles, the stored layout describes the old position.
    const layout = this.measure('scroll') ?? this.layout;
    const lastPage = this.onLastPage(layout);
    await this.turnPage({ auto: false, reason: 'manual', layout });
    // An explicit "next page" on the last page still moves, then celebrates.
    if (lastPage && this.scroll === scroll) this.finishBook();
  }

  private async turnPage(opts: { auto: boolean; reason: string; decision?: PageEndDecision; layout?: LineLayout | null }): Promise<void> {
    const scroll = this.scroll;
    if (!scroll || this.turning || scroll.animating) return;
    // An automatic turn must use the layout the decision's line index refers to.
    const layout = opts.layout ?? this.layout ?? this.measure('scroll');
    const lines = layout?.lines ?? [];
    const target =
      opts.decision && opts.decision.targetLineIndex >= 0 && opts.decision.targetLineIndex < lines.length
        ? opts.decision.targetLineIndex
        : lastFullyVisibleIndex(lines);
    const oldDocTop = lines[target]?.docTop ?? null;
    const startTop = this.reader.scroller.scrollTop;
    if (opts.decision) this.bus.emit('page-end', opts.decision);
    this.turning = true;
    this.turnTarget = null;
    try {
      await scroll.turnPage(layout, target, { auto: opts.auto, reason: opts.reason });
    } catch (err) {
      console.warn('[app] page turn failed', err);
    } finally {
      this.turning = false;
      this.turnTarget = null;
    }
    const undoNext = this.pendingUndo;
    this.pendingUndo = false;
    if (this.scroll !== scroll || !this.session) return;
    if (Math.abs(this.reader.scroller.scrollTop - startTop) < 1) {
      // Nothing moved, so the reading model is still right; just start the cooldown.
      this.notifyScrolled();
    } else {
      this.afterJump('turn', oldDocTop);
    }
    // Same path as pressing U just after the turn landed; undoTurn sets `turning` synchronously.
    if (undoNext) void this.undoTurn();
  }

  /** Every remaining line of the book is on screen (see textEndsOnScreen in logic.ts). */
  private onLastPage(layout: LineLayout | null): boolean {
    if (!layout) return false;
    return textEndsOnScreen(layout.lines, layout.viewport.bottom, this.textBottom());
  }

  /**
   * Viewport y of the bottom of the book's text: the last chapter, which the
   * reader view renders just before its "End of book" marker. Null when that
   * structure isn't found (then the line layout decides).
   */
  private textBottom(): number | null {
    const end = this.reader.content.querySelector(`:scope > .${CSS_PREFIX}end`);
    const lastChapter = end?.previousElementSibling;
    if (!lastChapter) return null;
    const r = lastChapter.getBoundingClientRect();
    return r.height > 0 ? r.bottom : null;
  }

  private async pageBack(): Promise<void> {
    const scroll = this.scroll;
    if (!scroll || this.turning || scroll.animating) return;
    this.turning = true;
    try {
      await scroll.pageBack(this.layout);
    } catch (err) {
      console.warn('[app] page back failed', err);
    } finally {
      this.turning = false;
    }
    if (this.scroll === scroll && this.session) this.afterJump('back');
  }

  private async undoTurn(): Promise<void> {
    const scroll = this.scroll;
    const session = this.session;
    if (!scroll || !session) return;
    if (this.turning) {
      // Pressed while a forward turn is still sliding: take it back as soon as it lands.
      // (turnTarget is set only during a forward turn, so an undo or page-back animation
      // still ignores it, and holding U can't queue several undos.)
      if (this.turnTarget !== null) this.pendingUndo = true;
      return;
    }
    this.turning = true;
    let undone = false;
    try {
      undone = await scroll.undo();
    } catch (err) {
      console.warn('[app] undo failed', err);
    } finally {
      this.turning = false;
    }
    if (this.scroll !== scroll || this.session !== session) return;
    if (!undone) {
      this.toasts.show({ id: 'undo', message: 'There’s no page turn to undo.' });
      return;
    }
    this.afterJump('undo');
    session.undos++;
    if (session.undos === 2 && this.store.get().sensitivity !== 'relaxed') {
      this.toasts.show({
        id: 'undo',
        title: 'Pages turning too early?',
        message: 'Relaxed sensitivity waits until you have clearly finished the page.',
        actions: [{ label: 'Use Relaxed', primary: true, run: () => this.store.update({ sensitivity: 'relaxed' }) }],
      });
    }
  }

  /** After any programmatic jump: re-measure, re-seat the line tracker, start the cooldown. */
  private afterJump(kind: 'turn' | 'back' | 'undo', oldDocTop: number | null = null): void {
    this.timers.clear('scroll-settle');
    this.scrollSettling = false;
    const layout = this.measure(kind === 'undo' ? 'scroll' : 'page-turn');
    let resumeBottom: number | undefined;
    if (layout && kind !== 'undo') {
      const resume = kind === 'turn' ? resumeLineIndex(layout.lines, oldDocTop, layout.linePitch) : firstFullyVisibleIndex(layout.lines);
      if (resume >= 0) {
        this.lineTracker.afterPageTurn(resume);
        this.recordInput({ k: 'resume', t: performance.now(), line: resume });
        if (kind === 'turn') resumeBottom = layout.lines[resume]?.bottom;
      }
    }
    this.notifyScrolled(kind === 'undo', resumeBottom);
    this.resetFixations(false);
    this.updateProgressUi();
    this.scheduleSavePosition();
  }

  // ───────────────────────────────── Layout ─────────────────────────────────

  private measure(reason: LayoutChangeReason): LineLayout | null {
    if (!this.session || this.screen !== 'reader') return null;
    let layout: LineLayout;
    try {
      layout = this.reader.measureLayout();
    } catch (err) {
      console.warn('[app] measuring the text failed', err);
      return this.layout;
    }
    this.layout = layout;
    this.lineTracker.setLayout(layout, reason);
    if (this.recorder.recording) this.recorder.layout(layout, reason, performance.now());
    this.bus.emit('layout', layout);
    return layout;
  }

  /** Debounced re-measure; coalesced requests keep the strongest reason. */
  private scheduleMeasure(reason: LayoutChangeReason, delayMs = 150): void {
    if (!this.session) return;
    const pending = this.pendingMeasure;
    if (pending === null || MEASURE_PRIORITY[reason] > MEASURE_PRIORITY[pending]) this.pendingMeasure = reason;
    this.timers.set(
      'measure',
      () => {
        const r = this.pendingMeasure ?? reason;
        this.pendingMeasure = null;
        // A turn in flight re-measures when it lands.
        if (this.turning || this.scroll?.animating) return;
        this.measure(r);
      },
      delayMs,
    );
  }

  private observeContent(): void {
    this.unobserveContent();
    if (typeof ResizeObserver === 'undefined') return;
    // Catches late font loads and typography changes that reflow the text.
    let last: { width: number; height: number } | null = null;
    this.contentObserver = new ResizeObserver((entries) => {
      const box = entries[entries.length - 1]?.contentRect;
      if (box) {
        // A reflow (typography, window width, zoom, late fonts or images) moves the text, so
        // stored undo offsets would land on unrelated text. Height-only window resizes don't
        // change the content box, so they keep the history.
        if (last && (Math.abs(box.width - last.width) > 0.5 || Math.abs(box.height - last.height) > 0.5)) {
          this.scroll?.clearHistory();
        }
        last = { width: box.width, height: box.height };
      }
      this.scheduleMeasure('content');
    });
    this.contentObserver.observe(this.reader.content);
  }

  private unobserveContent(): void {
    this.contentObserver?.disconnect();
    this.contentObserver = null;
  }

  private readonly onReaderScroll = (): void => {
    this.scheduleProgressUi();
    if (!this.session || this.turning || this.scroll?.animating) return;
    // The trailing scroll event of a jump we have already measured.
    if (!this.scrollSettling && this.layout && Math.abs(this.reader.scroller.scrollTop - this.layout.scrollTop) < 1) return;
    this.scrollSettling = true;
    this.notifyScrolled();
    this.timers.set(
      'scroll-settle',
      () => {
        this.scrollSettling = false;
        if (!this.session) return;
        this.scroll?.noteManualScroll(this.reader.scroller.scrollTop);
        this.measure('scroll');
        this.resetFixations(false);
        this.scheduleSavePosition();
      },
      SCROLL_SETTLE_MS,
    );
  };

  // ──────────────────────────────── Sources ────────────────────────────────

  private viewportSize(): { width: number; height: number } {
    return { width: window.innerWidth, height: window.innerHeight };
  }

  /** The source that should be running right now, or null. */
  private desiredSource(): GazeSourceKind | null {
    if (this.destroyed || !this.session || this.hiddenLong) return null;
    const kind = this.store.get().gazeSource;
    if (kind === 'webcam' && this.webcamHold) return null;
    return kind;
  }

  /** Brings the running source in line with desiredSource(). Idempotent; safe to call at any time. */
  private syncSource(): void {
    const want = this.desiredSource();
    // The reader chose another source: a calibration the camera interrupted isn't theirs to finish now.
    if (this.store.get().gazeSource !== 'webcam') this.resumeCalibration = null;
    if (want !== null && want === this.sourceKind) return;
    const gen = ++this.sourceGen;
    this.teardownSource();
    if (want === null) {
      this.setIdlePhase();
      return;
    }
    this.sourceKind = want;
    void this.bringUp(want, gen);
  }

  /** The user picked a source (top bar, toast action, onboarding). Re-picking the current one retries it. */
  private selectSource(kind: GazeSourceKind): void {
    if (IS_ARTIFACT && kind === 'webcam') {
      this.webcamUnavailable();
      return;
    }
    if (kind === 'webcam') this.webcamHold = null;
    const s = this.store.get();
    const patch: Partial<AppSettings> = {};
    // The demo exists to show automatic page turns.
    if (kind === 'simulated' && !s.autoScroll) patch.autoScroll = true;
    if (s.gazeSource !== kind) patch.gazeSource = kind;
    if (Object.keys(patch).length > 0) this.store.update(patch);
    if (patch.gazeSource === undefined) this.syncSource();
    if (kind === 'webcam' && !this.session) preloadTracker();
  }

  private async bringUp(kind: GazeSourceKind, gen: number): Promise<void> {
    const stale = (): boolean => gen !== this.sourceGen || this.destroyed;
    try {
      let source: GazeSource;
      if (kind === 'webcam') {
        const camera = await this.prepareWebcam(gen);
        if (stale()) return;
        if (!camera) {
          this.teardownSource();
          this.setIdlePhase();
          return;
        }
        source = new WebcamGazeSource({ features: camera, getModel: () => this.model ?? null });
      } else {
        this.setPhase('starting');
        source =
          kind === 'mouse'
            ? new MouseGazeSource({ noisePx: () => this.store.get().mouseNoisePx })
            : new SimulatedReaderSource({
                getLayout: () => this.layout,
                wpm: () => this.store.get().simulatedWpm,
                seed: (Date.now() ^ Math.floor(Math.random() * 0x7fffffff)) >>> 0,
              });
      }
      const off = source.onSample(this.onSample);
      try {
        await source.start();
      } catch (err) {
        off();
        throw err;
      }
      if (stale()) {
        off();
        source.stop();
        return;
      }
      this.source = source;
      this.offSample = off;
      // A drift learned with another source (or calibration) doesn't apply to this one.
      if (this.session) this.adoptDriftOwner();
      this.setPhase('running');
      this.introduceSource(kind);
    } catch (err) {
      if (stale()) return;
      console.error(`[app] could not start the ${kind} source`, err);
      this.teardownSource();
      if (kind === 'webcam') {
        this.cameraFailed(err);
        this.setIdlePhase();
      } else {
        this.setPhase('error', errorMessage(err));
        this.toasts.show({ id: 'source', tone: 'error', title: 'Couldn’t start', message: errorMessage(err) });
      }
    }
  }

  /** Stops whatever is running (or starting), including the camera and any calibration. */
  private teardownSource(): void {
    // Its 'Refresh now' button belongs to the webcam session being torn down.
    this.toasts.dismiss('refresh-calibration');
    this.offSample?.();
    this.offSample = null;
    this.source?.stop();
    this.source = null;
    this.sourceKind = null;
    // Resolves the pending run() with null; the bring-up sees a stale generation and backs out.
    this.calibration?.cancel();
    this.accuracyTest?.cancel();
    this.offCameraError?.();
    this.offCameraError = null;
    this.offCameraFrames?.();
    this.offCameraFrames = null;
    this.camera?.stop();
    this.stopEyeNet();
    this.stopConditionWatch();
    this.resetFixations(true);
    this.updateOverlays();
  }

  /**
   * Starts the camera and makes sure there is a usable calibration. Returns
   * the running camera, or null (after telling the reader why) when the
   * webcam can't be used.
   */
  private async prepareWebcam(gen: number): Promise<CameraFeatureSource | null> {
    // Unreachable in the Artifact build (the webcam can't be selected there); the early
    // return also keeps the camera and face-tracker code out of that bundle.
    if (IS_ARTIFACT) return null;
    if (!this.forceCalibration && !this.currentModel() && this.explainUpgradeIfNeeded()) {
      // Say why before a minute of dots, and let the reader choose when (as the extension does):
      // the overlay would cover a toast, the page is inert under it, and Dewey may be hidden.
      // The camera isn't switched on for nothing. "Calibrate" (recalibrate()) clears the hold.
      this.webcamHold = { reason: 'uncalibrated' };
      this.showNotCalibrated();
      return null;
    }
    const stale = (): boolean => gen !== this.sourceGen || this.destroyed;
    this.setPhase('starting');
    this.camera ??= new CameraFeatureSource();
    const camera = this.camera;
    try {
      await camera.start();
    } catch (err) {
      if (!stale()) this.cameraFailed(err);
      return null;
    }
    if (stale()) return null;
    if (!camera.running) {
      this.cameraFailed(camera.lastError ?? new Error('The camera did not start.'));
      return null;
    }
    this.offCameraError?.();
    this.offCameraError = camera.onError((err) => this.onCameraRuntimeError(err));
    // Lighting and eyelid watch, diagnostics (subscribed before any calibration, so a recording has its frames).
    this.offCameraFrames?.();
    this.offCameraFrames = camera.onFrame(this.onCameraFrame);
    this.startEyeNet(camera);
    this.updateOverlays();

    const model = this.currentModel();
    // The camera restarted in the middle of a calibration: open it again, and say why.
    const resume = this.resumeCalibration;
    this.resumeCalibration = null;
    if (resume) {
      this.toasts.show({ id: 'calibration-restart', message: 'The camera stopped and started again, so the calibration starts over.' });
    }
    if (!model || this.forceCalibration || resume) {
      const outcome = await this.calibrate(model && resume ? resume : 'standard', gen);
      if (!outcome) return null;
      this.afterCalibration(outcome, 'bring-up');
      this.checkCamera(camera);
      return camera;
    }
    const fit = this.calibrationFit(model);
    if (fit !== 'fits') {
      const text =
        fit === 'size'
          ? 'Your window changed size, so let’s do a quick 5-dot refresh.'
          : 'Your window layout changed (fullscreen or toolbar), so let’s do a quick 5-dot refresh.';
      this.bus.emit('buddy-say', { text, priority: 'high', mood: 'thinking' });
      const outcome = await this.calibrate('quick', gen);
      if (!outcome) return null;
      this.afterCalibration(outcome, 'bring-up');
      this.checkCamera(camera); // a 5-dot touch-up doesn't make the calibration another camera's
      return camera;
    }
    this.checkCamera(camera);
    return camera;
  }

  private cameraFailed(err: unknown, override?: CameraErrorInfo): void {
    const code = trackerErrorCode(err);
    // A model that can't load because the browser can't run WebAssembly (off, or blocked) isn't a network problem.
    const info = override ?? (code === 'model-load-failed' && !webAssemblyUsable() ? faceTrackerUnsupportedInfo() : cameraErrorInfo(code));
    console.warn(`[app] camera unavailable (${code})`, err);
    this.webcamHold = { reason: 'failed', detail: info.title };
    const actions: ToastAction[] = [];
    if (info.retryable) actions.push({ label: 'Try again', primary: true, run: () => this.selectSource('webcam') });
    actions.push({ label: 'Use my mouse', primary: !info.retryable, run: () => this.selectSource('mouse') });
    actions.push({ label: 'Watch a demo', run: () => this.selectSource('simulated') });
    this.toasts.show({ id: 'camera', tone: 'error', title: info.title, message: info.message, actions, durationMs: 20_000 });
    this.bus.emit('buddy-say', { text: info.buddyLine, priority: 'high', mood: 'worried' });
  }

  /** The camera stopped on its own after starting (unplugged, permission revoked, taken by another app, the laptop slept). */
  private onCameraRuntimeError(err: unknown): void {
    if (this.sourceKind !== 'webcam') return;
    this.recoverCamera(err);
  }

  /** Frames stopped arriving while the camera runs and the tab is visible: it froze (often after the laptop slept). */
  private watchCamera(now: number): void {
    const camera = this.camera;
    if (this.sourceKind !== 'webcam' || (this.phase !== 'running' && this.phase !== 'calibrating') || !camera?.running) {
      this.slowCameraSince = null;
      return;
    }
    // Also in the middle of a calibration: a camera that froze there (the laptop woke up) left the
    // dots on "I lost sight of your eyes" until Esc. The restart opens the calibration again.
    if (this.phase === 'calibrating' && !this.cameraFrameSeen) return;
    if (now - this.lastCameraFrameAt >= CAMERA_STALL_MS) {
      this.recoverCamera(new Error('The camera stopped sending pictures.'));
      return;
    }
    if (this.calibration || this.phase !== 'running') {
      this.slowCameraSince = null;
      return;
    }
    // Frames still come, but too few to follow the lines (an overloaded or throttled machine).
    const fps = camera.fps;
    if (!(fps > 0 && fps < MIN_TRACKING_HZ)) {
      this.slowCameraSince = null;
      if (fps >= MIN_TRACKING_HZ) this.slowCameraRecovered = true;
      return;
    }
    this.slowCameraSince ??= now;
    if (now - this.slowCameraSince < SLOW_CAMERA_MS || !this.slowCameraRecovered || now - this.slowCameraShownAt < SLOW_CAMERA_REPEAT_MS) return;
    this.slowCameraShownAt = now;
    this.slowCameraRecovered = false;
    this.toasts.show({
      id: 'slow-camera',
      tone: 'warn',
      title: 'The camera is running slowly',
      message: `About ${Math.max(1, Math.round(fps))} pictures a second is too few to follow your reading, so pages won’t turn on their own until it speeds up. Closing other apps or tabs, or plugging in a laptop, usually helps.`,
      durationMs: 15_000,
    });
  }

  /**
   * The camera stopped mid-session. Restart it on our own, as "Try again" would: after the laptop
   * wakes that is usually all it needs, and if it can't start the failure says why (no camera,
   * access blocked, busy). Stopping again within a minute, or a third time in 10 minutes, is
   * reported instead.
   */
  private recoverCamera(err: unknown): void {
    const now = performance.now();
    // A calibration the reader was in the middle of (or had asked for) is cancelled with the camera:
    // the next start (on its own, or Try again) opens it again instead of reading on the old one.
    if (this.calibration) this.resumeCalibration = this.calibrationMode ?? 'standard';
    this.cameraRestarts = this.cameraRestarts.filter((at) => now - at < CAMERA_RESTART_WINDOW_MS);
    const last = this.cameraRestarts[this.cameraRestarts.length - 1] ?? Number.NEGATIVE_INFINITY;
    if (now - last < CAMERA_RESTART_MIN_GAP_MS || this.cameraRestarts.length >= CAMERA_RESTARTS_PER_WINDOW) {
      // It keeps stopping: restarting it again and again would only flicker; say so instead.
      this.cameraFailed(err, cameraStoppedInfo(this.cameraRestarts.length + 1));
      this.syncSource();
      return;
    }
    this.cameraRestarts.push(now);
    console.warn('[app] the camera stopped; restarting it', err);
    this.sourceKind = null; // syncSource() then brings the webcam up afresh
    this.syncSource();
  }

  /**
   * A calibration only fits the camera it was made with: compares the one now running with the one
   * stored with the calibration. Runs after every bring-up, whichever way it went, and offers the
   * recalibration again each time until they match. Meanwhile the reading layer re-learns its offset,
   * since the gaze from another camera sits somewhere else.
   */
  private checkCamera(camera: CameraFeatureSource): void {
    const id = camera.deviceId;
    if (!id || !this.model) return;
    const saved = readJSON<{ deviceId?: unknown; accepted?: unknown } | null>(CALIBRATION_CAMERA_KEY, null);
    const calibratedWith = saved && typeof saved.deviceId === 'string' ? saved.deviceId : null;
    // Cameras the reader chose to keep reading with on this calibration (see keepReadingOnOldCalibration).
    const accepted = saved && Array.isArray(saved.accepted) ? saved.accepted.filter((a): a is string => typeof a === 'string') : [];
    if (calibratedWith === null) {
      // A calibration from before cameras were recorded: take it to be this camera's.
      writeJSON(CALIBRATION_CAMERA_KEY, { deviceId: id });
      return;
    }
    if (calibratedWith === id || accepted.includes(id)) {
      this.toasts.dismiss('camera-switch');
      this.setCameraHold(null);
      return;
    }
    const now = performance.now();
    this.lineTracker.appearanceChangedAt(now);
    this.recordInput({ k: 'appearance', t: now, at: now });
    // Through another camera the calibration reads gaze in the wrong place: no automatic turns until
    // the reader says what to do (a wrong turn loses their place; a held one only waits for a key).
    this.setCameraHold(id);
    this.showCameraChoice();
  }

  /** The choice a camera switch asks for; it stays up until made, and P brings it back. */
  private showCameraChoice(): void {
    this.toasts.show({
      id: 'camera-switch',
      tone: 'warn',
      title: 'A different camera',
      message:
        'Gaze Reader is using another camera than the one you calibrated with, so it would read your gaze in the wrong place. Pages won’t turn on their own until you recalibrate, or choose to keep reading on the old calibration.',
      actions: [
        { label: 'Recalibrate', primary: true, run: () => this.recalibrate() },
        { label: 'Keep reading', run: () => this.keepReadingOnOldCalibration() },
      ],
      durationMs: 0,
    });
  }

  /** The reader chose to read on through this camera with the calibration made with another one. */
  private keepReadingOnOldCalibration(): void {
    const id = this.cameraHold;
    if (id === null) return;
    const saved = readJSON<{ deviceId?: unknown; accepted?: unknown } | null>(CALIBRATION_CAMERA_KEY, null);
    if (saved && typeof saved.deviceId === 'string') {
      const accepted = Array.isArray(saved.accepted) ? saved.accepted.filter((a): a is string => typeof a === 'string') : [];
      writeJSON(CALIBRATION_CAMERA_KEY, { deviceId: saved.deviceId, accepted: [...new Set([...accepted, id])] });
    }
    this.toasts.dismiss('camera-switch');
    this.setCameraHold(null);
    this.toasts.show({ id: 'camera-switch-kept', message: 'Pages turn on their own again, with the old calibration. Recalibrate (C) whenever you like.' });
  }

  private setCameraHold(id: string | null): void {
    if (this.cameraHold === id) return;
    this.cameraHold = id;
    this.refreshTracking(performance.now());
  }

  /** Automatic page turns wait for the reader's choice after a camera switch (the webcam only). */
  private cameraHeld(): boolean {
    return this.cameraHold !== null && this.sourceKind === 'webcam';
  }

  /** A new calibration (not a refresh of one) was just made with the running camera: it is now the reference. */
  private rememberCalibrationCamera(): void {
    const id = this.camera?.deviceId ?? null;
    if (id) writeJSON(CALIBRATION_CAMERA_KEY, { deviceId: id });
    else removeKey(CALIBRATION_CAMERA_KEY);
    this.toasts.dismiss('camera-switch');
    this.setCameraHold(null);
  }

  private introduceSource(kind: GazeSourceKind): void {
    if (this.introduced.has(kind)) return;
    this.introduced.add(kind);
    if (IS_ARTIFACT) this.mentionFullApp(FULL_APP_MENTION_DELAY_MS);
    if (kind === 'mouse') {
      this.bus.emit('buddy-say', { text: 'Point at the line you’re reading. I’ll turn the page at the bottom.', priority: 'high', mood: 'happy' });
    } else if (kind === 'simulated') {
      this.bus.emit('buddy-say', { text: 'Watch me read! When I reach the last line, the page turns itself.', priority: 'high', mood: 'excited' });
    }
  }

  /** Artifact build: the webcam was asked for (top bar, the C shortcut). Say why not, and where it works. */
  private webcamUnavailable(): void {
    if (!IS_ARTIFACT) return; // (lets the web build drop the body)
    this.toasts.show({
      id: 'webcam-unavailable',
      title: WEBCAM_UNAVAILABLE_TITLE,
      message: WEBCAM_UNAVAILABLE_TEXT,
      links: [{ label: FULL_APP_LABEL, href: FULL_APP_URL }],
      durationMs: 12_000,
    });
    this.mentionFullApp(0);
  }

  /** Artifact build: Dewey mentions the full version once per visit. */
  private mentionFullApp(delayMs: number): void {
    if (!IS_ARTIFACT || this.fullAppMentioned) return;
    this.fullAppMentioned = true;
    this.timers.set(
      'full-app',
      () => this.bus.emit('buddy-say', { text: DEWEY_FULL_APP_LINE, priority: 'normal', mood: 'happy' }),
      delayMs,
    );
  }

  private hidePreview(): void {
    this.store.update({ showCameraPreview: false });
    this.toasts.show({ id: 'preview', message: 'Camera preview hidden. You can bring it back in Settings.' });
  }

  /**
   * GazeDot shows only when the host allows it AND `showGazeDot` is on. The
   * demo must show it regardless (the dot *is* the demo), so while the demo
   * runs the dot sees a settings view with the flag set; nothing is persisted.
   */
  private createGazeDot(): GazeDot {
    return new GazeDot({
      bus: this.bus,
      getSettings: () => {
        const s = this.store.get();
        return this.gazeDotForced ? { ...s, showGazeDot: true } : s;
      },
    });
  }

  private updateOverlays(): void {
    const s = this.store.get();
    const reading = this.screen === 'reader';
    const demo = this.sourceKind === 'simulated';
    if (demo !== this.gazeDotForced) {
      // The dot reads its setting when mounted, so rebuild it (it's a single element).
      this.gazeDotForced = demo;
      this.gazeDot.destroy();
      this.gazeDot = this.createGazeDot();
      this.gazeDot.mount(this.root);
    }
    const camera = this.camera;
    const webcamLive = this.sourceKind === 'webcam' && camera !== null && camera.running && this.phase !== 'calibrating';
    // Lets layouts keep clear of Dewey (e.g. onboarding on a phone).
    const html = document.documentElement;
    html.dataset.buddyCorner = s.buddyCorner;
    html.dataset.buddy = s.buddyEnabled ? 'on' : 'off';
    this.preview.setCorner(previewCorner(s.buddyCorner));
    this.preview.attach(webcamLive ? camera : null);
    this.preview.setVisible(reading && webcamLive && s.showCameraPreview);
    this.gazeDot.setVisible(reading && (s.showGazeDot || demo));
    this.debug.setVisible(reading && s.showDebugOverlay);
  }

  // ─────────────────────────────── Calibration ───────────────────────────────

  private currentModel(): GazeModel | null {
    if (this.model === undefined) {
      this.model = loadCalibration({ featureLength: FEATURE_NAMES.length, featureNames: FEATURE_NAMES });
      // Made on an eye-picture network that is no longer here: it has nothing to go on.
      const net = this.model ? asRidgeGazeModel(this.model)?.eyeNet : null;
      if (net && this.storedEyeNet()?.shape.id !== net.id) this.model = null;
      this.savedCalibration = this.model !== null;
      this.applyEnvironment(this.model);
    }
    return this.model;
  }

  /**
   * Runs the calibration overlay on the running camera. Resolves with what happened to the
   * model: a new calibration ('standard'), a quick refresh or an applied accuracy-check
   * correction of the same calibration ('refresh'), or no change ('unchanged': a cancelled
   * refresh, or a check closed with "Done"). Null when there is no usable model afterwards.
   */
  private async calibrate(mode: CalibrationMode, gen: number): Promise<CalibrationOutcome | null> {
    const stale = (): boolean => gen !== this.sourceGen || this.destroyed;
    const camera = this.camera;
    if (!camera?.running || this.calibration) return null;
    // A network whose worker is still reading its file gets a moment: the calibration is made on its answers.
    const starting = this.eyeNetRunner;
    if (starting && !starting.running) {
      await Promise.race([starting.started, new Promise<void>((resolve) => setTimeout(resolve, EYE_NET_START_WAIT_MS))]);
      if (stale() || !camera.running || this.calibration) return null;
    }
    const base = this.currentModel();
    this.closePanels();
    this.setPhase('calibrating');
    const overlay = new CalibrationOverlay({
      features: camera,
      bus: this.bus,
      video: camera.video,
      mode: mode !== 'standard' && base ? mode : 'standard',
      baseModel: base,
      // Accuracy is reported as "≈ N lines" at the reader's actual text size.
      linePitchPx: () => this.layout?.linePitch ?? null,
      featureNames: FEATURE_NAMES,
      prior: !IS_ARTIFACT && this.store.get().realFaceModel ? REAL_FACE_PRIOR : null,
      // Read when the dots are done: on a busy start the network's thread can come up after this screen does.
      eyeNet: () => this.runningEyeNet(),
    });
    this.calibration = overlay;
    this.calibrationMode = mode;
    this.lastCalibrationPhase = null;
    this.syncModalState();
    overlay.mount(this.root);
    let result: { model: GazeModel; report: CalibrationReport } | null = null;
    let check: AccuracyCheckResult | null = null;
    this.calibrationFrames = null;
    try {
      result = await overlay.run();
      check = overlay.lastAccuracyCheck;
      this.calibrationFrames = overlay.lastFrames;
    } finally {
      if (this.calibration === overlay) {
        this.calibration = null;
        this.calibrationMode = null;
      }
      this.forceCalibration = false;
      // Un-inert the page before the overlay goes, so focus can return to the reader.
      this.syncModalState();
      overlay.destroy();
      if (this.session && (!document.activeElement || document.activeElement === document.body)) this.focusReader();
    }
    if (stale()) return null;
    const finished = this.lastCalibrationPhase === 'done';
    if (result) {
      const outcome: CalibrationOutcome = base && sameRidgeCore(result.model.toJSON(), base.toJSON()) ? 'refresh' : 'standard';
      this.adoptModel(result.model, result.report);
      // A refresh touches up the same calibration: its camera stays the reference.
      if (outcome === 'standard') this.rememberCalibrationCamera();
      if (mode === 'check' && outcome === 'refresh') this.reportAccuracyCheck(check);
      return outcome;
    }
    if (base) {
      if (mode === 'check' && finished) {
        // "Done": the model stays as it is; the reader has just seen how it does.
        this.guidance.noteFixed(performance.now());
        this.reportAccuracyCheck(check);
      }
      return 'unchanged';
    }
    this.webcamHold = { reason: 'uncalibrated' };
    this.bus.emit('buddy-say', { text: 'No rush! We can calibrate whenever you like, or try the mouse.', priority: 'high', mood: 'thinking' });
    this.showNotCalibrated();
    return null;
  }

  /** There is no usable calibration and none is running: say why, and offer the ways forward. */
  private showNotCalibrated(): void {
    const upgrade = this.upgradePending;
    this.toasts.show({
      id: 'camera',
      tone: 'warn',
      title: upgrade ? 'Please recalibrate once' : 'Not calibrated yet',
      message: upgrade
        ? 'Gaze Reader now copes better with changing light, so calibrations from the previous version can’t be used. It takes about a minute. You can also read with your mouse, or watch the demo.'
        : 'A one-minute calibration lets Dewey follow your eyes. You can also read with your mouse, or watch the demo.',
      actions: [
        { label: 'Calibrate', primary: true, run: () => this.recalibrate() },
        { label: 'Use my mouse', run: () => this.selectSource('mouse') },
        { label: 'Watch a demo', run: () => this.selectSource('simulated') },
      ],
      durationMs: 20_000,
    });
  }

  /** A calibration run produced a model: save it and make it the reference for light and eyelids. */
  private adoptModel(model: GazeModel, report: CalibrationReport): void {
    this.model = model;
    saveCalibration(model);
    this.savedCalibration = true;
    this.webcamHold = null;
    this.upgradePending = false;
    this.lastReport = report;
    this.applyEnvironment(model);
    const now = performance.now();
    this.recorder.model(model, report, now);
    // The tracking was just corrected: no touch-up offers for a while.
    this.guidance.noteFixed(now);
    this.pendingOffer = null;
    this.toasts.dismiss('touch-up');
  }

  /**
   * Brings the reading layer in line with a calibration run. A new calibration starts the line
   * tracker over; a refresh keeps the line the reader is on and re-learns the offset (the refresh
   * absorbed it into the model, so the drift learned so far is now wrong).
   */
  private afterCalibration(outcome: CalibrationOutcome, context: 'bring-up' | 'in-place'): void {
    if (outcome === 'standard') {
      this.resetPipeline('fresh');
      if (context === 'in-place' && this.layout) {
        this.lineTracker.setLayout(this.layout, 'initial');
        if (this.recorder.recording) this.recorder.layout(this.layout, 'initial', performance.now());
      }
      return;
    }
    if (context === 'in-place') this.resetPipeline('none');
    if (outcome === 'refresh') {
      this.driftOwner = this.currentDriftOwner();
      this.driftWatch.reset();
      this.bus.emit('appearance-changed', { t: performance.now(), reason: 'refresh', detail: 'calibration refreshed' });
    }
  }

  /** The lighting signature and eyelid baseline stored with the model become the references. */
  private applyEnvironment(model: GazeModel | null): void {
    const env = model?.environment ?? null;
    const lighting = parseLightingSignature(env?.lighting ?? null);
    this.lightingWatch.setReference(lighting);
    this.appearance.setBaseline(env?.appearance ?? null, lighting?.pitch ?? null);
    this.changeFilter.reset();
    this.sustainedFlags.reset();
    this.driftWatch.reset();
    // A new reference light: whatever was offered for the old one doesn't count.
    this.lightingEpisodeOffered = false;
  }

  private recalibrate(): void {
    if (IS_ARTIFACT) {
      this.webcamUnavailable();
      return;
    }
    this.forceCalibration = true;
    this.webcamHold = null;
    if (!this.session) {
      this.toasts.show({ id: 'calibrate-later', message: 'Open a book and calibration will start right away.' });
    }
    if (this.store.get().gazeSource !== 'webcam') {
      this.store.update({ gazeSource: 'webcam' }); // → settings-changed → syncSource → calibrates
    } else if (this.sourceKind === 'webcam' && this.phase === 'running' && this.source) {
      void this.recalibrateInPlace('standard');
    } else if (this.phase !== 'calibrating') {
      this.syncSource();
    }
  }

  /** The 5-dot touch-up (a quick refresh of the calibration in use). */
  private touchUp(): void {
    this.toasts.dismiss('touch-up');
    if (this.sourceKind === 'webcam' && this.phase === 'running' && this.currentModel()) void this.recalibrateInPlace('quick');
  }

  /** The 'check-accuracy' command: a few dots measured against the calibration in use. */
  private checkAccuracy(): void {
    if (IS_ARTIFACT) {
      this.webcamUnavailable();
      return;
    }
    if (!this.session) {
      this.toasts.show({ id: 'check', message: 'Open a book, then press A to check how well your eyes are followed.' });
      return;
    }
    if (this.store.get().gazeSource !== 'webcam') {
      this.toasts.show({
        id: 'check',
        message: 'The accuracy check is for eye tracking. Switch to your eyes first.',
        actions: [{ label: 'Use my eyes', primary: true, run: () => this.selectSource('webcam') }],
      });
      return;
    }
    if (this.phase === 'calibrating' || this.calibration) return;
    if (!this.currentModel()) {
      this.recalibrate();
      return;
    }
    if (this.sourceKind !== 'webcam' || this.phase !== 'running' || !this.source) {
      this.toasts.show({ id: 'check', message: 'The camera is still getting ready. Try again in a moment.' });
      return;
    }
    void this.recalibrateInPlace('check');
  }

  /**
   * Settings → Advanced → "Run the accuracy test": a full calibration, then rounds of dots in
   * several ways of sitting, scored for the calibration in use and its alternatives. The new
   * calibration is kept, like any other.
   */
  private async runAccuracyTest(): Promise<void> {
    if (IS_ARTIFACT) {
      this.webcamUnavailable();
      return;
    }
    if (!this.canRunAccuracyTest()) return;
    // Rarely run, so its screen and scoring aren't part of what every reader downloads. Loaded
    // before the calibration, so that a failed download doesn't waste one.
    let Overlay: typeof AccuracyTestOverlay;
    try {
      ({ AccuracyTestOverlay: Overlay } = await import('../ui/accuracyTestOverlay'));
    } catch (err) {
      console.error('[app] the accuracy test failed to load', err);
      this.toasts.show({ id: 'accuracy-test', message: 'The accuracy test failed to load. Check your connection and try again.' });
      return;
    }
    // Asked again: the reader may have closed the book or the camera during the download.
    if (this.destroyed || !this.canRunAccuracyTest()) return;
    await this.recalibrateInPlace('standard', (outcome) => this.accuracyRounds(Overlay, outcome));
  }

  /** Whether the accuracy test can start now; says why not, when there is something to say. */
  private canRunAccuracyTest(): boolean {
    if (this.phase === 'calibrating' || this.calibration || this.accuracyTest) return false;
    if (!this.session) {
      this.toasts.show({ id: 'accuracy-test', message: 'Open a book first: the accuracy test measures in lines of the text you read.' });
      return false;
    }
    if (this.store.get().gazeSource !== 'webcam') {
      this.toasts.show({
        id: 'accuracy-test',
        message: 'The accuracy test is for eye tracking. Switch to your eyes first.',
        actions: [{ label: 'Use my eyes', primary: true, run: () => this.selectSource('webcam') }],
      });
      return false;
    }
    if (this.sourceKind !== 'webcam' || this.phase !== 'running' || !this.source || !this.camera?.running) {
      this.toasts.show({ id: 'accuracy-test', message: 'Eye tracking isn’t running yet. Calibrate first, then run the accuracy test.' });
      return false;
    }
    return true;
  }

  /** The accuracy test after its calibration: the rounds of dots and the results. Gaze processing is still paused. */
  private async accuracyRounds(Overlay: typeof AccuracyTestOverlay, outcome: CalibrationOutcome): Promise<void> {
    const camera = this.camera;
    const frames = this.calibrationFrames;
    // Cancelled, or the reader kept the old calibration: there is nothing to test against.
    if (outcome !== 'standard' || !frames || frames.targets.length === 0 || !camera?.running) {
      this.toasts.show({ id: 'accuracy-test', message: 'The accuracy test needs a finished calibration, so it didn’t run.' });
      return;
    }
    const overlay = new Overlay({
      features: camera,
      calibration: frames,
      linePitchPx: this.layout?.linePitch ?? null,
      appVersion: APP_VERSION,
      // Always scored, whatever the setting: the test is how to find out which one does better.
      prior: REAL_FACE_PRIOR,
      eyeNet: this.runningEyeNet(),
      save: (recording) => downloadJson(recording, accuracyRecordingFileName(recording.recordedAt)),
    });
    this.accuracyTest = overlay;
    this.syncModalState();
    try {
      await overlay.run(this.root);
    } catch (err) {
      console.error('[app] accuracy test failed', err);
    } finally {
      this.accuracyTest = null;
      this.syncModalState();
      overlay.destroy();
      if (this.session && (!document.activeElement || document.activeElement === document.body)) this.focusReader();
    }
  }

  /** Recalibrates (or refreshes, or checks) without restarting the camera; gaze processing pauses meanwhile. */
  private async recalibrateInPlace(mode: CalibrationMode, then?: (outcome: CalibrationOutcome) => Promise<void>): Promise<void> {
    const gen = this.sourceGen;
    const source = this.source;
    // Only a live webcam session can be recalibrated in place: a stale 'Refresh now' toast
    // clicked after switching to the mouse or demo must not stop that source.
    if (!source || this.calibration || this.sourceKind !== 'webcam' || this.phase !== 'running' || !this.camera?.running) return;
    this.offSample?.();
    this.offSample = null;
    source.stop();
    let outcome: CalibrationOutcome | null = null;
    try {
      outcome = await this.calibrate(mode, gen);
      // Before gaze processing resumes, so nothing reads or turns pages under it.
      if (outcome && then && gen === this.sourceGen && !this.destroyed) await then(outcome);
    } catch (err) {
      console.error('[app] calibration failed', err);
    }
    if (gen !== this.sourceGen || this.destroyed) return;
    if (!outcome) {
      this.teardownSource();
      this.setIdlePhase();
      return;
    }
    this.offSample = source.onSample(this.onSample);
    await source.start();
    if (gen !== this.sourceGen || this.destroyed) return;
    this.afterCalibration(outcome, 'in-place');
    this.setPhase('running');
  }

  /** Tells the reader how the accuracy check went, in a line (the overlay showed the details). */
  private reportAccuracyCheck(check: AccuracyCheckResult | null): void {
    if (!check) return;
    const b = check.before;
    // The same measurement the overlay judged (offsetVerdict), so the toast agrees with its badge.
    const xFrac = b.offsetXFrac ?? (window.innerWidth > 0 ? b.offsetXPx / window.innerWidth : 0);
    const view = accuracyCheckView({
      meanErrorPx: b.meanErrorPx,
      offsetXPx: b.offsetXPx,
      offsetYPx: b.offsetYPx,
      offsetYLines: b.offsetYLines,
      ...(Number.isFinite(xFrac) ? { offsetXFrac: xFrac } : {}),
      ...(b.maxDotYLines !== undefined && Number.isFinite(b.maxDotYLines) ? { maxDotYLines: b.maxDotYLines } : {}),
      applied: check.applied,
    });
    const change = check.lightingChange;
    const light = change?.changed && change.text ? ` The light has changed since calibration: ${change.text}.` : '';
    // The reader chose "Done" on an offset worth correcting: the fix stays one click away.
    const actions: ToastAction[] = view.offerTouchUp
      ? [{ label: 'Refresh now', primary: true, run: () => this.touchUp() }]
      : view.offerRecalibrate
        ? [{ label: 'Recalibrate', primary: true, run: () => this.recalibrate() }]
        : [];
    this.toasts.show({
      id: 'check',
      tone: view.tone,
      title: view.title,
      message: `${view.message}${light}`,
      actions,
      durationMs: actions.length > 0 ? 15_000 : 9000,
    });
    this.deweySay(view.quip, 'normal', view.tone === 'success' ? 'happy' : 'thinking');
  }

  private forgetCalibration(): void {
    clearCalibration();
    removeKey(CALIBRATION_CAMERA_KEY);
    this.toasts.dismiss('camera-switch');
    this.setCameraHold(null);
    this.model = null;
    this.savedCalibration = false;
    this.applyEnvironment(null);
    if (this.sourceKind === 'webcam') {
      this.webcamHold = { reason: 'uncalibrated' };
      this.syncSource();
    }
  }

  /**
   * The saved calibration was made by an earlier tracker (1.0 read vertical gaze from the lids,
   * which light moves). Notes that (the "not calibrated" toast then says "Please recalibrate
   * once"), and says so the first time. True only on that first, explaining visit: the caller then
   * asks before calibrating (showNotCalibrated) instead of starting a minute of dots unannounced.
   */
  private explainUpgradeIfNeeded(): boolean {
    if (!savedCalibrationNeedsUpgrade()) return false;
    this.upgradePending = true;
    if (readJSON<unknown>(UPGRADE_EXPLAINED_KEY, null) !== null) return false;
    writeJSON(UPGRADE_EXPLAINED_KEY, { at: Date.now() });
    this.deweySay('trackerUpgraded', 'high', 'happy');
    return true;
  }

  private schedulePreload(): void {
    if (this.store.get().gazeSource !== 'webcam') return;
    // Warm the face model while the reader browses, so opening a book is quick.
    this.timers.set('preload', preloadTracker, PRELOAD_DELAY_MS);
  }

  /**
   * Whether the saved calibration still lines up with the window: 'size' when the viewport
   * changed size (or zoom), 'origin' when the viewport moved inside the window (fullscreen,
   * toolbar or bookmarks bar), which shifts every prediction with the window origin unchanged.
   */
  private calibrationFit(model: GazeModel): 'fits' | 'size' | 'origin' {
    // One zoom step changes the viewport by less than the size check tolerates; the pixel ratio tells.
    if (!calibrationFitsViewport(model.viewport, this.viewportSize()) || modelZoomChanged(model)) return 'size';
    if (!calibrationOriginFits(modelChromeTop(model), currentChromeTop(), this.layout?.linePitch)) return 'origin';
    return 'fits';
  }

  private maybeSuggestRefresh(): void {
    const model = this.model;
    if (!model || this.sourceKind !== 'webcam' || this.phase !== 'running') return;
    const fit = this.calibrationFit(model);
    if (fit === 'fits') return;
    this.toasts.show({
      id: 'refresh-calibration',
      title: fit === 'size' ? 'Window size changed' : 'Window layout changed',
      message:
        fit === 'size'
          ? 'A quick 5-dot refresh keeps page turns accurate.'
          : 'Fullscreen or a toolbar moved the page. A quick 5-dot refresh keeps page turns accurate.',
      actions: [{ label: 'Refresh now', primary: true, run: () => void this.recalibrateInPlace('quick') }],
    });
  }

  // ─────────────────────────── Lighting & guidance ───────────────────────────
  // Light changes how open the eyes are (a squint in bright light or glare, wide eyes in dim
  // light), and that moves webcam gaze by lines. Two watchers look for it on the camera frames:
  // LightingWatch compares the light with the calibration's, AppearanceMonitor watches the
  // eyelids. Either one reports an 'appearance-changed', which makes the line tracker re-learn
  // its vertical offset; a changed light (or a large offset held for a while) also earns a
  // rate-limited offer of the 5-dot touch-up, shown only when the reader pauses.

  private readonly onCameraFrame = (frame: FeatureFrame): void => {
    this.lastCameraFrameAt = performance.now();
    this.cameraFrameSeen = true;
    this.recorder.frame(frame);
    if (this.sourceKind !== 'webcam' || this.phase !== 'running' || this.calibration || !this.session || document.hidden) return;
    this.lightingWatch.onFrame(frame);
    const model = this.model ?? null;
    const f = frame.faceFound ? frame.features : null;
    let gazeYNorm: number | null = null;
    if (model && f && model.viewport.height > 0) {
      let p: { x: number; y: number } | null = null;
      try {
        p = model.predict(f);
      } catch {
        p = null;
      }
      // The model reads no lid features, so its y is a fair "where the eyes look" for the lid baseline.
      if (p && Number.isFinite(p.y)) gazeYNorm = p.y / model.viewport.height;
    }
    this.watchHeadGestures(frame.t, f);
    const change = this.appearance.update({ t: frame.t, features: f, quality: frame.quality, gazeYNorm });
    if (change) this.cameraChange(change.t, 'lids', `${change.direction} eyes (${change.channel}, z ${change.z.toFixed(1)})`, frame.t);
    if (this.debug.visible && frame.t - this.lastAppearanceDebugAt >= APPEARANCE_DEBUG_MS) {
      this.lastAppearanceDebugAt = frame.t;
      this.debug.showAppearance({
        state: this.appearance.state,
        residualZ: this.appearance.residualZ,
        squintZ: this.appearance.squintZ,
        levelVsCalibration: this.appearance.levelVsCalibration,
      });
    }
  };

  /**
   * Head gestures (Settings → Page turning): a quick head turn pages forward or back, eyebrows held
   * up pause or resume. Only while the reader is reading: not under a dialog, where a turn of the
   * head toward someone shouldn't do anything behind it.
   */
  private watchHeadGestures(t: number, features: FeatureFrame['features']): void {
    if (!this.store.get().headGestures || this.modalOpen()) {
      this.headGestures.reset();
      return;
    }
    const gesture = this.headGestures.update({ t, features });
    if (gesture) this.onHeadGesture(gesture);
  }

  private onHeadGesture(gesture: HeadGesture): void {
    let message: string;
    switch (gesture) {
      case 'turn-right':
        message = 'Head turn: next page';
        this.runCommand('page-forward');
        break;
      case 'turn-left':
        message = 'Head turn: previous page';
        this.runCommand('page-back');
        break;
      case 'brows-up': {
        this.runCommand('toggle-autoscroll');
        // Held after a camera switch: that brought the choice back, and nothing paused or resumed.
        if (this.cameraHeld()) return;
        message = this.store.get().autoScroll ? 'Eyebrows: page turning resumed' : 'Eyebrows: page turning paused';
        break;
      }
    }
    // Say what was understood: a gesture nobody meant to make shouldn't be a mystery.
    this.toasts.show({ id: 'head-gesture', message, durationMs: 1800 });
  }

  /** The camera stopped: forget this session's lighting window and eyelid history. */
  private stopConditionWatch(): void {
    this.headGestures.reset();
    this.lightingWatch.reset();
    this.appearance.reset();
    this.sustainedFlags.reset();
    this.pendingCoach = null;
    this.lightingEpisodeOffered = false; // the watch starts over
    if (this.pendingOffer?.reason === 'lighting') this.pendingOffer = null;
    if (this.lightingState) {
      this.lightingState = null;
      this.bus.emit('lighting-state', { flags: [], distance: null, changedSinceCalibration: false, dominant: null });
    }
    this.debug.showAppearance(null);
  }

  /** About once a second while the webcam runs: the 'lighting-state' event, changes, coaching. */
  private tickLighting(now: number): void {
    if (this.sourceKind !== 'webcam' || this.phase !== 'running' || this.calibration) return;
    const u = this.lightingWatch.tick(now);
    if (!u) return;
    this.lightingState = u.state;
    this.bus.emit('lighting-state', u.state);
    if (u.transition === 'changed' || u.transition === 'changed-again') {
      // 'changed-again': already changed, and now as much again (a lamp, then the overhead light
      // off). The bias moved again, so the reading layer re-learns it; still one offer per episode.
      const d = u.comparison ? ` D ${u.comparison.distance.toFixed(2)}` : '';
      const what = u.transition === 'changed' ? 'light changed since calibration' : 'light changed again';
      this.cameraChange(u.changedAt ?? now, 'lighting', `${what} (${u.state.dominant ?? 'unknown'}${d})`, now);
    } else if (u.transition === 'restored') {
      // Back to the calibration's light: the gaze bias goes back too.
      this.cameraChange(now - LIGHTING_HOLD_MS, 'lighting', 'light back to the calibration’s', now);
      if (this.pendingOffer?.reason === 'lighting') this.pendingOffer = null;
      this.lightingEpisodeOffered = false;
    }
    // A changed light stays a reason for the quick refresh until it has been offered once: the
    // gate may be closed right now (settling in, just calibrated, snoozed), so ask again each tick.
    // requestOffer does nothing while an offer is pending or the gate is closed.
    if (u.state.changedSinceCalibration && !this.lightingEpisodeOffered) this.requestOffer({ reason: 'lighting', since: now });
    const flag = coachFlag(this.sustainedFlags.update(now, u.state.flags));
    if (flag && !this.guidance.hasCoached && this.pendingCoach === null) this.pendingCoach = flag;
  }

  /**
   * A change the camera saw (eyelids, lighting). One physical change is often seen by both
   * watchers seconds apart; it is reported (and re-learned) once.
   */
  private cameraChange(onset: number, reason: 'lids' | 'lighting', detail: string, now: number): void {
    if (!this.changeFilter.accept(reason, onset, now)) return;
    this.bus.emit('appearance-changed', { t: onset, reason, detail });
  }

  /** Any 'appearance-changed' (camera, refresh): the line tracker keeps the line and re-learns the offset. */
  private onAppearanceChanged(c: AppEvents['appearance-changed']): void {
    if (!Number.isFinite(c.t)) return;
    this.lineTracker.appearanceChangedAt(c.t);
    this.recordInput({ k: 'appearance', t: performance.now(), at: c.t });
    this.driftWatch.reset();
  }

  private requestOffer(offer: TouchUpOffer): void {
    if (this.sourceKind !== 'webcam' || !this.session || this.pendingOffer) return;
    if (!this.guidance.mayOffer(offer.since)) return;
    this.pendingOffer = offer;
  }

  /**
   * Delivers pending guidance when the reader isn't reading a line: right after a page turn, or
   * during a pause of a few seconds. Called from the heartbeat and on every page turn.
   */
  private pollGuidance(now: number): void {
    if (!this.session || this.screen !== 'reader' || this.modalOpen() || this.calibration || document.hidden) return;
    const offer = this.pendingOffer;
    if (offer) {
      if (now - offer.since > OFFER_TTL_MS || this.sourceKind !== 'webcam' || this.phase !== 'running' || !this.guidance.mayOffer(now)) {
        this.pendingOffer = null;
      } else if (this.guidance.isPause(now)) {
        this.pendingOffer = null;
        this.showTouchUpOffer(offer, now);
        return; // one thing at a time
      }
    }
    const coach = this.pendingCoach;
    if (coach && this.guidance.isPause(now)) {
      this.pendingCoach = null;
      if (this.guidance.hasCoached || this.sourceKind !== 'webcam') return;
      this.guidance.noteCoached();
      const key: QuipKey = coach === 'backlit' ? 'lightBacklit' : coach === 'glare' ? 'lightGlare' : 'lightDark';
      // Through Dewey only when he will say a normal-priority line ('quiet' drops it): the
      // once-per-book budget above must buy something the reader sees.
      const s = this.store.get();
      if (s.buddyEnabled && chattinessAllows(s.buddyChattiness, 'normal')) this.deweySay(key, 'normal', 'thinking');
      else {
        const text = this.quips.pick(key);
        if (text) this.toasts.show({ id: 'light-coach', message: text });
      }
    }
  }

  private showTouchUpOffer(offer: TouchUpOffer, now: number): void {
    this.guidance.noteOffered(now);
    const lighting = offer.reason === 'lighting';
    // One offer per lighting episode; set when shown, so an offer dropped unshown can come back.
    if (lighting) this.lightingEpisodeOffered = true;
    const dir = (offer.direction ?? 0) > 0 ? 'low' : 'high';
    this.deweySay(lighting ? 'lightChanged' : 'driftOffer', 'normal', 'thinking');
    this.toasts.show({
      id: 'touch-up',
      title: lighting ? 'The light changed' : 'Tracking has drifted',
      message: lighting
        ? 'A quick 5-dot refresh keeps page turns accurate.'
        : `Your gaze has been reading about ${formatLines(offer.lines ?? 1.5)} too ${dir}. A quick 5-dot refresh keeps page turns accurate.`,
      actions: [
        { label: 'Refresh now', primary: true, run: () => this.touchUp() },
        { label: 'Not now', run: () => this.guidance.snooze(performance.now()) },
      ],
      durationMs: 15_000,
    });
  }

  /** Dewey says a line from his repertoire (QUIPS); returns it, or null when there was none. */
  private deweySay(key: QuipKey, priority: SpeechPriority, mood?: BuddyMood): string | null {
    const text = this.quips.pick(key);
    if (text) this.bus.emit('buddy-say', { text, priority, ...(mood ? { mood } : {}) });
    return text;
  }

  // ─────────────────────────────── Diagnostics ───────────────────────────────

  private startRecording(): void {
    if (IS_ARTIFACT || this.recorder.recording) return;
    const now = performance.now();
    const s = this.store.get();
    this.recorder.start({
      settings: s,
      environment: describeEnvironment({ track: videoTrackOf(this.camera?.video), lightingBackend: this.camera?.lightingBackend ?? null }),
      featureNames: FEATURE_NAMES,
      model: this.model ?? null,
      report: this.lastReport,
    });
    // The replay starts from what the pipeline is configured with now.
    this.recorder.input({ k: 'configure', t: now, sensitivity: s.sensitivity, glanceDownToTurn: s.glanceDownToTurn });
    if (this.layout) this.recorder.layout(this.layout, 'initial', now);
    this.topbar.setRecording(true);
    this.settingsPanel.refreshDiagnostics();
  }

  private stopRecording(download: boolean): void {
    if (!this.recorder.recording) {
      if (download) this.downloadRecording();
      return;
    }
    this.recorder.stop('user');
    this.topbar.setRecording(false);
    if (download) this.downloadRecording();
    this.settingsPanel.refreshDiagnostics();
  }

  private downloadRecording(): void {
    if (IS_ARTIFACT) return; // no downloads in the Artifact frame (and no recorder UI)
    const rec = this.recorder.toJSON();
    if (!rec) return;
    if (downloadRecording(rec)) this.toasts.show({ id: 'diagnostics', tone: 'success', message: 'Diagnostics saved as a JSON file (numbers only, no video).' });
    else this.toasts.show({ id: 'diagnostics', tone: 'error', message: 'The diagnostics file couldn’t be saved.' });
  }

  /** The 10-minute limit stopped the recording. */
  private onRecordingLimit(): void {
    this.topbar.setRecording(false);
    this.settingsPanel.refreshDiagnostics();
    this.toasts.show({
      id: 'diagnostics',
      title: 'Diagnostics recorded',
      message: 'Ten minutes of tracking numbers (no video) are ready to save.',
      actions: [{ label: 'Download', primary: true, run: () => this.downloadRecording() }],
      durationMs: 0,
    });
  }

  // ───────────────────────────── Tracking state ─────────────────────────────

  private setPhase(phase: SourcePhase, detail?: string): void {
    this.phase = phase;
    this.phaseDetail = detail;
    const now = performance.now();
    if (phase === 'running') {
      this.tracking.reset(now);
      this.lineConfidence.reset();
      this.lastCameraFrameAt = now;
    }
    // A first calibration starts while the tracker is still warming up (its first frame can take
    // seconds): the stall watch there waits until frames have been seen to stop.
    if (phase === 'calibrating') this.cameraFrameSeen = false;
    this.refreshTracking(now);
    this.updateOverlays();
  }

  private setIdlePhase(): void {
    const hold = this.store.get().gazeSource === 'webcam' ? this.webcamHold : null;
    if (hold?.reason === 'failed') this.setPhase('error', hold.detail);
    else if (hold?.reason === 'uncalibrated') this.setPhase('off', 'Not calibrated');
    else this.setPhase('off');
  }

  private refreshTracking(now: number): void {
    const status = this.tracking.evaluate(now, {
      phase: this.phase,
      kind: this.sourceKind,
      autoScroll: this.store.get().autoScroll,
      detail: this.phaseDetail,
      lineUnsure: this.lineConfidence.unsure,
      ...(this.cameraHeld() ? { holdReason: CAMERA_HOLD_REASON } : {}),
    });
    const cameraOn = this.camera?.running ?? false;
    const kind = this.sourceKind;
    const key = `${status.state}|${status.detail ?? ''}|${kind ?? ''}|${cameraOn}`;
    if (key !== this.pillKey) {
      this.pillKey = key;
      this.topbar.setStatus({ ...status, kind, cameraOn });
    }
    if (sameStatus(this.status, status)) return;
    this.status = status;
    this.bus.emit('tracking-state', status);
    if (status.state === 'poor' && !this.poorHintShown) this.timers.set('poor-hint', () => this.showPoorHint(), POOR_HINT_AFTER_MS);
    else if (status.state !== 'poor') this.timers.clear('poor-hint');
    // The state itself takes 10 s of reading to set in and stays at least 15 s: no wait for this one.
    if (status.state === 'unsure' && !this.unsureHintShown) this.showUnsureHint();
  }

  private showPoorHint(): void {
    if (this.status?.state !== 'poor' || this.poorHintShown) return;
    this.poorHintShown = true;
    this.toasts.show({
      id: 'poor',
      tone: 'warn',
      title: 'Tracking is a little shaky',
      message: 'More light on your face, and sitting about an arm’s length away, usually help.',
      actions: [{ label: 'Recalibrate', run: () => this.recalibrate() }],
    });
  }

  /** Once a session: why pages may stop turning by themselves while the tracker can't tell the lines apart. */
  private showUnsureHint(): void {
    if (this.status?.state !== 'unsure' || this.unsureHintShown) return;
    this.unsureHintShown = true;
    this.toasts.show({
      id: 'unsure',
      tone: 'warn',
      title: 'Not sure which line you’re on',
      message: 'Pages may not turn by themselves for now: press Space for the next one. More light on your face, or recalibrating, usually helps.',
      actions: [{ label: 'Recalibrate', run: () => this.recalibrate() }],
    });
  }

  // ─────────────────────────── Commands & settings ───────────────────────────

  private bindBus(): void {
    this.unsubs.push(
      this.bus.on('command', ({ name }) => this.runCommand(name)),
      this.bus.on('settings-changed', ({ settings, changed }) => this.onSettingsChanged(settings, changed)),
      this.bus.on('error', ({ code, message }) => this.showError(code, message)),
      // Emitted synchronously by ScrollController.turnPage, while `turning` is set.
      this.bus.on('page-turn', ({ to }) => {
        if (this.turning) this.turnTarget = to;
        // The eyes travel back up the page anyway: a moment guidance may use.
        const now = performance.now();
        this.guidance.notePageTurn(now);
        this.pollGuidance(now);
      }),
      this.bus.on('line-estimate', (e) => this.driftCorrection.noteEstimate(e)),
      this.bus.on('calibration', ({ phase }) => {
        this.lastCalibrationPhase = phase;
        // A new calibration starts the drift over; Dewey's eyes shouldn't keep correcting for the old one.
        if (phase === 'start') this.driftCorrection.reset();
      }),
      this.bus.on('appearance-changed', (c) => this.onAppearanceChanged(c)),
    );
    // Diagnostics: the events a recording keeps (no-ops unless recording).
    for (const type of RECORDED_EVENTS) {
      this.unsubs.push(
        this.bus.on(type, (data) => {
          if (this.recorder.recording) this.recorder.event(type, data, performance.now());
        }),
      );
    }
  }

  private runCommand(name: CommandName): void {
    if (this.destroyed) return;
    const s = this.store.get();
    switch (name) {
      case 'toggle-autoscroll':
        // Held after a camera switch: P brings the choice back rather than flipping a setting that
        // wouldn't turn pages anyway.
        if (this.cameraHeld()) this.showCameraChoice();
        else this.setAutoScroll(!s.autoScroll);
        break;
      case 'pause':
        this.setAutoScroll(false);
        break;
      case 'resume':
        this.setAutoScroll(true);
        break;
      case 'recalibrate':
        this.recalibrate();
        break;
      case 'open-settings':
        this.help.close();
        this.settingsPanel.open();
        this.syncModalState();
        break;
      case 'close-settings':
        this.settingsPanel.close();
        this.syncModalState();
        break;
      case 'page-forward':
        void this.pageForward();
        break;
      case 'page-back':
        void this.pageBack();
        break;
      case 'undo-turn':
        void this.undoTurn();
        break;
      case 'toggle-debug':
        this.store.update({ showDebugOverlay: !s.showDebugOverlay });
        break;
      case 'toggle-gaze-dot':
        this.store.update({ showGazeDot: !s.showGazeDot });
        break;
      case 'open-library':
        this.closeBook();
        break;
      case 'show-help':
        this.settingsPanel.close();
        this.help.toggle();
        this.syncModalState();
        break;
      case 'check-accuracy':
        this.checkAccuracy();
        break;
      case 'toggle-pdf-view':
        void this.togglePdfView();
        break;
    }
  }

  private setAutoScroll(on: boolean): void {
    if (this.store.get().autoScroll === on) return;
    this.store.update({ autoScroll: on });
    // Let the reader see the pill change.
    if (this.screen === 'reader') this.topbar.reveal();
  }

  private onSettingsChanged(s: AppSettings, changed: readonly (keyof AppSettings)[]): void {
    const any = (keys: readonly (keyof AppSettings)[]): boolean => keys.some((k) => changed.includes(k));
    if (this.recorder.recording) {
      const patch: Partial<AppSettings> = {};
      for (const k of changed) Object.assign(patch, { [k]: s[k] });
      this.recorder.settingsChanged(patch, performance.now());
    }
    if (any(['theme', 'fontFamily'])) this.applyTheme();
    if (any(TYPOGRAPHY_KEYS)) {
      // The text reflows: stored undo offsets would point at unrelated text.
      this.scroll?.clearHistory();
      this.reader.applySettings(s);
      this.scheduleMeasure('content', 60);
    }
    if (any(['sensitivity', 'glanceDownToTurn'])) {
      this.pageEnd.configure({ sensitivity: s.sensitivity, glanceDownToTurn: s.glanceDownToTurn });
      this.recordInput({ k: 'configure', t: performance.now(), sensitivity: s.sensitivity, glanceDownToTurn: s.glanceDownToTurn });
    }
    if (changed.includes('autoScroll')) {
      // Resuming shouldn't fire on a dwell that built up while paused.
      if (s.autoScroll) {
        this.pageEnd.reset();
        this.recordInput({ k: 'page-end-reset', t: performance.now() });
      }
      this.refreshTracking(performance.now());
    }
    if (changed.includes('gazeSource')) {
      // Choosing the webcam (from anywhere) is a fresh request: retry even after a failure.
      if (s.gazeSource === 'webcam') this.webcamHold = null;
      this.syncSource();
    }
    if (changed.includes('realFaceModel')) this.realFaceModelChanged(s.realFaceModel);
    if (any(OVERLAY_KEYS)) this.updateOverlays();
    // On a narrow window Dewey's corner makes room for him by moving the reading area: the lines
    // are then somewhere else on screen, and nothing else (no scroll, no resize) says so.
    if (any(['buddyCorner', 'buddyEnabled'])) this.scheduleMeasure('resize', 80);
    if (changed.includes('buddyEnabled') && !s.buddyEnabled && !this.settingsPanel.isOpen) this.deweyHidden();
  }

  // ─────────────────────────── the eye-picture network ───────────────────────────

  private storedEyeNet(): StoredEyeNet | null {
    if (IS_ARTIFACT) return null;
    if (this.eyeNetFile === undefined) this.eyeNetFile = loadStoredEyeNet();
    return this.eyeNetFile;
  }

  /** The id of the network that is answering frames right now, or null. */
  private runningEyeNet(): string | null {
    return this.eyeNetRunner?.running ? this.eyeNetRunner.id : null;
  }

  /** The id of the network the calibration in use was made on, or null. */
  private calibrationEyeNet(): string | null {
    const model = this.currentModel();
    return (model ? asRidgeGazeModel(model)?.eyeNet?.id : null) ?? null;
  }

  /** Starts the kept network's worker and puts it between the camera and everything that listens to it. */
  private startEyeNet(camera: CameraFeatureSource): void {
    if (IS_ARTIFACT) return;
    const file = this.storedEyeNet();
    this.stopEyeNet();
    if (!file) return;
    try {
      const runner: EyeNetRunner = new EyeNetRunner(file.weights, file.shape, undefined, (message) => this.eyeNetFailed(runner, message));
      this.eyeNetRunner = runner;
      camera.setEyeNet(runner);
    } catch (err) {
      // No background threads in this browser, or the page's policy forbids them.
      console.warn('[app] the eye-picture network could not be started', err);
      this.eyeNetUnusable('The eye-picture network could not be started in this browser.');
    }
  }

  private stopEyeNet(): void {
    this.camera?.setEyeNet(null);
    this.eyeNetRunner?.dispose();
    this.eyeNetRunner = null;
  }

  private eyeNetFailed(runner: EyeNetRunner, message: string): void {
    if (this.eyeNetRunner !== runner || this.destroyed) return;
    this.stopEyeNet();
    this.eyeNetUnusable(message);
  }

  /** The network cannot run: tracking goes on without it, and a calibration made on it has to be made again. */
  private eyeNetUnusable(message: string): void {
    const calibratedOnIt = this.calibrationEyeNet() !== null;
    this.toasts.show({
      id: 'eye-net',
      message: calibratedOnIt ? `${message} Your calibration was made with it, so please calibrate again.` : `${message} Eye tracking continues without it.`,
      durationMs: 12_000,
      ...(calibratedOnIt ? { actions: [{ label: 'Calibrate now', primary: true, run: () => this.recalibrate() }] } : {}),
    });
    if (calibratedOnIt) this.forgetCalibration();
  }

  private eyeNetStatus(): { id: string | null; inUse: boolean } {
    const id = this.storedEyeNet()?.shape.id ?? null;
    return { id, inUse: id !== null && this.calibrationEyeNet() === id };
  }

  /** Settings → Advanced: a network file was chosen. It is checked, kept, and started if the camera is on. */
  private loadEyeNetFile(text: string): { ok: boolean; message: string } {
    // Both before the new file takes the old one's place.
    const before = this.storedEyeNet();
    const calibratedOnIt = this.calibrationEyeNet() !== null;
    const result = storeEyeNet(text);
    if (!result.ok) return { ok: false, message: result.problem };
    this.eyeNetFile = result.net;
    this.toasts.dismiss('eye-net');
    if (this.camera?.running) this.startEyeNet(this.camera);
    if (calibratedOnIt && !(before && sameEyeNet(before, result.net))) {
      // The calibration in use reads another network's answers, and that one is gone now.
      this.forgetCalibration();
      return { ok: true, message: 'Loaded in place of the one your calibration was made with. Calibrate again to use it.' };
    }
    // The line above the buttons says the rest (which network, and whether the calibration uses it).
    return { ok: true, message: 'Loaded.' };
  }

  private removeEyeNetFile(): void {
    const calibratedOnIt = this.calibrationEyeNet() !== null;
    forgetStoredEyeNet();
    this.eyeNetFile = null;
    this.stopEyeNet();
    this.toasts.dismiss('eye-net');
    if (!calibratedOnIt) return;
    this.forgetCalibration();
    this.toasts.show({
      id: 'eye-net',
      message: 'Your calibration was made with that network, so it went with it. Calibrate again to go on with eye tracking.',
      durationMs: 12_000,
      actions: [{ label: 'Calibrate now', primary: true, run: () => this.recalibrate() }],
    });
  }

  /** The setting only picks what the next full calibration is built on: say so when the current one differs. */
  private realFaceModelChanged(wanted: boolean): void {
    if (this.store.get().gazeSource !== 'webcam') return;
    const model = this.currentModel();
    if (!model || (asRidgeGazeModel(model)?.prior != null) === wanted) {
      this.toasts.dismiss('real-face-model');
      return;
    }
    this.toasts.show({
      id: 'real-face-model',
      message: wanted
        ? 'The real-face model is used from your next full calibration.'
        : 'Your calibration still uses the real-face model, until your next full calibration.',
      actions: [{ label: 'Calibrate now', primary: true, run: () => this.recalibrate() }],
    });
  }

  /** Dewey hid himself from his own menu: say how to get him back, and keep keyboard paging working. */
  private deweyHidden(): void {
    this.toasts.show({
      id: 'dewey',
      message: 'Dewey is taking a break. You can bring him back in Settings.',
      actions: [{ label: 'Undo', primary: true, run: () => this.store.update({ buddyEnabled: true }) }],
    });
    // His menu had focus, and it's going away (the browser only drops focus to <body> on the next frame).
    const active = document.activeElement;
    const stranded = !active || active === document.body || active.closest(`.${BUDDY_CLASS}`) !== null;
    if (this.session && this.screen === 'reader' && stranded) this.focusReader();
  }

  private showError(code: string, message: string): void {
    const key = `${code}:${message}`;
    const now = Date.now();
    if (key === this.lastError.key && now - this.lastError.at < 10_000) return;
    this.lastError = { key, at: now };
    this.toasts.show({
      id: `error:${code}`,
      tone: 'error',
      title: 'Something went wrong',
      message: message || 'An unexpected error occurred. Your books and progress are safe.',
    });
  }

  // ─────────────────────────────── DOM events ───────────────────────────────

  private bindDom(): void {
    const signal = this.ac.signal;
    window.addEventListener('keydown', this.onKeyDown, { signal });
    window.addEventListener('resize', this.onWindowResize, { signal, passive: true });
    document.addEventListener('visibilitychange', this.onVisibility, { signal });
    window.addEventListener('pagehide', () => this.savePositionNow(), { signal });
    for (const type of ['pointerdown', 'pointermove', 'wheel', 'touchstart'] as const) {
      window.addEventListener(type, this.noteInput, { signal, passive: true });
    }
    window.addEventListener('dragenter', this.onDragEnter, { signal });
    window.addEventListener('dragover', this.onDragOver, { signal });
    window.addEventListener('dragleave', this.onDragLeave, { signal });
    window.addEventListener('drop', this.onDrop, { signal });
    this.darkQuery?.addEventListener(
      'change',
      () => {
        if (this.store.get().theme === 'auto') this.applyTheme();
      },
      { signal },
    );
    this.unsubs.push(this.reader.onScroll(this.onReaderScroll));
  }

  private readonly noteInput = (): void => {
    this.lastInputAt = performance.now();
  };

  private readonly onKeyDown = (e: KeyboardEvent): void => {
    this.noteInput();
    if (e.defaultPrevented || this.destroyed) return;
    const action = shortcutFor(e);
    if (!action) return;
    const origin = e.composedPath()[0];
    if (shouldIgnoreShortcut(e, origin instanceof Element ? origin : null)) return;
    if (action === 'escape') {
      if (this.closePanels()) e.preventDefault();
      return;
    }
    // Calibration and dialogs own the keyboard while they are open.
    if (this.calibration || this.modalOpen()) return;
    const def = SHORTCUTS.find((d) => d.action === action);
    if (def?.readerOnly && !this.session) return;
    e.preventDefault();
    if (this.turning && (action === 'page-forward' || action === 'page-back')) {
      // ScrollController cancels its animation on any navigation key, which would leave
      // the page stranded halfway. This listener was registered first (constructor vs.
      // per book), so it can keep the key to itself: forward lands the turn at once,
      // back lets it finish.
      e.stopImmediatePropagation();
    }
    this.bus.emit('command', { name: action });
  };

  private readonly onWindowResize = (): void => {
    this.scheduleMeasure('resize');
    this.timers.set('resize-hint', () => this.maybeSuggestRefresh(), 800);
  };

  private readonly onVisibility = (): void => {
    if (document.hidden) {
      this.savePositionNow();
      // Don't keep the camera on for a tab nobody is looking at.
      this.timers.set(
        'hidden-stop',
        () => {
          this.hiddenLong = true;
          this.syncSource();
        },
        HIDDEN_STOP_MS,
      );
      return;
    }
    this.timers.clear('hidden-stop');
    this.dragDepth = 0;
    // Frames were throttled while hidden: the stall watch starts afresh.
    this.lastCameraFrameAt = performance.now();
    if (this.hiddenLong) {
      this.hiddenLong = false;
      this.syncSource();
    } else if (this.phase === 'running') {
      // Frames were throttled while hidden: start the no-face clock afresh.
      const now = performance.now();
      this.tracking.reset(now);
      this.refreshTracking(now);
    }
  };

  private readonly onDragEnter = (e: DragEvent): void => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    this.dragDepth++;
    this.library.setDragActive(true);
  };

  private readonly onDragOver = (e: DragEvent): void => {
    if (!hasFiles(e)) return;
    // Without this the browser would navigate away to the dropped file.
    e.preventDefault();
    if (e.dataTransfer) e.dataTransfer.dropEffect = this.calibration ? 'none' : 'copy';
  };

  private readonly onDragLeave = (e: DragEvent): void => {
    if (!hasFiles(e)) return;
    this.dragDepth = Math.max(0, this.dragDepth - 1);
    if (this.dragDepth === 0) this.library.setDragActive(false);
  };

  private readonly onDrop = (e: DragEvent): void => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    this.dragDepth = 0;
    this.library.setDragActive(false);
    const file = e.dataTransfer?.files[0];
    if (!file || this.calibration || this.onboarding.isOpen) return;
    this.closePanels();
    void this.openFromFile(file);
  };
}
