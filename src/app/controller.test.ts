// @vitest-environment jsdom
/**
 * Controller integration tests: the real shell and modules, with only what
 * jsdom can't do stubbed (layout measurement, the network, canvas, the camera).
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { AppEvents, AppSettings, Book, EventBus, FeatureFrame, GazeModel, LightingSignature, LineLayout, PageEndDecision, TextLine } from '../types';
import { REAL_FACE_PRIOR } from '../gaze/gazePrior';
import { CalibrationOverlay, type AccuracyCheckResult, type CalibrationFrames, type CalibrationResult } from '../ui/calibrationOverlay';
import { AppearanceMonitor } from '../gaze/appearance';
import { GAZE_MODEL_KIND, GAZE_MODEL_VERSION, deserializeGazeModel, trainGazeModel } from '../gaze/calibrationModel';
import { weights as eyeNetWeights } from '../gaze/eyeNet.fixture';
import { TrackerError } from '../gaze/camera';
import { CameraFeatureSource } from '../gaze/faceTracker';
import { LightingWatch, type LightingWatchUpdate } from '../gaze/lighting';
import { LineTracker } from '../reading/lineTracker';
import { LineConfidenceWatch } from '../reading/lineConfidence';
import { parseRecording } from './diagnostics';
import { GuidanceGate, SustainedFlags } from './logic';
import { FEATURE_NAMES } from '../gaze/features';
import { MouseGazeSource } from '../gaze/mouseGazeSource';
import { loadBookFromText } from '../reader/bookLoader';
import { deleteBook, getBook, listBooks, saveBook, saveProgress } from '../reader/library';
import type { PdfSource } from '../reader/pdf';
import { deletePdfSource, hasPdfSource, savePdfSource } from '../reader/pdfStore';
import { ReaderView } from '../reader/readerView';
import { ScrollController } from '../reader/scrollController';
import { Toaster } from '../ui/toast';
import { PageEndDetector } from '../reading/pageEndDetector';
import { AppController } from './controller';

// A saved calibration when a test wants one (the real loader reads localStorage).
const saved = vi.hoisted(() => ({ model: null as GazeModel | null }));
vi.mock('../gaze/calibrationModel', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../gaze/calibrationModel')>()),
  loadCalibration: () => saved.model,
}));
// Never fetch MediaPipe from a test.
vi.mock('../gaze/faceTracker', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../gaze/faceTracker')>()),
  preloadFaceLandmarker: () => Promise.resolve(false),
}));
// The real calibration overlay, except that a test can see which mode it was opened in and
// script its outcome (the dots themselves are the overlay's own tests).
const overlays = vi.hoisted(() => ({
  modes: [] as (string | undefined)[],
  /** The shared gaze model each overlay was told to build full calibrations on. */
  priors: [] as ({ id: string } | null | undefined)[],
  /** The eye-picture network each overlay was told to build full calibrations on. */
  eyeNets: [] as (string | null | undefined)[],
  run: null as ((bus: EventBus) => Promise<CalibrationResult | null>) | null,
  check: null as AccuracyCheckResult | null,
  /** The frames a scripted full calibration is said to have collected. */
  frames: null as CalibrationFrames | null,
}));
vi.mock('../ui/calibrationOverlay', async (importOriginal) => {
  const m = await importOriginal<typeof import('../ui/calibrationOverlay')>();
  class ScriptedOverlay extends m.CalibrationOverlay {
    private readonly testBus: EventBus;
    constructor(opts: ConstructorParameters<typeof m.CalibrationOverlay>[0]) {
      super(opts);
      overlays.modes.push(opts.mode);
      overlays.priors.push(opts.prior);
      overlays.eyeNets.push(typeof opts.eyeNet === 'function' ? opts.eyeNet() : opts.eyeNet);
      this.testBus = opts.bus;
    }
    override run(): Promise<CalibrationResult | null> {
      return overlays.run ? overlays.run(this.testBus) : super.run();
    }
    override get lastAccuracyCheck(): AccuracyCheckResult | null {
      return overlays.check ?? super.lastAccuracyCheck;
    }
    override get lastFrames(): CalibrationFrames | null {
      return overlays.frames ?? super.lastFrames;
    }
  }
  return { ...m, CalibrationOverlay: ScriptedOverlay };
});

// The pages view draws a PDF with pdf.js; a test only needs to see that the file was opened and closed.
const pdfDocs = vi.hoisted(() => ({
  opened: 0,
  destroyed: 0,
  /** Opening a document waits for this, when a test wants it slow. */
  ready: null as Promise<void> | null,
  /** What a picked PDF file parses to; its original is taken once, as from the real parser. */
  parsed: null as { book: Book; source: PdfSource } | null,
  taken: true,
}));
vi.mock('../reader/pdf', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../reader/pdf')>()),
  parsePdf: () => {
    pdfDocs.taken = false;
    return Promise.resolve(pdfDocs.parsed!.book);
  },
  takePdfSource: () => {
    const source = pdfDocs.taken ? null : pdfDocs.parsed!.source;
    pdfDocs.taken = true;
    return source;
  },
  openPdfDocument: async () => {
    pdfDocs.opened++;
    await pdfDocs.ready;
    return {
      pageCount: 2,
      render: () => Promise.resolve(true),
      cancel: () => undefined,
      destroy: () => {
        pdfDocs.destroyed++;
      },
    };
  },
}));
// jsdom has no IndexedDB, so an original is kept for the session only (as when the browser's storage
// is full), unless a test says it was stored on the device, that it can't be deleted from there, or that
// the database doesn't open (then it can't be read either).
const pdfStorage = vi.hoisted(() => ({ onDevice: false, stuck: false, closed: false, ready: null as Promise<void> | null }));
vi.mock('../reader/pdfStore', async (importOriginal) => {
  const m = await importOriginal<typeof import('../reader/pdfStore')>();
  return {
    ...m,
    savePdfSource: async (id: string, source: PdfSource): Promise<boolean> => {
      await pdfStorage.ready;
      return (await m.savePdfSource(id, source)) || pdfStorage.onDevice;
    },
    getPdfSource: (id: string): Promise<PdfSource | null> => (pdfStorage.closed ? Promise.resolve(null) : m.getPdfSource(id)),
    deletePdfSource: (id: string): Promise<boolean> => (pdfStorage.stuck || pdfStorage.closed ? Promise.resolve(false) : m.deletePdfSource(id)),
  };
});

const PITCH = 40;

/** Twelve lines from the top of the reader; the last one is cut off unless `endsOnScreen`. */
function layout(endsOnScreen: boolean): LineLayout {
  const lines: TextLine[] = Array.from({ length: 12 }, (_, i) => {
    const top = 80 + i * PITCH;
    return {
      index: i,
      top,
      bottom: top + 30,
      left: 100,
      right: 700,
      centerY: top + 15,
      docTop: top - 52,
      charCount: 60,
      fullyVisible: i < 11 || endsOnScreen,
    };
  });
  return {
    lines,
    viewport: { left: 0, top: 52, right: 1024, bottom: endsOnScreen ? 768 : 540 },
    column: { left: 100, top: 80, right: 700, bottom: 80 + 11 * PITCH + 30 },
    linePitch: PITCH,
    scrollTop: 0,
    scrollHeight: 4000,
    clientHeight: 716,
    measuredAt: performance.now(),
  };
}

const PAGE_END: PageEndDecision = { trigger: true, reason: 'line-tracker', confidence: 0.9, targetLineIndex: 10, detail: 'test' };
const IDLE: PageEndDecision = { trigger: false, reason: 'none', confidence: 0, targetLineIndex: -1, detail: '' };

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

async function until(cond: () => boolean, what: string, timeoutMs = 2000): Promise<void> {
  const start = Date.now();
  while (!cond()) {
    if (Date.now() - start > timeoutMs) throw new Error(`timed out waiting for ${what}`);
    await sleep(10);
  }
}

function record<K extends keyof AppEvents>(app: AppController, type: K): AppEvents[K][] {
  const seen: AppEvents[K][] = [];
  app.bus.on(type, (p) => seen.push(p));
  return seen;
}

async function openPastedText(text = 'The eyes jump along the line. '.repeat(120)): Promise<void> {
  const toggle = document.querySelector<HTMLButtonElement>('.gr-lib-paste-toggle')!;
  if (toggle.getAttribute('aria-expanded') !== 'true') toggle.click();
  const form = document.querySelector<HTMLFormElement>('.gr-inline-form:not([hidden])')!;
  form.querySelector('textarea')!.value = text;
  form.requestSubmit();
  await until(() => document.documentElement.dataset.screen === 'reader', 'the reader to open');
}

/** Drops a file on the window, as the reader does over an open book. */
function dropFile(file: File): void {
  const drop = new Event('drop', { bubbles: true, cancelable: true });
  Object.defineProperty(drop, 'dataTransfer', { value: { types: ['Files'], files: [file] } });
  window.dispatchEvent(drop);
}

/** A promise a test resolves when it wants the waiting to end. */
function gate(): { wait: Promise<void>; open: () => void } {
  let open = (): void => undefined;
  const wait = new Promise<void>((resolve) => {
    open = resolve;
  });
  return { wait, open };
}

/**
 * A stand-in camera. Several listeners, like the real one: the gaze source, and the
 * controller's lighting/eyelid watch and diagnostics.
 */
function stubCamera() {
  let running = false;
  const listeners = new Set<(f: FeatureFrame) => void>();
  const errorListeners = new Set<(err: TrackerError) => void>();
  const startErrors: unknown[] = [];
  const state = { deviceId: null as string | null, fps: 0 };
  const start = vi.spyOn(CameraFeatureSource.prototype, 'start').mockImplementation(async () => {
    const err = startErrors.shift();
    if (err) throw err;
    running = true;
  });
  vi.spyOn(CameraFeatureSource.prototype, 'stop').mockImplementation(() => {
    running = false;
  });
  vi.spyOn(CameraFeatureSource.prototype, 'running', 'get').mockImplementation(() => running);
  vi.spyOn(CameraFeatureSource.prototype, 'video', 'get').mockReturnValue(null);
  vi.spyOn(CameraFeatureSource.prototype, 'lastLandmarks', 'get').mockReturnValue(null);
  vi.spyOn(CameraFeatureSource.prototype, 'onError').mockImplementation((cb) => {
    errorListeners.add(cb);
    return () => {
      errorListeners.delete(cb);
    };
  });
  vi.spyOn(CameraFeatureSource.prototype, 'deviceId', 'get').mockImplementation(() => state.deviceId);
  vi.spyOn(CameraFeatureSource.prototype, 'fps', 'get').mockImplementation(() => state.fps);
  vi.spyOn(CameraFeatureSource.prototype, 'onFrame').mockImplementation((cb) => {
    listeners.add(cb);
    return () => {
      listeners.delete(cb);
    };
  });
  return {
    emit: (f: FeatureFrame) => {
      for (const cb of [...listeners]) cb(f);
    },
    subscribers: () => listeners.size,
    /** Whether the camera (light) is on. */
    running: () => running,
    /** How many times the camera was started. */
    starts: () => start.mock.calls.length,
    /** The next start() calls reject with these, in order. */
    failStarts: (...errs: unknown[]) => {
      startErrors.push(...errs);
    },
    /** The camera stops on its own (its track ended: unplugged, permission revoked, the laptop slept). */
    end: (err: TrackerError) => {
      running = false;
      for (const cb of [...errorListeners]) cb(err);
    },
    /** What the camera reports: its device id, and frames a second. */
    state,
  };
}

const toastText = () => [...document.querySelectorAll('.gr-toast:not([data-leaving])')].map((t) => t.textContent).join(' | ');

function moveMouse(x: number, y: number): void {
  window.dispatchEvent(new MouseEvent('pointermove', { clientX: x, clientY: y, bubbles: true }));
}

describe('AppController', () => {
  let root: HTMLElement;
  let app: AppController;

  beforeEach(async () => {
    localStorage.clear();
    localStorage.setItem('gazeReader.onboarding.v1', JSON.stringify({ done: true }));
    localStorage.setItem('gazeReader.settings.v1', JSON.stringify({ gazeSource: 'mouse', buddyEnabled: false }));
    vi.stubGlobal('fetch', () => Promise.reject(new TypeError('offline')));
    vi.spyOn(console, 'warn').mockImplementation(() => undefined);
    vi.spyOn(console, 'error').mockImplementation(() => undefined);
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null);
    root = document.createElement('div');
    document.body.appendChild(root);
    app = new AppController(root);
    await app.start();
  });

  afterEach(() => {
    app.destroy();
    root.remove();
    Reflect.deleteProperty(document, 'hidden');
    saved.model = null;
    overlays.modes = [];
    overlays.priors = [];
    overlays.eyeNets = [];
    overlays.run = null;
    overlays.check = null;
    overlays.frames = null;
    pdfDocs.ready = null;
    pdfDocs.parsed = null;
    pdfDocs.taken = true;
    pdfStorage.onDevice = false;
    pdfStorage.stuck = false;
    pdfStorage.closed = false;
    pdfStorage.ready = null;
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('stops the running gaze source when opening a book fails (regression: camera left on behind the library)', async () => {
    await openPastedText();
    const gaze = record(app, 'gaze');
    moveMouse(400, 300);
    await until(() => gaze.length > 0, 'mouse gaze samples');

    const stop = vi.spyOn(MouseGazeSource.prototype, 'stop');
    vi.spyOn(ReaderView.prototype, 'open').mockImplementationOnce(() => {
      throw new Error('render failed');
    });
    const drop = new Event('drop', { bubbles: true, cancelable: true });
    Object.defineProperty(drop, 'dataTransfer', {
      value: { types: ['Files'], files: [new File(['A second book. '.repeat(50)], 'second.txt', { type: 'text/plain' })] },
    });
    window.dispatchEvent(drop);

    await until(() => document.documentElement.dataset.screen === 'library', 'the library to come back');
    expect(stop).toHaveBeenCalled();
    expect(document.title).toBe('Gaze Reader');
    expect(toastText()).toMatch(/Couldn’t open that book/);
    const before = gaze.length;
    moveMouse(420, 320);
    await sleep(120);
    expect(gaze.length).toBe(before);
  });

  it('re-importing a book that this version renders differently reopens its entry and position (regression: a duplicate)', async () => {
    const text = 'A story about lamps, glasses and books. '.repeat(120);
    // What an earlier version saved for the same text: the same source, a different rendering (and id).
    const earlier = loadBookFromText(text, { source: 'paste' });
    await saveBook({ ...earlier, id: 'earlier-render', chapters: [{ title: null, html: '<p>An earlier rendering of the story.</p>' }] });
    await saveProgress({ bookId: 'earlier-render', fraction: 0.4, updatedAt: Date.now() });
    const entries = (await listBooks()).length;
    const opened = record(app, 'book-opened');
    await openPastedText(text);
    expect(opened.at(-1)).toMatchObject({ id: 'earlier-render', resumed: true });
    expect((await listBooks()).length).toBe(entries);
  });

  it('a PDF opens as text, V switches to its own pages and back, and the choice is remembered for that book', async () => {
    const book: Book = { ...loadBookFromText('A paper about lamps and reading glasses. '.repeat(150), { source: 'paste' }), id: 'paper-1', title: 'A Paper', format: 'pdf', source: 'file' };
    await saveBook(book);
    await savePdfSource('paper-1', {
      bytes: new Uint8Array([37, 80, 68, 70]).buffer,
      pages: [
        { width: 600, height: 800, columns: false, lines: [{ x0: 72, x1: 500, y: 100, size: 10, text: 'The first line of the paper' }] },
        { width: 600, height: 800, columns: true, lines: [] },
      ],
    });
    pdfDocs.opened = 0;
    pdfDocs.destroyed = 0;
    const reader = (): HTMLElement => document.querySelector<HTMLElement>('.gr-reader')!;
    const pdfButton = (): HTMLButtonElement => document.querySelector<HTMLButtonElement>('.gr-topbar__pdf')!;
    const press = (key: string): void => {
      reader().dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
    };
    const open = async (): Promise<void> => {
      await (app as unknown as { openSaved(id: string): Promise<boolean> }).openSaved('paper-1');
      await until(() => document.documentElement.dataset.screen === 'reader', 'the reader to open');
    };

    await open();
    // As text first (what the eye tracker follows best), with the pages one key away.
    expect(reader().dataset.view).toBeUndefined();
    expect(pdfButton().hidden).toBe(false);
    expect(pdfButton().getAttribute('aria-label')).toBe('Show this PDF’s original pages');
    expect(toastText()).toContain('original pages');
    expect(pdfDocs.opened).toBe(0);

    const opened = record(app, 'book-opened');
    press('v');
    await until(() => reader().dataset.view === 'pages', 'the pages view');
    expect(pdfDocs.opened).toBe(1);
    expect(document.querySelectorAll('.gr-pdf-page')).toHaveLength(2);
    expect(document.querySelector('.gr-pdf-line')!.textContent).toBe('The first line of the paper');
    expect(pdfButton().getAttribute('aria-label')).toBe('Show this PDF as plain text');
    expect(opened.at(-1)).toMatchObject({ id: 'paper-1' });
    expect(toastText()).not.toContain('one key away');

    // Back in the library and opened again: its pages, as the reader left it.
    press('l');
    await until(() => document.documentElement.dataset.screen === 'library', 'the library');
    expect(pdfDocs.destroyed).toBe(1); // the file is closed with the book
    await open();
    expect(reader().dataset.view).toBe('pages');
    expect(pdfDocs.opened).toBe(2);

    pdfButton().click();
    await until(() => reader().dataset.view === undefined, 'the text view');
    expect(pdfDocs.destroyed).toBe(2);
    expect(document.querySelector('.gr-pdf-page')).toBeNull();
    expect(document.querySelectorAll('.gr-chapter').length).toBeGreaterThan(0);
  });

  it('books that aren’t PDFs have no pages to switch to, and a PDF whose file wasn’t kept says so', async () => {
    await openPastedText();
    const pdfButton = document.querySelector<HTMLButtonElement>('.gr-topbar__pdf')!;
    expect(pdfButton.hidden).toBe(true);
    document.querySelector<HTMLElement>('.gr-reader')!.dispatchEvent(new KeyboardEvent('keydown', { key: 'v', bubbles: true, cancelable: true }));
    await until(() => toastText().includes('Only PDFs'), 'the explanation');

    const book: Book = { ...loadBookFromText('An older paper, saved before its pages were kept. '.repeat(120), { source: 'paste' }), id: 'paper-old', format: 'pdf', source: 'file' };
    await saveBook(book);
    await (app as unknown as { openSaved(id: string): Promise<boolean> }).openSaved('paper-old');
    await until(() => document.title.includes('Pasted text') || document.querySelector('.gr-topbar__book')!.textContent !== '', 'the book to open');
    expect(pdfButton.hidden).toBe(true);
    document.querySelector<HTMLElement>('.gr-reader')!.dispatchEvent(new KeyboardEvent('keydown', { key: 'v', bubbles: true, cancelable: true }));
    await until(() => toastText().includes('aren’t kept on this device'), 'the explanation');
    expect(document.querySelector<HTMLElement>('.gr-reader')!.dataset.view).toBeUndefined();
  });

  describe('a PDF is open and another file is opened', () => {
    const PDF_ID = 'paper-open';
    const source = (): PdfSource => ({
      bytes: new Uint8Array([37, 80, 68, 70]).buffer,
      pages: [{ width: 600, height: 800, columns: false, lines: [{ x0: 72, x1: 500, y: 100, size: 10, text: 'The first line of the paper' }] }],
    });
    const paper = (): Book => ({ ...loadBookFromText('A paper about lamps and reading glasses. '.repeat(150), { source: 'paste' }), id: PDF_ID, title: 'A Paper', format: 'pdf', source: 'file' });
    const view = (): string | undefined => document.querySelector<HTMLElement>('.gr-reader')!.dataset.view;
    const pdfButton = (): HTMLButtonElement => document.querySelector<HTMLButtonElement>('.gr-topbar__pdf')!;
    const libraryBusy = (): boolean => !document.querySelector<HTMLElement>('.gr-drop__busy')!.hidden;
    const pressV = (): void => {
      document.querySelector<HTMLElement>('.gr-reader')!.dispatchEvent(new KeyboardEvent('keydown', { key: 'v', bubbles: true, cancelable: true }));
    };

    async function readPaper(opts: { keepOriginal: boolean }): Promise<AppEvents['book-opened'][]> {
      await saveBook(paper());
      if (opts.keepOriginal) await savePdfSource(PDF_ID, source());
      const opened = record(app, 'book-opened');
      await (app as unknown as { openSaved(id: string): Promise<boolean> }).openSaved(PDF_ID);
      expect(opened.map((o) => o.title)).toEqual(['A Paper']);
      pdfDocs.opened = 0;
      pdfDocs.destroyed = 0;
      return opened;
    }

    /** A text file whose bytes arrive when `ready` resolves. */
    function slowFile(ready: Promise<void>, text = 'Another book. '.repeat(200)): File {
      const file = new File([text], 'other.txt', { type: 'text/plain' });
      const bytes = new TextEncoder().encode(text).buffer;
      Object.defineProperty(file, 'arrayBuffer', { value: () => ready.then(() => bytes) });
      return file;
    }

    /** The PDF that is open, picked again as a file. */
    function dropPaperAgain(): void {
      pdfDocs.parsed = { book: paper(), source: source() };
      dropFile(new File(['%PDF-1.7'], 'paper.pdf', { type: 'application/pdf' }));
    }

    afterEach(() => deletePdfSource(PDF_ID));

    it('V while the other file loads: both happen (regression: the file was dropped and the library stayed on "Opening…")', async () => {
      const opened = await readPaper({ keepOriginal: true });
      const file = gate();
      dropFile(slowFile(file.wait));
      expect(libraryBusy()).toBe(true);
      pressV();
      await until(() => view() === 'pages', 'the pages view');
      expect(libraryBusy()).toBe(true); // still loading
      file.open();
      await until(() => opened.at(-1)?.title === 'Other', 'the other book');
      await until(() => !libraryBusy(), 'the library to be free again');
      expect(view()).toBeUndefined();
      expect(pdfDocs.destroyed).toBe(1);
      expect(toastText()).not.toContain('Opening “');
    });

    it.each([
      ['pressed before the file was dropped', true],
      ['pressed while the file loads', false],
    ])('V %s, and slower than it: the book that opened stays', async (_when, vFirst) => {
      const opened = await readPaper({ keepOriginal: true });
      const file = gate();
      const pages = gate();
      pdfDocs.ready = pages.wait;
      if (vFirst) pressV();
      dropFile(slowFile(file.wait));
      if (!vFirst) pressV();
      await until(() => pdfDocs.opened === 1, 'the PDF to be opening');
      file.open();
      await until(() => opened.at(-1)?.title === 'Other', 'the other book');
      pages.open();
      await until(() => pdfDocs.destroyed === 1, 'the PDF to be closed again');
      expect(view()).toBeUndefined();
      expect(pdfButton().hidden).toBe(true);
      expect(opened.map((o) => o.title)).toEqual(['A Paper', 'Other']);
      expect(libraryBusy()).toBe(false);
    });

    it('V still shows the pages when the file dropped after it can’t be opened', async () => {
      await readPaper({ keepOriginal: true });
      const pages = gate();
      pdfDocs.ready = pages.wait;
      pressV();
      dropFile(slowFile(Promise.resolve(), ' '));
      await until(() => toastText().includes('Couldn’t open that book'), 'the failure');
      pages.open();
      await until(() => view() === 'pages', 'the pages view');
    });

    it.each([
      ['stored on the device', true],
      ['kept for this session only (the browser’s storage is full)', false],
    ])('opening the same PDF again brings its pages back, %s (regression: advised, and did nothing)', async (_how, onDevice) => {
      const opened = await readPaper({ keepOriginal: false });
      pressV();
      await until(() => toastText().includes('Open the file again'), 'the advice');
      expect(pdfButton().hidden).toBe(true);
      pdfStorage.onDevice = onDevice;
      dropPaperAgain();
      await until(() => toastText().includes('already open'), 'the message');
      expect(toastText()).toContain('V now shows its original pages');
      expect(toastText().includes('until you close Gaze Reader')).toBe(!onDevice);
      expect(toastText()).not.toContain('Open the file again');
      expect(pdfButton().hidden).toBe(false);
      expect(opened).toHaveLength(1); // the reader keeps their place
      pressV();
      await until(() => view() === 'pages', 'the pages view');
    });

    it('the same PDF dropped twice before its original is stored still says that V shows the pages', async () => {
      await readPaper({ keepOriginal: false });
      const stored = gate();
      pdfStorage.ready = stored.wait;
      for (let i = 0; i < 2; i++) {
        dropPaperAgain();
        await until(() => pdfDocs.taken, 'the original to be taken');
        await sleep(20);
      }
      stored.open();
      await until(() => toastText().includes('already open'), 'the message');
      expect(toastText()).toContain('V now shows its original pages');
      expect(pdfButton().hidden).toBe(false);
    });

    it('opening the same PDF again promises nothing when its original can’t be kept at all', async () => {
      await readPaper({ keepOriginal: false });
      dropPaperAgain();
      pdfDocs.parsed!.source.pages = []; // not something the store accepts
      await until(() => toastText().includes('already open'), 'the message');
      expect(toastText()).not.toContain('original pages');
      expect(pdfButton().hidden).toBe(true);
    });

    it('opening the same PDF again brings its pages back even when a file dropped meanwhile can’t be opened', async () => {
      await readPaper({ keepOriginal: false });
      const stored = gate();
      pdfStorage.ready = stored.wait;
      pdfStorage.onDevice = true;
      dropPaperAgain();
      await until(() => pdfDocs.taken, 'the original to be taken');
      await sleep(20);
      dropFile(slowFile(Promise.resolve(), ' '));
      await until(() => toastText().includes('Couldn’t open that book'), 'the failure');
      expect(pdfButton().hidden).toBe(true);
      stored.open();
      await until(() => !pdfButton().hidden, 'the pages button');
      expect(toastText()).not.toContain('already open'); // the newer file is what the reader asked for last
      pressV();
      await until(() => view() === 'pages', 'the pages view');
    });

    it('a book closed or replaced while the PDF’s original is being stored is left alone', async () => {
      const opened = await readPaper({ keepOriginal: false });
      const stored = gate();
      pdfStorage.ready = stored.wait;
      dropPaperAgain();
      await until(() => pdfDocs.parsed !== null && pdfDocs.taken, 'the original to be taken');
      await sleep(20);
      dropFile(slowFile(Promise.resolve()));
      await until(() => opened.at(-1)?.title === 'Other', 'the other book');
      stored.open();
      await sleep(30);
      expect(pdfButton().hidden).toBe(true);
      expect(toastText()).not.toContain('already open');

      // Closed to the library instead: the file that was picked opens like any other.
      await (app as unknown as { openSaved(id: string): Promise<boolean> }).openSaved(PDF_ID);
      await deletePdfSource(PDF_ID);
      const storedLater = gate();
      pdfStorage.ready = storedLater.wait;
      dropPaperAgain();
      await until(() => pdfDocs.taken, 'the original to be taken');
      await sleep(20);
      app.bus.emit('command', { name: 'open-library' });
      const before = opened.length;
      storedLater.open();
      await until(() => opened.length > before, 'the PDF to open');
      expect(opened.at(-1)?.title).toBe('A Paper');
      expect(document.documentElement.dataset.screen).toBe('reader');
      expect(pdfButton().hidden).toBe(false);
    });
  });

  describe('removing a book from the library', () => {
    const ID = 'paper-gone';
    const source: PdfSource = { bytes: new Uint8Array([37, 80, 68, 70]).buffer, pages: [{ width: 600, height: 800, columns: false, lines: [] }] };
    const book = (format: Book['format']): Book => ({ ...loadBookFromText('A paper about lamps. '.repeat(50), { source: 'paste' }), id: ID, title: 'A Paper', format, source: 'file' });
    const toastButton = (label: string): HTMLButtonElement | undefined =>
      [...document.querySelectorAll<HTMLButtonElement>('.gr-toast:not([data-leaving]) .gr-toast__actions button')].find((b) => b.textContent === label);

    async function remove(format: Book['format']): Promise<void> {
      await saveBook(book(format));
      if (format === 'pdf') await savePdfSource(ID, source);
      await (app as unknown as { removeBook(id: string, title: string): Promise<void> }).removeBook(ID, 'A Paper');
      expect(await getBook(ID)).toBeNull();
    }

    async function openFileAgain(): Promise<void> {
      pdfDocs.parsed = { book: book('pdf'), source };
      // Bytes of its own: the library knows a file by them, and other tests leave a PDF behind.
      dropFile(new File(['%PDF-1.7 removed'], 'paper.pdf', { type: 'application/pdf' }));
      await until(() => document.documentElement.dataset.screen === 'reader', 'the PDF to open');
    }

    afterEach(async () => {
      pdfStorage.stuck = false;
      pdfStorage.closed = false;
      await deletePdfSource(ID);
      await deleteBook(ID);
    });

    it('says it is gone from this device when it is, and Undo brings a PDF back with its original', async () => {
      await remove('pdf');
      expect(toastText()).toContain('Removed “A Paper” from this device.');
      expect(toastButton('Delete the PDF')).toBeUndefined();
      expect(await hasPdfSource(ID)).toBe(false);
      toastButton('Undo')!.click();
      await sleep(20);
      expect(await getBook(ID)).not.toBeNull();
      expect(await hasPdfSource(ID)).toBe(true);
    });

    it('a PDF whose original can’t be deleted: says so and offers to try again, until it works (regression: "removed from this device")', async () => {
      pdfStorage.stuck = true;
      await remove('pdf');
      expect(toastText()).toContain('its PDF file couldn’t be deleted');
      expect(toastText()).not.toContain('Removed “A Paper” from this device');
      expect(toastButton('Undo')).toBeDefined();
      toastButton('Delete the PDF')!.click();
      await until(() => toastButton('Delete the PDF') !== undefined, 'the second failure to be reported');
      expect(await hasPdfSource(ID)).toBe(true);
      pdfStorage.stuck = false;
      toastButton('Delete the PDF')!.click();
      await until(() => toastText().includes('Removed “A Paper” from this device.'), 'the removal to be confirmed');
      expect(await hasPdfSource(ID)).toBe(false);
      expect(toastButton('Undo')).toBeDefined();
    });

    it('Undo after a second try brings the original back, even when it couldn’t be read at the removal', async () => {
      pdfStorage.closed = true;
      await remove('pdf');
      pdfStorage.closed = false;
      toastButton('Delete the PDF')!.click();
      await until(() => toastText().includes('Removed “A Paper” from this device.'), 'the removal to be confirmed');
      expect(await hasPdfSource(ID)).toBe(false);
      toastButton('Undo')!.click();
      await sleep(20);
      expect(await getBook(ID)).not.toBeNull();
      expect(await hasPdfSource(ID)).toBe(true);
    });

    it.each(['Undo', 'the file opened again'])('trying again leaves the original alone once the book is back (%s)', async (how) => {
      pdfStorage.stuck = true;
      await remove('pdf');
      pdfStorage.stuck = false;
      const again = toastButton('Delete the PDF')!;
      if (how === 'Undo') {
        toastButton('Undo')!.click();
      } else {
        await openFileAgain();
      }
      again.click();
      await sleep(30);
      expect(await getBook(ID)).not.toBeNull();
      expect(await hasPdfSource(ID)).toBe(true);
      expect(toastText()).not.toContain('Removed “A Paper”');
    });

    it('trying again leaves the original of an open PDF alone when the library couldn’t save the book', async () => {
      pdfStorage.stuck = true;
      await remove('pdf');
      pdfStorage.stuck = false;
      const again = toastButton('Delete the PDF')!;
      await openFileAgain();
      await deleteBook(ID);
      again.click();
      await sleep(30);
      expect(await hasPdfSource(ID)).toBe(true);
    });

    it('never mentions a PDF for a book that isn’t one', async () => {
      pdfStorage.stuck = true;
      await remove('txt');
      expect(toastText()).toContain('Removed “A Paper” from this device.');
      expect(toastButton('Delete the PDF')).toBeUndefined();
    });
  });

  it('keeps books saved before they had a source key, and adds the key when one is opened again', async () => {
    const text = 'Notes on reading glasses and the light. '.repeat(120);
    const legacy: Partial<Book> = loadBookFromText(text, { source: 'paste' });
    delete legacy.sourceKey; // saved by a version without it
    await saveBook(legacy as Book);
    const entries = (await listBooks()).length;
    await openPastedText(text);
    expect((await listBooks()).length).toBe(entries);
    expect((await getBook(legacy.id!))?.sourceKey).toBeTruthy();
  });

  describe('at the end of the book', () => {
    async function readUntilPageEnd(endsOnScreen: boolean, opts: { paused?: boolean } = {}) {
      vi.spyOn(ReaderView.prototype, 'measureLayout').mockImplementation(() => layout(endsOnScreen));
      const turn = vi.spyOn(ScrollController.prototype, 'turnPage').mockResolvedValue(undefined);
      vi.spyOn(ScrollController.prototype, 'atEnd').mockReturnValue(false);
      let fire = false;
      vi.spyOn(PageEndDetector.prototype, 'update').mockImplementation(() => (fire ? PAGE_END : IDLE));
      const finished = record(app, 'book-finished');
      const pageEnds = record(app, 'page-end');
      await openPastedText();
      const layouts = record(app, 'layout');
      await until(() => layouts.length > 0, 'the first layout');
      moveMouse(650, 480);
      if (opts.paused) app.bus.emit('settings-patch', { autoScroll: false });
      fire = true;
      await until(() => finished.length > 0 || turn.mock.calls.length > 0, 'a page-end response');
      return { turn, finished, pageEnds };
    }

    it('finishes instead of turning onto blank padding when the last line is on screen (regression)', async () => {
      const { turn, finished } = await readUntilPageEnd(true);
      expect(turn).not.toHaveBeenCalled();
      expect(finished).toHaveLength(1);
      expect(finished[0]!.title).toBe('Pasted text');
      await sleep(100);
      expect(finished).toHaveLength(1); // once
      expect(toastText()).toMatch(/The end!/);
      // Finished is 100 %, wherever the scroller is (regression: a book that fits one screen stayed
      // at "0 %" and came back in the library as one to continue).
      expect(document.querySelector('.gr-topbar__progress')!.getAttribute('aria-valuenow')).toBe('100');
      let saved = 0;
      for (let i = 0; i < 50 && saved !== 1; i++) {
        await sleep(20);
        saved = (await listBooks()).find((b) => b.title === 'Pasted text')?.fraction ?? 0;
      }
      expect(saved).toBe(1);
    });

    it('finishes even while auto-scroll is paused (the reader paged through by hand)', async () => {
      const { turn, finished } = await readUntilPageEnd(true, { paused: true });
      expect(turn).not.toHaveBeenCalled();
      expect(finished).toHaveLength(1);
    });

    it('still turns the page when more text follows below', async () => {
      const { turn, finished, pageEnds } = await readUntilPageEnd(false);
      expect(finished).toHaveLength(0);
      expect(pageEnds).toHaveLength(1);
      expect(turn).toHaveBeenCalledTimes(1);
      const [turnLayout, target, opts] = turn.mock.calls[0]!;
      expect(turnLayout?.lines).toHaveLength(12);
      expect(target).toBe(PAGE_END.targetLineIndex);
      expect(opts).toEqual({ auto: true, reason: 'line-tracker' });
    });
  });

  it('tells the reader how to bring Dewey back after he hides himself, and keeps keyboard paging working', async () => {
    await openPastedText();
    app.bus.emit('settings-patch', { buddyEnabled: true });
    expect(toastText()).not.toMatch(/taking a break/);
    document.querySelector<HTMLElement>('.gr-buddy button')!.focus(); // his menu had focus
    app.bus.emit('settings-patch', { buddyEnabled: false }); // "Hide Dewey" in his menu
    expect(toastText()).toMatch(/Dewey is taking a break/);
    expect(document.activeElement).toBe(document.querySelector('.gr-reader'));
    const undo = [...document.querySelectorAll<HTMLButtonElement>('.gr-toast__actions button')].find((b) => b.textContent === 'Undo')!;
    undo.click();
    expect(JSON.parse(localStorage.getItem('gazeReader.settings.v1')!)).toMatchObject({ buddyEnabled: true });
  });

  it('measures the lines again when Dewey changes corner, appears or is hidden (regression: the reading area moved, the lines didn’t)', async () => {
    await openPastedText();
    const layouts = record(app, 'layout');
    await until(() => layouts.length > 0, 'the first layout');
    await sleep(250);
    const before = layouts.length;
    app.bus.emit('settings-patch', { buddyCorner: 'top-left' });
    await until(() => layouts.length > before, 'a new measurement after Dewey moved');
    const after = layouts.length;
    await sleep(250);
    // Whichever way he was: one of these two is a change.
    app.bus.emit('settings-patch', { buddyEnabled: true });
    app.bus.emit('settings-patch', { buddyEnabled: false });
    await until(() => layouts.length > after, 'a new measurement after Dewey was shown or hidden');
  });

  it('keeps the reading model out while the page is pinch-zoomed, and says why once (regression: nothing noticed a pinch)', async () => {
    const fed = vi.spyOn(LineTracker.prototype, 'onSample'); // calls through
    await openPastedText();
    const layouts = record(app, 'layout');
    await until(() => layouts.length > 0, 'the first layout');
    moveMouse(400, 300);
    await until(() => fed.mock.calls.length > 3, 'gaze to reach the reading model');
    // A pinch: the visual viewport magnifies; no resize, no change of devicePixelRatio.
    vi.stubGlobal('visualViewport', { scale: 1.6 });
    await sleep(80);
    fed.mockClear();
    moveMouse(420, 320);
    await sleep(300);
    expect(fed).not.toHaveBeenCalled();
    expect(toastText()).toMatch(/pinch-zoomed/);
    vi.stubGlobal('visualViewport', { scale: 1 });
    moveMouse(440, 300);
    await until(() => fed.mock.calls.length > 3, 'the reading model to resume');
    vi.unstubAllGlobals();
  });

  it('keyboard: P pauses (pill says so), shortcuts wait while typing, and nothing reacts after destroy', async () => {
    const states = record(app, 'tracking-state');
    // In the library, typing an "s" into the paste box is just typing (S would open Settings).
    document.querySelector<HTMLButtonElement>('.gr-lib-paste-toggle')!.click();
    const area = document.querySelector('textarea')!;
    const typed = new KeyboardEvent('keydown', { key: 's', bubbles: true, cancelable: true });
    area.dispatchEvent(typed);
    expect(typed.defaultPrevented).toBe(false);
    expect(document.querySelector<HTMLElement>('.gr-modal.gr-settings')!.hidden).toBe(true);
    await openPastedText();
    moveMouse(400, 300);
    await until(() => states.at(-1)?.state === 'tracking', 'tracking');

    const scroller = document.querySelector<HTMLElement>('.gr-reader')!;
    const p = new KeyboardEvent('keydown', { key: 'p', bubbles: true, cancelable: true });
    scroller.dispatchEvent(p);
    expect(p.defaultPrevented).toBe(true);
    await until(() => states.at(-1)?.state === 'paused', 'paused');
    expect(document.querySelector('.gr-pill__label')!.textContent).toBe('Paused');
    expect(document.querySelector('.gr-topbar')!.getAttribute('data-persist')).toBe('true');

    app.destroy();
    expect(root.childElementCount).toBe(0);
    const s = new KeyboardEvent('keydown', { key: 's', bubbles: true, cancelable: true });
    window.dispatchEvent(s);
    expect(s.defaultPrevented).toBe(false);
  });

  it('a page key during a turn lands the turn instead of stranding the page halfway (regression)', async () => {
    // A turn that animates until something stops it, like ScrollController's.
    let animating = false;
    let land: (() => void) | null = null;
    vi.spyOn(ReaderView.prototype, 'measureLayout').mockImplementation(() => layout(false));
    vi.spyOn(ScrollController.prototype, 'atEnd').mockReturnValue(false);
    vi.spyOn(ScrollController.prototype, 'animating', 'get').mockImplementation(() => animating);
    const turn = vi.spyOn(ScrollController.prototype, 'turnPage').mockImplementation(() => {
      animating = true;
      app.bus.emit('page-turn', { from: 0, to: 836, auto: false, reason: 'manual', pageIndex: 1 });
      return new Promise<void>((resolve) => {
        land = () => {
          animating = false;
          resolve();
        };
      });
    });
    const scrollTo = vi.spyOn(ScrollController.prototype, 'scrollTo').mockImplementation(async () => land?.());
    const back = vi.spyOn(ScrollController.prototype, 'pageBack').mockResolvedValue(undefined);
    await openPastedText();

    // ScrollController's own "a key cancels the animation" listener is registered after the controller's.
    const laterListener = vi.fn();
    window.addEventListener('keydown', laterListener);
    const scroller = document.querySelector<HTMLElement>('.gr-reader')!;
    const key = (init: KeyboardEventInit) => scroller.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init }));

    key({ key: ' ' });
    expect(turn).toHaveBeenCalledTimes(1);
    expect(laterListener).toHaveBeenCalledTimes(1); // not turning yet when it was pressed

    key({ key: 'PageUp' }); // back, mid-turn: let the turn finish
    expect(back).not.toHaveBeenCalled();
    expect(scrollTo).not.toHaveBeenCalled();

    key({ key: ' ' }); // forward again, mid-turn: land it at its target right now
    expect(scrollTo).toHaveBeenCalledWith(836, 0);
    expect(turn).toHaveBeenCalledTimes(1);
    expect(laterListener).toHaveBeenCalledTimes(1); // neither mid-turn key reached the cancel listener
    window.removeEventListener('keydown', laterListener);
  });

  it('holds the tracking state while the tab is hidden and restarts the no-face clock on return (regression)', async () => {
    // Rebuild the app with a saved calibration and a stand-in camera.
    app.destroy();
    saved.model = {
      predict: () => ({ x: 500, y: 400 }),
      viewport: { width: window.innerWidth, height: window.innerHeight },
      trainedAt: Date.now(),
      toJSON: () => ({ version: 1 }),
    };
    const camera = stubCamera();
    const frame = (): FeatureFrame => ({
      t: performance.now(),
      faceFound: true,
      quality: 0.9,
      features: {
        vector: new Array<number>(FEATURE_NAMES.length).fill(0),
        headPose: { yaw: 0, pitch: 0, roll: 0, tx: 0, ty: 0, tz: -50 },
        blink: 0,
        openness: 0.3,
        faceScale: 0.12,
        faceCenter: { x: 0.5, y: 0.5 },
      },
    });

    localStorage.setItem('gazeReader.settings.v1', JSON.stringify({ gazeSource: 'webcam', buddyEnabled: false }));
    root = document.createElement('div');
    document.body.appendChild(root);
    app = new AppController(root);
    await app.start();
    const states = record(app, 'tracking-state');
    await openPastedText();
    await until(() => camera.subscribers() >= 2, 'the webcam source to subscribe');
    for (let i = 0; i < 10; i++) {
      camera.emit(frame());
      await sleep(20);
    }
    expect(states.at(-1)?.state).toBe('tracking');
    expect(document.querySelector('.gr-pill')!.getAttribute('aria-label')).toMatch(/Camera on/);

    // The tab goes to the background: frames dry up (throttled), yet nobody is "missing".
    let hidden = true;
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden });
    document.dispatchEvent(new Event('visibilitychange'));
    await sleep(1600);
    expect(states.map((s) => s.state)).not.toContain('no-face');

    // Back again: a fresh grace period rather than an instant "Looking for you".
    hidden = false;
    document.dispatchEvent(new Event('visibilitychange'));
    await sleep(400);
    expect(states.at(-1)?.state).toBe('tracking');
    // …and the clock really is running again.
    await until(() => states.at(-1)?.state === 'no-face', 'no-face after a real absence', 2500);
  });

  it('explains a failed "Open from URL" next to the form, where it stays (regression: an 8 s toast)', async () => {
    document.querySelector<HTMLButtonElement>('.gr-lib-url-toggle')!.click();
    const form = document.querySelector<HTMLFormElement>('.gr-inline-form:not([hidden])')!;
    const input = form.querySelector('input')!;
    input.value = 'https://example.invalid/book.epub';
    form.requestSubmit();
    const error = form.querySelector<HTMLElement>('.gr-field__error')!;
    await until(() => (error.textContent ?? '') !== '', 'the inline error');
    expect(error.textContent).toMatch(/CORS/);
    expect(input.getAttribute('aria-invalid')).toBe('true');
    expect(toastText()).not.toMatch(/Couldn’t open that book/);
  });

  it('Cancel stops an "Open from URL" download and gives the library back (regression: it carried on and opened the book)', async () => {
    let aborted = false;
    let respond: ((r: Response) => void) | null = null;
    vi.stubGlobal(
      'fetch',
      vi.fn((_url: string, init?: RequestInit) => {
        init?.signal?.addEventListener('abort', () => {
          aborted = true;
        });
        return new Promise<Response>((resolve, reject) => {
          respond = resolve;
          init?.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
        });
      }),
    );
    const toggle = document.querySelector<HTMLButtonElement>('.gr-lib-url-toggle')!;
    toggle.click();
    const form = document.querySelector<HTMLFormElement>('.gr-inline-form:not([hidden])')!;
    form.querySelector('input')!.value = 'https://example.org/slow-book.txt';
    form.requestSubmit();
    await until(() => respond !== null, 'the request to start');
    const libraryEl = toggle.closest<HTMLElement>('[aria-busy]')!;
    expect(libraryEl).not.toBeNull(); // busy: its controls are disabled meanwhile

    form.querySelector<HTMLButtonElement>('[data-cancel]')!.click();
    expect(aborted).toBe(true);
    await sleep(30);
    expect(libraryEl.hasAttribute('aria-busy')).toBe(false);
    expect(toggle.disabled).toBe(false);
    expect(document.documentElement.dataset.screen).toBe('library');
    expect(document.activeElement).toBe(toggle);
    // Even a response that still arrives opens nothing.
    respond!(new Response('A late book. '.repeat(200), { headers: { 'content-type': 'text/plain' } }));
    await sleep(60);
    expect(document.documentElement.dataset.screen).toBe('library');
    expect(toastText()).not.toMatch(/Couldn’t open/);
    vi.unstubAllGlobals();
  });

  it('queues U pressed while a forward turn is still sliding, and undoes it when it lands (regression)', async () => {
    let land: (() => void) | null = null;
    let animating = false;
    vi.spyOn(ReaderView.prototype, 'measureLayout').mockImplementation(() => layout(false));
    vi.spyOn(ScrollController.prototype, 'atEnd').mockReturnValue(false);
    vi.spyOn(ScrollController.prototype, 'animating', 'get').mockImplementation(() => animating);
    vi.spyOn(ScrollController.prototype, 'turnPage').mockImplementation(() => {
      animating = true;
      app.bus.emit('page-turn', { from: 0, to: 836, auto: true, reason: 'line-tracker', pageIndex: 1 });
      return new Promise<void>((resolve) => {
        land = () => {
          animating = false;
          resolve();
        };
      });
    });
    const undo = vi.spyOn(ScrollController.prototype, 'undo').mockResolvedValue(true);
    await openPastedText();
    const scroller = document.querySelector<HTMLElement>('.gr-reader')!;
    const key = (k: string) => scroller.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true, cancelable: true }));

    key(' ');
    key('u'); // mid-turn
    key('u'); // held: still only one undo
    expect(undo).not.toHaveBeenCalled();
    land!();
    await until(() => undo.mock.calls.length > 0, 'the queued undo');
    await sleep(50);
    expect(undo).toHaveBeenCalledTimes(1);
    expect(toastText()).not.toMatch(/no page turn to undo/);
  });

  it('forgets undo positions when the text reflows (font size), instead of jumping to unrelated text', async () => {
    await openPastedText();
    const clear = vi.spyOn(ScrollController.prototype, 'clearHistory');
    app.bus.emit('settings-patch', { fontSizePx: 26 });
    expect(clear).toHaveBeenCalled();
    const scroller = document.querySelector<HTMLElement>('.gr-reader')!;
    scroller.dispatchEvent(new KeyboardEvent('keydown', { key: 'u', bubbles: true, cancelable: true }));
    await until(() => /no page turn to undo/.test(toastText()), 'the nothing-to-undo toast');
  });

  it('stops counting reading time when a mouse pointer is left resting (regression)', async () => {
    const realNow = performance.now.bind(performance);
    let offset = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() + offset);
    const breaks = record(app, 'break-due');
    await openPastedText();
    const gaze = record(app, 'gaze');
    moveMouse(400, 300);
    await until(() => gaze.length > 3, 'mouse samples');
    const minutes = (): number => {
      const session = app['session'];
      if (!session) throw new Error('no session');
      return session.clock.minutes;
    };
    // A minute later with no input, while the resting pointer still yields valid samples.
    offset += 61_000;
    await sleep(400);
    const before = minutes();
    const samples = gaze.length;
    await sleep(700);
    expect(gaze.length).toBeGreaterThan(samples);
    expect(minutes()).toBe(before);
    expect(breaks).toHaveLength(0);
    // Moving the pointer again counts as reading.
    moveMouse(420, 320);
    await sleep(600);
    expect(minutes()).toBeGreaterThan(before);
  });

  it('lands focus on "Choose a file" when the first-run intro is skipped (it opened on page load)', async () => {
    app.destroy();
    localStorage.removeItem('gazeReader.onboarding.v1');
    root = document.createElement('div');
    document.body.appendChild(root);
    app = new AppController(root);
    const started = app.start();
    await until(() => [...document.querySelectorAll('button')].some((b) => b.textContent === 'Skip intro' && !b.closest('[hidden]')), 'the intro');
    const skip = [...document.querySelectorAll<HTMLButtonElement>('button')].find((b) => b.textContent === 'Skip intro' && !b.closest('[hidden]'))!;
    skip.click();
    await started;
    expect(document.activeElement).toBe(document.querySelector('.gr-lib-choose'));
  });

  it('a stale "Refresh now" toast can’t stop the mouse source the reader switched to (regression)', async () => {
    app.destroy();
    const width = window.innerWidth;
    saved.model = {
      predict: () => ({ x: 500, y: 400 }),
      viewport: { width: window.innerWidth, height: window.innerHeight },
      trainedAt: Date.now(),
      toJSON: () => ({ version: 1 }),
    };
    const camera = stubCamera();
    localStorage.setItem('gazeReader.settings.v1', JSON.stringify({ gazeSource: 'webcam', buddyEnabled: false }));
    root = document.createElement('div');
    document.body.appendChild(root);
    app = new AppController(root);
    await app.start();
    const states = record(app, 'tracking-state');
    await openPastedText();
    await until(() => camera.subscribers() >= 2, 'the webcam source to subscribe');
    await until(() => states.at(-1)?.state !== undefined && states.at(-1)?.state !== 'off', 'the webcam to run');
    try {
      Object.defineProperty(window, 'innerWidth', { configurable: true, value: Math.round(width * 0.6) });
      window.dispatchEvent(new Event('resize'));
      await until(() => /Window size changed/.test(toastText()), 'the refresh suggestion');
      const refresh = [...document.querySelectorAll<HTMLButtonElement>('.gr-toast__actions button')].find((b) => b.textContent === 'Refresh now')!;
      const gaze = record(app, 'gaze');
      app.bus.emit('settings-patch', { gazeSource: 'mouse' });
      expect(toastText()).not.toMatch(/Window size changed/); // withdrawn with the webcam session
      refresh.click(); // a click that raced the dismissal
      moveMouse(400, 300);
      await until(() => gaze.some((g) => g.source === 'mouse'), 'mouse samples');
      await sleep(100);
      const count = gaze.length;
      moveMouse(420, 310);
      await until(() => gaze.length > count, 'more mouse samples');
      expect(states.at(-1)?.state).not.toBe('off');
      expect(document.querySelector('.gr-pill')!.textContent).not.toMatch(/Camera off/);
    } finally {
      Object.defineProperty(window, 'innerWidth', { configurable: true, value: width });
    }
  });

  describe('browser zoom (regression: one zoom step went unnoticed)', () => {
    const width = window.innerWidth;
    const height = window.innerHeight;
    /** Ctrl + / Ctrl − in Chrome and Firefox: the viewport shrinks or grows in CSS px and the pixel ratio follows. */
    const zoomTo = (zoom: number): void => {
      Object.defineProperty(window, 'innerWidth', { configurable: true, value: Math.round(width / zoom) });
      Object.defineProperty(window, 'innerHeight', { configurable: true, value: Math.round(height / zoom) });
      Object.defineProperty(window, 'devicePixelRatio', { configurable: true, value: zoom });
    };
    /** A real saved calibration (it records the pixel ratio it was made at): 100 % zoom, this window. */
    const ridgeModel = (): GazeModel => {
      const n = FEATURE_NAMES.length;
      const model = deserializeGazeModel({
        version: GAZE_MODEL_VERSION,
        kind: GAZE_MODEL_KIND,
        featureLength: n,
        mean: new Array<number>(n).fill(0),
        std: new Array<number>(n).fill(1),
        quad: [],
        expMean: new Array<number>(n).fill(0),
        expStd: new Array<number>(n).fill(1),
        wx: new Array<number>(n).fill(0),
        bx: 500,
        wy: new Array<number>(n).fill(0),
        by: 400,
        lambda: 1,
        trainedAt: 1000,
        viewport: { width, height },
        origin: { x: 0, y: 0 },
        chromeTop: null,
        dprAtCalibration: 1,
      });
      if (!model) throw new Error('the test model did not deserialize');
      return model;
    };

    afterEach(() => zoomTo(1));

    it('offers the 5-dot refresh after a single zoom step while reading', async () => {
      zoomTo(1);
      await readWithWebcam(ridgeModel());
      expect(overlays.modes).toEqual([]); // the calibration fits this window: no dots on opening
      // 110 %: the viewport is 9 % smaller, inside the size check's tolerance, yet every prediction
      // is now 10 % too far from the viewport's corner (about 2 lines at the bottom of the page).
      zoomTo(1.1);
      window.dispatchEvent(new Event('resize'));
      await until(() => /Window size changed/.test(toastText()), 'the refresh suggestion');
      expect(toastButton('Refresh now')).toBeDefined();
    });

    it('starts with the quick refresh when the page zoom differs from the calibration’s', async () => {
      zoomTo(0.9);
      overlays.run = () => Promise.resolve(null); // the reader skips it: reading goes on with the old model
      await readWithWebcam(ridgeModel());
      expect(overlays.modes).toEqual(['quick']);
    });
  });
  // ───────────────────────── Lighting, guidance, accuracy check, diagnostics ─────────────────────────

  const SIGNATURE: LightingSignature = {
    v: 1,
    n: 30,
    yaw: 0,
    pitch: 0.05,
    c: { sclera: -1.3, backlight: 0.2, side: 0, shade: -0.3, glare: 0.1, range: 1.2 },
    sd: { sclera: 0.05, backlight: 0.05, side: 0.05, shade: 0.05, glare: 0.05, range: 0.05 },
  };
  const REPORT = { meanErrorPx: 40, meanErrorXPx: 20, meanErrorYPx: 30, perPoint: [], lambda: 1, sampleCount: 100, quality: 'good' as const };

  /** A saved calibration that predicts (500, 400); its JSON has a ridge core, so a refresh of it can be recognised. */
  function calibratedModel(opts: { trainedAt?: number; adjustOy?: number } = {}): GazeModel {
    const core = { version: 1, kind: 'gr-ridge-poly2-iris5', featureLength: FEATURE_NAMES.length, mean: [0], std: [1], quad: [], expMean: [0], expStd: [1], wx: [1], bx: 0, wy: [1], by: 0, lambda: 1 };
    return {
      predict: () => ({ x: 500, y: 400 }),
      viewport: { width: window.innerWidth, height: window.innerHeight },
      trainedAt: opts.trainedAt ?? 1000,
      environment: { lighting: SIGNATURE, appearance: null, capturedAt: 1000 },
      toJSON: () => ({ ...core, adjust: { sx: 1, ox: 0, sy: 1, oy: opts.adjustOy ?? 0 } }),
    };
  }

  const webcamFrame = (): FeatureFrame => ({
    t: performance.now(),
    faceFound: true,
    quality: 0.9,
    features: {
      vector: new Array<number>(FEATURE_NAMES.length).fill(0),
      headPose: { yaw: 0, pitch: 0, roll: 0, tx: 0, ty: 0, tz: -50 },
      blink: 0,
      openness: 0.3,
      squint: 0.1,
      faceScale: 0.12,
      faceCenter: { x: 0.5, y: 0.5 },
    },
  });

  /** Rebuilds the app on the webcam with `model` saved, opens a book and waits for tracking to run. */
  async function readWithWebcam(model: GazeModel | null, opts: { open?: boolean; settings?: Partial<AppSettings>; deviceId?: string } = {}) {
    app.destroy();
    saved.model = model;
    const camera = stubCamera();
    if (opts.deviceId) camera.state.deviceId = opts.deviceId;
    localStorage.setItem('gazeReader.settings.v1', JSON.stringify({ gazeSource: 'webcam', buddyEnabled: false, ...opts.settings }));
    root = document.createElement('div');
    document.body.appendChild(root);
    app = new AppController(root);
    await app.start();
    const states = record(app, 'tracking-state');
    if (opts.open !== false) {
      await openPastedText();
      if (model) {
        await until(() => camera.subscribers() >= 2, 'the webcam source to subscribe');
        await until(() => states.some((s) => s.state === 'tracking' || s.state === 'no-face'), 'tracking to run');
      }
    }
    return { camera, states };
  }

  const pressKey = (key: string): KeyboardEvent => {
    const e = new KeyboardEvent('keydown', { key, bubbles: true, cancelable: true });
    document.querySelector<HTMLElement>('.gr-reader')!.dispatchEvent(e);
    return e;
  };

  const toastButton = (label: string) => [...document.querySelectorAll<HTMLButtonElement>('.gr-toast__actions button')].find((b) => b.textContent === label);
  /** A button on a toast that is showing (not on one leaving after being replaced). */
  const liveToastButton = (label: string) =>
    [...document.querySelectorAll<HTMLButtonElement>('.gr-toast:not([data-leaving]) .gr-toast__actions button')].find((b) => b.textContent === label);

  it('webcam: the camera runs only while a book is open, never in the library (privacy)', async () => {
    const { camera } = await readWithWebcam(calibratedModel(), { open: false });
    await sleep(200);
    expect(camera.running()).toBe(false);
    await openPastedText();
    await until(() => camera.running() && camera.subscribers() >= 2, 'the camera to run for the book');
    app.bus.emit('command', { name: 'open-library' });
    await until(() => document.documentElement.dataset.screen === 'library', 'the library');
    expect(camera.running()).toBe(false);
    expect(camera.subscribers()).toBe(0);
  });

  it('webcam: a tab hidden for a minute switches the camera off, and coming back switches it on (privacy)', async () => {
    // A minute is long for a test: the controller's 60-s "hidden" timer runs at once.
    const realSetTimeout = globalThis.setTimeout.bind(globalThis);
    vi.spyOn(globalThis, 'setTimeout').mockImplementation(((handler: () => void, ms?: number) =>
      realSetTimeout(handler, ms === 60_000 ? 20 : ms)) as unknown as typeof setTimeout);
    const { camera } = await readWithWebcam(calibratedModel());
    expect(camera.running()).toBe(true);
    let hidden = true;
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => hidden });
    document.dispatchEvent(new Event('visibilitychange'));
    await until(() => !camera.running(), 'the camera to stop');
    expect(camera.subscribers()).toBe(0);
    hidden = false;
    document.dispatchEvent(new Event('visibilitychange'));
    await until(() => camera.running() && camera.subscribers() >= 2, 'the camera to come back');
  });

  it('webcam: a camera that freezes (the laptop slept) is restarted once on its own; freezing again within a minute is reported', async () => {
    const realNow = performance.now.bind(performance);
    let skew = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() + skew);
    const { camera, states } = await readWithWebcam(calibratedModel());
    camera.emit(webcamFrame());
    const before = camera.starts();
    skew += 6000; // six seconds without a frame, the tab in view
    await until(() => camera.starts() === before + 1 && camera.running(), 'the camera to be restarted');
    expect(toastText()).not.toMatch(/camera stopped/i);
    camera.emit(webcamFrame());
    skew += 6000; // frozen again
    await until(() => /The camera stopped/.test(toastText()), 'the camera-stopped toast');
    expect(camera.running()).toBe(false);
    expect(camera.starts()).toBe(before + 1);
    expect(states.at(-1)?.state).toBe('error');
    toastButton('Try again')!.click();
    await until(() => camera.running() && camera.starts() === before + 2, 'Try again to start the camera');
  });

  it('webcam: a camera that ends (unplugged, access revoked) is restarted once, and a failed restart says why', async () => {
    const { camera } = await readWithWebcam(calibratedModel());
    const before = camera.starts();
    // Woken from sleep: the track ended, and starting again just works.
    camera.end(new TrackerError('camera-in-use', 'The camera stopped sending video.'));
    await until(() => camera.running() && camera.starts() === before + 1, 'the camera to be restarted');
    expect(toastText()).toBe('');
    // Access revoked within the minute: no second restart, and the toast says the camera stopped.
    camera.end(new TrackerError('camera-in-use', 'The camera stopped sending video.'));
    await until(() => /The camera stopped/.test(toastText()), 'the camera-stopped toast');
    expect(camera.starts()).toBe(before + 1);
    // Try again with access blocked: the toast says so, and offers the mouse instead of a retry.
    camera.failStarts(new TrackerError('camera-denied'));
    toastButton('Try again')!.click();
    await until(() => /Camera access is blocked/.test(toastText()), 'the blocked-camera toast');
    expect(camera.running()).toBe(false);
    expect(liveToastButton('Try again')).toBeUndefined();
    expect(liveToastButton('Use my mouse')).toBeTruthy();
  });

  it('webcam: the camera unplugged for good: the automatic restart reports no camera, with nothing left running', async () => {
    const { camera, states } = await readWithWebcam(calibratedModel());
    camera.failStarts(new TrackerError('no-camera'));
    camera.end(new TrackerError('camera-in-use', 'The camera stopped sending video.'));
    await until(() => /No camera found/.test(toastText()), 'the no-camera toast');
    expect(camera.running()).toBe(false);
    expect(states.at(-1)?.state).toBe('error');
    expect(toastButton('Try again')).toBeTruthy();
    expect(toastButton('Use my mouse')).toBeTruthy();
  });

  it('webcam: switching to another camera asks for a recalibration', async () => {
    const { camera } = await readWithWebcam(calibratedModel());
    camera.state.deviceId = 'built-in';
    camera.end(new TrackerError('camera-in-use', 'The camera stopped sending video.'));
    await until(() => camera.running(), 'the camera to be restarted');
    expect(toastText()).toBe(''); // the first camera seen this session
    // The external camera is unplugged an hour later; the restart picks the built-in one.
    const realNow = performance.now.bind(performance);
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() + 3_600_000);
    camera.state.deviceId = 'external';
    camera.end(new TrackerError('camera-in-use', 'The camera stopped sending video.'));
    await until(() => /A different camera/.test(toastText()), 'the different-camera toast');
    expect(toastButton('Recalibrate')).toBeTruthy();
  });

  const unplug = (camera: ReturnType<typeof stubCamera>, to: string) => {
    camera.state.deviceId = to;
    camera.end(new TrackerError('camera-in-use', 'The camera stopped sending video.'));
  };

  it('webcam: notices a camera switch after a reading that began with a calibration (regression: only when the saved one fitted)', async () => {
    overlays.run = async (bus) => {
      bus.emit('calibration', { phase: 'start' });
      bus.emit('calibration', { phase: 'done', report: REPORT });
      return { model: calibratedModel({ trainedAt: 5000 }), report: REPORT };
    };
    // First use: no saved calibration, so the dots come first, with the external webcam.
    const { camera } = await readWithWebcam(null, { deviceId: 'external-usb' });
    await until(() => camera.subscribers() >= 2 && camera.running(), 'tracking after the calibration');
    expect(overlays.modes).toEqual(['standard']);
    const relearn = vi.spyOn(LineTracker.prototype, 'appearanceChangedAt');
    // An hour on, the external webcam is unplugged and the restart picks the built-in one.
    const realNow = performance.now.bind(performance);
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() + 3_600_000);
    unplug(camera, 'built-in');
    await until(() => /A different camera/.test(toastText()), 'the different-camera offer');
    expect(liveToastButton('Recalibrate')).toBeTruthy();
    expect(relearn).toHaveBeenCalled(); // the reading layer re-learns its offset meanwhile
  });

  it('webcam: notices a camera switch hidden behind the 5-dot refresh a smaller window asks for (undocking)', async () => {
    const { camera } = await readWithWebcam(calibratedModel(), { deviceId: 'external-usb' });
    const w0 = Object.getOwnPropertyDescriptor(window, 'innerWidth');
    const h0 = Object.getOwnPropertyDescriptor(window, 'innerHeight');
    try {
      // The lid closes and the laptop leaves its dock: on wake the window is on the smaller screen.
      Object.defineProperty(window, 'innerWidth', { value: Math.round(window.innerWidth * 0.7), configurable: true });
      Object.defineProperty(window, 'innerHeight', { value: Math.round(window.innerHeight * 0.75), configurable: true });
      overlays.run = async (bus) => {
        bus.emit('calibration', { phase: 'start' });
        bus.emit('calibration', { phase: 'done', report: REPORT });
        return { model: calibratedModel({ adjustOy: 12 }), report: REPORT }; // the same calibration, touched up
      };
      const realNow = performance.now.bind(performance);
      vi.spyOn(performance, 'now').mockImplementation(() => realNow() + 3_600_000);
      unplug(camera, 'built-in');
      await until(() => overlays.modes.length === 1, 'the 5-dot refresh');
      expect(overlays.modes).toEqual(['quick']);
      await until(() => /A different camera/.test(toastText()), 'the different-camera offer');
    } finally {
      if (w0) Object.defineProperty(window, 'innerWidth', w0);
      if (h0) Object.defineProperty(window, 'innerHeight', h0);
    }
  });

  it('webcam: keeps offering the recalibration until the camera matches the calibration again, and only then', async () => {
    const { camera } = await readWithWebcam(calibratedModel(), { deviceId: 'external-usb' }); // made with this one
    unplug(camera, 'built-in');
    await until(() => /A different camera/.test(toastText()), 'the different-camera offer');
    // The reader reads on; switching to the mouse and back (any restart) brings the offer back.
    app.bus.emit('settings-patch', { gazeSource: 'mouse' });
    await until(() => !camera.running(), 'the camera to stop');
    document.querySelectorAll('.gr-toast').forEach((t) => t.remove());
    app.bus.emit('settings-patch', { gazeSource: 'webcam' });
    await until(() => /A different camera/.test(toastText()), 'the offer again');
    // The external webcam is plugged back in: the calibration's own camera, nothing to offer.
    const realNow = performance.now.bind(performance);
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() + 3_600_000);
    unplug(camera, 'external-usb');
    await until(() => camera.running() && !/A different camera/.test(toastText()), 'the offer to go');
    await sleep(100);
    expect(toastText()).not.toMatch(/A different camera/);
  });


  describe('the eye-picture network', () => {
    const NET_KEY = 'gazeReader.eyeNet';
    /** What stands in for the background thread: it says it is ready (or not) and is otherwise silent. */
    function stubWorker(reply: { type: 'ready'; id: string } | { type: 'failed'; message: string } | null = { type: 'ready', id: 'test-net' }) {
      const made: { messages: { type: string }[]; terminated: boolean; onmessage: ((e: { data: unknown }) => void) | null }[] = [];
      class FakeWorker {
        messages: { type: string }[] = [];
        terminated = false;
        onmessage: ((e: { data: unknown }) => void) | null = null;
        onerror: ((e: unknown) => void) | null = null;
        constructor() {
          made.push(this);
        }
        postMessage(m: { type: string }): void {
          this.messages.push(m);
          if (m.type === 'load' && reply) queueMicrotask(() => this.onmessage?.({ data: reply }));
        }
        terminate(): void {
          this.terminated = true;
        }
      }
      vi.stubGlobal('Worker', FakeWorker);
      return made;
    }
    const keepNetwork = (id = 'test-net'): void => localStorage.setItem(NET_KEY, JSON.stringify(eyeNetWeights({ id })));
    const scriptCalibration = (model: () => GazeModel = () => calibratedModel({ trainedAt: 5000 })): void => {
      overlays.run = async (bus) => {
        bus.emit('calibration', { phase: 'start' });
        bus.emit('calibration', { phase: 'done', report: REPORT });
        return { model: model(), report: REPORT };
      };
    };
    /** A calibration made on the answers of network `id`. */
    function modelOn(id: string): GazeModel {
      const n = FEATURE_NAMES.length;
      const samples = [0.1, 0.5, 0.9].flatMap((fx) =>
        [0.1, 0.5, 0.9].flatMap((fy) =>
          Array.from({ length: 12 }, (_, i) => {
            const jitter = Math.sin(i * 12.9898 + fx * 78.233 + fy * 37.719) * 0.003;
            return {
              t: i,
              target: { x: fx * window.innerWidth, y: fy * window.innerHeight },
              features: {
                ...webcamFrame().features!,
                vector: Array.from({ length: n }, (_, k) => Math.sin(i * 7.1 + k * 3.3 + fx * 5 + fy * 11) * 0.01),
                eyeNet: { id, x: fx - 0.5 + jitter, y: fy - 0.4 - jitter },
              },
            };
          }),
        ),
      );
      return trainGazeModel(samples, { viewport: { width: window.innerWidth, height: window.innerHeight }, featureNames: FEATURE_NAMES, eyeNet: id }).model;
    }

    it('is not there unless a file was loaded: no background thread, calibrations as before', async () => {
      const workers = stubWorker();
      scriptCalibration();
      await readWithWebcam(null);
      await until(() => overlays.modes.length === 1, 'the first calibration');
      expect(workers).toHaveLength(0);
      expect(overlays.eyeNets).toEqual([null]);
    });

    it('starts with the camera and the calibration is made on its answers', async () => {
      const workers = stubWorker();
      const set = vi.spyOn(CameraFeatureSource.prototype, 'setEyeNet');
      keepNetwork();
      scriptCalibration();
      await readWithWebcam(null);
      await until(() => overlays.modes.length === 1, 'the first calibration');
      expect(workers).toHaveLength(1);
      expect(workers[0].messages[0].type).toBe('load');
      expect(overlays.eyeNets).toEqual(['test-net']);
      expect(set.mock.calls.some(([runner]) => runner?.id === 'test-net')).toBe(true);
      // Back in the library the camera is off, and so is the thread.
      app.bus.emit('command', { name: 'open-library' });
      await until(() => workers[0].terminated, 'the background thread to stop');
      expect(set.mock.calls.at(-1)).toEqual([null]);
    });

    it('calibrates without it when its thread cannot run the file, and says so', async () => {
      stubWorker({ type: 'failed', message: 'This browser cannot run the eye-picture network.' });
      keepNetwork();
      scriptCalibration();
      await readWithWebcam(null);
      await until(() => overlays.modes.length === 1, 'the first calibration');
      expect(overlays.eyeNets).toEqual([null]);
      expect(toastText()).toContain('This browser cannot run the eye-picture network. Eye tracking continues without it.');
    });

    it('does not hold the calibration up for long when the thread never answers', async () => {
      stubWorker(null);
      keepNetwork();
      scriptCalibration();
      await readWithWebcam(null);
      await until(() => overlays.modes.length === 1, 'the first calibration', 4000);
      expect(overlays.eyeNets).toEqual([null]);
    });

    it('keeps a calibration made on the network that is still here, and drops one whose network is gone', async () => {
      stubWorker();
      keepNetwork();
      const { camera } = await readWithWebcam(modelOn('test-net'));
      expect(overlays.modes).toEqual([]); // reading goes on with the saved calibration
      expect(camera.running()).toBe(true);

      // Another visit, the file removed in between: that calibration has nothing to read.
      localStorage.removeItem(NET_KEY);
      scriptCalibration();
      await readWithWebcam(modelOn('test-net'));
      await until(() => overlays.modes.length === 1, 'a new calibration');
      expect(overlays.modes).toEqual(['standard']);
      expect(overlays.eyeNets).toEqual([null]);
    });

    it('asks for a new calibration when the network a calibration was made on stops working', async () => {
      const workers = stubWorker();
      keepNetwork();
      const { camera } = await readWithWebcam(modelOn('test-net'));
      await until(() => workers.length === 1, 'the background thread');
      scriptCalibration();
      workers[0].onmessage!({ data: { type: 'failed', message: 'The eye-picture network stopped working.' } });
      expect(toastText()).toContain('Your calibration was made with it, so please calibrate again.');
      expect(workers[0].terminated).toBe(true);
      // Nothing to track with until then: the camera is off, and the toast offers the dots.
      await until(() => !camera.running(), 'the camera to stop');
      expect(document.querySelector('.gr-pill')!.getAttribute('aria-label')).toContain('Not calibrated');
      toastButton('Calibrate now')!.click();
      await until(() => overlays.modes.length === 1, 'the new calibration');
      // The camera came back on for the dots, and the network is given another go with it.
      expect(workers).toHaveLength(2);
      expect(overlays.eyeNets).toEqual(['test-net']);
    });

    it('drops the calibration when a retrained network of the same name takes the place of its own, not when the same file is loaded again', async () => {
      const workers = stubWorker();
      keepNetwork();
      const { camera } = await readWithWebcam(modelOn('test-net'));
      await until(() => workers.length === 1, 'the background thread');
      app.bus.emit('command', { name: 'open-settings' });
      const input = document.querySelector<HTMLInputElement>('.gr-settings__eyenet-file')!;
      const block = () => document.querySelector('.gr-set-eyenet')!.textContent ?? '';
      const choose = (text: string): void => {
        Object.defineProperty(input, 'files', { configurable: true, value: [new File([text], 'weights.json', { type: 'application/json' })] });
        input.dispatchEvent(new Event('change'));
      };
      choose(JSON.stringify(eyeNetWeights(), null, 2)); // the same numbers, laid out differently
      await until(() => workers.length === 2, 'the same network to start again');
      expect(block()).toContain('Your calibration uses it');
      expect(camera.running()).toBe(true);

      const retrained = eyeNetWeights({}, 8);
      choose(JSON.stringify(retrained));
      await until(() => workers.length === 3, 'the retrained network to start');
      expect(block()).toContain('Loaded in place of the one your calibration was made with. Calibrate again to use it.');
      expect(block()).toContain('It is used from your next full calibration');
      expect(JSON.parse(localStorage.getItem(NET_KEY)!)).toEqual(retrained);
      // Nothing to track with until then.
      await until(() => !camera.running(), 'the camera to stop');
      expect(document.querySelector('.gr-pill')!.getAttribute('aria-label')).toContain('Not calibrated');
    });

    it('loads a file from Settings, starts it at once, and removing it takes the calibration made on it along', async () => {
      const workers = stubWorker();
      await readWithWebcam(calibratedModel());
      app.bus.emit('command', { name: 'open-settings' });
      const state = () => document.querySelector('.gr-settings__eyenet-state')!.textContent;
      const input = document.querySelector<HTMLInputElement>('.gr-settings__eyenet-file')!;
      const choose = async (text: string, expectState: RegExp): Promise<void> => {
        Object.defineProperty(input, 'files', { configurable: true, value: [new File([text], 'weights.json', { type: 'application/json' })] });
        input.dispatchEvent(new Event('change'));
        await until(() => expectState.test(document.querySelector('.gr-set-eyenet')!.textContent ?? ''), `the Settings block to say ${expectState}`);
      };
      expect(state()).toBe('No network is loaded.');
      await choose('{"not":"a network"}', /not an eye-picture network this version can read/);
      expect(localStorage.getItem(NET_KEY)).toBeNull();
      expect(workers).toHaveLength(0);

      await choose(JSON.stringify(eyeNetWeights()), /used from your next full calibration/);
      expect(JSON.parse(localStorage.getItem(NET_KEY)!).id).toBe('test-net');
      expect(workers).toHaveLength(1); // the camera is on: it starts now
      expect(state()).toContain('test-net');
      expect(state()).not.toContain('Your calibration uses it');

      // The next full calibration is made on it.
      app.bus.emit('command', { name: 'close-settings' });
      scriptCalibration(() => modelOn('test-net'));
      app.bus.emit('command', { name: 'recalibrate' });
      await until(() => overlays.modes.length === 1, 'the calibration');
      expect(overlays.eyeNets).toEqual(['test-net']);
      await until(() => document.querySelector('.gr-pill')!.getAttribute('aria-label')!.includes('Camera on'), 'tracking again');

      app.bus.emit('command', { name: 'open-settings' });
      expect(state()).toContain('Your calibration uses it');
      const remove = document.querySelector<HTMLButtonElement>('.gr-settings__eyenet-remove')!;
      scriptCalibration();
      remove.click();
      remove.click();
      expect(localStorage.getItem(NET_KEY)).toBeNull();
      expect(workers[0].terminated).toBe(true);
      expect(toastText()).toContain('Your calibration was made with that network');
      app.bus.emit('command', { name: 'close-settings' });
      toastButton('Calibrate now')!.click();
      await until(() => overlays.modes.length === 2, 'the calibration that replaces the one made on the network');
      expect(overlays.eyeNets[1]).toBeNull();
    });
  });

  describe('webcam: the real-face model setting', () => {
    const scriptCalibration = (): void => {
      overlays.run = async (bus) => {
        bus.emit('calibration', { phase: 'start' });
        bus.emit('calibration', { phase: 'done', report: REPORT });
        return { model: calibratedModel({ trainedAt: 5000 }), report: REPORT };
      };
    };

    it('is off unless asked for: calibrations are built as before', async () => {
      scriptCalibration();
      await readWithWebcam(null);
      await until(() => overlays.modes.length === 1, 'the first calibration');
      expect(overlays.priors).toEqual([null]);
    });

    it('builds full calibrations on the shipped weights when on', async () => {
      scriptCalibration();
      await readWithWebcam(null, { settings: { realFaceModel: true } });
      await until(() => overlays.modes.length === 1, 'the first calibration');
      expect(overlays.modes).toEqual(['standard']);
      expect(overlays.priors[0]).toBe(REAL_FACE_PRIOR);
    });

    it('says that switching it changes nothing until the next full calibration, and offers one', async () => {
      await readWithWebcam(calibratedModel());
      expect(overlays.modes).toEqual([]);
      app.bus.emit('settings-patch', { realFaceModel: true });
      expect(toastText()).toContain('The real-face model is used from your next full calibration.');
      // Back to what the current calibration is: nothing left to say.
      app.bus.emit('settings-patch', { realFaceModel: false });
      expect(toastText()).not.toMatch(/real-face model/);

      app.bus.emit('settings-patch', { realFaceModel: true });
      scriptCalibration();
      toastButton('Calibrate now')!.click();
      await until(() => overlays.modes.length === 1, 'the calibration');
      expect(overlays.modes).toEqual(['standard']);
      expect(overlays.priors[0]).toBe(REAL_FACE_PRIOR);
    });

    it('says nothing in mouse mode', async () => {
      app.bus.emit('settings-patch', { realFaceModel: true });
      expect(toastText()).not.toMatch(/real-face model/);
    });
  });

  it('webcam: a camera that stops during a recalibration the reader asked for opens it again after the restart (regression: dropped, reading went on with the old one)', async () => {
    const { camera } = await readWithWebcam(calibratedModel());
    // The dots stay up until the overlay is cancelled (the reader is on them).
    let cancelled: (() => void) | null = null;
    overlays.run = () =>
      new Promise((resolve) => {
        cancelled = () => resolve(null);
      });
    vi.spyOn(CalibrationOverlay.prototype, 'cancel').mockImplementation(() => cancelled?.());
    app.bus.emit('command', { name: 'recalibrate' });
    await until(() => overlays.modes.length === 1, 'the recalibration');
    expect(overlays.modes).toEqual(['standard']);
    camera.end(new TrackerError('camera-in-use', 'The camera stopped sending video.'));
    await until(() => overlays.modes.length === 2, 'the calibration to open again after the restart');
    expect(overlays.modes).toEqual(['standard', 'standard']);
    expect(toastText()).toMatch(/calibration starts over/);
  });

  it('webcam: a camera that freezes in the middle of a calibration is restarted, and the calibration opens again (regression: stuck on the dots until Esc)', async () => {
    const realNow = performance.now.bind(performance);
    let skew = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() + skew);
    const { camera } = await readWithWebcam(calibratedModel());
    let cancelled: (() => void) | null = null;
    overlays.run = () =>
      new Promise((resolve) => {
        cancelled = () => resolve(null);
      });
    vi.spyOn(CalibrationOverlay.prototype, 'cancel').mockImplementation(() => cancelled?.());
    app.bus.emit('command', { name: 'recalibrate' });
    await until(() => overlays.modes.length === 1, 'the recalibration');
    camera.emit(webcamFrame());
    const before = camera.starts();
    skew += 6000; // six seconds without a frame: no 'ended' event, the camera just froze
    await until(() => camera.starts() === before + 1, 'the camera to be restarted', 4000);
    await until(() => overlays.modes.length === 2, 'the calibration to open again', 4000);
    expect(overlays.modes).toEqual(['standard', 'standard']);
  });

  it('webcam: a first calibration isn’t restarted while the tracker is still warming up (no frame has arrived yet)', async () => {
    const realNow = performance.now.bind(performance);
    let skew = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() + skew);
    overlays.run = () => new Promise(() => undefined); // the dots stay up
    const { camera } = await readWithWebcam(null);
    await until(() => overlays.modes.length === 1, 'the first calibration');
    const before = camera.starts();
    skew += 8000; // eight seconds and still no frame: the model is compiling, the camera is fine
    await sleep(1300); // a heartbeat or two
    expect(camera.starts()).toBe(before);
    expect(toastText()).not.toMatch(/camera stopped/i);
    expect(overlays.modes).toHaveLength(1);
  });

  it('webcam: a camera that keeps stopping a little over a minute apart is reported on the third stop (regression: restarted silently forever)', async () => {
    const realNow = performance.now.bind(performance);
    let skew = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() + skew);
    const { camera } = await readWithWebcam(calibratedModel());
    const before = camera.starts();
    for (let i = 1; i <= 2; i++) {
      skew += 61_000;
      camera.end(new TrackerError('camera-in-use', 'The camera stopped sending video.'));
      await until(() => camera.running() && camera.starts() === before + i, `restart ${i}`);
      expect(toastText()).not.toMatch(/camera stopped/i);
    }
    skew += 61_000;
    camera.end(new TrackerError('camera-in-use', 'The camera stopped sending video.'));
    await until(() => /It has stopped 3 times in 10 minutes/.test(toastText()), 'the camera-stopped toast');
    expect(camera.starts()).toBe(before + 2);
    expect(toastButton('Try again')).toBeTruthy();
    // Ten quiet minutes later a stop is restarted on its own again.
    toastButton('Try again')!.click();
    await until(() => camera.running() && camera.starts() === before + 3, 'Try again');
    skew += 11 * 60_000;
    camera.end(new TrackerError('camera-in-use', 'The camera stopped sending video.'));
    await until(() => camera.running() && camera.starts() === before + 4, 'the restart after a quiet spell');
  });

  it('webcam: after a camera switch, pages don\'t turn on their own until the reader recalibrates or keeps reading, and the pill says why', async () => {
    vi.spyOn(ReaderView.prototype, 'measureLayout').mockImplementation(() => layout(false));
    const turn = vi.spyOn(ScrollController.prototype, 'turnPage').mockResolvedValue(undefined);
    vi.spyOn(ScrollController.prototype, 'atEnd').mockReturnValue(false);
    let fire = false;
    vi.spyOn(PageEndDetector.prototype, 'update').mockImplementation(() => (fire ? PAGE_END : IDLE));
    const { camera, states } = await readWithWebcam(calibratedModel(), { deviceId: 'external-usb' });
    unplug(camera, 'built-in');
    await until(() => /A different camera/.test(toastText()), 'the choice');
    await until(() => states.at(-1)?.state === 'paused' && /isn’t the camera you calibrated with/.test(states.at(-1)?.detail ?? ''), 'the pill to say why');
    // The reader finishes a page: it waits.
    fire = true;
    camera.emit(webcamFrame());
    await sleep(50);
    expect(turn).not.toHaveBeenCalled();
    // The message was closed; P brings the choice back (and doesn't flip auto-scroll).
    document.querySelectorAll('.gr-toast').forEach((t) => t.remove());
    pressKey('p');
    await until(() => /A different camera/.test(toastText()), 'the choice again');
    expect(JSON.parse(localStorage.getItem('gazeReader.settings.v1')!).autoScroll).not.toBe(false);
    // Keep reading on the old calibration: pages turn again…
    liveToastButton('Keep reading')!.click();
    camera.emit(webcamFrame());
    await until(() => turn.mock.calls.length > 0, 'a page turn');
    await until(() => states.at(-1)?.state !== 'paused', 'the pill to stop saying paused');
    // …and the same camera after a later restart doesn't ask again.
    fire = false;
    const realNow = performance.now.bind(performance);
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() + 3_600_000);
    unplug(camera, 'built-in');
    await until(() => camera.running() && camera.subscribers() >= 2, 'the restart');
    await sleep(100);
    expect(toastText()).not.toMatch(/A different camera/);
  });

  it('webcam: says when the line tracker has been unsure of the line for a while, and once how to turn the page meanwhile', { timeout: 20_000 }, async () => {
    vi.spyOn(ReaderView.prototype, 'measureLayout').mockImplementation(() => layout(false));
    const push = vi.spyOn(LineConfidenceWatch.prototype, 'push');
    const reset = vi.spyOn(LineConfidenceWatch.prototype, 'reset');
    let unsure = false;
    vi.spyOn(LineConfidenceWatch.prototype, 'unsure', 'get').mockImplementation(() => unsure);
    const { camera, states } = await readWithWebcam(calibratedModel());
    expect(reset).toHaveBeenCalled(); // opening the book started the reading layer over
    const frames = setInterval(() => camera.emit(webcamFrame()), 33);
    try {
      // Every fixation's line estimate reaches the watch (a steady gaze ends one every 600 ms).
      await until(() => push.mock.calls.length > 0, 'a fixation to reach the watch', 5000);
      expect(states.at(-1)?.state).toBe('tracking');
      unsure = true;
      await until(() => states.at(-1)?.state === 'unsure', 'the pill to say unsure');
      expect(document.querySelector('.gr-pill__label')!.textContent).toBe('Unsure of your line');
      await until(() => /Not sure which line you’re on/.test(toastText()), 'the hint');
      expect(toastText()).toMatch(/press Space/);
      // Sure again, then unsure again: the pill follows, and the hint isn't repeated.
      document.querySelectorAll('.gr-toast').forEach((t) => t.remove());
      unsure = false;
      await until(() => states.at(-1)?.state === 'tracking', 'the pill to clear');
      unsure = true;
      await until(() => states.at(-1)?.state === 'unsure', 'unsure again');
      await sleep(300);
      expect(toastText()).not.toMatch(/Not sure which line/);
      // Paused, the pill says so instead: no page is waiting on the line.
      pressKey('p');
      await until(() => states.at(-1)?.state === 'paused', 'the pause');
    } finally {
      clearInterval(frames);
    }
  });

  it('webcam: a denied camera explains how to allow it and offers the mouse and the demo, without retrying', async () => {
    saved.model = calibratedModel();
    const camera = stubCamera();
    camera.failStarts(new TrackerError('camera-denied'));
    app.destroy();
    localStorage.setItem('gazeReader.settings.v1', JSON.stringify({ gazeSource: 'webcam', buddyEnabled: false }));
    root = document.createElement('div');
    document.body.appendChild(root);
    app = new AppController(root);
    await app.start();
    const seen = record(app, 'tracking-state');
    await openPastedText();
    await until(() => /Camera access is blocked/.test(toastText()), 'the blocked-camera toast');
    expect(toastText()).toMatch(/Allow the camera for this site/);
    expect(liveToastButton('Try again')).toBeUndefined();
    expect(toastButton('Use my mouse')).toBeTruthy();
    expect(toastButton('Watch a demo')).toBeTruthy();
    await sleep(300);
    expect(camera.starts()).toBe(1);
    expect(camera.running()).toBe(false);
    expect(seen.at(-1)?.state).toBe('error');
  });

  it('webcam: offline (the face model fails to load): says so, leaves the camera off, and Try again recovers', async () => {
    saved.model = calibratedModel();
    const camera = stubCamera();
    camera.failStarts(new TrackerError('model-load-failed'));
    app.destroy();
    localStorage.setItem('gazeReader.settings.v1', JSON.stringify({ gazeSource: 'webcam', buddyEnabled: false }));
    root = document.createElement('div');
    document.body.appendChild(root);
    app = new AppController(root);
    await app.start();
    await openPastedText();
    await until(() => /Couldn.t load the face model/.test(toastText()), 'the model toast');
    expect(toastText()).toMatch(/Check your connection/);
    expect(camera.running()).toBe(false);
    toastButton('Try again')!.click();
    await until(() => camera.running() && camera.subscribers() >= 2, 'the webcam to run after Try again');
  });

  it('webcam: without WebAssembly the face model can\'t run: says so, with no pointless retry', async () => {
    vi.stubGlobal('WebAssembly', undefined);
    saved.model = calibratedModel();
    const camera = stubCamera();
    camera.failStarts(new TrackerError('model-load-failed', "Couldn't load the face-tracking runtime."));
    app.destroy();
    localStorage.setItem('gazeReader.settings.v1', JSON.stringify({ gazeSource: 'webcam', buddyEnabled: false }));
    root = document.createElement('div');
    document.body.appendChild(root);
    app = new AppController(root);
    await app.start();
    await openPastedText();
    await until(() => /can.t run the face tracker/.test(toastText()), 'the unsupported-browser toast');
    expect(toastText()).not.toMatch(/connection/);
    expect(liveToastButton('Try again')).toBeUndefined();
    expect(toastButton('Use my mouse')).toBeTruthy();
  });

  it('webcam: WebAssembly there but blocked (a CSP without wasm-unsafe-eval, a policy): says the browser can\'t run it, not the network (regression)', async () => {
    const real = WebAssembly;
    vi.stubGlobal('WebAssembly', {
      ...real,
      Module: class {
        constructor() {
          throw new real.CompileError('Refused to compile or instantiate WebAssembly module');
        }
      },
    });
    saved.model = calibratedModel();
    const camera = stubCamera();
    camera.failStarts(new TrackerError('model-load-failed', "Couldn't load the face-tracking runtime."));
    app.destroy();
    localStorage.setItem('gazeReader.settings.v1', JSON.stringify({ gazeSource: 'webcam', buddyEnabled: false }));
    root = document.createElement('div');
    document.body.appendChild(root);
    app = new AppController(root);
    await app.start();
    await openPastedText();
    await until(() => /can.t run the face tracker/.test(toastText()), 'the unsupported-browser toast');
    expect(toastText()).not.toMatch(/connection/);
    expect(liveToastButton('Try again')).toBeUndefined();
  });

  it('webcam: a camera too slow to follow the lines says why pages don\'t turn, once', async () => {
    const realNow = performance.now.bind(performance);
    let skew = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() + skew);
    const { camera } = await readWithWebcam(calibratedModel());
    camera.state.fps = 3;
    for (let i = 0; i < 4; i++) {
      skew += 2000;
      camera.emit(webcamFrame()); // frames still come, a few a second
      await sleep(300);
    }
    await until(() => /The camera is running slowly/.test(toastText()), 'the slow-camera toast');
    expect(toastText()).toMatch(/About 3 pictures a second/);
    expect(camera.running()).toBe(true);
  });

  it('webcam: the slow-camera message covers every rate too slow to follow the lines, and comes back after the camera recovered (regression: silent at 5–7 a second, then shown once a visit)', { timeout: 20_000 }, async () => {
    const realNow = performance.now.bind(performance);
    let skew = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() + skew);
    const show = vi.spyOn(Toaster.prototype, 'show');
    const shown = (): number => show.mock.calls.filter(([o]) => o.id === 'slow-camera').length;
    const { camera } = await readWithWebcam(calibratedModel());
    const run = async (fps: number, ms: number): Promise<void> => {
      camera.state.fps = fps;
      for (let left = ms; left > 0; left -= 2000) {
        skew += 2000;
        camera.emit(webcamFrame()); // frames keep coming, only slowly
        await sleep(300);
      }
    };
    // 6 a second: fixations can't form (the page-end detector holds every turn), so the reader is told.
    await run(6, 8000);
    await until(() => shown() === 1, 'the slow-camera message at 6 fps');
    expect(toastText()).toMatch(/About 6 pictures a second/);
    // Still slow, or slow again soon: not repeated.
    await run(6, 8000);
    await run(30, 4000);
    await run(6, 8000);
    expect(shown()).toBe(1);
    // Fast for a while, then slow again 10 minutes on: said again.
    await run(30, 4000);
    skew += 10 * 60_000;
    await run(4, 8000);
    await until(() => shown() === 2, 'the slow-camera message again');
  });

  it('starts the page-end cooldown when a book opens and after a calibration (regression: a first look at the phone turned page 1)', async () => {
    const cooldown = vi.spyOn(PageEndDetector.prototype, 'notifyScrolled');
    await readWithWebcam(calibratedModel());
    expect(cooldown).toHaveBeenCalled(); // the book opened: the reading layer started over
    const n = cooldown.mock.calls.length;
    overlays.run = async (bus) => {
      bus.emit('calibration', { phase: 'start' });
      bus.emit('calibration', { phase: 'done', report: REPORT });
      return { model: { ...calibratedModel({ trainedAt: 3000 }), toJSON: () => ({ version: 1, kind: 'gr-ridge-poly2-iris5', wx: [2], wy: [3] }) }, report: REPORT };
    };
    app.bus.emit('command', { name: 'recalibrate' });
    await until(() => cooldown.mock.calls.length > n, 'the cooldown after the calibration');
  });

  it('webcam: reports the light every second; a changed light re-learns the reading offset and offers a touch-up at a pause', async () => {
    let next: LightingWatchUpdate | null = null;
    const tick = vi.spyOn(LightingWatch.prototype, 'tick').mockImplementation(() => {
      const u = next;
      next = null;
      return u;
    });
    const reference = vi.spyOn(LightingWatch.prototype, 'setReference');
    vi.spyOn(GuidanceGate.prototype, 'mayOffer').mockReturnValue(true);
    vi.spyOn(GuidanceGate.prototype, 'isPause').mockReturnValue(true);
    const relearn = vi.spyOn(LineTracker.prototype, 'appearanceChangedAt');
    const { camera } = await readWithWebcam(calibratedModel());
    expect(reference).toHaveBeenCalledWith(SIGNATURE); // the calibration's light is the reference
    const states = record(app, 'lighting-state');
    const changes = record(app, 'appearance-changed');
    const says = record(app, 'buddy-say');
    await until(() => tick.mock.calls.length > 0, 'the lighting watch to tick');
    for (let i = 0; i < 3; i++) camera.emit(webcamFrame());

    const changedAt = performance.now() - 4000;
    const z = { sclera: 1.3, backlight: 0, side: 0, shade: 0, glare: 0.5, range: 0 };
    next = {
      state: { flags: ['glare'], distance: 1.4, changedSinceCalibration: true, dominant: 'sclera' },
      comparison: { distance: 1.4, dominant: 'sclera', z },
      transition: 'changed',
      changedAt,
    };
    await until(() => changes.length > 0, 'the appearance change');
    expect(changes[0]).toMatchObject({ t: changedAt, reason: 'lighting' });
    expect(relearn).toHaveBeenCalledWith(changedAt);
    expect(states.at(-1)).toMatchObject({ flags: ['glare'], changedSinceCalibration: true, dominant: 'sclera' });
    await until(() => /The light changed/.test(toastText()), 'the touch-up offer');
    expect(toastText()).toMatch(/A quick 5-dot refresh keeps page turns accurate/);
    expect(says.some((s) => /light/i.test(s.text))).toBe(true);

    // The same change seen again (the eyelids, a moment later) is not re-learned twice.
    next = { state: states.at(-1)!, comparison: null, transition: 'changed', changedAt: changedAt + 1000 };
    await until(() => next === null, 'another tick');
    await sleep(50);
    expect(changes).toHaveLength(1);

    // Changed again while already changed (a lamp, then the overhead light off): the bias moved
    // again, so the offset is re-learned once more.
    const againAt = changedAt + 20_000;
    next = { state: states.at(-1)!, comparison: null, transition: 'changed-again', changedAt: againAt };
    await until(() => changes.length > 1, 'the second appearance change');
    expect(changes[1]).toMatchObject({ t: againAt, reason: 'lighting' });
    expect(changes[1]!.detail).toMatch(/again/);
    expect(relearn).toHaveBeenCalledWith(againAt);

    // "Refresh now" runs the quick 5-dot refresh.
    overlays.run = async (bus) => {
      bus.emit('calibration', { phase: 'start' });
      bus.emit('calibration', { phase: 'cancelled' });
      return null;
    };
    toastButton('Refresh now')!.click();
    await until(() => overlays.modes.length > 0, 'the touch-up');
    expect(overlays.modes).toEqual(['quick']);
  });

  it('webcam: the eyelid monitor sees the lid-free gaze height, and a lid change re-learns the offset once', async () => {
    const update = vi.spyOn(AppearanceMonitor.prototype, 'update');
    const baseline = vi.spyOn(AppearanceMonitor.prototype, 'setBaseline');
    const { camera } = await readWithWebcam(calibratedModel());
    expect(baseline).toHaveBeenCalledWith(null, SIGNATURE.pitch);
    const changes = record(app, 'appearance-changed');
    camera.emit(webcamFrame());
    expect(update).toHaveBeenLastCalledWith(expect.objectContaining({ gazeYNorm: 400 / window.innerHeight, quality: 0.9 }));
    update.mockImplementationOnce((input) => ({
      t: input.t - 2000,
      reason: 'lids',
      detail: 'narrower',
      detectedAt: input.t,
      direction: 'narrower',
      channel: 'openness',
      z: -4.2,
      squintZ: null,
      relativeShift: -0.1,
    }));
    camera.emit(webcamFrame());
    expect(changes).toHaveLength(1);
    expect(changes[0]!.reason).toBe('lids');
    expect(changes[0]!.detail).toMatch(/narrower/);
  });

  it('webcam: head gestures page forward and back and pause, when switched on (and say what they understood)', async () => {
    const turn = vi.spyOn(ScrollController.prototype, 'turnPage').mockResolvedValue(undefined);
    const back = vi.spyOn(ScrollController.prototype, 'pageBack').mockResolvedValue(undefined);
    vi.spyOn(ScrollController.prototype, 'atEnd').mockReturnValue(false);
    const { camera } = await readWithWebcam(calibratedModel(), { settings: { headGestures: true } });
    const settings = record(app, 'settings-changed');
    let t = performance.now();
    /** The reader's head over `ms`: yaw (radians; > 0 is the reader's left) and eyebrows as functions of the time since the start. */
    const watch = (ms: number, yaw: (at: number) => number = () => 0, brows: (at: number) => number = () => 0.08): void => {
      for (let at = 0; at < ms; at += 33) {
        const f = webcamFrame();
        camera.emit({ ...f, t: t + at, features: { ...f.features!, headPose: { ...f.features!.headPose, yaw: yaw(at) }, browRaise: brows(at) } });
      }
      t += ms;
    };
    const flick = (amp: number) => (at: number): number => (at < 400 || at > 850 ? 0 : amp * Math.sin((Math.PI * (at - 400)) / 450) ** 2);

    watch(1500, flick(-0.35)); // a quick turn to the reader's right, and back
    expect(turn).toHaveBeenCalledTimes(1);
    expect(toastText()).toContain('Head turn: next page');
    await new Promise((resolve) => setTimeout(resolve, 0)); // the (mocked) turn lands
    watch(1500, flick(0.35));
    expect(back).toHaveBeenCalledTimes(1);
    expect(toastText()).toContain('Head turn: previous page');

    watch(1500, undefined, (at) => (at > 300 && at < 1200 ? 0.6 : 0.08)); // eyebrows up for a moment
    expect(settings.at(-1)?.settings.autoScroll).toBe(false);
    expect(toastText()).toContain('Eyebrows: page turning paused');
    watch(1500, undefined, (at) => (at > 300 && at < 1200 ? 0.6 : 0.08)); // and again: gestures keep working while paused
    expect(settings.at(-1)?.settings.autoScroll).toBe(true);
    expect(toastText()).toContain('Eyebrows: page turning resumed');

    // Under a dialog nothing happens behind it.
    pressKey('s');
    watch(1500, flick(-0.35));
    expect(turn).toHaveBeenCalledTimes(1);
  });

  it('webcam: raised eyebrows while turning is held after a camera switch bring the choice back, and don’t say "resumed" (regression)', async () => {
    const { camera } = await readWithWebcam(calibratedModel(), { deviceId: 'external-usb', settings: { headGestures: true } });
    unplug(camera, 'built-in');
    await until(() => /A different camera/.test(toastText()), 'the choice');
    document.querySelectorAll('.gr-toast').forEach((el) => el.remove());
    const t = performance.now();
    for (let at = 0; at < 1500; at += 33) {
      const f = webcamFrame();
      camera.emit({ ...f, t: t + at, features: { ...f.features!, browRaise: at > 300 && at < 1200 ? 0.6 : 0.08 } });
    }
    expect(toastText()).toContain('A different camera');
    expect(toastText()).not.toContain('Eyebrows');
  });

  it('webcam: head gestures are off unless the reader switches them on', async () => {
    const turn = vi.spyOn(ScrollController.prototype, 'turnPage').mockResolvedValue(undefined);
    vi.spyOn(ScrollController.prototype, 'atEnd').mockReturnValue(false);
    const { camera } = await readWithWebcam(calibratedModel());
    const settings = record(app, 'settings-changed');
    const t = performance.now();
    for (let at = 0; at < 1500; at += 33) {
      const f = webcamFrame();
      const yaw = at < 400 || at > 850 ? 0 : -0.35 * Math.sin((Math.PI * (at - 400)) / 450) ** 2;
      camera.emit({ ...f, t: t + at, features: { ...f.features!, headPose: { ...f.features!.headPose, yaw }, browRaise: at > 900 ? 0.7 : 0.08 } });
    }
    expect(turn).not.toHaveBeenCalled();
    expect(settings).toEqual([]);
    expect(toastText()).not.toContain('Head turn');
  });

  it('keeps the learned drift when a book is reopened with the same source, and re-learns it for another', async () => {
    const reset = vi.spyOn(LineTracker.prototype, 'reset');
    const relearn = vi.spyOn(LineTracker.prototype, 'appearanceChangedAt');
    await openPastedText();
    expect(reset.mock.calls.at(-1)).toEqual([{}]); // first book: start from "calibration is about right"
    app.bus.emit('command', { name: 'open-library' });
    await until(() => document.documentElement.dataset.screen === 'library', 'the library');
    await openPastedText();
    expect(reset.mock.calls.at(-1)).toEqual([{ keepDrift: true }]);
    // Switching to the demo mid-book: the mouse's offset doesn't apply to it.
    const before = relearn.mock.calls.length;
    app.bus.emit('settings-patch', { gazeSource: 'simulated' });
    await until(() => relearn.mock.calls.length > before, 'the offset to be re-learned');
  });

  it('A runs the accuracy check on the webcam and sums up the result; elsewhere it explains', async () => {
    await openPastedText();
    expect(pressKey('a').defaultPrevented).toBe(true);
    expect(toastText()).toMatch(/accuracy check is for eye tracking/);
    expect(overlays.modes).toEqual([]);

    await readWithWebcam(calibratedModel());
    const says = record(app, 'buddy-say');
    overlays.check = {
      mode: 'check',
      before: { meanErrorPx: 104, offsetXPx: 4, offsetYPx: 2.5 * 42, offsetYLines: 2.5, targets: 5 },
      after: { meanErrorPx: 30, offsetXPx: 0, offsetYPx: 2, offsetYLines: 0.05, targets: 5 },
      applied: false,
      lighting: SIGNATURE,
      lightingChange: { distance: 1.6, changed: true, dominant: 'sclera', text: 'your eyes are more brightly lit' },
    };
    overlays.run = async (bus) => {
      bus.emit('calibration', { phase: 'start' });
      bus.emit('calibration', { phase: 'done' });
      return null; // "Done": the model is unchanged
    };
    pressKey('a');
    await until(() => /Tracking has drifted/.test(toastText()), 'the check result');
    expect(overlays.modes).toEqual(['check']);
    // The overlay's words and rounding ("about 3 lines low" for 2.5), not a second opinion.
    expect(toastText()).toMatch(
      /Tracking reads about 3 lines low\. A quick 5-dot refresh re-centres it\. The light has changed since calibration: your eyes are more brightly lit\./,
    );
    expect(toastButton('Refresh now')).toBeDefined();
    expect(says.some((s) => /lines off|5-dot refresh/.test(s.text))).toBe(true);
    // Tracking goes on with the same model.
    await until(() => document.querySelector('.gr-pill')!.getAttribute('aria-label')!.includes('Camera on'), 'tracking again');
  });

  it('an applied accuracy-check correction keeps the line and re-learns the offset (no fresh start)', async () => {
    await readWithWebcam(calibratedModel());
    const reset = vi.spyOn(LineTracker.prototype, 'reset');
    const changes = record(app, 'appearance-changed');
    const refined = calibratedModel({ trainedAt: 2000, adjustOy: -105 });
    overlays.check = {
      mode: 'check',
      before: { meanErrorPx: 110, offsetXPx: 4, offsetYPx: 105, offsetYLines: 2.5, targets: 5 },
      after: null,
      applied: true,
      lighting: SIGNATURE,
      lightingChange: null,
    };
    overlays.run = async (bus) => {
      bus.emit('calibration', { phase: 'start' });
      bus.emit('calibration', { phase: 'done', report: REPORT });
      return { model: refined, report: REPORT, check: overlays.check! };
    };
    pressKey('a');
    await until(() => changes.some((c) => c.reason === 'refresh'), 'the refresh to reach the reading layer');
    await until(() => /Tracking corrected/.test(toastText()), 'the result');
    expect(toastText()).toMatch(/Tracking read about 3 lines low\. That’s fixed now\./);
    expect(reset).not.toHaveBeenCalled();
    expect(JSON.parse(localStorage.getItem('gazeReader.calibration.v1')!)).toMatchObject({ adjust: { oy: -105 } });
    // A full calibration, by contrast, starts the line tracker over.
    overlays.check = null;
    overlays.run = async (bus) => {
      bus.emit('calibration', { phase: 'start' });
      bus.emit('calibration', { phase: 'done', report: REPORT });
      return { model: { ...calibratedModel({ trainedAt: 3000 }), toJSON: () => ({ version: 1, kind: 'gr-ridge-poly2-iris5', wx: [2], wy: [3] }) }, report: REPORT };
    };
    app.bus.emit('command', { name: 'recalibrate' });
    await until(() => reset.mock.calls.length > 0, 'a fresh start');
    // Under the light it was just calibrated in: no uniform share in the drift prior.
    expect(reset.mock.calls.at(-1)).toEqual([{ calibrated: true }]);
  });

  it('asks before redoing a previous tracker’s calibration, and explains it once (regression: a minute of dots, unannounced, over the toast)', async () => {
    localStorage.setItem('gazeReader.calibration.v1', JSON.stringify({ version: 1, kind: 'gr-ridge-poly2', featureLength: 27 }));
    overlays.run = async (bus) => {
      bus.emit('calibration', { phase: 'start' });
      bus.emit('calibration', { phase: 'cancelled' });
      return null;
    };
    await readWithWebcam(null, { open: false }); // Dewey hidden: the toast is all the reader sees
    const cameraStart = vi.mocked(CameraFeatureSource.prototype.start);
    const says = record(app, 'buddy-say');
    await openPastedText();
    await until(() => /Please recalibrate once/.test(toastText()), 'the explanation');
    expect(toastText()).toMatch(/copes better with changing light/);
    await sleep(100);
    expect(overlays.modes).toEqual([]); // no calibration behind the reader's back…
    expect(cameraStart).not.toHaveBeenCalled(); // …and no camera switched on for nothing
    expect(says.filter((s) => /handle changing light better/.test(s.text))).toHaveLength(1);

    // "Calibrate" starts the full calibration at once, without explaining again.
    toastButton('Calibrate')!.click();
    await until(() => overlays.modes.length > 0, 'the calibration');
    expect(overlays.modes).toEqual(['standard']);
    expect(says.filter((s) => /handle changing light better/.test(s.text))).toHaveLength(1);
    // Cancelled: the reason is still given.
    await until(() => /Please recalibrate once/.test(toastText()), 'the not-calibrated toast');

    // Next visit: calibrating is still needed and starts right away; the explanation isn't repeated.
    await readWithWebcam(null, { open: false });
    const again = record(app, 'buddy-say');
    await openPastedText();
    await until(() => overlays.modes.length > 1, 'the second calibration');
    await sleep(50);
    expect(again.filter((s) => /handle changing light better/.test(s.text))).toHaveLength(0);
  });

  it('webcam: a light change while the book is settling in is offered once the gate opens, once per change (regression: dropped for the session)', async () => {
    const realNow = performance.now.bind(performance);
    let offset = 0;
    vi.spyOn(performance, 'now').mockImplementation(() => realNow() + offset);
    let changed = false;
    let transition: LightingWatchUpdate['transition'] = null;
    vi.spyOn(LightingWatch.prototype, 'tick').mockImplementation(() => {
      const t = transition;
      transition = null;
      return {
        state: { flags: [], distance: changed ? 1.4 : 0.2, changedSinceCalibration: changed, dominant: changed ? 'sclera' : null },
        comparison: null,
        transition: t,
        changedAt: t === 'changed' ? performance.now() - 4000 : null,
      };
    });
    const mayOffer = vi.spyOn(GuidanceGate.prototype, 'mayOffer'); // the real gate, watched
    const { camera } = await readWithWebcam(calibratedModel());
    const offers = (): number => (/The light changed/.test(toastText()) ? 1 : 0);

    // +10 s after opening the book the light is judged changed: too early (the book settles for 20 s).
    // (The camera sends a frame whenever the clock jumps, as a running camera would: else it froze.)
    offset += 10_000;
    camera.emit(webcamFrame());
    changed = true;
    transition = 'changed';
    await until(() => mayOffer.mock.results.some((r) => r.value === false), 'the gate to hold the offer back');
    await sleep(600);
    expect(offers()).toBe(0);

    // +21 s: the first pause (there's no reading at all here) brings the offer.
    offset += 11_000;
    camera.emit(webcamFrame());
    await until(() => offers() === 1, 'the offer');
    expect(toastText()).toMatch(/A quick 5-dot refresh keeps page turns accurate/);
    toastButton('Not now')!.click();
    await until(() => offers() === 0, 'the offer to go');

    // Snooze and interval over, same light: that change has had its offer.
    offset += 31 * 60_000;
    camera.emit(webcamFrame());
    const asked = mayOffer.mock.calls.length;
    await sleep(800);
    expect(offers()).toBe(0);
    expect(mayOffer.mock.calls.length).toBe(asked); // not even requested

    // The light goes back, then changes again: a new change, a new offer.
    changed = false;
    transition = 'restored';
    await sleep(400);
    changed = true;
    transition = 'changed';
    await until(() => offers() === 1, 'the second offer');
  });

  it('webcam: light coaching reaches a reader who set Dewey to quiet, as a message (regression: silently lost)', async () => {
    vi.spyOn(LightingWatch.prototype, 'tick').mockImplementation(() => ({
      state: { flags: ['backlit'], distance: 0.2, changedSinceCalibration: false, dominant: null },
      comparison: null,
      transition: null,
      changedAt: null,
    }));
    vi.spyOn(SustainedFlags.prototype, 'update').mockImplementation((_t, flags) => [...flags]);
    vi.spyOn(GuidanceGate.prototype, 'isPause').mockReturnValue(true);
    const backlit = /bright light behind you/;
    for (const [buddyChattiness, viaDewey] of [
      ['quiet', false],
      ['normal', true],
    ] as const) {
      await readWithWebcam(calibratedModel(), { settings: { buddyEnabled: true, buddyChattiness } });
      const says = record(app, 'buddy-say');
      if (viaDewey) {
        await until(() => says.some((s) => backlit.test(s.text)), 'Dewey’s line');
        expect(toastText()).not.toMatch(backlit);
      } else {
        await until(() => backlit.test(toastText()), 'the message');
        expect(says.some((s) => backlit.test(s.text))).toBe(false);
      }
    }
  });

  it('runs the accuracy test from Settings: a full calibration first, then the rounds, and reading goes on after', async () => {
    const runTest = (): void => {
      app.bus.emit('command', { name: 'open-settings' });
      document.querySelector<HTMLButtonElement>('.gr-settings__acctest')!.click();
    };
    await openPastedText();
    runTest();
    expect(toastText()).toMatch(/accuracy test is for eye tracking/);
    expect(overlays.modes).toEqual([]);

    const { camera } = await readWithWebcam(calibratedModel());
    // The reader backs out of the calibration: no test without one.
    overlays.run = () => Promise.resolve(null);
    runTest();
    await until(() => /needs a finished calibration/.test(toastText()), 'the explanation');
    expect(overlays.modes).toEqual(['standard']);
    expect(document.querySelector('.gr-acc')).toBeNull();

    // A finished calibration: the rounds follow on its frames.
    const fresh = calibratedModel({ trainedAt: 5000 });
    const json = fresh.toJSON();
    const features = webcamFrame().features!;
    overlays.frames = {
      targets: [{ t: performance.now(), target: { x: 300, y: 200 }, features }],
      head: [],
      viewport: { width: window.innerWidth, height: window.innerHeight },
      maxBlink: 0.85,
    };
    overlays.run = async (bus) => {
      bus.emit('calibration', { phase: 'start' });
      bus.emit('calibration', { phase: 'done', report: REPORT });
      return { model: { ...fresh, toJSON: () => ({ ...json, bx: 7 }) }, report: REPORT };
    };
    runTest();
    await until(() => document.querySelector('.gr-acc') !== null, 'the accuracy test');
    expect(overlays.modes).toEqual(['standard', 'standard']);
    expect(document.querySelector('.gr-acc-title')!.textContent).toBe('Accuracy test');
    const notNow = [...document.querySelectorAll<HTMLButtonElement>('.gr-acc button')].find((b) => b.textContent === 'Not now')!;
    notNow.click();
    await until(() => document.querySelector('.gr-acc') === null, 'the test to close');
    await until(() => camera.running() && document.querySelector('.gr-pill')!.getAttribute('aria-label')!.includes('Camera on'), 'tracking again');
  });

  it('records tracking diagnostics from Settings and saves them as a JSON file (numbers only)', async () => {
    let blob: Blob | null = null;
    Object.defineProperty(URL, 'createObjectURL', {
      configurable: true,
      value: (b: Blob) => {
        blob = b;
        return 'blob:test';
      },
    });
    Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: () => undefined });
    const click = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined);
    await openPastedText();
    const gaze = record(app, 'gaze');
    app.bus.emit('command', { name: 'open-settings' });
    const recordBtn = document.querySelector<HTMLButtonElement>('.gr-settings__record')!;
    recordBtn.click();
    expect(document.querySelector<HTMLElement>('.gr-rec-chip')!.hidden).toBe(false);
    app.bus.emit('command', { name: 'close-settings' });
    for (let i = 0; i < 6; i++) {
      moveMouse(300 + 20 * i, 200);
      await sleep(40);
    }
    await until(() => gaze.length > 3, 'gaze samples');
    app.bus.emit('command', { name: 'open-settings' });
    recordBtn.click(); // stop and download
    expect(click).toHaveBeenCalledTimes(1);
    expect(blob).not.toBeNull();
    const rec = parseRecording(JSON.parse(await blob!.text()) as unknown)!;
    expect(rec).not.toBeNull();
    expect(rec.stoppedBy).toBe('user');
    expect(rec.settings.gazeSource).toBe('mouse');
    expect(rec.inputs.some((e) => e.k === 'gaze' && e.src === 'mouse' && e.fed === 1)).toBe(true);
    expect(rec.inputs.some((e) => e.k === 'gaze' && e.fed === 0)).toBe(true); // while Settings was open
    expect(rec.inputs.some((e) => e.k === 'layout')).toBe(true);
    expect(rec.environment.userAgent.length).toBeGreaterThan(0);
    expect(document.querySelector<HTMLElement>('.gr-rec-chip')!.hidden).toBe(true);
    expect(toastText()).toMatch(/Diagnostics saved/);
    Reflect.deleteProperty(URL, 'createObjectURL');
    Reflect.deleteProperty(URL, 'revokeObjectURL');
  });
});
