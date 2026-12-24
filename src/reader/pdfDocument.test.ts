// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { openOcrSession } from './ocr';
import { openPdfDocument, parsePdf, takePdfSource } from './pdf';

// pdf.js itself needs a newer JavaScript runtime than these tests run on, so a stand-in opens the
// "file". It has the parts that matter here: pages that load and draw when the test says so.

interface FakeDrawing {
  page: number;
  finish(): void;
}

const fake = vi.hoisted(() => ({
  pages: [] as { userUnit: number; items: { str: string; transform: number[]; width: number }[] }[],
  drawings: [] as FakeDrawing[],
  /** Set: getPage waits for it. */
  gate: null as Promise<void> | null,
  /** Drawings finish by themselves. */
  autoFinish: false,
  destroyed: 0,
}));

vi.mock('pdfjs-dist', () => {
  const page = (n: number): unknown => {
    const { userUnit, items } = fake.pages[n - 1]!;
    return {
      // As in pdf.js: `scale` is the one asked for, and the size and the transform have the user unit in them.
      getViewport: ({ scale }: { scale: number }) => {
        const s = scale * userUnit;
        return { scale, userUnit, width: 600 * s, height: 800 * s, transform: [s, 0, 0, -s, 0, 800 * s] };
      },
      getTextContent: () => Promise.resolve({ items }),
      render: () => {
        let cancel = (): void => undefined;
        const promise = new Promise<void>((resolve, reject) => {
          cancel = () => reject(Object.assign(new Error('cancelled'), { name: 'RenderingCancelledException' }));
          fake.drawings.push({ page: n, finish: resolve });
          if (fake.autoFinish) resolve();
        });
        return { promise, cancel };
      },
      cleanup: () => true,
    };
  };
  return {
    GlobalWorkerOptions: {},
    AnnotationMode: { DISABLE: 0 },
    Util: {
      transform: (a: number[], b: number[]) => [
        a[0]! * b[0]! + a[2]! * b[1]!,
        a[1]! * b[0]! + a[3]! * b[1]!,
        a[0]! * b[2]! + a[2]! * b[3]!,
        a[1]! * b[2]! + a[3]! * b[3]!,
        a[0]! * b[4]! + a[2]! * b[5]! + a[4]!,
        a[1]! * b[4]! + a[3]! * b[5]! + a[5]!,
      ],
    },
    getDocument: () => ({
      promise: Promise.resolve({
        numPages: fake.pages.length,
        getPage: async (n: number) => {
          await fake.gate;
          return page(n);
        },
        getMetadata: () => Promise.resolve(null),
      }),
      destroy: () => {
        fake.destroyed++;
        return Promise.resolve();
      },
    }),
  };
});

/** As in tesseract.js: a job whose worker is terminated never settles. */
const recognizing = vi.hoisted(() => ({ jobs: 0 }));
vi.mock('tesseract.js', () => ({
  createWorker: () =>
    Promise.resolve({
      recognize: () => {
        recognizing.jobs++;
        return new Promise(() => undefined);
      },
      terminate: () => Promise.resolve(),
    }),
}));

const settle = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

beforeEach(() => {
  fake.pages = Array.from({ length: 3 }, () => ({ userUnit: 1, items: [] }));
  fake.drawings = [];
  fake.gate = null;
  fake.autoFinish = false;
  fake.destroyed = 0;
  recognizing.jobs = 0;
});

describe('openPdfDocument', () => {
  const emptyCanvas = (): HTMLCanvasElement => {
    const canvas = document.createElement('canvas');
    canvas.width = 0;
    canvas.height = 0;
    return canvas;
  };

  it('draws a page at the asked width', async () => {
    const pdf = await openPdfDocument(new ArrayBuffer(8));
    const canvas = emptyCanvas();
    const drawn = pdf.render(1, canvas, 300, 2);
    await settle();
    fake.drawings[0]!.finish();
    await expect(drawn).resolves.toBe(true);
    expect(fake.drawings.map((d) => d.page)).toEqual([2]);
    expect([canvas.width, canvas.height]).toEqual([600, 800]);
  });

  it('never touches the canvas of a page cancelled while it was still loading (regression: it was drawn anyway)', async () => {
    const pdf = await openPdfDocument(new ArrayBuffer(8));
    const canvas = emptyCanvas();
    let load = (): void => undefined;
    fake.gate = new Promise((resolve) => (load = resolve));
    fake.autoFinish = true;
    const drawn = pdf.render(0, canvas, 600, 1);
    pdf.cancel(canvas);
    load();
    await expect(drawn).resolves.toBe(false);
    expect(fake.drawings).toHaveLength(0);
    expect([canvas.width, canvas.height]).toEqual([0, 0]);
  });

  it('gives a canvas to the newest of two drawings that overlap', async () => {
    const pdf = await openPdfDocument(new ArrayBuffer(8));
    const canvas = emptyCanvas();
    fake.autoFinish = true;
    const first = pdf.render(0, canvas, 600, 1);
    const second = pdf.render(1, canvas, 300, 1);
    await expect(first).resolves.toBe(false);
    await expect(second).resolves.toBe(true);
    expect(fake.drawings.map((d) => d.page)).toEqual([2]);
    expect(canvas.width).toBe(300);
  });

  it('says a drawing was cancelled also when it had just finished', async () => {
    const pdf = await openPdfDocument(new ArrayBuffer(8));
    const canvas = emptyCanvas();
    const drawn = pdf.render(0, canvas, 600, 1);
    await settle();
    fake.drawings[0]!.finish();
    pdf.cancel(canvas);
    await expect(drawn).resolves.toBe(false);
  });

  it('stops every drawing when it is closed', async () => {
    const pdf = await openPdfDocument(new ArrayBuffer(8));
    const drawn = pdf.render(0, emptyCanvas(), 600, 1);
    await settle();
    pdf.destroy();
    await expect(drawn).resolves.toBe(false);
    await expect(pdf.render(0, emptyCanvas(), 600, 1)).resolves.toBe(false);
    expect(fake.destroyed).toBe(1);
  });
});

describe('parsePdf', () => {
  it('measures text on a page with a user unit in the page’s own units (regression: "morn ing")', async () => {
    const run = (str: string, x: number, y: number): { str: string; transform: number[]; width: number } => ({
      str,
      transform: [10, 0, 0, 10, x, y],
      width: str.length * 5,
    });
    const start = 'The keeper climbed the stairs in the morn';
    fake.pages = [1, 2].map((userUnit) => ({ userUnit, items: [run(start, 72, 700), run('ing.', 72 + start.length * 5, 700)] }));
    const book = await parsePdf(new ArrayBuffer(8));
    expect(book.chapters.map((c) => c.html).join('')).not.toContain('morn ing');
    const [plain, doubled] = takePdfSource(book.id)!.pages;
    expect(plain!.lines.map((l) => l.text)).toEqual([`${start}ing.`]);
    expect(doubled!.lines.map((l) => l.text)).toEqual([`${start}ing.`]);
    expect(doubled!.width).toBe(2 * plain!.width);
    expect(doubled!.lines[0]!.x1).toBeCloseTo(2 * plain!.lines[0]!.x1, 6);
  });

  it('lets go of the file when reading a scan is cancelled (regression: the load never settled)', async () => {
    fake.autoFinish = true;
    const abort = new AbortController();
    const outcome = parsePdf(new ArrayBuffer(8), { ocr: openOcrSession, signal: abort.signal }).then(
      () => 'loaded',
      (err: unknown) => (err as Error).name,
    );
    await vi.waitFor(() => expect(recognizing.jobs).toBeGreaterThan(0));
    abort.abort();
    await expect(Promise.race([outcome, new Promise((resolve) => setTimeout(resolve, 500, 'still waiting'))])).resolves.toBe('AbortError');
    expect(fake.destroyed).toBe(1);
  });
});
