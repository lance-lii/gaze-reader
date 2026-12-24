import { afterEach, describe, expect, it, vi } from 'vitest';
import type { FeatureFrame } from '../types';
import { EYE_CORNERS } from './eyeNet';
import { EYE_NET_MAX_WAIT_MS, EyeNetRunner, type EyeNetRunnerDeps, type EyeNetWorkerLike } from './eyeNetRunner';
import type { EyeNetReply, EyeNetRequest } from './eyeNetWorker';
import { FEATURE_INDEX, FEATURE_NAMES } from './features';

const SHAPE = { id: 'net-1', width: 60, height: 36, span: 1.7, extras: 5 };
const W = 640;
const H = 480;

interface FakeBitmap {
  x: number;
  y: number;
  width: number;
  height: number;
  closed: boolean;
  close(): void;
}

function harness(shape = SHAPE) {
  const sent: EyeNetRequest[] = [];
  const timers = new Map<number, () => void>();
  const bitmaps: FakeBitmap[] = [];
  const failures: string[] = [];
  let nextTimer = 0;
  let terminated = false;
  let bitmapFails = false;
  let waits: Promise<unknown>[] = [];
  const worker: EyeNetWorkerLike = {
    postMessage: (m) => void sent.push(m),
    onmessage: null,
    onerror: null,
    terminate: () => {
      terminated = true;
    },
  };
  const deps: EyeNetRunnerDeps = {
    createWorker: () => worker,
    bitmapOf: (_source, x, y, width, height) => {
      const p = bitmapFails
        ? Promise.reject(new Error('no picture'))
        : Promise.resolve().then(() => {
            const b: FakeBitmap = { x, y, width, height, closed: false, close: () => void (b.closed = true) };
            bitmaps.push(b);
            return b as unknown as ImageBitmap;
          });
      waits.push(p.catch(() => undefined));
      return p;
    },
    setTimeout: (fn) => {
      timers.set(++nextTimer, fn);
      return nextTimer;
    },
    clearTimeout: (h) => void timers.delete(h as number),
  };
  const runner = new EyeNetRunner({ some: 'weights' }, shape, deps, (m) => failures.push(m));
  const reply = (r: EyeNetReply): void => worker.onmessage?.({ data: r });
  return {
    runner,
    deps,
    sent,
    timers,
    bitmaps,
    failures,
    reply,
    worker,
    get terminated() {
      return terminated;
    },
    failBitmaps: (fails = true) => {
      bitmapFails = fails;
    },
    /** Lets the bitmaps asked for so far arrive. */
    settle: async () => {
      const w = waits;
      waits = [];
      await Promise.all(w);
      await Promise.resolve();
    },
    frames: () => sent.filter((m): m is Extract<EyeNetRequest, { type: 'frame' }> => m.type === 'frame'),
  };
}

/** Face-mesh landmarks with the eyes level, 60 px wide, around (220, 200) and (380, 200) of a 640×480 frame. */
function landmarks(shiftX = 0): { x: number; y: number }[] {
  const out = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5 }));
  out[EYE_CORNERS[0][0]] = { x: (190 + shiftX) / W, y: 200 / H };
  out[EYE_CORNERS[0][1]] = { x: (250 + shiftX) / W, y: 200 / H };
  out[EYE_CORNERS[1][0]] = { x: (350 + shiftX) / W, y: 200 / H };
  out[EYE_CORNERS[1][1]] = { x: (410 + shiftX) / W, y: 200 / H };
  return out;
}

function frame(t: number): FeatureFrame {
  const vector = new Array<number>(FEATURE_NAMES.length).fill(0);
  vector[FEATURE_INDEX.yaw] = 0.1;
  vector[FEATURE_INDEX.pitch] = -0.2;
  vector[FEATURE_INDEX.roll] = 0.05;
  vector[FEATURE_INDEX.tx] = 3;
  vector[FEATURE_INDEX.ty] = -6;
  vector[FEATURE_INDEX.tz] = -60;
  return {
    t,
    faceFound: true,
    quality: 1,
    features: { vector, headPose: { yaw: 0.1, pitch: -0.2, roll: 0.05, tx: 3, ty: -6, tz: -60 }, blink: 0, openness: 0.3, faceScale: 0.2, faceCenter: { x: 0.5, y: 0.5 } },
  };
}

const SOURCE = {} as HTMLVideoElement;

describe('EyeNetRunner', () => {
  it('gives the worker the weights, and is running once the worker says it has them', () => {
    const h = harness();
    expect(h.sent).toEqual([{ type: 'load', weights: { some: 'weights' } }]);
    expect(h.runner.running).toBe(false);
    h.reply({ type: 'ready', id: 'net-1' });
    expect(h.runner.running).toBe(true);
    expect(h.runner.id).toBe('net-1');
  });

  it('passes frames straight through until the network is ready', () => {
    const h = harness();
    const out: FeatureFrame[] = [];
    const f = frame(1);
    h.runner.submit(SOURCE, W, H, landmarks(), f, (x) => out.push(x));
    expect(out).toEqual([f]);
    expect(h.frames()).toHaveLength(0);
  });

  it('sends the eye region and attaches the answer to that frame', async () => {
    const h = harness();
    h.reply({ type: 'ready', id: 'net-1' });
    const out: FeatureFrame[] = [];
    h.runner.submit(SOURCE, W, H, landmarks(), frame(1), (x) => out.push(x));
    expect(out).toHaveLength(0);
    await h.settle();
    const [sent] = h.frames();
    const region = h.bitmaps[0];
    // The region holds both eyes with room for the pictures, and is far smaller than the frame.
    expect(region.x).toBeLessThan(190 - 20);
    expect(region.x + region.width).toBeGreaterThan(410 + 20);
    expect(region.y).toBeLessThan(200 - 20);
    expect(region.width * region.height).toBeLessThan((W * H) / 4);
    // Corners are in the region's own pixels.
    expect(sent.corners).toEqual([190 - region.x, 200 - region.y, 250 - region.x, 200 - region.y, 350 - region.x, 200 - region.y, 410 - region.x, 200 - region.y]);
    // The head's angles and where the face is in the camera's view.
    expect(sent.extra).toEqual([0.1, -0.2, 0.05, 3 / -60, -6 / -60]);
    h.reply({ type: 'answer', seq: sent.seq, x: 0.12, y: -0.34 });
    expect(out).toHaveLength(1);
    expect(out[0].t).toBe(1);
    expect(out[0].features?.eyeNet).toEqual({ id: 'net-1', x: 0.12, y: -0.34 });
    expect(h.timers.size).toBe(0);
    expect(h.runner.takeCounts()).toEqual({ answered: 1, missed: 0 });
    expect(h.runner.takeCounts()).toEqual({ answered: 0, missed: 0 });
  });

  it('sends no extra numbers to a network that takes none', async () => {
    const h = harness({ ...SHAPE, extras: 0 });
    h.reply({ type: 'ready', id: 'net-1' });
    h.runner.submit(SOURCE, W, H, landmarks(), frame(1), () => {});
    await h.settle();
    expect(h.frames()[0].extra).toBeNull();
  });

  it('keeps frames in order: those that are not asked about wait behind the one that is', async () => {
    const h = harness();
    h.reply({ type: 'ready', id: 'net-1' });
    const out: FeatureFrame[] = [];
    h.runner.submit(SOURCE, W, H, landmarks(), frame(1), (x) => out.push(x));
    h.runner.submit(SOURCE, W, H, landmarks(), frame(2), (x) => out.push(x));
    h.runner.submit(SOURCE, W, H, landmarks(), { t: 3, faceFound: false, features: null, quality: 0 }, (x) => out.push(x));
    await h.settle();
    const [a] = h.frames();
    // An answer to a frame nobody is waiting for lets nothing out of turn.
    h.reply({ type: 'answer', seq: a.seq + 1, x: 0, y: 0 });
    expect(out).toEqual([]);
    h.reply({ type: 'answer', seq: a.seq, x: 0, y: 0 });
    expect(out.map((f) => f.t)).toEqual([1, 2, 3]);
    expect(out.map((f) => f.features?.eyeNet !== undefined)).toEqual([true, false, false]);
  });

  it('lets a frame go without an answer after the wait, and ignores the answer if it comes later', async () => {
    const h = harness();
    h.reply({ type: 'ready', id: 'net-1' });
    const out: FeatureFrame[] = [];
    h.runner.submit(SOURCE, W, H, landmarks(), frame(1), (x) => out.push(x));
    await h.settle();
    expect(EYE_NET_MAX_WAIT_MS).toBeLessThan(70);
    [...h.timers.values()][0]();
    expect(out).toHaveLength(1);
    expect(out[0].features?.eyeNet).toBeUndefined();
    h.reply({ type: 'answer', seq: h.frames()[0].seq, x: 1, y: 1 });
    expect(out).toHaveLength(1);
    expect(h.runner.takeCounts()).toEqual({ answered: 0, missed: 1 });
  });

  it('gives a slow worker one picture at a time, also after the frame it is busy with has gone', async () => {
    const h = harness();
    h.reply({ type: 'ready', id: 'net-1' });
    const out: number[] = [];
    const submit = (t: number): void => h.runner.submit(SOURCE, W, H, landmarks(), frame(t), (x) => out.push(x.t));
    submit(1);
    submit(2);
    await h.settle();
    expect(h.frames()).toHaveLength(1);
    // The frames wait their turn all the same.
    expect(out).toEqual([]);
    [...h.timers.values()][0]();
    expect(out).toEqual([1, 2]);
    // The worker still has the first picture: the next frame goes straight on without an answer.
    submit(3);
    await h.settle();
    expect(out).toEqual([1, 2, 3]);
    expect(h.frames()).toHaveLength(1);
    // Its late answer says it is free again.
    h.reply({ type: 'answer', seq: h.frames()[0].seq, x: 0, y: 0 });
    submit(4);
    await h.settle();
    expect(h.frames()).toHaveLength(2);
    h.reply({ type: 'answer', seq: h.frames()[1].seq, x: 0, y: 0 });
    expect(out).toEqual([1, 2, 3, 4]);
    expect(h.runner.takeCounts()).toEqual({ answered: 1, missed: 3 });
  });

  it('asks about the next frame whatever became of the last one', async () => {
    const endings: Record<string, (h: ReturnType<typeof harness>, submit: () => void) => Promise<void>> = {
      'an answer that says nothing': async (h, submit) => {
        submit();
        await h.settle();
        h.reply({ type: 'answer', seq: h.frames()[0].seq, x: NaN, y: NaN });
      },
      'no picture': async (h, submit) => {
        h.failBitmaps();
        submit();
        await h.settle();
        h.failBitmaps(false);
      },
      'a picture that is refused at once': async (h, submit) => {
        vi.spyOn(h.deps, 'bitmapOf').mockImplementationOnce(() => {
          throw new Error('no picture');
        });
        submit();
      },
      'a picture that cannot be handed over': async (h, submit) => {
        vi.spyOn(h.worker, 'postMessage').mockImplementationOnce(() => {
          throw new Error('not cloneable');
        });
        submit();
        await h.settle();
      },
      'a picture that never comes': async (h, submit) => {
        vi.spyOn(h.deps, 'bitmapOf').mockImplementationOnce(() => new Promise(() => {}));
        submit();
        [...h.timers.values()][0]();
      },
    };
    for (const [ending, play] of Object.entries(endings)) {
      const h = harness();
      h.reply({ type: 'ready', id: 'net-1' });
      const out: FeatureFrame[] = [];
      const submit = (): void => h.runner.submit(SOURCE, W, H, landmarks(), frame(out.length), (x) => out.push(x));
      await play(h, submit);
      expect(out, ending).toHaveLength(1);
      submit();
      await h.settle();
      h.reply({ type: 'answer', seq: h.frames().at(-1)!.seq, x: 0, y: 0 });
      expect(out, ending).toHaveLength(2);
      expect(out[1].features?.eyeNet, ending).toEqual({ id: 'net-1', x: 0, y: 0 });
    }
  });

  describe('with a worker that takes its time', () => {
    afterEach(() => void vi.useRealTimers());

    /** Runs `seconds` of camera at 30 a second past a worker that needs `cost(ms so far)` for a picture. */
    async function run(seconds: number, cost: (t: number) => number): Promise<{ share: number[]; mostQueued: number }> {
      vi.useFakeTimers();
      let queued = 0;
      let mostQueued = 0;
      let busyUntil = 0;
      const start = Date.now();
      const worker: EyeNetWorkerLike = {
        onmessage: null,
        onerror: null,
        terminate: () => {},
        postMessage: (m) => {
          if (m.type !== 'frame') return;
          mostQueued = Math.max(mostQueued, ++queued);
          const now = Date.now() - start;
          busyUntil = Math.max(busyUntil, now) + cost(now);
          setTimeout(() => {
            queued--;
            worker.onmessage?.({ data: { type: 'answer', seq: m.seq, x: 0, y: 0 } });
          }, busyUntil - now);
        },
      };
      const runner = new EyeNetRunner({}, SHAPE, {
        createWorker: () => worker,
        bitmapOf: async () => ({ close: () => {} }) as unknown as ImageBitmap,
        setTimeout: (fn, ms) => setTimeout(fn, ms),
        clearTimeout: (h) => clearTimeout(h as ReturnType<typeof setTimeout>),
      });
      worker.onmessage?.({ data: { type: 'ready', id: 'net-1' } });
      /** The share of frames that got an answer, second by second. */
      const share: number[] = [];
      for (let i = 1; i <= seconds * 30; i++) {
        runner.submit(SOURCE, W, H, landmarks(), frame(i), () => {});
        await vi.advanceTimersByTimeAsync(i % 3 === 0 ? 34 : 33);
        if (i % 30 !== 0) continue;
        const { answered, missed } = runner.takeCounts();
        share.push(answered / (answered + missed));
      }
      return { share, mostQueued };
    }

    it('keeps getting answers for every second frame from one that needs longer than a frame', async () => {
      const { share, mostQueued } = await run(30, () => 45);
      expect(mostQueued).toBe(1);
      expect(Math.min(...share)).toBeGreaterThan(0.4);
    });

    it('has every frame answered again as soon as a slow spell is over', async () => {
      const { share, mostQueued } = await run(12, (t) => (t >= 3000 && t < 8000 ? 60 : 5));
      expect(mostQueued).toBe(1);
      expect(share.slice(0, 3)).toEqual([1, 1, 1]);
      expect(share[5]).toBe(0); // slower than a frame waits
      expect(share.slice(9)).toEqual([1, 1, 1]);
    });
  });

  it('passes on a frame with no face, or with the eyes out of the picture, without asking', async () => {
    const h = harness();
    h.reply({ type: 'ready', id: 'net-1' });
    const out: FeatureFrame[] = [];
    h.runner.submit(SOURCE, W, H, landmarks(), { t: 1, faceFound: false, features: null, quality: 0 }, (x) => out.push(x));
    h.runner.submit(SOURCE, W, H, landmarks(5000), frame(2), (x) => out.push(x));
    h.runner.submit(SOURCE, W, H, [], frame(3), (x) => out.push(x));
    await h.settle();
    expect(out.map((f) => f.t)).toEqual([1, 2, 3]);
    expect(h.frames()).toHaveLength(0);
    expect(out.every((f) => f.features?.eyeNet === undefined)).toBe(true);
  });

  it('lets the frame go when its picture cannot be taken', async () => {
    const h = harness();
    h.reply({ type: 'ready', id: 'net-1' });
    h.failBitmaps();
    const out: FeatureFrame[] = [];
    h.runner.submit(SOURCE, W, H, landmarks(), frame(1), (x) => out.push(x));
    await h.settle();
    expect(out).toHaveLength(1);
    expect(h.frames()).toHaveLength(0);
  });

  it('closes a picture that arrives after its frame has gone', async () => {
    const h = harness();
    h.reply({ type: 'ready', id: 'net-1' });
    h.runner.submit(SOURCE, W, H, landmarks(), frame(1), () => {});
    [...h.timers.values()][0]();
    await h.settle();
    expect(h.bitmaps[0].closed).toBe(true);
    expect(h.frames()).toHaveLength(0);
  });

  it('stops for good, releasing what waits, when the worker cannot read the weights or breaks', async () => {
    for (const breakIt of [(h: ReturnType<typeof harness>) => h.reply({ type: 'failed', message: 'not a network' }), (h: ReturnType<typeof harness>) => h.worker.onerror?.({})]) {
      const h = harness();
      h.reply({ type: 'ready', id: 'net-1' });
      const out: FeatureFrame[] = [];
      h.runner.submit(SOURCE, W, H, landmarks(), frame(1), (x) => out.push(x));
      await h.settle();
      breakIt(h);
      expect(out).toHaveLength(1);
      expect(h.failures).toHaveLength(1);
      expect(h.terminated).toBe(true);
      expect(h.runner.running).toBe(false);
      // Later frames pass through untouched.
      h.runner.submit(SOURCE, W, H, landmarks(), frame(2), (x) => out.push(x));
      expect(out.map((f) => f.t)).toEqual([1, 2]);
    }
  });

  it('refuses a worker that loaded some other network', () => {
    const h = harness();
    h.reply({ type: 'ready', id: 'another' });
    expect(h.runner.running).toBe(false);
    expect(h.failures).toHaveLength(1);
  });

  it('on dispose stops the worker and releases what waits, without calling it a failure', async () => {
    const h = harness();
    h.reply({ type: 'ready', id: 'net-1' });
    const out: FeatureFrame[] = [];
    h.runner.submit(SOURCE, W, H, landmarks(), frame(1), (x) => out.push(x));
    await h.settle();
    h.runner.dispose();
    h.runner.dispose();
    expect(out).toHaveLength(1);
    expect(h.terminated).toBe(true);
    expect(h.failures).toEqual([]);
    expect(h.timers.size).toBe(0);
  });
});
