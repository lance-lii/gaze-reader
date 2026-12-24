import { afterEach, describe, expect, it, vi } from 'vitest';
import { TrackingStateMachine } from '../app/logic';
import { PageEndDetector, lastFullyVisibleLine } from '../reading/pageEndDetector';
import { makeDocument } from '../reading/testLayouts';
import type { FeatureFrame, GazeModel, LineEstimate } from '../types';
import { EYE_CORNERS } from './eyeNet';
import { EYE_NET_MAX_WAIT_MS, EyeNetRunner, type EyeNetRunnerDeps, type EyeNetWorkerLike } from './eyeNetRunner';
import { noise } from './eyeNet.fixture';
import type { EyeNetReply, EyeNetRequest } from './eyeNetWorker';
import { FEATURE_INDEX, FEATURE_NAMES } from './features';
import { WebcamGazeSource } from './webcamGazeSource';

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
  let now = 0;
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
    now: () => now,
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
    /** Moves the clock on (timers only fire when a test fires them). */
    pass: (ms: number) => {
      now += ms;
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

  it('keeps frames in order: those that are not asked about wait behind the ones that are', async () => {
    const h = harness();
    h.reply({ type: 'ready', id: 'net-1' });
    const out: FeatureFrame[] = [];
    h.runner.submit(SOURCE, W, H, landmarks(), frame(1), (x) => out.push(x));
    h.runner.submit(SOURCE, W, H, landmarks(), frame(2), (x) => out.push(x));
    h.runner.submit(SOURCE, W, H, landmarks(), { t: 3, faceFound: false, features: null, quality: 0 }, (x) => out.push(x));
    await h.settle();
    const [a] = h.frames();
    // An answer to a frame nobody is waiting for lets nothing out of turn.
    h.reply({ type: 'answer', seq: a.seq + 7, x: 0, y: 0 });
    expect(out).toEqual([]);
    h.reply({ type: 'answer', seq: a.seq, x: 0, y: 0 });
    expect(out.map((f) => f.t)).toEqual([1]);
    h.reply({ type: 'answer', seq: h.frames()[1].seq, x: 0, y: 0 });
    expect(out.map((f) => f.t)).toEqual([1, 2, 3]);
    expect(out.map((f) => f.features?.eyeNet !== undefined)).toEqual([true, true, false]);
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
    const out: FeatureFrame[] = [];
    const submit = (t: number): void => h.runner.submit(SOURCE, W, H, landmarks(), frame(t), (x) => out.push(x));
    submit(1);
    await h.settle();
    h.pass(EYE_NET_MAX_WAIT_MS);
    [...h.timers.values()][0]();
    expect(out.map((f) => f.t)).toEqual([1]);
    // The worker still has the first picture: the next frame waits for it.
    submit(2);
    await h.settle();
    expect(h.frames()).toHaveLength(1);
    // The first picture took 60 ms, so the second frame cannot have its answer in time: it goes on without.
    h.pass(10);
    h.reply({ type: 'answer', seq: h.frames()[0].seq, x: 0, y: 0 });
    expect(out.map((f) => f.t)).toEqual([1, 2]);
    expect(h.frames()).toHaveLength(1);
    expect(h.bitmaps[1].closed).toBe(true);
    // Now the worker is free.
    submit(3);
    await h.settle();
    expect(h.frames()).toHaveLength(2);
    h.reply({ type: 'answer', seq: h.frames()[1].seq, x: 0, y: 0 });
    expect(out.map((f) => f.t)).toEqual([1, 2, 3]);
    expect(out.map((f) => f.eyeNetBusy === true)).toEqual([true, true, false]);
    expect(h.runner.takeCounts()).toEqual({ answered: 1, missed: 2 });
    expect(h.timers.size).toBe(0);
  });

  it('keeps only the newest frame waiting for a busy worker, and asks about it next', async () => {
    const h = harness();
    h.reply({ type: 'ready', id: 'net-1' });
    const out: FeatureFrame[] = [];
    for (const t of [1, 2, 3]) h.runner.submit(SOURCE, W, H, landmarks(), frame(t), (x) => out.push(x));
    await h.settle();
    expect(h.frames()).toHaveLength(1);
    expect(h.bitmaps.map((b) => b.closed)).toEqual([false, true, false]);
    h.pass(20);
    h.reply({ type: 'answer', seq: h.frames()[0].seq, x: 0, y: 0 });
    expect(h.frames()).toHaveLength(2);
    h.reply({ type: 'answer', seq: h.frames()[1].seq, x: 0, y: 0 });
    expect(out.map((f) => [f.t, f.features?.eyeNet !== undefined, f.eyeNetBusy === true])).toEqual([
      [1, true, false],
      [2, false, true],
      [3, true, false],
    ]);
  });

  it('closes the picture of a waiting frame when it stops', async () => {
    const h = harness();
    h.reply({ type: 'ready', id: 'net-1' });
    const out: FeatureFrame[] = [];
    for (const t of [1, 2]) h.runner.submit(SOURCE, W, H, landmarks(), frame(t), (x) => out.push(x));
    await h.settle();
    h.runner.dispose();
    expect(out.map((f) => f.t)).toEqual([1, 2]);
    expect(h.bitmaps[1].closed).toBe(true);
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
      // Only a frame the network had no time for is marked: the others say something about the picture.
      expect(out[0].eyeNetBusy, ending).toBe(ending === 'a picture that never comes' ? true : undefined);
      submit();
      await h.settle();
      h.reply({ type: 'answer', seq: h.frames().at(-1)!.seq, x: 0, y: 0 });
      expect(out, ending).toHaveLength(2);
      expect(out[1].features?.eyeNet, ending).toEqual({ id: 'net-1', x: 0, y: 0 });
    }
  });

  describe('with a worker that takes its time', () => {
    afterEach(() => void vi.useRealTimers());

    /**
     * Runs `seconds` of camera past a worker that needs `cost(ms so far)` for a picture; frames come
     * up to `jitter` ms early or late.
     */
    async function run(
      seconds: number,
      cost: (t: number) => number,
      { fps = 30, jitter = 0, emit = () => {} }: { fps?: number; jitter?: number; emit?: (frame: FeatureFrame) => void } = {},
    ): Promise<{ share: number[]; mostQueued: number }> {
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
        now: () => Date.now(),
      });
      worker.onmessage?.({ data: { type: 'ready', id: 'net-1' } });
      /** The share of frames that got an answer, second by second. */
      const share: number[] = [];
      const random = noise(5);
      let at = 0;
      for (let i = 1; i <= seconds * fps; i++) {
        runner.submit(SOURCE, W, H, landmarks(), frame(at), emit);
        const next = Math.max(at, Math.round((i * 1000) / fps + jitter * random()));
        await vi.advanceTimersByTimeAsync(next - at);
        at = next;
        if (i % fps !== 0) continue;
        const { answered, missed } = runner.takeCounts();
        share.push(answered / (answered + missed));
      }
      return { share, mostQueued };
    }

    it('keeps getting answers from one that needs longer than a frame', async () => {
      const { share, mostQueued } = await run(30, () => 45);
      expect(mostQueued).toBe(1);
      expect(Math.min(...share)).toBeGreaterThan(0.4);
    });

    it('loses hardly a frame when it keeps up on average but frames come unevenly', async () => {
      const mean = (share: number[]): number => share.reduce((a, b) => a + b, 0) / share.length;
      expect(mean((await run(30, () => 28, { jitter: 10 })).share)).toBeGreaterThan(0.95);
      expect(mean((await run(30, () => 15, { fps: 60, jitter: 5 })).share)).toBeGreaterThan(0.95);
    });

    /**
     * A reader who looks away for the first 4 s, then reads the last line to its end, on a
     * calibration that only knows what the network says.
     */
    async function readLastLine(cost: number, fps: number): Promise<{ turned: boolean; states: string[] }> {
      const layout = makeDocument({ lines: 40, paragraphLines: [99, 99], seed: 1 }).layoutAt(0, { viewport: { left: 0, top: 0, right: 1024, bottom: 861 } });
      const L = lastFullyVisibleLine(layout);
      const line = layout.lines[L];
      let onFrame: (f: FeatureFrame) => void = () => {};
      let t = 0;
      const model: GazeModel = {
        viewport: { width: 1024, height: 861 },
        trainedAt: 0,
        predict: (f) => (f.eyeNet ? { x: line.left + (t < 6400 ? 0.1 : 0.85) * (line.right - line.left), y: line.centerY } : null),
        toJSON: () => ({ version: 1 }),
      };
      const gaze = new WebcamGazeSource({
        features: { running: true, start: async () => {}, stop: () => {}, onFrame: (cb) => ((onFrame = cb), () => {}) },
        getModel: () => model,
        now: () => t,
      });
      void gaze.start();
      const pageEnd = new PageEndDetector();
      const tracking = new TrackingStateMachine();
      tracking.reset(0);
      const estimate = (kind: LineEstimate['lastSaccade'], fixationsOnPage: number): LineEstimate => ({
        t,
        lineIndex: L,
        probability: 0.9,
        posterior: layout.lines.map((_, i) => (i === L ? 0.9 : i === L - 2 ? 0.1 : 0)),
        progressX: 0,
        lastSaccade: kind,
        driftY: 0,
        fixationsOnPage,
      });
      let turned = false;
      gaze.onSample((s) => {
        tracking.push(s);
        if (t < 6000) return;
        const e = t < 6200 ? estimate('return-sweep', 10) : t < 6400 ? estimate('regression', 11) : estimate('forward', 12);
        if (pageEnd.update({ t: s.t, gaze: s, estimate: e, layout }).trigger) turned = true;
      });
      const states: string[] = [];
      await run(12, () => cost, {
        fps,
        emit: (f) => {
          t = f.t;
          onFrame(t < 4000 ? { t, faceFound: false, features: null, quality: 0 } : f);
          if (t > 5000 || (t > 3000 && t < 4000)) states.push(tracking.evaluate(t, { phase: 'running', kind: 'webcam', autoScroll: true }).state);
        },
      });
      return { turned, states };
    }

    it('still turns pages, and sees the reader come back, when only some frames get an answer', async () => {
      for (const [cost, fps] of [
        [35, 30],
        [45, 30],
        [20, 60],
      ]) {
        const { turned, states } = await readLastLine(cost, fps);
        expect(turned, `${cost} ms at ${fps} fps`).toBe(true);
        expect(states[0]).toBe('no-face');
        expect(states.at(-1), `${cost} ms at ${fps} fps`).toBe('tracking');
      }
    });

    it('counts as lost tracking when no frame gets an answer', async () => {
      const { turned, states } = await readLastLine(60, 30);
      expect(turned).toBe(false);
      expect(new Set(states)).toEqual(new Set(['no-face']));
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
