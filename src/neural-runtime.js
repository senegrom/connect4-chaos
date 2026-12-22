// Loads the exported network in the browser and evaluates positions with it.
//
// The runtime is vendored here; model bytes come from the declared CDN and
// must match the release digest before use. Both are fetched only when the
// neural opponent is first asked for a move.
//
// Desktop browsers can use WebGPU; iPhones/iPads use WASM. Session creation is
// bounded and inference timing controls the search budget. A failed GPU is
// released before a CPU replacement starts, keeping only one session alive.
// The page's tab-local guard avoids GPU retries after a confirmed failure.

import { ACTIONS, CANVAS, PLANES, planeBuffer, writePlanes } from './neural-planes.js';
import { boardDimensions } from './engine.js';
import { SEARCH_BATCH } from './neural-search.js';
import { fetchWithProgress } from './download-gate.js';
import { fetchVerifiedModel } from './neural-model-cache.js';
import { releaseResource, throwIfAborted, waitFor } from './async-control.js';

// Resolved against this module, not the page: a relative specifier in a
// dynamic import is module-relative, so './assets/...' would look inside
// src/ and 404. The directory is named by the runtime's release. A re-vendor
// puts the next release in a directory of its own and deletes this one, so a
// page left open across that deploy finds its release gone rather than
// pairing one release's loader with the other's WebAssembly. That fails its
// load before any backend is tried (startRuntime), so it is not held against
// the GPU.
// tests/neural-assets.test.js checks the name, and that no other release ships.
export const RUNTIME_RELEASE = '1.31.1';
const RUNTIME_BASE = new URL(`../assets/neural/ort-${RUNTIME_RELEASE}/`, import.meta.url);
const RUNTIME_URL = new URL('ort.webgpu.min.mjs', RUNTIME_BASE).href;
// The network does not ship with the site: it is larger than any file GitHub
// will hold, and Pages bandwidth would cover only a few hundred downloads a
// month. It comes from Cloudflare R2, which charges nothing for egress,
// through a Worker that adds the CORS headers a cross-origin isolated page
// needs. The key names the export, so the response is immutable. A rollback
// points MODEL_OBJECT, MODEL_SHA256 and DOWNLOAD_BYTES.model back at the
// previous release, with assets/neural/model.json
// (docs/NEURAL_MODEL_RELEASES.md).
const MODEL_ORIGIN = 'https://connect4-model.connect4-chaos.workers.dev';
const MODEL_OBJECT = 'models/big504-808970a6d2/model.onnx';
const MODEL_URL = `${MODEL_ORIGIN}/${MODEL_OBJECT}`;
// Pin trust to the release, not to downloaded bytes or a writable browser cache.
const MODEL_SHA256 = '48b111f07132a634dcc5fee9e3270dd527e8ee5f772d08ce8d8140f40b727728';
const LOADER_URL = new URL('ort-wasm-simd-threaded.asyncify.mjs', RUNTIME_BASE).href;
const WASM_URL = new URL('ort-wasm-simd-threaded.asyncify.wasm', RUNTIME_BASE).href;
// Sizes as shipped, so the prompt can state them before anything is fetched.
// The model is stored gzipped and travels as about 98.7 MB; this is its real
// length, which is what the progress bar and the length check need.
export const DOWNLOAD_BYTES = { model: 106_433_918, runtime: 28_747_738 };

// A fresh/replacement worker verifies stored bytes too, so Retry can recover
// from a same-size corrupt cache instead of loading it indefinitely.
async function fetchModel(signal, onProgress) {
  return fetchVerifiedModel({ url: MODEL_URL, bytes: DOWNLOAD_BYTES.model, sha256: MODEL_SHA256 },
    { signal, onProgress });
}

// A deadline on the whole transfer made the model impossible to load on a
// connection below about 1.5 Mbit/s, which cannot move its 99 MB and the
// runtime in the ten minutes that allowed. The limit is on a stall instead:
// every chunk of either file re-arms it, so a slow connection finishes and a
// dead one still fails. Reading the cached model, and hashing and storing a
// download, report nothing while they run. The cache gives reading or
// writing the model 26 s and every smaller step 5 s: at most 46 s to read
// and 41 s to store, plus the hash, inside this. A write that runs out of
// time is not repeated, and a refused one only once, after the other
// releases go; only a refusal that came late in a slow write can take
// storing past this.
const DOWNLOAD_STALL_MS = 60_000;
const SESSION_TIMEOUT_MS = 45_000;    // a GPU busy elsewhere can stall session creation for minutes
const PROBE_BOARD = Array.from({ length: 6 }, () => new Array(7).fill(0));

/** Where the runtime and the model are fetched from. */
export function assetUrls() {
  return { runtime: RUNTIME_URL, loader: LOADER_URL, wasm: WASM_URL, model: MODEL_URL, base: RUNTIME_BASE.href };
}

/**
 * Loads the runtime and the model, and starts the network on the one backend
 * chooseProvider picks, which it reports. Its one caller is the worker, which
 * loads once and is terminated rather than cancelled; the page joins and
 * cancels loads itself (neural-client.js).
 * `signal` stops a load, and a failed load stops what it still has in
 * flight - the runtime's prefetch, say - rather than letting it run on.
 */
export async function loadNeuralNetwork({ signal, onProgress = () => {}, ...options } = {}) {
  const controller = new AbortController();
  const abort = () => controller.abort();
  if (signal?.aborted) abort();
  signal?.addEventListener('abort', abort, { once: true });
  try {
    return await load(controller.signal, onProgress, options);
  } catch (error) {
    controller.abort();
    throw error;
  } finally {
    signal?.removeEventListener('abort', abort);
  }
}

// --- sessions -----------------------------------------------------------------

async function createSession(ort, modelBytes, provider, signal, timeoutMs) {
  throwIfAborted(signal);
  return waitFor(ort.InferenceSession.create(modelBytes, {
    executionProviders: [provider],
    // Higher CPU optimization levels temporarily duplicate/repack this FP16
    // network's weights. Basic keeps the same model with a lower startup peak;
    // the measured evaluation time still determines the search budget.
    graphOptimizationLevel: provider === 'wasm' ? 'basic' : 'all',
  }), { signal, timeoutMs, label: `The ${provider} backend`, onLate: releaseResource });
}

/** Evaluates a whole batch of positions in one call.
 *
 * A single position leaves the GPU almost idle - measured in this browser,
 * one position costs 18.1 ms and eight cost 20.2 ms - so the search hands
 * over as many leaves as it has, and the per-position cost falls sevenfold.
 *
 * Every call runs at least `slots` positions. WebGPU compiles a shader for
 * each input shape and warm-up compiles and times only the full batch, so a
 * lone root position or a batch the search could not fill used to arrive in a
 * shape of its own: compiled on first use in the middle of a move, and timed
 * into the next budget. Padding keeps one shape, for what one position costs
 * anyway; the padding slots stay empty and their outputs are dropped.
 */
function makeEvaluateMany(ort, session, slots = 1) {
  return async (items) => {
    const count = Math.max(slots, items.length);
    const input = planeBuffer(count);
    items.forEach((item, at) => {
      const { board, mover, connect, chaosMode } = item;
      const repeated = item.repeated ?? 0;
      const { rows, cols } = boardDimensions(board);
      // The engine counts rows from the top and the network from the bottom.
      // `writePlanes` takes an element offset, so each position starts a
      // whole PLANES x CANVAS x CANVAS block after the one before it.
      writePlanes(input, at * PLANES * CANVAS * CANVAS, rows, cols, connect, chaosMode,
        (row, column) => {
          const cell = board[rows - 1 - row][column];
          if (cell === 0) return 0;
          return cell === mover ? 1 : 2;
        }, repeated >= 1, repeated >= 2);
    });
    const tensor = new ort.Tensor('float32', input, [count, PLANES, CANVAS, CANVAS]);
    let outputs;
    try {
      outputs = await session.run({ planes: tensor });
      // Only these numbers escape inference. Copy them before disposing the
      // native outputs, so no tensor/resource remains owned by the search.
      const { policy, value, q } = outputs;
      const results = items.map((_item, at) => ({
        policy: policy.data.slice(at * ACTIONS, (at + 1) * ACTIONS),
        value: value.data.slice(at * 3, (at + 1) * 3),
        q: q.data.slice(at * ACTIONS * 3, (at + 1) * ACTIONS * 3),
      }));
      // A GPU, driver or kernel fault can return NaN or an infinity instead
      // of failing. Throwing here counts it as a WebGPU failure, so the
      // backend manager moves to WebAssembly (and warm-up fails before a game
      // starts). The page's own check came too late: it only discarded the
      // worker, and every Retry reloaded the same broken GPU path. The
      // exported graph runs with every action legal (neural/export_onnx.py),
      // so no output is a masked logit: negative infinity is a fault too.
      for (const result of results) {
        if (!result.policy.every(Number.isFinite) || !result.value.every(Number.isFinite)
            || !result.q.every(Number.isFinite)) {
          throw new Error('The network returned non-finite outputs.');
        }
      }
      return results;
    } finally {
      releaseResource(tensor);
      for (const output of Object.values(outputs ?? {})) releaseResource(output);
    }
  };
}

function makeEvaluate(evaluateMany) {
  return async (board, mover, _actions, connect, chaosMode, repeated = 0) => {
    const [output] = await evaluateMany([{ board, mover, connect, chaosMode, repeated }]);
    return output;
  };
}

export async function startBackend(ort, modelBytes, provider, {
  signal: parentSignal, timeoutMs = SESSION_TIMEOUT_MS, onStage = () => {},
} = {}) {
  throwIfAborted(parentSignal);
  const controller = new AbortController();
  const abort = () => controller.abort();
  parentSignal?.addEventListener('abort', abort, { once: true });
  const { signal } = controller;
  let session;
  let measurement;
  try {
    onStage('create');
    session = await createSession(ort, modelBytes, provider, signal, timeoutMs);
    // The native session owns its weights now. Warm-up can allocate its own
    // large working buffers, so stop pinning the 106 MB model before it runs.
    modelBytes = null;
    // Batching is a GPU win: a single position leaves the GPU idle, while
    // WebAssembly is already busy and a batch only makes one call block
    // that much longer, delaying the stop the page may be waiting to run.
    // So the CPU keeps evaluating one position at a time - and keeps a
    // warm-up it can afford, which on a phone matters more than anything
    // a batch would buy.
    const batchSize = provider === 'webgpu' ? SEARCH_BATCH : 1;
    const evaluateMany = makeEvaluateMany(ort, session, batchSize);
    const evaluate = makeEvaluate(evaluateMany);
    onStage('warmup');
    // Warm up and time the batch the search will actually run: WebGPU
    // compiles a shader per input shape, every evaluation is padded to this
    // one, and the per-position cost of a batch decides the simulation budget.
    const probe = new Array(batchSize).fill({
      board: PROBE_BOARD, mover: 1, connect: 4, chaosMode: false, repeated: 0,
    });
    measurement = measureEvaluation(() => evaluateMany(probe), { signal, positions: batchSize });
    const perEvaluation = await waitFor(measurement, {
      signal, timeoutMs, label: `The ${provider} warm-up`,
    });
    return { backend: provider, session, evaluate, evaluateMany, perEvaluation, batchSize };
  } catch (error) {
    controller.abort(); // Also stop warm-up after a deadline, not just user cancellation.
    if (session) {
      // Do not release a session underneath a pending native evaluation.
      Promise.resolve(measurement).then(() => releaseResource(session), () => releaseResource(session));
    }
    throw error;
  } finally {
    parentSignal?.removeEventListener('abort', abort);
  }
}

function gpuDevice(ort) {
  try {
    return ort.env.webgpu?.device ?? null;
  } catch {
    return null;
  }
}

const ADAPTER_PROBE_MS = 5_000;

/**
 * WebGPU only when an adapter is really there. Some browsers expose
 * navigator.gpu without a usable one - Linux Chrome without its flag, a
 * blocklisted GPU, many VMs and remote desktops - and the runtime then
 * failed the first neural move in every tab ("Failed to get GPU adapter").
 * The probe's adapter is dropped: the runtime requests its own, with its
 * own options.
 */
export async function chooseProvider(options = {}) {
  const gpu = globalThis.navigator?.gpu;
  // The page has already turned preferNeuralWasm() into allowWebgpu: false.
  if (!gpu || options.allowWebgpu === false) return 'wasm';
  try {
    const adapter = await waitFor(gpu.requestAdapter(), {
      timeoutMs: ADAPTER_PROBE_MS, label: 'The WebGPU adapter probe',
    });
    return adapter ? 'webgpu' : 'wasm';
  } catch {
    return 'wasm';
  }
}

/**
 * How many threads WebAssembly runs on. Multi-threaded WebAssembly needs
 * SharedArrayBuffer, which only a cross-origin isolated page gets
 * (cross-origin-isolation.js arranges that where it can). Measured here, one
 * position costs 410 ms on one thread, 257 on two and 167 on four; past four
 * the gain flattens, and a phone has fewer cores to spare than it reports.
 */
export function wasmThreads(isolated, cores) {
  return isolated ? Math.max(1, Math.min(4, (cores || 1) - 1)) : 1;
}

async function load(signal, onProgress, options) {
  throwIfAborted(signal);
  // The two big files are streamed first so the page can show a real
  // progress bar. The runtime then finds its WebAssembly in the browser
  // cache, so nothing is fetched twice.
  const progress = { model: 0, runtime: 0, total: DOWNLOAD_BYTES.model + DOWNLOAD_BYTES.runtime };
  const sizes = { model: DOWNLOAD_BYTES.model, runtime: DOWNLOAD_BYTES.runtime };
  const report = (stage) => onProgress({
    stage,
    loaded: progress.model + progress.runtime,
    total: sizes.model + sizes.runtime,
  });
  let stallTimer;
  let stalled;
  const stall = new Promise((_resolve, reject) => { stalled = reject; });
  const arrived = () => {
    clearTimeout(stallTimer);
    stallTimer = setTimeout(() => stalled(new Error(
      `The download stalled: nothing arrived for ${DOWNLOAD_STALL_MS / 1000} s`)), DOWNLOAD_STALL_MS);
  };
  arrived();
  onProgress({ stage: 'runtime', loaded: 0, total: progress.total });
  let modelBytes;
  try {
    [modelBytes] = await waitFor(Promise.race([stall, Promise.all([
      fetchModel(signal, (loaded) => {
        arrived();
        progress.model = loaded;
        report('model');
      }),
      fetchWithProgress(WASM_URL, (loaded, total) => {
        arrived();
        if (total) sizes.runtime = total;
        progress.runtime = loaded;
        report('runtime');
      }, { signal, expectedBytes: DOWNLOAD_BYTES.runtime, retain: false })
        .catch((error) => {            // the runtime fetches it itself if this fails
          if (error?.name === 'AbortError') throw error;
          return null;
        }),
    ])]), { signal });
  } finally {
    clearTimeout(stallTimer);
  }
  const starting = startNetwork(modelBytes, signal, onProgress, options);
  modelBytes = null; // ownership moved to startNetwork, and on to the session
  return starting;
}

// The smallest model the runtime will load, as ONNX bytes: one Identity node
// that copies a float `x` to `y` (IR version 8, opset 17).
const RUNTIME_PROBE = Uint8Array.of(8, 8, 58, 55, 10, 16, 10, 1, 120, 18, 1, 121, 34, 8, 73, 100, 101, 110, 116,
  105, 116, 121, 18, 1, 103, 90, 15, 10, 1, 120, 18, 10, 10, 8, 8, 1, 18, 4, 10, 2, 8, 1, 98, 15, 10, 1, 121, 18,
  10, 10, 8, 8, 1, 18, 4, 10, 2, 8, 1, 66, 4, 10, 0, 16, 17);

/**
 * Imports the runtime and starts its WebAssembly before any backend is
 * tried. The runtime imports its loader, fetches and compiles its
 * WebAssembly and starts its threads only for its first session. When that
 * was the network's own, a file that failed to arrive failed a WebGPU start,
 * and the tab's guard kept WebGPU off for a day over a network blip. A
 * session of one node on WebAssembly has the runtime do all of it here,
 * where a failure is a failed load, which Retry repeats, and nothing more.
 * Every backend runs on the WebAssembly this starts, so the network's
 * session has no file left to fetch (tests/neural-assets.test.js checks
 * both on the shipped runtime).
 */
async function startRuntime(importRuntime) {
  const ort = await importRuntime();
  // Both before the session: the runtime reads where its files are and how
  // many threads to start as its WebAssembly starts, and never again.
  ort.env.wasm.wasmPaths = RUNTIME_BASE.href;
  ort.env.wasm.numThreads = wasmThreads(globalThis.crossOriginIsolated, globalThis.navigator?.hardwareConcurrency);
  const probe = await ort.InferenceSession.create(RUNTIME_PROBE, { executionProviders: ['wasm'] });
  await probe.release();
  return ort;
}

/**
 * Starts the network once its model has arrived: the runtime, then the one
 * backend chooseProvider picks. Only a failure of that backend, with the
 * runtime already running, is reported as the GPU's. `importRuntime` is for
 * tests.
 */
export async function startNetwork(modelBytes, signal, onProgress, options,
  { importRuntime = () => import(RUNTIME_URL) } = {}) {
  const ort = await waitFor(startRuntime(importRuntime), {
    signal, timeoutMs: SESSION_TIMEOUT_MS, label: 'The neural runtime',
  });

  // Never hold two heavyweight sessions just to compare their speed. A timed
  // out GPU startup may still be running natively; let the page kill that
  // worker before Retry starts WASM in a fresh one.
  const provider = await chooseProvider(options);
  let active;
  try {
    const starting = startBackend(ort, modelBytes, provider, {
      signal, onStage: (phase) => onProgress({ stage: 'session', backend: provider, phase }),
    });
    modelBytes = null; // ownership moved to startBackend, including during warm-up
    active = await starting;
  } catch (error) {
    if (provider === 'webgpu' && !signal?.aborted) options.onBackendFailure?.(error);
    throw error;
  }
  return manageBackend(active, wasmRestart(ort, signal, options),
    { ...options, device: provider === 'webgpu' ? gpuDevice(ort) : null });
}

/**
 * What a failing GPU restarts on: WebAssembly, once the GPU session is
 * freed. The model is read again only then - normally from the verified
 * model cache, a download on a miss - since a spare buffer kept through
 * every healthy GPU game costs 106 MB.
 *
 * This runs inside whichever evaluation request found the failure, long
 * after the load settled and stopped reporting, so its progress goes to
 * that request through options.onFallbackProgress: each report re-arms the
 * request's deadline, which one fallback could outlast. The first goes out
 * before the model is read, as that deadline has been running since the
 * failing GPU call was sent. `readModel` and `start` are for tests.
 */
export function wasmRestart(ort, signal, options, { readModel = fetchModel, start = startBackend } = {}) {
  const report = (progress) => options.onFallbackProgress?.(progress);
  return async () => {
    report({ stage: 'model', loaded: 0, total: DOWNLOAD_BYTES.model });
    const modelBytes = await readModel(signal, (loaded, total) => report({ stage: 'model', loaded, total }));
    return start(ort, modelBytes, 'wasm', {
      signal, onStage: (phase) => report({ stage: 'session', backend: 'wasm', phase }),
    });
  };
}

/** Serialize inference and GPU loss; at most one native session lives. The
 * network lasts as long as its worker: the page releases it by terminating
 * that worker (neural-client.js). */
export function manageBackend(active, restartOnWasm, options = {}) {
  let deviceLost = false;
  let evaluationQueue = Promise.resolve();
  const network = {
    backend: active.backend,
    perEvaluation: active.perEvaluation,
    evaluate: null,
    evaluateMany: null,
    batchSize: active.batchSize ?? 1,
  };

  // A lost or failing GPU device moves the network to WebAssembly once,
  // mid-game, instead of ending the round with an error.
  let fallingBack = null;
  const fallBackToWasm = () => {
    if (!fallingBack) {
      fallingBack = (async () => {
        // A device-lost callback must not race a native inference. This runs
        // only inside evaluationQueue, after any in-flight evaluation drains,
        // and frees the GPU session before the CPU one is created.
        try { await active.session?.release?.(); } catch { /* already lost */ }
        const replacement = await restartOnWasm();
        active = replacement;
        network.backend = 'wasm';
        network.perEvaluation = replacement.perEvaluation;
        network.batchSize = replacement.batchSize ?? 1;
        options.onBackend?.('wasm');
      })();
    }
    return fallingBack;
  };
  const evaluateActive = async (method, args) => {
    if (method === 'evaluateMany' && (active.batchSize ?? 1) <= 1) {
      // A GPU batch may already be in flight when the device fails. Retry
      // those leaves in order using the CPU's single-position entry point.
      const outputs = [];
      for (const item of args[0]) {
        outputs.push(await active.evaluate(item.board, item.mover, null,
          item.connect, item.chaosMode, item.repeated ?? 0));
      }
      return outputs;
    }
    return active[method](...args);
  };
  // Both entry points take the same route: a lost or failing WebGPU device
  // moves the network to WebAssembly once and the call is retried there.
  const runCurrent = async (method, args) => {
    if (deviceLost && active.backend === 'webgpu') await fallBackToWasm();
    try {
      return await evaluateActive(method, args);
    } catch (error) {
      if (active.backend !== 'webgpu') throw error;
      options.onBackendFailure?.(error);
      await fallBackToWasm();
      return evaluateActive(method, args);
    }
  };
  const queued = (method) => (...args) => {
    const result = evaluationQueue.then(() => runCurrent(method, args));
    evaluationQueue = result.catch(() => {});
    return result;
  };
  network.evaluate = queued('evaluate');
  network.evaluateMany = queued('evaluateMany');
  if (active.backend === 'webgpu') {
    options.device?.lost?.then(() => {
      deviceLost = true;
      options.onBackendFailure?.(new Error('WebGPU device lost'));
    }, () => {});
  }
  options.onBackend?.(network.backend);
  return network;
}

const WARMUP_EVALUATIONS = 6;
const TIMED_EVALUATIONS = 5;

/**
 * Median time of one evaluated position after warm-up, in milliseconds. The
 * first evaluations on WebGPU compile shaders and take far longer than the
 * rest. `positions` is how many positions each run evaluates, so a batched
 * run reports the per-position cost the search will actually pay.
 */
async function measureEvaluation(run, { signal, positions = 1 } = {}) {
  for (let warm = 0; warm < WARMUP_EVALUATIONS; warm += 1) {
    throwIfAborted(signal);
    await run();
    throwIfAborted(signal);
  }
  const times = [];
  for (let sample = 0; sample < TIMED_EVALUATIONS; sample += 1) {
    const started = performance.now();
    throwIfAborted(signal);
    await run();
    throwIfAborted(signal);
    times.push(performance.now() - started);
  }
  times.sort((a, b) => a - b);
  return times[Math.floor(times.length / 2)] / Math.max(1, positions);
}

const BUDGET_MS = 1500;
// The fewest simulations any searched move gets, on every device and
// backend. It is a floor on the work, not on the time: the budget alone gave
// a phone's WebAssembly two to nine simulations, which look barely past the
// network's own choice, while sixteen follow the line the search prefers
// about six plies deep (docs/NEURAL_CHAOS.md). A device too slow to fit them
// into BUDGET_MS takes longer over its move instead - up to sixteen times its
// evaluation time. A network that evaluates in batches has a higher floor
// of its own (minimumSimulations).
export const MIN_SIMULATIONS = 16;
// A backend that evaluates its leaves in batches gets its floor in batches:
// what this many full ones hold. A batch's leaves are chosen before any of
// them is evaluated, so a search of few batches learns little from its own
// results: on the strength fixture 16 simulations in batches of eight play
// the only winning move in 50 of 60 positions, no more than the network's
// first choice alone, 32 play 55 and 64 play 57
// (docs/NEURAL_CHAOS.md). Batches of two would cost a GPU about as many
// calls, each padded to a full batch (makeEvaluateMany), for a quarter of
// the search.
const MIN_BATCHES = 8;

/**
 * The fewest simulations a search on this network runs: MIN_SIMULATIONS, or
 * what MIN_BATCHES full batches hold where that is more. That is 16 on
 * WebAssembly, which evaluates one position at a time, and 64 on WebGPU.
 * simulationsFor plans no fewer, and neither Move now nor an overrun stops
 * a search before them (neural-app.js). A GPU too slow for the budget pays
 * up to nine or ten calls a move where sixteen simulations took three or
 * four: the root's, then the batches, and the first batch holds only as many
 * leaves as the root has moves. With fewer than eight, seven on the
 * standard board, the last simulations take one call more. Later in a game
 * it is fewer: a simulation that ends in a certain result, or in a position
 * the last search evaluated, needs no call.
 */
export function minimumSimulations(network) {
  return Math.max(MIN_SIMULATIONS, MIN_BATCHES * (network?.batchSize ?? 1));
}

// Batched evaluation made a simulation about four times cheaper, and 192 -
// the old ceiling, chosen when each one cost a whole network call - now fits
// in well under half the budget. Deeper search kept paying when this was
// set: against the solved tables, generation 324, the network shipped then
// (2026-09-10), misplayed 0.57% of chaos positions at 32 simulations, 0.33%
// at 128 and 0.26% at 256.
const MAX_SIMULATIONS = 512;

/**
 * How many simulations fit in about `BUDGET_MS`, given how fast this
 * device evaluates, and never fewer than the network's minimum. Deeper
 * search plays better (the figures are at MAX_SIMULATIONS and
 * OVERRUN_MIN_SIMULATIONS), so the aim is as many as the budget allows.
 */
export function simulationsFor(network) {
  const minimum = minimumSimulations(network);
  const perEvaluation = network?.perEvaluation ?? null;
  if (!perEvaluation || !Number.isFinite(perEvaluation) || perEvaluation <= 0) {
    return network?.backend === 'webgpu' ? Math.max(minimum, 128) : minimum;
  }
  const affordable = Math.round(BUDGET_MS / perEvaluation);
  return Math.max(minimum, Math.min(MAX_SIMULATIONS, affordable));
}

// The simulation count is fixed when a move starts, from the measured speed,
// but a GPU can slow down after that: saturated by other work, it can take 30
// to 130 s over a single move. Past three budgets the search stops where
// it is - though never before OVERRUN_MIN_SIMULATIONS, which keep most of what
// lookahead is worth: on solved chaos boards generation 65, the first network
// the site shipped (2026-09-03), misplayed 3.5% of positions with no search,
// 0.9% with 32 simulations and 0.5% with 128. A search planned for fewer than
// that runs them all, and none stops here before its network's minimum,
// whatever count it is given. On WebGPU that minimum is the higher bar, so a
// search there stops after 64 simulations at the earliest.
const OVERRUN_MS = 3 * BUDGET_MS;
const OVERRUN_MIN_SIMULATIONS = 32;

/** True once a search on `network` has run so far past its budget that it
 * should stop. */
export function searchOverran(elapsedMs, completed, simulations, network) {
  return elapsedMs >= OVERRUN_MS
    && completed >= Math.max(minimumSimulations(network), Math.min(simulations, OVERRUN_MIN_SIMULATIONS));
}

/**
 * Feeds the measured time of a finished search back into the budget, so a
 * GPU that slows down mid-game (other work starting on it) gets fewer
 * simulations next move, down to its minimum, rather than a move that takes
 * many seconds. A search cut short by searchOverran counts the same way: its
 * time and its evaluations are both what it really spent.
 */
export function recordSearch(network, elapsedMs, evaluations) {
  if (!network || typeof network !== 'object') return;
  if (!(evaluations > 0) || !(elapsedMs > 0)) return;
  const perSimulation = elapsedMs / evaluations;
  network.perEvaluation = network.perEvaluation > 0
    ? 0.5 * network.perEvaluation + 0.5 * perSimulation
    : perSimulation;
}
