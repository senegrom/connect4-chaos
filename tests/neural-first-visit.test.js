import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

import { reloadIsolates } from '../src/cross-origin-isolation.js';
import { downloadAgreed } from '../src/download-gate.js';
import { createNeuralClient } from '../src/neural-client.js';

// The service worker that isolates the page, which WebAssembly needs for its
// threads, comes too late for the visit that installs it. So a player who
// agrees to the neural download on that visit agrees to one reload as well.
const PAGE = 'https://senegrom.github.io/connect4-chaos/';
const ISOLATED = { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' };

/** A browser of these properties, whose page is answered by `answer`; returns what was asked for. */
function browser(t, { cores = 4, gpu = undefined, answer = () => new Response('', { headers: ISOLATED }), ...options } = {}) {
  const asked = [];
  const globals = { crossOriginIsolated: 'isolated' in options ? options.isolated : false, top: options.framed ? {} : globalThis.self,
    location: { href: PAGE }, navigator: { hardwareConcurrency: cores, gpu },
    fetch: async (url, options) => { asked.push([url, options.cache, options.signal instanceof AbortSignal]); return answer(); } };
  for (const [name, value] of Object.entries(globals)) {
    const own = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
    t.after(() => (own ? Object.defineProperty(globalThis, name, own) : delete globalThis[name]));
  }
  return asked;
}

test('a reload isolates the page only once its service worker answers for it', async (t) => {
  const asked = browser(t);
  assert.equal(await reloadIsolates(), true);
  assert.deepEqual(asked, [[PAGE, 'no-cache', true]], 'the page itself, from the site, for a limited time');
  for (const [what, answer] of [
    ['no worker yet, or ?coi=off', () => new Response('')],
    ['half of the headers', () => new Response('', { headers: { 'Cross-Origin-Opener-Policy': 'same-origin' } })],
    ['a site that is down', () => new Response('', { status: 503, headers: ISOLATED })],
    ['no connection', () => { throw new TypeError('Failed to fetch'); }],
  ]) {
    browser(t, { answer });
    assert.equal(await reloadIsolates(), false, what);
  }
  // Isolated already, in a browser that isolates no page, or in another page's frame: nothing to ask.
  for (const page of [{ isolated: true }, { isolated: undefined }, { framed: true }]) {
    const none = browser(t, page);
    assert.equal(await reloadIsolates(), false);
    assert.deepEqual(none, []);
  }
});

test('a reload adds threads only to a network that runs on the CPU, with cores to spare', async (t) => {
  const adapter = (value) => ({ requestAdapter: async () => value });
  for (const [what, expected, page, options] of [
    ['a phone, where the network keeps off the GPU', true, { gpu: adapter({}) }, { allowWebgpu: false }],
    ['a computer without WebGPU', true, {}, { allowWebgpu: true }],
    ['one whose browser finds no adapter', true, { gpu: adapter(null) }, { allowWebgpu: true }],
    ['one whose GPU failed in this tab', true, { gpu: adapter({}) }, { allowWebgpu: true, avoided: true }],
    ['a computer with a GPU', false, { gpu: adapter({}) }, { allowWebgpu: true }],
    ['a page with its threads already', false, { isolated: true }, { allowWebgpu: false }],
    ['two cores, which leave one thread', false, { cores: 2 }, { allowWebgpu: false }],
    ['a visit without the service worker', false, { answer: () => new Response('') }, { allowWebgpu: false }],
  ]) {
    const asked = browser(t, page);
    const client = createNeuralClient({ createWorker: () => assert.fail('no worker before the answer'),
      allowWebgpu: options.allowWebgpu, guard: { avoided: () => Boolean(options.avoided), failed() {} } });
    assert.equal(await client.reloadAddsThreads(), expected, what);
    if (!expected && !page.answer) assert.deepEqual(asked, [], `${what}: the site is not asked`);
  }
});

/** One neural turn that has to ask for the download, and what it did. */
async function firstTurn({ helps = [true, true], before = false, answer = true, kept = true, safe = true, elsewhere = false, cancel = 0 } = {}) {
  const source = readFileSync(new URL('../src/neural-app.js', import.meta.url), 'utf8');
  const did = [];
  let agreed = before;
  let looks = 0;
  const controller = new AbortController();
  const context = vm.createContext({ DOWNLOAD_BYTES: { model: 1, runtime: 1 }, immediateWinningActions: () => [],
    neuralLoadState: () => 'idle', waitFor: (promise) => promise, downloadAgreed: () => agreed,
    async reloadAddsThreads() {
      did.push('looked');
      if (elsewhere) agreed = true;
      if (cancel === looks + 1) controller.abort();
      return helps[looks++];
    },
    async requestDownload({ description }) {
      if (agreed) return true;
      did.push(description.includes('reloads') ? 'asked for both' : 'asked');
      agreed = answer && kept;
      return answer;
    },
    showDownloadProgress: () => ({ close() {} }),
    loadNeuralNetwork: async () => { did.push('loaded'); throw new Error('no network in this test'); } });
  vm.runInContext(source.slice(source.indexOf('export async function')).replace('export ', ''), context);
  await context.runNeuralRequest({ controller, position: { board: [[0]], currentPlayer: 2, connect: 4, chaosMode: false } }, {
    isCurrent: () => true, fail: () => did.push('gave up'), checkBuild: async () => did.push('checked the build'),
    canReload: () => safe, reload: () => did.push('reloaded'),
  });
  return did;
}

test('the first yes to the neural download reloads the page before it, and only that one', async () => {
  const start = ['checked the build', 'loaded', 'gave up'];
  assert.deepEqual(await firstTurn(), ['looked', 'asked for both', 'looked', 'reloaded'], 'the reloaded page goes on');
  assert.deepEqual(await firstTurn({ before: true }), start, 'agreed before: nothing is asked, nothing reloads');
  assert.deepEqual(await firstTurn({ helps: [false] }), ['looked', 'asked', ...start], 'no threads to gain');
  assert.deepEqual(await firstTurn({ safe: false }), ['asked', ...start], 'a reload would lose something');
  assert.deepEqual(await firstTurn({ elsewhere: true }), ['looked', ...start], 'agreed to in another window: nobody here was asked');
  assert.deepEqual(await firstTurn({ answer: false }), ['looked', 'asked for both', 'gave up']);
  assert.deepEqual(await firstTurn({ kept: false }), ['looked', 'asked for both', ...start],
    'a browser that keeps no answer would ask and reload for ever');
  assert.deepEqual(await firstTurn({ helps: [true, false] }), ['looked', 'asked for both', 'looked', ...start],
    'the connection went while the question was open');
  assert.deepEqual(await firstTurn({ cancel: 1 }), ['looked'], 'Undo meanwhile: no question');
  assert.deepEqual(await firstTurn({ cancel: 2 }), ['looked', 'asked for both', 'looked'], 'Undo after the yes: no reload');
});

test('an answer the browser cannot read is no agreement', (t) => {
  const own = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
  t.after(() => (own ? Object.defineProperty(globalThis, 'localStorage', own) : delete globalThis.localStorage));
  Object.defineProperty(globalThis, 'localStorage', { get() { throw new DOMException('Storage blocked', 'SecurityError'); }, configurable: true });
  assert.equal(downloadAgreed('neural-opponent'), false);
});

test('the page reloads only where that loses neither the round nor the scores', async () => {
  const source = readFileSync(new URL('../src/app.js', import.meta.url), 'utf8');
  const start = source.indexOf('async function runNeuralMove(');
  const move = source.slice(start, source.indexOf('\n}\n', start) + 2).replace("import('./neural-app.js')", 'importNeuralApp()');
  for (const [saved, standingScoreWarning] of [[true, ''], [false, ''], [true, 'Scores are available in this tab only']]) {
    let hooks;
    let reloads = 0;
    const request = { id: 1, roundVersion: 0 };
    const context = vm.createContext({ state: { aiRequest: request, aiRequestId: 1, version: 0 },
      siteBuild: { ensureCurrent: async () => {} },
      importNeuralApp: async () => ({ runNeuralRequest: async (_request, callbacks) => { hooks = callbacks; } }),
      standingScoreWarning, saveRound: () => saved, reloadPage() { reloads += 1; } });
    vm.runInContext(move, context);
    await context.runNeuralMove(request);
    assert.equal(hooks.canReload(), saved && !standingScoreWarning);
    hooks.reload();
    assert.equal(reloads, 1, 'through reloadPage, which has the reloaded page play the turn on');
  }
});
