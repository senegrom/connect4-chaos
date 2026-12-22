import assert from 'node:assert/strict';
import test from 'node:test';
import { readFile } from 'node:fs/promises';
import vm from 'node:vm';
import * as chaosComplete from '../src/perfect-chaos-complete.js';
import { perfectClassicRole } from '../src/perfect-classic-policy.js';
import { releaseUrl } from '../src/data-loader.js';
import {
  ACTION_ROTATE_CW, applyAction, boardDimensions, createBoard, RED, YELLOW,
} from '../src/engine.js';

const MANIFEST_URL = new URL('../data/perfect-chaos-complete/manifest.json', import.meta.url);

// Runs the shipped gate in front of Perfect Chaos tables, not a pattern match
// on its source: a regex over it also matched the inner download catch, and
// passed with the outer catch falling through to the worker. `page` replaces
// what the gate uses of the page, the download dialog included. `config` is the
// round's setup, by default the shape its board has now.
async function gate(loadManifest, { position, config, ...page } = {}) {
  const source = await readFile(new URL('../src/app.js', import.meta.url), 'utf8');
  const start = source.indexOf('async function gateExactTableThenPost(');
  // A module function run as a script: its import.meta and imports are
  // supplied by the harness.
  const body = source.slice(start, source.indexOf('\n}\n', start) + 2)
    .replaceAll('import.meta.url', 'moduleUrl');
  const manifest = JSON.parse(await readFile(MANIFEST_URL));
  // By default 4x4 Connect-3 with the AI moving first: a 3.5 KB table, below
  // the size that asks before downloading.
  const request = { id: 1, controller: new AbortController(), retrying: false, options: {},
    position: position ?? { board: createBoard(4, 4), startingPlayer: YELLOW, connect: 3 } };
  const calls = [];
  const context = vm.createContext({
    state: { aiRequest: request, aiRequestId: 1, config: config ?? boardDimensions(request.position.board) },
    YELLOW, URL, releaseUrl,
    AbortController, setTimeout, clearTimeout,
    moduleUrl: new URL('../src/app.js', import.meta.url).href, loadedExactTables: new Set(),
    LARGE_TABLE_BYTES: 8_000_000, TABLE_DOWNLOAD_STALL_MS: 60_000,
    settings: { acceptCatalog() {} }, siteBuild: { async ensureCurrent() {} },
    requestDownload: () => assert.fail('no download for a small table'),
    ...chaosComplete, perfectClassicRole, loadPerfectChaosCompleteManifest: async () => loadManifest(manifest),
    postToWorker: () => calls.push('worker'),
    stopAiWithError: (message) => calls.push(`stopped: ${message}`),
    ...page,
  });
  vm.runInContext(body, context);
  await context.gateExactTableThenPost(request);
  return calls;
}

// The AI's first move of a Connect-4 round the human opened on `config`, 4x6 or
// 6x4: Yellow plays second, from a table large enough to be asked for before it
// downloads.
async function largeTableGate(config, board = createBoard(config.rows, config.cols)) {
  const seen = [];
  const calls = await gate((manifest) => manifest, {
    config,
    position: { board, startingPlayer: RED, connect: 4 },
    requestDownload: async ({ title }) => { seen.push(['asked', title]); return true; },
    showDownloadProgress: ({ title }) => { seen.push(['progress', title]); return { update() {}, close() {} }; },
    fetchWithProgress: async (url) => { seen.push(['fetched', url]); return new ArrayBuffer(8); },
  });
  return { seen, calls };
}

test('Perfect Chaos consent gate fails closed when the catalog cannot be checked', async () => {
  const calls = await gate(() => { throw new Error('catalog unavailable'); });
  assert.equal(calls.length, 1);
  assert.match(calls[0], /^stopped: .*could not be checked.*catalog unavailable/);
  assert.ok(!calls.includes('worker'), 'nothing may reach the worker without an authorised catalog entry');
});

test('the same gate passes a checked small table straight to the worker', async () => {
  // The harness sees postToWorker, so the test above cannot pass by missing it.
  assert.deepEqual(await gate((manifest) => manifest), ['worker']);
});

// A rotation is legal on any board that is not full, the empty one included, so
// the AI can face 6x4 in a round set up as 4x6, and 4x6 in one set up as 6x4.
// Each round keeps the certificate it started with: the other one was solved
// from another empty board.
test('a round keeps the table of the shape it began on, however the board lies', async () => {
  const manifest = JSON.parse(await readFile(MANIFEST_URL));
  for (const config of [{ rows: 4, cols: 6 }, { rows: 6, cols: 4 }]) {
    const entry = manifest.policies.find((policy) => policy.rows === config.rows && policy.columns === config.cols
      && policy.connect === 4 && policy.role === 2);
    const upright = createBoard(config.rows, config.cols);
    const turned = applyAction(upright, { type: ACTION_ROTATE_CW }, RED).board;
    assert.deepEqual(boardDimensions(turned), { rows: config.cols, cols: config.rows });
    for (const board of [upright, turned]) {
      const { seen, calls } = await largeTableGate(config, board);
      const title = `Perfect ${config.rows}×${config.cols} Chaos`;
      assert.deepEqual(seen.filter(([step]) => step !== 'fetched'), [['asked', title], ['progress', title]]);
      assert.deepEqual(calls, ['worker']);
      // Downloaded by the release its catalog lists.
      const fetched = new URL(seen.find(([step]) => step === 'fetched')[1]);
      assert.equal(fetched.pathname, new URL(entry.file, MANIFEST_URL).pathname);
      assert.equal(fetched.searchParams.get('v'), entry.sha256.slice(0, 12));
    }
  }
});
