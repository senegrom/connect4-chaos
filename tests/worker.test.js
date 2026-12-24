import test from 'node:test';
import assert from 'node:assert/strict';
import { Worker } from 'node:worker_threads';

import { RED, YELLOW, createBoard, positionKey } from '../src/engine.js';

// Starting a worker, loading its tables and searching can take seconds on a
// busy machine; a hang still fails, and a passing test clears the timer at once.
const RESPONSE_TIMEOUT_MS = 60_000;

function createBrowserWorkerShim() {
  const workerModuleUrl = new URL('../src/ai-worker.js', import.meta.url).href;
  const source = `
    import { parentPort } from 'node:worker_threads';
    globalThis.self = {
      addEventListener(type, listener) {
        if (type === 'message') {
          parentPort.on('message', (data) => listener({ data }));
        }
      },
      postMessage(message) {
        parentPort.postMessage(message);
      },
    };
    await import(${JSON.stringify(workerModuleUrl)});
  `;

  return new Worker(new URL(`data:text/javascript,${encodeURIComponent(source)}`), {
    type: 'module',
  });
}

test('the browser worker returns a legal AI action with the matching request id', async (context) => {
  const worker = createBrowserWorkerShim();
  context.after(() => worker.terminate());

  const board = createBoard(6, 7);
  board[5][3] = RED;
  const requestId = 42;
  const currentPlayer = YELLOW;

  const messages = await new Promise((resolve, reject) => {
    const received = [];
    const timeout = setTimeout(() => reject(new Error('AI worker response timed out.')), RESPONSE_TIMEOUT_MS);
    worker.once('error', reject);
    worker.on('message', (message) => {
      received.push(message);
      if (message.kind === 'result' || message.kind === 'error') {
        clearTimeout(timeout);
        resolve(received);
      }
    });
    worker.postMessage({
      requestId,
      position: {
        board,
        currentPlayer,
        connect: 4,
        chaosMode: false,
        repetitionCounts: [[positionKey(board, currentPlayer, 4, false), 1]],
      },
      options: {
        difficulty: 'medium',
        aiPlayer: YELLOW,
        maximumDepth: 4,
      },
    });
  });

  assert.deepEqual(messages.filter((message) => message.kind === 'phase').map((message) => message.phase), ['loading', 'searching']);
  const progress = messages.filter((message) => message.kind === 'progress');
  const response = messages.at(-1);

  assert.equal(response.requestId, requestId);
  assert.equal(response.kind, 'result');
  assert.equal(response.error, undefined);
  assert.ok(progress.length >= 1);
  assert.ok(progress.every((message) => message.progress.depth >= 1));
  assert.equal(response.result.action.type, 'drop');
  assert.ok(response.result.action.column >= 0 && response.result.action.column < 7);
});

test('the browser worker avoids the bounded-search opening rotation regression', async (context) => {
  const worker = createBrowserWorkerShim();
  context.after(() => worker.terminate());

  const board = createBoard(6, 7);
  board[5] = [YELLOW, RED, 0, RED, RED, 0, YELLOW];
  const requestId = 77;

  const response = await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('Chaos worker response timed out.')), RESPONSE_TIMEOUT_MS);
    worker.once('error', reject);
    worker.on('message', (message) => {
      if (message.requestId !== requestId || !['error', 'result'].includes(message.kind)) return;
      clearTimeout(timeout);
      if (message.kind === 'error') reject(new Error(message.error));
      else resolve(message);
    });
    worker.postMessage({
      requestId,
      position: {
        board,
        currentPlayer: YELLOW,
        connect: 4,
        chaosMode: true,
        repetitionCounts: [[positionKey(board, YELLOW, 4, true), 1]],
      },
      options: {
        difficulty: 'brutal',
        aiPlayer: YELLOW,
        maximumDepth: 3,
        quiescenceDepth: 2,
        chaosExactEmptyThreshold: 0,
      },
    });
  });

  assert.equal(response.kind, 'result');
  assert.deepEqual(response.result.action, { type: 'drop', column: 2 });
  assert.equal(response.result.depth, 3);
});

test('one browser worker handles consecutive AI requests', async (context) => {
  const worker = createBrowserWorkerShim();
  context.after(() => worker.terminate());

  const ask = (requestId, column) => new Promise((resolve, reject) => {
    const board = createBoard(6, 7);
    board[5][column] = RED;
    const currentPlayer = YELLOW;
    const timeout = setTimeout(() => reject(new Error(`AI worker request ${requestId} timed out.`)), RESPONSE_TIMEOUT_MS);
    const onError = (error) => {
      clearTimeout(timeout);
      worker.off('message', onMessage);
      reject(error);
    };
    const onMessage = (message) => {
      if (message.requestId !== requestId || !['error', 'result'].includes(message.kind)) return;
      clearTimeout(timeout);
      worker.off('error', onError);
      worker.off('message', onMessage);
      if (message.kind === 'error') reject(new Error(message.error));
      else resolve(message.result);
    };
    worker.once('error', onError);
    worker.on('message', onMessage);
    worker.postMessage({
      requestId,
      position: {
        board,
        currentPlayer,
        connect: 4,
        chaosMode: false,
        repetitionCounts: [[positionKey(board, currentPlayer, 4, false), 1]],
      },
      options: { difficulty: 'medium', aiPlayer: YELLOW, maximumDepth: 3 },
    });
  });

  const first = await ask(101, 3);
  const second = await ask(102, 2);
  for (const result of [first, second]) {
    assert.equal(result.action.type, 'drop');
    assert.ok(result.action.column >= 0 && result.action.column < 7);
  }
});

test('the browser worker searches standard Chaos for Brutal from the first move', async (context) => {
  const worker = createBrowserWorkerShim();
  context.after(() => worker.terminate());

  const board = createBoard(6, 7);
  const messages = await new Promise((resolve, reject) => {
    const received = [];
    const timeout = setTimeout(() => reject(new Error('Brutal Chaos response timed out.')), RESPONSE_TIMEOUT_MS);
    worker.once('error', reject);
    worker.on('message', (message) => {
      received.push(message);
      if (!['error', 'result'].includes(message.kind)) return;
      clearTimeout(timeout);
      resolve(received);
    });
    worker.postMessage({
      requestId: 202,
      position: { board, currentPlayer: YELLOW, connect: 4, chaosMode: true, startingPlayer: YELLOW,
        repetitionCounts: [[positionKey(board, YELLOW, 4, true), 1]] },
      options: { difficulty: 'brutal', aiPlayer: YELLOW },
    });
  });

  const { kind, result } = messages.at(-1);
  assert.equal(kind, 'result');
  assert.equal(result.action.type, 'drop');
  assert.ok(result.depth >= 4 && result.nodes > 500, `depth ${result.depth}, ${result.nodes} nodes`);
  // A table on its way reports how much of it has arrived.
  assert.ok(messages.every((message) => message.loaded === undefined));
  // Move now can play the first of these: nobody has to wait for the last.
  assert.equal(messages.find((message) => message.kind === 'progress').progress.depth, 1);
});

test('the browser worker reports why a table could not be loaded', async (context) => {
  const worker = createBrowserWorkerShim();
  context.after(() => worker.terminate());

  const response = await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('Load failure response timed out.')), RESPONSE_TIMEOUT_MS);
    worker.once('error', reject);
    worker.on('message', (message) => {
      if (!['error', 'result'].includes(message.kind)) return;
      clearTimeout(timeout);
      resolve(message);
    });
    worker.postMessage({
      requestId: 901,
      position: { board: createBoard(5, 5), currentPlayer: RED, startingPlayer: RED, connect: 4, chaosMode: false },
      options: { difficulty: 'perfect', aiPlayer: RED,
        manifestUrl: new URL('./no-such-catalog/manifest.json', import.meta.url).href },
    });
  });

  assert.equal(response.requestId, 901);
  assert.equal(response.kind, 'error');
  assert.match(response.error, /^Could not load the verified Perfect classic policy: /);
});

test('the browser worker returns a proved Perfect Chaos endgame move', async (context) => {
  const worker = createBrowserWorkerShim();
  context.after(() => worker.terminate());

  const board = [
    [RED, RED, RED, YELLOW, RED, 0, 0],
    [YELLOW, YELLOW, YELLOW, RED, YELLOW, 0, 0],
    [YELLOW, RED, YELLOW, RED, YELLOW, RED, 0],
    [YELLOW, RED, RED, RED, YELLOW, YELLOW, 0],
    [RED, YELLOW, YELLOW, YELLOW, RED, YELLOW, YELLOW],
    [RED, RED, YELLOW, YELLOW, RED, RED, RED],
  ];
  const requestId = 303;

  const response = await new Promise((resolve, reject) => {
    const timeout = setTimeout(() => reject(new Error('Perfect Chaos worker response timed out.')), RESPONSE_TIMEOUT_MS);
    worker.once('error', reject);
    worker.on('message', (message) => {
      if (message.requestId !== requestId || !['error', 'result'].includes(message.kind)) return;
      clearTimeout(timeout);
      if (message.kind === 'error') reject(new Error(message.error));
      else resolve(message);
    });
    worker.postMessage({
      requestId,
      position: {
        board,
        currentPlayer: RED,
        connect: 4,
        chaosMode: true,
        repetitionCounts: [[positionKey(board, RED, 4, true), 1]],
      },
      options: { difficulty: 'perfect', aiPlayer: RED },
    });
  });

  assert.equal(response.kind, 'result');
  assert.equal(response.result.solver, 'chaos-exact-graph');
  assert.equal(response.result.solved, true);
  assert.deepEqual(response.result.action, { type: 'rotateCW' });
});
