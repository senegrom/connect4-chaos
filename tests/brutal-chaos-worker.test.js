import test from 'node:test';
import assert from 'node:assert/strict';
import { Worker } from 'node:worker_threads';

import { boardPieceCount } from '../src/ai.js';
import { choosePreparedMove, requireCertifiedChaosPolicy } from '../src/ai-worker.js';
import {
  ACTION_FLIP, ACTION_ROTATE_CCW, ACTION_ROTATE_CW, RED, YELLOW, applyAction, createBoard,
  immediateWinningActions, legalActions, positionKey, resolveActionOutcome,
} from '../src/engine.js';

// Starting a worker and loading its tables can take seconds on a slow CI
// machine; a hang still fails, and a passing test clears the timer at once.
const RESPONSE_TIMEOUT_MS = 10_000;

const CERTIFIED = 'chaos-certified-prefix';
const outcomeOf = (applied, player, action) => resolveActionOutcome(
  applied.board, 4, player, action.type, action.type === 'drop' ? applied : null,
);

/** Brutal's answer on `board`, as Yellow, in a round that began on `empty`. */
function brutalMove(empty, startingPlayer, board) {
  const counts = new Map([[positionKey(empty, startingPlayer, 4, true), 1]]);
  counts.set(positionKey(board, YELLOW, 4, true), 1);
  return choosePreparedMove({
    board, currentPlayer: YELLOW, connect: 4, chaosMode: true, startingPlayer, repetitionCounts: [...counts],
  }, { difficulty: 'brutal', aiPlayer: YELLOW });
}

test('Brutal follows its certificate in a 7x6 round it starts, whatever the opponent replies', async () => {
  const empty = createBoard(7, 6);
  const met = new Set();
  const turns = [empty];
  while (turns.length > 0) {
    const board = turns.pop();
    const { action, solver } = await brutalMove(empty, YELLOW, board);
    assert.equal(solver, CERTIFIED);
    const answered = applyAction(board, action, YELLOW);
    if (outcomeOf(answered, YELLOW, action).status !== 'playing') continue;
    for (const reply of legalActions(answered.board, true)) {
      const next = applyAction(answered.board, reply, RED);
      const outcome = outcomeOf(next, RED, reply);
      assert.notEqual(outcome.winner, RED);
      const key = positionKey(next.board, YELLOW, 4, true);
      if (outcome.status !== 'playing' || met.has(key) || boardPieceCount(next.board) > 7) continue;
      met.add(key);
      turns.push(next.board);
    }
  }
  assert.ok(met.size > 2000, `only ${met.size} positions met`);
});

test('Brutal leaves the certificate for its own search at 14 pieces', async () => {
  const empty = createBoard(7, 6);
  const seen = { certified: 0, searched: 0 };
  for (let round = 0; round < 12; round += 1) {
    let board = empty;
    for (let turn = 0; boardPieceCount(board) < 14; turn += 1) {
      const { action, solver } = await brutalMove(empty, YELLOW, board);
      assert.equal(solver, CERTIFIED);
      seen.certified += 1;
      const answered = applyAction(board, action, YELLOW).board;
      // An opponent who never hands Brutal a win, so that rounds last.
      const replies = legalActions(answered, true).map((reply) => applyAction(answered, reply, RED).board)
        .filter((after) => immediateWinningActions(after, YELLOW, 4, true).length === 0);
      board = replies[(round * 5 + turn * 3) % replies.length];
      if (!board) break;
    }
    if (!board || seen.searched === 2) continue;
    const { solver } = await brutalMove(empty, YELLOW, board);
    assert.notEqual(solver, CERTIFIED);
    seen.searched += 1;
  }
  assert.equal(seen.searched, 2);
  assert.ok(seen.certified > 60, `only ${seen.certified} certified turns`);
});

test('Brutal avoids the certificate\'s last drop where it loses at once', async () => {
  // Real rounds with 15 pieces: the certificate answers with a drop after which
  // Red wins, and Brutal stopped with an error. Each has a safe move.
  for (const [rows, columns, startingPlayer, pieces] of [
    [6, 7, YELLOW, '....../..Y.../..Y.../..R.../..Y..R/YRYY.R/YYYR.R'],
    [6, 7, RED, '...Y.../...Y.../..YY.../.RRR.../YRRY.../YYRY...'],
    [7, 6, YELLOW, '..Y.../..Y.../..Y.../..R.../..Y.../Y.YYRR/Y.YRRR'],
  ]) {
    const board = pieces.split('/').map((row) => [...row].map((cell) => '.RY'.indexOf(cell)));
    const { action, solver } = await brutalMove(createBoard(rows, columns), startingPlayer, board);
    assert.notEqual(solver, CERTIFIED);
    assert.deepEqual(immediateWinningActions(applyAction(board, action, YELLOW).board, RED, 4, true), []);
  }
});

test('an opponent who opens on 7x6 meets the certificate only by turning the empty board', async () => {
  const empty = createBoard(7, 6);
  for (const type of [ACTION_FLIP, ACTION_ROTATE_CW, ACTION_ROTATE_CCW]) {
    const { solver } = await brutalMove(empty, RED, applyAction(empty, { type }, RED).board);
    assert.equal(solver, CERTIFIED, type);
  }
  const dropped = applyAction(empty, { type: 'drop', column: 2 }, RED).board;
  assert.notEqual((await brutalMove(empty, RED, dropped)).solver, CERTIFIED);
});

test('the certified Brutal policy fails closed when a covered position is missing', () => {
  const policy = requireCertifiedChaosPolicy({
    fromBoundary: 0,
    boundary: 8,
    entryCount: 1,
    lookup() {
      return null;
    },
  });

  assert.throws(
    () => policy.lookup(createBoard(6, 7), YELLOW, YELLOW),
    /does not cover this reachable position/,
  );
});

function createPolicyLoadFailureWorker() {
  const workerModuleUrl = new URL('../src/ai-worker.js', import.meta.url).href;
  const source = `
    import { parentPort } from 'node:worker_threads';
    Object.defineProperty(globalThis, 'process', {
      value: undefined,
      configurable: true,
    });
    globalThis.fetch = async () => {
      throw new Error('forced certificate load failure');
    };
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

test('Brutal reports a certified-policy load failure instead of using heuristic search', async (context) => {
  const worker = createPolicyLoadFailureWorker();
  context.after(() => worker.terminate());

  const board = createBoard(6, 7);
  board[5][3] = RED;
  const initialBoard = createBoard(6, 7);
  const requestId = 901;

  const response = await new Promise((resolve, reject) => {
    const timeout = setTimeout(
      () => reject(new Error('Brutal certificate failure response timed out.')),
      RESPONSE_TIMEOUT_MS,
    );
    worker.once('error', reject);
    worker.on('message', (message) => {
      if (message.requestId !== requestId || !['error', 'result'].includes(message.kind)) return;
      clearTimeout(timeout);
      resolve(message);
    });
    worker.postMessage({
      requestId,
      position: {
        board,
        currentPlayer: YELLOW,
        connect: 4,
        chaosMode: true,
        startingPlayer: RED,
        repetitionCounts: [
          [positionKey(initialBoard, RED, 4, true), 1],
          [positionKey(board, YELLOW, 4, true), 1],
        ],
      },
      options: { difficulty: 'brutal', aiPlayer: YELLOW },
    });
  });

  assert.equal(response.kind, 'error');
  assert.match(response.error, /Could not load the certified Brutal Chaos policy/);
  assert.match(response.error, /forced certificate load failure/);
});
