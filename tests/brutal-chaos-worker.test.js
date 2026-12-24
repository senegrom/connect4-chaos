import test from 'node:test';
import assert from 'node:assert/strict';
import { Worker } from 'node:worker_threads';

import { boardPieceCount } from '../src/ai.js';
import { choosePreparedMove, requireCertifiedChaosPolicy } from '../src/ai-worker.js';
import { PERFECT_CHAOS_ROLE_SECOND, loadPerfectChaosPolicy } from '../src/perfect-chaos-prefix.js';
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

const boardOf = (text) => text.split('/').map((row) => [...row].map((cell) => '.RY'.indexOf(cell)));

/** Brutal's answer on `board`, as Yellow, in a round that began on `empty`. */
function brutalMove(empty, startingPlayer, board, options = {}) {
  const counts = new Map([[positionKey(empty, startingPlayer, 4, true), 1]]);
  counts.set(positionKey(board, YELLOW, 4, true), 1);
  return choosePreparedMove({
    board, currentPlayer: YELLOW, connect: 4, chaosMode: true, startingPlayer, repetitionCounts: [...counts],
  }, { difficulty: 'brutal', aiPlayer: YELLOW, ...options });
}

test('a certificate covers a 7x6 round that Brutal starts, whatever the opponent replies', async () => {
  const empty = createBoard(7, 6);
  const layer = await loadPerfectChaosPolicy(PERFECT_CHAOS_ROLE_SECOND, 0);
  const met = new Set();
  const turns = [empty];
  while (turns.length > 0) {
    const board = turns.pop();
    const entry = layer.lookup(board, YELLOW, YELLOW);
    assert.ok(entry, positionKey(board, YELLOW, 4, true));
    // Later turns also look for a forced win, which takes too long to ask here.
    if (boardPieceCount(board) < 5) {
      const { action, solver } = await brutalMove(empty, YELLOW, board);
      assert.deepEqual([solver, action], [CERTIFIED, entry.action]);
    }
    const answered = applyAction(board, entry.action, YELLOW);
    if (outcomeOf(answered, YELLOW, entry.action).status !== 'playing') continue;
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

test('Brutal takes a forced win that its certificate lets go', async () => {
  // Turns of simulated rounds. After the winning move Brutal can win at once,
  // whatever the reply; after the certified one it cannot.
  for (const [rows, columns, startingPlayer, pieces] of [
    [6, 7, RED, '....../....../....../....../....../Y...../RYY..R'],
    [6, 7, RED, '....../....../....../R.R.../YYY.../YRY.../RYY...'],
    [6, 7, YELLOW, '....../....../....../..Y.../..R.../YYY.../RRY.R.'],
    [7, 6, YELLOW, '....../....../R...../Y...../YR..../YYY.../RYR...'],
  ]) {
    const board = boardOf(pieces);
    const reported = [];
    const { action, solver } = await brutalMove(createBoard(rows, columns), startingPlayer, board,
      { onIteration: (progress) => reported.push(progress) });
    assert.notEqual(solver, CERTIFIED, pieces);
    const after = applyAction(board, action, YELLOW).board;
    for (const reply of legalActions(after, true)) {
      const next = applyAction(after, reply, RED);
      if (outcomeOf(next, RED, reply).winner === YELLOW) continue;
      assert.notDeepEqual(immediateWinningActions(next.board, YELLOW, 4, true), [], `${pieces} ${reply.type}`);
    }
    // Move now plays what was reported last: the certified move.
    assert.deepEqual(reported.map((progress) => progress.solver), [CERTIFIED]);
    assert.notDeepEqual(reported[0].action, action);
  }
});

test('without a forced win Brutal plays the certified move, until 14 pieces are placed', async () => {
  const empty = createBoard(7, 6);
  const early = boardOf('....../....../..Y.../R.R.../Y.Y.../YRY.../YRY..R');
  const { action, solver } = await brutalMove(empty, YELLOW, early);
  const layer = await loadPerfectChaosPolicy(PERFECT_CHAOS_ROLE_SECOND, 12);
  assert.deepEqual([solver, action], [CERTIFIED, layer.lookup(early, YELLOW, YELLOW).action]);
  const late = boardOf('....../..Y.../..Y.../R.R.../Y.Y.../YRY..R/YRY..R');
  assert.notEqual((await brutalMove(empty, YELLOW, late)).solver, CERTIFIED);
});

test('Brutal stays on its certificate where a win starts with the certified move', async () => {
  const board = boardOf('....../....../....../....../Y...../RYY.../RRYR..');
  const { action, solver } = await brutalMove(createBoard(6, 7), RED, board);
  assert.deepEqual([solver, action], [CERTIFIED, { type: 'drop', column: 2 }]);
});

test('Brutal looks for a win exactly as deep as its later turns will', async () => {
  // Six drops deep, no less, this turn is won by another move than the certified one.
  const won = await brutalMove(createBoard(6, 7), YELLOW, boardOf('....../....../....../...R../...Y../...YRR/.YRYYY'));
  assert.notEqual(won.solver, CERTIFIED);
  assert.deepEqual(won.action, { type: 'drop', column: 2 });
  // This one takes a seventh. A later turn could lose sight of such a win, and
  // the certificate would be gone.
  const open = await brutalMove(createBoard(6, 7), RED, boardOf('......./......./R....../Y....../YYR..../RYYR...'));
  assert.deepEqual([open.solver, open.action], [CERTIFIED, { type: 'drop', column: 1 }]);
});

test('Brutal avoids the certificate\'s last drop where it loses at once', async () => {
  // Real rounds with 15 pieces: the certificate answers with a drop after which
  // Red wins, and Brutal stopped with an error. Each has a safe move.
  for (const [rows, columns, startingPlayer, pieces] of [
    [6, 7, YELLOW, '....../..Y.../..Y.../..R.../..Y..R/YRYY.R/YYYR.R'],
    [6, 7, RED, '...Y.../...Y.../..YY.../.RRR.../YRRY.../YYRY...'],
    [7, 6, YELLOW, '..Y.../..Y.../..Y.../..R.../..Y.../Y.YYRR/Y.YRRR'],
  ]) {
    const board = boardOf(pieces);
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
