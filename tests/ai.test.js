import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

import { chooseMove, overflowLayerKey } from '../src/ai.js';
import * as bitboard from '../src/bitboard.js';
import * as evaluation from '../src/board-evaluation.js';
import { evaluateBoard } from '../src/board-evaluation.js';
import * as chaosMirror from '../src/chaos-mirror.js';
import * as chaosSolver from '../src/chaos-solver.js';
import * as classicSolver from '../src/classic-solver.js';
import * as engine from '../src/engine.js';
import {
  ACTION_DROP,
  ACTION_FLIP,
  ACTION_ROTATE_CCW,
  ACTION_ROTATE_CW,
  RED,
  YELLOW,
  applyAction,
  getDropRow,
  hasWinFrom,
  immediateWinningActions,
  legalActions,
  positionKey,
  winningCells,
} from '../src/engine.js';

function emptyBoard(rows = 6, cols = 7) {
  return Array.from({ length: rows }, () => Array(cols).fill(0));
}

function winningDropColumns(board, player, connect = 4) {
  const columns = [];
  for (let column = 0; column < board[0].length; column += 1) {
    const row = getDropRow(board, column);
    if (row < 0) continue;
    board[row][column] = player;
    const wins = hasWinFrom(board, row, column, player, connect);
    board[row][column] = 0;
    if (wins) columns.push(column);
  }
  return columns;
}

function position(board, overrides = {}) {
  const currentPlayer = overrides.currentPlayer ?? YELLOW;
  const connect = overrides.connect ?? 4;
  const chaosMode = overrides.chaosMode ?? false;
  return {
    board,
    currentPlayer,
    connect,
    chaosMode,
    repetitionCounts: [[positionKey(board, currentPlayer, connect, chaosMode), 1]],
  };
}

test('easy AI takes an immediate win', () => {
  const board = emptyBoard();
  board[5] = [YELLOW, YELLOW, YELLOW, 0, RED, RED, RED];

  const result = chooseMove(position(board), { difficulty: 'easy', random: () => 0 });
  assert.deepEqual(result.action, { type: ACTION_DROP, column: 3 });
});

test('easy AI blocks an immediate human win', () => {
  const board = emptyBoard();
  board[5] = [RED, RED, RED, 0, YELLOW, YELLOW, 0];

  const result = chooseMove(position(board), { difficulty: 'easy', random: () => 0 });
  assert.deepEqual(result.action, { type: ACTION_DROP, column: 3 });
});

test('easy AI recognises a winning chaos transform', () => {
  const board = [
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, RED, 0, 0],
    [0, 0, YELLOW, YELLOW, RED, 0, 0],
    [YELLOW, YELLOW, RED, RED, RED, 0, 0],
  ];

  const result = chooseMove(position(board, { chaosMode: true }), {
    difficulty: 'easy',
    random: () => 0,
  });
  assert.deepEqual(result.action, { type: ACTION_FLIP });
});

test('depth-limited AI completes the requested search depth', () => {
  const board = emptyBoard();
  const result = chooseMove(position(board), {
    difficulty: 'hard',
    maximumDepth: 5,
  });

  assert.ok(result.action);
  assert.equal(result.action.type, ACTION_DROP);
  assert.ok(result.action.column >= 0 && result.action.column < 7);
  assert.ok(result.depth >= 1);
  assert.ok(result.nodes > 0);
});

test('standard 7x6 classic positions route through the bitboard solver', () => {
  const result = chooseMove(position(emptyBoard()), {
    difficulty: 'medium',
    maximumDepth: 4,
  });
  assert.equal(result.solver, 'bitboard');
  assert.equal(result.depth, 4);
  assert.deepEqual(result.action, { type: ACTION_DROP, column: 3 });
});

test('the evaluator rewards central control for the AI', () => {
  const centreBoard = emptyBoard();
  const edgeBoard = emptyBoard();
  centreBoard[5][3] = YELLOW;
  edgeBoard[5][0] = YELLOW;

  assert.ok(evaluateBoard(centreBoard, 4, YELLOW) > evaluateBoard(edgeBoard, 4, YELLOW));
});

test('the selected move can be applied to the searched position', () => {
  const board = emptyBoard();
  board[5][3] = RED;
  const result = chooseMove(position(board), {
    difficulty: 'medium',
    maximumDepth: 4,
  });

  const applied = applyAction(board, result.action, YELLOW);
  assert.ok(applied);
  assert.equal(applied.board.flat().filter((cell) => cell === YELLOW).length, 1);
});

// A classic 6x7 Connect 4 position goes to the bitboard search (bitboard.js),
// never to the generic classic search, which has its own tests further down.
test('tactical extension in the bitboard search rejects a horizon move that concedes an immediate win', () => {
  const board = [
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, YELLOW, 0, RED, RED, 0, 0],
    [YELLOW, RED, YELLOW, RED, YELLOW, 0, RED],
    [RED, RED, YELLOW, YELLOW, YELLOW, 0, RED],
    [YELLOW, YELLOW, RED, RED, RED, 0, YELLOW],
  ];

  const result = chooseMove(position(board), {
    difficulty: 'medium',
    maximumDepth: 1,
  });
  const next = applyAction(board, result.action, YELLOW);

  assert.deepEqual(result.action, { type: ACTION_DROP, column: 5 });
  assert.deepEqual(winningDropColumns(next.board, RED), []);
});

test('the bitboard search never concedes an immediate win when a safe move exists', () => {
  const board = [[0,0,0,0,0,0,0],[0,0,0,0,0,0,0],[0,YELLOW,0,RED,RED,0,0],[YELLOW,RED,YELLOW,RED,YELLOW,0,RED],[RED,RED,YELLOW,YELLOW,YELLOW,0,RED],[YELLOW,YELLOW,RED,RED,RED,0,YELLOW]];
  for (const difficulty of ['medium', 'hard']) {
    const result = chooseMove(position(board), { difficulty, maximumDepth: 2 });
    const next = applyAction(board, result.action, YELLOW);
    assert.deepEqual(winningDropColumns(next.board, RED), [], difficulty);
  }
});

test('the evaluator values a playable threat above the same floating shape', () => {
  const playable = emptyBoard();
  const floating = emptyBoard();
  playable[4] = [YELLOW, YELLOW, YELLOW, 0, 0, 0, 0];
  playable[5] = [RED, YELLOW, RED, RED, 0, 0, 0];
  floating[4] = [YELLOW, YELLOW, YELLOW, 0, 0, 0, 0];
  floating[5] = [RED, YELLOW, RED, 0, 0, 0, RED];

  assert.ok(evaluateBoard(playable, 4, YELLOW) > evaluateBoard(floating, 4, YELLOW));
});

test('iterative deepening reports completed depths', () => {
  const board = emptyBoard();
  board[5][3] = RED;
  const progress = [];
  const result = chooseMove(position(board), {
    difficulty: 'medium',
    maximumDepth: 6,
    onIteration(update) {
      progress.push(update);
    },
  });

  assert.ok(progress.length >= 1);
  assert.deepEqual(progress.map((update) => update.depth),
    [...progress.map((update) => update.depth)].sort((a, b) => a - b));
  assert.equal(progress.at(-1).depth, result.depth);
  assert.deepEqual(progress.at(-1).action, result.action);
});

test('the bitboard search leaves the caller board unchanged', () => {
  const board = emptyBoard();
  board[5] = [RED, YELLOW, RED, YELLOW, 0, 0, 0];
  const before = board.map((row) => [...row]);

  const result = chooseMove(position(board), {
    difficulty: 'brutal',
    maximumDepth: 6,
  });

  assert.ok(result.action);
  assert.deepEqual(board, before);
});

// Every other classic board, 6x7 at Connect 3 or 5 among them, goes to the
// generic classic search in ai.js: Medium, Hard and Brutal play all their
// moves there.
test('the generic classic search plays a winning drop at every level', () => {
  // 5x5 Connect 4, Yellow to move. By the exact classic solver drops 2 and 4
  // win, 1 and 3 draw and 0 loses.
  const board = [
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [RED, RED, YELLOW, 0, YELLOW],
    [RED, YELLOW, RED, RED, YELLOW],
  ];
  const before = board.map((row) => [...row]);

  for (const difficulty of ['medium', 'hard', 'brutal']) {
    const result = chooseMove(position(board), { difficulty });
    assert.equal(result.action.type, ACTION_DROP, difficulty);
    assert.ok([2, 4].includes(result.action.column), `${difficulty} played ${JSON.stringify(result.action)}`);
  }
  assert.deepEqual(board, before);
});

test('the generic classic search sees a forced win past its one-drop horizon', () => {
  // 6x6 Connect 4, Yellow to move. Drop 4 makes three in a row with a
  // playable cell at each end, and Red can block only one; by the exact
  // classic solver every other drop loses. One drop deep, only the
  // quiescence's forced blocks reach that win.
  const board = [
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 0, RED, YELLOW, 0, 0],
    [0, 0, RED, RED, 0, 0],
    [RED, 0, YELLOW, YELLOW, 0, 0],
    [YELLOW, RED, RED, RED, YELLOW, YELLOW],
  ];

  for (const difficulty of ['medium', 'hard', 'brutal']) {
    const result = chooseMove(position(board), { difficulty, maximumDepth: 1 });
    assert.deepEqual(result.action, { type: ACTION_DROP, column: 4 }, difficulty);
    assert.ok(result.score > 9_000_000, `${difficulty} score ${result.score}`);
  }
});

test('the generic classic search finds the replies that punish a losing drop', () => {
  // 4x6 Connect 3, Red to move, column 2 full. By the exact classic solver
  // drops 0 and 4 win and 1, 3 and 5 lose: after 1 Yellow wins at once, and
  // after 3 or 5 on its second move. Every level sees those replies below
  // its root, so it must play 0 or 4. A search that mixed up whose turn it
  // is below the root would play 3.
  const board = [
    [0, 0, RED, 0, 0, 0],
    [0, 0, YELLOW, 0, 0, 0],
    [RED, 0, YELLOW, 0, 0, 0],
    [YELLOW, 0, RED, YELLOW, RED, 0],
  ];

  for (const difficulty of ['medium', 'hard', 'brutal']) {
    const result = chooseMove(position(board, { currentPlayer: RED, connect: 3 }), { difficulty });
    assert.equal(result.action.type, ACTION_DROP, difficulty);
    assert.ok([0, 4].includes(result.action.column), `${difficulty} played ${JSON.stringify(result.action)}`);
  }
});

test('the generic classic search never plays a drop it has proved lost', () => {
  // 5x5 Connect 4, Red to move. By the exact classic solver drops 0 and 3
  // draw and 1, 2 and 4 lose. Four drops deep, every level proves that
  // Yellow wins on its third move after drop 1, and proves no other drop
  // lost, so it must not play 1. A transposition table that mixed up its
  // upper and lower bounds would play it at every level. Drops 2 and 4 lose
  // beyond that horizon, so only drop 1 is pinned.
  const board = [
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, YELLOW, 0, 0],
    [YELLOW, 0, RED, YELLOW, RED],
    [YELLOW, RED, RED, YELLOW, RED],
  ];

  for (const difficulty of ['medium', 'hard', 'brutal']) {
    const result = chooseMove(position(board, { currentPlayer: RED }), { difficulty, maximumDepth: 4 });
    assert.equal(result.action.type, ACTION_DROP, difficulty);
    assert.notEqual(result.action.column, 1, difficulty);
  }
});

/** ai.js run as a script, its imports bound from the same modules, with the
 * search root `name` swapped for `root`: `classicSearchRoot` is the generic
 * classic search's, `searchRoot` the Chaos search's. Every other line is the
 * shipped code. It runs strict, as the module does, so that an undeclared
 * assignment throws here as it does on the site. */
function withSearchRoot(name, root) {
  const source = readFileSync(new URL('../src/ai.js', import.meta.url), 'utf8')
    .replace(/^import [^;]+;$/gm, '')
    .replace(/^export /gm, '')
    .replace(`function ${name}(`, 'function shippedRoot(');
  const context = vm.createContext({ ...bitboard, ...chaosSolver, ...chaosMirror, ...evaluation,
    ...classicSolver, ...engine, [name]: root });
  vm.runInContext(`'use strict'; ${source}`, context);
  return context;
}

// The generic classic search hands its move to a safety net, which swaps a
// drop that lets the opponent win at once for the most central one that
// does not. The shipped search never needs it: it sees that reply at every
// depth and scores the drop below any other, even one that loses later. So
// here a swapped root chooses the drop, as a broken search might.
test('the generic classic search\'s safety net replaces a chosen drop that lets the opponent win at once', () => {
  // 5x5 Connect 4, Yellow to move. Drop 3 fills the cell under the end of
  // Red's three in a row, and Red wins on top of it. Drops 0, 1, 2 and 4
  // are safe, and 2 is the most central.
  const board = [
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [RED, RED, RED, 0, 0],
    [YELLOW, YELLOW, RED, 0, YELLOW],
  ];
  const replies = (column) => winningDropColumns(applyAction(board, { type: ACTION_DROP, column }, YELLOW).board, RED);
  assert.deepEqual([0, 1, 2, 3, 4].map(replies), [[], [], [], [3], []], 'Red\'s winning replies to each drop');

  let chosen = { type: ACTION_DROP, column: 3 };
  let searches = 0;
  const ai = withSearchRoot('classicSearchRoot', () => {
    searches += 1;
    return { action: { ...chosen }, score: 0 };
  });
  // A copy: an object ai.js builds here comes from the vm's own Object, and
  // deepEqual rejects that even with the same fields.
  const played = (difficulty) => ({ ...ai.chooseMove(position(board), { difficulty }).action });
  for (const difficulty of ['medium', 'hard', 'brutal']) {
    assert.deepEqual(played(difficulty), { type: ACTION_DROP, column: 2 }, difficulty);
  }
  assert.ok(searches > 0, 'the swapped root chose the moves');
  // A safe drop is the search's to keep.
  chosen = { type: ACTION_DROP, column: 4 };
  assert.deepEqual(played('medium'), chosen);
});

// Outside the exact endgame and the certified opening policy, Medium, Hard
// and Brutal play Chaos with the Chaos search, which ends in the same net.
// Its root is swapped the same way. A Chaos move is a drop or a transform,
// and either can let the opponent win at once.
test('the Chaos search\'s safety net replaces a chosen move that lets the opponent win at once', () => {
  // 5x5 Connect 4 Chaos, Yellow to move, with 17 empty cells: too many for
  // the exact endgame. Columns 0 to 3 each have a Red piece on top, and a
  // flip, which turns the board upside down, brings those four to the
  // bottom row: Red wins whoever flips. So Yellow's own flip completes
  // Red's line, and drop 4 leaves Red the flip. Rotating anticlockwise
  // leaves Red three on the bottom row with drop 1 open. Drops 0 to 3 each
  // cover one of the four, and 2 is the most central; rotating clockwise is
  // safe too.
  const board = [
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, RED, 0, 0, 0],
    [RED, YELLOW, 0, 0, 0],
    [RED, YELLOW, RED, RED, YELLOW],
  ];
  const redWins = (action) => {
    const next = applyAction(board, action, YELLOW).board;
    return winningCells(next, RED, 4).length > 0 ? 'won' : immediateWinningActions(next, RED, 4, true);
  };
  // Drops 0 to 4, the flip, then the clockwise and anticlockwise rotations.
  assert.deepEqual(legalActions(board, true).map(redWins),
    [[], [], [], [], [{ type: ACTION_FLIP }], 'won', [], [{ type: ACTION_DROP, column: 1 }]],
    'Red\'s wins after each move');
  // Yellow has no win of its own, which chooseMove would play whatever the
  // net did.
  assert.deepEqual(immediateWinningActions(board, YELLOW, 4, true), []);

  let chosen;
  let searches = 0;
  const ai = withSearchRoot('searchRoot', () => {
    searches += 1;
    return { action: { ...chosen }, score: 0 };
  });
  // The result, with a copy of its move, as above.
  const played = (difficulty, action) => {
    chosen = action;
    const result = ai.chooseMove(position(board, { chaosMode: true }), { difficulty });
    return { ...result, action: { ...result.action } };
  };
  for (const difficulty of ['medium', 'hard', 'brutal']) {
    for (const unsafe of [{ type: ACTION_DROP, column: 4 }, { type: ACTION_FLIP }, { type: ACTION_ROTATE_CCW }]) {
      assert.deepEqual(played(difficulty, unsafe).action, { type: ACTION_DROP, column: 2 },
        `${difficulty}, ${JSON.stringify(unsafe)}`);
    }
    // Drop 4 and the flip, which ends the round, go to the net straight from
    // the iterative deepening. The anticlockwise rotation does not end the
    // round and its score proves nothing, so the search first verifies it one
    // drop deeper and hands the net what that verification chose.
    assert.equal(played(difficulty, { type: ACTION_ROTATE_CCW }).transformVerification, true, difficulty);
    // A safe move is the search's to keep, a transform as well as a drop.
    for (const safe of [{ type: ACTION_DROP, column: 0 }, { type: ACTION_ROTATE_CW }]) {
      assert.deepEqual(played(difficulty, safe).action, safe, `${difficulty}, ${JSON.stringify(safe)}`);
    }
  }
  assert.ok(searches > 0, 'the swapped root chose the moves');
});

test('searched chaos positions still return a legal action without mutation', () => {
  const board = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, RED, 0, 0],
    [YELLOW, RED, YELLOW, 0],
  ];
  const before = board.map((row) => [...row]);

  const result = chooseMove(position(board, { chaosMode: true }), {
    difficulty: 'medium',
    maximumDepth: 2,
  });
  const applied = applyAction(board, result.action, YELLOW);

  assert.ok(applied);
  assert.deepEqual(board, before);
});

test('Brutal Chaos search does not trade opening drop depth for a horizon rotation', () => {
  const board = emptyBoard();
  board[5] = [YELLOW, RED, 0, RED, RED, 0, YELLOW];

  const result = chooseMove(position(board, {
    currentPlayer: YELLOW,
    chaosMode: true,
  }), {
    difficulty: 'brutal',
    maximumDepth: 3,
    quiescenceDepth: 2,
    chaosExactEmptyThreshold: 0,
  });

  assert.deepEqual(result.action, { type: ACTION_DROP, column: 2 });
  assert.equal(result.depth, 3);
  assert.equal(result.transformVerification, undefined);
});

test('a quiet Chaos transform at the nominal horizon is verified one drop deeper', () => {
  const board = [
    [0, 0, RED, 0],
    [0, 0, YELLOW, 0],
    [0, YELLOW, RED, 0],
    [0, RED, YELLOW, 0],
  ];

  const result = chooseMove(position(board, {
    currentPlayer: RED,
    connect: 3,
    chaosMode: true,
  }), {
    difficulty: 'brutal',
    maximumDepth: 4,
    quiescenceDepth: 2,
    chaosExactEmptyThreshold: 0,
  });

  // Drop 0 loses in five; the flip is the only move that does not lose. The
  // drop used to win the tie on a fail-low bound equal to the flip's score.
  assert.deepEqual(result.action, { type: ACTION_FLIP });
  assert.equal(result.depth, 5);
  assert.equal(result.transformVerification, true);

  // Searched for the other side, the root minimizes and widens beta instead.
  const minimizing = chooseMove(position(board, {
    currentPlayer: RED,
    connect: 3,
    chaosMode: true,
  }), {
    difficulty: 'brutal',
    maximumDepth: 4,
    quiescenceDepth: 2,
    chaosExactEmptyThreshold: 0,
    aiPlayer: YELLOW,
  });
  assert.deepEqual(minimizing.action, { type: ACTION_FLIP });
  assert.equal(minimizing.depth, 5);
  assert.equal(minimizing.transformVerification, true);
});

test('a Chaos transform the verification refutes gives way to its move', () => {
  // At depth 4 rotating clockwise scores best; one drop deeper it scores
  // below drop 2, which the verification then plays.
  const board = [
    [0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [YELLOW, RED, 0, 0, 0, 0],
    [RED, YELLOW, 0, 0, 0, 0],
    [RED, YELLOW, 0, 0, 0, 0],
  ];

  const result = chooseMove(position(board, {
    currentPlayer: RED,
    connect: 3,
    chaosMode: true,
  }), {
    difficulty: 'medium',
    maximumDepth: 4,
    chaosTransformBudget: 1,
    quiescenceDepth: 2,
    chaosExactEmptyThreshold: 0,
  });

  assert.deepEqual(result.action, { type: ACTION_DROP, column: 2 });
  assert.equal(result.depth, 5);
  assert.equal(result.transformVerification, true);
});

test('the Chaos root does not take a tie from a child whose search failed low', () => {
  // A 5x6 board rotated to 6 rows of 5, Yellow to move. Drop 2 lets Red drop
  // on top of it and threaten both diagonals at once (drops 1 and 3), a win
  // two moves deep that the one-reply tactical safety check cannot see;
  // drops 1 and 3 win. Searched with alpha at the best score so far, drop 2
  // came back with exactly that score as a bound and won the tie for being a
  // more central drop, reported as a forced win.
  const board = emptyBoard(6, 5);
  board[5] = [RED, YELLOW, RED, YELLOW, RED];
  const yellowToMove = position(board, {
    currentPlayer: YELLOW,
    connect: 3,
    chaosMode: true,
  });

  const result = chooseMove(yellowToMove, { difficulty: 'medium' });
  assert.equal(result.action.type, ACTION_DROP);
  assert.ok([1, 3].includes(result.action.column), `played ${JSON.stringify(result.action)}`);
  assert.ok(result.score > 9_000_000, `score ${result.score}`);

  // Searched for Red, the same root minimizes.
  const minimizing = chooseMove(yellowToMove, { difficulty: 'medium', aiPlayer: RED });
  assert.equal(minimizing.action.type, ACTION_DROP);
  assert.ok([1, 3].includes(minimizing.action.column), `played ${JSON.stringify(minimizing.action)}`);
  assert.ok(minimizing.score < -9_000_000, `score ${minimizing.score}`);
});

test('a Chaos transform already proven to win is not verified again', () => {
  // Rotating clockwise wins by force. The verification one drop deeper
  // cannot change a proven win, and once cost Brutal 27 times the nodes.
  const board = [
    [0, RED, 0, 0, 0, 0, 0],
    [0, YELLOW, 0, 0, 0, 0, 0],
    [YELLOW, RED, 0, 0, 0, 0, 0],
    [RED, YELLOW, 0, 0, 0, 0, 0],
    [YELLOW, RED, 0, YELLOW, 0, 0, 0],
    [YELLOW, YELLOW, YELLOW, RED, RED, 0, 0],
  ];

  const yellowToMove = position(board, {
    currentPlayer: YELLOW,
    chaosMode: true,
  });

  const result = chooseMove(yellowToMove, { difficulty: 'brutal' });
  assert.deepEqual(result.action, { type: ACTION_ROTATE_CW });
  assert.ok(result.score > 9_000_000, `score ${result.score}`);
  assert.equal(result.transformVerification, undefined);

  // Searched for Red, the score is Red's loss: the win is still the mover's.
  const minimizing = chooseMove(yellowToMove, { difficulty: 'brutal', aiPlayer: RED });
  assert.deepEqual(minimizing.action, { type: ACTION_ROTATE_CW });
  assert.ok(minimizing.score < -9_000_000, `score ${minimizing.score}`);
  assert.equal(minimizing.transformVerification, undefined);
});

test('a Chaos transform already proven to lose is not verified again', () => {
  // Red threatens the bottom row with drop 2, and a Yellow drop there lets
  // Red win on top of it along the diagonal. Rotating anticlockwise is
  // Yellow's longest defence, lost one move later than the rest. Searching
  // one drop deeper cannot escape a loss forced inside the horizon, and once
  // cost each level eight to eleven times the nodes.
  const board = [
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0],
    [0, RED, 0, 0, 0],
    [0, YELLOW, 0, 0, 0],
    [0, RED, 0, RED, YELLOW],
  ];

  const yellowToMove = position(board, {
    currentPlayer: YELLOW,
    connect: 3,
    chaosMode: true,
  });

  for (const difficulty of ['medium', 'hard', 'brutal']) {
    const result = chooseMove(yellowToMove, { difficulty });
    assert.deepEqual(result.action, { type: ACTION_ROTATE_CCW }, difficulty);
    assert.ok(result.score < -9_000_000, `${difficulty} score ${result.score}`);
    assert.equal(result.transformVerification, undefined, difficulty);

    // Searched for Red, the score is Red's win: the loss is still the mover's.
    const minimizing = chooseMove(yellowToMove, { difficulty, aiPlayer: RED });
    assert.deepEqual(minimizing.action, { type: ACTION_ROTATE_CCW }, difficulty);
    assert.ok(minimizing.score > 9_000_000, `${difficulty} score ${minimizing.score}`);
    assert.equal(minimizing.transformVerification, undefined, difficulty);
  }
});

test('Chaos sibling deduplication preserves a mirrored third-repetition draw', () => {
  const board = [
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, RED, 0, 0, 0],
    [YELLOW, 0, 0, RED, 0, YELLOW, 0],
  ];
  const repeated = applyAction(board, { type: ACTION_ROTATE_CCW }, YELLOW).board;
  const searchPosition = position(board, { chaosMode: true });
  searchPosition.repetitionCounts.push([
    positionKey(repeated, RED, 4, true),
    2,
  ]);

  const result = chooseMove(searchPosition, {
    difficulty: 'medium',
    aiPlayer: YELLOW,
    maximumDepth: 2,
    chaosTransformBudget: 0,
    chaosExactEmptyThreshold: 0,
    useChaosTranspositionTable: false,
  });

  assert.deepEqual(result.action, { type: ACTION_ROTATE_CCW });
  assert.equal(result.score, 0);
});

test('a certified Chaos policy move bypasses bounded search without claiming a solved result', () => {
  const board = emptyBoard();
  board[5][3] = RED;
  const progress = [];
  const result = chooseMove(position(board, { chaosMode: true }), {
    difficulty: 'brutal',
    aiPlayer: YELLOW,
    perfectChaosPolicy: {
      fromBoundary: 0,
      boundary: 8,
      entryCount: 3_863,
      lookup() {
        return { action: { type: ACTION_DROP, column: 3 } };
      },
    },
    onIteration(update) {
      progress.push(update);
    },
  });

  assert.deepEqual(result.action, { type: ACTION_DROP, column: 3 });
  assert.equal(result.solver, 'chaos-certified-prefix');
  assert.equal(result.solved, false);
  assert.equal(result.depth, 0);
  assert.equal(result.nodes, 0);
  assert.equal(result.certifiedFromPieces, 0);
  assert.equal(result.certifiedThroughPieces, 8);
  assert.equal(result.strategyEntryCount, 3_863);
  assert.equal(progress.length, 1);
  assert.deepEqual(progress[0].action, result.action);
});

test('Chaos transposition caching preserves fixed-depth results and includes repetition history', () => {
  const board = emptyBoard();
  const searchPosition = position(board, {
    currentPlayer: RED,
    chaosMode: true,
  });
  searchPosition.repetitionCounts.push([
    positionKey(emptyBoard(7, 6), YELLOW, 4, true),
    2,
  ]);
  const common = {
    difficulty: 'brutal',
    aiPlayer: RED,
    maximumDepth: 5,
    quiescenceDepth: 2,
    chaosExactEmptyThreshold: 0,
  };

  const cached = chooseMove(searchPosition, {
    ...common,
    useChaosTranspositionTable: true,
  });
  const uncached = chooseMove(searchPosition, {
    ...common,
    useChaosTranspositionTable: false,
  });

  assert.deepEqual(cached.action, uncached.action);
  assert.equal(cached.score, uncached.score);
  assert.equal(cached.depth, uncached.depth);
  assert.ok(cached.tableHits > 0);
  assert.equal(uncached.tableHits, 0);
  // It saves nearly half of this search. Until December 2026 its keys held the
  // whole line to a position, which no other line shares: it was looked up at
  // every node, now and then hit, and saved nothing.
  assert.ok(cached.nodes < 0.7 * uncached.nodes, `${cached.nodes} nodes with the table, ${uncached.nodes} without`);
  assert.throws(
    () => chooseMove(searchPosition, {
      ...common,
      useChaosTranspositionTable: 'yes',
    }),
    /must be a boolean/,
  );
});

/** Rounds of Chaos on small boards, a few turns of the board after the last
 * drop. The last is a flip, which the next flip undoes, and two rounds in three
 * have been everywhere twice, so that it draws. */
function* chaosRounds(seed, shapes) {
  let state = seed;
  const random = (limit) => {
    state = (Math.imul(state, 1_103_515_245) + 12_345) >>> 0;
    return (state >>> 16) % limit;
  };
  for (let round = 0; ; round += 1) {
    const [rows, cols, connect] = shapes[round % shapes.length];
    let board = emptyBoard(rows, cols);
    let currentPlayer = RED;
    const counts = new Map([[positionKey(board, currentPlayer, connect, true), 1]]);
    const drops = 3 + random(rows * cols - 5);
    let live = true;
    for (let ply = 0; live && ply < drops + 4; ply += 1) {
      const actions = legalActions(board, true).filter(({ type }) => (type === ACTION_DROP) === (ply < drops));
      const action = ply === drops + 3 ? { type: ACTION_FLIP } : actions[random(actions.length)];
      const applied = applyAction(board, action, currentPlayer);
      live = engine.resolveActionOutcome(applied.board, connect, currentPlayer, action.type,
        action.type === ACTION_DROP ? applied : null).status === 'playing';
      board = applied.board;
      currentPlayer = engine.otherPlayer(currentPlayer);
      const key = positionKey(board, currentPlayer, connect, true);
      counts.set(key, (counts.get(key) ?? 0) + 1);
      live &&= counts.get(key) < 3;
    }
    if (!live) continue;
    if (round % 3 > 0) for (const key of counts.keys()) counts.set(key, 2);
    yield { round, start: { board, currentPlayer, connect, chaosMode: true, repetitionCounts: [...counts] },
      aiPlayer: round % 2 === 0 ? currentPlayer : engine.otherPlayer(currentPlayer) };
  }
}

// The Chaos search as its rules read, with none of what makes it fast: every
// action of every position, in no order, nothing cut off and nothing kept. A
// drop uses up one of `drops`; a turn uses up one of `turns`, or a drop once
// they are gone. Where the drops run out it goes on only while the opponent
// threatens to win at once, and only with moves that stop it.
function plainChaosScore({ start, aiPlayer, drops, turns, quiet }) {
  const { connect } = start;
  const counts = new Map(start.repetitionCounts);
  const wonAt = (winner, ply) => (winner === aiPlayer ? 10_000_000 - ply : ply - 10_000_000);
  const winsNow = (board, player) => immediateWinningActions(board, player, connect, true);
  const best = (player, scores) => (player === aiPlayer ? Math.max(...scores) : Math.min(...scores));

  // Each action's score: the round's result, 0 for a third repetition, or what
  // `goOn` makes of the position it leads to (null to leave the action out).
  const scoresOf = (board, player, ply, goOn) => legalActions(board, true).flatMap((action) => {
    const applied = applyAction(board, action, player);
    const { status, winner } = engine.resolveActionOutcome(applied.board, connect, player, action.type,
      action.type === ACTION_DROP ? applied : null);
    if (status === 'won') return [wonAt(winner, ply)];
    if (status === 'draw') return [0];
    const key = positionKey(applied.board, engine.otherPlayer(player), connect, true);
    const seen = (counts.get(key) ?? 0) + 1;
    if (seen >= 3) return [0];
    counts.set(key, seen);
    const score = goOn(applied.board, action);
    counts.set(key, seen - 1);
    return score === null ? [] : [score];
  });

  const quietScore = (board, player, ply, left) => {
    const opponent = engine.otherPlayer(player);
    if (winsNow(board, player).length > 0) return wonAt(player, ply);
    const threats = winsNow(board, opponent);
    if (threats.length === 0 || left === 0) {
      const threatened = threats.filter(({ type }) => type === ACTION_DROP).length;
      return evaluation.evaluateWithThreatCounts(board, connect, aiPlayer,
        player === aiPlayer ? 0 : threatened, player === aiPlayer ? threatened : 0);
    }
    const scores = scoresOf(board, player, ply, (next) => (
      winsNow(next, opponent).length > 0 ? null : quietScore(next, opponent, ply + 1, left - 1)));
    return scores.length > 0 ? best(player, scores) : wonAt(opponent, ply + 1);
  };

  const score = (board, player, ply, dropsLeft, turnsLeft) => {
    if (dropsLeft <= 0) return quietScore(board, player, ply, quiet);
    return best(player, scoresOf(board, player, ply, (next, { type }) => {
      const turned = type !== ACTION_DROP && turnsLeft > 0;
      return score(next, engine.otherPlayer(player), ply + 1, dropsLeft - (turned ? 0 : 1), turnsLeft - (turned ? 1 : 0));
    }));
  };
  return score(start.board, start.currentPlayer, 0, drops, turns);
}

test('the Chaos search scores a position as the plain search does', () => {
  const rounds = chaosRounds(2026, [[4, 4, 3], [4, 3, 3], [4, 4, 4], [3, 5, 4]]);
  let decided = 0;
  let drawn = 0;
  for (let compared = 0; compared < 200; compared += 1) {
    const { round, start, aiPlayer } = rounds.next().value;
    const turns = round % 3;
    const result = chooseMove(start, {
      difficulty: 'hard', aiPlayer, maximumDepth: 1 + (round % 2), chaosTransformBudget: turns, quiescenceDepth: 2,
      chaosExactEmptyThreshold: 0,
    });
    // `depth` is the last one searched: a round won or lost before it ends the
    // deepening, and a turn as the best move is looked at one deeper.
    const expected = plainChaosScore({ start, aiPlayer, drops: result.depth, turns, quiet: 2 });
    assert.equal(result.score, expected, JSON.stringify({ round, ...start, aiPlayer }));
    if (Math.abs(expected) > 9_000_000) decided += 1;
    if (expected === 0) drawn += 1;
  }
  assert.ok(decided > 25 && drawn > 25, `${decided} decided, ${drawn} drawn`);
});

/** The Chaos search with its table and without: the same score at the same
 * depth, and the same move. Two columns equally far from the centre can tie,
 * and then the order the search came to them decides. */
function assertTableChangesNothing(start, options) {
  const search = (useChaosTranspositionTable) => chooseMove(start, {
    difficulty: 'hard', quiescenceDepth: 2, chaosExactEmptyThreshold: 0, useChaosTranspositionTable, ...options,
  });
  const plain = search(false);
  const cached = search(true);
  const label = JSON.stringify({ ...start, ...options });
  assert.equal(cached.score, plain.score, label);
  assert.equal(cached.depth, plain.depth, label);
  assert.ok(engine.sameAction(cached.action, plain.action) || (cached.action.type === ACTION_DROP
    && cached.action.column + plain.action.column === start.board[0].length - 1), label);
  return { score: plain.score, saved: plain.nodes - cached.nodes };
}

// A table entry stands in for a search only where that search would find the
// same: the position as often seen, and those it can be turned into; searched
// as deep, with as many turns to extend; its score exact or a bound in the
// right direction. A slip in any of them shows in few rounds, so these are the
// boards and depths where it shows most.
test('the Chaos table never changes a score or a move', () => {
  for (const { shapes, maximumDepth, chaosTransformBudget, count } of [
    { shapes: [[4, 4, 4], [4, 5, 4]], maximumDepth: 4, chaosTransformBudget: 0, count: 60 },
    { shapes: [[4, 4, 3], [4, 4, 4], [3, 5, 4]], maximumDepth: 3, chaosTransformBudget: 2, count: 150 },
  ]) {
    const rounds = chaosRounds(31, shapes);
    let saved = 0;
    for (let searched = 0; searched < count; searched += 1) {
      const { start, aiPlayer } = rounds.next().value;
      saved += assertTableChangesNothing(start, { aiPlayer, maximumDepth, chaosTransformBudget }).saved;
    }
    assert.ok(saved > 0, `${saved} nodes saved`);
  }
  // Red can turn this board back to where it has been, by ways that pass the
  // same positions a different number of times.
  const counts = ['1:3x4:c3:h1:0000/1010/2212', '2:4x3:c3:h1:200/200/110/210', '1:3x4:c3:h1:0000/0011/2212',
    '2:3x4:c3:h1:0000/0012/2211'].map((key) => [key, 1]);
  const board = [[0, 0, 0, 0], [0, 0, RED, YELLOW], [YELLOW, YELLOW, RED, RED]];
  assert.equal(counts.at(-1)[0], positionKey(board, YELLOW, 3, true));
  assertTableChangesNothing({ board, currentPlayer: YELLOW, connect: 3, chaosMode: true, repetitionCounts: counts },
    { aiPlayer: YELLOW, maximumDepth: 2, chaosTransformBudget: 4 });
});

// A repetition is worth it to the player who stands worse, so rounds like that
// are looked for.
test('the Chaos table keeps to what the round has seen', () => {
  const rounds = chaosRounds(77, [[5, 5, 4], [4, 4, 3], [5, 4, 4], [4, 6, 4], [3, 4, 3]]);
  let history = 0;
  for (let searched = 0; searched < 40;) {
    const { round, start, aiPlayer } = rounds.next().value;
    const options = { aiPlayer, maximumDepth: 3, chaosTransformBudget: 1 + (round % 4) };
    const unseen = chooseMove({ ...start, repetitionCounts: [] }, {
      difficulty: 'hard', quiescenceDepth: 2, chaosExactEmptyThreshold: 0, ...options }).score;
    if (aiPlayer === start.currentPlayer ? unseen >= 0 : unseen <= 0) continue;
    searched += 1;
    if (assertTableChangesNothing(start, options).score !== unseen) history += 1;
  }
  assert.ok(history > 15, `only ${history} scores hang on the history`);
});

test('Perfect AI rejects configurable and Chaos positions rather than using a heuristic fallback', () => {
  assert.throws(
    () => chooseMove(position(Array.from({ length: 4 }, () => Array(4).fill(0)), {
      connect: 4,
      chaosMode: false,
    }), { difficulty: 'perfect' }),
    /requires verified exact data/,
  );
  assert.throws(
    () => chooseMove(position(emptyBoard(), { chaosMode: true }), { difficulty: 'perfect' }),
    /Perfect Chaos play is currently exact only/,
  );
});

// Red to move wins in three (drop 5) and has no win on the spot, so the exact
// route builds its graph: 1,198 states.
function exactChaosFixture() {
  return [
    [RED, YELLOW, RED, YELLOW, RED, 0, 0],
    [YELLOW, YELLOW, YELLOW, RED, RED, 0, 0],
    [YELLOW, RED, YELLOW, RED, YELLOW, RED, 0],
    [YELLOW, RED, RED, RED, YELLOW, YELLOW, 0],
    [RED, YELLOW, YELLOW, YELLOW, RED, YELLOW, YELLOW],
    [RED, RED, YELLOW, YELLOW, RED, RED, RED],
  ];
}

test('Perfect Chaos uses retrograde exact play inside the verified endgame frontier', () => {
  const board = exactChaosFixture();
  const result = chooseMove(position(board, {
    currentPlayer: RED,
    chaosMode: true,
  }), { difficulty: 'perfect' });

  assert.equal(result.solver, 'chaos-exact-graph');
  assert.equal(result.solved, true);
  assert.equal(result.score, 1);
  assert.deepEqual(result.action, { type: ACTION_DROP, column: 5 });
  assert.ok(result.nodes > 100);
});

test('searched Chaos levels automatically use the verified exact frontier', () => {
  for (const difficulty of ['medium', 'hard', 'brutal']) {
    const board = exactChaosFixture();
    const result = chooseMove(position(board, {
      currentPlayer: RED,
      chaosMode: true,
    }), { difficulty });
    assert.equal(result.solver, 'chaos-exact-graph', difficulty);
    assert.deepEqual(result.action, { type: ACTION_DROP, column: 5 }, difficulty);
  }
});

test('Perfect Chaos fails closed when repetition history or graph limits invalidate the proof', () => {
  const board = exactChaosFixture();
  const repeated = position(board, { currentPlayer: RED, chaosMode: true });
  repeated.repetitionCounts = [[positionKey(board, RED, 4, true), 2]];
  assert.throws(
    () => chooseMove(repeated, { difficulty: 'perfect' }),
    /verified endgame frontier/,
  );
  assert.throws(
    () => chooseMove(position(board, { currentPlayer: RED, chaosMode: true }), {
      difficulty: 'perfect',
      chaosMaximumStates: 10,
    }),
    (error) => error?.code === 'CHAOS_GRAPH_LIMIT',
  );

  const fallback = chooseMove(repeated, {
    difficulty: 'brutal',
    maximumDepth: 1,
  });
  assert.notEqual(fallback.solver, 'chaos-exact-graph');
});

test('terminal positions return no move instead of entering search', () => {
  const board = emptyBoard();
  board[5] = [RED, RED, RED, RED, YELLOW, YELLOW, YELLOW];
  const result = chooseMove(position(board), { difficulty: 'brutal' });
  assert.equal(result.action, null);
  assert.equal(result.solver, 'terminal');
  assert.equal(result.solved, true);
  assert.ok(result.score < 0);
});

test('search boundaries reject malformed boards and unsafe options', () => {
  assert.throws(
    () => chooseMove({ board: [[0], [0, 0]], currentPlayer: RED, connect: 1 }),
    /rectangle/,
  );
  assert.throws(
    () => chooseMove({ board: [[0, 3]], currentPlayer: RED, connect: 1 }),
    /empty, Red, or Yellow/,
  );
  assert.throws(
    () => chooseMove(position([[RED], [0]], { currentPlayer: YELLOW, connect: 1 })),
    /obey gravity/,
  );
  assert.throws(
    () => chooseMove(position(emptyBoard(4, 4), { connect: 3 }), {
      difficulty: 'medium',
      maximumDepth: 0,
    }),
    /Maximum search depth/,
  );
  assert.throws(
    () => chooseMove(position(emptyBoard(4, 4), { connect: 3, chaosMode: true }), {
      difficulty: 'medium',
      quiescenceDepth: Number.NaN,
    }),
    /Quiescence depth/,
  );
  assert.throws(
    () => chooseMove(position(emptyBoard(4, 4), { connect: 3, chaosMode: true }), {
      difficulty: 'medium',
      chaosTransformBudget: -1,
    }),
    /Chaos transform budget/,
  );
  assert.throws(
    () => chooseMove(position(emptyBoard()), { difficulty: 'impossible' }),
    /Unknown AI difficulty/,
  );
  assert.throws(
    () => chooseMove(position(emptyBoard(), { chaosMode: true }), {
      difficulty: 'medium',
      chaosExactEmptyThreshold: 43,
    }),
    /Chaos exact empty threshold/,
  );
  assert.throws(
    () => chooseMove(position(emptyBoard(), { chaosMode: true }), {
      difficulty: 'medium',
      chaosMaximumStates: 2_000_001,
    }),
    /Chaos exact state limit/,
  );
  assert.throws(
    () => chooseMove({
      ...position(emptyBoard(4, 4), { connect: 3, chaosMode: true }),
      repetitionCounts: [['position', '2']],
    }, { difficulty: 'easy' }),
    /non-negative integers/,
  );
  assert.throws(
    () => chooseMove({
      ...position(emptyBoard(4, 4), { connect: 3, chaosMode: true }),
      repetitionCounts: 1,
    }, { difficulty: 'easy' }),
    /map, entry array, or object/,
  );
  const twoReds = emptyBoard(4, 4);
  twoReds[3][0] = RED;
  twoReds[3][1] = RED;
  assert.throws(
    () => chooseMove(position(twoReds, { currentPlayer: YELLOW, connect: 3 })),
    /differ by more than one piece/,
  );

  const wrongTurn = emptyBoard(4, 4);
  wrongTurn[3][0] = RED;
  assert.throws(
    () => chooseMove(position(wrongTurn, { currentPlayer: RED, connect: 3 })),
    /side to move/,
  );

  const winnerRetained = emptyBoard();
  winnerRetained[5] = [RED, RED, RED, RED, YELLOW, YELLOW, YELLOW];
  winnerRetained[4][4] = YELLOW;
  const retained = chooseMove(position(winnerRetained, { currentPlayer: RED }));
  assert.equal(retained.action, null);
  assert.equal(retained.solver, 'terminal');
  assert.ok(retained.score > 0);

  const bothWin = emptyBoard();
  bothWin[5] = [RED, RED, RED, RED, YELLOW, YELLOW, YELLOW];
  bothWin[4] = [YELLOW, YELLOW, YELLOW, YELLOW, RED, RED, RED];
  assert.throws(
    () => chooseMove(position(bothWin, { currentPlayer: RED })),
    /both players/,
  );
});

test('Easy AI validates custom random sources', () => {
  assert.throws(
    () => chooseMove(position(emptyBoard()), { difficulty: 'easy', random: 1 }),
    /must be a function/,
  );
  assert.throws(
    () => chooseMove(position(emptyBoard()), {
      difficulty: 'easy',
      random: () => Number.NaN,
    }),
    /finite number/,
  );
  const result = chooseMove(position(emptyBoard()), {
    difficulty: 'easy',
    random: () => 1,
  });
  assert.ok(result.action);
});

// An endgame layer whose exact graph overflowed overflows again from any
// position of it, and every AI move there spent seconds and hundreds of MB
// finding that out. A 5x5 position with six empty cells passes 40,000 states.
test('an overflowed layer is one layer in both orientations of its board', () => {
  // A rotation turns 6x7 into 7x6 and keeps every piece: the memo used to
  // miss, and the next move rebuilt the whole graph to overflow again.
  const wide = emptyBoard(6, 7);
  wide[5][3] = RED;
  wide[5][4] = YELLOW;
  const tall = applyAction(wide, { type: ACTION_ROTATE_CW }, RED).board;
  assert.deepEqual([tall.length, tall[0].length], [7, 6]);
  assert.equal(overflowLayerKey(tall, 4, 250_000), overflowLayerKey(wide, 4, 250_000));
  assert.notEqual(overflowLayerKey(wide, 5, 250_000), overflowLayerKey(wide, 4, 250_000));
  assert.notEqual(overflowLayerKey(emptyBoard(6, 7), 4, 250_000), overflowLayerKey(wide, 4, 250_000));
});

test('the exact Chaos endgame takes a win on the spot without building its graph', () => {
  // Red wins at once with drop 6 (or a clockwise rotation). One state is
  // allowed: a graph built first overflows and falls back to search, so an
  // exact answer can only come from the win on the spot.
  const board = [[2, 2, 0, 0, 0, 0, 0], [2, 1, 1, 2, 1, 2, 0], [2, 2, 1, 1, 2, 1, 1],
    [1, 1, 2, 2, 1, 2, 2], [1, 2, 1, 1, 2, 2, 1], [2, 1, 2, 1, 1, 2, 1]];
  const result = chooseMove({ board, currentPlayer: 1, connect: 4, chaosMode: true },
    { difficulty: 'hard', aiPlayer: 1, chaosMaximumStates: 1 });
  assert.deepEqual(result.action, { type: 'drop', column: 6 });
  assert.equal(result.solver, 'chaos-exact-graph');
  assert.equal(result.value, 1);
  assert.equal(result.solved, true);
});

test('an exact Chaos layer that overflowed is not attempted again in the same endgame', () => {
  const board = [[0, 1, 0, 1, 0], [0, 2, 1, 2, 1], [0, 1, 2, 2, 2], [0, 1, 1, 1, 2], [2, 2, 2, 1, 1]];
  const position = { board, currentPlayer: 2, connect: 4, chaosMode: true };
  const options = { difficulty: 'hard', aiPlayer: 2, chaosMaximumStates: 40_000, maximumDepth: 1 };
  const timed = (candidate) => {
    const started = performance.now();
    assert.ok(chooseMove(candidate, options).action);
    return performance.now() - started;
  };
  const first = timed(position);
  const again = Math.min(timed(position), timed(position));
  assert.ok(first > 5 * again, `the first attempt took ${first.toFixed(0)} ms, later moves ${again.toFixed(0)} ms`);
  // Outside the endgame - a new game - the layers are forgotten.
  chooseMove({ board: Array.from({ length: 5 }, () => new Array(5).fill(0)), currentPlayer: 1, connect: 4,
    chaosMode: true }, { difficulty: 'hard', aiPlayer: 1, maximumDepth: 1 });
  assert.ok(timed(position) > 5 * again, 'a new game tries the layer again');
});
