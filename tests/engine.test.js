import test from 'node:test';
import assert from 'node:assert/strict';

import {
  ACTION_DROP,
  ACTION_FLIP,
  ACTION_ROTATE_CCW,
  ACTION_ROTATE_CW,
  EMPTY,
  RED,
  TRANSFORMS,
  YELLOW,
  applyAction,
  createBoard,
  flipBoard,
  hasWinFrom,
  immediateWinningActions,
  legalActions,
  lineOwners,
  normalizeConfig,
  otherPlayer,
  positionKey,
  resolveActionOutcome,
  rotateBoard,
  supportsPerfectClassicConfig,
  transformLineOwners,
  winningCells,
} from '../src/engine.js';

test('drop actions stack from the bottom without mutating the source board', () => {
  const board = Array.from({ length: 4 }, () => Array(4).fill(EMPTY));
  const first = applyAction(board, { type: ACTION_DROP, column: 2 }, RED);
  const second = applyAction(first.board, { type: ACTION_DROP, column: 2 }, YELLOW);

  assert.equal(first.row, 3);
  assert.equal(second.row, 2);
  assert.equal(board[3][2], EMPTY);
  assert.equal(first.board[3][2], RED);
  assert.equal(second.board[2][2], YELLOW);
});

test('win detection handles horizontal, vertical, and diagonal lines', () => {
  const horizontal = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [1, 1, 1, 1],
  ];
  const vertical = [
    [0, 2, 0, 0],
    [0, 2, 0, 0],
    [0, 2, 0, 0],
    [0, 2, 0, 0],
  ];
  const diagonal = [
    [0, 0, 0, 1],
    [0, 0, 1, 2],
    [0, 1, 2, 2],
    [1, 2, 2, 1],
  ];

  assert.equal(hasWinFrom(horizontal, 3, 2, RED, 4), true);
  assert.equal(hasWinFrom(vertical, 2, 1, YELLOW, 4), true);
  assert.equal(hasWinFrom(diagonal, 1, 2, RED, 4), true);
  assert.equal(winningCells(horizontal, RED, 4).length, 4);
});

test('flipping reverses the board and then reapplies gravity', () => {
  const board = [
    [0, 0],
    [0, 0],
    [1, 0],
    [2, 1],
  ];

  assert.deepEqual(flipBoard(board), [
    [0, 0],
    [0, 0],
    [2, 0],
    [1, 1],
  ]);
});

test('rotation swaps dimensions and reapplies gravity', () => {
  const board = [
    [1, 0, 2],
    [0, 1, 0],
  ];

  assert.deepEqual(rotateBoard(board, 1), [
    [0, 0],
    [0, 1],
    [1, 2],
  ]);
});

// The searches turn a board and look for lines at every position, with code
// written for speed. Here is the rule as it reads: every cell turns, then each
// piece falls while the cell below it is empty, and a line may start anywhere.
const TURNED = {
  [ACTION_FLIP]: (board) => [...board].reverse(),
  [ACTION_ROTATE_CW]: (board) => board[0].map((_cell, column) => board.map((row) => row[column]).reverse()),
  [ACTION_ROTATE_CCW]: (board) => board[0].map((_cell, index) => board.map((row) => row.at(-1 - index))),
};

function fallen(turned) {
  const board = turned.map((row) => [...row]);
  for (let moved = true; moved;) {
    moved = false;
    for (let row = 1; row < board.length; row += 1) {
      board[row].forEach((below, column) => {
        const piece = board[row - 1][column];
        if (below !== EMPTY || piece === EMPTY) return;
        board[row][column] = piece;
        board[row - 1][column] = EMPTY;
        moved = true;
      });
    }
  }
  return board;
}

const hasLine = (board, player, connect) => board.some((row, top) => row.some((_cell, left) => (
  [[0, 1], [1, 0], [1, 1], [1, -1]].some(([down, right]) => (
    Array.from({ length: connect }, (_unused, step) => board[top + down * step]?.[left + right * step])
      .every((cell) => cell === player))))));

test('turned boards, their lines and their outcomes follow the rule as it reads', () => {
  let state = 20261222;
  const random = (limit) => {
    state = (Math.imul(state, 1_103_515_245) + 12_345) >>> 0;
    return (state >>> 16) % limit;
  };
  const outcomes = { playing: 0, won: 0, lost: 0, both: 0 };
  for (let round = 0; round < 1_500; round += 1) {
    const rows = 1 + random(7);
    const cols = 1 + random(7);
    const connect = 1 + random(Math.max(rows, cols));
    const filling = 1 + random(8);
    // Any cells at all, also pieces in mid-air: a turned board has those too.
    let board = Array.from({ length: rows }, () => (
      Array.from({ length: cols }, () => (random(9) < filling ? 1 + random(2) : EMPTY))));
    if (round % 2 === 0) board = fallen(board);
    const before = JSON.stringify(board);
    const owners = (cells) => (hasLine(cells, RED, connect) ? 1 : 0) + (hasLine(cells, YELLOW, connect) ? 2 : 0);
    assert.equal(lineOwners(board, connect), owners(board), before);

    const turned = TRANSFORMS.map(({ type }) => fallen(TURNED[type](board)));
    assert.deepEqual(transformLineOwners(board, connect), turned.map(owners), before);
    for (const mover of [RED, YELLOW]) {
      const wins = [];
      TRANSFORMS.forEach(({ type }, index) => {
        assert.deepEqual(applyAction(board, { type }, mover), { board: turned[index], row: null, column: null }, before);
        const line = owners(turned[index]);
        const winner = line === 3 ? otherPlayer(mover) : line;
        const outcome = resolveActionOutcome(turned[index], connect, mover, type);
        const full = turned[index].every((row) => row.every((cell) => cell !== EMPTY));
        assert.equal(outcome.status, line > 0 ? 'won' : full ? 'draw' : 'playing', before);
        assert.equal(outcome.winner, winner, before);
        assert.equal(outcome.simultaneousWin, line === 3, before);
        assert.deepEqual(outcome.winningCells, line > 0 ? winningCells(turned[index], winner, connect) : [], before);
        if (winner === mover) wins.push({ type });
        if (line === 3) outcomes.both += 1;
        else outcomes[line === 0 ? 'playing' : winner === mover ? 'won' : 'lost'] += 1;
      });
      assert.deepEqual(immediateWinningActions(board, mover, connect, true)
        .filter(({ type }) => type !== ACTION_DROP), wins, before);
    }
    assert.equal(JSON.stringify(board), before, 'the board handed in stays as it was');
  }
  assert.ok(Math.min(...Object.values(outcomes)) > 500, JSON.stringify(outcomes));
});

test('a chaos transform that gives both players a line is lost by the mover', () => {
  const board = [
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [2, 2, 2, 0],
    [1, 1, 1, 0],
  ];

  const outcome = resolveActionOutcome(board, 3, RED, ACTION_FLIP);
  assert.equal(outcome.status, 'won');
  assert.equal(outcome.winner, YELLOW);
  assert.equal(outcome.simultaneousWin, true);
});

test('position identity includes the player, connect length, and chaos rules', () => {
  const board = [[0, 0], [1, 2]];
  const base = positionKey(board, RED, 4, false);

  assert.notEqual(base, positionKey(board, YELLOW, 4, false));
  assert.notEqual(base, positionKey(board, RED, 3, false));
  assert.notEqual(base, positionKey(board, RED, 4, true));
});

test('configuration is clamped to playable ranges', () => {
  assert.deepEqual(normalizeConfig({
    rows: 3,
    cols: 40,
    connect: 9,
    opponent: 'unknown',
    startingPlayer: 7,
    chaosMode: 1,
  }), {
    rows: 4,
    cols: 10,
    connect: 5,
    opponent: 'medium',
    startingPlayer: RED,
    chaosMode: true,
  });

  assert.equal(normalizeConfig({ rows: 4, cols: 4, connect: 6 }).connect, 4);
});

test('Perfect AI is accepted for the classic boards with a shipped policy, 4x4 through 7x6', () => {
  for (let rows = 4; rows <= 7; rows += 1) {
    for (let cols = 4; cols <= 7; cols += 1) {
      const shipped = !(rows === 7 && cols === 7);
      assert.equal(supportsPerfectClassicConfig(rows, cols, 4, false), shipped);
      assert.equal(normalizeConfig({
        rows,
        cols,
        connect: 4,
        opponent: 'perfect',
        chaosMode: false,
      }).opponent, shipped ? 'perfect' : 'brutal');
    }
  }

  for (const incompatible of [
    { rows: 4, cols: 8, connect: 4, chaosMode: false },
    { rows: 8, cols: 7, connect: 4, chaosMode: false },
    { rows: 6, cols: 7, connect: 5, chaosMode: false },
    { rows: 6, cols: 7, connect: 4, chaosMode: true },
  ]) {
    assert.equal(supportsPerfectClassicConfig(
      incompatible.rows,
      incompatible.cols,
      incompatible.connect,
      incompatible.chaosMode,
    ), false);
    assert.equal(normalizeConfig({ ...incompatible, opponent: 'perfect' }).opponent, 'brutal');
  }
});

test('player helpers reject invalid player identifiers', () => {
  assert.throws(() => otherPlayer(EMPTY), /Red or Yellow/);
  assert.throws(
    () => applyAction(createBoard(4, 4), { type: ACTION_DROP, column: 0 }, 7),
    /Red or Yellow/,
  );
});

test('finished boards expose no legal actions, including Chaos transforms', () => {
  const board = [
    [RED, YELLOW],
    [YELLOW, RED],
  ];
  assert.deepEqual(legalActions(board, false), []);
  assert.deepEqual(legalActions(board, true), []);
});

test('outcome resolution rejects ambiguous or unknown actions', () => {
  const board = createBoard(4, 4);
  assert.throws(
    () => resolveActionOutcome(board, 4, RED, ACTION_DROP),
    /dropped piece location/,
  );
  assert.throws(
    () => resolveActionOutcome(board, 4, RED, ACTION_DROP, { row: 3, column: 0 }),
    /identify the mover/,
  );
  assert.throws(
    () => resolveActionOutcome(board, 5, RED, ACTION_FLIP),
    /fits the board/,
  );
  assert.throws(
    () => resolveActionOutcome(board, 4, RED, 'teleport'),
    /Unknown action type/,
  );

  const dropped = applyAction(board, { type: ACTION_DROP, column: 0 }, RED);
  assert.equal(
    resolveActionOutcome(dropped.board, 4, RED, ACTION_DROP, {
      row: dropped.row,
      column: dropped.column,
    }).status,
    'playing',
  );
});
