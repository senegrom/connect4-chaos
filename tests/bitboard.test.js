import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { ACTION_DROP, RED, YELLOW } from '../src/engine.js';
import {
  boardToBitboard,
  chooseBitboardMove,
  isBitboardPosition,
} from '../src/bitboard.js';
import { decodePerfectBook } from '../src/perfect-book.js';
import { decodePerfectStrategy } from '../src/perfect-strategy.js';

function emptyBoard() {
  return Array.from({ length: 6 }, () => Array(7).fill(0));
}

function position(board, currentPlayer = YELLOW, overrides = {}) {
  return { board, currentPlayer, connect: 4, chaosMode: false, ...overrides };
}

function drop(board, column, player) {
  for (let row = 5; row >= 0; row -= 1) {
    if (board[row][column] === 0) {
      board[row][column] = player;
      return row;
    }
  }
  return -1;
}

function winningColumns(board, player) {
  const wins = [];
  const directions = [[0, 1], [1, 0], [1, 1], [1, -1]];
  for (let column = 0; column < 7; column += 1) {
    const copy = board.map((row) => [...row]);
    const row = drop(copy, column, player);
    if (row < 0) continue;
    let won = false;
    for (const [dr, dc] of directions) {
      let count = 1;
      for (const sign of [-1, 1]) {
        for (let step = 1; step < 4; step += 1) {
          const nextRow = row + dr * step * sign;
          const nextColumn = column + dc * step * sign;
          if (copy[nextRow]?.[nextColumn] !== player) break;
          count += 1;
        }
      }
      if (count >= 4) won = true;
    }
    if (won) wins.push(column);
  }
  return wins;
}

test('eligibility is limited to gravity-valid classic 7x6 connect-four positions', () => {
  const board = emptyBoard();
  assert.equal(isBitboardPosition(position(board)), true);
  assert.equal(isBitboardPosition(position(board, YELLOW, { chaosMode: true })), false);
  assert.equal(isBitboardPosition(position(board, YELLOW, { connect: 5 })), false);
  assert.equal(isBitboardPosition(position(Array.from({ length: 5 }, () => Array(7).fill(0)))), false);
  board[4][0] = RED;
  assert.equal(boardToBitboard(board, YELLOW), null);
});

test('the bitboard solver takes immediate wins and blocks immediate losses', () => {
  const winning = emptyBoard();
  winning[5] = [YELLOW, YELLOW, YELLOW, 0, RED, RED, RED];
  assert.deepEqual(
    chooseBitboardMove(position(winning), { maximumDepth: 1 }).action,
    { type: ACTION_DROP, column: 3 },
  );

  const blocking = emptyBoard();
  blocking[5] = [RED, RED, RED, 0, YELLOW, YELLOW, 0];
  assert.deepEqual(
    chooseBitboardMove(position(blocking), { maximumDepth: 1 }).action,
    { type: ACTION_DROP, column: 3 },
  );
});

test('the opening move is centre-first and the caller board is never mutated', () => {
  const board = emptyBoard();
  const before = board.map((row) => [...row]);
  const result = chooseBitboardMove(position(board, RED), { maximumDepth: 8 });
  assert.deepEqual(result.action, { type: ACTION_DROP, column: 3 });
  assert.deepEqual(board, before);
  assert.equal(result.solver, 'bitboard');
  assert.equal(result.depth, 8);
});

test('even a search of one drop leaves no immediate reply that wins', () => {
  // Red threatens the bottom of column 3.
  const board = emptyBoard();
  board[5] = [RED, RED, RED, 0, YELLOW, YELLOW, 0];
  const result = chooseBitboardMove(position(board), { maximumDepth: 1 });
  const next = board.map((row) => [...row]);
  drop(next, result.action.column, YELLOW);
  assert.deepEqual(winningColumns(next, RED), []);
});

test('late positions are searched all the way to a proven terminal result', () => {
  const board = [
    [0, RED, YELLOW, 0, RED, 0, RED],
    [0, RED, RED, 0, YELLOW, YELLOW, YELLOW],
    [0, RED, YELLOW, YELLOW, RED, RED, RED],
    [0, YELLOW, RED, YELLOW, YELLOW, YELLOW, RED],
    [0, RED, YELLOW, YELLOW, YELLOW, RED, YELLOW],
    [YELLOW, RED, RED, RED, YELLOW, RED, YELLOW],
  ];
  // Brutal looks ahead first, and eight drops are the whole rest of the round.
  for (const [difficulty, solver] of [['hard', 'bitboard-exact'], ['brutal', 'bitboard']]) {
    const result = chooseBitboardMove(position(board, RED), {
      difficulty,
      exactThreshold: 8,
      onIteration() {
        throw new Error('telemetry must not affect an exact result');
      },
    });
    assert.equal(result.solver, solver);
    assert.equal(result.solved, true);
    assert.ok(result.depth <= 8);
    assert.ok(result.score > 0);
    assert.deepEqual(result.action, { type: ACTION_DROP, column: 3 });
  }
});

test('completed-depth progress is monotone and finishes at the returned depth', () => {
  const updates = [];
  const result = chooseBitboardMove(position(emptyBoard(), RED), {
    maximumDepth: 6,
    onIteration(update) { updates.push(update); },
  });
  assert.deepEqual(updates.map((update) => update.depth), [1, 2, 3, 4, 5, 6]);
  assert.equal(updates.at(-1).depth, result.depth);
  assert.deepEqual(updates.at(-1).action, result.action);
});


function hasLineFrom(board, row, column, player) {
  for (const [deltaRow, deltaColumn] of [[0, 1], [1, 0], [1, 1], [1, -1]]) {
    let count = 1;
    for (const sign of [-1, 1]) {
      for (let step = 1; step < 4; step += 1) {
        const nextRow = row + sign * step * deltaRow;
        const nextColumn = column + sign * step * deltaColumn;
        if (board[nextRow]?.[nextColumn] !== player) break;
        count += 1;
      }
    }
    if (count >= 4) return true;
  }
  return false;
}

function exactArrayResult(board, player, memo = new Map()) {
  const key = `${player}:${board.flat().join('')}`;
  const cached = memo.get(key);
  if (cached) return cached;

  let bestScore = -2;
  let bestColumns = [];
  for (let column = 0; column < 7; column += 1) {
    const row = drop(board, column, player);
    if (row < 0) continue;
    const score = hasLineFrom(board, row, column, player)
      ? 1
      : -exactArrayResult(board, player === RED ? YELLOW : RED, memo).score;
    board[row][column] = 0;
    if (score > bestScore) {
      bestScore = score;
      bestColumns = [column];
    } else if (score === bestScore) {
      bestColumns.push(column);
    }
  }

  const result = bestScore === -2
    ? { score: 0, columns: [] }
    : { score: bestScore, columns: bestColumns };
  memo.set(key, result);
  return result;
}

function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function randomLatePosition(random, remaining) {
  for (let attempt = 0; attempt < 10_000; attempt += 1) {
    const board = emptyBoard();
    let player = RED;
    let moves = 0;
    let ended = false;
    while (42 - moves > remaining) {
      const columns = [];
      for (let column = 0; column < 7; column += 1) {
        if (board[0][column] === 0) columns.push(column);
      }
      const column = columns[Math.floor(random() * columns.length)];
      const row = drop(board, column, player);
      moves += 1;
      if (hasLineFrom(board, row, column, player)) {
        ended = true;
        break;
      }
      player = player === RED ? YELLOW : RED;
    }
    if (!ended) return { board, player };
  }
  throw new Error('Could not generate a non-terminal late position.');
}

test('winning-square generation detects both ends and internal gaps', () => {
  const board = [
    [RED, 0, YELLOW, 0, RED, 0, RED],
    [RED, 0, YELLOW, 0, RED, RED, YELLOW],
    [YELLOW, 0, RED, YELLOW, YELLOW, YELLOW, RED],
    [RED, 0, RED, RED, RED, YELLOW, YELLOW],
    [YELLOW, RED, YELLOW, YELLOW, YELLOW, RED, YELLOW],
    [YELLOW, RED, YELLOW, YELLOW, RED, RED, RED],
  ];
  const result = chooseBitboardMove(position(board, YELLOW), {
    maximumDepth: 7,
    exactThreshold: 7,
  });
  assert.equal(result.solved, true);
  assert.ok(result.score > 0);
  assert.ok([1, 3].includes(result.action.column));
});

test('exact late-game bitboard results match independent array minimax', () => {
  const random = seededRandom(0xc04ec7);
  for (let sample = 0; sample < 250; sample += 1) {
    const remaining = 4 + Math.floor(random() * 5);
    const { board, player } = randomLatePosition(random, remaining);
    const expected = exactArrayResult(board.map((row) => [...row]), player);
    const actual = chooseBitboardMove(position(board, player), {
      exactThreshold: remaining,
      exactTableBits: 15,
    });
    assert.equal(actual.solver, 'bitboard-exact', `sample ${sample}`);
    const actualScore = actual.score > 0 ? 1 : actual.score < 0 ? -1 : 0;
    const expectedScore = expected.score > 0 ? 1 : expected.score < 0 ? -1 : 0;
    assert.equal(actualScore, expectedScore, `sample ${sample}`);
    assert.ok(expected.columns.includes(actual.action.column), `sample ${sample}`);
  }
});

test('Perfect AI uses the verified strategy before allocating a search table', () => {
  const perfectStrategy = {
    handoffRemaining: 24,
    entryCount: 227_455,
    lookup(key) {
      return key === 0n ? { key, moveMask: 1 << 3, outcome: 1 } : null;
    },
  };
  const updates = [];
  const result = chooseBitboardMove(position(emptyBoard(), RED), {
    difficulty: 'perfect',
    perfectStrategy,
    onIteration(update) { updates.push(update); },
  });

  assert.deepEqual(result.action, { type: ACTION_DROP, column: 3 });
  assert.equal(result.solver, 'perfect-strategy');
  assert.equal(result.solved, true);
  assert.equal(result.nodes, 0);
  assert.equal(result.strategyEntryCount, 227_455);
  assert.deepEqual(updates, [result]);
});

test('Perfect AI refuses an uncovered early position instead of falling back heuristically', () => {
  const perfectStrategy = {
    handoffRemaining: 24,
    entryCount: 0,
    lookup() { return null; },
  };
  assert.throws(
    () => chooseBitboardMove(position(emptyBoard(), RED), {
      difficulty: 'perfect',
      perfectStrategy,
    }),
    /coverage gap/,
  );
  assert.throws(
    () => chooseBitboardMove(position(emptyBoard(), RED), { difficulty: 'perfect' }),
    /could not be loaded/,
  );
});

test('Perfect AI hands late positions to the exact terminal solver', () => {
  const board = [
    [0, RED, YELLOW, 0, RED, 0, RED],
    [0, RED, RED, 0, YELLOW, YELLOW, YELLOW],
    [0, RED, YELLOW, YELLOW, RED, RED, RED],
    [0, YELLOW, RED, YELLOW, YELLOW, YELLOW, RED],
    [0, RED, YELLOW, YELLOW, YELLOW, RED, YELLOW],
    [YELLOW, RED, RED, RED, YELLOW, RED, YELLOW],
  ];
  const result = chooseBitboardMove(position(board, RED), {
    difficulty: 'perfect',
  });
  assert.equal(result.solver, 'bitboard-exact');
  assert.equal(result.solved, true);
  assert.deepEqual(result.action, { type: ACTION_DROP, column: 3 });
});

function mirrorImage(board) {
  return board.map((row) => [...row].reverse());
}

// Every position the AI, Yellow, meets after the human's first or second drop,
// with either side starting, the AI's own reply in between.
function earlyAiPositions(reply) {
  const after = (board, column, player) => {
    const next = board.map((row) => [...row]);
    drop(next, column, player);
    return next;
  };
  const positions = [];
  for (const start of [emptyBoard(), after(emptyBoard(), reply(emptyBoard()), YELLOW)]) {
    for (let first = 0; first < 7; first += 1) {
      const opened = after(start, first, RED);
      positions.push(opened);
      const answered = after(opened, reply(opened), YELLOW);
      for (let second = 0; second < 7; second += 1) positions.push(after(answered, second, RED));
    }
  }
  return positions;
}

// The strategy and the book store a position and its mirror image once, and
// exactTableResult maps a stored move back onto a board that is the other
// image. The stubs above answer the centre, its own mirror image, so only the
// committed tables show that mapping.
test('Perfect answers the mirror image of a 6x7 position with the mirror image of its move', async () => {
  // A strategy record holds one move, so the two replies mirror exactly.
  const strategy = decodePerfectStrategy(await readFile(new URL('../assets/perfect-strategy.bin', import.meta.url)));
  const reply = (board) => chooseBitboardMove(position(board), {
    difficulty: 'perfect',
    perfectStrategy: strategy,
  }).action.column;
  for (const board of earlyAiPositions(reply)) {
    const image = mirrorImage(board);
    if (image.join('/') === board.join('/')) continue;
    assert.equal(reply(image), 6 - reply(board), board.join('/'));
  }
});

test('a book move on the mirror image of a stored 6x7 position is the mirror image of a stored move', async () => {
  // The book can store several equally strong moves and breaks a tie toward
  // the left on either image, so its replies need not mirror exactly. It
  // keeps both images under the smaller of their two keys, so a move on the
  // image with the larger key must be the mirror image of a stored one.
  const book = decodePerfectBook(await readFile(new URL('../assets/perfect-book.bin', import.meta.url)));
  const reply = (board) => {
    const result = chooseBitboardMove(position(board), { difficulty: 'medium', perfectBook: book });
    assert.equal(result.solver, 'perfect-book', board.join('/'));
    return result.action.column;
  };
  const key = (board) => {
    const { current, mask } = boardToBitboard(board, YELLOW);
    return current + mask;
  };
  for (const board of earlyAiPositions(reply)) {
    for (const image of [board, mirrorImage(board)]) {
      const stored = key(mirrorImage(image));
      if (stored >= key(image)) continue; // stored as it stands, or its own mirror image
      const column = reply(image);
      assert.ok((book.lookup(stored).moveMask & (1 << (6 - column))) !== 0,
        `the book stores no mirror image of column ${column} for ${image.join('/')}`);
    }
  }
});

test('exact paths reject impossible or wrong-side positions and stop on terminal boards', () => {
  const strategy = {
    handoffRemaining: 24,
    lookup(key) { return { key, moveMask: 1 << 3, outcome: 1 }; },
  };

  const impossible = emptyBoard();
  impossible[5][0] = RED;
  impossible[5][1] = RED;
  assert.throws(
    () => chooseBitboardMove(position(impossible, YELLOW), {
      difficulty: 'perfect',
      perfectStrategy: strategy,
    }),
    /piece counts/,
  );

  const terminal = emptyBoard();
  terminal[5] = [RED, RED, RED, RED, YELLOW, YELLOW, YELLOW];
  const finished = chooseBitboardMove(position(terminal, YELLOW), {
    difficulty: 'perfect',
    perfectStrategy: strategy,
  });
  assert.equal(finished.action, null);
  assert.equal(finished.solver, 'terminal');
  assert.equal(finished.solved, true);

  const winnerRetained = chooseBitboardMove(position(terminal, RED), {
    difficulty: 'perfect',
    perfectStrategy: strategy,
  });
  assert.equal(winnerRetained.action, null);
  assert.equal(winnerRetained.solver, 'terminal');
  assert.ok(winnerRetained.score > 0);

  assert.throws(
    () => chooseBitboardMove(position(emptyBoard(), RED), {
      difficulty: 'perfect',
      aiPlayer: YELLOW,
      perfectStrategy: strategy,
    }),
    /side to move/,
  );
});

test('invalid positions cannot claim an exact book result or enter bounded search', () => {
  const board = emptyBoard();
  board[5][0] = RED;
  board[5][1] = RED;
  let lookups = 0;
  assert.throws(
    () => chooseBitboardMove(position(board, YELLOW), {
      perfectBook: {
        lookup() {
          lookups += 1;
          return { moveMask: 1 << 3, outcome: 1 };
        },
      },
    }),
    /piece counts/,
  );
  assert.equal(lookups, 0);
});

test('bitboard options fail fast instead of allocating unsafe tables', () => {
  assert.equal(boardToBitboard(emptyBoard(), 0), null);
  assert.throws(
    () => chooseBitboardMove(position(emptyBoard(), RED), {
      maximumDepth: 1,
      tableBits: 23,
    }),
    /8 through 22/,
  );
  assert.throws(
    () => chooseBitboardMove(position(emptyBoard(), RED), { maximumDepth: 0 }),
    /Maximum search depth/,
  );
  assert.throws(
    () => chooseBitboardMove(position(emptyBoard(), RED), { exactThreshold: 43 }),
    /Exact-search threshold/,
  );
  assert.throws(
    () => chooseBitboardMove(position(emptyBoard(), RED), { difficulty: 'impossible' }),
    /Unknown AI difficulty/,
  );
  assert.throws(
    () => chooseBitboardMove(position(emptyBoard(), RED), {
      difficulty: 'perfect',
      maximumDepth: 4,
    }),
    /does not accept a bounded-depth override/,
  );
});

test('injected exact records are validated before use', () => {
  const board = emptyBoard();
  const invalidRecords = [
    { key: 1n, moveMask: 1 << 3, outcome: 1 },
    { key: 0n, moveMask: 0, outcome: 1 },
    { key: 0n, moveMask: (1 << 2) | (1 << 3), outcome: 1 },
    { key: 0n, moveMask: 1 << 3, outcome: 4 },
  ];
  for (const record of invalidRecords) {
    assert.throws(
      () => chooseBitboardMove(position(board, RED), {
        difficulty: 'perfect',
        perfectStrategy: {
          handoffRemaining: 24,
          lookup() { return record; },
        },
      }),
      /wrong position key|invalid exact data/,
    );
  }
});

test('while Brutal solves, its reports carry the move it would play now, and it stops at its limit', () => {
  // The first position after the opening book, and one of the hardest there.
  const board = emptyBoard();
  [1, 2, 2, 2, 2, 1, 4, 4, 0].forEach((column, ply) => drop(board, column, ply % 2 === 0 ? RED : YELLOW));
  const updates = [];
  const result = chooseBitboardMove(position(board, YELLOW), { difficulty: 'brutal', onIteration(update) { updates.push(update); } });
  const ahead = updates.findLast(({ solver }) => solver === 'bitboard');
  const solving = updates.filter(({ solver }) => solver === 'bitboard-exact');
  assert.equal(ahead.depth, 16);
  assert.ok(solving.length > 100, `${solving.length} reports`);
  // The page offers Move now only while a report names a move.
  for (const update of solving) assert.deepEqual([update.action, update.solved], [ahead.action, false]);
  assert.ok(updates.every(({ nodes }, index) => index === 0 || nodes >= updates[index - 1].nodes));
  assert.deepEqual([result.solver, result.solved, result.nodes], ['bitboard', false, ahead.nodes + 10_000_001]);
});
