import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { createExactSolver, createGeometry, replayPerfectClassicPolicy } from '../scripts/perfect-classic-policy.mjs';
import { solveClassicPosition } from '../src/classic-solver.js';
import {
  ACTION_DROP, EMPTY, RED, YELLOW, applyAction, createBoard, immediateWinningActions, legalActions, otherPlayer,
  resolveActionOutcome,
} from '../src/engine.js';
import { decodePerfectClassicRecords } from '../src/perfect-classic-format.js';

// The release gate's replay solves every handoff with a solver of its own. Here
// it meets the page's, on late positions of random rounds: every width and
// height a policy can have, whose mirror images and column halves it packs in
// its own way, and every connect length a line check steps through differently.
test('the replay\'s exact solver agrees with the page\'s', () => {
  let state = 11;
  const random = (limit) => {
    state = (Math.imul(state, 1_103_515_245) + 12_345) >>> 0;
    return (state >>> 16) % limit;
  };
  const found = { '-1': 0, 0: 0, 1: 0 };
  for (let columns = 1; columns <= 7; columns += 1) {
    for (let rows = 1; rows <= 7; rows += 1) {
      for (const connect of [2, 3, 4, 5].filter((length) => length <= Math.max(rows, columns))) {
        const geometry = createGeometry(rows, columns, connect);
        // The smallest table, where positions meet each other's entries most.
        const solver = createExactSolver(geometry, { tableBits: 8 });
        for (let attempt = 0, solved = 0; attempt < 60 && solved < 10; attempt += 1) {
          let board = createBoard(rows, columns);
          let mover = RED;
          let live = true;
          for (let left = rows * columns - 1 - random(14); left > 0 && live; left -= 1) {
            const actions = legalActions(board);
            const action = actions[random(actions.length)];
            const applied = applyAction(board, action, mover);
            live = resolveActionOutcome(applied.board, connect, mover, ACTION_DROP, applied).status === 'playing';
            board = applied.board;
            mover = otherPlayer(mover);
          }
          // A win on the spot says little, so most rounds that have one are left.
          if (!live || (attempt % 5 > 0 && immediateWinningActions(board, mover, connect, false).length > 0)) continue;
          solved += 1;
          const position = { current: 0n, mask: 0n, moves: 0 };
          board.forEach((cells, row) => cells.forEach((cell, column) => {
            if (cell === EMPTY) return;
            const bit = geometry.bottomMasks[column] << BigInt(rows - 1 - row);
            position.mask |= bit;
            if (cell === mover) position.current |= bit;
            position.moves += 1;
          }));
          const { value } = solveClassicPosition({ board, currentPlayer: mover, connect, chaosMode: false });
          assert.equal(solver.solve(position), value + 0, JSON.stringify({ board, mover, connect }));
          found[value] += 1;
        }
      }
    }
  }
  assert.ok(Math.min(...Object.values(found)) > 80, JSON.stringify(found));
  for (const [rows, columns, connect] of [[8, 4, 4], [4, 9, 4], [4, 4, 1]]) {
    assert.throws(() => createExactSolver(createGeometry(rows, columns, connect)), /up to seven rows, eight columns and lines of two/);
  }
});

// The catalog keeps what each replay counted. A search that visits as many
// positions, meets as many again and stores as many bounds is the same one.
test('a replay repeats the search its catalog entry records', async () => {
  const catalog = new URL('../data/perfect-classic/', import.meta.url);
  const { policies } = JSON.parse(await readFile(new URL('manifest.json', catalog), 'utf8'));
  for (const [rows, columns] of [[4, 5], [5, 4], [7, 4]]) {
    for (const entry of policies.filter((policy) => policy.rows === rows && policy.columns === columns)) {
      const policy = decodePerfectClassicRecords(await readFile(new URL(entry.file, catalog)), entry);
      assert.deepEqual(replayPerfectClassicPolicy(policy, { exactTableBits: entry.replay.exactTableBits }), entry.replay,
        entry.file);
    }
  }
});
