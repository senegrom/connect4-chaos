import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import {
  ACTION_DROP, ACTION_FLIP, ACTION_ROTATE_CCW, ACTION_ROTATE_CW, RED, YELLOW, applyAction, createBoard, legalActions,
  resolveActionOutcome,
} from '../src/engine.js';
import { decodePerfectChaosCompletePolicy } from '../src/perfect-chaos-complete.js';
import { boardOf, numberOf, verifyWinningStrategy, walkWinningStrategy } from '../scripts/perfect-chaos-win.mjs';
import { buildChaosGraph, canonicalChaosPosition, solveChaosGraph } from './reference/chaos-solver.js';

// The whole of the first player's win on 4x4 Connect Three: 17 moves, and
// everywhere else some move wins at once.
const SMALL = Object.freeze({
  format: 'connect4-chaos-win-v1', rows: 4, columns: 4, connect: 3,
  moves: ['1', '02', '1211', '101', '221', '1', '232', '', ''],
});

test('the first player wins 4x4 Connect Three, by seventeen moves', () => {
  assert.deepEqual(verifyWinningStrategy(SMALL), {
    rows: 4, columns: 4, connect: 3, positions: 89, wonAtOnce: 72, choices: 17, replies: 118,
  });
});

// The JavaScript endgame solver, written apart from the native ones, on every
// position of 4x4 Connect Three: what a move of the player to move is worth.
function secondSolver() {
  const graph = buildChaosGraph({ board: createBoard(4, 4), currentPlayer: RED, connect: 3, chaosMode: true },
    { maximumStates: 700_000 });
  const { values } = solveChaosGraph(graph);
  const boards = [canonicalChaosPosition(createBoard(4, 4), RED)];
  const indexOf = new Map([[boards[0].key, 0]]);
  for (let at = 0; at < graph.nodes.length; at += 1) {
    for (const { action, next } of graph.nodes[at].edges) {
      if (next < 0 || boards[next]) continue;
      boards[next] = canonicalChaosPosition(applyAction(boards[at].board, action, RED).board, YELLOW);
      indexOf.set(boards[next].key, next);
    }
  }
  return (board, action) => 0 - values[indexOf.get(canonicalChaosPosition(applyAction(board, action, RED).board, YELLOW).key)];
}

test('of 179 proofs with one move changed, missing or added, only the four that win as well pass', () => {
  const variants = [];
  for (const [pieces, layer] of SMALL.moves.entries()) {
    variants.push([pieces, `${layer}1`]);
    for (let at = 0; at < layer.length; at += 1) {
      variants.push([pieces, layer.slice(0, at) + layer.slice(at + 1)]);
      for (const digit of '0123456789') {
        if (digit !== layer[at]) variants.push([pieces, layer.slice(0, at) + digit + layer.slice(at + 1)]);
      }
    }
  }
  assert.equal(variants.length, 179);
  const passed = [];
  for (const [pieces, layer] of variants) {
    try {
      verifyWinningStrategy({ ...SMALL, moves: SMALL.moves.with(pieces, layer) });
      passed.push([pieces, layer]);
    } catch (error) {
      assert.match(error.message, /is not legal here|does not win|need not lose|has no move|no line reaches|round in circles/);
    }
  }
  assert.deepEqual(passed, [[0, '2'], [3, '121'], [4, '222'], [6, '832']]);
  // Each move of the proof wins by another solver's account too, and so does
  // each of those four.
  const worth = secondSolver();
  const digits = [{ type: ACTION_FLIP }, { type: ACTION_ROTATE_CW }, { type: ACTION_ROTATE_CCW }];
  for (const [pieces, layer] of [[0, '1'], ...passed]) {
    const moves = SMALL.moves.with(pieces, layer);
    walkWinningStrategy(SMALL, (number, at, index) => {
      const digit = Number(moves[at][index]);
      const action = digit < 7 ? { type: ACTION_DROP, column: digit } : digits[digit - 7];
      assert.equal(worth(boardOf(number, 4, 4), action), 1, `${at} pieces, move ${index} of ${layer}`);
      return digit;
    });
  }
});

test('every certified first-player win can be written as a proof, and passes', async () => {
  const manifestUrl = new URL('../data/perfect-chaos-complete/manifest.json', import.meta.url);
  const { policies } = JSON.parse(await readFile(manifestUrl, 'utf8'));
  const wins = policies.filter(({ role, rootValue }) => role === 1 && rootValue === 1);
  assert.equal(wins.length, 10);
  const digits = new Map([[ACTION_FLIP, 7], [ACTION_ROTATE_CW, 8], [ACTION_ROTATE_CCW, 9]]);
  let turned = 0;
  for (const { rows, columns, connect, file } of wins) {
    const policy = decodePerfectChaosCompletePolicy(new Uint8Array(await readFile(new URL(file, manifestUrl))));
    const board = { rows, columns, connect };
    const { moves, ...totals } = walkWinningStrategy(board, (number) => {
      const { action } = policy.lookup(boardOf(number, rows, columns), RED, RED, RED);
      if (action.type !== ACTION_DROP) turned += 1;
      return action.type === ACTION_DROP ? action.column : digits.get(action.type);
    });
    assert.deepEqual(verifyWinningStrategy({ format: SMALL.format, ...board, moves }), { ...board, ...totals });
  }
  assert.ok(turned > 0, 'some of these strategies turn or flip the board');
});

test('a move of the strategy that loses at once is refused', async () => {
  // A flip or a turn that completes a line of the opponent's loses for whoever
  // makes it. Such a move needs four pieces of the opponent: on 5x7 Connect
  // Four, whose whole proof CI checks in a job of its own (chaos:win:verify).
  const { moves, ...board } = JSON.parse(await readFile(new URL('../data/perfect-chaos-wins/5x7-c4.json', import.meta.url), 'utf8'));
  const turns = [ACTION_FLIP, ACTION_ROTATE_CW, ACTION_ROTATE_CCW];
  let lost = null;
  assert.throws(() => walkWinningStrategy(board, (number, pieces, at) => {
    const position = boardOf(number, 5, 7);
    const digit = turns.findIndex((type) => {
      const { status, winner } = resolveActionOutcome(applyAction(position, { type }, RED).board, 4, RED, type, null);
      return status === 'won' && winner === YELLOW;
    });
    if (digit < 0) return Number(moves[pieces][at]);
    lost ??= `with ${pieces} pieces, position ${number}`;
    return 7 + digit;
  }), (error) => error.message === `The proof's move does not win ${lost}.`);
});

test('a strategy that could turn the board for ever is refused', () => {
  // Turning the empty board loses nothing and wins nothing: the opponent turns
  // it back, for as long as it likes.
  const board = { rows: 4, columns: 5, connect: 4 };
  assert.throws(() => walkWinningStrategy(board, () => 8), /round in circles with 0 pieces/);
});

test('an opponent that need not lose is noticed', () => {
  // A drawn board has no winning strategy: whatever is played, some reply
  // wins or the board fills up.
  for (const digit of [0, 1, 2, 3]) {
    assert.throws(() => walkWinningStrategy({ rows: 4, columns: 4, connect: 4 }, (number) => {
      const columns = legalActions(boardOf(number, 4, 4), false).map((action) => action.column);
      return columns.includes(digit) ? digit : columns[0];
    }), /need not lose|does not win/);
  }
});

test('a position and its mirror image share a number, and a number gives its position back', () => {
  let seed = 7;
  const random = (count) => { seed = (seed * 1103515245 + 12345) % 2147483648; return Math.floor(seed / 2147483648 * count); };
  const seen = new Map();
  for (let round = 0; round < 300; round += 1) {
    let board = createBoard(5, 7);
    let player = RED;
    for (let ply = 0; ply < random(30); ply += 1) {
      const actions = legalActions(board, true);
      if (actions.length === 0) break;
      board = applyAction(board, actions[random(actions.length)], player).board;
      player = player === RED ? YELLOW : RED;
    }
    const number = numberOf(board, 5);
    assert.ok(Number.isSafeInteger(number));
    const mirrored = board.map((row) => [...row].reverse());
    assert.equal(numberOf(mirrored, 5), number);
    const back = JSON.stringify(boardOf(number, 5, 7));
    assert.ok([board, mirrored].some((image) => JSON.stringify(image) === back));
    const known = seen.get(number);
    if (known !== undefined) assert.equal(known, back);
    seen.set(number, back);
  }
  assert.ok(seen.size > 200);
});

test('anything that is not a proof of a Chaos win is refused', () => {
  for (const change of [{ format: 'other' }, { rows: 0 }, { rows: 4.5 }, { rows: 6, columns: 7 }, { connect: 0 }, { connect: 5 },
    { moves: 'none' }, { moves: ['1', 7] }, { moves: ['x'] }]) {
    assert.throws(() => verifyWinningStrategy({ ...SMALL, ...change }), /Not a proof of a Chaos win/, JSON.stringify(change));
  }
  for (const other of [null, undefined, [], 'proof']) assert.throws(() => verifyWinningStrategy(other), /Not a proof/);
});
