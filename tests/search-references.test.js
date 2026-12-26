import assert from 'node:assert/strict';
import test from 'node:test';

import { chooseMove } from '../src/ai.js';
import { evaluateBoard } from '../src/board-evaluation.js';
import { solveChaosProofPosition } from '../src/chaos-proof.js';
import { solveChaosPosition } from '../src/chaos-solver.js';
import { solveClassicPosition } from '../src/classic-solver.js';
import {
  RED, YELLOW, applyAction, createBoard, immediateWinningActions, legalActions, otherPlayer, resolveActionOutcome,
} from '../src/engine.js';
import { runSearch } from '../src/search-kernel.js';
import * as chaosProof from './reference/chaos-proof.js';
import * as chaosSolver from './reference/chaos-solver.js';
import * as classicSolver from './reference/classic-solver.js';

// The searches in search/ against others that do the same in another way.
function dice(seed) {
  let state = seed;
  return (sides) => {
    state = (Math.imul(state, 1_103_515_245) + 12_345) >>> 0;
    return Math.floor(state / 2 ** 32 * sides);
  };
}

/** A board from its rows as text, "2001/2002": 0 for an empty cell. */
const readBoard = (text) => text.split('/').map((row) => Array.from(row, Number));

/** A position of a random round, which still goes on: with `empty` empty cells, or with more if the round gets stuck. */
function endgame(roll, [rows, cols, connect], chaosMode, empty) {
  let board = createBoard(rows, cols);
  let currentPlayer = RED;
  for (let ply = 0; ply < 3 * rows * cols && board.flat().filter((cell) => cell === 0).length > empty; ply += 1) {
    const quiet = legalActions(board, chaosMode).map((action) => ({ action, ...applyAction(board, action, currentPlayer) }))
      .filter((next) => resolveActionOutcome(next.board, connect, currentPlayer, next.action.type,
        next.action.type === 'drop' ? next : null).status === 'playing');
    if (!quiet.length) break;
    // Mostly drops, or the board would not fill.
    const drops = quiet.filter(({ action }) => action.type === 'drop');
    const from = drops.length && roll(5) ? drops : quiet;
    board = from[roll(from.length)].board;
    currentPlayer = otherPlayer(currentPlayer);
  }
  return { board, currentPlayer, connect, chaosMode };
}

function outcome(solve, position, options) {
  try {
    const { elapsedMs, ...result } = solve(position, options);
    return result;
  } catch ({ code, message }) {
    return { code, message };
  }
}

const KINDS = [[4, 4, 3], [4, 5, 4], [5, 4, 3], [5, 5, 4], [6, 6, 5], [6, 7, 4], [7, 6, 4]];

// The exact solvers: the same answers as from the JavaScript ones whose place
// they took, and the same errors at a limit.
test('exact Chaos endgames come out as from the JavaScript solver', () => {
  const roll = dice(5);
  for (let i = 0; i < 42; i += 1) {
    const position = endgame(roll, KINDS[i % KINDS.length], true, 2 + roll(4));
    const options = { maximumStates: 1 + roll(3_000) };
    assert.deepEqual(outcome(solveChaosPosition, position, options),
      outcome(chaosSolver.solveChaosPosition, position, options), JSON.stringify({ position, options }));
  }
});

test('bounded Chaos proofs come out as from the JavaScript solver', () => {
  const roll = dice(6);
  for (let i = 0; i < 42; i += 1) {
    const position = endgame(roll, KINDS[i % KINDS.length], true, 3 + roll(30));
    const options = { dropDepth: 1 + roll(3), maximumStates: 200 + roll(3_000) };
    assert.deepEqual(outcome(solveChaosProofPosition, position, options),
      outcome(chaosProof.solveChaosProofPosition, position, options), JSON.stringify({ position, options }));
  }
});

// How many positions the classic one looks at, and which of several equal
// moves it plays, depends on its order: tests/search-numbers.test.js has those.
test('exact classic positions have the value the JavaScript solver finds', () => {
  const roll = dice(7);
  for (let i = 0; i < 42; i += 1) {
    const position = endgame(roll, KINDS[i % KINDS.length], false, 4 + roll(12));
    const { value, score } = solveClassicPosition(position);
    const reference = classicSolver.solveClassicPosition(position);
    assert.deepEqual({ value, score }, { value: reference.value, score: reference.score }, JSON.stringify(position));
  }
});

test('a limit above 32 bits keeps its upper half', () => {
  const position = { board: createBoard(4, 4), currentPlayer: RED, connect: 4, chaosMode: false };
  const { nodes } = solveClassicPosition(position, { maximumNodes: 2 ** 32 + 10 });
  assert.ok(nodes > 10, `${nodes} positions`);
});

test('a long exact search reports every 65,536 positions', () => {
  const reports = [];
  solveClassicPosition({ board: createBoard(5, 6), currentPlayer: RED, connect: 4, chaosMode: false },
    { onIteration: ({ nodes }) => reports.push(nodes) });
  reports.pop();
  assert.ok(reports.length > 3, `${reports.length} reports`);
  assert.deepEqual(reports, reports.map((_nodes, index) => index * 65_536));
});

const MATE_SCORE = 10_000_000;

/** What a position is worth to the AI by plain minimax over the page's evaluation: every move, and nothing clever. After
 * the last one it goes on for up to `threats` moves while the opponent could win at once, with the moves that stop that. */
function plainMinimax({ board, currentPlayer, connect, chaosMode }, aiPlayer, depth, threats = 0, ply = 0) {
  const won = (winner, at = ply) => (winner === aiPlayer ? MATE_SCORE - at : at - MATE_SCORE);
  const opponent = otherPlayer(currentPlayer);
  const winsNow = (at, player) => immediateWinningActions(at, player, connect, chaosMode).length > 0;
  if (depth === 0) {
    if (winsNow(board, currentPlayer)) return won(currentPlayer);
    if (threats === 0 || !winsNow(board, opponent)) return evaluateBoard(board, connect, aiPlayer);
  }
  const scores = legalActions(board, chaosMode).flatMap((action) => {
    const next = applyAction(board, action, currentPlayer);
    const { status, winner } = resolveActionOutcome(next.board, connect, currentPlayer, action.type,
      action.type === 'drop' ? next : null);
    if (status !== 'playing') return [status === 'won' ? won(winner) : 0];
    if (depth === 0 && winsNow(next.board, opponent)) return [];
    return [plainMinimax({ board: next.board, currentPlayer: opponent, connect, chaosMode },
      aiPlayer, Math.max(depth - 1, 0), depth === 0 ? threats - 1 : threats, ply + 1)];
  });
  if (scores.length === 0) return won(opponent, ply + 1);
  return currentPlayer === aiPlayer ? Math.max(...scores) : Math.min(...scores);
}

for (const chaosMode of [true, false]) {
  test(`shallow ${chaosMode ? 'Chaos' : 'classic'} searches come out as plain minimax over the page's evaluation`, () => {
    const roll = dice(9);
    const kinds = [[7, 6, 4], [5, 5, 4], [8, 8, 4], [9, 10, 5], [5, 9, 3], ...(chaosMode ? [[6, 7, 4]] : [])];
    for (let i = 0; i < 60; i += 1) {
      const kind = kinds[i % kinds.length];
      const position = endgame(roll, kind, chaosMode, roll(kind[0] * kind[1] - 3));
      const aiPlayer = roll(4) ? position.currentPlayer : otherPlayer(position.currentPlayer);
      const quiescenceDepth = i % 3;
      const scores = [];
      chooseMove(position, {
        difficulty: 'brutal', aiPlayer, maximumDepth: 2, quiescenceDepth, chaosTransformBudget: 0,
        chaosExactEmptyThreshold: 0, onIteration: ({ score }) => scores.push(score),
      });
      // A won or lost round ends the search; one that looks best after a turn is looked at once more.
      scores.slice(0, 2).forEach((score, index) => {
        assert.equal(score, plainMinimax(position, aiPlayer, index + 1, quiescenceDepth),
          JSON.stringify({ position, aiPlayer, quiescenceDepth, depth: index + 1 }));
      });
      assert.ok(scores.length > 0);
    }
  });
}

/** Everything a Chaos search reports: move, score, depth, positions, table hits and whether it looked at a turn once more. */
function chaosReports(position, aiPlayer, settings) {
  const reports = [];
  const answer = runSearch('search_chaos', position, aiPlayer, settings, { onProgress: (report) => reports.push(report.slice(0, 6)) });
  return { reports, answer: answer.slice(0, 6) };
}

// With a budget the Chaos search tries its moves in another order, and asks of
// most only whether they are better. That may decide which of two equal moves
// it plays, and no score. A search with a small budget is the beginning of one
// with a large budget: of a depth that was broken off nothing may be left.
test('a budget changes no score of a Chaos search, and what it breaks off does not count', () => {
  const roll = dice(13);
  const kinds = [[4, 4, 3], [4, 4, 4], [5, 4, 3], [5, 5, 4], [4, 6, 4], [6, 7, 4], [8, 8, 4]];
  let looks = 0, brokenOff = 0, decided = 0;
  for (let i = 0; i < 210; i += 1) {
    const [rows, cols, connect] = kinds[i % kinds.length];
    const position = endgame(roll, [rows, cols, connect], true, 1 + roll(rows * cols));
    const aiPlayer = roll(4) ? position.currentPlayer : otherPlayer(position.currentPlayer);
    const quiescence = roll(5);
    const settings = (depth, budget) => [depth, i % 4, quiescence, 1, 0, budget];
    const label = JSON.stringify({ position, aiPlayer, settings: settings(1, 0) });
    const { reports } = chaosReports(position, aiPlayer, settings(1, 4_000));
    const plain = reports.filter(([, , , , , again]) => !again);
    const asked = chaosReports(position, aiPlayer, settings(plain.length, 0)).reports;
    const scores = (list) => list.map(([, score, depth]) => [depth, score]);
    assert.deepEqual(scores(plain), scores(asked.slice(0, plain.length)), label);
    // Both look at a turn once more, if that is the best move, unless the budget ends before.
    const [again, askedAgain] = [reports[plain.length], asked[plain.length]];
    if (again && askedAgain) assert.deepEqual(scores([again]), scores([askedAgain]), label);
    if (Math.abs(plain.at(-1)[1]) > MATE_SCORE / 2) decided += 1;

    for (const budget of [1, 5, 20, 80, 300, 1_000]) {
      const short = chaosReports(position, aiPlayer, settings(1, budget));
      for (const report of short.reports) {
        assert.deepEqual(report.slice(0, 5), reports[report[2] - 1]?.slice(0, 5), `${label} ${budget}`);
        if (report[5]) looks += 1;
      }
      const [action, score, depth] = short.reports.at(-1) ?? [0, 0, 0];
      assert.deepEqual(short.answer.slice(0, 3), [action, score, depth], `${label} ${budget}`);
      if (short.answer[3] >= 10 * budget) brokenOff += 1;
    }
  }
  assert.ok(looks > 20 && brokenOff > 100 && decided > 20, `${looks} last looks, ${brokenOff} broken off, ${decided} decided`);
});

test('a lost player loses as late as possible', () => {
  // After Yellow's drop Red has that column left, where Yellow wins next, and
  // every turn of the board gives Yellow a line at once.
  const chaos = { board: readBoard('1011/2021/2022/1012'), currentPlayer: YELLOW, connect: 3, chaosMode: true };
  assert.equal(plainMinimax(chaos, YELLOW, 2), MATE_SCORE - 2);
  for (const budget of [0, 30]) {
    const { reports } = chaosReports(chaos, YELLOW, [2, 1, 0, 1, 0, budget]);
    assert.deepEqual(reports.at(-1).slice(0, 3), [1, MATE_SCORE - 2, 2], `budget ${budget}`);
  }
  // Red's answer to Yellow's drop makes two threats. Looking one drop ahead,
  // only following threats shows it.
  const classic = { board: readBoard('2001/2002/1001/2101'), currentPlayer: YELLOW, connect: 3, chaosMode: false };
  const { score } = chooseMove(classic, { difficulty: 'brutal', maximumDepth: 1, quiescenceDepth: 2 });
  assert.deepEqual([score, plainMinimax(classic, YELLOW, 1, 2)], [3 - MATE_SCORE, 3 - MATE_SCORE]);
});

test('three and four drops that win at once weigh as much as on the page', () => {
  for (const [board, currentPlayer, connect] of [
    ['0000000/0000000/0010001/0120002/1220001/2120222/1210111', 2, 4],
    ['000000000/000000000/000000000/000100002/012210021', 1, 3],
  ]) {
    const position = {
      board: readBoard(board), currentPlayer, connect, chaosMode: false,
    };
    for (const aiPlayer of [1, 2]) {
      const scores = [];
      chooseMove(position, {
        difficulty: 'brutal', aiPlayer, maximumDepth: 1, quiescenceDepth: 0, onIteration: ({ score }) => scores.push(score),
      });
      assert.deepEqual(scores, [plainMinimax(position, aiPlayer, 1)]);
      assert.ok(Math.abs(scores[0]) > 40_000, `${scores[0]}`);
    }
  }
});

test('once Brutal solves classic rounds, its moves keep what the position is worth', () => {
  const roll = dice(11);
  const value = (position) => classicSolver.solveClassicPosition(position).value;
  const kinds = [[4, 4, 4, 14], [5, 4, 4, 16], [5, 5, 4, 18], [6, 5, 4, 18], [4, 7, 4, 18], [7, 6, 4, 18], [6, 7, 4, 18], [7, 7, 5, 16]];
  const outcomes = new Set();
  for (let i = 0; i < 40; i += 1) {
    const [rows, cols, connect, empty] = kinds[i % kinds.length];
    const position = endgame(roll, [rows, cols, connect], false, empty);
    const { action } = chooseMove(position, { difficulty: 'brutal' });
    const next = applyAction(position.board, action, position.currentPlayer);
    const { status } = resolveActionOutcome(next.board, connect, position.currentPlayer, 'drop', next);
    const kept = status === 'won' ? 1 : status === 'draw' ? 0
      : 0 - value({ ...position, board: next.board, currentPlayer: otherPlayer(position.currentPlayer) });
    const worth = value(position);
    outcomes.add(worth);
    assert.equal(kept, worth, JSON.stringify({ position, action }));
  }
  assert.equal(outcomes.size, 3, 'won, drawn and lost positions');
});

test('at its limit the solver has given up the drop looking ahead preferred if that is lost, and only then', () => {
  const roll = dice(12);
  const value = (position) => classicSolver.solveClassicPosition(position).value;
  let kept = 0, givenUp = 0;
  for (let i = 0; i < 24; i += 1) {
    const position = endgame(roll, [[5, 5, 4], [6, 5, 4], [6, 6, 5]][i % 3], false, 13);
    const { board, connect, currentPlayer } = position;
    if (value(position) < 0 || immediateWinningActions(board, currentPlayer, connect, false).length) continue;
    for (const action of legalActions(board, false)) {
      const next = { ...position, board: applyAction(board, action, currentPlayer).board, currentPlayer: otherPlayer(currentPlayer) };
      if (immediateWinningActions(next.board, next.currentPlayer, connect, false).length) continue;
      const ahead = { action, score: 0, depth: 1, nodes: 5, elapsedMs: 0, tableHits: 0 };
      const told = [];
      const { nodes } = solveClassicPosition(position, { ahead, onIteration: (report) => report.solved || told.push(report.action) });
      // The page offers Move now only while a report names a move.
      assert.deepEqual(told, told.map(() => action));
      const short = solveClassicPosition(position, { ahead, maximumNodes: nodes - 6 });
      assert.deepEqual([short.solved, short.nodes], [undefined, nodes], JSON.stringify({ position, action }));
      const lost = value(next) === 1;
      assert.equal(short.action.column === action.column, !lost, JSON.stringify({ position, action, played: short.action }));
      if (lost) givenUp += 1; else kept += 1;
    }
  }
  assert.ok(kept > 10 && givenUp > 3, `${kept} kept, ${givenUp} given up`);
});
