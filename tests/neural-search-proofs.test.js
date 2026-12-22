import assert from 'node:assert/strict';
import test from 'node:test';

import { solveChaosProofPosition } from '../src/chaos-proof.js';
import {
  ACTION_DROP, ACTION_FLIP, EMPTY, RED, applyAction, createBoard, immediateWinningActions, legalActions, otherPlayer,
  positionKey, resolveActionOutcome, sameAction,
} from '../src/engine.js';
import { bestAction, searchPosition } from '../src/neural-search.js';

// What the search calls certain has to be so whatever the network says: a
// wrong "certain" loss would never be looked at again, and a wrong win would
// be played at once. So the network here answers at random.

function generator(seed) {
  let state = seed >>> 0;
  return () => {                                  // mulberry32, in [0, 1)
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
}

function randomNetwork(random) {
  const logits = (length) => Float32Array.from({ length }, () => random() * 6 - 3);
  const output = () => ({ policy: logits(13), value: logits(3), q: logits(39) });
  return { evaluate: async () => output(), evaluateMany: async (items) => items.map(output) };
}

const outcomeOf = (applied, action, player, connect) => resolveActionOutcome(applied.board, connect, player,
  action.type, action.type === ACTION_DROP ? applied : null);
const emptyCells = (board) => board.flat().filter((cell) => cell === EMPTY).length;

/** A random unfinished game down to `empties` empty cells and `turns` flips or
 * rotations on, with the counts the page keeps. */
function randomPosition(random, { rows, cols, connect, chaosMode, empties, transforms = 0.3, turns = 0 }) {
  for (;;) {
    let board = createBoard(rows, cols);
    let currentPlayer = RED;
    const counts = new Map([[positionKey(board, currentPlayer, connect, chaosMode), 1]]);
    let live = true;
    let left = turns;
    while (live && (emptyCells(board) > empties || left > 0)) {
      const arrived = emptyCells(board) <= empties;
      if (arrived) left -= 1;
      const legal = legalActions(board, chaosMode);
      const turned = legal.filter((action) => action.type !== ACTION_DROP);
      const pool = arrived || (turned.length > 0 && random() < transforms) ? turned
        : legal.filter((action) => action.type === ACTION_DROP);
      const action = pool[Math.floor(random() * pool.length)];
      const applied = applyAction(board, action, currentPlayer);
      if (outcomeOf(applied, action, currentPlayer, connect).status !== 'playing') { live = false; break; }
      board = applied.board;
      currentPlayer = otherPlayer(currentPlayer);
      const key = positionKey(board, currentPlayer, connect, chaosMode);
      counts.set(key, (counts.get(key) ?? 0) + 1);
      live = counts.get(key) < 3;
    }
    if (live) return { board, currentPlayer, connect, chaosMode, repetitionCounts: counts };
  }
}

/** A classic endgame played out in full: its value for the player to move, and
 * the plies its quickest win or longest defence takes. */
function playedOut(board, player, connect, memo) {
  const key = positionKey(board, player, connect, false);
  if (memo.has(key)) return memo.get(key);
  let best = null;
  for (const action of legalActions(board, false)) {
    const applied = applyAction(board, action, player);
    const { status } = outcomeOf(applied, action, player, connect);
    let found = { value: status === 'won' ? 1 : 0, plies: 1 };
    if (status === 'playing') {
      const { value, plies } = playedOut(applied.board, otherPlayer(player), connect, memo);
      found = { value: value === 0 ? 0 : -value, plies: plies + 1 };
    }
    const sooner = best && (found.value === 1 ? found.plies < best.plies : found.plies > best.plies);
    if (!best || found.value > best.value || (found.value === best.value && sooner)) best = found;
  }
  memo.set(key, best);
  return best;
}

/** Each legal action's exact value for the mover, from a solver of the child. */
function exactValues(position, solve) {
  const { board, currentPlayer, connect } = position;
  return legalActions(board, position.chaosMode).map((action) => {
    const applied = applyAction(board, action, currentPlayer);
    const outcome = outcomeOf(applied, action, currentPlayer, connect);
    if (outcome.status === 'draw') return { value: 0 };
    if (outcome.status === 'won') return { value: outcome.winner === currentPlayer ? 1 : -1, now: true };
    return solve(applied.board, otherPlayer(currentPlayer));
  });
}

/** Runs `play(random, network, game)` for every game at once and adds up what
 * they return. A search waits for a timer after every round, which is most of
 * its time here, and the games are independent: each has its own generator. */
async function overGames(count, seed, play) {
  const results = await Promise.all(Array.from({ length: count }, (_, game) => {
    const random = generator(seed + game);
    return play(random, randomNetwork(random), game);
  }));
  return results.reduce((sum, result) => sum + result, 0);
}

/** Whether the rules decide a position: its player wins on the spot, or loses
 * whatever they play, by the move itself or to the reply. */
function decidedByRules({ board, mover }, { connect, chaosMode }) {
  const winsNow = (cells, player) => immediateWinningActions(cells, player, connect, chaosMode).length > 0;
  return winsNow(board, mover) || legalActions(board, chaosMode).every((action) => {
    const applied = applyAction(board, action, mover);
    const { status } = outcomeOf(applied, action, mover, connect);
    return status === 'won' || (status === 'playing' && winsNow(applied.board, otherPlayer(mover)));
  });
}

async function assertCertain(position, exact, network, { simulations, batched = false }, label) {
  const asked = [];
  let outcome = null;
  const result = await searchPosition(position, async (board, mover) => {
    asked.push({ board, mover });
    return network.evaluate();
  }, {
    simulations,
    evaluateMany: batched ? async (items) => {
      asked.push(...items);
      return network.evaluateMany(items);
    } : null,
    onProgress: (...report) => { [, , outcome] = report; },
  });
  // Nobody asks the network what the rules decide. The position to move in is
  // always asked, and one of this round's own may be a turn from a draw.
  if (![...position.repetitionCounts].some(([, count]) => count > 1)) {
    const needless = asked.find((entry) => entry.board !== position.board && decidedByRules(entry, position));
    assert.equal(needless, undefined, label);
  }
  // What is reported counts a certain result as certain for every simulation,
  // also for those that came before it was known.
  const mean = (each) => result.visits.reduce((sum, count, index) => (
    count > 0 ? sum + result.policy[index] * each(index) : sum), 0);
  assert.ok(Math.abs(result.value - mean((index) => result.actionValues[index])) < 1e-9, label);
  outcome.forEach((share, at) => {
    assert.ok(Math.abs(share - mean((index) => result.actionOutcomes[index][at])) < 1e-9, label);
  });
  let certain = 0;
  result.terminalValues.forEach((value, index) => {
    if (value === null) return;
    certain += 1;
    const known = exact[index];
    assert.equal(value, known.value, `${label}: ${JSON.stringify(result.actions[index])}`);
    // Only a move that wins on the spot takes a single ply.
    if (value === 1) assert.equal(result.terminalPlies[index] === 1, known.now === true, label);
    // The search may have found a longer win than the shortest there is, so it
    // never says that the end comes sooner than it can be made to come.
    if (value !== 0 && known.plies !== undefined) {
      assert.ok(result.terminalPlies[index] >= known.plies, `${label}: ${result.terminalPlies[index]} plies, not ${known.plies}`);
      assert.equal(result.terminalPlies[index] % 2, value === 1 ? 1 : 0, `${label}: a drop never loses by itself`);
    }
  });
  // The move played is never worse than a certain result it could have had,
  // and a position lost whatever is played is held as long as it can be.
  const { terminalValues, terminalPlies } = result;
  const chosen = result.actions.indexOf(bestAction(result));
  if (terminalValues.includes(1)) assert.equal(terminalValues[chosen], 1, label);
  if (terminalValues.some((value) => value !== -1)) assert.notEqual(terminalValues[chosen], -1, label);
  else assert.equal(terminalPlies[chosen], Math.max(...terminalPlies), label);
  return certain;
}

test('every certain result is the exact one: Chaos endgames, one leaf at a time and in batches', async () => {
  const certain = await overGames(36, 20261222, async (random, network, game) => {
    const [rows, cols, connect] = [[4, 4, 3], [4, 4, 4], [3, 5, 4], [4, 3, 3]][game % 4];
    const empties = 2 + (game % 3);
    const position = randomPosition(random, { rows, cols, connect, chaosMode: true, empties });
    // The proof knows no history, so the search is given none either. Taken
    // to the last empty cell it has no horizon left: every action is exact.
    position.repetitionCounts = [];
    const { actionBounds } = solveChaosProofPosition(position, { dropDepth: empties, maximumStates: 200_000 });
    const winsNow = immediateWinningActions(position.board, position.currentPlayer, connect, true);
    const exact = legalActions(position.board, true).map((action) => {
      const { lower, upper } = actionBounds.find((entry) => sameAction(entry.action, action));
      assert.equal(lower, upper);
      return { value: lower, now: winsNow.some((win) => sameAction(win, action)) };
    });
    let found = 0;
    for (const options of [{ simulations: 64 }, { simulations: 128, batched: true }]) {
      found += await assertCertain(position, exact, network, options, `game ${game} ${rows}x${cols} c${connect}`);
    }
    return found;
  });
  assert.ok(certain > 120, `only ${certain} certain results: the test has little to say`);
});

test('every certain result is the exact one: classic endgames', async () => {
  const certain = await overGames(60, 7, async (random, network, game) => {
    const [rows, cols] = [[4, 5], [5, 5], [6, 7], [5, 6]][game % 4];
    const position = randomPosition(random, { rows, cols, connect: 4, chaosMode: false, empties: 7 + (game % 4) });
    const memo = new Map();
    const exact = exactValues(position, (board, currentPlayer) => {
      const { value, plies } = playedOut(board, currentPlayer, 4, memo);
      return { value: value === 0 ? 0 : -value, plies: plies + 1 };
    });
    let found = 0;
    for (const options of [{ simulations: 64 }, { simulations: 128, batched: true }]) {
      found += await assertCertain(position, exact, network, options, `game ${game} ${rows}x${cols}`);
    }
    return found;
  });
  assert.ok(certain > 100, `only ${certain} certain results: the test has little to say`);
});

// The game's own rule, followed to the letter: the third occurrence of a
// position in this very round is a draw, whatever the position is worth. The
// lines to follow multiply with every position that can come round again, so
// it gives up, with null, after `budget.left` of them.
function literalValue(board, player, connect, counts, memo, budget) {
  budget.left -= 1;
  if (budget.left < 0) return null;
  const id = `${positionKey(board, player, connect, true)}|${[...counts].filter(([, count]) => count > 0)
    .map(([key, count]) => `${key}=${count}`).sort().join(';')}`;
  const known = memo.get(id);
  if (known !== undefined) return known;
  let best = -1;
  for (const action of legalActions(board, true)) {
    const applied = applyAction(board, action, player);
    const outcome = outcomeOf(applied, action, player, connect);
    let value;
    if (outcome.status === 'won') value = outcome.winner === player ? 1 : -1;
    else if (outcome.status === 'draw') value = 0;
    else {
      const next = otherPlayer(player);
      const key = positionKey(applied.board, next, connect, true);
      const seen = (counts.get(key) ?? 0) + 1;
      if (seen >= 3) value = 0;
      else {
        counts.set(key, seen);
        const below = literalValue(applied.board, next, connect, counts, memo, budget);
        if (seen === 1) counts.delete(key); else counts.set(key, seen - 1);
        if (below === null) return null;
        value = below === 0 ? 0 : -below;
      }
    }
    if (value > best) best = value;
    if (best === 1) break;
  }
  memo.set(id, best);
  return best;
}

test('with positions of this round seen before, certain results follow the round\'s own history', async () => {
  let followed = 0;
  let decidedByHistory = 0;
  const certain = await overGames(120, 99, async (random, network, game) => {
    const [rows, cols, connect, empties] = [[3, 3, 3, 1], [2, 3, 3, 2], [3, 3, 3, 2], [3, 2, 3, 1]][game % 4];
    const position = randomPosition(random, { rows, cols, connect, chaosMode: true, empties, turns: 1 + (game % 3) });
    // Only positions with as many pieces as the board can come round again.
    const pieces = (key) => [...key.slice(key.lastIndexOf(':') + 1)].filter((cell) => cell === '1' || cell === '2').length;
    const layer = rows * cols - emptyCells(position.board);
    const counts = new Map([...position.repetitionCounts].filter(([key]) => pieces(key) === layer));
    if (game % 8 < 4) {
      // Half the rounds have been here twice already: a turn away from a draw.
      for (const key of counts.keys()) counts.set(key, 2);
    }
    position.repetitionCounts = [...counts];
    const memo = new Map();
    const budget = { left: 4_000 };
    let byHistory = 0;
    const exact = exactValues(position, (board, currentPlayer) => {
      const key = positionKey(board, currentPlayer, connect, true);
      const seen = (counts.get(key) ?? 0) + 1;
      if (seen >= 3) { byHistory += 1; return { value: 0 }; }
      const line = new Map(counts).set(key, seen);
      const value = literalValue(board, currentPlayer, connect, line, memo, budget);
      return { value: value === null || value === 0 ? value : -value };
    });
    if (exact.some(({ value }) => value === null)) return 0;       // too long to follow
    followed += 1;
    decidedByHistory += byHistory;
    return assertCertain(position, exact, network, { simulations: 200 }, `round ${game} ${rows}x${cols}`);
  });
  assert.ok(certain > 100 && decidedByHistory > 15,
    `${certain} certain results in ${followed} rounds, ${decidedByHistory} by history alone`);
});

test('a won position is played out the quickest way, and a lost one the slowest', () => {
  const column = (index) => ({ type: ACTION_DROP, column: index });
  const actions = [0, 1, 2, 3].map(column);
  const decided = (terminalValues, terminalPlies, policy) => ({ actions, terminalValues, terminalPlies, policy, actionValues: terminalValues });
  assert.equal(bestAction(decided([1, 1, null, -1], [5, 3, 0, 2], [0.7, 0.1, 0.1, 0.1])), actions[1], 'the quicker win');
  assert.equal(bestAction(decided([1, 1, 0, -1], [3, 3, 1, 2], [0.2, 0.5, 0.2, 0.1])), actions[1], 'policy between equal wins');
  assert.equal(bestAction(decided([-1, -1, -1, -1], [2, 6, 4, 2], [0.7, 0.1, 0.1, 0.1])), actions[1], 'the longer defence');
  // How soon a loss comes says nothing while another move is left, nor does a draw's length.
  assert.equal(bestAction(decided([-1, 0, 0, null], [9, 3, 1, 0], [0.7, 0.1, 0.15, 0.05])), actions[2]);
});

test('what the rules decide costs no network call, and a decided position none at all', async () => {
  const asked = [];
  const network = async (board) => {
    asked.push(board);
    return { policy: new Float32Array(13), value: new Float32Array(3), q: new Float32Array(39) };
  };
  // Yellow, to move, wins in column 1: found, and nothing else looked at after.
  let board = createBoard(6, 7);
  let player = RED;
  for (const column of [0, 1, 0, 1, 2, 1, 2]) {
    board = applyAction(board, { type: ACTION_DROP, column }, player).board;
    player = otherPlayer(player);
  }
  const result = await searchPosition({ board, currentPlayer: player, connect: 4, chaosMode: false }, network, { simulations: 512 });
  assert.equal(result.completedSimulations, 512);
  assert.equal(result.evaluations, asked.length);
  assert.ok(asked.length <= 3, `${asked.length} positions sent to the network`);
  assert.deepEqual(result.actionOutcomes[1], [1, 0, 0]);
});

test('the memory answers a position the last search evaluated, and changes nothing', async () => {
  const seen = new Map();
  const random = generator(5);
  const output = () => ({ policy: Float32Array.from({ length: 13 }, () => random() * 2), value: Float32Array.from({ length: 3 }, random),
    q: Float32Array.from({ length: 39 }, random) });
  let calls = 0;
  const network = async (board, mover, _actions, connect, chaosMode, repeated) => {
    calls += 1;
    const key = `${positionKey(board, mover, connect, chaosMode)}|${repeated}`;
    if (!seen.has(key)) seen.set(key, output());
    return seen.get(key);
  };
  const same = (value) => JSON.stringify(value);
  const decision = ({ evaluations: _evaluations, ...rest }) => rest;
  const memory = new Map();
  const position = { board: createBoard(6, 7), currentPlayer: RED, connect: 4, chaosMode: true };
  const first = await searchPosition(position, network, { simulations: 40, memory });
  assert.equal(first.evaluations, calls);
  assert.equal(memory.size, calls, 'every output it asked for, once');
  // The same position again: nothing is asked, and nothing comes out differently.
  calls = 0;
  const again = await searchPosition(position, network, { simulations: 40, memory });
  assert.equal(calls, 0);
  assert.equal(again.evaluations, 0);
  assert.equal(same(decision(again)), same(decision(first)));

  // Two plies on, as in a game: what is left of the last search is reused.
  let { board } = applyAction(position.board, bestAction(first), RED);
  board = applyAction(board, { type: ACTION_FLIP }, 2).board;
  const next = { ...position, board };
  calls = 0;
  const cold = await searchPosition(next, network, { simulations: 40 });
  const coldCalls = calls;
  calls = 0;
  const warm = await searchPosition(next, network, { simulations: 40, memory });
  assert.equal(same(decision(warm)), same(decision(cold)), 'the memory changes no decision');
  assert.ok(calls < coldCalls, `${calls} calls with the memory, ${coldCalls} without`);
  assert.equal(warm.evaluations, calls);
  // It holds this search's outputs and drops the rest, so it cannot grow.
  assert.equal(memory.size, coldCalls);
});

test('a position seen before in the round is not answered with what it was worth as a new one', async () => {
  const repeatedCounts = [];
  const network = async (_board, _mover, _actions, _connect, _chaosMode, repeated) => {
    repeatedCounts.push(repeated);
    return { policy: new Float32Array(13), value: new Float32Array(3), q: new Float32Array(39) };
  };
  const memory = new Map();
  const board = createBoard(4, 4);
  const position = { board, currentPlayer: RED, connect: 4, chaosMode: true };
  await searchPosition(position, network, { simulations: 1, memory });
  const count = repeatedCounts.length;
  await searchPosition({ ...position, repetitionCounts: [[positionKey(board, RED, 4, true), 2]] }, network, { simulations: 1, memory });
  assert.equal(repeatedCounts[count], 1, 'the network is asked again, and told it has been seen');
});
