// Clocks around the page's own search and network. They change neither: the search is called as src/neural-app.js calls it.
// Runs under Node and, for the search alone, in a browser.
import {
  ACTION_DROP, RED, YELLOW, applyAction, createBoard, immediateWinningActions, otherPlayer, positionKey,
  resolveActionOutcome,
} from '../src/engine.js';
import { bestAction, searchPosition } from '../src/neural-search.js';

export const now = () => performance.now();

/** What one move spent, in milliseconds. */
export const clock = {};
export function reset() {
  Object.assign(clock, { evaluate: 0, calls: 0, positions: 0, run: 0, runs: 0, timer: 0, timers: 0, asked: [] });
}
reset();

const realSetTimeout = globalThis.setTimeout;
/** Counts the time the search waits in its own setTimeout(0), once a round. */
export function watchTimers() {
  globalThis.setTimeout = (callback, delay, ...rest) => {
    if (delay !== 0) return realSetTimeout(callback, delay, ...rest);
    const from = now();
    return realSetTimeout(() => {
      clock.timer += now() - from;
      clock.timers += 1;
      callback(...rest);
    }, 0);
  };
}

export const keyOf = (board, mover, connect, chaosMode, repeated) => (
  `${positionKey(board, mover, connect, chaosMode)}|${repeated}`);

/** One move, as the page makes it. `answer(items, keys)` gives one output per position, at once or later. */
export async function timedMove(position, memory, { simulations, batch, answer }) {
  reset();
  const ask = async (items) => {
    const from = now();
    const keys = items.map((item) => keyOf(item.board, item.mover, position.connect, position.chaosMode, item.repeated));
    clock.asked.push(keys);
    clock.calls += 1;
    clock.positions += items.length;
    const outputs = await answer(items, keys);
    clock.evaluate += now() - from;
    return outputs;
  };
  const started = now();
  const result = await searchPosition(position,
    async (board, mover, _actions, _connect, _chaosMode, repeated) => (await ask([{ board, mover, repeated }]))[0], {
      simulations,
      memory,
      batchSize: () => batch,
      evaluateMany: batch > 1 ? ask : null,
      shouldStop: () => false,
      onProgress: () => {},
    });
  const action = bestAction(result);
  const total = now() - started;
  return { action, result, total, ...clock, search: total - clock.evaluate - clock.timer };
}

export const RULES = [
  { name: 'chaos 6x7', rows: 6, cols: 7, connect: 4, chaosMode: true },
  { name: 'classic 6x7', rows: 6, cols: 7, connect: 4, chaosMode: false },
  { name: 'chaos 10x10', rows: 10, cols: 10, connect: 4, chaosMode: true },
  { name: 'classic 10x10', rows: 10, cols: 10, connect: 4, chaosMode: false },
];

export function mulberry(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Plays rounds under one set of rules until the network has searched `moves` times. The network is Yellow, as on the page;
 * `reply(position, ply)` moves for Red. `searched(position, memoryBefore, memory)` makes the network's move and returns it.
 */
export async function playRounds(rules, moves, reply, searched) {
  let done = 0;
  for (let round = 0; done < moves; round += 1) {
    const { rows, cols, connect, chaosMode } = rules;
    let board = createBoard(rows, cols);
    let mover = round % 2 === 0 ? RED : YELLOW;
    const seen = new Map([[positionKey(board, mover, connect, chaosMode), 1]]);
    const memory = new Map();
    for (let ply = 0; done < moves; ply += 1) {
      const position = { board, currentPlayer: mover, connect, chaosMode, repetitionCounts: [...seen] };
      let action;
      if (mover === YELLOW) {
        // A win in hand is played without a search (src/neural-app.js).
        action = immediateWinningActions(board, mover, connect, chaosMode)[0];
        if (!action) {
          action = await searched(position, new Map(memory), memory, { round, ply });
          done += 1;
        }
      } else action = await reply(position, ply, round);
      const applied = applyAction(board, action, mover);
      const drop = action.type === ACTION_DROP ? { row: applied.row, column: applied.column } : null;
      const outcome = resolveActionOutcome(applied.board, connect, mover, action.type, drop);
      board = applied.board;
      if (outcome.status !== 'playing') break;
      mover = otherPlayer(mover);
      const key = positionKey(board, mover, connect, chaosMode);
      seen.set(key, (seen.get(key) ?? 0) + 1);
      if (seen.get(key) >= 3) break;
    }
  }
}

export const sum = (list) => list.reduce((total, value) => total + value, 0);
export const mean = (list) => sum(list) / (list.length || 1);
export const median = (list) => [...list].sort((a, b) => a - b)[Math.floor(list.length / 2)];
export const ms = (value) => (value >= 100 ? value.toFixed(0) : value >= 10 ? value.toFixed(1) : value.toFixed(2));
