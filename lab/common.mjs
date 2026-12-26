// What the measuring programs share: boards, rounds as the page plays them, a person to play against, numbers.
import * as E from '../src/engine.js';
import { chooseMove as personsMove } from '../person/src/ai.js';
import {
  authorizeChaosPolicy, findPerfectChaosCompletePolicy, loadPerfectChaosCompleteManifest,
} from '../src/perfect-chaos-complete.js';
export { E };

export const GROUPS = {
  classic67: { chaos: false, boards: [[6, 7, 4]], perfect: [[6, 7, 4]] },
  classicOther: {
    chaos: false,
    boards: [[7, 6, 4], [6, 6, 4], [5, 7, 4], [7, 7, 4], [5, 5, 4], [8, 8, 4], [10, 10, 5], [5, 9, 3], [6, 7, 5]],
    perfect: [[7, 6, 4], [6, 6, 4], [5, 7, 4], [7, 5, 4], [5, 5, 4], [5, 6, 4], [4, 7, 4]],
  },
  chaos67: { chaos: true, boards: [[6, 7, 4]], perfect: [] },
  chaosOther: {
    chaos: true,
    boards: [[7, 6, 4], [5, 7, 4], [6, 6, 4], [7, 7, 4], [5, 5, 4], [8, 8, 4], [10, 10, 5], [4, 10, 4], [4, 4, 3]],
    perfect: [[4, 4, 4], [4, 5, 4], [5, 4, 4], [5, 5, 3], [5, 6, 3], [6, 4, 4], [4, 7, 3]],
  },
};
export const LEVELS = ['easy', 'medium', 'hard', 'brutal', 'perfect'];

export function dice(seed) {
  let s = (Math.imul(seed, 7919) + 13) >>> 0;
  const roll = (n) => { s = (Math.imul(s, 1103515245) + 12345) >>> 0; return Math.floor((s / 4294967296) * n); };
  for (let i = 0; i < 5; i += 1) roll(2);
  return roll;
}

/** A round as app.js keeps it. The AI is Yellow, player 2. */
export class Round {
  constructor([rows, cols, connect], chaosMode, startingPlayer) {
    Object.assign(this, { board: E.createBoard(rows, cols), connect, chaosMode, startingPlayer, currentPlayer: startingPlayer, counts: new Map(), over: false, plies: 0, shape: [rows, cols] });
    this.see();
  }
  see() {
    const key = E.positionKey(this.board, this.currentPlayer, this.connect, this.chaosMode);
    const count = (this.counts.get(key) ?? 0) + 1;
    this.counts.set(key, count);
    return count;
  }
  /** What requestAiMove() posts. */
  get position() {
    return { board: E.cloneBoard(this.board), currentPlayer: this.currentPlayer, connect: this.connect, chaosMode: this.chaosMode, startingPlayer: this.startingPlayer, repetitionCounts: [...this.counts.entries()] };
  }
  play(action) {
    const result = E.applyAction(this.board, action, this.currentPlayer);
    if (!result) throw new Error(`illegal move ${JSON.stringify(action)}`);
    const outcome = E.resolveActionOutcome(result.board, this.connect, this.currentPlayer, action.type, action.type === 'drop' ? result : null);
    this.board = result.board;
    this.plies += 1;
    this.winner = outcome.winner;
    if (outcome.status !== 'playing') this.over = true;
    else {
      this.currentPlayer = E.otherPlayer(this.currentPlayer);
      if (this.see() >= 3) this.over = true;
    }
    return this.over;
  }
}

/** A person: two random drops, then Medium's move, or one time in four any move that does not lose at once. */
export function person(round, roll) {
  const { board, connect, currentPlayer: me, chaosMode } = round;
  const wins = E.immediateWinningActions(board, me, connect, chaosMode);
  if (wins.length) return wins[0];
  const actions = E.legalActions(board, chaosMode);
  if (round.plies < 4 || roll(4) === 0) {
    const safe = actions.filter((action) => {
      const result = E.applyAction(board, action, me);
      return E.resolveActionOutcome(result.board, connect, me, action.type, action.type === 'drop' ? result : null).status === 'playing'
        && !E.immediateWinningActions(result.board, 3 - me, connect, chaosMode).length;
    });
    const from = safe.length ? safe : actions, drops = from.filter((action) => action.type === 'drop');
    const list = drops.length && roll(5) ? drops : from;
    return list[roll(list.length)];
  }
  return personsMove(round.position, { difficulty: 'medium', aiPlayer: me }).action;
}

const catalog = await loadPerfectChaosCompleteManifest();
/** The options requestAiMove() and gateExactTableThenPost() send. */
export function optionsFor(round, difficulty) {
  const options = { difficulty, aiPlayer: E.YELLOW };
  if (difficulty === 'perfect' && round.chaosMode) {
    const role = round.startingPlayer === E.YELLOW ? 1 : 2, [rows, cols] = round.shape;
    options.authorizedChaosPolicy = authorizeChaosPolicy(findPerfectChaosCompletePolicy(catalog, rows, cols, round.connect, role), rows, cols, round.connect, role);
  }
  return options;
}

export const mean = (list) => (list.length ? list.reduce((a, b) => a + b, 0) / list.length : 0);
export const at = (list, share) => [...list].sort((a, b) => a - b)[Math.min(list.length - 1, Math.floor(share * list.length))] ?? 0;
export const ms = (value) => (value >= 100 ? value.toFixed(0) : value >= 10 ? value.toFixed(1) : value >= 1 ? value.toFixed(2) : value.toFixed(3));
