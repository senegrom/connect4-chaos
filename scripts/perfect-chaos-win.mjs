#!/usr/bin/env node
import { isEntryPoint } from './entry-point.mjs';

// Checks a proof that the player who starts wins a Chaos board.
//
// The proof is a strategy: one move for every position in which the first
// player has to choose. Where some move wins at once it takes that one, and the
// proof says nothing. This walks every line in which the first player keeps to
// the strategy and the opponent does anything the rules allow, by the game's
// own rules (src/engine.js), and requires that
//
//   * no reply of the opponent wins, and none ends the round in a draw;
//   * no line goes on for ever: a drop adds a piece, and a strategy that turns
//     or flips the board must not be able to come back to a position with the
//     same pieces, which would let the opponent repeat its way to a draw.
//
// Every line then ends, and only in a win of the first player. The solver that
// found the strategy is not trusted for anything.
//
// The file is JSON: the board, and one string of digits per number of pieces.
// A digit is a drop's column (0 to 6), or 7 for a flip, 8 and 9 for a turn
// clockwise and counter-clockwise. The digits stand in the order in which the
// walk meets the positions: by pieces, and among those in ascending order of
// their number (see numberOf). A position and its mirror image are one.

import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  ACTION_DROP, ACTION_FLIP, ACTION_ROTATE_CCW, ACTION_ROTATE_CW, EMPTY, RED, YELLOW,
  applyAction, createBoard, legalActions, resolveActionOutcome,
} from '../src/engine.js';

const ROOT = resolve(fileURLToPath(new URL('..', import.meta.url)));
const DEFAULT_PROOF = resolve(ROOT, 'data/perfect-chaos-wins/5x7-c4.json');
const FORMAT = 'connect4-chaos-win-v1';
const TRANSFORMS = [ACTION_FLIP, ACTION_ROTATE_CW, ACTION_ROTATE_CCW];

// In every position here the first player is Red and the opponent Yellow.
const actionOf = (digit) => (digit < 7 ? { type: ACTION_DROP, column: digit } : { type: TRANSFORMS[digit - 7] });

/** A position as one number: for each column its Red pieces as bits from the
 * bottom, with a one above its top piece; the smaller of the board and its
 * mirror image; and 2^48 more when the board lies on its side. */
export function numberOf(board, startRows) {
  const rows = board.length;
  const columns = board[0].length;
  const step = 2 ** (rows + 1);
  let upright = 0;
  let mirrored = 0;
  for (let column = 0; column < columns; column += 1) {
    const packed = (at) => {
      let bits = 1;
      for (let row = 0; row < rows; row += 1) {
        const cell = board[row][at];
        if (cell !== EMPTY) bits = bits * 2 + (cell === RED ? 1 : 0);
      }
      return bits;
    };
    upright = upright * step + packed(columns - 1 - column);
    mirrored = mirrored * step + packed(column);
  }
  return Math.min(upright, mirrored) + (rows === startRows ? 0 : 2 ** 48);
}

/** The position a number stands for, on a board that started as rows x columns. */
export function boardOf(number, rows, columns) {
  const turned = number >= 2 ** 48;
  const [high, wide] = turned ? [columns, rows] : [rows, columns];
  const board = createBoard(high, wide);
  let rest = turned ? number - 2 ** 48 : number;
  const step = 2 ** (high + 1);
  for (let column = 0; column < wide; column += 1) {
    const packed = rest % step;
    rest = (rest - packed) / step;
    const height = 31 - Math.clz32(packed);
    for (let up = 0; up < height; up += 1) board[high - 1 - up][column] = (packed >> up) & 1 ? RED : YELLOW;
  }
  return board;
}

/**
 * Walks the strategy that `choose` gives and returns what it covers, with the
 * moves as a proof file stores them. `choose` is asked for a digit at each
 * position in which no move wins at once.
 */
export function walkWinningStrategy({ rows, columns, connect }, choose) {
  const play = (board, action, player) => {
    const applied = applyAction(board, action, player);
    if (!applied) throw new Error(`${action.type} ${action.column ?? ''} is not legal here`);
    const { status, winner } = resolveActionOutcome(applied.board, connect, player, action.type,
      action.type === ACTION_DROP ? { row: applied.row, column: applied.column } : null);
    return { board: applied.board, status, winner };
  };
  const winsAtOnce = (board) => legalActions(board, true).some((action) => {
    const after = play(board, action, RED);
    return after.status === 'won' && after.winner === RED;
  });

  const totals = { positions: 0, wonAtOnce: 0, choices: 0, replies: 0 };
  const moves = [];
  // The first player's positions and those it hands over, by pieces on the
  // board. A drop leads to the next number of pieces, a transform stays.
  let mine = new Set([numberOf(createBoard(rows, columns), rows)]);
  let handedOver = new Set();
  for (let pieces = 0; mine.size > 0 || handedOver.size > 0; pieces += 1) {
    const where = (number) => `with ${pieces} pieces, position ${number}`;
    const later = new Set();
    const nextHandedOver = new Set();
    const settled = new Set();
    // Positions where the strategy turns or flips the board, each with the
    // positions of the same pieces the opponent can lead it to.
    const turns = new Map();
    let digits = '';
    // The opponent's replies to a position the strategy hands over.
    const answer = (number, sameLayer) => {
      const reached = [];
      const board = boardOf(number, rows, columns);
      for (const action of legalActions(board, true)) {
        totals.replies += 1;
        const after = play(board, action, YELLOW);
        if (after.status === 'won' && after.winner === RED) continue;
        if (after.status !== 'playing') throw new Error(`The opponent need not lose ${where(number)}: ${action.type} ends the round.`);
        const next = numberOf(after.board, rows);
        if (action.type === ACTION_DROP) later.add(next);
        else { sameLayer.add(next); reached.push(next); }
      }
      return reached;
    };
    for (const number of handedOver) answer(number, mine);
    while (mine.size > 0) {
      const round = [...mine].filter((number) => !settled.has(number)).sort((first, second) => first - second);
      mine = new Set();
      for (const number of round) {
        settled.add(number);
        const board = boardOf(number, rows, columns);
        if (winsAtOnce(board)) { totals.wonAtOnce += 1; continue; }
        const digit = choose(number, pieces, digits.length);
        if (!Number.isInteger(digit) || digit < 0 || digit > 9) throw new Error(`The proof has no move ${where(number)}.`);
        digits += digit;
        const action = actionOf(digit);
        const after = play(board, action, RED);
        if (after.status !== 'playing') throw new Error(`The proof's move does not win ${where(number)}.`);
        const next = numberOf(after.board, rows);
        if (action.type === ACTION_DROP) nextHandedOver.add(next);
        else turns.set(number, answer(next, mine));
      }
    }
    // No way back: strike out positions whose every way on is struck out.
    for (let open = turns.size; open > 0; open = turns.size) {
      for (const [number, reached] of turns) if (!reached.some((next) => turns.has(next))) turns.delete(number);
      if (turns.size === open) throw new Error(`The strategy can go round in circles ${where([...turns.keys()][0])}.`);
    }
    totals.positions += settled.size;
    totals.choices += digits.length;
    moves.push(digits);
    mine = later;
    handedOver = nextHandedOver;
  }
  return { ...totals, moves };
}

/** Checks a proof file's contents; throws unless it proves the win. */
export function verifyWinningStrategy(proof) {
  const { format, rows, columns, connect, moves } = proof ?? {};
  if (format !== FORMAT || ![rows, columns, connect].every((value) => Number.isInteger(value) && value >= 1)
      // Drops have seven digits, and a position 48 bits (numberOf).
      || Math.max(rows, columns) > 7 || Math.max((rows + 1) * columns, (columns + 1) * rows) > 48
      || connect > Math.max(rows, columns)
      || !Array.isArray(moves) || !moves.every((layer) => typeof layer === 'string' && /^[0-9]*$/.test(layer))) {
    throw new Error('Not a proof of a Chaos win.');
  }
  const { moves: used, ...totals } = walkWinningStrategy({ rows, columns, connect },
    (number, pieces, at) => Number.parseInt(moves[pieces]?.[at], 10));
  if (JSON.stringify(used) !== JSON.stringify(moves)) throw new Error('The proof has moves for positions no line reaches.');
  return { rows, columns, connect, ...totals };
}

if (isEntryPoint(import.meta.url)) {
  if (process.argv.length > 3) throw new Error('Usage: node scripts/perfect-chaos-win.mjs [proof.json]');
  const file = process.argv[2] === undefined ? DEFAULT_PROOF : resolve(process.argv[2]);
  const result = verifyWinningStrategy(JSON.parse(await readFile(file, 'utf8')));
  process.stdout.write(`${JSON.stringify({ file, firstPlayerWins: true, ...result }, null, 2)}\n`);
}
