// The answers tests/search-numbers.test.js holds the AI to. Run as a program
// it asks the present AI for each of them again and stores what it says: do
// that only after a change that is meant to alter how the AI plays.
import { readFileSync, writeFileSync } from 'node:fs';

import { choosePreparedAction } from '../src/ai-worker.js';
import { solveClassicPosition } from '../src/classic-solver.js';
import { isEntryPoint } from './entry-point.mjs';

const FILE = new URL('../tests/fixtures/search-numbers.jsonl', import.meta.url);

/** One case a line: a position, how it is asked for, and the answer. */
export function readCases() {
  return readFileSync(FILE, 'utf8').trim().split('\n').map((line) => JSON.parse(line));
}

/** The answer to a case, of the AI or, with `exact`, of the exact classic
 * solver, without the time it took. */
export function answer({ exact, board, player, connect, chaos, repetitions, options }) {
  const position = {
    board: board.split('/').map((row) => Array.from(row, Number)),
    currentPlayer: player,
    connect,
    chaosMode: chaos,
    repetitionCounts: repetitions,
  };
  const solve = exact ? solveClassicPosition : choosePreparedAction;
  const { elapsedMs, ...result } = solve(position, { aiPlayer: player, ...options });
  return JSON.parse(JSON.stringify(result));
}

if (isEntryPoint(import.meta.url)) {
  const lines = readCases().map((entry) => JSON.stringify({ ...entry, answer: answer(entry) }));
  writeFileSync(FILE, `${lines.join('\n')}\n`);
  console.log(`Stored ${lines.length} answers.`);
}
