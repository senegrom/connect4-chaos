import assert from 'node:assert/strict';
import test from 'node:test';

import { answer, readCases } from '../scripts/search-numbers.mjs';

// Moves, scores, depths, positions and table hits, as they were recorded: from
// the JavaScript search that search/ replaced, and, when Brutal began to look
// further, its answers and the exact classic solver's counts again. A faster
// search passes, one that plays differently does not (search/README.md).
const cases = readCases();
const kinds = Map.groupBy(cases, ({ exact, chaos, board, connect, options }) => {
  if (exact) return 'the exact classic solver';
  const [rows, cols] = [board.split('/').length, board.indexOf('/')];
  const standard = !chaos && rows === 6 && cols === 7 && connect === 4;
  return `${options.difficulty}, ${chaos ? 'Chaos' : standard ? 'standard 6×7' : 'other classic boards'}`;
});

for (const [kind, entries] of kinds) {
  test(`the search answers as recorded: ${kind}`, () => {
    for (const entry of entries) assert.deepEqual(answer(entry), entry.answer, JSON.stringify(entry));
  });
}

test('the recorded answers cover every way the search is called', () => {
  assert.ok(cases.length >= 190, `${cases.length} cases`);
  const solvers = new Set(cases.map((entry) => entry.answer.solver ?? 'bounded'));
  for (const solver of ['bounded', 'bitboard', 'bitboard-exact', 'classic-exact', 'chaos-exact-graph', 'chaos-bounded-proof']) {
    assert.ok(solvers.has(solver), `${solver} in ${[...solvers].join(', ')}`);
  }
});
