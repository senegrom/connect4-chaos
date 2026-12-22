import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { crc32 } from 'node:zlib';

import { buildNative, findCompiler, runProcess } from '../scripts/native-build.mjs';

const SOURCE = fileURLToPath(new URL('../native/perfect-chaos-complete.cpp', import.meta.url));
// Checkpoints open with a 32-byte header carrying the CRC-32 of everything
// after it at offset 24.
const HEADER_BYTES = 32;
const CRC_OFFSET = 24;
// 4x4 Chaos Connect Three, as recorded in the committed catalog.
const EXPECTED = { states: 31523, wins: 24888, draws: 864, losses: 5771, maximumRank: 13, rootValue: 1 };

async function solver(context) {
  if (!findCompiler()) {
    context.skip('no C++ compiler available');
    return null;
  }
  const { binary } = await buildNative(SOURCE);
  const directory = await mkdtemp(join(tmpdir(), 'connect4-chaos-complete-checkpoint-'));
  context.after(() => rm(directory, { recursive: true, force: true }));
  const checkpoint = join(directory, 'solve');
  const solve = () => runProcess(binary, ['--rows', '4', '--columns', '4', '--connect', '3',
    '--threads', '2', '--checkpoint', checkpoint, '--keep-checkpoint']);
  return { binary, checkpoint, solve };
}

function assertSolution(result) {
  assert.equal(result.code, 0, result.stderr);
  const solution = JSON.parse(result.stdout.split('\n').find((line) => line.startsWith('{')));
  for (const [field, value] of Object.entries(EXPECTED)) assert.equal(solution[field], value, field);
}

// std::stoi read "2x" as 2 and std::stoull read "1e9" as 1 and "-1" as
// 2^64 - 1: a typo solved another board and exited 0, `--max-states 1e9`
// stopped discovery after one state and blamed the board's size, and
// `--max-states -1` lifted the limit.
test('a number that is not all digits is refused, not cut short', async (context) => {
  const built = await solver(context);
  if (!built) return;
  const board = { '--rows': '2', '--columns': '3', '--connect': '2', '--threads': '1', '--max-states': '100000' };
  for (const [option, value, kind] of [['--rows', '2x', 'an integer'], ['--columns', '3.9', 'an integer'],
    ['--connect', '2junk', 'an integer'], ['--threads', '1e9', 'an integer'],
    ['--max-states', '1e9', 'a whole number'], ['--max-states', '-1', 'a whole number']]) {
    const result = await runProcess(built.binary, Object.entries({ ...board, [option]: value }).flat());
    assert.equal(result.code, 1, `${option} ${value}`);
    assert.ok(result.stderr.includes(`${option} takes ${kind}, not '${value}'`), result.stderr);
  }
});

// 44 million slots in some eleven thousand pages, where 4x4 has 226: large
// enough for the index to grow in several steps, and to leave pages unused.
test('the solver writes the committed certificates for a board on either side', async (context) => {
  const built = await solver(context);
  if (!built) return;
  for (const [rows, columns] of [[4, 5], [5, 4]]) {
    const prefix = `${built.checkpoint}-${rows}x${columns}-c3`;
    const result = await runProcess(built.binary, ['--rows', String(rows), '--columns', String(columns),
      '--connect', '3', '--threads', '2', '--verbose', '--emit-policy', prefix]);
    assert.equal(result.code, 0, result.stderr);
    for (const role of [1, 2]) {
      const committed = new URL(`../data/perfect-chaos-complete/${rows}x${columns}-c3-role${role}.bin`, import.meta.url);
      assert.ok((await readFile(`${prefix}-role${role}.bin`)).equals(await readFile(committed)), `${rows}x${columns} role ${role}`);
    }
    const [, states, megabytes] = /discovery complete states=(\d+) bitsetMB=(\d+)/.exec(result.stderr);
    assert.equal(states, '585418');
    // Every page would be 6 MB. Memory for the used ones alone is what lets
    // 5x6 connect 3 fit: 0.4 GB for an index of 12.
    assert.ok(Number(megabytes) <= 3, `${megabytes} MB`);
  }
});

test('a round checkpoint whose tail reads back as zeros is recomputed, not resumed', async (context) => {
  const built = await solver(context);
  if (!built) return;
  assertSolution(await built.solve());

  // Zeros are LOSS values with rank zero: resumed as is, the counts drift.
  const round = `${built.checkpoint}.round`;
  const bytes = await readFile(round);
  bytes.fill(0, HEADER_BYTES + Math.floor((bytes.length - HEADER_BYTES) / 2));
  await writeFile(round, bytes);

  const resumed = await built.solve();
  assert.match(resumed.stderr, /bitset checkpoint loaded/);
  assert.match(resumed.stderr, /round checkpoint .* rejected: checksum mismatch/);
  assertSolution(resumed);
});

test('a discovery checkpoint that lost reachable states stops the solve with an error', async (context) => {
  const built = await solver(context);
  if (!built) return;
  assertSolution(await built.solve());

  // Drop the upper half of the reachable states and re-sign the bitset, so
  // only the successor check can notice; without a round checkpoint, every
  // state is ranked again on two threads.
  const bitset = `${built.checkpoint}.bitset`;
  const bytes = await readFile(bitset);
  // The number of pages, then each page's number and its 64 words.
  const pages = Number(bytes.readBigUInt64LE(HEADER_BYTES));
  const pageBytes = 8 + 64 * 8;
  assert.equal(bytes.length, HEADER_BYTES + 8 + pages * pageBytes);
  for (let page = Math.floor(pages / 2); page < pages; page += 1) {
    const start = HEADER_BYTES + 8 + page * pageBytes;
    bytes.fill(0, start + 8, start + pageBytes);
  }
  bytes.writeUInt32LE(crc32(bytes.subarray(HEADER_BYTES)), CRC_OFFSET);
  await writeFile(bitset, bytes);
  await rm(`${built.checkpoint}.round`);

  // The throw happens on a worker thread; it must end the run as an ordinary
  // error, not through std::terminate.
  const failed = await built.solve();
  assert.equal(failed.code, 1, failed.stderr);
  assert.equal(failed.signal, null);
  assert.match(failed.stderr, /a successor is missing from the reachable set/);
});
