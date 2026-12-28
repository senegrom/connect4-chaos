import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import { ACTION_DROP, RED, YELLOW, applyAction, createBoard, resolveActionOutcome } from '../src/engine.js';
import { decodePerfectChaosCompletePolicy } from '../src/perfect-chaos-complete.js';
import { buildChaosGraph, canonicalChaosPosition, solveChaosGraph } from './reference/chaos-solver.js';

// Replaying a certificate proves what its moves force, not that each is the best
// one after an opponent's mistake: for that a second solver has to agree with
// the native one that made them. The JavaScript endgame solver was written apart
// from it, and solves every position a round on 4x4 can reach.
for (const connect of [3, 4]) test(`a second solver finds the 4x4 connect ${connect} certificates right in every value and move`, async () => {
  const graph = buildChaosGraph({ board: createBoard(4, 4), currentPlayer: RED, connect, chaosMode: true },
    { maximumStates: 700_000 });
  const { values } = solveChaosGraph(graph);
  // The graph keeps no boards: from the empty one, its edges name them all. The
  // player to move is always Red there.
  const boards = [canonicalChaosPosition(createBoard(4, 4), RED)];
  const indexOf = new Map([[boards[0].key, 0]]);
  for (let at = 0; at < graph.nodes.length; at += 1) {
    for (const { action, next } of graph.nodes[at].edges) {
      if (next < 0 || boards[next]) continue;
      boards[next] = canonicalChaosPosition(applyAction(boards[at].board, action, RED).board, YELLOW);
      indexOf.set(boards[next].key, next);
    }
  }
  assert.equal(indexOf.size, graph.nodes.length);
  const valueAfter = (board, action) => {
    const applied = applyAction(board, action, RED);
    const { status, winner } = resolveActionOutcome(applied.board, connect, RED, action.type,
      action.type === ACTION_DROP ? applied : null);
    if (status !== 'playing') return status === 'draw' ? 0 : winner === RED ? 1 : -1;
    return 0 - values[indexOf.get(canonicalChaosPosition(applied.board, YELLOW).key)];
  };
  for (const role of [1, 2]) {
    const file = new URL(`../data/perfect-chaos-complete/4x4-c${connect}-role${role}.bin`, import.meta.url);
    const policy = decodePerfectChaosCompletePolicy(await readFile(file));
    let stored = 0;
    boards.forEach(({ board, key }, at) => {
      const record = policy.lookup(board, RED, RED, role === 1 ? RED : YELLOW);
      if (!record) return;
      stored += 1;
      assert.equal(record.outcome, values[at], `role ${role}, ${key}`);
      assert.equal(valueAfter(board, record.action), values[at], `role ${role}, ${key}: ${JSON.stringify(record.action)}`);
    });
    assert.equal(stored, policy.entryCount, `role ${role}: every record names a position of the game`);
  }
});

// search/proof/ does that for all eleven boards. It takes too long for every
// run of the tests, so the documents say which certificates it found right.
test('the second opinion in the documents is on the certificates as they are', async () => {
  const { policies } = JSON.parse(await readFile(new URL('../data/perfect-chaos-complete/manifest.json', import.meta.url), 'utf8'));
  const document = await readFile(new URL('../docs/PERFECT_CHAOS.md', import.meta.url), 'utf8');
  const digest = createHash('sha256').update(policies.map(({ sha256 }) => sha256).join('\n')).digest('hex');
  const decisions = policies.reduce((sum, { entryCount }) => sum + entryCount, 0).toLocaleString('en');
  assert.ok(document.includes(`all ${decisions} decisions`) && document.includes(`\`${digest.slice(0, 16)}\``),
    `run search/proof on the boards that changed: ${decisions} decisions, ${digest.slice(0, 16)}`);
});
