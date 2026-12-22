import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

import {
  supportsPerfectChaosConfig, supportsPerfectChaosStart, supportsPerfectClassicConfig, supportsPerfectConfig,
} from '../src/engine.js';

const catalog = async (name) => {
  const { policies } = JSON.parse(await readFile(new URL(`../data/${name}/manifest.json`, import.meta.url), 'utf8'));
  const roles = new Map();
  for (const { rows, columns, connect, role } of policies) {
    const board = `${rows}x${columns}:c${connect}`;
    roles.set(board, (roles.get(board) ?? new Set()).add(role));
  }
  return new Set([...roles].filter(([, both]) => both.has(1) && both.has(2)).map(([board]) => board));
};

// src/engine.js lists the boards the page offers Perfect on, and the data is in
// two catalogs. The release gates replay what a catalog lists: a board
// dropped from one, or an entry of the engine's turned on its side, would pass
// them, and Perfect would vanish from a board or fail at its first move.
test('Perfect is offered on exactly the boards whose data is committed for both roles', async () => {
  const classic = await catalog('perfect-classic');
  const chaos = await catalog('perfect-chaos-complete');
  assert.ok(classic.size > 0 && chaos.size > 0);
  // The standard board is played from its own strategy, assets/perfect-strategy.bin.
  assert.ok(!classic.has('6x7:c4'));
  classic.add('6x7:c4');
  for (let rows = 4; rows <= 10; rows += 1) {
    for (let cols = 4; cols <= 10; cols += 1) {
      for (let connect = 3; connect <= 5; connect += 1) {
        const board = `${rows}x${cols}:c${connect}`;
        const turned = `${cols}x${rows}:c${connect}`;
        assert.equal(supportsPerfectClassicConfig(rows, cols, connect, false), classic.has(board), `classic ${board}`);
        assert.equal(supportsPerfectConfig(rows, cols, connect, false), classic.has(board), `classic ${board}`);
        // A rotation turns the board on its side during a round, but a round
        // starts as its certificate does.
        assert.equal(supportsPerfectChaosStart(rows, cols, connect, true), chaos.has(board), `Chaos ${board}`);
        assert.equal(supportsPerfectConfig(rows, cols, connect, true), chaos.has(board), `Chaos ${board}`);
        assert.equal(supportsPerfectChaosConfig(rows, cols, connect, true), chaos.has(board) || chaos.has(turned),
          `Chaos ${board} during a round`);
        // Neither kind of board leaks into the other.
        assert.equal(supportsPerfectClassicConfig(rows, cols, connect, true), false, board);
        assert.equal(supportsPerfectChaosConfig(rows, cols, connect, false), false, board);
        assert.equal(supportsPerfectChaosStart(rows, cols, connect, false), false, board);
      }
    }
  }
});
