import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';

import { sourceDigest } from '../scripts/build-search.mjs';
import { runSearch } from '../src/search-kernel.js';
import { SEARCH_SOURCE, SEARCH_WASM } from '../src/search-wasm.js';

// CI compiles search/ and compares every byte. This says the same at once and
// without the compiler: a change of the source was not built.
test('the search module was built from the present source', () => {
  assert.equal(SEARCH_SOURCE, sourceDigest(), 'run npm run search:build');
});

test('the search module asks the page for nothing but the progress call', () => {
  const module = new WebAssembly.Module(Buffer.from(SEARCH_WASM, 'base64'));
  assert.deepEqual(WebAssembly.Module.imports(module), [{ module: 'env', name: 'progress', kind: 'function' }]);
});

/** The modules that load with this one, through static imports. */
function loadedWith(name, seen = new Set()) {
  if (seen.has(name)) return seen;
  seen.add(name);
  const source = readFileSync(new URL(`../src/${name}`, import.meta.url), 'utf8');
  for (const [, next] of source.matchAll(/^(?:import|export)\b[^'"();]*?(?:\bfrom )?'\.\/([\w-]+\.js)'/gm)) loadedWith(next, seen);
  return seen;
}

test('the page starts without the search, which comes with the AI worker', () => {
  const page = loadedWith('app.js');
  assert.ok(page.size >= 20, [...page].join(', '));
  for (const name of ['ai.js', 'search-kernel.js', 'search-wasm.js']) assert.ok(!page.has(name), name);
  assert.ok(loadedWith('ai-worker.js').has('search-wasm.js'));
});

test('after a search that failed the next one starts afresh', () => {
  const position = { board: Array.from({ length: 6 }, () => Array(7).fill(0)), connect: 4, currentPlayer: 1 };
  const search = (onProgress) => runSearch('search_chaos', position, 1, [3, 1, 2, 1, 3], { onProgress });
  const first = search();
  assert.equal(first[2], 3, 'three drops deep');
  assert.throws(() => search(() => { throw new Error('half-way'); }), /half-way/);
  assert.throws(() => runSearch('no such search', position, 1, []), TypeError);
  assert.deepEqual(search(), first);
});

test('a search that cannot go on says so in words, and the next one works', () => {
  const position = { board: Array.from({ length: 4 }, () => Array(4).fill(0)), connect: 9, currentPlayer: 1 };
  assert.throws(() => runSearch('search_chaos', position, 1, [1]), /^Error: The search broke off, most likely because this device ran out/);
  assert.equal(runSearch('search_chaos', { ...position, connect: 4 }, 1, [1, 0, 0, 1, 1])[2], 1);
});

test('a progress callback may ask for a move of its own', () => {
  const position = { board: Array.from({ length: 6 }, () => Array(7).fill(0)), connect: 4, currentPlayer: 1 };
  const search = (onProgress) => runSearch('search_chaos', position, 1, [3, 1, 2, 1, 3], { onProgress });
  const depths = [];
  const answer = search(([, , depth]) => {
    depths.push(depth);
    search();
  });
  assert.deepEqual(depths, [1, 2, 3]);
  assert.deepEqual(answer, search());
});

test('the search refuses boards it has no room for', () => {
  const position = { board: Array.from({ length: 11 }, () => Array(4).fill(0)), connect: 4, currentPlayer: 1 };
  assert.throws(() => runSearch('search_chaos', position, 1, []), RangeError);
});
