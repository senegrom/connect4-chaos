// How many Chaos positions a second the page's module looks at when it builds a graph, next to the states a second of the
// JavaScript replays of Chaos certificates. Boards as in the catalog.
import { solveChaosProofPosition } from '../src/chaos-proof.js';
import { createBoard } from '../src/engine.js';
for (const [rows, cols, connect, dropDepth] of [[4, 6, 4, 6], [5, 5, 4, 6], [4, 6, 4, 7], [5, 5, 4, 7], [5, 7, 4, 6]]) {
  const position = { board: createBoard(rows, cols), currentPlayer: 1, connect, chaosMode: true };
  const start = performance.now();
  let said;
  try { const { nodes } = solveChaosProofPosition(position, { dropDepth, maximumStates: 2_000_000 }); said = nodes; } catch (error) { said = error.message; }
  const took = performance.now() - start;
  console.log(`${rows}x${cols} connect ${connect}, ${dropDepth} drops: ${said} positions in ${took.toFixed(0)} ms${typeof said === 'number' ? `, ${Math.round(said / took * 1000).toLocaleString()} a second` : ''}`);
}
