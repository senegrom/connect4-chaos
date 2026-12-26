// The page's exact solver (search/exact.blood through src/classic-solver.js) behind the interface of the replay's own.
import { solveClassicPosition } from '../src/classic-solver.js';
import { runSearch } from '../src/search-kernel.js';

/** The page's cells of a position of the walk: rows from the top, 1 for the player to move, 2 for the other. */
export function boardOf(geometry, position) {
  const { rows, columns, stride, columnWithSentinel } = geometry;
  const board = Array.from({ length: rows }, () => new Array(columns).fill(0));
  for (let column = 0; column < columns; column += 1) {
    const shift = BigInt(column * stride);
    const mine = Number((position.current >> shift) & columnWithSentinel);
    const all = Number((position.mask >> shift) & columnWithSentinel);
    for (let up = 0; (all >> up) & 1; up += 1) board[rows - 1 - up][column] = (mine >> up) & 1 ? 1 : 2;
  }
  return board;
}

/** Table bits for one call, if the caller names none: large where a policy has few and long searches. */
export function bitsFor(geometry) {
  const { cellCount } = geometry;
  return cellCount <= 16 ? 14 : cellCount <= 25 ? 18 : cellCount <= 36 ? 21 : 22;
}

export function createPageSolver(geometry, { maximumNodes = Infinity, tableBits = 22, way = process.env.PAGE_WAY ?? 'page' } = {}) {
  const bits = process.env.PAGE_BITS ? Number(process.env.PAGE_BITS) : tableBits;
  const counts = { nodes: 0, hits: 0, stores: 0, collisions: 0, tableBits: bits, calls: 0 };
  const { connect } = geometry;
  if (way === 'kernel') {
    return {
      counts,
      solve(position) {
        const answer = runSearch('solve_classic', { board: boardOf(geometry, position), connect, currentPlayer: 1 }, 1, [bits, 0, -1, -1]);
        if (answer[0] !== 1) throw new Error('no answer');
        counts.nodes += answer[3]; counts.hits += answer[4]; counts.calls += 1;
        return answer[2] + 0;
      },
    };
  }
  return {
    counts,
    solve(position) {
      const result = solveClassicPosition({ board: boardOf(geometry, position), connect, currentPlayer: 1, chaosMode: false },
        { tableBits: bits, maximumNodes });
      counts.nodes += result.nodes; counts.hits += result.tableHits ?? 0; counts.calls += 1;
      return result.value + 0;
    },
  };
}
