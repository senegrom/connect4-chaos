import { EMPTY } from './engine.js';
import {
  CHAOS_DRAW,
  CHAOS_LOSS,
  CHAOS_STATE_LIMIT,
  chaosBoardWinner,
  validateChaosPosition,
} from './chaos-solver.js';
import { SOLVER_LIMIT, integerOption, now } from './classic-solver.js';
import { actionFromNumber, runSearch } from './search-kernel.js';

/**
 * Bounds a position's value by looking a number of drops ahead: once as if
 * every position at that horizon were lost for the player to move at the root,
 * and once as if it were won. Both `dropDepth` and `maximumStates` are
 * required: each difficulty sets its own (ai-worker.js).
 */
export function solveChaosProofPosition(position, options = {}) {
  const start = now();
  validateChaosPosition(position, 'The bounded Chaos proof');
  if (chaosBoardWinner(position.board, position.connect) !== EMPTY) {
    throw new RangeError('A searchable Chaos position cannot already be won.');
  }
  const boardCells = position.board.length * position.board[0].length;
  const dropDepth = integerOption(options.dropDepth, undefined, 1, boardCells, 'dropDepth');
  const maximumStates = integerOption(options.maximumStates, undefined, 1, CHAOS_STATE_LIMIT, 'maximumStates');
  const [status, action, lowerValue, upperValue, states, count, ...bounds] = runSearch(
    'prove_chaos', position, position.currentPlayer, [dropDepth, maximumStates],
  );
  if (status === SOLVER_LIMIT) {
    const error = new RangeError(`Bounded Chaos proof exceeded the ${maximumStates.toLocaleString()}-state safety limit.`);
    error.code = 'CHAOS_PROOF_GRAPH_LIMIT';
    throw error;
  }

  const actionBounds = Array.from({ length: count }, (_unused, index) => {
    const [move, lower, upper] = bounds.slice(3 * index, 3 * index + 3);
    return { action: actionFromNumber(move), lower, upper };
  });
  const solved = lowerValue === upperValue;
  return {
    action: actionFromNumber(action),
    value: solved ? lowerValue : CHAOS_DRAW,
    score: solved ? lowerValue : CHAOS_DRAW,
    lowerValue,
    upperValue,
    solved,
    solver: 'chaos-bounded-proof',
    depth: dropDepth,
    nodes: states,
    elapsedMs: now() - start,
    actionBounds,
    provenLosingActions: actionBounds
      .filter(({ upper }) => upper === CHAOS_LOSS)
      .map((entry) => ({ ...entry.action })),
  };
}
