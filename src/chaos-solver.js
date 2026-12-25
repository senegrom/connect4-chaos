import { EMPTY, RED, YELLOW, boardDimensions, hasWinFrom } from './engine.js';
import { SOLVER_LIMIT, integerOption, now } from './classic-solver.js';
import { actionFromNumber, runSearch } from './search-kernel.js';

export const CHAOS_WIN = 1;
export const CHAOS_DRAW = 0;
export const CHAOS_LOSS = -1;

// The largest board, in cells, the exact solver and the bounded proof take.
export const CHAOS_CELL_LIMIT = 42;
// And the most states either of them may be allowed, some 50 MB of them.
export const CHAOS_STATE_LIMIT = 2_000_000;

/** Throws unless `position` is a gravity-valid Chaos position of at most
 * CHAOS_CELL_LIMIT cells with a legal player and connect length. `solver`
 * names the caller in the size error. */
export function validateChaosPosition(position, solver = 'The exact Chaos solver') {
  if (!position || !Array.isArray(position.board) || position.board.length === 0) {
    throw new TypeError('A non-empty Chaos board is required.');
  }
  const { rows, cols } = boardDimensions(position.board);
  if (cols === 0 || position.board.some((row) => !Array.isArray(row) || row.length !== cols)) {
    throw new TypeError('The Chaos board must be rectangular.');
  }
  if (rows < 1 || cols < 1 || rows * cols > CHAOS_CELL_LIMIT) {
    throw new RangeError(`${solver} supports rectangular boards with at most ${CHAOS_CELL_LIMIT} cells.`);
  }
  if (position.currentPlayer !== RED && position.currentPlayer !== YELLOW) {
    throw new RangeError('Current player must be Red or Yellow.');
  }
  if (!Number.isInteger(position.connect)
      || position.connect < 1
      || position.connect > Math.max(rows, cols)) {
    throw new RangeError('Connect length must fit the Chaos board.');
  }
  for (let column = 0; column < cols; column += 1) {
    let foundPiece = false;
    for (let row = 0; row < rows; row += 1) {
      const cell = position.board[row][column];
      if (cell !== EMPTY && cell !== RED && cell !== YELLOW) {
        throw new RangeError('Board cells must be empty, Red, or Yellow.');
      }
      if (cell === EMPTY && foundPiece) {
        throw new RangeError('Chaos board pieces must obey gravity.');
      }
      if (cell !== EMPTY) foundPiece = true;
    }
  }
}

/** The player with a line on the board, or EMPTY; both is an error. */
export function chaosBoardWinner(board, connect) {
  let winner = EMPTY;
  for (const player of [RED, YELLOW]) {
    let won = false;
    for (let row = 0; row < board.length && !won; row += 1) {
      for (let column = 0; column < board[row].length; column += 1) {
        if (board[row][column] === player
            && hasWinFrom(board, row, column, player, connect)) {
          won = true;
          break;
        }
      }
    }
    if (!won) continue;
    if (winner !== EMPTY) {
      throw new RangeError('A searchable Chaos position cannot contain wins for both players.');
    }
    winner = player;
  }
  return winner;
}

/**
 * Solves a Chaos endgame exactly, by the graph of every position it can still
 * reach: its value for the player to move, a best move, and in how many plies
 * a win or loss comes. It knows nothing of how often a position has occurred
 * before; repetitionHistoryIsFresh (ai.js) says when that matters.
 */
export function solveChaosPosition(position, options = {}) {
  const start = now();
  validateChaosPosition(position);
  if (chaosBoardWinner(position.board, position.connect) !== EMPTY) {
    throw new RangeError('A searchable Chaos position cannot already be won.');
  }
  const maximumStates = integerOption(options.maximumStates, CHAOS_STATE_LIMIT, 1, CHAOS_STATE_LIMIT, 'maximumStates');
  const [status, action, value, depth, states] = runSearch('solve_chaos', position, position.currentPlayer, [maximumStates]);
  if (status === SOLVER_LIMIT) {
    const error = new RangeError(`Exact Chaos graph exceeded the ${maximumStates.toLocaleString()}-state safety limit.`);
    error.code = 'CHAOS_GRAPH_LIMIT';
    error.states = states;
    throw error;
  }
  return {
    action: actionFromNumber(action),
    value,
    score: value,
    solved: true,
    solver: 'chaos-exact-graph',
    depth,
    nodes: states,
    elapsedMs: now() - start,
  };
}
