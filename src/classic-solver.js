import { boardToClassicBitboard } from './classic-geometry.js';
import { ACTION_DROP, EMPTY, RED, YELLOW } from './engine.js';
import { actionNumber, runSearch } from './search-kernel.js';

export const CLASSIC_WIN = 1;
export const CLASSIC_DRAW = 0;
const CLASSIC_LOSS = -1;

const MATE_SCORE = 1_000_000;
/** How the solvers in search/ say that they gave up at their limit. */
export const SOLVER_LIMIT = 2;
const DEFAULT_MAXIMUM_NODES = 50_000_000;

// The clock, progress report and option check shared by the AI worker's
// search modules. Whatever loads one of them already loads this module, so
// sharing them from here adds no module to any page or worker.
export function now() {
  return globalThis.performance?.now?.() ?? Date.now();
}

export function reportProgress(callback, progress) {
  if (typeof callback !== 'function') return;
  try {
    callback(progress);
  } catch {
    // Progress reporting must never affect the search's result.
  }
}

export function integerOption(value, fallback, minimum, maximum, label) {
  const selected = value ?? fallback;
  if (!Number.isInteger(selected) || selected < minimum || selected > maximum) {
    throw new RangeError(`${label} must be an integer from ${minimum} through ${maximum}.`);
  }
  return selected;
}

function popcount(value) {
  let count = 0;
  while (value !== 0n) {
    value &= value - 1n;
    count += 1;
  }
  return count;
}

function hasClassicAlignment(geometry, bits) {
  for (const direction of geometry.directions) {
    const shift = BigInt(direction);
    let run = bits;
    for (let offset = 1; offset < geometry.connect && run !== 0n; offset += 1) {
      run &= bits >> (BigInt(offset) * shift);
    }
    if (run !== 0n) return true;
  }
  return false;
}

export function isExactClassicPosition(position) {
  return Boolean(
    position
      && position.chaosMode !== true
      && boardToClassicBitboard(position.board, position.currentPlayer, position.connect),
  );
}

export function pieceCounts(position) {
  const current = popcount(position.current);
  return { current, opponent: position.moves - current };
}

function validateTurnCounts(position) {
  const counts = pieceCounts(position);
  if (Math.abs(counts.current - counts.opponent) > 1) {
    throw new RangeError('Classic position piece counts cannot differ by more than one.');
  }
  const valid = position.moves % 2 === 0
    ? counts.current === counts.opponent
    : counts.opponent === counts.current + 1;
  if (!valid) throw new RangeError('The side to move does not match the classic move counts.');
}

function terminalResult(geometry, position, currentPlayer, aiPlayer, start) {
  const currentWon = hasClassicAlignment(geometry, position.current);
  const opponentWon = hasClassicAlignment(geometry, position.current ^ position.mask);
  if (currentWon && opponentWon) {
    throw new RangeError('A classic position cannot contain winning lines for both players.');
  }
  if (!currentWon && !opponentWon && position.moves < geometry.cellCount) return null;

  const winner = currentWon
    ? currentPlayer
    : opponentWon ? (currentPlayer === RED ? YELLOW : RED) : EMPTY;
  const outcome = winner === EMPTY ? CLASSIC_DRAW : winner === aiPlayer ? CLASSIC_WIN : CLASSIC_LOSS;
  return {
    action: null,
    value: outcome,
    score: outcome === CLASSIC_DRAW ? 0 : outcome * (MATE_SCORE - position.moves),
    depth: 0,
    nodes: 0,
    elapsedMs: now() - start,
    solved: true,
    solver: 'terminal',
  };
}

function defaultTableBits(cellCount) {
  if (cellCount <= 16) return 14;
  if (cellCount <= 25) return 18;
  if (cellCount <= 36) return 21;
  if (cellCount <= 42) return 22;
  return 23;
}

/**
 * The best move, and whether it wins, draws or loses. `options.ahead` is what
 * looking ahead has found: its move is tried first, so it is played unless
 * another one is better, and past the node limit unless it is known to lose.
 * Without it, passing the limit is an error.
 */
export function solveClassicPosition(position, options = {}) {
  const encoded = boardToClassicBitboard(
    position?.board,
    position?.currentPlayer,
    position?.connect,
  );
  if (!encoded || position?.chaosMode === true) {
    throw new RangeError('Exact classic solving requires a gravity-valid non-Chaos board up to 7×7.');
  }

  const aiPlayer = options.aiPlayer ?? position.currentPlayer;
  if (aiPlayer !== RED && aiPlayer !== YELLOW) {
    throw new RangeError('AI player must be Red or Yellow.');
  }
  if (aiPlayer !== position.currentPlayer) {
    throw new RangeError('Exact classic solving can only choose a move for the side to move.');
  }
  if (options.maximumDepth !== undefined) {
    throw new RangeError('Exact classic solving does not accept a bounded-depth override.');
  }

  validateTurnCounts(encoded);
  const start = now();
  const terminal = terminalResult(
    encoded.geometry,
    encoded,
    position.currentPlayer,
    aiPlayer,
    start,
  );
  if (terminal) return terminal;

  const tableBits = integerOption(
    options.tableBits,
    defaultTableBits(encoded.geometry.cellCount),
    8,
    24,
    'Exact classic transposition-table bits',
  );
  const maximumNodes = options.maximumNodes === Infinity ? Infinity : integerOption(
    options.maximumNodes,
    DEFAULT_MAXIMUM_NODES,
    1,
    Number.MAX_SAFE_INTEGER,
    'Exact classic node limit',
  );
  const { ahead } = options;
  const initial = {
    action: ahead?.action ?? null,
    value: null,
    score: 0,
    depth: encoded.geometry.cellCount - encoded.moves,
    nodes: ahead?.nodes ?? 0,
    elapsedMs: ahead?.elapsedMs ?? 0,
    solved: false,
    solver: 'classic-exact',
    rows: encoded.geometry.rows,
    columns: encoded.geometry.columns,
    connect: encoded.geometry.connect,
  };
  reportProgress(options.onIteration, initial);
  const work = (visited) => ({ nodes: initial.nodes + visited, elapsedMs: initial.elapsedMs + now() - start });

  // The limit goes as two halves of 32 bits; a negative high one is none.
  const limit = maximumNodes === Infinity ? [0, -1] : [maximumNodes | 0, Math.floor(maximumNodes / 2 ** 32)];
  const settings = [tableBits, ...limit, actionNumber(ahead?.action)];
  const [status, column, value, nodes, tableHits] = runSearch('solve_classic', position, aiPlayer, settings, {
    onProgress: ([, , , visited, hits]) => reportProgress(options.onIteration, {
      ...initial, ...work(visited), tableHits: hits,
    }),
  });
  const action = column < 0 ? null : { type: ACTION_DROP, column };
  if (status === SOLVER_LIMIT && ahead) return { ...ahead, action, ...work(nodes) };
  if (status === SOLVER_LIMIT) {
    const error = new RangeError(`Exact classic search exceeded the ${maximumNodes.toLocaleString()}-node safety limit.`);
    error.code = 'CLASSIC_EXACT_NODE_LIMIT';
    error.nodes = nodes;
    throw error;
  }
  const result = {
    ...initial,
    action,
    value,
    score: value === CLASSIC_DRAW ? 0 : value * (MATE_SCORE - encoded.moves),
    ...work(nodes),
    tableHits,
    solved: true,
  };
  reportProgress(options.onIteration, result);
  return result;
}
