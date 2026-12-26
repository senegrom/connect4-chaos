import { SOLVER_LIMIT, integerOption, now, pieceCounts, reportProgress } from './classic-solver.js';
import { ACTION_DROP, EMPTY } from './engine.js';
import { runSearch } from './search-kernel.js';

const WIDTH = 7;
const HEIGHT = 6;
const STRIDE = HEIGHT + 1;
const CELL_COUNT = WIDTH * HEIGHT;
const MATE_SCORE = 1_000_000;
const COLUMN_BITS = (1n << BigInt(HEIGHT)) - 1n;
const COLUMN_WITH_SENTINEL = (1n << BigInt(STRIDE)) - 1n;
const BOTTOM_MASKS = Array.from(
  { length: WIDTH },
  (_, column) => 1n << BigInt(column * STRIDE),
);
const COLUMN_MASKS = BOTTOM_MASKS.map((bottom) => bottom * COLUMN_BITS);
const BOTTOM_MASK = BOTTOM_MASKS.reduce((mask, bit) => mask | bit, 0n);
const BOARD_MASK = BOTTOM_MASK * COLUMN_BITS;
const COLUMN_ORDER = Object.freeze([3, 2, 4, 1, 5, 0, 6]);
// The verified strategy's handoff, PERFECT_STRATEGY_CERTIFICATE.handoffRemaining
// (a test pins the two together). The worker passes no strategy at or below
// it (usesPerfectStrategy), and a Perfect move is then solved exactly here.
export const PERFECT_STRATEGY_HANDOFF = 24;

const DIFFICULTY = Object.freeze({
  medium: { depth: 10, exactThreshold: 16, tableBits: 16 },
  hard: { depth: 14, exactThreshold: 20, tableBits: 18 },
  // Brutal looks ahead first, which finds the quickest win and the longest
  // resistance. What that leaves open it solves, from the end of the book on,
  // and gives up after so many positions.
  brutal: { depth: 16, exactThreshold: 33, exactLimit: 10_000_000, tableBits: 20 },
  perfect: { depth: 16, exactThreshold: PERFECT_STRATEGY_HANDOFF, tableBits: 20 },
});

function validTableBits(bits) {
  return integerOption(bits, undefined, 8, 22, 'Transposition-table bits');
}

function possibleMoves(mask) {
  return (mask + BOTTOM_MASK) & BOARD_MASK;
}

function moveForColumn(mask, column) {
  return (mask + BOTTOM_MASKS[column]) & COLUMN_MASKS[column];
}

function hasAlignment(bits) {
  for (const direction of [1, HEIGHT, STRIDE, HEIGHT + 2]) {
    const shift = BigInt(direction);
    const pair = bits & (bits >> shift);
    if ((pair & (pair >> (2n * shift))) !== 0n) return true;
  }
  return false;
}

function mirrorBits(bits) {
  let mirrored = 0n;
  for (let column = 0; column < WIDTH; column += 1) {
    const columnBits = (bits >> BigInt(column * STRIDE)) & COLUMN_WITH_SENTINEL;
    mirrored |= columnBits << BigInt((WIDTH - 1 - column) * STRIDE);
  }
  return mirrored;
}

function canonicalPosition(position) {
  const normal = position.current + position.mask;
  const mirrored = mirrorBits(position.current) + mirrorBits(position.mask);
  return normal <= mirrored
    ? { key: normal, mirrored: false }
    : { key: mirrored, mirrored: true };
}

function mirrorMoveMask(mask) {
  let mirrored = 0;
  for (let column = 0; column < WIDTH; column += 1) {
    if ((mask & (1 << column)) !== 0) mirrored |= 1 << (WIDTH - 1 - column);
  }
  return mirrored;
}

function columnFromMoveMask(position, moveMask) {
  const possible = possibleMoves(position.mask);
  for (const column of COLUMN_ORDER) {
    const move = moveForColumn(position.mask, column);
    if ((moveMask & (1 << column)) !== 0 && (possible & move) !== 0n) return column;
  }
  return -1;
}

function exactTableResult(
  bitboard,
  table,
  options,
  currentPlayer,
  aiPlayer,
  start,
  solver,
  metadata,
) {
  if (!table || typeof table.lookup !== 'function') return null;
  const canonical = canonicalPosition(bitboard);
  const stored = table.lookup(canonical.key);
  if (!stored) return null;
  if (stored.key !== undefined && stored.key !== canonical.key) {
    throw new Error(`${solver} returned the wrong position key at ply ${bitboard.moves}.`);
  }
  if (!Number.isInteger(stored.moveMask)
      || stored.moveMask <= 0
      || (stored.moveMask & 0x80) !== 0
      || (solver === 'perfect-strategy'
        && (stored.moveMask & (stored.moveMask - 1)) !== 0)
      || !Number.isInteger(stored.outcome)
      || stored.outcome < -1
      || stored.outcome > 1) {
    throw new Error(`${solver} contains invalid exact data at ply ${bitboard.moves}.`);
  }

  const moveMask = canonical.mirrored ? mirrorMoveMask(stored.moveMask) : stored.moveMask;
  const column = columnFromMoveMask(bitboard, moveMask);
  if (column < 0) {
    throw new Error(`${solver} contains an illegal move at ply ${bitboard.moves}.`);
  }

  const action = { type: ACTION_DROP, column };
  const relativeOutcome = currentPlayer === aiPlayer ? stored.outcome : -stored.outcome;
  const result = {
    action,
    score: relativeOutcome === 0 ? 0 : relativeOutcome * (MATE_SCORE - bitboard.moves),
    depth: 0,
    nodes: 0,
    elapsedMs: now() - start,
    solved: true,
    solver,
    ...metadata,
  };
  reportProgress(options.onIteration, result);
  return result;
}

export function boardToBitboard(board, currentPlayer) {
  if ((currentPlayer !== 1 && currentPlayer !== 2)
      || !Array.isArray(board)
      || board.length !== HEIGHT
      || board.some((row) => !Array.isArray(row) || row.length !== WIDTH)) {
    return null;
  }

  let current = 0n;
  let mask = 0n;
  let moves = 0;
  for (let column = 0; column < WIDTH; column += 1) {
    let emptyBelow = false;
    for (let row = HEIGHT - 1; row >= 0; row -= 1) {
      const cell = board[row][column];
      if (cell === EMPTY) {
        emptyBelow = true;
        continue;
      }
      if (emptyBelow || (cell !== 1 && cell !== 2)) return null;
      const bit = 1n << BigInt(column * STRIDE + HEIGHT - 1 - row);
      mask |= bit;
      if (cell === currentPlayer) current |= bit;
      moves += 1;
    }
  }
  return { current, mask, moves };
}

function hasPlausiblePieceCounts(position) {
  const counts = pieceCounts(position);
  return Math.abs(counts.current - counts.opponent) <= 1;
}

function hasValidTurnCounts(position) {
  const counts = pieceCounts(position);
  return position.moves % 2 === 0
    ? counts.current === counts.opponent
    : counts.opponent === counts.current + 1;
}

function terminalPositionResult(position, currentPlayer, aiPlayer, start) {
  const currentWon = hasAlignment(position.current);
  const opponentWon = hasAlignment(position.current ^ position.mask);
  if (currentWon && opponentWon) {
    throw new RangeError('A standard position cannot contain winning lines for both players.');
  }
  if (!currentWon && !opponentWon && position.moves < CELL_COUNT) return null;

  const winner = currentWon ? currentPlayer : opponentWon ? (currentPlayer === 1 ? 2 : 1) : 0;
  const outcome = winner === 0 ? 0 : winner === aiPlayer ? 1 : -1;
  return {
    action: null,
    score: outcome === 0 ? 0 : outcome * (MATE_SCORE - position.moves),
    depth: 0,
    nodes: 0,
    elapsedMs: now() - start,
    solved: true,
    solver: 'terminal',
  };
}

export function isBitboardPosition(position) {
  return Boolean(
    position
      && !position.chaosMode
      && position.connect === 4
      && boardToBitboard(position.board, position.currentPlayer),
  );
}

/** Solves the position. `ahead` is what looking ahead has found: its move is
 * tried first, so it is played unless another one is better, and at the limit
 * unless it is known to lose. The reports carry it for Move now on the page. */
function chooseExactOutcomeMove(position, bitboard, options, config, aiPlayer, start, ahead = null) {
  const remaining = CELL_COUNT - bitboard.moves;
  const before = ahead?.nodes ?? 0;
  reportProgress(options.onIteration, {
    action: ahead?.action ?? null,
    score: 0,
    depth: remaining,
    nodes: before,
    elapsedMs: now() - start,
    solved: false,
    solver: 'bitboard-exact',
  });

  const tableBits = validTableBits(options.exactTableBits ?? config.tableBits);
  const settings = [tableBits, config.exactLimit ?? -1, ahead?.action.column ?? -1];
  const [state, column, outcome, nodes, tableHits] = runSearch('solve_standard', position, aiPlayer, settings, {
    onProgress: ([, , , visited, hits]) => reportProgress(options.onIteration, {
      action: ahead?.action ?? null,
      score: 0,
      depth: remaining,
      nodes: before + visited,
      elapsedMs: now() - start,
      tableHits: hits,
      solved: false,
      solver: 'bitboard-exact',
    }),
  });
  const action = column < 0 ? null : { type: ACTION_DROP, column };
  if (state === SOLVER_LIMIT) {
    return { ...ahead, action, nodes: before + nodes, elapsedMs: now() - start };
  }
  const aiOutcome = position.currentPlayer === aiPlayer ? outcome : -outcome;
  const progress = {
    action,
    score: aiOutcome === 0 ? 0 : aiOutcome * (MATE_SCORE - bitboard.moves),
    depth: remaining,
    nodes: before + nodes,
    elapsedMs: now() - start,
    tableHits,
    solved: true,
    solver: 'bitboard-exact',
  };
  reportProgress(options.onIteration, progress);
  return progress;
}

export function chooseBitboardMove(position, options = {}) {
  const bitboard = boardToBitboard(position?.board, position?.currentPlayer);
  if (!bitboard || position.chaosMode || position.connect !== 4) return null;

  const difficulty = options.difficulty ?? position.difficulty ?? 'medium';
  const config = DIFFICULTY[difficulty];
  if (!config) throw new RangeError(`Unknown AI difficulty: ${difficulty}`);
  const aiPlayer = options.aiPlayer ?? position.currentPlayer;
  if (aiPlayer !== 1 && aiPlayer !== 2) throw new RangeError('AI player must be Red or Yellow.');
  if (!hasPlausiblePieceCounts(bitboard)) {
    throw new RangeError('Standard-board piece counts cannot differ by more than one.');
  }
  const remaining = CELL_COUNT - bitboard.moves;
  const start = now();
  const terminal = terminalPositionResult(
    bitboard,
    position.currentPlayer,
    aiPlayer,
    start,
  );
  if (terminal) return terminal;
  if (!hasValidTurnCounts(bitboard)) {
    throw new RangeError('The side to move does not match the standard-board move counts.');
  }

  const hasDepthOverride = options.maximumDepth !== undefined;

  if (difficulty === 'perfect') {
    if (hasDepthOverride) {
      throw new RangeError('Perfect AI does not accept a bounded-depth override.');
    }
    if (aiPlayer !== position.currentPlayer) {
      throw new RangeError('Perfect AI can only choose a move for the side to move.');
    }
    const perfectStrategy = options.perfectStrategy;
    const handoffRemaining = integerOption(
      perfectStrategy?.handoffRemaining,
      config.exactThreshold,
      0,
      CELL_COUNT,
      'Perfect-strategy handoff',
    );

    if (perfectStrategy) {
      const strategyResult = exactTableResult(
        bitboard,
        perfectStrategy,
        options,
        position.currentPlayer,
        aiPlayer,
        start,
        'perfect-strategy',
        { strategyEntryCount: perfectStrategy.entryCount ?? null },
      );
      if (strategyResult) return strategyResult;
    }

    if (remaining <= handoffRemaining) {
      return chooseExactOutcomeMove(position, bitboard, options, config, aiPlayer, start);
    }
    if (!perfectStrategy) {
      throw new Error('The verified perfect strategy could not be loaded.');
    }
    throw new Error(`Perfect-strategy coverage gap at ply ${bitboard.moves}.`);
  }

  const exactThreshold = integerOption(
    options.exactThreshold,
    config.exactThreshold,
    0,
    CELL_COUNT,
    'Exact-search threshold',
  );
  const perfectBook = options.perfectBook;
  if (!hasDepthOverride) {
    const bookResult = exactTableResult(
      bitboard,
      perfectBook,
      options,
      position.currentPlayer,
      aiPlayer,
      start,
      'perfect-book',
      { bookEntryCount: perfectBook?.entryCount ?? null },
    );
    if (bookResult) return bookResult;
  }

  const solves = !hasDepthOverride && remaining <= exactThreshold;
  if (solves && !config.exactLimit) {
    return chooseExactOutcomeMove(position, bitboard, options, config, aiPlayer, start);
  }

  const requestedDepth = integerOption(
    options.maximumDepth,
    config.depth,
    1,
    CELL_COUNT,
    'Maximum search depth',
  );
  const targetDepth = Math.min(remaining, requestedDepth);
  const result = ([column, score, depth, nodes, tableHits]) => ({
    action: column < 0 ? null : { type: ACTION_DROP, column },
    score: position.currentPlayer === aiPlayer ? score : -score,
    depth,
    nodes,
    elapsedMs: now() - start,
    tableHits,
    solved: depth >= remaining || Math.abs(score) >= MATE_SCORE - CELL_COUNT,
    solver: 'bitboard',
  });
  const tableBits = validTableBits(options.tableBits ?? config.tableBits);
  const ahead = result(runSearch('search_standard', position, aiPlayer, [tableBits, targetDepth], {
    onProgress: (numbers) => reportProgress(options.onIteration, result(numbers)),
  }));
  return solves && !ahead.solved
    ? chooseExactOutcomeMove(position, bitboard, options, config, aiPlayer, start, ahead)
    : ahead;
}
