import { chooseBitboardMove, isBitboardPosition } from './bitboard.js';
import { CHAOS_CELL_LIMIT, solveChaosPosition } from './chaos-solver.js';
import { evaluateBoard } from './board-evaluation.js';
import {
  integerOption, isExactClassicPosition, now, reportProgress, solveClassicPosition,
} from './classic-solver.js';
import { actionFromNumber, actionNumber, runSearch } from './search-kernel.js';

import {
  ACTION_DROP,
  EMPTY,
  RED,
  YELLOW,
  applyAction,
  boardDimensions,
  hasWinFrom,
  immediateWinningActions,
  legalActions,
  otherPlayer,
  positionKey,
  resolveActionOutcome,
  sameAction,
} from './engine.js';

const MATE_SCORE = 10_000_000;
const CHAOS_EXACT_EMPTY_THRESHOLD = 6;
const CHAOS_EXACT_MAXIMUM_STATES = 250_000;

const DIFFICULTY = Object.freeze({
  medium: {
    maximumDepth: 6,
    chaosMaximumDepth: 4,
    chaosTransformBudget: 1,
    quiescenceDepth: 2,
  },
  hard: {
    maximumDepth: 9,
    chaosMaximumDepth: 5,
    chaosTransformBudget: 2,
    quiescenceDepth: 3,
  },
  brutal: {
    // On classic boards it looks eight drops ahead, and then one more at a
    // time while it has looked at fewer positions than its budget.
    maximumDepth: 8,
    positionBudget: 1_000_000,
    // With no more empty cells than this, on boards of up to 7×7 cells, it
    // looks ahead with a small budget and then solves the position, unless
    // that takes more positions than the limit.
    exactThreshold: 34,
    exactBudget: 100_000,
    exactLimit: 4_000_000,
    // In Chaos it looks six drops ahead, and then one more at a time until the
    // positions it has looked at hold this many cells: 285,714 positions on
    // 6×7, as many on smaller boards, where each takes about as long, and fewer
    // on larger ones, where each takes longer.
    chaosMaximumDepth: 6,
    chaosCellBudget: 12_000_000,
    chaosTransformBudget: 2,
    quiescenceDepth: 4,
  },
});

const VALID_DIFFICULTIES = new Set(['easy', 'medium', 'hard', 'brutal', 'perfect']);

export function copyRepetitionCounts(entries) {
  if (entries === undefined || entries === null) return new Map();
  let pairs;
  if (entries instanceof Map) pairs = entries.entries();
  else if (Array.isArray(entries)) pairs = entries;
  else if (typeof entries === 'object') pairs = Object.entries(entries);
  else throw new TypeError('Repetition counts must be a map, entry array, or object.');

  const repetitions = new Map();
  for (const pair of pairs) {
    if (!Array.isArray(pair) || pair.length < 2 || typeof pair[0] !== 'string') {
      throw new TypeError('Each repetition entry must contain a string key and count.');
    }
    const count = pair[1];
    if (!Number.isInteger(count) || count < 0) {
      throw new RangeError('Repetition counts must be non-negative integers.');
    }
    if (count > 0) repetitions.set(pair[0], count);
  }
  return repetitions;
}

function booleanSearchOption(value, fallback, label) {
  if (value === undefined || value === null) return fallback;
  if (typeof value !== 'boolean') throw new TypeError(`${label} must be a boolean.`);
  return value;
}

function validateSearchPosition(position) {
  if (!position || !Array.isArray(position.board) || position.board.length === 0) {
    throw new TypeError('A non-empty board is required.');
  }
  if (position.currentPlayer !== RED && position.currentPlayer !== YELLOW) {
    throw new RangeError('Current player must be Red or Yellow.');
  }

  const rows = position.board.length;
  const cols = position.board[0]?.length ?? 0;
  if (cols === 0 || position.board.some((row) => !Array.isArray(row) || row.length !== cols)) {
    throw new TypeError('The board must be a non-empty rectangle.');
  }
  if (position.board.some((row) => row.some((cell) => (
    cell !== EMPTY && cell !== RED && cell !== YELLOW
  )))) {
    throw new RangeError('Board cells must be empty, Red, or Yellow.');
  }
  if (!Number.isInteger(position.connect)
      || position.connect < 1
      || position.connect > Math.max(rows, cols)) {
    throw new RangeError('Connect length must fit the board.');
  }

  let redCount = 0;
  let yellowCount = 0;
  for (let column = 0; column < cols; column += 1) {
    let foundPiece = false;
    for (let row = 0; row < rows; row += 1) {
      const cell = position.board[row][column];
      if (cell !== EMPTY) {
        foundPiece = true;
        if (cell === RED) redCount += 1;
        else yellowCount += 1;
      } else if (foundPiece) {
        throw new RangeError('Board pieces must obey gravity.');
      }
    }
  }

  if (!position.chaosMode && Math.abs(redCount - yellowCount) > 1) {
    throw new RangeError('Classic positions cannot differ by more than one piece.');
  }
  return { redCount, yellowCount };
}

function validateClassicTurn(position, counts) {
  if (position.chaosMode) return;
  if (counts.redCount > counts.yellowCount && position.currentPlayer !== YELLOW) {
    throw new RangeError('The side to move does not match the classic move counts.');
  }
  if (counts.yellowCount > counts.redCount && position.currentPlayer !== RED) {
    throw new RangeError('The side to move does not match the classic move counts.');
  }
}

export function boardHasWin(board, player, connect) {
  for (let row = 0; row < board.length; row += 1) {
    for (let column = 0; column < board[row].length; column += 1) {
      if (board[row][column] === player
          && hasWinFrom(board, row, column, player, connect)) return true;
    }
  }
  return false;
}

function terminalResult(position, aiPlayer, start) {
  const redWon = boardHasWin(position.board, RED, position.connect);
  const yellowWon = boardHasWin(position.board, YELLOW, position.connect);
  const boardFull = position.board.every((row) => row.every((cell) => cell !== EMPTY));
  if (!redWon && !yellowWon && !boardFull) return null;

  if (redWon && yellowWon) {
    throw new RangeError('A searchable position cannot contain winning lines for both players.');
  }
  const winner = redWon ? RED : yellowWon ? YELLOW : EMPTY;
  const score = winner === EMPTY ? 0 : mateScoreForWinner(winner, aiPlayer, 0);
  return {
    action: null,
    score,
    depth: 0,
    nodes: 0,
    elapsedMs: now() - start,
    solved: true,
    solver: 'terminal',
  };
}

function randomChoice(values, random) {
  if (values.length === 0) return null;
  const sample = Number(random());
  if (!Number.isFinite(sample)) throw new RangeError('Random source must return a finite number.');
  const index = Math.max(0, Math.min(values.length - 1, Math.floor(sample * values.length)));
  return values[index];
}

function actionOutcome(result, action, player, connect) {
  return resolveActionOutcome(
    result.board,
    connect,
    player,
    action.type,
    action.type === ACTION_DROP ? { row: result.row, column: result.column } : null,
  );
}

function terminalScore(outcome, aiPlayer, ply) {
  if (outcome.status === 'draw') return 0;
  if (outcome.status !== 'won') return null;
  return outcome.winner === aiPlayer ? MATE_SCORE - ply : -MATE_SCORE + ply;
}

function mateScoreForWinner(winner, aiPlayer, ply) {
  return winner === aiPlayer ? MATE_SCORE - ply : -MATE_SCORE + ply;
}

function centralityScore(column, cols) {
  const centre = (cols - 1) / 2;
  return Math.round((cols - Math.abs(column - centre)) * 12);
}

function tacticallySafeActions(position) {
  const { board, connect, currentPlayer, chaosMode } = position;
  const opponent = otherPlayer(currentPlayer);
  const repetitions = copyRepetitionCounts(position.repetitionCounts);
  const safe = [];

  for (const action of legalActions(board, chaosMode)) {
    const result = applyAction(board, action, currentPlayer);
    if (!result) continue;
    const outcome = actionOutcome(result, action, currentPlayer, connect);
    if (outcome.status === 'won') {
      if (outcome.winner === currentPlayer) safe.push(action);
      continue;
    }
    if (outcome.status === 'draw') {
      safe.push(action);
      continue;
    }

    const repetitionKey = positionKey(result.board, opponent, connect, chaosMode);
    if ((repetitions.get(repetitionKey) ?? 0) + 1 >= 3) {
      safe.push(action);
      continue;
    }

    if (immediateWinningActions(result.board, opponent, connect, chaosMode).length === 0) {
      safe.push(action);
    }
  }
  return safe;
}

function enforceTacticalSafety(position, result) {
  if (!result?.action) return result;
  const safe = tacticallySafeActions(position);
  if (safe.length === 0 || safe.some((action) => sameAction(action, result.action))) return result;

  const { cols } = boardDimensions(position.board);
  safe.sort((first, second) => {
    const firstScore = first.type === ACTION_DROP ? centralityScore(first.column, cols) : -1;
    const secondScore = second.type === ACTION_DROP ? centralityScore(second.column, cols) : -1;
    return secondScore - firstScore;
  });
  const action = safe[0];
  return { ...result, action };
}

function chooseEasy(position, random = Math.random) {
  if (typeof random !== 'function') throw new TypeError('Random source must be a function.');
  const {
    board,
    connect,
    currentPlayer,
    chaosMode,
  } = position;
  const ownWins = immediateWinningActions(board, currentPlayer, connect, chaosMode);
  if (ownWins.length > 0) return randomChoice(ownWins, random);

  const actions = legalActions(board, chaosMode);
  const safeActions = tacticallySafeActions(position);
  const candidates = safeActions.length > 0 ? safeActions : actions;

  const { cols } = boardDimensions(board);
  const weighted = [];
  for (const action of candidates) {
    let weight = 2;
    if (action.type === ACTION_DROP) {
      weight = Math.max(2, Math.round(cols - Math.abs(action.column - (cols - 1) / 2)));
    }
    for (let index = 0; index < weight; index += 1) weighted.push(action);
  }

  return randomChoice(weighted, random);
}

/** What a search found, as the page and the callers know it. */
function searchResult([action, score, depth, nodes, tableHits, verified], start) {
  return {
    action: actionFromNumber(action),
    score,
    depth,
    ...(verified ? { transformVerification: true } : {}),
    nodes,
    elapsedMs: now() - start,
    tableHits,
  };
}

/** Runs a bounded search of search/, which tries the move of a quick look
 * first, reports each depth it finishes, and keeps a move that lets the
 * opponent win at once from being played while there is a safe one. */
function boundedSearch(name, position, aiPlayer, settings, budget, options, start, occurrences) {
  const { maximumDepth } = settings;
  const first = actionNumber(chooseEasy(position, () => 0.5));
  const found = runSearch(name, position, aiPlayer, [...Object.values(settings), first, budget ?? 0], {
    occurrences,
    onProgress(report) {
      const result = searchResult(report, start);
      // With a budget the positions tell how far it is, not the depth.
      const fraction = budget > 0 ? { fraction: Math.min(1, result.nodes / budget) } : null;
      reportProgress(options.onIteration, { ...result, maximumDepth, ...fraction });
    },
  });
  return enforceTacticalSafety(position, searchResult(found, start));
}

/**
 * Looks ahead, and near the end of a round Brutal solves the position. Solving
 * tells won, drawn and lost apart and no more. Looking ahead finds the quick
 * win and the long resistance, so its move stands unless another is worth more.
 */
function chooseClassicMove(position, options, defaults, aiPlayer, start) {
  const { board } = position;
  const cells = board.length * board[0].length;
  const empty = emptyCellCount(board);
  // A depth the caller asks for is all that is searched.
  const budget = options.maximumDepth === undefined ? defaults.positionBudget : 0;
  const solves = budget > 0 && empty <= defaults.exactThreshold
    && aiPlayer === position.currentPlayer && isExactClassicPosition(position);
  const ahead = boundedSearch('search_classic', position, aiPlayer, {
    maximumDepth: Math.min(
      empty,
      integerOption(options.maximumDepth, defaults.maximumDepth, 1, cells, 'Maximum search depth'),
    ),
    quiescenceDepth: integerOption(options.quiescenceDepth, defaults.quiescenceDepth, 0, cells, 'Quiescence depth'),
  }, solves ? defaults.exactBudget : budget, options, start);
  if (!solves || Math.abs(ahead.score) >= MATE_SCORE / 2) return ahead;
  return solveClassicPosition(position, {
    aiPlayer, ahead, maximumNodes: defaults.exactLimit, tableBits: 20, onIteration: options.onIteration,
  });
}

function emptyCellCount(board) {
  let count = 0;
  for (const row of board) {
    for (const cell of row) if (cell === EMPTY) count += 1;
  }
  return count;
}

/**
 * The number of pieces in the position a repetition key names: the 1s and
 * 2s of its board, which comes after the key's last colon. Pieces are never
 * removed - a drop adds one, a flip or rotation keeps the count - so a
 * position with fewer pieces than the board can never recur, and only
 * history in the board's own piece layer can decide a repetition.
 */
function keyPieceCount(key) {
  if (typeof key !== 'string') return Infinity;
  let pieces = 0;
  for (let index = key.lastIndexOf(':') + 1; index < key.length; index += 1) {
    const code = key.charCodeAt(index);
    if (code === 49 || code === 50) pieces += 1;
  }
  return pieces;
}

export function boardPieceCount(board) {
  return board.length * board[0].length - emptyCellCount(board);
}

/** The positions of the round so far that can come round again, which are the
 * ones with as many pieces as the board, for the search to count on from. */
function recurringPositions(position, pieces) {
  const { rows, cols } = boardDimensions(position.board);
  const found = [];
  for (const [key, count] of copyRepetitionCounts(position.repetitionCounts)) {
    const [player, size, connect, chaos, board] = key.split(':');
    if (connect !== `c${position.connect}` || chaos !== 'h1' || keyPieceCount(key) !== pieces) continue;
    if ((size !== `${rows}x${cols}` && size !== `${cols}x${rows}`) || !['1', '2'].includes(player)) continue;
    const lines = board.split('/');
    found.push({
      rows: lines.length,
      player: Number(player),
      // The third occurrence draws, so more of them say no more.
      count: Math.min(count, 3),
      cells: lines.flatMap((line) => [...line].map(Number)),
    });
  }
  return found;
}

/** False when a position of the board's own piece layer has already
 * occurred twice: the history-free exact solver and proof cannot see that
 * a third occurrence ends the game. Earlier layers can never recur. */
export function repetitionHistoryIsFresh(entries, board) {
  if (entries === undefined || entries === null) return true;
  const pieces = boardPieceCount(board);
  for (const [key, count] of copyRepetitionCounts(entries)) {
    if (count > 1 && keyPieceCount(key) >= pieces) return false;
  }
  return true;
}

// Piece layers of this endgame whose exact graph overflowed its state cap.
// Transforms keep the piece count and a position reachable from an
// overflowing one shares most of its graph, so every AI move of such an
// endgame would build one up to the cap again for nothing. A drop leads to a
// smaller layer, which is tried afresh, and a position outside the endgame -
// every new game starts there - forgets them all.
const overflowedChaosLayers = new Set();

/** The memo key of a position's piece layer. A rotation turns a board that
 * is not square on its side, so the key names its shorter side first: 6x7
 * and 7x6 are one layer, which a rotation used to send back to the solver. */
export function overflowLayerKey(board, connect, maximumStates) {
  const rows = board.length;
  const columns = board[0].length;
  return `${Math.min(rows, columns)}x${Math.max(rows, columns)}:c${connect}`
    + `:${boardPieceCount(board)}:${maximumStates}`;
}

/**
 * Whether the exact Chaos solver is tried on this position, and with what
 * state cap: Chaos, the AI to move, a board of at most CHAOS_CELL_LIMIT
 * cells, no more empty cells than the endgame threshold, and no repetition
 * in the board's own piece layer, which the history-free solver cannot see.
 * The worker asks the same question before it spends time on a bounded
 * proof (ai-worker.js), so the two cannot disagree. Invalid options throw.
 */
export function exactChaosEndgame(position, options, aiPlayer) {
  const emptyThreshold = integerOption(
    options.chaosExactEmptyThreshold,
    CHAOS_EXACT_EMPTY_THRESHOLD,
    0,
    position.board.length * position.board[0].length,
    'Chaos exact empty threshold',
  );
  const maximumStates = integerOption(
    options.chaosMaximumStates,
    CHAOS_EXACT_MAXIMUM_STATES,
    1,
    2_000_000,
    'Chaos exact state limit',
  );
  const endgame = emptyCellCount(position.board) <= emptyThreshold;
  const eligible = Boolean(position.chaosMode)
    && aiPlayer === position.currentPlayer
    && position.board.length * position.board[0].length <= CHAOS_CELL_LIMIT
    && endgame
    && repetitionHistoryIsFresh(position.repetitionCounts, position.board);
  return { endgame, eligible, maximumStates };
}

function chooseExactChaosMove(position, options, aiPlayer, required = false) {
  const { endgame, eligible, maximumStates } = exactChaosEndgame(position, options, aiPlayer);
  if (!endgame) overflowedChaosLayers.clear();
  if (!eligible) {
    if (required) {
      throw new RangeError(
        'Perfect Chaos play is currently exact only in the verified endgame frontier.',
      );
    }
    return null;
  }

  // A win on the spot needs no graph: one 6x7 endgame's took 148,846 states to
  // find the drop this finds at once. Drops come first, as preferImmediateWin
  // has them.
  const start = now();
  const [win] = immediateWinningActions(position.board, position.currentPlayer, position.connect, true);
  if (win) {
    const result = {
      action: { ...win },
      value: 1,
      score: 1,
      solved: true,
      solver: 'chaos-exact-graph',
      depth: 1,
      nodes: 0,
      elapsedMs: now() - start,
    };
    reportProgress(options.onIteration, result);
    return result;
  }

  const layer = overflowLayerKey(position.board, position.connect, maximumStates);
  if (!required && overflowedChaosLayers.has(layer)) return null;
  try {
    const result = solveChaosPosition(position, { maximumStates });
    reportProgress(options.onIteration, result);
    return result;
  } catch (error) {
    if (required || error?.code !== 'CHAOS_GRAPH_LIMIT') throw error;
    overflowedChaosLayers.add(layer);
    return null;
  }
}

/**
 * Takes the win when there is one, whatever the search preferred.
 *
 * A game-theoretically exact player is indifferent between winning now and
 * winning in five, and a bounded search can prefer a higher-scoring line
 * over the mate in front of it. Both leave the person opposite believing
 * they are still in the game. Winning immediately is never worse, so the
 * chosen move is replaced whenever one exists and the search picked
 * something else; every other field the route reported - its solver, its
 * proof, its statistics - is left exactly as it was.
 */
export function preferImmediateWin(position, result) {
  if (!result?.action) return result;
  const wins = immediateWinningActions(
    position.board, position.currentPlayer, position.connect, position.chaosMode,
  );
  if (wins.length === 0 || wins.some((win) => sameAction(win, result.action))) return result;
  return { ...result, action: wins[0] };
}

export function chooseMove(position, options = {}) {
  return preferImmediateWin(position, searchMove(position, options));
}

function searchMove(position, options = {}) {
  const counts = validateSearchPosition(position);
  const difficulty = options.difficulty ?? position.difficulty ?? 'medium';
  if (!VALID_DIFFICULTIES.has(difficulty)) {
    throw new RangeError(`Unknown AI difficulty: ${difficulty}`);
  }
  const aiPlayer = options.aiPlayer ?? position.currentPlayer;
  if (aiPlayer !== RED && aiPlayer !== YELLOW) {
    throw new RangeError('AI player must be Red or Yellow.');
  }
  const start = now();
  const finished = terminalResult(position, aiPlayer, start);
  if (finished) return finished;
  validateClassicTurn(position, counts);

  if (difficulty === 'easy') {
    const action = chooseEasy(position, options.random ?? Math.random);
    const result = applyAction(position.board, action, position.currentPlayer);
    const outcome = actionOutcome(result, action, position.currentPlayer, position.connect);
    const score = terminalScore(outcome, aiPlayer, 0)
      ?? evaluateBoard(result.board, position.connect, aiPlayer);
    return {
      action,
      score,
      depth: 1,
      nodes: 0,
      elapsedMs: now() - start,
    };
  }

  if (isBitboardPosition(position)) {
    return chooseBitboardMove(position, {
      ...options,
      difficulty,
      aiPlayer,
    });
  }
  if (position.chaosMode) {
    const exactChaos = chooseExactChaosMove(
      position,
      options,
      aiPlayer,
      difficulty === 'perfect',
    );
    if (exactChaos) return exactChaos;
  }
  if (difficulty === 'perfect') {
    // The verified policy layers own every other Perfect route, so reaching
    // this point means no exact data covers the position. Fail rather than
    // presenting a bounded search as perfect play.
    throw new RangeError('Perfect AI requires verified exact data for this board.');
  }

  const defaults = DIFFICULTY[difficulty] ?? DIFFICULTY.medium;
  if (!position.chaosMode) {
    return chooseClassicMove(position, options, defaults, aiPlayer, start);
  }

  const boardCells = position.board.length * position.board[0].length;
  const pieces = boardPieceCount(position.board);
  const maximumDepth = integerOption(
    options.maximumDepth,
    defaults.chaosMaximumDepth,
    1,
    boardCells,
    'Maximum search depth',
  );
  // A depth the caller asks for is all that is searched.
  const budget = options.maximumDepth === undefined
    ? Math.floor((defaults.chaosCellBudget ?? 0) / Math.max(boardCells, 42)) : 0;
  return boundedSearch('search_chaos', position, aiPlayer, {
    maximumDepth,
    transformBudget: integerOption(
      options.chaosTransformBudget,
      defaults.chaosTransformBudget,
      0,
      boardCells,
      'Chaos transform budget',
    ),
    quiescenceDepth: integerOption(options.quiescenceDepth, defaults.quiescenceDepth, 0, boardCells, 'Quiescence depth'),
    useTable: Number(booleanSearchOption(options.useChaosTranspositionTable, true, 'Chaos transposition-table option')),
  }, budget, options, start, recurringPositions(position, pieces));
}
