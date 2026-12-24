import { chooseBitboardMove, isBitboardPosition } from './bitboard.js';
import { CHAOS_CELL_LIMIT, solveChaosPosition } from './chaos-solver.js';
import { mirrorChaosAction } from './chaos-mirror.js';
import { evaluateBoard, evaluateShape, evaluateWithThreatCounts } from './board-evaluation.js';
import { integerOption, now, reportProgress } from './classic-solver.js';

import {
  ACTION_DROP,
  ACTION_FLIP,
  ACTION_ROTATE_CCW,
  ACTION_ROTATE_CW,
  EMPTY,
  RED,
  YELLOW,
  applyAction,
  boardDimensions,
  boardToString,
  getDropRow,
  hasWinFrom,
  immediateWinningActions,
  immediateWinningDropActions,
  legalActions,
  otherPlayer,
  positionKey,
  resolveActionOutcome,
  sameAction,
  transformLineOwners,
} from './engine.js';

const INF = 1_000_000_000;
const MATE_SCORE = 10_000_000;
const MAX_TABLE_ENTRIES = 350_000;
const CHAOS_EXACT_EMPTY_THRESHOLD = 6;
const CHAOS_EXACT_MAXIMUM_STATES = 250_000;
// With fewer pieces this search finds only wins at once, which the certified
// move takes itself, and longer ones against an opponent who has not dropped a
// piece yet. So Brutal's first certified moves skip it.
const FORCED_WIN_PIECES = 5;
const PREFERRED_MOVE_BONUS = 4_000_000;
const FIRST_KILLER_BONUS = 240_000;
const SECOND_KILLER_BONUS = 120_000;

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
    maximumDepth: 12,
    chaosMaximumDepth: 6,
    chaosTransformBudget: 2,
    quiescenceDepth: 4,
  },
});

const VALID_DIFFICULTIES = new Set(['easy', 'medium', 'hard', 'brutal', 'perfect']);

function visitNode(context) {
  context.nodes += 1;
}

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

function aspirationSearch(depth, previousScore, search) {
  const useAspiration = depth >= 4 && Math.abs(previousScore) < MATE_SCORE / 2;
  if (!useAspiration) return search(-INF, INF);

  let window = 180 + depth * 22;
  let alpha = previousScore - window;
  let beta = previousScore + window;
  let result = search(alpha, beta);
  if (result.score > alpha && result.score < beta) return result;

  window *= 4;
  alpha = previousScore - window;
  beta = previousScore + window;
  result = search(alpha, beta);
  return result.score > alpha && result.score < beta
    ? result
    : search(-INF, INF);
}

function randomChoice(values, random) {
  if (values.length === 0) return null;
  const sample = Number(random());
  if (!Number.isFinite(sample)) throw new RangeError('Random source must return a finite number.');
  const index = Math.max(0, Math.min(values.length - 1, Math.floor(sample * values.length)));
  return values[index];
}

function incrementRepetition(repetitions, key) {
  const previous = repetitions.get(key) ?? 0;
  repetitions.set(key, previous + 1);
  return previous + 1;
}

function decrementRepetition(repetitions, key) {
  const current = repetitions.get(key) ?? 0;
  if (current <= 1) repetitions.delete(key);
  else repetitions.set(key, current - 1);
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

function isTransformAction(action) {
  return action?.type === ACTION_FLIP
    || action?.type === ACTION_ROTATE_CW
    || action?.type === ACTION_ROTATE_CCW;
}

function actionTieBreakScore(action, board) {
  if (action?.type !== ACTION_DROP) return 0;
  return 1_000_000 + centralityScore(action.column, boardDimensions(board).cols);
}

function improvesSearchChoice(score, bestScore, maximizing, action, bestAction, board) {
  if ((maximizing && score > bestScore) || (!maximizing && score < bestScore)) return true;
  return score === bestScore
    && actionTieBreakScore(action, board) > actionTieBreakScore(bestAction, board);
}

function actionKey(action, player) {
  if (!action) return '';
  return action.type === ACTION_DROP
    ? `${player}:drop:${action.column}`
    : `${player}:${action.type}`;
}

function mirroredBoardString(board) {
  return board.map((row) => [...row].reverse().join('')).join('/');
}

function canonicalTablePosition(board, player) {
  const { rows, cols } = boardDimensions(board);
  const normal = boardToString(board);
  const mirrored = mirroredBoardString(board);
  const useMirror = mirrored < normal;
  return {
    key: `${player}|${rows}x${cols}|${useMirror ? mirrored : normal}`,
    mirrored: useMirror,
    cols,
  };
}

function repetitionStateId(context, key) {
  let id = context.repetitionStateIds.get(key);
  if (id === undefined) {
    id = context.nextRepetitionStateId;
    context.nextRepetitionStateId += 1;
    context.repetitionStateIds.set(key, id);
  }
  return id;
}

/**
 * The table key of a Chaos position, which is all its score depends on besides
 * how deep it was searched: the position, and how often the round and the line
 * to it have seen each one it can be turned into, itself included
 * (withRepetition). Most positions have just been dropped into and are alone
 * there.
 */
function chaosTableKey(key, repetitions, context) {
  const seen = repetitions.size === 1 ? ''
    : Array.from(repetitions, ([other, count]) => `${repetitionStateId(context, other)}:${count}`).sort().join();
  return `${key}|r${seen}`;
}

function tableActionToBoard(action, tablePosition) {
  return tablePosition.mirrored ? mirrorChaosAction(action, tablePosition.cols) : action;
}

function boardActionToTable(action, tablePosition) {
  return tablePosition.mirrored ? mirrorChaosAction(action, tablePosition.cols) : action;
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

function childOrderScore(child, player, context, preferredAction, ply) {
  if (child.outcome.status === 'won') {
    return child.outcome.winner === player ? MATE_SCORE : -MATE_SCORE;
  }
  if (child.outcome.status === 'draw') return 0;

  let score = 0;
  if (ply <= 1) {
    score = evaluateShape(child.result.board, context.connect, context.aiPlayer);
    if (player !== context.aiPlayer) score = -score;
  }

  const { cols } = boardDimensions(child.result.board);
  if (child.action.type === ACTION_DROP) {
    score += centralityScore(child.action.column, cols);
  } else {
    score -= 18;
  }

  if (preferredAction && sameAction(child.action, preferredAction)) score += PREFERRED_MOVE_BONUS;

  const key = actionKey(child.action, player);
  const killers = context.killers[ply] ?? [];
  if (killers[0] && sameAction(child.action, killers[0])) score += FIRST_KILLER_BONUS;
  else if (killers[1] && sameAction(child.action, killers[1])) score += SECOND_KILLER_BONUS;
  score += Math.min(100_000, context.historyHeuristic.get(key) ?? 0);
  return score;
}

function makeChildren(board, player, context, preferredAction = null, ply = 0) {
  const actions = legalActions(board, context.chaosMode);
  const children = [];
  const seenPositions = new Set();

  for (const action of actions) {
    const result = applyAction(board, action, player);
    if (!result) continue;

    const outcome = actionOutcome(result, action, player, context.connect);
    const nextPosition = positionKey(
      result.board,
      otherPlayer(player),
      context.connect,
      context.chaosMode,
    );
    const childIdentity = `${nextPosition}|${outcome.status}:${outcome.winner}`;
    if (seenPositions.has(childIdentity)) continue;
    seenPositions.add(childIdentity);

    const child = { action, result, outcome, key: nextPosition };
    child.orderScore = childOrderScore(child, player, context, preferredAction, ply);
    children.push(child);
  }

  children.sort((first, second) => second.orderScore - first.orderScore);
  return children;
}

function recordCutoff(context, action, player, depth, ply) {
  const current = context.killers[ply] ?? [];
  if (!current[0] || !sameAction(current[0], action)) {
    context.killers[ply] = [action, current[0]].filter(Boolean).slice(0, 2);
  }

  const key = actionKey(action, player);
  const previous = context.historyHeuristic.get(key) ?? 0;
  context.historyHeuristic.set(key, previous + depth * depth * 16);
}

/**
 * Searches a child on, unless reaching it is its third occurrence, which
 * draws. `repetitions` counts the positions that can still come round again.
 * Pieces are never removed, so those are the ones with as many pieces as the
 * board, and after a drop there are none but the child itself.
 */
function withRepetition(child, player, repetitions, callback) {
  const counts = child.action.type === ACTION_DROP ? new Map() : repetitions;
  const repetitionCount = incrementRepetition(counts, child.key);
  try {
    return repetitionCount >= 3 ? 0 : callback(otherPlayer(player), counts);
  } finally {
    decrementRepetition(counts, child.key);
  }
}

function quiescence(board, player, alpha, beta, ply, repetitions, context, remainingDepth) {
  visitNode(context);

  // immediateWinningActions() for both players, with the board turned once.
  const opponent = otherPlayer(player);
  if (immediateWinningDropActions(board, player, context.connect).length > 0) {
    return mateScoreForWinner(player, context.aiPlayer, ply);
  }
  const turned = transformLineOwners(board, context.connect);
  if (turned.includes(player)) return mateScoreForWinner(player, context.aiPlayer, ply);
  const opponentDrops = immediateWinningDropActions(board, opponent, context.connect).length;

  if ((opponentDrops === 0 && !turned.includes(opponent)) || remainingDepth <= 0) {
    return evaluateWithThreatCounts(
      board,
      context.connect,
      context.aiPlayer,
      player === context.aiPlayer ? 0 : opponentDrops,
      player === context.aiPlayer ? opponentDrops : 0,
    );
  }

  const children = makeChildren(board, player, context, null, ply);
  const defensiveChildren = [];

  for (const child of children) {
    const immediateScore = terminalScore(child.outcome, context.aiPlayer, ply);
    if (immediateScore !== null) {
      defensiveChildren.push({ child, immediateScore });
      continue;
    }

    if ((repetitions.get(child.key) ?? 0) + 1 >= 3) {
      defensiveChildren.push({ child, immediateScore: 0 });
      continue;
    }

    const nextOpponentWins = immediateWinningActions(
      child.result.board,
      opponent,
      context.connect,
      context.chaosMode,
    );
    if (nextOpponentWins.length === 0) defensiveChildren.push({ child, immediateScore: null });
  }

  if (defensiveChildren.length === 0) {
    return mateScoreForWinner(opponent, context.aiPlayer, ply + 1);
  }

  const maximizing = player === context.aiPlayer;
  let bestScore = maximizing ? -INF : INF;

  for (const { child, immediateScore } of defensiveChildren) {
    visitNode(context);
    const score = immediateScore ?? withRepetition(
      child,
      player,
      repetitions,
      (nextPlayer, counts) => quiescence(
        child.result.board,
        nextPlayer,
        alpha,
        beta,
        ply + 1,
        counts,
        context,
        remainingDepth - 1,
      ),
    );

    if (maximizing) {
      bestScore = Math.max(bestScore, score);
      alpha = Math.max(alpha, bestScore);
    } else {
      bestScore = Math.min(bestScore, score);
      beta = Math.min(beta, bestScore);
    }
    if (alpha >= beta) break;
  }

  return bestScore;
}

// Search depth tracks piece progress. A small number of transformations are extended;
// further transformations remain legal but consume an ordinary ply, keeping the tree finite.
function nextChaosDepths(action, dropDepth, transformDepth) {
  if (action.type === ACTION_DROP) {
    return { dropDepth: dropDepth - 1, transformDepth };
  }
  if (transformDepth > 0) {
    return { dropDepth, transformDepth: transformDepth - 1 };
  }
  return { dropDepth: dropDepth - 1, transformDepth: 0 };
}

/** `key` is the position's own (positionKey), as its parent worked it out. */
function minimax(
  board,
  key,
  player,
  dropDepth,
  transformDepth,
  alpha,
  beta,
  ply,
  repetitions,
  context,
) {
  if (dropDepth <= 0) {
    return quiescence(
      board,
      player,
      alpha,
      beta,
      ply,
      repetitions,
      context,
      context.quiescenceDepth,
    );
  }
  visitNode(context);

  const alphaOriginal = alpha;
  const betaOriginal = beta;
  const tableKey = context.useTranspositionTable
    ? chaosTableKey(key, repetitions, context)
    : null;
  const cached = tableKey ? context.transpositionTable.get(tableKey) : null;

  if (cached) {
    context.tableHits += 1;
    // Only a score that was searched just as deep, as far from the root,
    // stands in for the search: then the table saves time and never changes a
    // score. The two depths say how many flips and rotations the search may
    // still extend, and a won or lost score counts the plies from the root.
    if (cached.depth === dropDepth && cached.ply === ply) {
      if (cached.flag === 'exact') return cached.score;
      if (cached.flag === 'lower') alpha = Math.max(alpha, cached.score);
      if (cached.flag === 'upper') beta = Math.min(beta, cached.score);
      if (alpha >= beta) return cached.score;
    }
  }

  // The best action of a shallower search is the one to try first.
  const children = makeChildren(board, player, context, cached?.bestAction ?? null, ply);
  if (children.length === 0) return 0;

  const maximizing = player === context.aiPlayer;
  let bestScore = maximizing ? -INF : INF;
  let bestAction = children[0].action;

  for (const child of children) {
    visitNode(context);
    const nextDepths = nextChaosDepths(child.action, dropDepth, transformDepth);
    const immediateScore = terminalScore(child.outcome, context.aiPlayer, ply);
    const score = immediateScore ?? withRepetition(
      child,
      player,
      repetitions,
      (nextPlayer, counts) => minimax(
        child.result.board,
        child.key,
        nextPlayer,
        nextDepths.dropDepth,
        nextDepths.transformDepth,
        alpha,
        beta,
        ply + 1,
        counts,
        context,
      ),
    );

    if (improvesSearchChoice(
      score,
      bestScore,
      maximizing,
      child.action,
      bestAction,
      board,
    )) {
      bestScore = score;
      bestAction = child.action;
    }
    if (maximizing) alpha = Math.max(alpha, bestScore);
    else beta = Math.min(beta, bestScore);

    if (alpha >= beta) {
      recordCutoff(context, child.action, player, dropDepth, ply);
      break;
    }
  }

  if (tableKey) {
    let flag = 'exact';
    if (bestScore <= alphaOriginal) flag = 'upper';
    else if (bestScore >= betaOriginal) flag = 'lower';

    const existing = context.transpositionTable.get(tableKey);
    if (!existing || dropDepth >= existing.depth) {
      if (context.transpositionTable.size >= MAX_TABLE_ENTRIES) context.transpositionTable.clear();
      context.transpositionTable.set(tableKey, { depth: dropDepth, ply, score: bestScore, flag, bestAction });
    }
  }

  return bestScore;
}


function searchRoot(
  position,
  dropDepth,
  transformDepth,
  repetitions,
  context,
  preferredAction,
  alpha = -INF,
  beta = INF,
) {
  const children = makeChildren(position.board, position.currentPlayer, context, preferredAction, 0);
  if (children.length === 0) return { action: null, score: 0 };

  const maximizing = position.currentPlayer === context.aiPlayer;
  const alphaInitial = alpha;
  const betaInitial = beta;
  let bestAction = children[0].action;
  let bestScore = maximizing ? -INF : INF;

  for (const child of children) {
    visitNode(context);
    const nextDepths = nextChaosDepths(child.action, dropDepth, transformDepth);
    const immediateScore = terminalScore(child.outcome, context.aiPlayer, 0);
    // Searched with alpha (or beta) at bestScore, a worse child fails low (or
    // high) and can come back with exactly bestScore, a bound rather than its
    // value. A child that would win the tie on its action is searched one
    // point wider, so a returned bestScore is exact; scores are integers.
    // While the root itself fails low (or high) of the window it was given,
    // its result is thrown away and searched again, so no tie is worth it.
    const wins = (maximizing ? bestScore > alphaInitial : bestScore < betaInitial)
      && actionTieBreakScore(child.action, position.board)
        > actionTieBreakScore(bestAction, position.board);
    const childAlpha = wins && maximizing ? Math.min(alpha, bestScore - 1) : alpha;
    const childBeta = wins && !maximizing ? Math.max(beta, bestScore + 1) : beta;
    const score = immediateScore ?? withRepetition(
      child,
      position.currentPlayer,
      repetitions,
      (nextPlayer, counts) => minimax(
        child.result.board,
        child.key,
        nextPlayer,
        nextDepths.dropDepth,
        nextDepths.transformDepth,
        childAlpha,
        childBeta,
        1,
        counts,
        context,
      ),
    );

    if (improvesSearchChoice(
      score,
      bestScore,
      maximizing,
      child.action,
      bestAction,
      position.board,
    )) {
      bestScore = score;
      bestAction = child.action;
    }

    if (maximizing) alpha = Math.max(alpha, bestScore);
    else beta = Math.min(beta, bestScore);
    if (alpha >= beta) break;
  }

  return { action: bestAction, score: bestScore };
}

/** The AI's forced win within `maximumDepth`, or null. Win scores come only
 * from finished positions, with every reply tried. Asked for nothing but a
 * win, the search drops a move at its first good reply, which takes about
 * half the time of scoring the moves. It looks no deeper than Brutal's later
 * turns do, so they find the win again. */
function forcedChaosWin(position, maximumDepth, repetitions, context) {
  for (let depth = 1; depth <= maximumDepth; depth += 1) {
    const result = searchRoot(
      position, depth, context.chaosTransformBudget, repetitions, context, null, MATE_SCORE / 2, INF,
    );
    if (result.score > MATE_SCORE / 2) return { ...result, depth };
  }
  return null;
}


// Fallback mutable search for configurable classic boards. The board passed by the UI
// is cloned once; every search move is then made and unmade in a finally block.
function classicHeights(board) {
  const { cols } = boardDimensions(board);
  return Array.from({ length: cols }, (_, column) => getDropRow(board, column));
}

function playClassicDrop(board, heights, column, player) {
  const row = heights[column];
  if (row < 0) return -1;
  board[row][column] = player;
  heights[column] = row - 1;
  return row;
}

function undoClassicDrop(board, heights, column, row) {
  board[row][column] = EMPTY;
  heights[column] = row;
}

function classicWinningColumns(board, heights, player, connect) {
  const wins = [];
  for (let column = 0; column < heights.length; column += 1) {
    const row = heights[column];
    if (row < 0) continue;
    board[row][column] = player;
    const winsNow = hasWinFrom(board, row, column, player, connect);
    board[row][column] = EMPTY;
    if (winsNow) wins.push(column);
  }
  return wins;
}

function evaluateClassic(board, heights, connect, aiPlayer) {
  const opponent = otherPlayer(aiPlayer);
  const aiWinningDrops = classicWinningColumns(board, heights, aiPlayer, connect).length;
  const opponentWinningDrops = classicWinningColumns(board, heights, opponent, connect).length;
  return evaluateWithThreatCounts(
    board,
    connect,
    aiPlayer,
    aiWinningDrops,
    opponentWinningDrops,
  );
}

function classicColumnOrderScore(
  board,
  heights,
  column,
  player,
  context,
  preferredAction,
  opponentWinningColumns,
  ply,
) {
  const action = { type: ACTION_DROP, column };
  let score = centralityScore(column, heights.length);

  if (preferredAction && sameAction(action, preferredAction)) score += PREFERRED_MOVE_BONUS;
  if (opponentWinningColumns.has(column)) score += PREFERRED_MOVE_BONUS / 2;

  const killers = context.killers[ply] ?? [];
  if (killers[0] && sameAction(action, killers[0])) score += FIRST_KILLER_BONUS;
  else if (killers[1] && sameAction(action, killers[1])) score += SECOND_KILLER_BONUS;
  score += Math.min(100_000, context.historyHeuristic.get(actionKey(action, player)) ?? 0);

  const row = playClassicDrop(board, heights, column, player);
  if (row < 0) return -INF;
  try {
    if (hasWinFrom(board, row, column, player, context.connect)) return MATE_SCORE;
    if (ply <= 1) {
      let shape = evaluateShape(board, context.connect, context.aiPlayer);
      if (player !== context.aiPlayer) shape = -shape;
      score += shape;
    }
    return score;
  } finally {
    undoClassicDrop(board, heights, column, row);
  }
}

function orderedClassicColumns(board, heights, player, context, preferredAction = null, ply = 0) {
  const opponentWinningColumns = new Set(
    classicWinningColumns(board, heights, otherPlayer(player), context.connect),
  );
  const ordered = [];

  for (let column = 0; column < heights.length; column += 1) {
    if (heights[column] < 0) continue;
    ordered.push({
      column,
      score: classicColumnOrderScore(
        board,
        heights,
        column,
        player,
        context,
        preferredAction,
        opponentWinningColumns,
        ply,
      ),
    });
  }

  ordered.sort((first, second) => second.score - first.score);
  return ordered.map(({ column }) => column);
}

function classicQuiescence(
  board,
  heights,
  player,
  alpha,
  beta,
  ply,
  movesLeft,
  context,
  remainingDepth,
) {
  visitNode(context);

  const ownWins = classicWinningColumns(board, heights, player, context.connect);
  if (ownWins.length > 0) return mateScoreForWinner(player, context.aiPlayer, ply);

  const opponent = otherPlayer(player);
  const opponentWins = classicWinningColumns(board, heights, opponent, context.connect);
  if (opponentWins.length === 0 || remainingDepth <= 0) {
    return evaluateWithThreatCounts(
      board,
      context.connect,
      context.aiPlayer,
      player === context.aiPlayer ? ownWins.length : opponentWins.length,
      player === context.aiPlayer ? opponentWins.length : ownWins.length,
    );
  }

  const preferredAction = opponentWins.length === 1
    ? { type: ACTION_DROP, column: opponentWins[0] }
    : null;
  const columns = orderedClassicColumns(board, heights, player, context, preferredAction, ply);
  const maximizing = player === context.aiPlayer;
  let bestScore = maximizing ? -INF : INF;
  let foundDefence = false;

  for (const column of columns) {
    visitNode(context);
    const row = playClassicDrop(board, heights, column, player);
    if (row < 0) continue;

    let score = null;
    let isDefence = false;
    try {
      if (hasWinFrom(board, row, column, player, context.connect)) {
        score = mateScoreForWinner(player, context.aiPlayer, ply);
        isDefence = true;
      } else if (movesLeft <= 1) {
        score = 0;
        isDefence = true;
      } else {
        const remainingThreats = classicWinningColumns(
          board,
          heights,
          opponent,
          context.connect,
        );
        if (remainingThreats.length === 0) {
          isDefence = true;
          score = classicQuiescence(
            board,
            heights,
            opponent,
            alpha,
            beta,
            ply + 1,
            movesLeft - 1,
            context,
            remainingDepth - 1,
          );
        }
      }
    } finally {
      undoClassicDrop(board, heights, column, row);
    }

    if (!isDefence) continue;
    foundDefence = true;
    if (maximizing) {
      bestScore = Math.max(bestScore, score);
      alpha = Math.max(alpha, bestScore);
    } else {
      bestScore = Math.min(bestScore, score);
      beta = Math.min(beta, bestScore);
    }
    if (alpha >= beta) break;
  }

  if (!foundDefence) return mateScoreForWinner(opponent, context.aiPlayer, ply + 1);
  return bestScore;
}

function classicMinimax(
  board,
  heights,
  player,
  depth,
  alpha,
  beta,
  ply,
  movesLeft,
  context,
) {
  if (depth <= 0) {
    return classicQuiescence(
      board,
      heights,
      player,
      alpha,
      beta,
      ply,
      movesLeft,
      context,
      context.quiescenceDepth,
    );
  }
  visitNode(context);

  const alphaOriginal = alpha;
  const betaOriginal = beta;
  const tablePosition = canonicalTablePosition(board, player);
  const cached = context.transpositionTable.get(tablePosition.key);
  let preferredAction = null;

  if (cached) {
    context.tableHits += 1;
    preferredAction = tableActionToBoard(cached.bestAction, tablePosition);
    if (cached.depth >= depth) {
      if (cached.flag === 'exact') return cached.score;
      if (cached.flag === 'lower') alpha = Math.max(alpha, cached.score);
      if (cached.flag === 'upper') beta = Math.min(beta, cached.score);
      if (alpha >= beta) return cached.score;
    }
  }

  const columns = orderedClassicColumns(board, heights, player, context, preferredAction, ply);
  if (columns.length === 0) return 0;

  const maximizing = player === context.aiPlayer;
  let bestScore = maximizing ? -INF : INF;
  let bestColumn = columns[0];

  for (const column of columns) {
    visitNode(context);
    const row = playClassicDrop(board, heights, column, player);
    if (row < 0) continue;

    let score;
    try {
      if (hasWinFrom(board, row, column, player, context.connect)) {
        score = mateScoreForWinner(player, context.aiPlayer, ply);
      } else if (movesLeft <= 1) {
        score = 0;
      } else {
        score = classicMinimax(
          board,
          heights,
          otherPlayer(player),
          depth - 1,
          alpha,
          beta,
          ply + 1,
          movesLeft - 1,
          context,
        );
      }
    } finally {
      undoClassicDrop(board, heights, column, row);
    }

    if (maximizing) {
      if (score > bestScore) {
        bestScore = score;
        bestColumn = column;
      }
      alpha = Math.max(alpha, bestScore);
    } else {
      if (score < bestScore) {
        bestScore = score;
        bestColumn = column;
      }
      beta = Math.min(beta, bestScore);
    }

    if (alpha >= beta) {
      recordCutoff(context, { type: ACTION_DROP, column }, player, depth, ply);
      break;
    }
  }

  let flag = 'exact';
  if (bestScore <= alphaOriginal) flag = 'upper';
  else if (bestScore >= betaOriginal) flag = 'lower';

  const existing = context.transpositionTable.get(tablePosition.key);
  if (!existing || depth >= existing.depth) {
    if (context.transpositionTable.size >= MAX_TABLE_ENTRIES) context.transpositionTable.clear();
    context.transpositionTable.set(tablePosition.key, {
      depth,
      score: bestScore,
      flag,
      bestAction: boardActionToTable(
        { type: ACTION_DROP, column: bestColumn },
        tablePosition,
      ),
    });
  }

  return bestScore;
}

function classicSearchRoot(
  board,
  heights,
  player,
  depth,
  movesLeft,
  context,
  preferredAction,
  alpha = -INF,
  beta = INF,
) {
  const columns = orderedClassicColumns(board, heights, player, context, preferredAction, 0);
  if (columns.length === 0) return { action: null, score: 0 };

  const maximizing = player === context.aiPlayer;
  let bestAction = { type: ACTION_DROP, column: columns[0] };
  let bestScore = maximizing ? -INF : INF;

  for (const column of columns) {
    visitNode(context);
    const row = playClassicDrop(board, heights, column, player);
    if (row < 0) continue;

    let score;
    try {
      if (hasWinFrom(board, row, column, player, context.connect)) {
        score = mateScoreForWinner(player, context.aiPlayer, 0);
      } else if (movesLeft <= 1) {
        score = 0;
      } else {
        score = classicMinimax(
          board,
          heights,
          otherPlayer(player),
          depth - 1,
          alpha,
          beta,
          1,
          movesLeft - 1,
          context,
        );
      }
    } finally {
      undoClassicDrop(board, heights, column, row);
    }

    if ((maximizing && score > bestScore) || (!maximizing && score < bestScore)) {
      bestScore = score;
      bestAction = { type: ACTION_DROP, column };
    }

    if (maximizing) alpha = Math.max(alpha, bestScore);
    else beta = Math.min(beta, bestScore);
    if (alpha >= beta) break;
  }

  return { action: bestAction, score: bestScore };
}

function chooseClassicMove(position, options, defaults, aiPlayer, start) {
  const board = position.board.map((row) => [...row]);
  const heights = classicHeights(board);
  const movesLeft = emptyCellCount(board);
  const maximumDepth = Math.min(
    movesLeft,
    integerOption(
      options.maximumDepth,
      defaults.maximumDepth,
      1,
      board.length * board[0].length,
      'Maximum search depth',
    ),
  );
  const context = {
    aiPlayer,
    connect: position.connect,
    chaosMode: false,
    quiescenceDepth: integerOption(
      options.quiescenceDepth,
      defaults.quiescenceDepth,
      0,
      board.length * board[0].length,
      'Quiescence depth',
    ),
    nodes: 0,
    tableHits: 0,
    transpositionTable: new Map(),
    historyHeuristic: new Map(),
    killers: [],
  };

  let best = {
    action: chooseEasy(position, () => 0.5),
    score: evaluateClassic(board, heights, position.connect, aiPlayer),
    depth: 0,
  };
  let preferredAction = best.action;

  for (let depth = 1; depth <= maximumDepth; depth += 1) {
    const result = aspirationSearch(depth, best.score, (alpha, beta) => classicSearchRoot(
      board,
      heights,
      position.currentPlayer,
      depth,
      movesLeft,
      context,
      preferredAction,
      alpha,
      beta,
    ));

    if (result.action) {
      best = { ...result, depth };
      preferredAction = result.action;
      reportProgress(options.onIteration, {
        ...best,
        nodes: context.nodes,
        elapsedMs: now() - start,
        tableHits: context.tableHits,
        maximumDepth,
      });
    }
    if (Math.abs(result.score) >= MATE_SCORE - depth - 1) break;
  }

  return enforceTacticalSafety(position, {
    ...best,
    nodes: context.nodes,
    elapsedMs: now() - start,
    tableHits: context.tableHits,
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

function rootActionEndsRound(position, action) {
  if (!action) return true;
  const result = applyAction(position.board, action, position.currentPlayer);
  if (!result) return true;
  const outcome = actionOutcome(result, action, position.currentPlayer, position.connect);
  if (outcome.status !== 'playing') return true;
  const nextPlayer = otherPlayer(position.currentPlayer);
  const key = positionKey(result.board, nextPlayer, position.connect, position.chaosMode);
  const repetitions = copyRepetitionCounts(position.repetitionCounts);
  return (repetitions.get(key) ?? 0) + 1 >= 3;
}

function chooseCertifiedChaosPolicy(position, options, aiPlayer, start) {
  const policy = options.perfectChaosPolicy;
  if (!policy) return null;
  if (typeof policy.lookup !== 'function'
      || !Number.isInteger(policy.fromBoundary)
      || !Number.isInteger(policy.boundary)
      || !Number.isInteger(policy.entryCount)) {
    throw new TypeError('Perfect Chaos policy data is invalid.');
  }

  const entry = policy.lookup(position.board, position.currentPlayer, aiPlayer);
  if (!entry?.action) return null;
  const result = applyAction(position.board, entry.action, position.currentPlayer);
  if (!result) throw new Error('The certified Perfect Chaos policy returned an illegal action.');
  const safeActions = tacticallySafeActions(position);
  if (!safeActions.some((action) => sameAction(action, entry.action))) {
    throw new Error('The certified Perfect Chaos policy returned a tactically losing action.');
  }
  const outcome = actionOutcome(result, entry.action, position.currentPlayer, position.connect);
  let score = terminalScore(outcome, aiPlayer, 0);
  if (score === null) {
    const nextPlayer = otherPlayer(position.currentPlayer);
    const repetitionKey = positionKey(
      result.board,
      nextPlayer,
      position.connect,
      position.chaosMode,
    );
    const repetitions = copyRepetitionCounts(position.repetitionCounts);
    score = (repetitions.get(repetitionKey) ?? 0) + 1 >= 3
      ? 0
      : evaluateBoard(result.board, position.connect, aiPlayer);
  }
  const selected = {
    action: entry.action,
    score,
    depth: 0,
    nodes: 0,
    elapsedMs: now() - start,
    solved: false,
    solver: 'chaos-certified-prefix',
    certifiedFromPieces: policy.fromBoundary,
    certifiedThroughPieces: policy.boundary,
    strategyEntryCount: policy.entryCount,
  };
  reportProgress(options.onIteration, selected);
  return selected;
}

// Piece layers of this endgame whose exact graph overflowed its state cap.
// Transforms keep the piece count and a position reachable from an
// overflowing one shares most of its graph, so every AI move of such an
// endgame spent seconds and hundreds of MB overflowing again. A drop leads to
// a smaller layer, which is tried afresh, and a position outside the endgame
// - every new game starts there - forgets them all.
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

  // A win on the spot needs no graph: built first, one 6x7 endgame's graph
  // took 148,846 states, up to 4.7 s and 225 MB to find the drop this finds
  // at once. Drops come first, as preferImmediateWin has them.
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
  const certified = position.chaosMode
    ? chooseCertifiedChaosPolicy(position, options, aiPlayer, start)
    : null;

  const defaults = DIFFICULTY[difficulty] ?? DIFFICULTY.medium;
  if (!position.chaosMode) {
    return chooseClassicMove(position, options, defaults, aiPlayer, start);
  }

  const boardCells = position.board.length * position.board[0].length;
  const maximumDepth = integerOption(
    options.maximumDepth,
    defaults.chaosMaximumDepth,
    1,
    boardCells,
    'Maximum search depth',
  );
  // Of the round so far, only positions with as many pieces as the board can
  // come round again (withRepetition).
  const pieces = boardPieceCount(position.board);
  const repetitions = new Map([...copyRepetitionCounts(position.repetitionCounts)]
    .filter(([key]) => keyPieceCount(key) === pieces));
  const context = {
    aiPlayer,
    connect: position.connect,
    chaosMode: true,
    chaosTransformBudget: integerOption(
      options.chaosTransformBudget,
      defaults.chaosTransformBudget,
      0,
      boardCells,
      'Chaos transform budget',
    ),
    quiescenceDepth: integerOption(
      options.quiescenceDepth,
      defaults.quiescenceDepth,
      0,
      boardCells,
      'Quiescence depth',
    ),
    nodes: 0,
    tableHits: 0,
    useTranspositionTable: booleanSearchOption(
      options.useChaosTranspositionTable,
      true,
      'Chaos transposition-table option',
    ),
    transpositionTable: new Map(),
    repetitionStateIds: new Map(),
    nextRepetitionStateId: 0,
    historyHeuristic: new Map(),
    killers: [],
  };
  const withCounters = (result) => ({
    ...result,
    nodes: context.nodes,
    elapsedMs: now() - start,
    tableHits: context.tableHits,
  });

  if (certified) {
    // The certificate only promises not to lose, so a forced win comes first.
    // The search for one reports no progress: Move now plays the certified
    // move, which has been reported already. A win that starts with that move
    // keeps the round on the certificate.
    const win = pieces >= FORCED_WIN_PIECES
      ? forcedChaosWin(position, maximumDepth, repetitions, context)
      : null;
    return win && !sameAction(win.action, certified.action) ? withCounters(win) : certified;
  }

  let best = {
    action: chooseEasy(position, () => 0.5),
    score: evaluateBoard(position.board, position.connect, aiPlayer),
    depth: 0,
  };
  let preferredAction = best.action;

  for (let depth = 1; depth <= maximumDepth; depth += 1) {
    const result = aspirationSearch(depth, best.score, (alpha, beta) => searchRoot(
      position,
      depth,
      context.chaosTransformBudget,
      repetitions,
      context,
      preferredAction,
      alpha,
      beta,
    ));

    if (result.action) {
      best = { ...result, depth };
      preferredAction = result.action;
      reportProgress(options.onIteration, {
        ...best,
        nodes: context.nodes,
        elapsedMs: now() - start,
        tableHits: context.tableHits,
        maximumDepth,
      });
    }
    if (Math.abs(result.score) >= MATE_SCORE - depth - 1) break;
  }

  // A proven result needs no deeper look, won or lost: mate scores come only
  // from terminal positions, and a deeper tree keeps the forcing line, so it
  // cannot change the result. On a lost position it cost two to nine times
  // the whole search, at most to swap the loss for another just as fast.
  if (isTransformAction(best.action)
      && Math.abs(best.score) < MATE_SCORE / 2
      && !rootActionEndsRound(position, best.action)
      && maximumDepth < boardCells) {
    const verificationDepth = maximumDepth + 1;
    const result = aspirationSearch(verificationDepth, best.score, (alpha, beta) => searchRoot(
      position,
      verificationDepth,
      context.chaosTransformBudget,
      repetitions,
      context,
      best.action,
      alpha,
      beta,
    ));
    if (result.action) {
      best = { ...result, depth: verificationDepth, transformVerification: true };
      reportProgress(options.onIteration, {
        ...best,
        nodes: context.nodes,
        elapsedMs: now() - start,
        tableHits: context.tableHits,
        maximumDepth,
      });
    }
  }

  return enforceTacticalSafety(position, withCounters(best));
}
