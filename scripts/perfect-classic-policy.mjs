#!/usr/bin/env node
// The release gate's independent replay of classic policies, and its
// verify-reference command. Policies are decoded by the page's own
// src/perfect-classic-format.js. Generation, the small native references and
// merge-manifests are in scripts/perfect-classic-policy-generator.mjs.
import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';

import { integerOption, parseArguments as parseCommand } from './cli-options.mjs';
import { isEntryPoint } from './entry-point.mjs';
import {
  PERFECT_CLASSIC_ROLE_FIRST,
  decodePerfectClassicRecords,
  moveMaskColumn,
} from '../src/perfect-classic-format.js';

// A catalog names its policies as plain files beside the manifest; anything
// else could make the replay read bytes from outside the catalog.
const POLICY_FILE = /^\.\/[A-Za-z0-9][A-Za-z0-9._-]*\.bin$/;
const AI_TURN_BIT = 1n << 63n;
const WIN = 1;
const DRAW = 0;
const LOSS = -1;

// The options verify-reference reads. Anything else is refused rather than
// ignored: `verify-reference --refrence candidate.json` used to verify some
// other --reference and exit 0.
const COMMAND_OPTIONS = Object.freeze({
  'verify-reference': ['reference', 'verify_table_bits', 'maximum_verify_nodes'],
});

export function parseArguments(argv) {
  return parseCommand(argv, COMMAND_OPTIONS, {
    usage: 'Usage: node scripts/perfect-classic-policy.mjs verify-reference --reference <manifest.json> '
      + '[--verify-table-bits N] [--maximum-verify-nodes N]\n'
      + 'generate, verify and merge-manifests are in scripts/perfect-classic-policy-generator.mjs.',
  });
}

export function createGeometry(rows, columns, connect) {
  const stride = rows + 1;
  const columnBits = (1n << BigInt(rows)) - 1n;
  const columnWithSentinel = (1n << BigInt(stride)) - 1n;
  const bottomMasks = Array.from(
    { length: columns },
    (_, column) => 1n << BigInt(column * stride),
  );
  const columnMasks = bottomMasks.map((bottom) => bottom * columnBits);
  const bottomMask = bottomMasks.reduce((mask, bit) => mask | bit, 0n);
  const boardMask = bottomMask * columnBits;
  const centre = (columns - 1) / 2;
  const columnOrder = Array.from({ length: columns }, (_, column) => column)
    .sort((first, second) => (
      Math.abs(first - centre) - Math.abs(second - centre) || first - second
    ));
  return {
    rows,
    columns,
    connect,
    stride,
    cellCount: rows * columns,
    columnWithSentinel,
    bottomMasks,
    columnMasks,
    bottomMask,
    boardMask,
    columnOrder,
    directions: [1, stride - 1, stride, stride + 1],
  };
}

function possibleMoves(geometry, mask) {
  return (mask + geometry.bottomMask) & geometry.boardMask;
}

function moveForColumn(geometry, mask, column) {
  if (!Number.isInteger(column) || column < 0 || column >= geometry.columns) return 0n;
  return (mask + geometry.bottomMasks[column]) & geometry.columnMasks[column];
}

function play(position, move) {
  return {
    current: position.current ^ position.mask,
    mask: position.mask | move,
    moves: position.moves + 1,
  };
}

function hasAlignment(geometry, bits) {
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

function mirrorBits(geometry, bits) {
  let mirrored = 0n;
  for (let column = 0; column < geometry.columns; column += 1) {
    const group = (bits >> BigInt(column * geometry.stride)) & geometry.columnWithSentinel;
    mirrored |= group << BigInt((geometry.columns - 1 - column) * geometry.stride);
  }
  return mirrored;
}

function canonicalize(geometry, position) {
  const normal = position.current + position.mask;
  const mirroredCurrent = mirrorBits(geometry, position.current);
  const mirroredMask = mirrorBits(geometry, position.mask);
  const mirrored = mirroredCurrent + mirroredMask;
  return normal <= mirrored
    ? { position, key: normal }
    : {
      position: { current: mirroredCurrent, mask: mirroredMask, moves: position.moves },
      key: mirrored,
    };
}

function immediateWinningMoves(geometry, position, pieces = position.current) {
  const possible = possibleMoves(geometry, position.mask);
  let winning = 0n;
  for (const column of geometry.columnOrder) {
    const move = moveForColumn(geometry, position.mask, column);
    if ((possible & move) !== 0n && hasAlignment(geometry, pieces | move)) winning |= move;
  }
  return winning;
}

function nonLosingMoves(geometry, position) {
  let possible = possibleMoves(geometry, position.mask);
  const opponent = position.current ^ position.mask;
  const opponentWins = immediateWinningMoves(geometry, position, opponent);
  if (opponentWins !== 0n) {
    if ((opponentWins & (opponentWins - 1n)) !== 0n) return 0n;
    possible = opponentWins;
  }

  let safe = 0n;
  for (const column of geometry.columnOrder) {
    const move = moveForColumn(geometry, position.mask, column);
    if ((possible & move) === 0n) continue;
    if (hasAlignment(geometry, position.current | move)) {
      safe |= move;
      continue;
    }
    const child = play(position, move);
    if (immediateWinningMoves(geometry, child) === 0n) safe |= move;
  }
  return safe;
}

/**
 * Independently re-solves policy handoff states with a fixed-size direct-mapped
 * table. Replacement collisions can cost work but cannot produce false hits,
 * so memory use is deterministic and an unfinished search fails closed.
 *
 * It has a board of its own: a byte for each column, bottom cell in the lowest
 * bit, four columns in each of two 32-bit numbers. Seven rows and the bit a
 * full column carries into just fit. The walk below keeps its positions in
 * BigInt, which is plainer and fast enough for them; here, where nearly all of
 * the time goes, that took 25 times as long, three hours for the largest
 * policy. The functions close over plain constants for the same reason.
 */
export function createExactSolver(geometry, { maximumNodes = Infinity, tableBits = 22 } = {}) {
  const { rows, columns, connect, cellCount } = geometry;
  if (rows > 7 || columns > 8 || connect < 2) {
    throw new RangeError('Independent verification takes up to seven rows, eight columns and lines of two or more.');
  }
  if (!Number.isInteger(tableBits) || tableBits < 8 || tableBits > 25) {
    throw new RangeError('Independent verification table bits must be from 8 through 25.');
  }
  const indexMask = 2 ** tableBits - 1;
  const lowKeys = new Int32Array(indexMask + 1);
  const highKeys = new Int32Array(indexMask + 1);
  // 0 for an empty entry. Bits 0-1 hold the lower bound plus one, bit 2 says it
  // is known; bits 3-4 and bit 5 say the same of the upper bound.
  const bounds = new Uint8Array(indexMask + 1);
  const counts = { nodes: 0, hits: 0, stores: 0, collisions: 0, tableBits };

  let lowBottom = 0;
  let highBottom = 0;
  for (let column = 0; column < columns; column += 1) {
    if (column < 4) lowBottom |= 1 << (8 * column);
    else highBottom |= 1 << (8 * (column - 4));
  }
  const lowBoard = Math.imul(lowBottom, 2 ** rows - 1);
  const highBoard = Math.imul(highBottom, 2 ** rows - 1);
  // How far a mirrored board has to come down: its columns are the last of eight.
  const mirrorShift = 8 * (8 - columns);

  // The next stone of a line is up the column, or in the next column one row
  // down, level or one row up: 1, 7, 8 or 9 bits on. Each step takes a run to
  // one at most twice as long, so two of them find four stones.
  const steps = [];
  for (let length = 1; length < connect; length += steps.at(-1)) steps.push(Math.min(length, connect - length));
  const shifts = Int32Array.from([1, 7, 8, 9].flatMap((next) => steps.map((step) => next * step)));
  const stepCount = steps.length;

  function hasLine(low, high) {
    for (let from = 0; from < shifts.length; from += stepCount) {
      let runLow = low;
      let runHigh = high;
      for (let at = from; at < from + stepCount; at += 1) {
        const by = shifts[at];
        runLow &= (runLow >>> by) | (runHigh << (32 - by));
        runHigh &= runHigh >>> by;
      }
      if ((runLow | runHigh) !== 0) return true;
    }
    return false;
  }

  // The columns, one bit each, where a drop completes a line of these stones.
  function winningColumns(lowMask, highMask, lowStones, highStones) {
    const lowMoves = (lowMask + lowBottom) & lowBoard;
    const highMoves = (highMask + highBottom) & highBoard;
    let winning = 0;
    for (let column = 0; column < columns; column += 1) {
      const low = column < 4 ? lowMoves & (255 << (8 * column)) : 0;
      const high = column < 4 ? 0 : highMoves & (255 << (8 * (column - 4)));
      if ((low | high) !== 0 && hasLine(lowStones | low, highStones | high)) winning |= 1 << column;
    }
    return winning;
  }

  const reverseBytes = (word) => (
    (word >>> 24) | ((word >>> 8) & 0xff00) | ((word << 8) & 0xff0000) | (word << 24));
  // The two halves of a mirrored board: its eight bytes in reverse, moved down
  // past the columns the board does not have.
  function mirrorLow(low, high) {
    if (mirrorShift >= 32) return (reverseBytes(low) >>> (mirrorShift - 32)) | 0;
    if (mirrorShift === 0) return reverseBytes(high);
    return (reverseBytes(high) >>> mirrorShift) | (reverseBytes(low) << (32 - mirrorShift));
  }
  const mirrorHigh = (low) => (mirrorShift >= 32 ? 0 : (reverseBytes(low) >>> mirrorShift) | 0);

  // Which drop is tried first changes no value, only how soon it is found. What
  // decided one position often decides others, so each player has a score for
  // every cell, and the highest is tried first: the drop that decides takes a
  // point from each one tried before it. Over the whole catalog that halves the
  // positions searched; counting the decisions alone does not help at all.
  const scores = [new Float64Array(64), new Float64Array(64)];
  // The cell a drop fills, as the number of its bit in the two halves.
  const cellOf = (column, lowMoves, highMoves) => (column < 4
    ? 31 - Math.clz32(lowMoves & (255 << (8 * column)))
    : 63 - Math.clz32(highMoves & (255 << (8 * (column - 4)))));

  // Of some columns, the one whose drop has the highest score.
  function bestColumn(some, own, lowMoves, highMoves) {
    let best = 0;
    let highest = -Infinity;
    for (let column = 0; column < columns; column += 1) {
      if ((some & (1 << column)) === 0) continue;
      const score = own[cellOf(column, lowMoves, highMoves)];
      if (score > highest) {
        highest = score;
        best = column;
      }
    }
    return best;
  }

  function visit() {
    counts.nodes += 1;
    if (counts.nodes > maximumNodes) {
      const error = new RangeError('Independent classic policy replay exceeded its node limit.');
      error.code = 'CLASSIC_POLICY_VERIFY_NODE_LIMIT';
      error.nodes = counts.nodes;
      throw error;
    }
  }

  // Keeps a lower bound (`at` 0) or an upper one (3) that says more than the
  // entry's own. Another position's entry gives way.
  function store(index, lowKey, highKey, score, at) {
    if (lowKeys[index] !== lowKey || highKeys[index] !== highKey) {
      if (bounds[index] !== 0) counts.collisions += 1;
      bounds[index] = 0;
      lowKeys[index] = lowKey;
      highKeys[index] = highKey;
    }
    const known = bounds[index];
    if ((known & (4 << at)) !== 0) {
      const stored = ((known >> at) & 3) - 1;
      if (at === 0 ? score <= stored : score >= stored) return;
    }
    bounds[index] = (known & ~(7 << at)) | ((4 | (score + 1)) << at);
    counts.stores += 1;
  }

  function search(lowStones, highStones, lowMask, highMask, moves, alpha, beta) {
    visit();
    // Stones and mask add up to a key no other position has, each column's sum
    // staying within its byte. Of a position and its mirror image the one with
    // the smaller key is searched.
    let lowKey = (lowStones + lowMask) | 0;
    let highKey = (highStones + highMask) | 0;
    const lowMirror = mirrorLow(lowKey, highKey);
    const highMirror = mirrorHigh(lowKey);
    if ((highMirror >>> 0) < (highKey >>> 0)
        || (highMirror === highKey && (lowMirror >>> 0) < (lowKey >>> 0))) {
      lowKey = lowMirror;
      highKey = highMirror;
      const mirroredMask = mirrorLow(lowMask, highMask);
      highMask = mirrorHigh(lowMask);
      lowMask = mirroredMask;
      lowStones = (lowKey - lowMask) | 0;
      highStones = (highKey - highMask) | 0;
    }

    const lowMoves = (lowMask + lowBottom) & lowBoard;
    const highMoves = (highMask + highBottom) & highBoard;
    if ((lowMoves | highMoves) === 0) return DRAW;
    if (winningColumns(lowMask, highMask, lowStones, highStones) !== 0) return WIN;

    // A move is safe if the opponent cannot win after it. It has to take the
    // cell they threaten now, if there is one - no move takes two - and as it
    // leaves their stones alone, the only cell it can add to that is the one
    // on top of its own.
    const lowOther = lowStones ^ lowMask;
    const highOther = highStones ^ highMask;
    const threats = winningColumns(lowMask, highMask, lowOther, highOther);
    let safe = 0;
    for (let column = 0; column < columns; column += 1) {
      if (threats !== 0 && threats !== (1 << column)) continue;
      const low = column < 4 ? lowMoves & (255 << (8 * column)) : 0;
      const high = column < 4 ? 0 : highMoves & (255 << (8 * (column - 4)));
      if ((low | high) !== 0
          && !hasLine(lowOther | ((low << 1) & lowBoard), highOther | ((high << 1) & highBoard))) safe |= 1 << column;
    }
    if (safe === 0) return LOSS;
    if (moves >= cellCount - 2) return DRAW;

    // The low bits of key ^ key >> 23 ^ key >> 41.
    const index = (lowKey ^ ((lowKey >>> 23) | (highKey << 9)) ^ (highKey >>> 9)) & indexMask;
    const known = lowKeys[index] === lowKey && highKeys[index] === highKey ? bounds[index] : 0;
    if (known !== 0) {
      counts.hits += 1;
      const lower = (known & 4) === 0 ? -2 : (known & 3) - 1;
      const upper = (known & 32) === 0 ? 2 : ((known >> 3) & 3) - 1;
      if (lower >= beta) return lower;
      if (upper <= alpha) return upper;
      if (lower > alpha) alpha = lower;
      if (upper < beta) beta = upper;
      if (alpha >= beta) return alpha;
    }

    const own = scores[moves & 1];
    let left = safe;
    while (left !== 0) {
      const column = bestColumn(left, own, lowMoves, highMoves);
      const low = column < 4 ? lowMoves & (255 << (8 * column)) : 0;
      const high = column < 4 ? 0 : highMoves & (255 << (8 * (column - 4)));
      // `| 0` keeps a draw 0 rather than -0.
      const value = -search(lowOther, highOther, lowMask | low, highMask | high, moves + 1, -beta, -alpha) | 0;
      if (value >= beta) {
        // `tried` holds the columns tried before this one, a bit for each.
        for (let tried = safe ^ left; tried !== 0; tried &= tried - 1) {
          own[cellOf(31 - Math.clz32(tried & -tried), lowMoves, highMoves)] -= 1;
          own[cellOf(column, lowMoves, highMoves)] += 1;
        }
        store(index, lowKey, highKey, value, 0);
        return value;
      }
      if (value > alpha) alpha = value;
      left ^= 1 << column;
    }
    store(index, lowKey, highKey, alpha, 3);
    return alpha;
  }

  // One of the walk's bit sets as the two halves.
  function halves(bits) {
    const words = [0, 0];
    for (let column = 0; column < columns; column += 1) {
      const cells = Number((bits >> BigInt(column * geometry.stride)) & geometry.columnWithSentinel);
      words[column < 4 ? 0 : 1] |= cells << (8 * (column % 4));
    }
    return words;
  }

  /** The exact value, for the player to move, of a position of the walk. */
  function solve(position) {
    const [lowStones, highStones] = halves(position.current);
    const [lowMask, highMask] = halves(position.mask);
    let minimum = LOSS;
    let maximum = WIN;
    while (minimum < maximum) {
      const middle = minimum + Math.floor((maximum - minimum) / 2);
      const value = search(lowStones, highStones, lowMask, highMask, position.moves, middle, middle + 1);
      if (value <= middle) maximum = value;
      else minimum = value;
    }
    return minimum;
  }

  return { solve, counts };
}

export function replayPerfectClassicPolicy(policy, options = {}) {
  const geometry = createGeometry(policy.rows, policy.columns, policy.connect);
  const exact = createExactSolver(geometry, {
    maximumNodes: options.maximumExactNodes ?? Infinity,
    tableBits: options.exactTableBits ?? 22,
  });
  const usedPolicy = new Set();
  const values = new Map();
  const visiting = new Set();
  let closureStates = 0;
  let handoffStates = 0;
  let terminalAiWins = 0;
  let terminalAiLosses = 0;
  let terminalDraws = 0;

  const evaluate = (rawPosition, aiTurn) => {
    const canonical = canonicalize(geometry, rawPosition);
    const stateKey = canonical.key | (aiTurn ? AI_TURN_BIT : 0n);
    const cached = values.get(stateKey);
    if (cached !== undefined) return cached;
    if (visiting.has(stateKey)) throw new Error('Classic policy closure unexpectedly contains a cycle.');
    visiting.add(stateKey);
    closureStates += 1;
    const position = canonical.position;
    const remaining = geometry.cellCount - position.moves;
    let value;

    if (aiTurn && remaining <= policy.handoffRemaining) {
      handoffStates += 1;
      value = exact.solve(position);
    } else if (aiTurn) {
      const record = policy.lookupKey(canonical.key);
      if (!record) {
        throw new Error(`Perfect classic policy is missing reachable key ${canonical.key}.`);
      }
      usedPolicy.add(canonical.key);
      const column = moveMaskColumn(record.moveMask, geometry.columns);
      const move = moveForColumn(geometry, position.mask, column);
      if (move === 0n) throw new Error('Perfect classic policy selects an illegal move.');
      if (hasAlignment(geometry, position.current | move)) {
        terminalAiWins += 1;
        value = WIN;
      } else {
        const child = play(position, move);
        if (possibleMoves(geometry, child.mask) === 0n) {
          terminalDraws += 1;
          value = DRAW;
        } else value = evaluate(child, false);
      }
      if (record.outcome !== value) {
        throw new Error(
          `Perfect classic policy outcome mismatch at key ${canonical.key}: `
          + `${record.outcome} instead of ${value}.`,
        );
      }
    } else {
      const possible = possibleMoves(geometry, position.mask);
      if (possible === 0n) {
        terminalDraws += 1;
        value = DRAW;
      } else {
        value = WIN;
        for (const column of geometry.columnOrder) {
          const move = moveForColumn(geometry, position.mask, column);
          if ((possible & move) === 0n) continue;
          let candidate;
          if (hasAlignment(geometry, position.current | move)) {
            terminalAiLosses += 1;
            candidate = LOSS;
          } else {
            const child = play(position, move);
            if (possibleMoves(geometry, child.mask) === 0n) {
              terminalDraws += 1;
              candidate = DRAW;
            } else candidate = evaluate(child, true);
          }
          if (candidate < value) value = candidate;
          // Continue through every legal opponent action so the replay \
          // validates the complete generated closure even after a loss is found.
        }
      }
    }

    visiting.delete(stateKey);
    values.set(stateKey, value);
    return value;
  };

  const rootValue = evaluate(
    { current: 0n, mask: 0n, moves: 0 },
    policy.role === PERFECT_CLASSIC_ROLE_FIRST,
  );
  if (rootValue !== policy.rootValue) {
    throw new Error(
      `Perfect classic policy root value mismatch: ${rootValue} instead of ${policy.rootValue}.`,
    );
  }
  if (usedPolicy.size !== policy.entryCount) {
    throw new Error(
      `Perfect classic policy has ${policy.entryCount - usedPolicy.size} unreachable record(s).`,
    );
  }
  if (closureStates !== policy.closureStates) {
    throw new Error(
      `Perfect classic policy closure mismatch: ${closureStates} instead of ${policy.closureStates}.`,
    );
  }
  return {
    format: 'connect4-perfect-classic-policy-replay-v1',
    rows: policy.rows,
    columns: policy.columns,
    connect: policy.connect,
    role: policy.role,
    handoffRemaining: policy.handoffRemaining,
    rootValue,
    entryCount: policy.entryCount,
    closureStates,
    handoffStates,
    terminalAiWins,
    terminalAiLosses,
    terminalDraws,
    exactNodes: exact.counts.nodes,
    exactTableHits: exact.counts.hits,
    exactTableStores: exact.counts.stores,
    exactTableCollisions: exact.counts.collisions,
    exactTableBits: exact.counts.tableBits,
  };
}

async function verifyPolicyManifest(path, options = {}) {
  const manifestPath = resolve(path);
  const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
  if (manifest?.format !== 'connect4-perfect-classic-manifest-v1'
      || !Array.isArray(manifest.policies)) {
    throw new Error('Perfect classic policy manifest format is invalid.');
  }
  // An empty catalog would pass without replaying anything.
  if (manifest.policies.length === 0) {
    throw new Error('Perfect classic policy manifest lists no policies.');
  }
  const directory = dirname(manifestPath);
  const maximumExactNodes = options.maximum_verify_nodes === undefined
    ? Infinity
    : integerOption(
      options.maximum_verify_nodes,
      0,
      'maximum-verify-nodes',
      1,
      Number.MAX_SAFE_INTEGER,
    );
  const verifyTableBits = integerOption(
    options.verify_table_bits,
    22,
    'verify-table-bits',
    8,
    25,
  );
  const replay = [];
  const identities = new Set();
  for (const entry of manifest.policies) {
    const identity = `${entry?.rows}x${entry?.columns}:c${entry?.connect}:r${entry?.role}`;
    if (identities.has(identity)) throw new Error(`Duplicate perfect classic policy ${identity}.`);
    identities.add(identity);
    if (typeof entry.file !== 'string' || !POLICY_FILE.test(entry.file)) {
      throw new Error(`Perfect classic policy ${identity} must name a ./<name>.bin file beside its manifest.`);
    }
    // One read serves both the digest and the decoder, so the bytes replayed
    // are exactly the bytes hashed even if the file changes underneath.
    const bytes = await readFile(join(directory, entry.file));
    const sha256 = createHash('sha256').update(bytes).digest('hex');
    if (bytes.length !== entry.bytes || sha256 !== entry.sha256) {
      throw new Error(`Perfect classic policy hash mismatch for ${entry.file}.`);
    }
    const policy = decodePerfectClassicRecords(bytes, entry);
    if (policy.handoffRemaining !== entry.handoffRemaining
        || policy.rootValue !== entry.rootValue
        || policy.entryCount !== entry.entryCount
        || policy.closureStates !== entry.closureStates) {
      throw new Error(`Perfect classic policy metadata mismatch for ${entry.file}.`);
    }
    replay.push(replayPerfectClassicPolicy(policy, {
      maximumExactNodes,
      exactTableBits: verifyTableBits,
    }));
  }
  return { manifestPath, replay };
}

async function main() {
  const options = parseArguments(process.argv.slice(2));
  if (!options.reference || options.reference === true) throw new RangeError('--reference is required.');
  const verified = await verifyPolicyManifest(options.reference, options);
  process.stdout.write(`${JSON.stringify(verified, null, 2)}\n`);
}

// Tests and the generator import the replay; only a direct run verifies.
if (isEntryPoint(import.meta.url)) await main();
