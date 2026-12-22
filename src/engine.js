export const EMPTY = 0;
export const RED = 1;
export const YELLOW = 2;

export const ACTION_DROP = 'drop';
export const ACTION_FLIP = 'flip';
export const ACTION_ROTATE_CW = 'rotateCW';
export const ACTION_ROTATE_CCW = 'rotateCCW';

/** The three moves of Chaos besides a drop, as frozen actions, in the order
 * transformLineOwners() answers for them. */
export const TRANSFORMS = Object.freeze([ACTION_FLIP, ACTION_ROTATE_CW, ACTION_ROTATE_CCW]
  .map((type) => Object.freeze({ type })));

const DIRECTIONS = Object.freeze([
  [0, 1],
  [1, 0],
  [1, 1],
  [1, -1],
]);

function isPlayer(player) {
  return player === RED || player === YELLOW;
}

export function otherPlayer(player) {
  if (player === RED) return YELLOW;
  if (player === YELLOW) return RED;
  throw new RangeError('Player must be Red or Yellow.');
}

function clampInteger(value, minimum, maximum, fallback = minimum) {
  const parsed = Number.parseInt(String(value), 10);
  const safeValue = Number.isFinite(parsed) ? parsed : fallback;
  return Math.max(minimum, Math.min(maximum, safeValue));
}

export function supportsPerfectClassicConfig(rows, cols, connect, chaosMode = false) {
  return chaosMode !== true
    && connect === 4
    && Number.isInteger(rows)
    && Number.isInteger(cols)
    && rows >= 4
    && rows <= 7
    && cols >= 4
    && cols <= 7
    && !(rows === 7 && cols === 7);      // no 7x7 policy is shipped
}

// Chaos Mode boards with a committed complete solution, listed by the shape a
// round starts from. A rotation transposes the board, so a certificate covers
// both orientations of its orbit and either one is recognised here.
const SOLVED_CHAOS_CONFIGS = Object.freeze([
  Object.freeze({ rows: 4, cols: 4, connect: 4 }),
  Object.freeze({ rows: 4, cols: 4, connect: 3 }),
  Object.freeze({ rows: 4, cols: 5, connect: 4 }),
  Object.freeze({ rows: 4, cols: 5, connect: 3 }),
  Object.freeze({ rows: 5, cols: 5, connect: 4 }),
  Object.freeze({ rows: 4, cols: 6, connect: 4 }),
  Object.freeze({ rows: 4, cols: 5, connect: 5 }),
  Object.freeze({ rows: 5, cols: 5, connect: 3 }),
  Object.freeze({ rows: 4, cols: 6, connect: 3 }),
  Object.freeze({ rows: 4, cols: 7, connect: 3 }),
  Object.freeze({ rows: 5, cols: 6, connect: 3 }),
]);

export function supportsPerfectChaosConfig(rows, cols, connect, chaosMode = false) {
  return chaosMode === true
    && SOLVED_CHAOS_CONFIGS.some((entry) => (
      entry.connect === connect
      && ((entry.rows === rows && entry.cols === cols)
        || (entry.rows === cols && entry.cols === rows))
    ));
}

/**
 * Whether a round may start on this shape with Perfect play. A certificate
 * covers the positions reachable from its own empty board. That takes in the
 * board on its side during a round, and the empty one too when the AI is to
 * move there: its opponent may open by rotating. No certificate has the
 * empty board on its side with the opponent to move, so a round that starts
 * there is covered in one role only, and is not offered.
 */
export function supportsPerfectChaosStart(rows, cols, connect, chaosMode = false) {
  return chaosMode === true
    && SOLVED_CHAOS_CONFIGS.some((entry) => (
      entry.connect === connect && entry.rows === rows && entry.cols === cols
    ));
}

export function supportsPerfectConfig(rows, cols, connect, chaosMode = false) {
  return supportsPerfectClassicConfig(rows, cols, connect, chaosMode)
    || supportsPerfectChaosStart(rows, cols, connect, chaosMode);
}

export function normalizeConfig(config = {}) {
  const rows = clampInteger(config.rows, 4, 10, 6);
  const cols = clampInteger(config.cols, 4, 10, 7);
  const maximumConnect = Math.min(5, Math.max(rows, cols));
  const connect = clampInteger(config.connect, 3, maximumConnect, 4);
  const chaosMode = Boolean(config.chaosMode);
  let opponent = ['human', 'easy', 'medium', 'hard', 'brutal', 'perfect', 'neural'].includes(config.opponent)
    ? config.opponent
    : 'medium';
  if (opponent === 'perfect'
      && !supportsPerfectConfig(rows, cols, connect, chaosMode)) {
    opponent = 'brutal';
  }

  return {
    rows,
    cols,
    connect,
    opponent,
    startingPlayer: Number(config.startingPlayer) === YELLOW ? YELLOW : RED,
    chaosMode,
  };
}

export function createBoard(rows, cols) {
  if (!Number.isInteger(rows) || !Number.isInteger(cols) || rows < 1 || cols < 1) {
    throw new RangeError('Board dimensions must be positive integers.');
  }
  return Array.from({ length: rows }, () => Array(cols).fill(EMPTY));
}

export function cloneBoard(board) {
  return board.map((row) => [...row]);
}

export function boardDimensions(board) {
  return {
    rows: board.length,
    cols: board[0]?.length ?? 0,
  };
}

export function boardToString(board) {
  return board.map((row) => row.join('')).join('/');
}

export function positionKey(board, currentPlayer, connect, chaosMode = false) {
  const { rows, cols } = boardDimensions(board);
  return `${currentPlayer}:${rows}x${cols}:c${connect}:h${chaosMode ? 1 : 0}:${boardToString(board)}`;
}

export function getDropRow(board, column) {
  const { rows, cols } = boardDimensions(board);
  if (!Number.isInteger(column) || column < 0 || column >= cols) return -1;

  for (let row = rows - 1; row >= 0; row -= 1) {
    if (board[row][column] === EMPTY) return row;
  }
  return -1;
}

export function canDrop(board, column) {
  return getDropRow(board, column) >= 0;
}

function legalDropColumns(board) {
  const { cols } = boardDimensions(board);
  const columns = [];
  for (let column = 0; column < cols; column += 1) {
    if (canDrop(board, column)) columns.push(column);
  }
  return columns;
}

export function isBoardFull(board) {
  return board.every((row) => row.every((cell) => cell !== EMPTY));
}

// A flip and a rotation stack each new column from the bottom, in the order in
// which its pieces reach it: that is the turned board after gravity, without
// the two copies it takes to turn first and let the pieces fall afterwards.
// The searches turn a board several times for every position they look at.

/** The board turned upside down, its pieces fallen. */
export function flipBoard(board) {
  const { rows, cols } = boardDimensions(board);
  const flipped = createBoard(rows, cols);
  for (let column = 0; column < cols; column += 1) {
    let bottom = rows - 1;
    for (let row = 0; row < rows; row += 1) {         // the top row lands first
      const cell = board[row][column];
      if (cell === EMPTY) continue;
      flipped[bottom][column] = cell;
      bottom -= 1;
    }
  }
  return flipped;
}

/** The board after a quarter turn, clockwise (1) or counter-clockwise (-1), its
 * pieces fallen: rows become columns. */
export function rotateBoard(board, direction) {
  if (direction !== 1 && direction !== -1) {
    throw new RangeError('Rotation direction must be 1 (clockwise) or -1 (counter-clockwise).');
  }

  const { rows, cols } = boardDimensions(board);
  const rotated = createBoard(cols, rows);
  for (let row = 0; row < rows; row += 1) {
    // Clockwise, the top row becomes the last column and each row's right end
    // the bottom; counter-clockwise, the first column and its left end.
    const target = direction === 1 ? rows - 1 - row : row;
    const lowest = direction === 1 ? cols - 1 : 0;
    let bottom = cols - 1;
    for (let step = 0; step < cols; step += 1) {
      const cell = board[row][lowest - direction * step];
      if (cell === EMPTY) continue;
      rotated[bottom][target] = cell;
      bottom -= 1;
    }
  }
  return rotated;
}

export function applyAction(board, action, player) {
  if (!action || typeof action.type !== 'string') {
    throw new TypeError('An action with a type is required.');
  }
  if (!isPlayer(player)) throw new RangeError('Player must be Red or Yellow.');

  if (action.type === ACTION_DROP) {
    const row = getDropRow(board, action.column);
    if (row < 0) return null;
    const nextBoard = cloneBoard(board);
    nextBoard[row][action.column] = player;
    return { board: nextBoard, row, column: action.column };
  }

  if (action.type === ACTION_FLIP) {
    return { board: flipBoard(board), row: null, column: null };
  }

  if (action.type === ACTION_ROTATE_CW) {
    return { board: rotateBoard(board, 1), row: null, column: null };
  }

  if (action.type === ACTION_ROTATE_CCW) {
    return { board: rotateBoard(board, -1), row: null, column: null };
  }

  throw new RangeError(`Unknown action type: ${action.type}`);
}

export function legalActions(board, chaosMode = false) {
  if (isBoardFull(board)) return [];
  const actions = legalDropColumns(board).map((column) => ({ type: ACTION_DROP, column }));
  if (chaosMode) {
    actions.push(
      { type: ACTION_FLIP },
      { type: ACTION_ROTATE_CW },
      { type: ACTION_ROTATE_CCW },
    );
  }
  return actions;
}

function isInside(board, row, column) {
  const { rows, cols } = boardDimensions(board);
  return row >= 0 && row < rows && column >= 0 && column < cols;
}

export function hasWinFrom(board, row, column, player, connect) {
  if (!isInside(board, row, column) || board[row][column] !== player) return false;

  for (const [deltaRow, deltaColumn] of DIRECTIONS) {
    let count = 1;

    let nextRow = row + deltaRow;
    let nextColumn = column + deltaColumn;
    while (isInside(board, nextRow, nextColumn) && board[nextRow][nextColumn] === player) {
      count += 1;
      nextRow += deltaRow;
      nextColumn += deltaColumn;
    }

    nextRow = row - deltaRow;
    nextColumn = column - deltaColumn;
    while (isInside(board, nextRow, nextColumn) && board[nextRow][nextColumn] === player) {
      count += 1;
      nextRow -= deltaRow;
      nextColumn -= deltaColumn;
    }

    if (count >= connect) return true;
  }
  return false;
}

export function winningCells(board, player, connect) {
  const { rows, cols } = boardDimensions(board);
  const cells = new Set();

  for (let row = 0; row < rows; row += 1) {
    for (let column = 0; column < cols; column += 1) {
      if (board[row][column] !== player) continue;

      for (const [deltaRow, deltaColumn] of DIRECTIONS) {
        const endRow = row + (connect - 1) * deltaRow;
        const endColumn = column + (connect - 1) * deltaColumn;
        if (!isInside(board, endRow, endColumn)) continue;

        let matches = true;
        for (let offset = 1; offset < connect; offset += 1) {
          if (board[row + offset * deltaRow][column + offset * deltaColumn] !== player) {
            matches = false;
            break;
          }
        }

        if (matches) {
          for (let offset = 0; offset < connect; offset += 1) {
            cells.add(`${row + offset * deltaRow},${column + offset * deltaColumn}`);
          }
        }
      }
    }
  }

  return [...cells].map((cell) => cell.split(',').map(Number));
}

/** Which colours have a line of `connect`: bit 1 Red, bit 2 Yellow. One scan
 * from each run's first cell, stopping once both colours have one. */
export function lineOwners(board, connect) {
  const rows = board.length;
  const cols = board[0].length;
  let owners = 0;
  for (let row = 0; row < rows; row += 1) {
    const cells = board[row];
    for (let column = 0; column < cols; column += 1) {
      const player = cells[column];
      if (player === EMPTY || (owners & player) !== 0) continue;
      for (const [rowStep, columnStep] of DIRECTIONS) {
        const lastRow = row + rowStep * (connect - 1);
        const lastColumn = column + columnStep * (connect - 1);
        if (lastRow >= rows || lastColumn < 0 || lastColumn >= cols) continue;
        let length = 1;
        while (length < connect && board[row + rowStep * length][column + columnStep * length] === player) {
          length += 1;
        }
        if (length === connect) {
          owners |= player;
          break;
        }
      }
      if (owners === (RED | YELLOW)) return owners;
    }
  }
  return owners;
}

/**
 * Who has a line after each of TRANSFORMS, as lineOwners() says it. A colour
 * alone there has won, whoever turned the board; when both have a line, the
 * player who turned it has lost.
 */
export function transformLineOwners(board, connect) {
  return [flipBoard(board), rotateBoard(board, 1), rotateBoard(board, -1)]
    .map((turned) => lineOwners(turned, connect));
}

export function resolveActionOutcome(board, connect, mover, actionType, lastDrop = null) {
  if (!isPlayer(mover)) throw new RangeError('Mover must be Red or Yellow.');
  const { rows, cols } = boardDimensions(board);
  if (!Number.isInteger(connect) || connect < 1 || connect > Math.max(rows, cols)) {
    throw new RangeError('Connect length must be a positive integer that fits the board.');
  }
  const transformation = actionType === ACTION_FLIP
    || actionType === ACTION_ROTATE_CW
    || actionType === ACTION_ROTATE_CCW;
  if (actionType === ACTION_DROP) {
    if (!lastDrop
        || !Number.isInteger(lastDrop.row)
        || !Number.isInteger(lastDrop.column)) {
      throw new TypeError('A dropped piece location is required for a drop outcome.');
    }
    if (!isInside(board, lastDrop.row, lastDrop.column)
        || board[lastDrop.row][lastDrop.column] !== mover) {
      throw new RangeError('The dropped piece location must identify the mover on the board.');
    }
  } else if (!transformation) {
    throw new RangeError(`Unknown action type: ${actionType}`);
  }

  // The cells of the lines are gathered only once somebody has one: a search
  // asks this of every move, and few of them end the round.
  let owners;
  if (transformation) owners = lineOwners(board, connect);
  else owners = hasWinFrom(board, lastDrop.row, lastDrop.column, mover, connect) ? mover : 0;
  if (owners !== 0) {
    const simultaneousWin = owners === (RED | YELLOW);
    const winner = simultaneousWin ? otherPlayer(mover) : owners;
    return { status: 'won', winner, winningCells: winningCells(board, winner, connect), simultaneousWin };
  }

  if (isBoardFull(board)) {
    return { status: 'draw', winner: EMPTY, winningCells: [], simultaneousWin: false };
  }

  return { status: 'playing', winner: EMPTY, winningCells: [], simultaneousWin: false };
}

export function sameAction(first, second) {
  return first?.type === second?.type
    && (first?.type !== ACTION_DROP || first.column === second.column);
}

/** Drops that complete a line for `player` on this move. */
export function immediateWinningDropActions(board, player, connect) {
  const { cols } = boardDimensions(board);
  const wins = [];
  for (let column = 0; column < cols; column += 1) {
    const row = getDropRow(board, column);
    if (row < 0) continue;
    board[row][column] = player;
    try {
      if (hasWinFrom(board, row, column, player, connect)) {
        wins.push({ type: ACTION_DROP, column });
      }
    } finally {
      board[row][column] = EMPTY;
    }
  }
  return wins;
}

/**
 * Every move that wins the game outright for `player` right now.
 *
 * In Chaos a transform can complete a line too, and can complete one for
 * the opponent instead - or for both, which loses - so it wins only where
 * `player` alone has one.
 */
export function immediateWinningActions(board, player, connect, chaosMode) {
  const wins = immediateWinningDropActions(board, player, connect);
  if (!chaosMode) return wins;
  transformLineOwners(board, connect).forEach((owners, index) => {
    if (owners === player) wins.push({ ...TRANSFORMS[index] });
  });
  return wins;
}
