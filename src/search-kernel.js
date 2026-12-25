// The page's side of the search in search/, which is written in Blood and
// compiled to WebAssembly. A search takes a request of whole numbers and gives
// an answer of numbers; search/web/web.blood says what each of them means.
import {
  ACTION_DROP, ACTION_FLIP, ACTION_ROTATE_CCW, ACTION_ROTATE_CW,
} from './engine.js';
import { SEARCH_WASM } from './search-wasm.js';

const LONGEST_SIDE = 10;
const SETTINGS = 6;
const ANSWER = 64;
// WebAssembly never gives memory back. After a search that needed more than
// this, the next one starts afresh, and the old memory can go.
const KEPT_MEMORY = 48 * 1024 * 1024;

const BROKE_OFF = 'The search broke off, most likely because this device ran out of memory. Retry, or choose another level.';

// A drop is its column; the turns of the board follow.
const TURNS = [ACTION_FLIP, ACTION_ROTATE_CW, ACTION_ROTATE_CCW];
const FIRST_TURN = 10;

export function actionNumber(action) {
  if (!action) return -1;
  return action.type === ACTION_DROP ? action.column : FIRST_TURN + TURNS.indexOf(action.type);
}

export function actionFromNumber(number) {
  if (number < 0) return null;
  return number < FIRST_TURN ? { type: ACTION_DROP, column: number } : { type: TURNS[number - FIRST_TURN] };
}

let compiled = null;
let search = null;
let onReport = null;

function start() {
  if (typeof WebAssembly === 'undefined') {
    throw new Error('The AI needs WebAssembly, which this browser has switched off.');
  }
  compiled ??= new WebAssembly.Module(Uint8Array.from(atob(SEARCH_WASM), (letter) => letter.charCodeAt(0)));
  const { exports } = new WebAssembly.Instance(compiled, { env: { progress: () => onReport?.() } });
  exports.__wasm_call_ctors();
  return exports;
}

function allocate(exports, bytes) {
  const address = exports.blood_alloc(bytes, 16) >>> 0;
  if (address === 0) throw new RangeError(BROKE_OFF);
  return address;
}

/**
 * Runs one of the searches on a position and returns its answer.
 * `occurrences` lists the positions the round has seen that can come round
 * again, as { rows, player, count, cells }; `onProgress` hears each report.
 */
export function runSearch(name, position, aiPlayer, settings, { occurrences = [], onProgress = null } = {}) {
  const { board, connect, currentPlayer } = position;
  if (board.length > LONGEST_SIDE || board[0].length > LONGEST_SIDE) {
    throw new RangeError(`The search takes boards of up to ${LONGEST_SIDE}×${LONGEST_SIDE} cells.`);
  }
  const request = Int32Array.from([board.length, board[0].length, connect, currentPlayer, aiPlayer,
    ...settings, ...Array(SETTINGS - settings.length).fill(0), ...board.flat(),
    ...occurrences.flatMap(({ rows, player, count, cells }) => [rows, player, count, ...cells])]);

  search ??= start();
  // A progress callback may itself ask for a move, so what this one works
  // with stays its own.
  const running = search;
  const { memory } = running;
  const outerReport = onReport;
  let numbers = null;
  try {
    const input = allocate(running, request.byteLength);
    const output = allocate(running, ANSWER * Float64Array.BYTES_PER_ELEMENT);
    // The memory's buffer is another one after each growth, so it is asked for anew every time.
    const answer = () => Array.from(new Float64Array(memory.buffer, output, ANSWER));
    new Int32Array(memory.buffer, input, request.length).set(request);
    onReport = onProgress && (() => onProgress(answer()));
    running[name](input, request.length, output, ANSWER);
    numbers = answer();
    running.blood_free(input, request.byteLength);
    running.blood_free(output, ANSWER * Float64Array.BYTES_PER_ELEMENT);
  } catch (error) {
    // What the browser says of a search that cannot go on is "unreachable".
    if (error instanceof WebAssembly.RuntimeError) throw new Error(BROKE_OFF, { cause: error });
    throw error;
  } finally {
    onReport = outerReport;
    // A search that failed half-way leaves its memory in no state to go on.
    if (search === running && (numbers === null || memory.buffer.byteLength > KEPT_MEMORY)) search = null;
  }
  return numbers;
}
