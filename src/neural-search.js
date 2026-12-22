// PUCT search for the browser, after neural/gpu_mcts.py, with two things
// added that a player's device can use: what the rules prove costs no network
// call, and neither does a position the previous move's search evaluated.
//
// The network alone answers from the current position; this looks ahead,
// and the lookahead is where most of the strength is. On solved boards the
// first network the site shipped (generation 65, 2026-09-03) misplayed
// about 3.5% of chaos positions on its policy head alone and 0.5% with 128
// simulations.
//
// Values are always for the player to move at that node, so an edge's value
// is the negation of the value of the position it leads to. Untried actions
// start from the network's per-action head rather than from nothing, which
// is worth more than the simulation it would take to find out.
//
// Before the network is asked about a position, the rules are: a player who
// can win on the spot has won, and one whose every move lets the other side
// win on the spot has lost. Such results are passed up the tree as far as
// they decide anything (decide). On the 60 only-winning-move positions of
// tests/fixtures/neural-strength-positions.json that took a third of the
// network calls away.
//
// A value is a win/draw/loss split collapsed to win minus loss. The search
// keeps the splits as well, only to report them: the page shows how likely
// each result is, which a single number cannot say. They never steer it.

import {
  ACTION_DROP, ACTION_FLIP, ACTION_ROTATE_CW, ACTION_ROTATE_CCW,
  applyAction, immediateWinningActions, legalActions, otherPlayer, positionKey, resolveActionOutcome,
} from './engine.js';
import { FLIP, ROTATE_CW, ROTATE_CCW } from './neural-planes.js';
import { throwIfAborted } from './async-control.js';

const C_PUCT = 1.5;
// A single position leaves the GPU almost idle: measured in the browser, a
// batch of eight costs about as much as one position (18.1 ms for one,
// 20.2 ms for eight), so the search collects that many leaves per network
// call. Each edge on a collected path carries a virtual loss until its
// result arrives, which keeps the batch from being eight copies of the same
// line - the standard cost of parallel PUCT, and cheap next to eight
// separate calls.
export const SEARCH_BATCH = 8;
const VIRTUAL_LOSS = 1;

/** The network's action index for an engine action. */
export function actionIndex(action) {
  if (action.type === ACTION_DROP) return action.column;
  if (action.type === ACTION_FLIP) return FLIP;
  if (action.type === ACTION_ROTATE_CW) return ROTATE_CW;
  if (action.type === ACTION_ROTATE_CCW) return ROTATE_CCW;
  throw new RangeError(`Unknown action type: ${action.type}`);
}

function softmaxOverLegal(logits, actions) {
  let best = -Infinity;
  for (const action of actions) best = Math.max(best, logits[actionIndex(action)]);
  let total = 0;
  const weights = actions.map((action) => {
    const weight = Math.exp(logits[actionIndex(action)] - best);
    total += weight;
    return weight;
  });
  return weights.map((weight) => weight / (total || 1));
}

// Splits read [win, draw, loss], the other way round from the network's
// logits (loss, draw, win), because that is the order the page names them in.
const WIN = Float64Array.of(1, 0, 0);
const DRAW = Float64Array.of(0, 1, 0);
const LOSS = Float64Array.of(0, 0, 1);

/** A result that is certain, as a split for the player it is a result for. */
function certain(result) {
  if (result > 0) return WIN;
  return result < 0 ? LOSS : DRAW;
}

/** Writes the softmax of the three logits at `logits[from]` (loss, draw,
 * win) into `into` at `at`, as [win, draw, loss], and returns the value the
 * search runs on: win minus loss. */
function writeSplit(logits, from, into, at) {
  const loss = logits[from];
  const draw = logits[from + 1];
  const win = logits[from + 2];
  const maximum = Math.max(loss, draw, win);
  const lossWeight = Math.exp(loss - maximum);
  const drawWeight = Math.exp(draw - maximum);
  const winWeight = Math.exp(win - maximum);
  // validateOutput leaves a finite logit, so the largest weighs exactly 1.
  const total = lossWeight + drawWeight + winWeight;
  into[at] = winWeight / total;
  into[at + 1] = drawWeight / total;
  into[at + 2] = lossWeight / total;
  return (winWeight - lossWeight) / total;
}

/** Applies one action, returning the position it leads to and its outcome. */
function step(board, connect, chaosMode, mover, action) {
  // applyAction returns a new board and reports where a drop landed; it
  // does not modify the one it is given.
  const applied = applyAction(board, action, mover);
  if (!applied) return null;                       // the column was full
  const lastDrop = action.type === ACTION_DROP
    ? { row: applied.row, column: applied.column }
    : null;
  const outcome = resolveActionOutcome(applied.board, connect, mover, action.type, lastDrop);
  let terminal = null;
  if (outcome.status === 'won') terminal = outcome.winner === mover ? 1 : -1;
  else if (outcome.status === 'draw') terminal = 0;
  return { board: applied.board, terminal, chaosMode };
}

class Node {
  constructor(board, mover, priors, actions) {
    this.board = board;
    this.mover = mover;
    this.actions = actions;
    this.prior = priors;
    // Per-action estimate from the network: makeNode fills it, and `value`.
    this.untried = new Float64Array(actions.length);
    this.visits = new Float64Array(actions.length);
    this.valueSum = new Float64Array(actions.length);
    this.children = new Array(actions.length).fill(null);
    // What each action leads to for certain - 1, 0 or -1 for this node's
    // mover - or null while that is open, and in how many plies the game
    // is then over, for a win or a loss (decide).
    this.terminal = new Array(actions.length).fill(null);
    this.plies = new Uint8Array(actions.length);
    // The node's own certain result, or null, and the edge that leads here.
    this.result = null;
    this.parent = null;
    this.parentIndex = -1;
    // Edges whose child is being evaluated in the current batch. Selection
    // must not queue the same leaf twice, and the edge cannot be descended
    // through until its node exists.
    this.pending = new Uint8Array(actions.length);
    this.value = 0;
    // The splits behind `value` and `untried`, for this node's mover:
    // [win, draw, loss] from the value head, and three per action from the
    // per-action head. makeNode fills them too.
    this.outcome = new Float64Array(3);
    this.untriedOutcomes = new Float64Array(actions.length * 3);
    // Only the root sums splits, beside valueSum: nothing else reports them.
    this.outcomeSum = null;
  }

  select() {
    // A won position has nothing left to look at.
    if (this.result === 1) return this.terminal.indexOf(1);
    let total = 0;
    for (let i = 0; i < this.visits.length; i += 1) total += this.visits[i];
    const explore = Math.sqrt(Math.max(1, total));
    let best = 0;
    let bestScore = -Infinity;
    for (let i = 0; i < this.actions.length; i += 1) {
      const known = this.terminal[i];
      // Nor has a lost move, while another is left.
      if (known === -1 && this.result !== -1) continue;
      const seen = this.visits[i];
      const q = known ?? (seen > 0 ? this.valueSum[i] / seen : this.untried[i]);
      const score = q + C_PUCT * this.prior[i] * explore / (1 + seen);
      if (score > bestScore) {
        best = i;
        bestScore = score;
      }
    }
    return best;
  }
}

/**
 * Records that an action leads to `value` for certain, `plies` from now, and
 * what follows for the positions above it: one winning move decides a
 * position, and so does having every move decided. A node belongs to one line
 * of play, so a draw by repetition on that line holds for it.
 */
function decide(node, index, value, plies) {
  for (;;) {
    node.terminal[index] = value;
    node.plies[index] = plies;
    if (node.result !== null || (value !== 1 && node.terminal.includes(null))) return;
    // The first winning move, or every move: a draw if there is one, and
    // otherwise the loss that takes longest.
    node.result = value === 1 ? 1 : Math.max(...node.terminal);
    if (!node.parent) return;
    plies = 1 + (node.result === 1 ? plies : Math.max(...node.plies));
    value = node.result === 0 ? 0 : -node.result;
    index = node.parentIndex;
    node = node.parent;
  }
}

/**
 * Runs `simulations` from `position` and returns visits, mean action values
 * and the outcomes that are certain, all values for the root player.
 *
 * `terminalValues` holds 1, 0 or -1 for an action whose result the rules
 * decide, on the spot or through every reply below it, and null for any
 * other; `terminalPlies` how many plies a certain win or loss takes. A certain
 * result stands in for the mean everywhere: in `actionValues`, in `value` and
 * in the splits.
 *
 * `options.memory` is a Map that carries the network's outputs from one search
 * to the next. They depend only on the position and how often it has been
 * seen, and a move later a third of them are asked for again. The search
 * leaves in it the outputs it used itself.
 *
 * Beside them come splits, each [win, draw, loss] for the root player:
 * `actionOutcomes` for each action - the per-action head's until a
 * simulation tries it - and `actionNetworkOutcomes`, the value head's for
 * the position each action leads to, or null where the network never
 * evaluated that position: no simulation tried the action, or the rules
 * decided it first (a win, a loss or a draw, by repetition too).
 *
 * The root's own splits go only to `onProgress(completed, simulations,
 * outcome, networkOutcome)`, after every batch: `outcome` is the mean over
 * the simulations so far, and `networkOutcome` the value head's, which no
 * simulation changes. For a position already drawn the network is not asked
 * and nothing is searched: `actionOutcomes` and `actionNetworkOutcomes` are
 * empty, and `onProgress` is never called.
 *
 * `evaluate(board, mover, actions, connect, chaosMode, repeated)` resolves to
 * `{ policy: Float32Array(13), value: Float32Array(3), q: Float32Array(39) }`
 * with raw logits, exactly as the exported network produces them.
 */
export async function searchPosition(position, evaluate, options = {}) {
  const simulations = options.simulations ?? 128;
  if (!Number.isInteger(simulations) || simulations < 1) {
    throw new RangeError('simulations must be a positive integer');
  }
  const signal = options.signal;
  throwIfAborted(signal);
  // `shouldStop(completedSimulations)` lets the page reduce the budget or stop
  // work for a move it no longer wants (undone, restarted).
  const shouldStop = options.shouldStop ?? (() => false);
  const onProgress = options.onProgress ?? null;
  const { connect, chaosMode } = position;
  const rootKey = positionKey(position.board, position.currentPlayer, connect, chaosMode);
  const history = new Map(position.repetitionCounts ?? []);
  if (!history.has(rootKey)) history.set(rootKey, 1);
  const memory = options.memory ?? new Map();
  const before = new Map(memory);
  memory.clear();
  const remember = (key, repeated, output) => { memory.set(`${key}|${repeated}`, output); };
  const recall = (key, repeated) => {
    const output = memory.get(`${key}|${repeated}`) ?? before.get(`${key}|${repeated}`);
    if (output) remember(key, repeated, output);
    return output;
  };
  let evaluations = 0;
  const evaluateNode = async (...args) => {
    throwIfAborted(signal);
    evaluations += 1;
    const result = await evaluate(...args);
    throwIfAborted(signal);
    return result;
  };
  // `evaluateMany(items)` evaluates a whole batch in one network call and
  // resolves to one output per item, in order. Without it the search
  // evaluates one leaf at a time, as it does on WebAssembly, where batching
  // measured no faster.
  const evaluateMany = options.evaluateMany ?? null;
  // A backend can change during this search; read its current batch limit
  // before collecting more leaves after a GPU-to-CPU fallback.
  const batchSize = () => {
    const requested = typeof options.batchSize === 'function' ? options.batchSize() : options.batchSize;
    return Math.max(1, requested ?? (evaluateMany ? SEARCH_BATCH : 1));
  };
  const evaluateLeaves = async (items) => {
    throwIfAborted(signal);
    // A batch carries only what the network reads: each leaf's legal actions
    // stay here rather than being cloned into the worker for nothing.
    const outputs = evaluateMany
      ? await evaluateMany(items.map(({ board, mover, repeated }) => ({ board, mover, connect, chaosMode, repeated })))
      : await Promise.all(items.map(({ board, mover, actions, repeated }) => evaluate(
        board, mover, actions, connect, chaosMode, repeated)));
    throwIfAborted(signal);
    if (!Array.isArray(outputs) || outputs.length !== items.length) {
      throw new Error('Neural evaluator returned the wrong number of outputs.');
    }
    return outputs;
  };
  // A position already drawn, by repetition or a full board: the network is
  // not asked, and there is nothing to search.
  const empty = () => ({ actions: [], visits: [], actionValues: [], terminalValues: [], terminalPlies: [], policy: [],
    value: 0, completedSimulations: 0, evaluations, actionOutcomes: [], actionNetworkOutcomes: [] });
  if (history.get(rootKey) >= 3) return empty();
  const rootActions = legalActions(position.board, chaosMode);
  if (rootActions.length === 0) return empty();
  const rootRepeated = Math.max(0, history.get(rootKey) - 1);
  const rootOutput = recall(rootKey, rootRepeated) ?? await evaluateNode(
    position.board, position.currentPlayer, rootActions, connect, chaosMode, rootRepeated);
  const root = makeNode(position.board, position.currentPlayer, rootActions, rootOutput);
  remember(rootKey, rootRepeated, rootOutput);
  root.outcomeSum = new Float64Array(root.actions.length * 3);

  // What the rules say about a position before the network is asked, for the
  // player to move in it: { value, plies }, or null when they leave it open. A
  // win on the spot; or a loss, when every move completes a line for the other
  // side or lets them complete one at once. A move that fills the board, or
  // brings a position round for the third time, draws, so that is no loss.
  // `counts` holds how often this line of play has seen each position.
  const ruled = (board, mover, actions, counts) => {
    if (immediateWinningActions(board, mover, connect, chaosMode).length > 0) return { value: 1, plies: 1 };
    const opponent = otherPlayer(mover);
    let plies = 1;
    for (const action of actions) {
      const next = step(board, connect, chaosMode, mover, action);
      if (next.terminal === -1) continue;
      if (next.terminal !== null
          || immediateWinningActions(next.board, opponent, connect, chaosMode).length === 0
          || (counts.get(positionKey(next.board, opponent, connect, chaosMode)) ?? 0) >= 2) return null;
      plies = 2;
    }
    return { value: -1, plies };
  };

  const attach = ({ owner, index, key, repeated, actions, board, mover }, output) => {
    const child = makeNode(board, mover, actions, output);
    child.key = key;
    child.parent = owner;
    child.parentIndex = index;
    owner.children[index] = child;
    remember(key, repeated, output);
    // The child's value is for its own mover, so this edge sees its negation.
    return { value: -child.value, split: child.outcome };
  };

  // Descends to one leaf, marking the edges it passes with a virtual loss so
  // the next descent in the same batch prefers a different branch. Returns
  // the value it found, a leaf to evaluate, or `blocked` when it reached an
  // edge already queued in this batch. Beside a value comes `split`, the
  // position the path ends in as seen by the player to move there.
  const descend = () => {
    const counts = new Map(history);
    const path = [];
    let node = root;
    for (let depth = 0; depth < 64; depth += 1) {
      const index = node.select();
      path.push([node, index]);
      node.visits[index] += VIRTUAL_LOSS;
      node.valueSum[index] -= VIRTUAL_LOSS;
      if (node.terminal[index] !== null) {
        return { path, value: node.terminal[index], split: certain(-node.terminal[index]) };
      }
      if (node.pending[index]) return { path, blocked: true };
      const child = node.children[index];
      if (child) {
        counts.set(child.key, (counts.get(child.key) ?? 0) + 1);
        node = child;
        continue;
      }
      const outcome = step(node.board, connect, chaosMode, node.mover, node.actions[index]);
      if (!outcome) return { path, value: 0, split: DRAW };   // not actually playable
      if (outcome.terminal !== null) {
        decide(node, index, outcome.terminal, 1);
        return { path, value: outcome.terminal, split: certain(-outcome.terminal) };
      }
      const nextPlayer = otherPlayer(node.mover);
      const key = positionKey(outcome.board, nextPlayer, connect, chaosMode);
      const repetitions = (counts.get(key) ?? 0) + 1;
      // Nodes are not shared across paths: this edge always has the same
      // history, so a repetition draw can be cached just like a board-full draw.
      if (repetitions >= 3) {
        decide(node, index, 0, 1);
        return { path, value: 0, split: DRAW };
      }
      const actions = legalActions(outcome.board, chaosMode);
      if (actions.length === 0) return { path, value: 0, split: DRAW };
      const rules = ruled(outcome.board, nextPlayer, actions, counts);
      if (rules) {
        decide(node, index, -rules.value, rules.plies + 1);
        return { path, value: -rules.value, split: certain(rules.value) };
      }
      const leaf = { owner: node, index, key, actions, repeated: repetitions - 1,
        board: outcome.board, mover: nextPlayer };
      const output = recall(key, leaf.repeated);
      if (output) return { path, ...attach(leaf, output) };
      node.pending[index] = 1;
      return { path, leaf };
    }
    // A depth cutoff is a leaf estimate, not an invented terminal draw.
    return { path, value: -node.value, split: node.outcome };
  };

  const release = (path) => {
    for (const [owner, index] of path) {
      owner.visits[index] -= VIRTUAL_LOSS;
      owner.valueSum[index] += VIRTUAL_LOSS;
    }
  };

  const backpropagate = (path, value, split) => {
    for (let depth = path.length - 1; depth >= 0; depth -= 1) {
      const [owner, index] = path[depth];
      owner.visits[index] -= VIRTUAL_LOSS;
      owner.valueSum[index] += VIRTUAL_LOSS;
      const sign = (path.length - 1 - depth) % 2 === 0 ? 1 : -1;
      owner.visits[index] += 1;
      owner.valueSum[index] += sign * value;
    }
    // The position the path ends in is path.length plies from the root, and
    // win and loss trade places at every ply, as the value's sign flips. The
    // root's mover moves at the even ones.
    const at = path[0][1] * 3;
    const turned = path.length % 2 === 1;
    root.outcomeSum[at] += turned ? split[2] : split[0];
    root.outcomeSum[at + 1] += split[1];
    root.outcomeSum[at + 2] += turned ? split[0] : split[2];
  };

  // An action's split: its certain result, or the mean over the simulations
  // that tried it, or the per-action head's before any has.
  const actionOutcome = (index) => {
    if (root.terminal[index] !== null) return Array.from(certain(root.terminal[index]));
    const count = root.visits[index];
    const from = count > 0 ? root.outcomeSum : root.untriedOutcomes;
    return [0, 1, 2].map((result) => from[index * 3 + result] / (count || 1));
  };

  // The root's split so far: the mean over the simulations backed up, of
  // which every round adds at least one, with a certain result counted as
  // that result for every simulation that tried it. O(actions), as the page
  // asks for it after every batch.
  const rootOutcome = () => {
    let total = 0;
    const outcome = [0, 0, 0];
    for (let i = 0; i < root.actions.length; i += 1) {
      total += root.visits[i];
      const known = root.terminal[i] === null ? null : certain(root.terminal[i]);
      for (let result = 0; result < 3; result += 1) {
        outcome[result] += known ? known[result] * root.visits[i] : root.outcomeSum[i * 3 + result];
      }
    }
    for (let result = 0; result < 3; result += 1) outcome[result] /= total;
    return outcome;
  };

  let completed = 0;
  let stopped = false;
  while (completed < simulations && !stopped) {
    throwIfAborted(signal);
    const target = Math.min(batchSize(), simulations - completed);
    const leaves = [];
    const blocked = [];
    const settledBefore = completed;
    // A round fills its batch with positions only the network can judge. A
    // simulation that ends in a certain result, or in a position whose output
    // is remembered, is backed up at once and costs nothing, so the next
    // descent already knows it. The cap on blocked descents stops a tree that
    // is entirely queued from spinning.
    while (!stopped && leaves.length < target && completed + leaves.length < simulations
           && blocked.length < target * 3) {
      const found = descend();
      if (found.blocked) blocked.push(found.path);
      else if (found.leaf) leaves.push(found);
      else {
        backpropagate(found.path, found.value, found.split);
        completed += 1;
        stopped = shouldStop(completed);
      }
    }
    // Awaiting the network is only a microtask on a synchronous backend,
    // which never lets a timer run. Yield a macrotask once per round - the
    // cadence the search had per eight simulations before it batched - so
    // stop and input events still interrupt it.
    if (completed > 0) await new Promise((resolve) => setTimeout(resolve, 0));
    if (leaves.length > 0) {
      evaluations += leaves.length;
      const outputs = await evaluateLeaves(leaves.map((entry) => entry.leaf));
      throwIfAborted(signal);
      for (let i = 0; i < leaves.length; i += 1) {
        const { path, leaf } = leaves[i];
        leaf.owner.pending[leaf.index] = 0;
        const { value, split } = attach(leaf, outputs[i]);
        backpropagate(path, value, split);
      }
      completed += leaves.length;
    }
    for (const path of blocked) release(path);
    // A round starts with no edge queued, so its first descent settles or
    // finds a leaf; this only keeps a round that backed up nothing from
    // spinning forever.
    if (completed === settledBefore) break;
    // The page keeps what it is given, so it gets a copy of the root's value
    // head, never the node's own array: one small array per batch.
    if (onProgress) onProgress(completed, simulations, rootOutcome(), Array.from(root.outcome));
    // Each count is put to the page once: here, or above as it was reached.
    if (!stopped && leaves.length > 0) stopped = shouldStop(completed);
  }

  const visits = Array.from(root.visits);
  // At least one: the first round always runs and backs one up.
  const total = visits.reduce((sum, count) => sum + count, 0);
  let valueSum = 0;
  for (let i = 0; i < visits.length; i += 1) {
    valueSum += root.terminal[i] === null ? root.valueSum[i] : root.terminal[i] * visits[i];
  }
  const actionValues = visits.map((count, index) => (
    root.terminal[index] ?? (count > 0 ? root.valueSum[index] / count : null)));
  return {
    actions: root.actions,
    visits,
    actionValues,
    // Keep certain outcomes separate from even a confident estimate.
    terminalValues: root.terminal,
    terminalPlies: Array.from(root.plies),
    completedSimulations: total,
    evaluations,
    policy: visits.map((count) => count / total),
    value: valueSum / total,
    actionOutcomes: visits.map((_count, index) => actionOutcome(index)),
    // Only an evaluated position has a child node. Its split is for its own
    // mover, the root player's opponent, so its win is the root's loss.
    actionNetworkOutcomes: root.children.map((child) => (child
      ? [child.outcome[2], child.outcome[1], child.outcome[0]] : null)),
  };
}

/** Corrupt/incompatible inference must enter recovery, not silently pick column 1.
 * Negative infinity is legitimate masking, including one-hot WDL/Q logits. */
function validateOutput(output, actions) {
  for (const [head, length] of [['policy', 13], ['value', 3], ['q', 39]]) {
    const values = output?.[head];
    if ((!Array.isArray(values) && !ArrayBuffer.isView(values)) || values.length !== length
        || !Array.from(values).every((value) => Number.isFinite(value) || value === -Infinity)) {
      throw new Error(`Neural evaluator returned invalid ${head} output logits.`);
    }
  }
  const { policy, value, q } = output;
  if (!actions.some((action) => Number.isFinite(policy[actionIndex(action)]))) {
    throw new Error('Neural evaluator masked every legal policy output.');
  }
  if (!Array.from(value).some(Number.isFinite)) {
    throw new Error('Neural evaluator returned all-masked value logits.');
  }
  for (const action of actions) {
    const index = actionIndex(action) * 3;
    if (![q[index], q[index + 1], q[index + 2]].some(Number.isFinite)) {
      throw new Error('Neural evaluator returned all-masked Q logits for a legal action.');
    }
  }
}

/** Builds a node from one network output. Separate from the evaluation so a
 * whole batch of leaves can be evaluated in a single call. */
function makeNode(board, mover, actions, output) {
  validateOutput(output, actions);
  const { policy, value, q } = output;
  const node = new Node(board, mover, softmaxOverLegal(policy, actions), actions);
  node.value = writeSplit(value, 0, node.outcome, 0);
  for (let i = 0; i < actions.length; i += 1) {
    node.untried[i] = writeSplit(q, actionIndex(actions[i]) * 3, node.untriedOutcomes, i * 3);
  }
  return node;
}

/** Take a certain win, the quickest one; otherwise maximize policy over
 * non-losses. A loss is eligible only when every action is a certain loss, and
 * then the one that takes longest is played: the player opposite still has to
 * find it. Unknown/unvisited moves remain eligible, even with a pessimistic
 * estimate. */
export function bestAction(result) {
  const hasNonLoss = result.actions.some((_, i) => result.terminalValues?.[i] !== -1);
  const { policy } = result;
  const plies = (i) => result.terminalPlies?.[i] ?? 0;
  let best = -1;
  for (let i = 0; i < result.actions.length; i += 1) {
    if (hasNonLoss && result.terminalValues?.[i] === -1) continue;
    if (best === -1) { best = i; continue; }
    const wins = result.terminalValues?.[i] === 1;
    const bestWins = result.terminalValues?.[best] === 1;
    if (wins !== bestWins) {
      if (wins) best = i;
      continue;
    }
    if ((wins || !hasNonLoss) && plies(i) !== plies(best)) {
      if (wins ? plies(i) < plies(best) : plies(i) > plies(best)) best = i;
      continue;
    }
    if (policy[i] > policy[best]
        || (policy[i] === policy[best]
          && (result.actionValues?.[i] ?? -Infinity) > (result.actionValues?.[best] ?? -Infinity))) {
      best = i;
    }
  }
  return result.actions[best] ?? null;
}
