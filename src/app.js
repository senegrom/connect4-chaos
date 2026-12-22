import { createScoreStore, resultId, SCORE_CHANGE_KEY } from './score-store.js';
import { loadingWatchdog, releaseUrl } from './data-loader.js';
import { neuralSearchInfo } from './search-info.js';
import { invalidateNeuralNetwork } from './neural-client.js';
import { preferNeuralWasm } from './neural-gpu-guard.js';
import { createSettingsController } from './settings-controller.js';
import { fetchWithProgress, requestDownload, showDownloadProgress } from './download-gate.js';
import {
  authorizeChaosPolicy, findPerfectChaosCompletePolicy, loadPerfectChaosCompleteManifest,
} from './perfect-chaos-complete.js';
import { perfectClassicRole } from './perfect-classic-policy.js';
import {
  currentNeuralEstimate, exactAnalysisCopy, neuralEstimateCopy, neuralOutcome, searchIsExact, searchSummary,
  searchUsesExactSolver,
} from './analysis-state.js';
import {
  SETTINGS_KEY, SCORES_KEY, ROUND_FORMAT, createRoundStore, storageHasValue, loadJson, saveJson, removeStored,
  normalizeScores,
  makeSnapshot as snapshotRound, restoreSnapshot as restoreRoundSnapshot,
  sameConfig, upgradeSavedRound, validSnapshot,
} from './round-storage.js';
import { evaluateBoard } from './board-evaluation.js';
import { enableCrossOriginIsolation } from './cross-origin-isolation.js';
import { createBuildCheck, RELOAD_MESSAGE } from './site-build.js';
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
  canDrop,
  cloneBoard,
  createBoard,
  getDropRow,
  legalActions,
  normalizeConfig,
  otherPlayer,
  positionKey,
  resolveActionOutcome,
} from './engine.js';

const DIFFICULTY_LABELS = Object.freeze({
  human: 'Human',
  easy: 'Easy AI',
  medium: 'Medium AI',
  hard: 'Hard AI',
  brutal: 'Brutal AI',
  perfect: 'Perfect AI',
  neural: 'Neural AI',
});
const COLUMN_CLASSES = Array.from({ length: 7 }, (_, index) => `cols-${index + 4}`);
const ANIMATION_CLASSES = [
  'anim-flip-out',
  'anim-flip-in',
  'anim-cw-out',
  'anim-cw-in',
  'anim-ccw-out',
  'anim-ccw-in',
];
const TRANSFORM_ANIMATIONS = Object.freeze({
  [ACTION_FLIP]: Object.freeze({
    outClass: 'anim-flip-out',
    inClass: 'anim-flip-in',
    outMs: 320,
    inMs: 420,
  }),
  [ACTION_ROTATE_CW]: Object.freeze({
    outClass: 'anim-cw-out',
    inClass: 'anim-cw-in',
    outMs: 280,
    inMs: 360,
  }),
  [ACTION_ROTATE_CCW]: Object.freeze({
    outClass: 'anim-ccw-out',
    inClass: 'anim-ccw-in',
    outMs: 280,
    inMs: 360,
  }),
});

const elements = {
  setupPanel: document.querySelector('#setupPanel'),
  setupTitle: document.querySelector('#setupTitle'),
  settingsBody: document.querySelector('#settingsBody'),
  settingsToggle: document.querySelector('#settingsToggle'),
  activeRulesSummary: document.querySelector('#activeRulesSummary'),
  settingsForm: document.querySelector('#settingsForm'),
  rowsInput: document.querySelector('#rowsInput'),
  colsInput: document.querySelector('#colsInput'),
  connectInput: document.querySelector('#connectInput'),
  opponentInput: document.querySelector('#opponentInput'),
  perfectOpponentOption: document.querySelector('#perfectOpponentOption'),
  startingPlayerInput: document.querySelector('#startingPlayerInput'),
  yellowStarterOption: document.querySelector('#yellowStarterOption'),
  opponentHint: document.querySelector('#opponentHint'),
  chaosInput: document.querySelector('#chaosInput'),
  redScore: document.querySelector('#redScore'),
  yellowScore: document.querySelector('#yellowScore'),
  drawScore: document.querySelector('#drawScore'),
  yellowScoreLabel: document.querySelector('#yellowScoreLabel'),
  resetScoreButton: document.querySelector('#resetScoreButton'),
  scoreStorageStatus: document.querySelector('#scoreStorageStatus'),
  evaluationPanel: document.querySelector('#evaluationPanel'),
  evaluationLabel: document.querySelector('#evaluationLabel'),
  evaluationDescription: document.querySelector('#evaluationDescription'),
  evaluationBalance: document.querySelector('#evaluationBalance'),
  evaluationNetwork: document.querySelector('#evaluationNetwork'),
  exactResult: document.querySelector('#exactResult'),
  exactBadge: document.querySelector('#exactBadge'),
  exactResultText: document.querySelector('#exactResultText'),
  searchInfo: document.querySelector('#searchInfo'),
  aiRecovery: document.querySelector('#aiRecovery'),
  retryAiButton: document.querySelector('#retryAiButton'),
  reloadPageButton: document.querySelector('#reloadPageButton'),
  switchBrutalButton: document.querySelector('#switchBrutalButton'),
  changeOpponentButton: document.querySelector('#changeOpponentButton'),
  undoAiButton: document.querySelector('#undoAiButton'),
  statusDisc: document.querySelector('#statusDisc'),
  statusText: document.querySelector('#statusText'),
  aiErrorText: document.querySelector('#aiErrorText'),
  thinkingBarRow: document.querySelector('#thinkingBarRow'),
  thinkingBar: document.querySelector('#thinkingBar'),
  moveNowButton: document.querySelector('#moveNowButton'),
  downloadDialog: document.querySelector('#downloadDialog'),
  moveInfo: document.querySelector('#moveInfo'),
  gamePanel: document.querySelector('#gamePanel'),
  thinkingIndicator: document.querySelector('#thinkingIndicator'),
  thinkingProgress: document.querySelector('#thinkingProgress'),
  transformToolbar: document.querySelector('#transformToolbar'),
  restartButton: document.querySelector('#restartButton'),
  undoButton: document.querySelector('#undoButton'),
  flipButton: document.querySelector('#flipButton'),
  rotateCcwButton: document.querySelector('#rotateCcwButton'),
  rotateCwButton: document.querySelector('#rotateCwButton'),
  chaosKeyboardHelp: document.querySelector('#chaosKeyboardHelp'),
  boardFrame: document.querySelector('#boardFrame'),
  columnControls: document.querySelector('#columnControls'),
  roundStorageStatus: document.querySelector('#roundStorageStatus'),
  ghostDisc: document.querySelector('#ghostDisc'),
  board: document.querySelector('#gameBoard'),
  boardInstructions: document.querySelector('#boardInstructions'),
  keyboardHelp: document.querySelector('#keyboardHelp'),
  touchHelp: document.querySelector('#touchHelp'),
  selectedColumnStatus: document.querySelector('#selectedColumnStatus'),
  resultDialog: document.querySelector('#resultDialog'),
  dialogDisc: document.querySelector('#dialogDisc'),
  dialogTitle: document.querySelector('#dialogTitle'),
  dialogMessage: document.querySelector('#dialogMessage'),
  reviewBoardButton: document.querySelector('#reviewBoardButton'),
  changeRulesButton: document.querySelector('#changeRulesButton'),
  playAgainButton: document.querySelector('#playAgainButton'),
  rulesButton: document.querySelector('#rulesButton'),
  rulesDialog: document.querySelector('#rulesDialog'),
  closeRulesButton: document.querySelector('#closeRulesButton'),
  rulesDoneButton: document.querySelector('#rulesDoneButton'),
};

// Every element above is in this deploy's index.html. A page the browser
// restores from its cache without asking the site - Back, a session restore,
// a discarded tab coming back - can still be an older index.html, paired
// with this module once the module's own cache entry has gone: Pages ignores
// the build in a module URL. Such a page reloads once, which fetches the page
// that goes with this code; the session flag stops a page that really lacks
// an element from reloading for ever.
{
  const flag = 'connect4-chaos.page-reload';
  let reload = false;
  try {
    if (Object.values(elements).every(Boolean)) {
      globalThis.sessionStorage.removeItem(flag);
    } else if (globalThis.sessionStorage.getItem(flag) === null) {
      globalThis.sessionStorage.setItem(flag, '1');
      reload = true;
    }
  } catch { /* no session storage, so no guard against a loop: run as before */ }
  if (reload) {
    globalThis.location.reload();
    throw new Error('This page is older than its code; reloading it.');
  }
}

const settings = createSettingsController(elements);
// Code loaded after startup must come from the deploy this page came from.
const siteBuild = createBuildCheck();

const reducedMotion = globalThis.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
const coarsePointer = globalThis.matchMedia?.('(pointer: coarse)') ?? { matches: false };
const compactTransformPlacement = globalThis.matchMedia?.('(max-width: 39rem), (pointer: coarse)') ?? { matches: false };
// A phone on its side keeps the toolbar beside the board instead, after it in
// the page as on a desktop; styles.css lays it out with the same query.
const sideTransformPlacement = globalThis.matchMedia?.('(orientation: landscape) and (max-height: 30rem) and (pointer: coarse)')
  ?? { matches: false };
const numberFormatter = new Intl.NumberFormat(undefined, { maximumFractionDigits: 0 });
const hadSavedSettings = storageHasValue(SETTINGS_KEY);
// Returning players resume the compact game-first layout. A first visit,
// including on phones, keeps setup visible so Classic/Chaos is discoverable.

const state = {
  config: normalizeConfig(loadJson(SETTINGS_KEY, {})),
  board: [],
  currentPlayer: RED,
  status: 'playing',
  winner: EMPTY,
  winningCells: [],
  simultaneousWin: false,
  drawReason: null,
  lastMove: null,
  lastMover: null,
  moveCount: 0,
  selectedColumn: 0,
  repetitionCounts: new Map(),
  // The ledger's totals arrive with the first read; until then the scores
  // show as unknown (renderScores), not as the old v1 copy.
  scores: normalizeScores({}),
  history: [],
  roundId: resultId(),
  pendingScoreUndo: false,
  scoreSaveFailed: false,
  // Result ids of this round whose write failed: the round's next result
  // replaces any of them that landed late (score-store.js).
  unsettledResults: [],
  busy: false,
  aiThinking: false,
  aiWorker: null,
  aiRequest: null,
  aiRequestId: 0,
  version: 0,
  dropAnimation: null,
  lastSearch: null,
  liveSearch: null,
  // The round (version) and move count the neural network's latest estimate
  // describes, as { version, moveCount }. Kept here, not in lastSearch: the
  // saved round stores that, and a reloaded page counts versions afresh. A
  // restore tags the estimate it brings back for its own position anew.
  estimateFor: null,
  aiError: null,
  moveNowRequested: false,
  // Only a fresh Brutal round has followed its certified opening policy.
  useChaosPolicy: false,
  gameFirstLayout: hadSavedSettings,
  touchHintDismissed: false,
};

function isAiGame() {
  return state.config.opponent !== 'human';
}

function playerName(player) {
  if (player === RED) return 'Red';
  return isAiGame() ? 'AI (Yellow)' : 'Yellow';
}

function playerClass(player) {
  return player === RED ? 'red' : 'yellow';
}

function readSettingsForm() { return settings.read(); }
function populateSettingsForm(config) { settings.populate(config); }

function activeRulesText() {
  const { config } = state;
  const opponent = DIFFICULTY_LABELS[config.opponent] ?? DIFFICULTY_LABELS.medium;
  const mode = config.chaosMode ? 'Chaos' : 'Classic';
  return `${mode} · ${config.rows}×${config.cols} · Connect ${config.connect} · ${opponent}`;
}

function renderActiveRulesSummary() {
  elements.activeRulesSummary.textContent = activeRulesText();
}

function placeTransformToolbar() {
  if (compactTransformPlacement.matches && !sideTransformPlacement.matches) {
    if (elements.transformToolbar.nextElementSibling !== elements.boardFrame) {
      elements.boardFrame.before(elements.transformToolbar);
    }
  } else if (elements.boardFrame.nextElementSibling !== elements.transformToolbar) {
    elements.boardFrame.after(elements.transformToolbar);
  }
  reserveToolbarRoom();
}

// Above the board, the toolbar has to fit on screen with it: the phone height
// fit reserved only the drop row, so a 6x7 Chaos board in landscape and a
// 10x4 one in portrait ran 38 and 67 px past the bottom of the screen.
// Beside the board, the board leaves it its width instead.
function reserveToolbarRoom() {
  const toolbar = elements.transformToolbar;
  const frame = elements.boardFrame;
  const shown = !toolbar.hidden;
  if (shown && toolbar.nextElementSibling === frame) {
    frame.style.setProperty('--toolbar-room', `${toolbar.offsetHeight}px`);
  } else {
    frame.style.removeProperty('--toolbar-room');
  }
  if (shown && sideTransformPlacement.matches) {
    // Rounded up from the fractional width: offsetWidth rounds, and a
    // reserve a fraction short wraps the toolbar below a board it sizes.
    const gap = Number.parseFloat(getComputedStyle(toolbar.parentElement).columnGap) || 0;
    frame.style.setProperty('--toolbar-side', `${Math.ceil(toolbar.getBoundingClientRect().width + gap)}px`);
  } else {
    frame.style.removeProperty('--toolbar-side');
  }
}

compactTransformPlacement.addEventListener?.('change', placeTransformToolbar);
sideTransformPlacement.addEventListener?.('change', placeTransformToolbar);
// Rewrapping changes the toolbar's size too, and only an observer sees that.
if (globalThis.ResizeObserver) new ResizeObserver(reserveToolbarRoom).observe(elements.transformToolbar);

function renderLayout() {
  document.body.classList.toggle('game-first', state.gameFirstLayout);
  elements.setupPanel.classList.toggle('is-collapsed', elements.settingsBody.hidden);
  // Shown or hidden here, before placeTransformToolbar measures it. When
  // renderActions showed it afterwards, only the ResizeObserver measured it,
  // at the next rendering update, and a layout read before that had no
  // reserve: CI's headless WebKit measured a tablet's 6x7 Chaos board 37 px
  // past the bottom of the screen.
  elements.transformToolbar.hidden = !state.config.chaosMode;
  placeTransformToolbar();
}

function setSettingsExpanded(expanded) {
  elements.settingsBody.hidden = !expanded;
  elements.settingsToggle.setAttribute('aria-expanded', String(expanded));
  elements.settingsToggle.textContent = expanded ? 'Hide settings' : 'Change rules';
  elements.setupTitle.textContent = expanded ? 'Choose the rules' : 'Current rules';
  renderLayout();
}

function makeSnapshot() { return snapshotRound(state); }
// Undo, a reload and a final move that could not be saved all restore here.
// A snapshot keeps the network's estimate only for the position it restores,
// one an AI move made (round-storage.js), so that estimate shows again. Undo
// and a reload begin a new version first; a failed save keeps the round's.
function restoreSnapshot(snapshot) {
  restoreRoundSnapshot(state, snapshot);
  if (neuralOutcome(state.lastSearch?.outcome)) {
    state.estimateFor = { version: state.version, moveCount: state.moveCount };
  }
}
function pushSnapshot(scoreReceipt = null) {
  state.history.push({ ...makeSnapshot(), scoreReceipt });
}

// Both storage notes stay in the page, empty while there is nothing to say
// (styles.css collapses them), and only their text changes. A status region
// that appears together with its text is often not read out, and after a
// failed save puts the final move back, this note is the only explanation.
let scoreStatusTimer = null;
// The store's warning that the scores are in this tab only (score-store.js).
// It holds for as long as the page is open, so the note goes back to it
// whenever another note is cleared.
let standingScoreWarning = '';
function scoreStorageStatus(message, tone = 'warning', { temporary = false, source = '' } = {}) {
  if (!message && standingScoreWarning) {
    scoreStorageStatus(standingScoreWarning);
    return;
  }
  const note = elements.scoreStorageStatus;
  clearTimeout(scoreStatusTimer);
  scoreStatusTimer = null;
  note.dataset.tone = tone;
  note.dataset.source = source;
  note.textContent = message ?? '';
  if (temporary && message) {
    scoreStatusTimer = setTimeout(() => {
      if (note.textContent === message) note.textContent = '';
    }, 4_000);
  }
}
function scoreWarning(message, { tone = 'warning', temporary = false, clearTone = null, source = '' } = {}) {
  const note = elements.scoreStorageStatus;
  if (clearTone && note.dataset.tone !== clearTone) return;
  // A background read has the note only while it is empty or holds a read's
  // own failure (refreshScores).
  if (source === 'read' && note.textContent && note.dataset.source !== 'read') return;
  // A warning is the store's. Any operation can be the one at which the store
  // gives up on storage, a background read among them, and an error note
  // explains a board or totals that a failed action left as they were. So
  // the warning waits behind an error note, and shows once the player's next
  // action that works, or a new round, clears it.
  if (message && tone === 'warning') {
    standingScoreWarning = message;
    if (note.textContent && note.dataset.tone === 'error') return;
  }
  scoreStorageStatus(message, tone, { temporary, source });
}
const scoreStore = createScoreStore({
  legacyScores: () => loadJson(SCORES_KEY, {}),
  retireLegacy: () => removeStored(SCORES_KEY),
  onWarning: scoreWarning,
});
let scoreRevision = -1;
function acceptScore(result) {
  if (result.revision >= scoreRevision) {
    scoreRevision = result.revision;
    state.scores = result.scores;
    renderScores();
  }
  if (result.changed) saveJson(SCORE_CHANGE_KEY, resultId());
  return result.receipt;
}
async function refreshScores() {
  try {
    acceptScore(await scoreStore.read());
    // A read shows its own failure and clears it, and touches no other note.
    // It runs whenever the tab is focused or shown, or another tab changes
    // the scores, and after a failed final move, Undo or Reset, the note
    // explains the board or totals the read leaves as they are. A failed
    // read that wrote over that note took it along when the next one cleared
    // its own.
    scoreWarning('', { source: 'read' });
  } catch (error) { scoreWarning(error.message, { tone: 'error', source: 'read' }); }
}

// --- the round in progress, kept across a crash or reload ----------------------

// A full storage used to reach only the console, and a reload then started a
// new round without warning.
const roundStore = createRoundStore({
  warn(message) {
    elements.roundStorageStatus.textContent = message;
  },
});

/**
 * Stores the round so a tab that crashes or reloads comes back to the same
 * board rather than an empty one. Keep a finished round only while its score
 * reversal is pending, so a reload can retry the same idempotent receipt.
 */
function saveRound() {
  if ((state.status !== 'playing' && !state.pendingScoreUndo) || state.history.length < 1) {
    clearRound();
    return;
  }
  roundStore.save({
    version: ROUND_FORMAT,
    roundId: state.roundId,
    pendingScoreUndo: state.pendingScoreUndo,
    unsettledResults: state.unsettledResults,
    config: state.config,
    touchHintDismissed: state.touchHintDismissed,
    useChaosPolicy: state.useChaosPolicy,
    history: state.history,
  });
}

function clearRound() {
  roundStore.clear(state.roundId);
}

/** Resumes a saved round when it matches the current rules; true when it did.
 * `resumeNeural` says the player asked for this reload (reloadPage). */
function restoreSavedRound(stored, { resumeNeural = false } = {}) {
  const saved = upgradeSavedRound(stored);
  if (!saved) return false;
  const config = normalizeConfig(saved.config ?? {});
  // A round saved under a Connect length the settings no longer offer
  // (Connect-6 until 2026-09-14) must not resume as a different game:
  // normalisation would silently change its winning length mid-round.
  if (Number.isInteger(saved.config?.connect) && saved.config.connect !== config.connect) return false;
  const last = saved.history[saved.history.length - 1];
  if (!sameConfig(config, state.config) || !validSnapshot(last, config) || (last.status !== 'playing' && saved.pendingScoreUndo !== true)) {
    return false;
  }
  if (!saved.history.every((snapshot) => validSnapshot(snapshot, config))) return false;
  cancelAiSearch();
  state.version += 1;
  state.history = saved.history;
  // Older saves have no provenance; treat them as general search, not a
  // certified-policy round. Keep the decision across every Undo in this round.
  state.useChaosPolicy = config.opponent === 'brutal' && saved.useChaosPolicy === true;
  state.pendingScoreUndo = saved.pendingScoreUndo === true;
  state.unsettledResults = Array.isArray(saved.unsettledResults)
    ? saved.unsettledResults.filter((id) => typeof id === 'string' && /^[a-zA-Z0-9._:-]{1,128}$/.test(id)).slice(-16)
    : [];
  state.roundId = typeof saved.roundId === 'string' && /^[a-zA-Z0-9._:-]{1,128}$/.test(saved.roundId)
    ? saved.roundId : resultId();
  restoreSnapshot(last);
  state.touchHintDismissed = Boolean(saved.touchHintDismissed);
  state.busy = false;
  state.aiThinking = false;
  state.aiError = null;
  // Keep recovery idempotent: another reload must restore this same position.
  saveRound();
  renderAll();
  if (state.status === 'playing' && isAiGame() && state.currentPlayer === YELLOW) {
    if (state.config.opponent === 'neural' && !resumeNeural) {
      // A process kill never reaches the worker's error handler. Automatically
      // retrying this move on startup can crash Safari over and over again.
      // A Reload the player pressed plays on, once: a crash during that move
      // reloads without the request and stops here.
      stopAiWithError('The page reloaded during the neural turn. Your board is restored. Retry to continue, or choose another opponent.');
    } else requestAiMove();
  }
  return true;
}

function currentRepetitionCount() {
  const key = positionKey(
    state.board,
    state.currentPlayer,
    state.config.connect,
    state.config.chaosMode,
  );
  return state.repetitionCounts.get(key) ?? 0;
}

/**
 * Keeps what the AI has loaded while the rules stay the same, so a new round,
 * Play again or Undo reuses the verified tables and the network instead of
 * loading them again. Tables belong to one board and role, so other rules or
 * another opponent release the classic worker; the network plays every
 * board, so only leaving the neural opponent releases it.
 */
function releaseAiFor(previousConfig) {
  if (!sameConfig(previousConfig, state.config)) disposeAiWorker();
  if (state.config.opponent !== 'neural') invalidateNeuralNetwork();
}

function startRound(config = state.config, options = {}) {
  const {
    collapseSettings = state.gameFirstLayout,
    scrollToGame = false,
    activateGameFirst = false,
    initializing = false,
  } = options;

  cancelAiSearch();
  closeResultDialog();
  clearBoardAnimations();

  const previousConfig = state.config;
  state.config = normalizeConfig(config);
  releaseAiFor(previousConfig);
  state.useChaosPolicy = state.config.opponent === 'brutal';
  if (activateGameFirst) state.gameFirstLayout = true;
  populateSettingsForm(state.config);
  saveJson(SETTINGS_KEY, state.config);

  state.version += 1;
  state.board = createBoard(state.config.rows, state.config.cols);
  state.currentPlayer = state.config.startingPlayer;
  state.status = 'playing';
  state.winner = EMPTY;
  state.winningCells = [];
  state.simultaneousWin = false;
  state.drawReason = null;
  state.lastMove = null;
  state.lastMover = null;
  state.moveCount = 0;
  state.selectedColumn = Math.floor(state.config.cols / 2);
  state.repetitionCounts = new Map();
  state.busy = false;
  state.aiThinking = false;
  state.dropAnimation = null;
  state.lastSearch = null;
  state.liveSearch = null;
  state.aiError = null;
  state.history = [];
  state.roundId = resultId();
  state.pendingScoreUndo = false;
  state.unsettledResults = [];
  state.scoreSaveFailed = false;
  // The notes of the last round's failures go with it; a read clears only
  // its own (refreshScores).
  scoreWarning('', { clearTone: 'error' });
  void refreshScores();

  const initialKey = positionKey(
    state.board,
    state.currentPlayer,
    state.config.connect,
    state.config.chaosMode,
  );
  state.repetitionCounts.set(initialKey, 1);
  pushSnapshot();
  // Do not overwrite a saved game or launch an opening AI move until startup
  // has tried restoring it. Save even move zero: neural startup can crash too.
  if (!initializing) saveRound();
  setSettingsExpanded(!collapseSettings);
  renderAll();

  if (scrollToGame) {
    requestAnimationFrame(() => {
      elements.gamePanel.scrollIntoView({
        behavior: reducedMotion ? 'auto' : 'smooth',
        block: 'start',
      });
      elements.board.focus({ preventScroll: true });
    });
  }

  if (!initializing && isAiGame() && state.currentPlayer === YELLOW) requestAiMove();
}

function applySettingsAndStartRound() {
  if (!settings.canApply({ report: true })) return;
  startRound(readSettingsForm(), {
    collapseSettings: true,
    scrollToGame: true,
    activateGameFirst: true,
  });
}

function restartRound() {
  startRound(state.config, { collapseSettings: elements.settingsBody.hidden });
}

function canHumanAct() {
  return state.status === 'playing'
    && !state.busy
    && !state.aiThinking
    && (!isAiGame() || state.currentPlayer === RED);
}

function findUndoIndex() {
  if (state.history.length < 2) return -1;
  if (!isAiGame()) return state.history.length - 2;

  for (let index = state.history.length - 2; index >= 0; index -= 1) {
    const snapshot = state.history[index];
    if (snapshot.status === 'playing' && snapshot.currentPlayer === RED) return index;
  }
  return -1;
}

async function undoTurn() {
  if (state.busy) return;
  const targetIndex = findUndoIndex();
  if (targetIndex < 0) return;
  const receipts = state.history.slice(targetIndex + 1).map((snapshot) => snapshot.scoreReceipt).filter(Boolean);
  cancelAiSearch();
  closeResultDialog();
  clearBoardAnimations();
  state.version += 1;
  const version = state.version;
  state.busy = true;
  state.pendingScoreUndo = receipts.length > 0;
  if (state.pendingScoreUndo) saveRound();
  renderAll();
  // Keep the board, history and reversal receipts intact until the score
  // transaction commits. On abort the same Undo must still be retryable,
  // including after a reload. Pre-reset receipts remain harmless no-ops.
  try {
    if (receipts.length) acceptScore(await scoreStore.undo(receipts));
    scoreWarning('', { clearTone: 'error' });
  } catch (error) {
    scoreWarning(error.message, { tone: 'error' });
    if (version === state.version) {
      state.busy = false;
      renderAll();
    }
    return;
  }
  // Restart/rule changes may have opened another round while storage ran.
  if (version !== state.version) return;
  state.pendingScoreUndo = false;
  state.history = state.history.slice(0, targetIndex + 1);
  restoreSnapshot(state.history[targetIndex]);
  state.busy = false;
  state.aiThinking = false;
  state.aiError = null;
  saveRound();
  renderAll();
}

let resetScoreConfirmTimer = null;
function disarmResetScore() {
  clearTimeout(resetScoreConfirmTimer);
  resetScoreConfirmTimer = null;
  delete elements.resetScoreButton.dataset.confirming;
  elements.resetScoreButton.textContent = 'Reset score';
}

function armResetScore() {
  clearTimeout(resetScoreConfirmTimer);
  elements.resetScoreButton.dataset.confirming = 'true';
  elements.resetScoreButton.textContent = 'Confirm reset';
  resetScoreConfirmTimer = setTimeout(disarmResetScore, 4_000);
}

async function resetScores() {
  if (elements.resetScoreButton.dataset.confirming !== 'true') {
    armResetScore();
    return;
  }
  disarmResetScore();
  elements.resetScoreButton.disabled = true;
  try { acceptScore(await scoreStore.reset()); scoreWarning('', { clearTone: 'error' }); }
  catch (error) { scoreWarning(error.message, { tone: 'error' }); }
  finally { elements.resetScoreButton.disabled = false; }
}

function renderAll() {
  renderLayout();
  renderActiveRulesSummary();
  renderScores();
  renderStatus();
  renderActions();
  renderBoard();
  renderEvaluation();
  renderGuidance();
}

function renderScores() {
  // Unknown until the ledger's first answer (scoreRevision is then >= 0).
  const shown = (value) => (scoreRevision < 0 ? '–' : String(value));
  elements.redScore.textContent = shown(state.scores[RED]);
  elements.yellowScore.textContent = shown(state.scores[YELLOW]);
  elements.drawScore.textContent = shown(state.scores.draw);
  elements.yellowScoreLabel.textContent = isAiGame() ? 'AI' : 'Yellow';
}

function statusMessage() {
  if (state.aiThinking && state.liveSearch?.solver === 'data-loading') return 'Loading AI data…';
  if (state.status === 'won') return `${playerName(state.winner)} wins!`;
  if (state.status === 'draw') {
    return state.drawReason === 'repetition' ? 'Draw by repetition' : 'Draw — board full';
  }
  if (state.aiError) return 'AI unavailable';
  if (state.aiThinking) return 'AI is thinking…';
  if (state.busy && state.lastMover) return `${playerName(state.lastMover)} is moving…`;

  return `${playerName(state.currentPlayer)} to move`;
}

function renderStatus() {
  const displayPlayer = state.status === 'won' ? state.winner : state.currentPlayer;
  elements.statusDisc.className = `turn-disc ${playerClass(displayPlayer || RED)}`;
  elements.statusText.textContent = statusMessage();
  // The reason lives in the collapsed AI details; "AI unavailable" alone
  // reads as a dead end, so the reason is repeated right under the status.
  elements.aiErrorText.hidden = !state.aiError;
  elements.aiErrorText.textContent = state.aiError ?? '';
  elements.thinkingIndicator.classList.toggle('is-idle', !state.aiThinking);
  if (state.aiThinking && state.liveSearch) {
    const { solver } = state.liveSearch;
    if (solver === 'perfect-strategy') {
      elements.thinkingProgress.textContent = 'Verified perfect move';
    } else if (solver === 'perfect-classic-policy') {
      elements.thinkingProgress.textContent = 'Verified perfect policy move';
    } else if (solver === 'perfect-chaos-complete') {
      elements.thinkingProgress.textContent = 'Complete Chaos certificate move';
    } else if (solver === 'perfect-book') {
      elements.thinkingProgress.textContent = 'Exact opening-book move';
    } else if (solver === 'bitboard-exact' || solver === 'classic-exact') {
      elements.thinkingProgress.textContent = state.liveSearch.nodes > 0
        ? `Exact solve · ${numberFormatter.format(state.liveSearch.nodes)} positions`
        : 'Exact solve to the end';
    } else if (solver === 'chaos-certified-prefix') {
      elements.thinkingProgress.textContent = 'Certified Chaos policy move';
    } else if (solver === 'terminal') {
      elements.thinkingProgress.textContent = 'Immediate result';
    } else if (solver === 'chaos-exact-graph' && state.liveSearch.nodes === 0) {
      // The exact endgame plays a win on the spot before it builds a graph
      // (ai.js), so no search ran; a built graph counts at least its root.
      elements.thinkingProgress.textContent = 'Immediate win';
    } else if (solver === 'data-loading' || solver === 'neural-loading' || solver === 'neural-searching') {
      elements.thinkingProgress.textContent = state.liveSearch.note ?? 'Neural opponent';
    } else {
      const label = solver === 'chaos-bounded-proof' || solver === 'chaos-search+bounded-proof'
        ? 'Bounded proof · ' : '';
      elements.thinkingProgress.textContent = `${label}Depth ${state.liveSearch.depth} · ${numberFormatter.format(state.liveSearch.nodes)} positions`;
    }
  } else {
    elements.thinkingProgress.textContent = '';
  }
  renderThinkingBar();

  const dimensions = boardDimensions(state.board);
  const repetition = currentRepetitionCount();
  const pieces = [`Move ${state.moveCount}`, `${dimensions.rows}×${dimensions.cols}`, `Connect ${state.config.connect}`];
  if (repetition >= 2 && state.status === 'playing') pieces.push(`position ${repetition}/3`);
  elements.moveInfo.textContent = pieces.join(' · ');
}

/**
 * A progress bar under the status while the AI searches, and a way out of
 * a long search: Move now plays the best move found so far. A neural search
 * may run on to its minimum first (neural-app.js), so once pressed the
 * button says the move is coming instead of inviting another press.
 */
function renderThinkingBar() {
  const live = state.aiThinking ? state.liveSearch : null;
  const searching = Boolean(live) && !['neural-loading', 'data-loading'].includes(live.solver);
  elements.thinkingBarRow.hidden = !searching;
  if (!searching) return;
  const fraction = live.fraction
    ?? (live.maximumDepth > 0 ? Math.min(1, (live.depth ?? 0) / live.maximumDepth) : null);
  if (fraction === null || !Number.isFinite(fraction)) elements.thinkingBar.removeAttribute('value');
  else elements.thinkingBar.value = fraction;
  const neural = live.solver === 'neural-searching';
  elements.moveNowButton.hidden = !(neural || isLegalAiAction(live.action));
  elements.moveNowButton.disabled = state.moveNowRequested;
  elements.moveNowButton.textContent = state.moveNowRequested ? 'Moving…' : 'Move now';
  // Only a neural search has a minimum; any other plays its move at once.
  elements.moveNowButton.title = state.moveNowRequested ? 'The AI moves once its search has its minimum'
    : `Play the best move found so far${neural ? ', once the search has its minimum' : ''}`;
}

function moveNow() {
  if (!state.aiThinking || !state.aiRequest) return;
  const live = state.liveSearch;
  if (live?.solver === 'neural-searching') {
    // The search stops at its next simulation, or once it has its minimum.
    state.moveNowRequested = true;
    // A disabled button loses its focus to the top of the page; the board
    // keeps it instead, as it does for Retry, and announces the press as it
    // takes the focus. A tap that never focused the button announces it here.
    const heldFocus = document.activeElement === elements.moveNowButton;
    renderThinkingBar();
    if (heldFocus) elements.board.focus({ preventScroll: true });
    else announceSelectedColumn();
    return;
  }
  if (!live || !isLegalAiAction(live.action)) return;
  const summary = searchSummary({ ...live, solved: false });
  cancelAiSearch();
  state.lastSearch = summary;
  state.aiError = null;
  renderAiState();
  void performAction(live.action, 'ai');
}

function renderActions() {
  const humanCanMove = canHumanAct();
  const chaosAvailable = state.config.chaosMode;
  const undoIndex = findUndoIndex();

  elements.undoButton.disabled = undoIndex < 0 || state.busy;
  elements.chaosKeyboardHelp.hidden = !chaosAvailable;

  const disableChaos = !chaosAvailable || !humanCanMove;
  elements.flipButton.disabled = disableChaos;
  elements.rotateCcwButton.disabled = disableChaos;
  elements.rotateCwButton.disabled = disableChaos;
}

function renderGhostPreview() {
  // The drop row inherits --cols from the board frame (renderBoard).
  const visible = canHumanAct() && canDrop(state.board, state.selectedColumn);
  elements.columnControls.style.setProperty('--selected-column', String(state.selectedColumn));
  elements.ghostDisc.className = `ghost-disc ${playerClass(state.currentPlayer)}`;
  elements.ghostDisc.hidden = !visible;
}

function updateActiveDescendant() {
  const landingRow = getDropRow(state.board, state.selectedColumn);
  for (const cell of elements.board.querySelectorAll('.cell[aria-selected="true"]')) {
    cell.removeAttribute('aria-selected');
  }
  if (!canHumanAct() || landingRow < 0) {
    elements.board.removeAttribute('aria-activedescendant');
    return;
  }
  const id = `cell-${landingRow}-${state.selectedColumn}`;
  const activeCell = document.getElementById(id);
  if (!activeCell) return;
  activeCell.setAttribute('aria-selected', 'true');
  elements.board.setAttribute('aria-activedescendant', id);
}

function renderBoardAvailability() {
  const humanCanMove = canHumanAct();
  elements.board.setAttribute('aria-disabled', String(!humanCanMove));
  elements.boardInstructions.textContent = humanCanMove
    ? 'Use the left and right arrow keys to choose a column, then Enter or Space to drop. On a touch screen, tap anywhere in a column.'
    : (state.aiThinking ? 'AI is thinking. Board controls are temporarily unavailable.'
      : 'Board controls are temporarily unavailable.');
  elements.keyboardHelp.hidden = !humanCanMove;
}

function renderBoard() {
  const { rows, cols } = boardDimensions(state.board);
  state.selectedColumn = Math.max(0, Math.min(cols - 1, state.selectedColumn));

  elements.boardFrame.classList.remove(...COLUMN_CLASSES);
  elements.boardFrame.classList.add(`cols-${cols}`);
  elements.boardFrame.style.setProperty('--cols', String(cols));
  elements.boardFrame.style.setProperty('--rows', String(rows));
  elements.board.setAttribute('aria-rowcount', String(rows));
  elements.board.setAttribute('aria-colcount', String(cols));
  elements.board.setAttribute('aria-busy', String(state.busy || state.aiThinking));
  elements.board.setAttribute('aria-label', `${rows} by ${cols} Connect ${state.config.connect} board`);
  renderBoardAvailability();

  const winning = new Set(state.winningCells.map(([row, column]) => `${row},${column}`));
  const boardFragment = document.createDocumentFragment();

  for (let row = 0; row < rows; row += 1) {
    const rowElement = document.createElement('div');
    rowElement.className = 'board-row';
    rowElement.setAttribute('role', 'row');

    for (let column = 0; column < cols; column += 1) {
      const value = state.board[row][column];
      const cell = document.createElement('div');
      cell.id = `cell-${row}-${column}`;
      cell.className = 'cell';
      cell.dataset.row = String(row);
      cell.dataset.column = String(column);
      cell.setAttribute('role', 'gridcell');
      cell.setAttribute('aria-rowindex', String(row + 1));
      cell.setAttribute('aria-colindex', String(column + 1));

      if (value === RED) cell.classList.add('red');
      if (value === YELLOW) cell.classList.add('yellow');
      if (value === EMPTY && column === state.selectedColumn && canHumanAct()) {
        cell.classList.add('selected-column');
      }
      if (state.lastMove?.row === row && state.lastMove?.column === column) {
        cell.classList.add('last-move');
      }
      if (winning.has(`${row},${column}`)) cell.classList.add('winning');
      if (state.dropAnimation?.row === row && state.dropAnimation?.column === column) {
        cell.classList.add('dropping');
      }

      const cellDescription = value === EMPTY ? 'empty' : `${playerName(value)} piece`;
      cell.setAttribute('aria-label', `Row ${row + 1}, column ${column + 1}: ${cellDescription}`);
      rowElement.append(cell);
    }

    boardFragment.append(rowElement);
  }

  elements.board.replaceChildren(boardFragment);
  renderGhostPreview();
  updateActiveDescendant();
}

function renderBoardSelection() {
  const humanCanMove = canHumanAct();
  for (const cell of elements.board.querySelectorAll('.cell')) {
    const selected = Number(cell.dataset.column) === state.selectedColumn
      && !cell.classList.contains('red')
      && !cell.classList.contains('yellow')
      && humanCanMove;
    cell.classList.toggle('selected-column', selected);
  }
  renderGhostPreview();
  updateActiveDescendant();
}

function announceSelectedColumn() {
  if (!canHumanAct()) {
    // The thinking line is hidden from screen readers, so a press of Move now
    // is confirmed here: a neural search may run on for seconds to its
    // minimum first (neural-app.js).
    const thinking = state.moveNowRequested
      ? 'Move now: the AI moves once its search has its minimum.' : 'AI is thinking.';
    elements.selectedColumnStatus.textContent = state.aiThinking
      ? `${thinking} Board controls are temporarily unavailable.`
      : 'Board controls are temporarily unavailable.';
    return;
  }
  const row = getDropRow(state.board, state.selectedColumn);
  elements.selectedColumnStatus.textContent = row < 0
    ? `Column ${state.selectedColumn + 1} is full.`
    : `Column ${state.selectedColumn + 1} selected. Press Enter or Space to drop.`;
}

function renderGuidance() {
  elements.touchHelp.hidden = !coarsePointer.matches || !canHumanAct();
  elements.touchHelp.classList.toggle('is-dismissed', state.touchHintDismissed);
}

function setAnalysisMode(mode) {
  elements.evaluationPanel.dataset.analysisMode = mode;
  // The network's estimate shares the heuristic's bar.
  elements.evaluationBalance.hidden = mode !== 'heuristic' && mode !== 'neural';
  elements.exactResult.hidden = mode !== 'exact';
  // Only a network estimate can show the network alone, when the search
  // reported it (renderEvaluation).
  elements.evaluationNetwork.hidden = true;
}

function renderAiRecovery() {
  const visible = isAiGame() && Boolean(state.aiError);
  // Retry, Use Brutal and Undo each hide these controls; the focus they held
  // goes on to the board, not back to the top of the page.
  const heldFocus = !visible && elements.aiRecovery.contains(document.activeElement);
  elements.aiRecovery.hidden = !visible;
  if (heldFocus) elements.board.focus({ preventScroll: true });
  if (!visible) return;
  // A page a deploy left behind can only reload: Retry or Brutal would load
  // code from the newer site and stop here again.
  const outdated = state.aiError === RELOAD_MESSAGE;
  elements.retryAiButton.hidden = outdated;
  elements.reloadPageButton.hidden = !outdated;
  elements.retryAiButton.disabled = state.status !== 'playing'
    || state.currentPlayer !== YELLOW
    || state.aiThinking;
  elements.switchBrutalButton.hidden = outdated
    || (state.config.opponent !== 'perfect' && state.config.opponent !== 'neural');
  elements.undoAiButton.disabled = findUndoIndex() < 0;
}

function renderEvaluation() {
  renderAiRecovery();
  const visible = isAiGame();
  elements.evaluationPanel.hidden = !visible;
  if (!visible) return;

  const search = state.aiThinking ? state.liveSearch : state.lastSearch;
  // The live estimate while the network thinks, then the one for the
  // position its move made; none for any other position.
  const neuralEstimate = state.config.opponent === 'neural'
    ? currentNeuralEstimate(search, state.estimateFor, state) : null;
  if (state.aiError) {
    setAnalysisMode('error');
    elements.evaluationLabel.textContent = 'Analysis unavailable';
    // A page a deploy left behind shows Reload in place of Retry (renderAiRecovery).
    elements.evaluationDescription.textContent = state.aiError === RELOAD_MESSAGE
      ? 'Reload the page from the status line.' : 'Retry or change opponent from the status line.';
  } else if (state.config.opponent === 'perfect' || searchIsExact(search)
      || (state.aiThinking && searchUsesExactSolver(search)) || state.status !== 'playing') {
    const copy = exactAnalysisCopy({ status: state.status, winner: state.winner, search, thinking: state.aiThinking });
    setAnalysisMode('exact');
    elements.evaluationLabel.textContent = copy.label;
    elements.evaluationDescription.textContent = copy.description;
    elements.exactBadge.textContent = copy.badge;
    elements.exactResultText.textContent = copy.text;
  } else if (neuralEstimate) {
    const copy = neuralEstimateCopy(neuralEstimate);
    setAnalysisMode('neural');
    elements.evaluationLabel.textContent = copy.label;
    elements.evaluationDescription.textContent = copy.description;
    elements.evaluationBalance.style.setProperty('--you-share', `${copy.youShare}%`);
    elements.evaluationBalance.setAttribute('aria-label', copy.text);
    // The search's figure is a mean over its simulations; under it, smaller,
    // what the network alone says about the board on screen.
    if (copy.network) {
      elements.evaluationNetwork.textContent = copy.network;
      elements.evaluationNetwork.hidden = false;
    }
  } else {
    // Finished games take the exact branch above, so only live play is here.
    setAnalysisMode('heuristic');
    const score = evaluateBoard(state.board, state.config.connect, YELLOW);
    const boundedScore = Math.max(-12_000, Math.min(12_000, score));
    const yellowShare = 1 / (1 + Math.exp(-boundedScore / 1_800));
    const redPercent = Math.round((1 - yellowShare) * 100);
    let label;
    if (score > 2_500) label = 'AI ahead';
    else if (score > 500) label = 'AI slight edge';
    else if (score < -2_500) label = 'You are ahead';
    else if (score < -500) label = 'You have a slight edge';
    else label = 'Even';

    elements.evaluationLabel.textContent = label;
    const estimate = 'Heuristic position estimate';
    elements.evaluationDescription.textContent = estimate;
    elements.evaluationBalance.style.setProperty('--you-share', `${redPercent}%`);
    elements.evaluationBalance.setAttribute('aria-label', `${estimate}: ${label.toLowerCase()}`);
  }

  renderSearchInfo();
}

function renderSearchInfo() {
  if (state.liveSearch?.solver === 'data-loading') {
    elements.searchInfo.textContent = state.liveSearch.note;
    return;
  }
  const search = state.aiThinking ? state.liveSearch : state.lastSearch;
  const neuralInfo = neuralSearchInfo(search);
  if (state.aiError) {
    elements.searchInfo.textContent = state.aiError;
  } else if (state.aiThinking && !search) {
    elements.searchInfo.textContent = state.config.opponent === 'neural'
      ? 'Preparing the neural opponent…'
      : 'Loading exact data in a background worker…';
  } else if (neuralInfo !== null) {
    elements.searchInfo.textContent = neuralInfo;
  } else if (search) {
    const details = [];
    if (search.solver === 'perfect-strategy') {
      details.push('Perfect strategy', 'Game-theoretically exact');
      if (search.strategyEntryCount) {
        details.push(`${numberFormatter.format(search.strategyEntryCount)} verified decisions`);
      }
    } else if (search.solver === 'perfect-book') {
      details.push('Perfect book', 'Exact move');
      if (search.bookEntryCount) {
        details.push(`${numberFormatter.format(search.bookEntryCount)} solved openings`);
      }
    } else if (search.solver === 'chaos-exact-graph' && search.nodes === 0) {
      // The exact endgame plays a win on the spot before it builds a graph
      // (ai.js), so no retrograde analysis ran; a built graph counts at
      // least its root.
      details.push('Exact Chaos endgame', 'Immediate win');
    } else if (search.solver === 'chaos-exact-graph') {
      details.push('Exact Chaos retrograde', `${numberFormatter.format(search.nodes)} states`);
      if (search.depth > 0 && search.score !== 0) {
        details.push(`forced result within ${numberFormatter.format(search.depth)} plies`);
      } else {
        details.push('cycle-safe draw analysis');
      }
    } else if (search.solver === 'chaos-certified-prefix') {
      details.push(
        'Certified Chaos policy',
        `Policy layer ${numberFormatter.format(search.certifiedFromPieces ?? 0)}→${numberFormatter.format(search.certifiedThroughPieces ?? 8)} pieces`,
      );
      if (search.strategyEntryCount) {
        details.push(`${numberFormatter.format(search.strategyEntryCount)} verified decisions`);
      }
    } else if (search.solver === 'perfect-classic-policy') {
      details.push('Perfect classic policy', 'Game-theoretically exact');
      if (search.strategyEntryCount) {
        details.push(`${numberFormatter.format(search.strategyEntryCount)} verified decisions`);
      }
    } else if (search.solver === 'perfect-chaos-complete') {
      details.push('Complete Chaos certificate', search.proofScope === 'board-only'
        ? 'Board-only value; repetition history may change the result' : 'Game-theoretically exact');
      if (search.strategyEntryCount) {
        details.push(`${numberFormatter.format(search.strategyEntryCount)} verified decisions`);
      }
    } else if (search.solver === 'classic-exact') {
      details.push('Exact classic solve', `${numberFormatter.format(search.depth)} cells left`);
      if (search.nodes > 0) details.push(`${numberFormatter.format(search.nodes)} positions`);
    } else if (search.solver === 'terminal') {
      details.push('Immediate result');
    } else if (search.solver === 'neural' && search.nodes === 0) {
      // A win in one is played without a search. A search runs simulations,
      // even one that has all it asks for from the search before.
      details.push('Neural opponent', 'Immediate win');
    } else if (search.solver === 'neural') {
      details.push(
        'Neural network',
        `${numberFormatter.format(search.nodes)} simulations`,
        search.backend === 'webgpu' ? 'on the GPU' : 'on the CPU',
        `${(search.elapsedMs / 1_000).toFixed(1)}s`,
      );
    } else {
      const seconds = search.elapsedMs / 1_000;
      const rate = search.elapsedMs > 0 ? Math.round(search.nodes / seconds) : 0;
      if (search.solver === 'bitboard-exact') details.push('Exact terminal solve');
      else if (search.solver === 'chaos-bounded-proof' || search.solver === 'chaos-search+bounded-proof') {
        details.push(search.solved ? 'Bounded Chaos proof, solved' : 'Bounded Chaos proof');
      } else if (search.solver === 'bitboard') details.push(search.solved ? 'Bitboard solved' : 'Bitboard');
      else if (search.solved) details.push('Solved');
      if (search.solver !== 'bitboard-exact') details.push(`Depth ${search.depth}`);
      details.push(
        `${numberFormatter.format(search.nodes)} positions`,
        `${seconds.toFixed(seconds >= 1 ? 1 : 2)}s`,
      );
      if (rate > 0) details.push(`${numberFormatter.format(rate)}/s`);
    }
    elements.searchInfo.textContent = details.join(' · ');
  } else {
    elements.searchInfo.textContent = 'The AI has not searched yet.';
  }
}

function clearBoardAnimations() {
  elements.boardFrame.classList.remove(...ANIMATION_CLASSES);
}

function animationPlan(action) {
  return TRANSFORM_ANIMATIONS[action.type] ?? null;
}

function pause(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, reducedMotion ? 0 : milliseconds));
}

async function performAction(action, source = 'human') {
  if (!action || state.status !== 'playing' || state.busy) return;
  if (source === 'human' && !canHumanAct()) return;
  if (action.type === ACTION_DROP && !canDrop(state.board, action.column)) return;
  if (action.type !== ACTION_DROP && !state.config.chaosMode) return;

  if (source === 'human' && !state.touchHintDismissed) {
    state.touchHintDismissed = true;
    renderGuidance();
  }

  const actor = state.currentPlayer;
  const result = applyAction(state.board, action, actor);
  if (!result) return;
  if (source === 'human') state.lastSearch = null; // Previous proofs describe a different position.

  const roundVersion = state.version;
  state.busy = true;
  state.lastMover = actor;
  renderStatus();
  renderActions();

  const animation = animationPlan(action);
  if (animation) {
    clearBoardAnimations();
    elements.boardFrame.classList.add(animation.outClass);
    await pause(animation.outMs);
    if (roundVersion !== state.version) return;
  }

  state.board = result.board;
  state.moveCount += 1;
  state.lastMove = action.type === ACTION_DROP
    ? { row: result.row, column: result.column }
    : null;
  state.dropAnimation = action.type === ACTION_DROP
    ? { row: result.row, column: result.column }
    : null;
  renderAll();

  if (animation) {
    elements.boardFrame.classList.remove(animation.outClass);
    elements.boardFrame.classList.add(animation.inClass);
    await pause(animation.inMs);
    if (roundVersion !== state.version) return;
    elements.boardFrame.classList.remove(animation.inClass);
  } else {
    await pause(360);
  }
  if (roundVersion !== state.version) return;
  state.dropAnimation = null;

  const outcome = resolveActionOutcome(
    state.board,
    state.config.connect,
    actor,
    action.type,
    action.type === ACTION_DROP ? { row: result.row, column: result.column } : null,
  );
  let scoreWinner = null;

  if (outcome.status === 'won') {
    state.status = 'won';
    state.winner = outcome.winner;
    state.winningCells = outcome.winningCells;
    state.simultaneousWin = outcome.simultaneousWin;
    scoreWinner = outcome.winner;
  } else if (outcome.status === 'draw') {
    state.status = 'draw';
    state.drawReason = 'full';
    scoreWinner = 'draw';
  } else {
    state.currentPlayer = otherPlayer(actor);
    const key = positionKey(
      state.board,
      state.currentPlayer,
      state.config.connect,
      state.config.chaosMode,
    );
    const repetitions = (state.repetitionCounts.get(key) ?? 0) + 1;
    state.repetitionCounts.set(key, repetitions);

    if (repetitions >= 3) {
      state.status = 'draw';
      state.drawReason = 'repetition';
      scoreWinner = 'draw';
    }
  }

  if (source === 'ai' && state.lastSearch) {
    state.lastSearch.positionKey = positionKey(state.board, state.currentPlayer, state.config.connect, state.config.chaosMode);
  }
  if (source === 'ai') announceAiAction(action);
  let receipt = null;
  if (scoreWinner !== null) {
    const result = finishedResultId();
    try {
      const recorded = await scoreStore.record(result, scoreWinner, state.unsettledResults);
      receipt = acceptScore(recorded);
      if (roundVersion === state.version) state.unsettledResults = [];
      scoreWarning('', { clearTone: 'error' });
      if (roundVersion === state.version && state.scoreSaveFailed) {
        state.scoreSaveFailed = false;
        // A result kept in this tab only is not saved: that warning stays up.
        if (recorded.persistent) {
          scoreWarning('The round result was saved successfully.', { tone: 'success', temporary: true });
        }
      }
    } catch (error) {
      // Do not commit a finished board without its score receipt. The last
      // playable snapshot remains saved, so replaying the move (even after a
      // reload) retries the same idempotent round result instead of losing it.
      if (roundVersion !== state.version) return;
      state.unsettledResults = [...state.unsettledResults, result].slice(-16);
      restoreSnapshot(state.history[state.history.length - 1]);
      state.busy = false;
      saveRound();
      const detail = error instanceof Error ? error.message : String(error);
      if (source === 'ai') {
        stopAiWithError(`The final move could not be saved and was undone: ${detail} Retry the AI move.`);
      } else {
        state.scoreSaveFailed = true;
        scoreWarning(`The final move could not be saved and was undone: ${detail} Play the move again to retry.`, { tone: 'error' });
        renderAll();
      }
      return;
    }
  }
  if (roundVersion !== state.version) return;
  state.busy = false;
  pushSnapshot(receipt);
  saveRound();
  renderAll();

  if (state.status !== 'playing') {
    await pause(260);
    if (roundVersion === state.version) showResultDialog();
  } else if (isAiGame() && state.currentPlayer === YELLOW) {
    requestAiMove();
  }
}

function fnv1a(text) {
  let hash = 0x811c9dc5;
  for (let index = 0; index < text.length; index += 1) {
    hash = Math.imul(hash ^ text.charCodeAt(index), 0x01000193) >>> 0;
  }
  return hash.toString(16).padStart(8, '0');
}

/**
 * The id a finished round's result is recorded under: the round, plus where
 * it ended. A second tab that resumed the same saved round, or a duplicated
 * tab, shares the round id. With the ending in the id, two different endings
 * count as two results, while a retry of the same ending stays idempotent.
 */
function finishedResultId() {
  const round = state.roundId.length <= 100 ? state.roundId : fnv1a(state.roundId);
  const ending = positionKey(state.board, state.currentPlayer, state.config.connect, state.config.chaosMode);
  return `${round}:${state.moveCount}:${fnv1a(ending)}`;
}

/** What the AI just did, for screen readers: the board changed under them. */
function announceAiAction(action) {
  const text = action.type === ACTION_DROP ? `AI dropped a disc in column ${action.column + 1}.`
    : action.type === ACTION_FLIP ? 'AI flipped the board.'
      : action.type === ACTION_ROTATE_CW ? 'AI rotated the board clockwise.'
        : action.type === ACTION_ROTATE_CCW ? 'AI rotated the board counter-clockwise.' : '';
  if (text) elements.selectedColumnStatus.textContent = text;
}

function isLegalAiAction(action) {
  return legalActions(state.board, state.config.chaosMode).some((candidate) => (
    candidate.type === action?.type
      && (candidate.type !== ACTION_DROP || candidate.column === action.column)
  ));
}

function disposeAiWorker(worker = state.aiWorker) {
  if (!worker) return;
  worker.terminate();
  if (state.aiWorker === worker) {
    state.aiWorker = null;
    clearTimeout(aiWorkerIdleTimer);
    // Transferred table bytes live in this worker, not in a guaranteed HTTP cache.
    loadedExactTables.clear();
  }
}

// An idle classic worker keeps its verified tables - 36 MB for the largest
// Perfect Chaos board - for the next request. Like the neural worker's, the
// memory goes back once nobody has asked for a move in two minutes.
const AI_WORKER_IDLE_MS = 120_000;
let aiWorkerIdleTimer = null;

function retainIdleAiWorker() {
  clearTimeout(aiWorkerIdleTimer);
  if (state.aiWorker) aiWorkerIdleTimer = setTimeout(() => disposeAiWorker(), AI_WORKER_IDLE_MS);
}

let resumeNeuralOnVisible = false;

function cancelAiSearch() {
  resumeNeuralOnVisible = false;
  const previous = state.aiRequest;
  state.aiRequestId += 1;
  state.aiRequest = null;
  previous?.stopLoading?.();
  // Stops a neural load or search; the loaded network itself stays.
  previous?.controller.abort();
  // The classic worker searches synchronously, and terminating it is the
  // only way to stop a request it is running. An idle one keeps its tables.
  if (previous?.posted) disposeAiWorker();
  state.aiThinking = false;
  state.liveSearch = null;
}

function stopAiWithError(message) {
  cancelAiSearch();
  state.aiError = message || 'The AI could not make a verified legal move.';
  renderAll();
}

function renderAiState() {
  renderStatus();
  renderEvaluation();
  renderBoardAvailability();
  renderGuidance();
  renderGhostPreview();
  updateActiveDescendant();
  elements.board.setAttribute('aria-busy', String(state.busy || state.aiThinking));
}

function fallbackOrStop(request, message) {
  if (!request.perfectRequested
      && request.options?.difficulty === 'easy'
      && !request.fallbackStarted) {
    runFallback(request);
    return;
  }
  stopAiWithError(message);
}

function finishAiRequest(request, payload) {
  if (state.aiRequest !== request
      || request.id !== state.aiRequestId
      || request.roundVersion !== state.version) return;

  const result = payload?.result;
  if (!isLegalAiAction(result?.action)) {
    disposeAiWorker();
    fallbackOrStop(request, request.perfectRequested
      ? 'The verified perfect strategy returned no legal move.'
      : 'The selected AI returned no verified legal move. Retry or choose another level.');
    return;
  }

  request.stopLoading?.();
  state.aiRequest = null;
  state.aiThinking = false;
  state.liveSearch = null;
  state.aiError = null;
  state.lastSearch = searchSummary(result);
  // A network's estimate is for the position this move leads to: shown once
  // the move is on the board, and not while a transform turns the old one.
  if (state.lastSearch.outcome) state.estimateFor = { version: state.version, moveCount: state.moveCount + 1 };
  if (request.posted) retainIdleAiWorker();
  void performAction(result.action, 'ai');
}

/** Easy's own search on the page, once, when its worker failed: only
 * fallbackOrStop calls it, for an Easy request that has not fallen back yet. */
function runFallback(request) {
  request.fallbackStarted = true;
  const current = () => state.aiRequest === request
    && request.id === state.aiRequestId
    && request.roundVersion === state.version;
  setTimeout(async () => {
    if (!current()) return;
    // The search runs in the AI worker, so the page loads it only here: the
    // worker has fetched the same module, and this usually hits the cache.
    let chooseMove;
    try {
      await siteBuild.ensureCurrent();
      ({ chooseMove } = await import('./ai.js'));
    } catch (error) {
      if (!current()) return;
      if (error?.name === 'OutdatedBuildError') stopAiWithError(error.message);
      else finishAiRequest(request, { result: null });
      return;
    }
    if (!current()) return;
    try {
      finishAiRequest(request, {
        result: chooseMove(request.position, {
          ...request.options,
          difficulty: 'easy',
          onIteration(progress) {
            state.liveSearch = progress;
            renderAiState();
          },
        }),
      });
    } catch {
      finishAiRequest(request, { result: null });
    }
  }, 0);
}

function handleAiWorkerMessage(worker, event) {
  if (state.aiWorker !== worker) return;
  const request = state.aiRequest;
  if (!request || event.data?.requestId !== request.id) return;

  if (event.data.kind === 'phase') {
    if (event.data.phase === 'searching') {
      request.stopLoading?.();
      state.liveSearch = null;
    } else if (event.data.phase === 'loading') {
      // Bytes still arriving re-arm the loading watchdog, which bounds silence.
      request.stopLoading?.touch?.();
      const { loaded, total } = event.data;
      const megabytes = (bytes) => (bytes / 1e6).toFixed(1);
      const received = !(loaded > 0) ? ''
        : total > 0 ? ` ${megabytes(loaded)} of ${megabytes(total)} MB` : ` ${megabytes(loaded)} MB`;
      state.liveSearch = { solver: 'data-loading', note: `Loading verified AI data…${received}` };
    } else { handleAiWorkerError(worker, { message: 'Invalid AI loading phase.' }); return; }
    renderAiState();
    return;
  }
  if (event.data.kind === 'progress') {
    state.liveSearch = event.data.progress ?? null;
    renderAiState();
    return;
  }
  if (event.data.kind === 'error') {
    disposeAiWorker();
    fallbackOrStop(request, request.perfectRequested
      ? event.data.error || 'The verified perfect strategy failed.'
      : event.data.error || 'The selected AI worker failed. Retry the move.');
    return;
  }
  if (event.data.kind === 'result') {
    finishAiRequest(request, event.data);
    return;
  }
  handleAiWorkerError(worker, {
    message: 'The AI worker returned an unexpected response.',
  });
}

function handleAiWorkerError(worker, event) {
  if (state.aiWorker !== worker) return;
  const request = state.aiRequest;
  disposeAiWorker(worker);
  if (!request) return;
  fallbackOrStop(request, request.perfectRequested
    ? event.message || 'The verified perfect strategy worker failed.'
    : event.message || 'The selected AI worker failed. Retry the move.');
}

function ensureAiWorker() {
  if (state.aiWorker) return state.aiWorker;
  const worker = new Worker(new URL('./ai-worker.js', import.meta.url), { type: 'module' });
  worker.addEventListener('message', (event) => handleAiWorkerMessage(worker, event));
  worker.addEventListener('error', (event) => handleAiWorkerError(worker, event));
  worker.addEventListener('messageerror', () => handleAiWorkerError(worker, {
    message: 'The AI worker returned an unreadable message.',
  }));
  state.aiWorker = worker;
  return worker;
}

async function runNeuralMove(request) {
  const isCurrent = () => state.aiRequest === request && request.id === state.aiRequestId
    && request.roundVersion === state.version;
  try {
    await siteBuild.ensureCurrent();
    const { runNeuralRequest } = await import('./neural-app.js');
    if (!isCurrent()) return;
    await runNeuralRequest(request, {
      isCurrent,
      // The network's worker starts once its download is agreed, and the
      // question can stay open across a deploy.
      checkBuild: () => siteBuild.ensureCurrent(),
      // A note from the search under way - the GPU failed, the network moved
      // to the CPU - keeps the estimate the search has reported, for the same
      // position. Each request starts with no liveSearch, so it keeps only its own.
      onSearch(progress) {
        const { outcome, networkOutcome, nodes } = state.liveSearch ?? {};
        state.liveSearch = progress.solver === 'neural-searching' && outcome
          ? { ...progress, outcome, networkOutcome, nodes } : progress;
        renderAiState();
      },
      // `estimate` is the search's { outcome, networkOutcome, nodes } so far,
      // for the position on the board: the board cannot move while this
      // request is current, and a report that comes later belongs to another
      // position.
      onFraction(fraction, estimate) {
        if (!isCurrent()) return;
        state.liveSearch = { ...state.liveSearch, fraction, ...estimate };
        state.estimateFor = { version: state.version, moveCount: state.moveCount };
        renderStatus();
        renderEvaluation();
      },
      shouldStop: () => state.moveNowRequested,
      finish: (result) => finishAiRequest(request, { result }),
      fail: (message) => { if (isCurrent()) stopAiWithError(message); },
    });
  } catch (error) {
    if (!isCurrent()) return;
    stopAiWithError(error?.name === 'OutdatedBuildError' ? error.message
      : `The neural opponent could not start: ${error.message}`);
  }
}

function requestAiMove() {
  if (!isAiGame()
      || state.currentPlayer !== YELLOW
      || state.status !== 'playing'
      || state.busy
      || state.aiThinking) return;

  if (state.config.opponent === 'neural' && document.hidden) {
    resumeNeuralOnVisible = true;
    return;
  }

  const request = {
    id: state.aiRequestId + 1,
    controller: new AbortController(),
    roundVersion: state.version,
    position: {
      board: cloneBoard(state.board),
      currentPlayer: state.currentPlayer,
      connect: state.config.connect,
      chaosMode: state.config.chaosMode,
      startingPlayer: state.config.startingPlayer,
      repetitionCounts: [...state.repetitionCounts.entries()],
    },
    options: {
      difficulty: state.config.opponent,
      aiPlayer: YELLOW,
      useChaosPolicy: state.useChaosPolicy,
    },
    perfectRequested: state.config.opponent === 'perfect',
    fallbackStarted: false,
    retrying: Boolean(state.aiError),
  };

  state.aiRequestId = request.id;
  state.aiRequest = request;
  state.aiThinking = true;
  state.aiError = null;
  state.liveSearch = null;
  state.moveNowRequested = false;
  renderAiState();

  if (state.config.opponent === 'neural') {
    // The network and its runtime are a large download, so they load on
    // first use rather than with the page. Native inference runs
    // in a dedicated worker, leaving the page responsive.
    void runNeuralMove(request);
    return;
  }

  if (request.perfectRequested && state.config.chaosMode) {
    // The complete Chaos policies run to tens of megabytes; ask before the
    // worker fetches one, and show the download rather than a spinner.
    void gateExactTableThenPost(request);
    return;
  }
  postToWorker(request);
}

function postToWorker(request) {
  if (state.aiRequest !== request || request.id !== state.aiRequestId) return;
  // A new worker loads its whole module graph from the site as it is now.
  if (!state.aiWorker && siteBuild.stamped && !request.buildChecked) {
    request.buildChecked = true;
    void siteBuild.isOutdated().then((outdated) => {
      if (state.aiRequest !== request || request.id !== state.aiRequestId) return;
      if (outdated) stopAiWithError(RELOAD_MESSAGE);
      else postToWorker(request);
    });
    return;
  }
  request.stopLoading?.();
  request.stopLoading = loadingWatchdog(() => {
    if (state.aiRequest === request) stopAiWithError('AI data loading stalled. Retry for a fresh worker, or choose another opponent.');
  }, { signal: request.controller.signal });
  try {
    const policyBytes = request.policyBytes;
    clearTimeout(aiWorkerIdleTimer);
    request.posted = true;
    ensureAiWorker().postMessage({
      requestId: request.id,
      position: request.position,
      options: request.options,
      policyBytes,
    }, policyBytes ? [policyBytes] : []);
    request.policyBytes = null;
  } catch {
    disposeAiWorker();
    fallbackOrStop(request, request.perfectRequested
      ? 'The verified perfect strategy worker could not start.'
      : 'The selected AI worker could not start. Retry the move.');
  }
}

const LARGE_TABLE_BYTES = 8_000_000;
// Bounded by silence, as in data-loader.js: a fixed ten minutes set a speed
// (0.49 Mbit/s for the 36.5 MB 4x6 table) below which it could never load.
const TABLE_DOWNLOAD_STALL_MS = 60_000;

async function gateExactTableThenPost(request) {
  const stale = () => state.aiRequest !== request || request.id !== state.aiRequestId;
  try {
    // The catalog and tables below come from the site as it is now, too.
    await siteBuild.ensureCurrent();
    const manifestUrl = new URL('../data/perfect-chaos-complete/manifest.json', import.meta.url);
    const manifest = await loadPerfectChaosCompleteManifest(manifestUrl, { signal: request.controller.signal, force: request.retrying });
    const { rows, cols } = boardDimensions(request.position.board);
    const role = perfectClassicRole(request.position.startingPlayer, YELLOW);
    const entry = role === null ? null : findPerfectChaosCompletePolicy(
      manifest, rows, cols, request.position.connect, role,
    );
    if (stale()) return;
    settings.acceptCatalog('chaos', manifest);
    request.options.authorizedChaosPolicy = authorizeChaosPolicy(entry, rows, cols, request.position.connect, role);
    const artifactId = `${entry.file}|${entry.sha256}`;
    if (Number(entry.bytes) > LARGE_TABLE_BYTES && !loadedExactTables.has(artifactId)) {
      // Named as the round began, which is the certificate's orientation: a
      // Perfect round starts in no other, and a rotation may have turned the
      // board since.
      const title = `Perfect ${entry.rows}×${entry.columns} Chaos`;
      const agreed = await requestDownload({
        id: `exact-${artifactId}`,
        signal: request.controller.signal,
        title,
        description: 'Perfect play on this board reads a complete solved table. The verified data is reused while this game worker stays open.',
        bytes: Number(entry.bytes),
        persistence: 'Reused for this AI session; your browser may cache the download.',
      });
      if (stale()) return;
      if (!agreed) {
        stopAiWithError('Perfect play on this board needs a table download. Choose Download when asked, or pick another opponent.');
        return;
      }
      const controller = new AbortController();
      const abort = () => controller.abort();
      request.controller.signal.addEventListener('abort', abort, { once: true });
      let timedOut = false;
      let deadline;
      const arrived = () => {
        clearTimeout(deadline);
        deadline = setTimeout(() => {
          timedOut = true;
          controller.abort();
        }, TABLE_DOWNLOAD_STALL_MS);
      };
      arrived();
      const panel = showDownloadProgress({
        title,
        signal: request.controller.signal,
        note: 'Downloading the solved table.',
        onCancel: () => controller.abort(),
      });
      try {
        // Transfer the fetched bytes: do not assume a second worker fetch hits HTTP cache.
        request.policyBytes = await fetchWithProgress(releaseUrl(new URL(entry.file, manifestUrl), entry.sha256).href,
          (loaded, total) => {
            arrived();
            panel.update(loaded, total, 'Downloaded');
          },
          { signal: controller.signal, expectedBytes: Number(entry.bytes) });
        loadedExactTables.add(artifactId);
      } catch (error) {
        if (stale()) return;
        if (timedOut) {
          stopAiWithError('The solved table download stalled: nothing arrived for a minute. Retry, or pick another opponent.');
        } else if (error?.name === 'AbortError') {
          stopAiWithError('The table download was cancelled. Retry to download it, or pick another opponent.');
        } else {
          stopAiWithError(`The solved table could not be downloaded: ${error.message}`);
        }
        return;
      } finally {
        clearTimeout(deadline);
        request.controller.signal.removeEventListener('abort', abort);
        panel.close();
      }
      if (stale()) return;
    }
  } catch (error) {
    if (stale()) return;
    const detail = error instanceof Error ? error.message : String(error);
    stopAiWithError(error?.name === 'OutdatedBuildError' ? detail
      : `The required Perfect table could not be checked before download: ${detail}`);
    return;
  }
  postToWorker(request);
}

const loadedExactTables = new Set();

function chooseColumn(column, announce = false) {
  const { cols } = boardDimensions(state.board);
  const nextColumn = Math.max(0, Math.min(cols - 1, column));
  if (nextColumn !== state.selectedColumn) {
    state.selectedColumn = nextColumn;
    renderBoardSelection();
  }
  if (announce) announceSelectedColumn();
}

function moveSelectedColumn(delta) {
  chooseColumn(state.selectedColumn + delta, true);
}

function columnFromPointer(event, element) {
  const { cols } = boardDimensions(state.board);
  const bounds = element.getBoundingClientRect();
  if (bounds.width <= 0) return state.selectedColumn;
  const fraction = Math.max(0, Math.min(0.999999, (event.clientX - bounds.left) / bounds.width));
  return Math.floor(fraction * cols);
}

function dropSelectedColumn() {
  if (!canHumanAct()) return;
  void performAction({ type: ACTION_DROP, column: state.selectedColumn });
}

function showResultDialog() {
  if (state.status === 'playing') return;

  elements.dialogDisc.className = 'dialog-disc';
  if (state.status === 'won') {
    elements.dialogDisc.classList.add(playerClass(state.winner));
    elements.dialogTitle.textContent = `${playerName(state.winner)} wins`;
    if (state.simultaneousWin) {
      elements.dialogMessage.textContent = `${playerName(state.lastMover)} created winning lines for both sides. In chaos mode, the transforming player loses that tie.`;
    } else {
      elements.dialogMessage.textContent = `${state.config.connect} connected pieces end the round.`;
    }
  } else {
    elements.dialogDisc.classList.add('draw');
    elements.dialogTitle.textContent = 'Draw';
    elements.dialogMessage.textContent = state.drawReason === 'repetition'
      ? 'The same position, with the same player to move, occurred three times.'
      : 'Every space is occupied and nobody connected enough pieces.';
  }

  if (!elements.resultDialog.open) elements.resultDialog.showModal();
}

function closeResultDialog() {
  if (elements.resultDialog.open) elements.resultDialog.close();
}

function openSettingsAt(input) {
  closeResultDialog();
  setSettingsExpanded(true);
  elements.setupPanel.scrollIntoView({
    behavior: reducedMotion ? 'auto' : 'smooth',
    block: 'start',
  });
  requestAnimationFrame(() => input.focus({ preventScroll: true }));
}

// The round is saved after every move, so the reloaded page resumes it. The
// request tells that page the player asked for the reload: on a neural turn
// it plays on, where a reload after a crash waits for Retry (restoreSavedRound).
const RELOAD_REQUEST_KEY = 'connect4-chaos.reload-requested';
function reloadPage() {
  elements.reloadPageButton.disabled = true;
  try { globalThis.sessionStorage.setItem(RELOAD_REQUEST_KEY, '1'); } catch { /* a neural turn then waits for Retry */ }
  void siteBuild.reload();
}

/** True once, on the page that Reload loaded. */
function takeReloadRequest() {
  try {
    const requested = globalThis.sessionStorage.getItem(RELOAD_REQUEST_KEY) !== null;
    globalThis.sessionStorage.removeItem(RELOAD_REQUEST_KEY);
    return requested;
  } catch {
    return false;
  }
}

function switchToBrutal() {
  if (state.config.opponent !== 'perfect' && state.config.opponent !== 'neural') return;
  cancelAiSearch();
  // The preceding opponent may have played outside the certificate's closure.
  // General Brutal still uses bounded proofs/search; do not weaken certificate
  // errors for a fresh round that really has followed the policy.
  state.useChaosPolicy = false;
  const previousConfig = state.config;
  state.config = normalizeConfig({ ...state.config, opponent: 'brutal' });
  releaseAiFor(previousConfig);
  populateSettingsForm(state.config);
  saveJson(SETTINGS_KEY, state.config);
  state.aiError = null;
  state.lastSearch = null;
  saveRound();
  renderAll();
  if (state.currentPlayer === YELLOW && state.status === 'playing') requestAiMove();
}

// Buttons take Space and Enter, not letters, so a focused button (after a
// click, say) must not swallow the U, N, F and R shortcuts.
function isTypingTarget(target) {
  return target instanceof HTMLInputElement
    || target instanceof HTMLSelectElement
    || target instanceof HTMLTextAreaElement;
}

// Enter and Space drop a disc for a new press only. A key held down repeats,
// and its repeats go to whatever has the focus by then. The board takes the
// focus from Move now, Retry and Undo, from the skip link and from the
// settings as they start a round, and has it back from a dialog that closes,
// so an Enter still down from one of those dropped a disc nobody chose as
// soon as the player could move, and one held on the board dropped another
// after every reply. The arrows, Home and End only choose a column, so they
// repeat as they do in any grid.
function handleBoardKeydown(event) {
  if (!canHumanAct()) return;
  if (event.key === 'ArrowLeft') {
    moveSelectedColumn(-1);
    event.preventDefault();
  } else if (event.key === 'ArrowRight') {
    moveSelectedColumn(1);
    event.preventDefault();
  } else if (event.key === 'Home') {
    chooseColumn(0, true);
    event.preventDefault();
  } else if (event.key === 'End') {
    chooseColumn(boardDimensions(state.board).cols - 1, true);
    event.preventDefault();
  } else if (event.key === 'Enter' || event.key === ' ') {
    if (!event.repeat) dropSelectedColumn();
    event.preventDefault();
  }
}

// The element Enter was last pressed on, and the one Space was.
const pressedOn = new Map();

function handleGlobalKeydown(event) {
  const pressed = !event.repeat;
  // A held Enter or Space acts only on the element it was pressed on, and
  // presses a button once. Its repeats go to whatever has the focus by then.
  // A dialog that opens under the key would have its focused button pressed,
  // by Enter at the next repeat and by Space as the key is let go: the
  // download prompt after a move agreed to, the result closed unseen. The
  // Rows field that Change rules focuses would submit the settings and start
  // a round. And to a button every repeat of Enter is another click: Flip
  // and Rotate would play again, and Reset score be confirmed by the press
  // that asked for it.
  if (event.key === 'Enter' || event.key === ' ') {
    if (pressed) {
      pressedOn.set(event.key, event.target);
    } else if (event.target !== pressedOn.get(event.key)
        || (event.key === 'Enter' && event.target instanceof HTMLButtonElement)) {
      event.preventDefault();
    }
  }
  // Plain letters only: Ctrl+U, Ctrl+F, Ctrl+R and Alt+N belong to the browser.
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (isTypingTarget(event.target)
      || elements.resultDialog.open
      || elements.rulesDialog.open
      || elements.downloadDialog.open) return;
  const key = event.key.toLowerCase();

  // A shortcut acts once for each press too: F and R play a move, and U
  // takes one back.
  if (key === 'n') {
    if (pressed) restartRound();
    event.preventDefault();
  } else if (key === 'u') {
    if (pressed) undoTurn();
    event.preventDefault();
  } else if (key === 'f' && state.config.chaosMode) {
    if (pressed) void performAction({ type: ACTION_FLIP });
    event.preventDefault();
  } else if (key === 'r' && state.config.chaosMode) {
    if (pressed) void performAction({ type: event.shiftKey ? ACTION_ROTATE_CCW : ACTION_ROTATE_CW });
    event.preventDefault();
  }
}

elements.settingsForm.addEventListener('submit', (event) => {
  event.preventDefault();
  applySettingsAndStartRound();
});
elements.settingsToggle.addEventListener('click', () => {
  setSettingsExpanded(elements.settingsBody.hidden);
});
elements.resetScoreButton.addEventListener('click', resetScores);
elements.restartButton.addEventListener('click', () => restartRound());
elements.undoButton.addEventListener('click', undoTurn);
elements.flipButton.addEventListener('click', () => void performAction({ type: ACTION_FLIP }));
elements.rotateCcwButton.addEventListener('click', () => void performAction({ type: ACTION_ROTATE_CCW }));
elements.rotateCwButton.addEventListener('click', () => void performAction({ type: ACTION_ROTATE_CW }));
elements.reviewBoardButton.addEventListener('click', closeResultDialog);
elements.changeRulesButton.addEventListener('click', () => openSettingsAt(elements.rowsInput));
elements.playAgainButton.addEventListener('click', () => restartRound());
// requestAiMove captures the failed state before clearing it, so a Retry
// refreshes a stale catalog rather than reusing the failed authorization.
elements.retryAiButton.addEventListener('click', () => requestAiMove());
elements.reloadPageButton.addEventListener('click', reloadPage);
elements.moveNowButton.addEventListener('click', moveNow);
elements.switchBrutalButton.addEventListener('click', switchToBrutal);
elements.changeOpponentButton.addEventListener('click', () => openSettingsAt(elements.opponentInput));
elements.undoAiButton.addEventListener('click', undoTurn);
elements.rulesButton.addEventListener('click', () => {
  if (!elements.rulesDialog.open) elements.rulesDialog.showModal();
});
elements.closeRulesButton.addEventListener('click', () => elements.rulesDialog.close());
elements.rulesDoneButton.addEventListener('click', () => elements.rulesDialog.close());
elements.rulesDialog.addEventListener('click', (event) => {
  if (event.target !== elements.rulesDialog) return;
  const bounds = elements.rulesDialog.getBoundingClientRect();
  const onBackdrop = event.clientX < bounds.left || event.clientX > bounds.right
    || event.clientY < bounds.top || event.clientY > bounds.bottom;
  if (onBackdrop) elements.rulesDialog.close();
});
elements.board.addEventListener('keydown', handleBoardKeydown);
elements.board.addEventListener('focus', announceSelectedColumn);
elements.board.addEventListener('pointermove', (event) => {
  if (!canHumanAct()) return;
  const cell = event.target.closest?.('.cell');
  chooseColumn(cell ? Number(cell.dataset.column) : columnFromPointer(event, elements.board));
});
elements.board.addEventListener('click', (event) => {
  if (!canHumanAct()) return;
  const cell = event.target.closest?.('.cell');
  chooseColumn(cell ? Number(cell.dataset.column) : columnFromPointer(event, elements.board));
  dropSelectedColumn();
});
elements.columnControls.addEventListener('pointermove', (event) => {
  chooseColumn(columnFromPointer(event, elements.columnControls));
});
elements.columnControls.addEventListener('click', (event) => {
  chooseColumn(columnFromPointer(event, elements.columnControls));
  dropSelectedColumn();
});
document.addEventListener('keydown', handleGlobalKeydown);
function handleVisibilityChange() {
  if (document.hidden) {
    // Stable positions are already saved before each AI request. Do not
    // recreate a deliberately cleared round while the old page is unloading.
    if (state.config.opponent === 'neural') {
      const wasThinking = state.aiThinking || resumeNeuralOnVisible;
      cancelAiSearch();
      resumeNeuralOnVisible = wasThinking;
      // A phone runs the network on its CPU in hundreds of MB, and a
      // background tab that holds them is the one it kills. Elsewhere the
      // network waits for the next move, and its idle timer still applies.
      if (preferNeuralWasm()) invalidateNeuralNetwork();
    }
  } else {
    void refreshScores();
    if (resumeNeuralOnVisible) {
      resumeNeuralOnVisible = false;
      requestAiMove();
    }
  }
}

window.addEventListener('storage', (event) => {
  if (event.key === SCORE_CHANGE_KEY || event.key === null) void refreshScores();
});
window.addEventListener('focus', () => void refreshScores());
document.addEventListener('visibilitychange', handleVisibilityChange);

const savedRound = roundStore.read();
// Another tab may have changed shared settings since this round was saved.
startRound(savedRound?.config ?? state.config, { collapseSettings: state.gameFirstLayout, initializing: true });
// Taken whether or not the round restores: a request left behind would let a
// later crash on a neural turn retry that turn by itself.
if (!restoreSavedRound(savedRound, { resumeNeural: takeReloadRequest() })) {
  saveRound();
  if (isAiGame() && state.currentPlayer === YELLOW) requestAiMove();
}

// Asks for the cross-origin isolation that multi-threaded WebAssembly
// needs, which on this host takes a service worker and one reload. It runs
// last and its failure changes nothing: without it the neural opponent
// simply evaluates on a single thread, as it always has.
void enableCrossOriginIsolation().catch(() => {});
