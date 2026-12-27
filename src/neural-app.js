// Neural request orchestration is separate from board rendering and rules.
import { DOWNLOAD_BYTES, cancelNeuralLoad, loadNeuralNetwork, neuralLoadState,
  recordSearch, reloadAddsThreads, simulationsFor, invalidateNeuralNetwork } from './neural-client.js';
import { bestAction, searchPosition } from './neural-search.js';
import { minimumSimulations, searchOverran } from './neural-runtime.js';
import { immediateWinningActions } from './engine.js';
import { downloadAgreed, requestDownload, showDownloadProgress } from './download-gate.js';
import { waitFor } from './async-control.js';

/** `canReload` says whether a reload would lose nothing; `reload` reloads the page into this same turn. */
export async function runNeuralRequest(request, {
  isCurrent, onSearch, onFraction, shouldStop, finish, fail, checkBuild = async () => {}, canReload = () => false, reload,
}) {
  const signal = request.controller.signal;
  const stale = () => signal.aborted || !isCurrent();
  let panel = null;
  let network = null;
  let onFallback = null;
  try {
    if (stale()) return;
    // A win in hand is played at once, before the network is downloaded or
    // even loaded: nobody should sit through that download to be shown a win
    // in one. The search would usually find it too, but not always the
    // shortest of several winning lines, and playing on when the game can be
    // ended reads as toying with the person opposite.
    const { board, currentPlayer, connect, chaosMode } = request.position;
    const winning = immediateWinningActions(board, currentPlayer, connect, chaosMode);
    if (winning.length > 0) {
      // No `outcome` or `networkOutcome`: the network was not asked, so the
      // panel keeps its heuristic while the disc drops, then shows the result.
      finish({ action: winning[0], score: 1, depth: 1, nodes: 0, evaluations: 0,
        elapsedMs: 0, solver: 'neural', solved: false, backend: null });
      return;
    }
    if (neuralLoadState() !== 'ready') {
      if (neuralLoadState() === 'idle') {
        // Without a GPU a first visit would spend about twice as long on
        // every move of the round as the next one, for want of threads. One
        // reload gives it them, and the player agrees to that together with
        // the download - so once, as the answer is remembered.
        const id = 'neural-opponent';
        const reloadHelps = async () => canReload() && await reloadAddsThreads();
        const reloads = !downloadAgreed(id) && await reloadHelps()
          && !downloadAgreed(id);     // agreed to in another window meanwhile: nobody is asked here
        if (stale()) return;
        const agreed = await requestDownload({
          id, title: 'Neural opponent', signal,
          description: `The neural opponent is a trained network plus a search. Playing it needs a download of the network and its runtime.${reloads
            ? ' The page reloads once first, so that the AI can think faster. Your round stays as it is.' : ''}`,
          bytes: DOWNLOAD_BYTES.model + DOWNLOAD_BYTES.runtime,
        });
        if (stale()) return;
        if (!agreed) {
          fail('The neural opponent needs a download. Choose Download when asked, or pick another opponent.');
          return;
        }
        // Not where the browser kept no answer: the reloaded page would ask,
        // and reload, again. Nor once the connection has gone, which it can
        // while the question is open: the reload would fail, and no move come.
        if (reloads && downloadAgreed(id) && await reloadHelps()) {
          if (!stale()) reload();
          return;
        }
        // The worker the network starts in loads its modules from the site as
        // it is now, and a deploy can land while the question is open.
        await checkBuild();
        if (stale()) return;
      }
      // Usually a read of the browser's cache: the network downloads again
      // only once the browser has evicted it or a release has changed its URL.
      panel = showDownloadProgress({
        title: 'Neural opponent', signal,
        note: 'Loading the network and its runtime.',
        onCancel: () => {
          if (stale()) return;
          // Invalidate the game request now; native startup can finish later,
          // but it must never play a move for this cancelled request.
          cancelNeuralLoad();
          fail('The neural download or startup was cancelled. Retry, or pick another opponent.');
        },
      });
    }
    network = await waitFor(loadNeuralNetwork({
      signal,
      onProgress(progress) {
        if (stale()) return;
        if (progress.stage === 'session') panel?.note(`Starting the network on ${progress.backend}.`);
        else panel?.update(progress.loaded ?? 0, progress.total ?? 0, 'Loaded');
        onSearch({ solver: 'neural-loading', note: progress.stage === 'session'
          ? `Starting the network on ${progress.backend}` : 'Loading the network' });
      },
    }), { signal });
    panel?.close();
    panel = null;
    if (stale()) return;
    let simulations = simulationsFor(network);
    let backend = network.backend;
    let changedBackend = false;
    // Move now came before the search had its minimum: it runs on to that
    // many, then moves. A phone shows only the start of the note, which must
    // reach the count and its unit: behind "Neural search · " a phone cut it
    // to "moving after 16 s…", which reads as seconds.
    let moving = false;
    const searchNote = () => (moving
      ? `Moving after ${simulations} simulations, the minimum, on ${backend}`
      : `Neural search · up to ${simulations} simulations on ${backend}`);
    const reportSearch = () => onSearch({ solver: 'neural-searching', note: searchNote() });
    reportSearch();
    // A failing GPU moves the network to WebAssembly inside an evaluation:
    // say so while it reads the model and starts, rather than sit still.
    onFallback = (progress) => {
      if (stale()) return;
      const megabytes = (bytes) => (bytes / 1e6).toFixed(1);
      const read = progress.loaded > 0 && progress.total > 0
        ? ` (${megabytes(progress.loaded)} of ${megabytes(progress.total)} MB)` : '';
      onSearch({ solver: 'neural-searching', note: progress.stage === 'session'
        ? `Neural search · the GPU failed; starting the network on ${progress.backend}`
        : `Neural search · the GPU failed; reading the network for the CPU${read}` });
    };
    network.onFallbackProgress = onFallback;
    // The outputs this network gave its last search, for the next one to
    // start from (searchPosition's `memory`): after a reply the search
    // expected, it asks about many of them again. They go with the network.
    network.memory ??= new Map();
    const started = performance.now();
    const evaluate = async (method, args) => {
      // The client's watchdog bounds the call, re-armed while a GPU fallback
      // reports progress; a second fixed 45 s here expired regardless.
      const output = await waitFor(network[method](...args), { signal, label: 'Network evaluation' });
      if (backend !== network.backend) {
        backend = network.backend;
        changedBackend = true;
        network.memory.clear();     // nothing a failed GPU said is worth keeping
        // The CPU has its own budget, and its own, lower minimum for a
        // search Move now is already waiting on. The simulations the GPU
        // gathered count towards it as they are, in batches of eight: a GPU
        // that fails on its second batch leaves sixteen, where a slow CPU's
        // count ends the search, and sixteen gathered in eights play worse
        // than no search at all (MIN_BATCHES in neural-runtime.js). That is
        // left alone: it is one move for each GPU failure, the restart on
        // the CPU has already made that move late, and this path is better
        // simple.
        simulations = Math.min(simulations, moving ? minimumSimulations(network) : simulationsFor(network));
        if (!stale()) reportSearch();
      }
      return output;
    };
    // Move now stops the search at its next simulation, though never before
    // the network's minimum (minimumSimulations: 16 on WebAssembly, 64 on
    // WebGPU): pressed sooner, it lowers the count to that many and tells
    // the page, with the bar's place against the new count. Only a request
    // that is no longer current stops sooner; the search ends early by
    // itself only where it has nothing left to explore.
    const searchDone = (completed) => {
      if (stale()) return true;
      if (shouldStop()) {
        const minimum = minimumSimulations(network);
        if (completed >= minimum) return true;
        if (!moving) {
          moving = true;
          simulations = Math.min(simulations, minimum);
          onSearch({ solver: 'neural-searching', note: searchNote(),
            fraction: Math.min(1, completed / simulations) });
        }
      }
      return completed >= simulations
        || searchOverran(performance.now() - started, completed, simulations, network);
    };
    const result = await searchPosition(request.position,
      (...args) => evaluate('evaluate', args), {
        simulations, signal, memory: network.memory,
        shouldStop: searchDone,
        batchSize: () => network.batchSize,
        // One call per batch of leaves: the GPU is nearly idle on a single
        // position, so this is most of the search budget. WebAssembly has
        // no batched call - batching measured no faster there - and plays
        // one leaf at a time.
        evaluateMany: typeof network.evaluateMany === 'function'
          ? (items) => evaluate('evaluateMany', [items])
          : null,
        // The estimate so far is the AI's win, draw and loss in the position
        // on the board: the AI is the search's root player. The network's
        // own output for that position comes with it.
        onProgress: (done, _budget, outcome, networkOutcome) => {
          if (!stale()) onFraction(Math.min(1, done / simulations), { outcome, networkOutcome, nodes: done });
        },
      });
    if (stale()) return;
    const elapsedMs = performance.now() - started;
    // Cached terminal edges require no network evaluation. Calibrate using
    // actual evaluations, not the requested (possibly interrupted) budget.
    // A mixed-backend search includes GPU work and fallback warm-up. Keep the
    // CPU's own measurement until a complete CPU search can refine it.
    if (!changedBackend) recordSearch(network, elapsedMs, result.evaluations);
    const action = bestAction(result);
    if (!action) { fail('The neural opponent found no legal move.'); return; }
    // The page shows the position after this move, so its estimates are the
    // chosen action's, still from the AI's side: the search's, and the
    // network's own for the position the move leads to.
    const chosen = result.actions.indexOf(action);
    finish({ action, score: result.value, depth: 0, nodes: result.completedSimulations,
      evaluations: result.evaluations, elapsedMs, solver: 'neural', solved: false, backend: network.backend,
      outcome: result.actionOutcomes[chosen], networkOutcome: result.actionNetworkOutcomes[chosen] });
  } catch (error) {
    // Undo, a new round or a hidden tab cancels the request, not the network:
    // the next move reuses it rather than repeating its startup. Only a
    // failure of the network itself discards it.
    if (stale()) return;
    // A page the site has moved past: the caller asks for a reload.
    if (error?.name === 'OutdatedBuildError') throw error;
    if (network) invalidateNeuralNetwork(network);
    // Most messages end with a full stop, and some already say to retry.
    const reason = String(error?.message || error).replace(/\.+$/, '');
    fail(/\bRetry\b/.test(reason) ? `The neural opponent failed: ${reason}.`
      : `The neural opponent failed: ${reason}. Retry to restart it.`);
  } finally {
    // The network outlives this request; a newer one may have set its own.
    if (network && network.onFallbackProgress === onFallback) network.onFallbackProgress = null;
    panel?.close();
  }
}
