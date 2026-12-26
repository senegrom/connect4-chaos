// In the page before its own scripts: notes what happens when. Changes nothing the page does.
globalThis.LAB ??= { enter() {}, leave() {} };
(() => {
  if (window.__lab || !location.protocol.startsWith('http')) return;
  const at = () => performance.timeOrigin + performance.now();
  const log = [], lab = window.__lab = { log, at };
  window.__rules = { by: {}, inside: false };
  const RealWorker = window.Worker, realTimeout = window.setTimeout, realFetch = window.fetch;
  window.Worker = class Worker extends RealWorker {
    constructor(...given) { log.push({ what: 'new worker', at: at() }); super(...given); }
    postMessage(...given) { const begin = at(); super.postMessage(...given); log.push({ what: 'post', at: begin, took: at() - begin }); }
    addEventListener(type, listener, ...rest) {
      if (type !== 'message') { super.addEventListener(type, listener, ...rest); return; }
      super.addEventListener(type, (event) => {
        const begin = at(), { kind, phase, lab: inside, result } = event.data ?? {}, entry = { what: 'message', at: begin, kind, phase, lab: inside, elapsed: result?.elapsedMs, solver: result?.solver, nodes: result?.nodes, depth: result?.depth };
        log.push(entry);
        listener(event);
        entry.took = at() - begin;
      }, ...rest);
    }
  };
  window.setTimeout = (run, wait, ...rest) => {
    const asked = at();
    return realTimeout((...given) => { log.push({ what: 'timer', at: at(), asked, wait }); return run(...given); }, wait, ...rest);
  };
  window.fetch = async (...given) => {
    const begin = at(), answer = await realFetch(...given);
    log.push({ what: 'fetch', at: begin, took: at() - begin, url: String(given[0]?.url ?? given[0]).split('/').pop() });
    return answer;
  };
  addEventListener('click', (event) => { if (!lab.tap) { lab.tap = at(); log.push({ what: 'click', at: lab.tap, age: performance.now() - event.timeStamp }); } }, true);
  document.addEventListener('DOMContentLoaded', () => {
    if (!document.querySelector('.app-shell')) return;
    const text = (query) => document.querySelector(query)?.textContent.trim() ?? '', board = document.querySelector('#gameBoard');
    const look = () => {
      const status = text('#statusText'), busy = board.getAttribute('aria-busy') === 'true', move = Number(text('#moveInfo').match(/\d+/)?.[0] ?? -1);
      const over = /wins|Draw/.test(status), failed = text('#aiErrorText');
      const key = `${status} ${busy} ${move}`;
      if (key !== lab.seen) { lab.seen = key; log.push({ what: 'status', at: at(), status, busy, move }); }
      if (lab.done && lab.tap && (over || failed || (move >= lab.target && status.startsWith('Red to move') && !busy))) {
        const { done } = lab, end = at();
        lab.done = null;
        requestAnimationFrame(() => requestAnimationFrame(() => {
          log.push({ what: 'painted', at: at() });
          done({ end, over, failed, status, info: text('#searchInfo'), log: log.splice(0), rules: window.__rules.by });
          window.__rules.by = {};
        }));
      }
    };
    new MutationObserver(look).observe(document.querySelector('.app-shell'), { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['aria-busy', 'hidden'] });
  });
  /** The next turn's log, once the player may move again. */
  lab.turn = () => { lab.tap = null; log.length = 0; window.__rules.by = {}; lab.target = Number(document.querySelector('#moveInfo').textContent.match(/\d+/)?.[0] ?? 0) + 2; lab.promise = new Promise((done) => { lab.done = done; }); };
})();
