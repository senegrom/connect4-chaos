// Asks for the cross-origin isolation that multi-threaded WebAssembly needs.
//
// The headers come from a service worker (../cross-origin-isolation-worker.js)
// because this host cannot send them. The first visit registers it without
// interrupting play; the next navigation can use several neural evaluation
// threads. That is the next visit, or the reload a player agrees to with the
// neural download (neural-app.js). Every failure here is silent and harmless:
// without isolation it simply runs on one thread, as it always has.

const ATTEMPTED = 'connect4-chaos.coi-attempted';
const OPTED_OUT = 'connect4-chaos.coi-off';
const WORKER_URL = new URL('../cross-origin-isolation-worker.js', import.meta.url);
const WORKER_SCOPE = new URL('../', import.meta.url);
const PAGE_TIMEOUT_MS = 3_000;

async function unregisterIsolationWorker() {
  const registrations = await navigator.serviceWorker?.getRegistrations?.() ?? [];
  // Other applications on this origin own their registrations. Match both
  // our exact scope and our script, including a worker still installing.
  const owned = registrations.filter((registration) => (
    registration.scope === WORKER_SCOPE.href
    && [registration.active, registration.waiting, registration.installing]
      .some((worker) => worker?.scriptURL === WORKER_URL.href)
  ));
  await Promise.all(owned.map((registration) => registration.unregister()));
}

function optedOut(choice) {
  try {
    // Remembered: the next visit from a new tab used to register it again.
    if (choice === 'off') localStorage.setItem(OPTED_OUT, '1');
    else if (choice === 'on') localStorage.removeItem(OPTED_OUT);
    else return localStorage.getItem(OPTED_OUT) === '1';
  } catch {
    // Storage unavailable: the address still decides this visit.
  }
  return choice === 'off';
}

/**
 * Returns whether the page is cross-origin isolated, registering the worker
 * for the next navigation if it is not. `?coi=off` removes only this app's
 * isolation worker, which is the way out if it ever misbehaves, and keeps it
 * away on later visits until `?coi=on`.
 */
export async function enableCrossOriginIsolation() {
  if (typeof window === 'undefined' || !navigator.serviceWorker) return false;
  const choice = new URL(window.location.href).searchParams.get('coi');
  if (optedOut(choice)) {
    await unregisterIsolationWorker();
    return false;
  }
  if (window.crossOriginIsolated) return true;
  if (!window.isSecureContext) return false;
  try {
    // Registration is idempotent, but there is no reason to ask twice a tab -
    // unless `?coi=on` asks: after `?coi=off` had removed the worker, the
    // earlier attempt kept it away until a new tab.
    if (choice !== 'on' && sessionStorage.getItem(ATTEMPTED)) return false;
    sessionStorage.setItem(ATTEMPTED, '1');
  } catch {
    return false;                     // storage unavailable; stay on one thread
  }
  try {
    // Registered, not reloaded. Isolation is decided when a page is
    // navigated to, so this page keeps running on one thread and the next
    // load starts isolated - which is worth more than interrupting whatever
    // is on the board to gain it a few seconds earlier.
    await navigator.serviceWorker.register(WORKER_URL, { scope: WORKER_SCOPE.href });
  } catch {
    // Registration refused (private window, policy, an unsupported browser).
  }
  return false;
}

/**
 * Whether a reload would isolate this page. Asks for the page as the reload
 * would: with the service worker in place the answer carries its headers,
 * and a site out of reach, where a reload would lose the page, gives none.
 */
export async function reloadIsolates() {
  // Undefined in a browser that cannot isolate a page. In a frame, only the
  // page around it can.
  if (globalThis.crossOriginIsolated !== false || globalThis.top !== globalThis.self) return false;
  try {
    const page = await fetch(globalThis.location.href, {
      cache: 'no-cache', signal: AbortSignal.timeout?.(PAGE_TIMEOUT_MS),
    });
    return page.ok && page.headers.get('Cross-Origin-Opener-Policy') === 'same-origin'
      && page.headers.get('Cross-Origin-Embedder-Policy') === 'require-corp';
  } catch {
    return false;
  }
}
