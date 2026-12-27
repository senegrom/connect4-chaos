// An explicit gate in front of large downloads, with a progress bar.
//
// The neural opponent is by far the largest download here: a network and its
// runtime, whose sizes are DOWNLOAD_BYTES in neural-runtime.js. The biggest
// exact tables are tens of megabytes. Nobody should start that by accident
// from a select box, so the page asks first, remembers a yes, and shows how
// far along the download is instead of a spinner.

const CONSENT_PREFIX = 'connect4-chaos.download.';

// Looked up on first use rather than at import, so the module loads in a
// worker or under Node, where there is no document and no dialog.
let elements = null;

function ui() {
  if (elements) return elements;
  if (typeof document === 'undefined') return null;
  const dialog = document.querySelector('#downloadDialog');
  if (!dialog || typeof dialog.showModal !== 'function') return null;
  elements = {
    dialog,
    title: document.querySelector('#downloadTitle'),
    message: document.querySelector('#downloadMessage'),
    progress: document.querySelector('#downloadProgress'),
    detail: document.querySelector('#downloadDetail'),
    confirm: document.querySelector('#downloadConfirmButton'),
    cancel: document.querySelector('#downloadCancelButton'),
  };
  return elements;
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '';
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${Math.round(bytes / 1e6)} MB`;
  return `${Math.max(1, Math.round(bytes / 1e3))} KB`;
}

/** Whether the player has agreed to this download, now or on an earlier visit. */
export function downloadAgreed(id) {
  try {
    return localStorage.getItem(CONSENT_PREFIX + id) === 'yes';
  } catch {
    return false;
  }
}

function remember(id) {
  try {
    localStorage.setItem(CONSENT_PREFIX + id, 'yes');
  } catch {
    // Storage may be unavailable; the user simply gets asked next time.
  }
}

// A superseded request must never update or close a newer request's dialog.
let activeDialog = null;

/** Consent is tied to its request and disappears immediately on abort. */
export function requestDownload({ id, title, description, bytes, persistence = null, signal }) {
  if (signal?.aborted) return Promise.resolve(false);
  const elements = ui();
  if (!elements || downloadAgreed(id)) return Promise.resolve(true);
  activeDialog?.();
  elements.title.textContent = title;
  elements.message.textContent = description;
  elements.progress.hidden = true;
  const size = formatBytes(bytes);
  const persistenceCopy = persistence ?? (bytes ? 'Normally cached by your browser.' : '');
  elements.detail.textContent = [size, persistenceCopy].filter(Boolean).join(' · ');
  elements.confirm.hidden = false;
  elements.confirm.disabled = false;
  elements.cancel.textContent = 'Not now';
  return new Promise((resolve) => {
    let finished = false;
    const finish = (accepted) => {
      if (finished) return;
      finished = true;
      elements.confirm.removeEventListener('click', onConfirm);
      elements.cancel.removeEventListener('click', onCancel);
      elements.dialog.removeEventListener('cancel', onCancel);
      signal?.removeEventListener('abort', close);
      if (activeDialog === close) {
        activeDialog = null;
        if (elements.dialog.open) elements.dialog.close();
      }
      resolve(accepted);
    };
    const close = () => finish(false);
    const onConfirm = () => { remember(id); finish(true); };
    const onCancel = (event) => { event?.preventDefault?.(); finish(false); };
    activeDialog = close;
    elements.confirm.addEventListener('click', onConfirm);
    elements.cancel.addEventListener('click', onCancel);
    elements.dialog.addEventListener('cancel', onCancel);
    signal?.addEventListener('abort', close, { once: true });
    if (!elements.dialog.open) elements.dialog.showModal();
    elements.confirm.focus();
  });
}

/** Cancel and Escape dismiss immediately, even during native startup. */
export function showDownloadProgress({ title, note, onCancel, signal }) {
  const elements = ui();
  if (!elements || signal?.aborted) return { update() {}, note() {}, close() {} };
  activeDialog?.();
  elements.title.textContent = title;
  elements.message.textContent = note ?? '';
  elements.confirm.hidden = true;
  elements.cancel.textContent = 'Cancel';
  elements.progress.hidden = false;
  elements.progress.removeAttribute('value');
  elements.detail.textContent = '';
  let closed = false;
  const ownsDialog = () => !closed && activeDialog === close;
  const close = () => {
    if (closed) return;
    closed = true;
    elements.cancel.removeEventListener('click', cancel);
    elements.dialog.removeEventListener('cancel', cancel);
    signal?.removeEventListener('abort', close);
    if (activeDialog === close) {
      activeDialog = null;
      if (elements.dialog.open) elements.dialog.close();
    }
  };
  const cancel = (event) => {
    event?.preventDefault?.();
    if (!ownsDialog()) return;
    close();
    onCancel();
  };
  activeDialog = close;
  elements.cancel.addEventListener('click', cancel);
  elements.dialog.addEventListener('cancel', cancel);
  signal?.addEventListener('abort', close, { once: true });
  if (!elements.dialog.open) elements.dialog.showModal();
  elements.cancel.focus();
  return {
    update(loaded, total, label) {
      if (!ownsDialog()) return;
      if (Number.isFinite(total) && total > 0) {
        elements.progress.max = total;
        elements.progress.value = Math.min(loaded, total);
        const percent = Math.min(100, Math.round((100 * loaded) / total));
        elements.detail.textContent = `${label ?? ''} ${formatBytes(loaded)} of ${formatBytes(total)} (${percent}%)`.trim();
      } else {
        elements.progress.removeAttribute('value');
        elements.detail.textContent = `${label ?? ''} ${formatBytes(loaded)}`.trim();
      }
    },
    note(text) { if (ownsDialog()) elements.message.textContent = text; },
    close,
  };
}

// The file a failed download names to the player. A table's URL carries its
// release in the query (releaseUrl in data-loader.js), which tells them nothing.
function fileName(url) {
  return url.split(/[?#]/)[0].split('/').pop();
}

/**
 * Fetches a URL while reporting bytes received. `signal` aborts the
 * transfer. Without `into`, the total is Content-Length unless the transfer
 * is compressed, where Content-Length is the compressed size while the
 * stream yields decompressed bytes; then `expectedBytes`, the file's known
 * size, counts.
 *
 * With `into`, the bytes are written straight into that Uint8Array and it
 * returns how many arrived, so the model is filled in place without ever
 * holding a second copy of it. A positive integer `expectedBytes` is then
 * its exact size: nothing is written past it, and a shorter response is
 * rejected too. Progress counts against `expectedBytes`, or `into.length`
 * when no size is given, and never reads the response headers.
 */
export async function fetchWithProgress(url, onProgress, {
  signal = undefined, expectedBytes = 0, retain = true, into = null,
} = {}) {
  if (into) {
    const response = await fetch(url, { signal });
    if (!response.ok) throw new Error(`${fileName(url)} returned ${response.status}`);
    const exactBytes = Number.isSafeInteger(expectedBytes) && expectedBytes > 0 ? expectedBytes : null;
    // Progress counts against the length the caller knows, not the headers:
    // Content-Length is the compressed size of a gzipped object.
    const total = exactBytes ?? into.length;
    const room = Math.min(into.length, exactBytes ?? Infinity);
    const checkSize = (size) => {
      if (exactBytes !== null && size !== exactBytes) {
        throw new Error(`${fileName(url)} downloaded ${size} bytes, expected ${exactBytes}.`);
      }
    };
    let loaded = 0;
    if (!response.body || typeof response.body.getReader !== 'function') {
      const buffer = new Uint8Array(await response.arrayBuffer());
      if (buffer.length > room) throw new Error(`${fileName(url)} is larger than expected`);
      checkSize(buffer.length);
      into.set(buffer);
      onProgress?.(buffer.length, total || buffer.length);
      return buffer.length;
    }
    const reader = response.body.getReader();
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        // Refuse an oversized response before writing past the expected size.
        if (loaded + value.byteLength > room) {
          throw new Error(`${fileName(url)} is larger than expected`);
        }
        into.set(value, loaded);
        loaded += value.byteLength;
        onProgress?.(loaded, total);
      }
      checkSize(loaded);
    } catch (error) {
      // Stop the failed transfer without letting cleanup mask its error.
      void reader.cancel().catch(() => {});
      throw error;
    } finally {
      reader.releaseLock();
    }
    onProgress?.(loaded, total || loaded);
    return loaded;
  }
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error(`${fileName(url)} returned ${response.status}`);
  const encoded = Boolean(response.headers.get('content-encoding'));
  const length = Number(response.headers.get('content-length')) || 0;
  const total = encoded ? expectedBytes : (length || expectedBytes);
  if (!response.body || typeof response.body.getReader !== 'function') {
    const buffer = await response.arrayBuffer();
    onProgress?.(buffer.byteLength, total || buffer.byteLength);
    return retain ? buffer : null;
  }
  const reader = response.body.getReader();
  // A known size lets us fill one allocation instead of retaining every
  // chunk plus a second full-size buffer at the end. Unexpected
  // lengths still work: retain the filled prefix and use the general path.
  let buffer = retain && Number.isSafeInteger(expectedBytes) && expectedBytes > 0
    ? new Uint8Array(expectedBytes) : null;
  const chunks = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (retain) {
      if (buffer && loaded + value.byteLength <= buffer.length) buffer.set(value, loaded);
      else {
        if (buffer) { chunks.push(buffer.subarray(0, loaded)); buffer = null; }
        chunks.push(value);
      }
    }
    loaded += value.byteLength;
    onProgress?.(loaded, total);
  }
  // A cache warm-up only needs progress; do not retain/concatenate another
  // entire WASM binary while the model is being loaded alongside it.
  if (!retain) {
    onProgress?.(loaded, total || loaded);
    return null;
  }
  if (buffer) {
    onProgress?.(loaded, total || loaded);
    return loaded === buffer.length ? buffer.buffer : buffer.slice(0, loaded).buffer;
  }
  buffer = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    buffer.set(chunk, offset);
    offset += chunk.byteLength;
  }
  onProgress?.(loaded, total || loaded);
  return buffer.buffer;
}
