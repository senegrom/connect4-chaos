"""The site as it is, with clocks put into the served copies of four files. No file on disk is changed."""
import functools
import http.server
import threading
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
MODEL = '/models/big504-808970a6d2/model.onnx'
WALL = 'performance.timeOrigin + performance.now()'
CLOCKS = {
    '/src/neural-runtime.js': [
        # The network from this machine rather than from the internet; the page still checks its digest.
        ("const MODEL_ORIGIN = 'https://connect4-model.connect4-chaos.workers.dev';", 'const MODEL_ORIGIN = new URL(import.meta.url).origin;'),
        ('      outputs = await session.run({ planes: tensor });',
         '      const runFrom = performance.now(); outputs = await session.run({ planes: tensor }); globalThis.meter.run += performance.now() - runFrom;'),
        ('const evaluateMany = makeEvaluateMany(ort, session, batchSize);', 'const evaluateMany = metered(makeEvaluateMany(ort, session, batchSize));'),
        ('const BUDGET_MS = 1500;', """globalThis.meter = { run: 0, body: 0 };
function metered(inner) { return async (items) => { const from = performance.now(); try { return await inner(items); } finally { globalThis.meter.body += performance.now() - from; } }; }
const BUDGET_MS = 1500;"""),
    ],
    '/src/neural-worker.js': [
        ("self.addEventListener('message', async ({ data }) => {",
         f"self.addEventListener('message', async (event) => {{ const received = {WALL}; const {{ data }} = event; const opened = {WALL}; const before = {{ ...globalThis.meter }};"),
        ("self.postMessage({ id, kind: 'result', result,",
         f"self.postMessage({{ id, kind: 'result', meter: {{ received, opened, run: globalThis.meter.run - before.run, body: globalThis.meter.body - before.body, answered: {WALL} }}, result,"),
    ],
    '/src/neural-client.js': [
        ('try { target.worker.postMessage({ id, kind, ...payload }); }',
         f'try {{ pending.sent = {WALL}; target.worker.postMessage({{ id, kind, ...payload }}); pending.posted = {WALL}; }}'),
        ("target.worker.addEventListener('message', ({ data }) => {",
         f"""target.worker.addEventListener('message', (event) => {{ const heard = {WALL}; const {{ data }} = event; const read = {WALL};
      const asked = target.pending.get(data?.id); if (data?.meter && asked && asked.kind !== 'load') window.meterCalls.push({{ sent: asked.sent, posted: asked.posted, heard, read, ...data.meter }});"""),
        ('export function createNeuralClient({', 'window.meterCalls = [];\nexport function createNeuralClient({'),
    ],
    '/src/neural-app.js': [
        ('    const evaluate = async (method, args) => {',
         """    const evaluate = async (method, args) => { const from = performance.now(); try { return await evaluateAsIs(method, args); }
      finally { window.meterMove.evaluate += performance.now() - from; window.meterMove.calls += 1; window.meterMove.positions += method === 'evaluateMany' ? args[0].length : 1; } };
    const evaluateAsIs = async (method, args) => {"""),
        ('    const result = await searchPosition(request.position,',
         """    window.meterMove = { evaluate: 0, calls: 0, positions: 0, progress: 0, timer: 0, timers: 0, from: window.meterCalls.length };
    const result = await searchPosition(request.position,"""),
        ('          if (!stale()) onFraction(Math.min(1, done / simulations), { outcome, networkOutcome, nodes: done });',
         '          const from = performance.now(); if (!stale()) onFraction(Math.min(1, done / simulations), { outcome, networkOutcome, nodes: done }); window.meterMove.progress += performance.now() - from;'),
        ('    const elapsedMs = performance.now() - started;',
         """    const elapsedMs = performance.now() - started;
    (window.meterMoves ??= []).push({ ...window.meterMove, elapsed: elapsedMs, planned: simulations, simulations: result.completedSimulations, evaluations: result.evaluations,
      backend: network.backend, batch: network.batchSize, perEvaluation: network.perEvaluation, each: window.meterCalls.slice(window.meterMove.from) }); window.meterMove = null;"""),
    ],
}
# Counts what the search waits for in its own setTimeout(0), once a round.
TIMERS = """(() => { const real = window.setTimeout.bind(window);
  window.setTimeout = (callback, delay, ...rest) => {
    if (delay !== 0 || !window.meterMove) return real(callback, delay, ...rest);
    const move = window.meterMove, from = performance.now();
    return real(() => { move.timer += performance.now() - from; move.timers += 1; callback(...rest); }, 0);
  }; })();"""


# A strong graphics card played by a clock: every call takes CARD ms, as docs/NEURAL_CHAOS.md has it for eight positions. The answers are
# recorded ones, dealt by position; everything around them is the page's own code.
CARD = 20.2
CARD_NETWORK = """
async function cardNetwork(options) {
  const pool = (await (await fetch('/one.json')).json()).flatMap((move) => move.outputs);
  const session = { async run({ planes }) {
    const until = performance.now() + CARD;
    const count = planes.dims[0];
    const policy = new Float32Array(13 * count), value = new Float32Array(3 * count), q = new Float32Array(39 * count);
    for (let i = 0; i < count; i += 1) {
      let hash = 2166136261;
      for (let k = 0; k < 200; k += 1) hash = Math.imul(hash ^ (planes.data[i * 700 + k] + 2 * k), 16777619);
      const output = pool[(hash >>> 0) % pool.length];
      policy.set(output.policy, 13 * i); value.set(output.value, 3 * i); q.set(output.q, 39 * i);
    }
    const left = until - performance.now();
    if (left > 2) await new Promise((resolve) => setTimeout(resolve, left - 2));
    while (performance.now() < until) { /* the last moments exactly */ }
    return { policy: { data: policy }, value: { data: value }, q: { data: q } };
  } };
  const ort = { Tensor: class { constructor(_type, data, dims) { this.data = data; this.dims = dims; } }, InferenceSession: { create: async () => session } };
  return manageBackend(await startBackend(ort, null, 'webgpu'), () => { throw new Error('no other network here'); }, options);
}
""".replace('CARD;', f'{CARD};')
CARD_PATCHES = {'/src/neural-runtime.js': [('    return await load(controller.signal, onProgress, options);', '    return await cardNetwork(options);'),
                                           ('/** Where the runtime and the model are fetched from. */', CARD_NETWORK + '/** Where the runtime and the model are fetched from. */')]}


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm', '.json': 'application/json'}

    def end_headers(self):
        if self.server.isolated:
            self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
            self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
            self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def give(self, body, kind):
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in CLOCKS and self.server.clocks:
            text = (ROOT / path[1:]).read_text(encoding='utf-8')
            for old, new in CLOCKS[path] + self.server.more.get(path, []):
                assert text.count(old) == 1, (path, old)
                text = text.replace(old, new)
            return self.give(text.encode(), 'text/javascript')
        if path == MODEL:
            return self.give(self.server.model, 'application/octet-stream')
        if path == '/blank.html':
            return self.give(b'<!doctype html><title>lab</title>', 'text/html')
        return super().do_GET()

    def log_message(self, *_):
        pass


def serve(isolated=True, clocks=True, more=None):
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, directory=str(ROOT)))
    server.isolated, server.clocks, server.more = isolated, clocks, more or {}
    kept = sorted((ROOT / '.model-cache').glob('*.onnx'))
    server.model = kept[0].read_bytes() if kept else b''
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f'http://127.0.0.1:{server.server_port}/'
