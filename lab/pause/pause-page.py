"""Can a call into a Blood module wait for a promise in its middle? pause-page.py <webkit|chromium>, with lab/pause/pause.wasm built"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from labsite import serve  # noqa: E402

server, url = serve(clocks=False)
with sync_playwright() as pw:
    for engine in sys.argv[1:]:
        browser = getattr(pw, engine).launch(headless=True)
        page = browser.new_page()
        page.goto(url + 'blank.html')
        print(engine, browser.version, page.evaluate("""async () => {
          if (!('Suspending' in WebAssembly)) return 'has no WebAssembly.Suspending';
          const module = await WebAssembly.compile(await (await fetch('/lab/pause/pause.wasm')).arrayBuffer());
          const run = async (ask, rounds) => {
            const { exports } = await WebAssembly.instantiate(module, { env: { ask: new WebAssembly.Suspending(ask) } });
            exports.__wasm_call_ctors?.();
            const search = WebAssembly.promising(exports.search);
            const from = performance.now();
            const sum = await search(rounds);
            return { sum, ms: performance.now() - from };
          };
          const want = (rounds) => { let sum = 0; for (let i = 0; i < rounds; i += 1) sum += i * 0.5 * (i + 1); return sum; };
          const slow = await run(async (i) => { await new Promise((resolve) => setTimeout(resolve, 5)); return i * 0.5; }, 20);
          const quick = await run(async (i) => i * 0.5, 20000);
          return `waited 20 times for 5 ms: ${slow.sum === want(20) ? 'right' : 'WRONG ' + slow.sum} after ${slow.ms.toFixed(0)} ms; 20,000 promises kept at once: ${quick.sum === want(20000) ? 'right' : 'WRONG'}, ${(1000 * quick.ms / 20000).toFixed(2)} us each`;
        }"""), flush=True)
        browser.close()
server.shutdown()
