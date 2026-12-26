"""The race inside a browser: race-page.py <webkit|chromium> <folder in the site with one.onnx, weights.bin, image.bin and kernel.wasm>"""
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from labsite import serve  # noqa: E402

engine, folder = sys.argv[1:]
server, url = serve(clocks=False)
with sync_playwright() as pw:
    browser = getattr(pw, engine).launch(headless=True)
    for threads in [1, 3]:
        page = browser.new_page()
        page.on('console', lambda message: print(f'{engine} {message.text}', flush=True))
        page.goto(url + 'blank.html')
        page.evaluate("""async ([folder, threads]) => {
          const { assetUrls } = await import('/src/neural-runtime.js');
          const { race } = await import('/lab/kernel/race-core.mjs');
          const urls = assetUrls();
          const ort = await import(urls.runtime);
          ort.env.wasm.wasmPaths = urls.base;
          ort.env.wasm.numThreads = threads;
          const bytes = async (name) => (await fetch(`/${folder}/${name}`)).arrayBuffer();
          await race(ort, { one: new Uint8Array(await bytes('one.onnx')), weights: new Float32Array(await bytes('weights.bin')), image: new Float32Array(await bytes('image.bin')),
            kernel: threads === 1 ? await bytes('kernel.wasm') : null }, (line) => console.log(line));
        }""", [folder, threads])
        page.close()
    browser.close()
server.shutdown()
