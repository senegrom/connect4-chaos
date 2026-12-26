"""How long the page's own runtime takes for one position with other versions of the network, inside a browser:
models-page.py <webkit|chromium> <wasm|webgpu> <threads> <positions a call> <model in the site's folder> [...]"""
import json
import os
import sys

from playwright.sync_api import sync_playwright

from labsite import MODEL, serve

engine, provider, threads, count, *models = sys.argv[1:]
RUN = """async ([provider, threads, count, model, level]) => {
  const { assetUrls } = await import('/src/neural-runtime.js');
  const { planeBuffer, writePlanes } = await import('/src/neural-planes.js');
  const urls = assetUrls();
  const ort = await import(urls.runtime);
  ort.env.wasm.wasmPaths = urls.base;
  ort.env.wasm.numThreads = threads;
  ort.env.logLevel = 'error';
  const from = performance.now();
  const bytes = new Uint8Array(await (await fetch(model)).arrayBuffer());
  const session = await ort.InferenceSession.create(bytes, { executionProviders: [provider], graphOptimizationLevel: level });
  const started = performance.now() - from;
  const input = planeBuffer(count);
  for (let i = 0; i < count; i += 1) writePlanes(input, i * 700, 6, 7, 4, true, (row, column) => (row < 2 ? 1 + (row + column) % 2 : 0));
  const times = [];
  let value;
  for (let i = 0; i < 16; i += 1) {
    const tensor = new ort.Tensor('float32', input, [count, 7, 10, 10]);
    const start = performance.now();
    const outputs = await session.run({ planes: tensor });
    if (i >= 6) times.push(performance.now() - start);
    value = Array.from(outputs.value.data.slice(0, 3)).map((number) => number.toFixed(3)).join(' ');
    tensor.dispose(); for (const output of Object.values(outputs)) output.dispose();
  }
  times.sort((a, b) => a - b);
  await session.release();
  return { call: times[5], least: times[0], most: times.at(-1), started, value, threads: ort.env.wasm.numThreads };
}"""
server, url = serve(clocks=False)
with sync_playwright() as pw:
    options = {'headless': True}
    if engine == 'chromium' and provider == 'webgpu':
        options['args'] = json.loads(os.environ.get('GPU_ARGS', '[]'))
        if os.environ.get('GPU_CHANNEL'):
            options['channel'] = os.environ['GPU_CHANNEL']
    for model in models:
        for level in ['basic', 'all'] if provider == 'wasm' else ['all']:
            browser = getattr(pw, engine).launch(**options)
            try:
                page = browser.new_page()
                page.goto(url + 'blank.html')
                got = page.evaluate(RUN, [provider, int(threads), int(count), MODEL if model == 'released' else '/' + model, level])
                print(f"{engine} {provider} threads {got['threads']} {level:5} {model:20} {count} at a time: a call {got['call']:.0f} ms ({got['least']:.0f} to {got['most']:.0f}), a position {got['call'] / int(count):.1f} ms, start {got['started'] / 1000:.1f} s, value {got['value']}", flush=True)
            except Exception as error:  # noqa: BLE001 - what does not run is an answer too
                print(f'{engine} {provider} {level} {model}: {str(error)[:300]}', flush=True)
            browser.close()
server.shutdown()
