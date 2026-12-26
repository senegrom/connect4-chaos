"""What each browser here offers: WebGPU adapters, threads, waiting inside WebAssembly."""
import json
import sys

from playwright.sync_api import sync_playwright

from labsite import serve

ASK = """async () => {
  const out = { isolated: crossOriginIsolated, cores: navigator.hardwareConcurrency, waiting: 'Suspending' in WebAssembly, agent: navigator.userAgent.slice(-60) };
  const step = (() => { const seen = new Set(); let last = performance.now(); const until = last + 50; while (last < until) { const t = performance.now(); if (t !== last) { seen.add(+(t - last).toFixed(4)); last = t; } } return Math.min(...seen); })();
  out.clockStep = step;
  const gpu = navigator.gpu;
  if (!gpu) { out.gpu = 'no navigator.gpu'; return out; }
  try {
    const adapter = await Promise.race([gpu.requestAdapter(), new Promise((_, no) => setTimeout(() => no(new Error('no answer in 20 s')), 20000))]);
    if (!adapter) { out.gpu = 'no adapter'; return out; }
    const { vendor, architecture, device, description, isFallbackAdapter } = adapter.info ?? {};
    out.gpu = { vendor, architecture, device, description, isFallbackAdapter, f16: adapter.features.has('shader-f16'), subgroups: adapter.features.has('subgroups'), maxBuffer: adapter.limits.maxBufferSize };
  } catch (error) { out.gpu = String(error); }
  return out;
}"""
server, url = serve()
tries = [('webkit', {}), ('chromium', {'args': []})]
common = ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist']
for channel in [None, 'chromium', 'chrome']:
    for extra in [[], ['--use-angle=metal'] if sys.platform == 'darwin' else ['--enable-features=Vulkan', '--use-angle=vulkan'], ['--use-webgpu-adapter=swiftshader']]:
        tries.append(('chromium', {'args': common + extra, **({'channel': channel} if channel else {})}))
if sys.platform == 'darwin':
    tries.append(('chromium', {'args': common, 'channel': 'chromium', 'headless': False}))
    tries.append(('webkit', {'headless': False}))
found = None
with sync_playwright() as pw:
    for engine, options in tries:
        name = f"{engine} {options.get('channel', '')} {'window' if options.get('headless') is False else ''} {' '.join(options.get('args', []))}"
        try:
            browser = getattr(pw, engine).launch(**{'headless': True, **options})
            page = browser.new_page()
            page.goto(url + 'blank.html')
            answer = page.evaluate(ASK)
            print(f'{name}: {json.dumps(answer)}', flush=True)
            browser.close()
            gpu = answer['gpu']
            software = isinstance(gpu, dict) and (gpu.get('isFallbackAdapter') or 'swiftshader' in json.dumps(gpu).lower())
            if found is None and engine == 'chromium' and isinstance(gpu, dict) and not software:
                found = options
        except Exception as error:  # noqa: BLE001 - a browser that does not start is an answer too
            print(f'{name}: {str(error).splitlines()[0][:200]}', flush=True)
server.shutdown()
# The first way to start Chromium that has a real card, for page.py.
if found is not None:
    with open('gpu.env', 'w', encoding='utf-8') as file:
        file.write(f"export GPU_ARGS='{json.dumps(found.get('args', []))}' GPU_CHANNEL='{found.get('channel', '')}' GPU_WINDOW='{'yes' if found.get('headless') is False else ''}'\n")
print('a real card:', found)
