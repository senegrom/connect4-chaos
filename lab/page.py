"""Where the time goes on the page, from the tap to the player's next turn.
    python page.py first <engine> <repetitions> <label=folder or url> ...     the first move of a visit, in parts
    python page.py turns <engine> <rounds> <folder>                            whole rounds at every level
    python page.py steps <engine> <repetitions> <folder>                       the steps before a first move, one by one"""
import functools, http.server, json, os, statistics, sys, threading, time
from playwright.sync_api import sync_playwright

command, engine, count, *places = sys.argv[1:]
count = int(count)
WATCH = open('lab/watch.js', encoding='utf-8').read()


class Handler(http.server.SimpleHTTPRequestHandler):
    """As GitHub Pages sends the files: kept open, and good for ten minutes."""
    protocol_version = 'HTTP/1.1'
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, '.js': 'text/javascript; charset=utf-8', '.bin': 'application/octet-stream', '.wasm': 'application/wasm'}

    def end_headers(self):
        self.send_header('Cache-Control', 'max-age=600')
        if os.environ.get('ISOLATED'):
            self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
            self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        super().end_headers()

    def log_message(self, *a):
        pass


def address(place):
    if place.startswith('http'):
        return place
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Handler, directory=place))
    server.daemon_threads = True
    server.handle_error = lambda *a: None  # a browser that closes its connections is no news
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f'http://127.0.0.1:{server.server_port}/'


def middle(values):
    return statistics.median(values) if values else 0


def context_for(browser, playwright, config, workers='allow', motion='no-preference'):
    context = browser.new_context(**playwright.devices['iPhone 13' if engine == 'webkit' else 'Pixel 7'], service_workers=workers, reduced_motion=motion)
    context.add_init_script(f"if (location.hostname) localStorage.setItem('connect4-chaos.settings.v1', JSON.stringify({json.dumps(config)}));")
    context.add_init_script(WATCH)
    return context


def parts(turn):
    """The log of a turn, taken apart; milliseconds."""
    log, end = turn['log'], turn['end']
    tap = next(entry['at'] for entry in log if entry['what'] == 'click')
    found = {'whole': end - tap, 'painted': next((entry['at'] for entry in log if entry['what'] == 'painted'), end) - tap}
    post = next((entry for entry in log if entry['what'] == 'post'), None)
    pauses = [entry for entry in log if entry['what'] == 'timer' and entry['wait'] in (360, 320, 420, 280, 260)]
    result = next((entry for entry in log if entry['what'] == 'message' and entry['kind'] == 'result'), None)
    found['animation'] = sum(entry['at'] - entry['asked'] for entry in pauses if entry['asked'] >= tap and entry['at'] <= end)
    if not post or not result:
        return found
    own = sum(entry['at'] - entry['asked'] for entry in pauses if entry['at'] <= post['at'])
    theirs = sum(entry['at'] - entry['asked'] for entry in pauses if entry['asked'] >= result['at'] and entry['at'] <= end)
    messages = [entry for entry in log if entry['what'] == 'message']
    phase = lambda name: next((entry for entry in messages if entry['kind'] == 'phase' and entry['phase'] == name), None)
    loading, searching = phase('loading'), phase('searching')
    checks = [entry for entry in log if entry['what'] == 'fetch' and entry['url'].startswith('build.json')]
    found.update({
        'before': post['at'] - tap - own, 'check': sum(entry['took'] for entry in checks if entry['at'] < post['at']),
        'worker': result['at'] - post['at'], 'to loading': loading['at'] - post['at'], 'to searching': searching['at'] - loading['at'], 'to result': result['at'] - searching['at'],
        'after': end - result['at'] - theirs, 'busy with reports': sum(entry['took'] for entry in messages if entry['kind'] == 'progress'), 'reports': sum(entry['kind'] == 'progress' for entry in messages),
        'elapsed': result.get('elapsed') or 0, 'solver': result.get('solver'), 'nodes': result.get('nodes') or 0, 'new': any(entry['what'] == 'new worker' for entry in log),
    })
    lab, start = result.get('lab'), (loading or {}).get('lab')
    if lab:
        found.update({'module': lab['module'], 'compile': lab['compile'], 'base64': lab['base64'], 'instance': lab['instance'], 'hash': lab['hash'], 'tables': lab['tables'],
                      'in worker': lab['at'] - start['got'], 'choose': lab['at'] - searching['lab']['at'], 'data': searching['lab']['at'] - start['got'], 'graph': lab['ready'] - lab['origin'],
                      'post to origin': lab['origin'] - post['at'], 'ready to got': start['got'] - lab['ready'], 'result on its way': result['at'] - lab['at']})
        found['parts'] = lab.get('parts', {})
        found['outside'] = found['choose'] - lab['module'] - lab['compile'] - lab['base64'] - lab['instance']
    return found


RESOURCES = """() => performance.getEntriesByType('resource').map((entry) => ({ name: entry.name.split('/').pop().split('?')[0], start: entry.startTime, end: entry.responseEnd, bytes: entry.transferSize, size: entry.decodedBodySize }))"""
CONFIGS = {
    'chaos brutal': dict(rows=6, cols=7, connect=4, opponent='brutal', chaosMode=True),
    'classic brutal': dict(rows=6, cols=7, connect=4, opponent='brutal', chaosMode=False),
    'classic perfect': dict(rows=6, cols=7, connect=4, opponent='perfect', chaosMode=False),
    'classic easy': dict(rows=6, cols=7, connect=4, opponent='easy', chaosMode=False),
    'chaos perfect 4x5': dict(rows=4, cols=5, connect=4, opponent='perfect', chaosMode=True),
}


def play(page, selector):
    page.evaluate('() => window.__lab.turn()')
    spot = page.locator(selector).first
    began = time.time()
    spot.tap()
    turn = page.evaluate('() => Promise.race([window.__lab.promise, new Promise((done) => setTimeout(() => done(null), 60000))])')
    if turn is None:
        raise SystemExit(f"nothing after a minute: {page.evaluate('() => [window.__lab.seen, window.__lab.log.slice(-8)]')}")
    if turn['failed']:
        raise SystemExit(f"the page says: {turn['failed']}")
    turn['outer'] = 1000 * (time.time() - began)
    return turn


def show(found, names):
    return ', '.join(f'{name} {found[name]:.0f}' if found.get(name, 0) >= 10 else f'{name} {found.get(name, 0):.1f}' for name in names if name in found)


def named(turns_):
    names = sorted({name for turn in turns_ for name in turn.get('parts', {})}, key=lambda name: -sum(turn.get('parts', {}).get(name, 0) for turn in turns_))
    return '    parts in the worker, median and mean: ' + ', '.join(f"{name} {middle([turn.get('parts', {}).get(name, 0) for turn in turns_]):.2f} {sum(turn.get('parts', {}).get(name, 0) for turn in turns_) / max(1, len(turns_)):.2f}" for name in names)


def first(playwright, browser):
    for place in places:
        label, _, folder = place.partition('=')
        url = address(folder)
        for name, config in CONFIGS.items():
            if folder.startswith('http') and name not in ('chaos brutal', 'classic brutal', 'classic perfect'):
                continue
            if name not in os.environ.get('ONLY', name).split(','):
                continue
            for workers in os.environ.get('WORKERS', 'allow,block').split(','):
                turns, second, graphs, outer = [], [], [], []
                for _ in range(count):
                    context = context_for(browser, playwright, {**config, 'startingPlayer': 1}, workers)
                    page = context.new_page()
                    page.goto(url, wait_until='domcontentloaded', timeout=60_000)
                    page.wait_for_selector('.cell')
                    page.wait_for_timeout(1500)
                    column = config['cols'] // 2
                    one = play(page, f'.cell[data-column="{column}"]')
                    turns.append(parts(one))
                    outer.append(one['outer'])
                    if page.workers:
                        graphs.append(page.workers[0].evaluate(RESOURCES))
                    page.wait_for_timeout(200)
                    second.append(parts(play(page, f'.cell[data-column="{column - 1}"]')))
                    context.close()
                keys = [key for key in turns[0] if isinstance(turns[0][key], (int, float)) and not isinstance(turns[0][key], bool)]
                middles = lambda list_: {key: middle([turn.get(key, 0) for turn in list_]) for key in keys}
                print(f"F {label} {engine}, {name}, service worker {workers}, {count} visits, {turns[0].get('solver') or 'search'}\n    first:  {show(middles(turns), keys)}\n    second: {show(middles(second), keys)}\n    seen from outside {middle(outer):.0f}", flush=True)
                print(named(turns), flush=True)
                if graphs and _ == count - 1 and name in ('chaos brutal', 'classic perfect'):
                    graph = graphs[-1]
                    print(f"    the worker loads {len(graph)} files, {sum(entry['size'] for entry in graph) / 1000:.0f} KB, {sum(entry['bytes'] for entry in graph) / 1000:.0f} KB over the network: "
                          + ', '.join(f"{entry['name']} {entry['start']:.0f}-{entry['end']:.0f}" for entry in sorted(graph, key=lambda entry: entry['start'])), flush=True)


BOARD = """() => { const cells = [...document.querySelectorAll('.cell')], rows = 1 + Math.max(...cells.map((cell) => Number(cell.dataset.row))), cols = cells.length / rows;
  return Array.from({ length: rows }, (_, row) => cells.slice(cols * row, cols * row + cols).map((cell) => cell.matches('.red') ? 1 : cell.matches('.yellow') ? 2 : 0)); }"""
PERSON = """async ([base, board, connect, chaosMode]) => (await import(base + 'src/ai.js')).chooseMove({ board, currentPlayer: 1, connect, chaosMode }, { difficulty: 'medium' }).action"""


def turns(playwright, browser):
    url = address(places[0])
    plans = [(f'{kind} {level}', dict(rows=6, cols=7, connect=4, opponent=level, chaosMode=kind == 'chaos')) for level in ('easy', 'medium', 'hard', 'brutal') for kind in ('classic', 'chaos')]
    plans += [('classic perfect', CONFIGS['classic perfect']), ('chaos perfect 4x5', CONFIGS['chaos perfect 4x5'])]
    for name, config in plans:
        if name not in os.environ.get('ONLY', name).split(','):
            continue
        every, rules, painted = [], {}, []
        for number in range(count):
            context = context_for(browser, playwright, {**config, 'startingPlayer': 1})
            page, helper = context.new_page(), context.new_page()
            page.goto(url, wait_until='domcontentloaded', timeout=60_000)
            helper.goto(url + 'build.json')
            page.bring_to_front()
            page.wait_for_selector('.cell')
            page.wait_for_timeout(1000)
            page_isolated = page.evaluate('() => window.crossOriginIsolated')
            for index in range(12):
                board = page.evaluate(BOARD)
                action = {'type': 'drop', 'column': (2 + number + 3 * index) % len(board[0])} if index < 2 else helper.evaluate(PERSON, [url, board, config['connect'], config['chaosMode']])
                selector = f".cell[data-column=\"{action['column']}\"]" if action['type'] == 'drop' else {'flip': '#flipButton', 'rotateCW': '#rotateCwButton', 'rotateCCW': '#rotateCcwButton'}[action['type']]
                turn = play(page, selector)
                if turn['over']:
                    break
                found = parts(turn)
                if 'worker' in found:
                    found['index'] = index
                    every.append(found)
                    painted.append(found['painted'] - found['whole'])
                    for key, (times, took) in turn['rules'].items():
                        entry = rules.setdefault(key, [0, 0])
                        entry[0] += times
                        entry[1] += took
            context.close()
        later = [turn for turn in every if not turn['new']]
        if os.environ.get('ISOLATED'):
            print(f"I {engine}, {name}: isolated {page_isolated}, outside the module, sorted: " + ' '.join(f"{turn.get('outside', 0):.2f}" for turn in sorted(later, key=lambda turn: turn.get('outside', 0))), flush=True)
        keys = ['whole', 'animation', 'before', 'worker', 'in worker', 'module', 'outside', 'data', 'result on its way', 'after', 'busy with reports', 'reports']
        mean = lambda key: sum(turn.get(key, 0) for turn in later) / max(1, len(later))
        print(named(later))
        print(f"T {engine}, {name}: {len(later)} turns after the first\n    mean:   " + show({key: mean(key) for key in keys}, keys) + "\n    median: " + show({key: middle([turn.get(key, 0) for turn in later]) for key in keys}, keys)
              + f"\n    drawn {middle(painted):.0f} later | rules a turn, times and ms: " + ', '.join(f'{key} {times / len(every):.1f} {took / len(every):.2f}' for key, (times, took) in sorted(rules.items(), key=lambda item: -item[1][1])), flush=True)


def steps(playwright, browser):
    url = address(places[0])
    ONE = """async (which) => { const at = document.baseURI + 'src/', lab = await import(at + 'lab-steps.js');
      if (which < 0) return lab.module(at);
      return lab.table(at, ...lab.TABLES[which], async (name) => new Uint8Array(await (await fetch(document.baseURI + name)).arrayBuffer())); }"""
    for which in range(-1, 9):
        runs = []
        for _ in range(count):
            context = browser.new_context(service_workers='block')
            page = context.new_page()
            page.goto(url, wait_until='domcontentloaded', timeout=60_000)
            page.wait_for_timeout(400)
            runs.append(page.evaluate(ONE, which))
            context.close()
        middles = {}
        for key, value in runs[0].items():
            values = [run[key] for run in runs]
            middles[key] = middle(values) if isinstance(value, (int, float)) else [middle([run[i] for run in values]) for i in range(len(value))] if isinstance(value, list) else value
        print(f'S {engine}, median of {count}: {json.dumps(middles)}', flush=True)


CAN = """async () => {
  const base = document.baseURI, said = {}, timed = async (work) => { const t = performance.now(); await work(); return Math.round((performance.now() - t) * 10) / 10; };
  const attempt = async (name, work) => { try { said[name] = await work() ?? 'works'; } catch (error) { said[name] = String(error).slice(0, 170); } };
  await attempt('import of an empty module', () => import(base + 'assets/empty.wasm').then(() => 'works'));
  await attempt('import of the search', () => import(base + 'assets/search.wasm').then(() => 'works'));
  await attempt('worker from a module', () => new Promise((done) => { const worker = new Worker(base + 'assets/empty.wasm', { type: 'module' }); worker.onerror = (event) => done('fails ' + (event.message ?? '')); setTimeout(() => done('no error, no message'), 2500); }));
  await attempt('service worker from a module', () => navigator.serviceWorker.register(base + 'assets/search.wasm', { scope: base + 'assets/' }).then(() => 'works'));
  const imports = { env: { progress() {} } };
  await attempt('fetched and compiled as it arrives, ms', async () => [await timed(() => WebAssembly.instantiateStreaming(fetch(base + 'assets/search.wasm'), imports)), await timed(() => WebAssembly.instantiateStreaming(fetch(base + 'assets/search.wasm'), imports))].join(', '));
  return said; }"""


def can(playwright, browser):
    page = browser.new_context().new_page()
    page.goto(address(places[0]), wait_until='domcontentloaded')
    page.wait_for_timeout(800)
    print(f'C {engine}: {json.dumps(page.evaluate(CAN))}', flush=True)


with sync_playwright() as playwright:
    browser = getattr(playwright, engine).launch(headless=True, args=['--disable-gpu'] if engine == 'chromium' else [])
    print(f'== {command} {engine} {browser.version}', flush=True)
    {'first': first, 'turns': turns, 'steps': steps, 'can': can}[command](playwright, browser)
    browser.close()
