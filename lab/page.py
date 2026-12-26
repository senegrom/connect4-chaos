"""Moves of the Neural level in the real page, taken apart: page.py <webkit|chromium> <phone|desktop> <first|later> <cpu|gpu|card> <moves> [rows,cols,chaos|classic ...]
first: as on a first visit, one thread. later: the page is isolated, so several threads."""
import json
import os
import statistics
import sys
import time

from playwright.sync_api import sync_playwright

from labsite import CARD_PATCHES, TIMERS, serve

engine, device, visit, where, moves, *rounds = sys.argv[1:]
moves = int(moves)
GPU = json.loads(os.environ.get('GPU_ARGS', '[]'))
CHANNEL = os.environ.get('GPU_CHANNEL') or None
replies = {'chaos': ['3', '2', 'cw', '4', '3', '5', 'flip', '1', '2', '4', '0', '3'], 'classic': ['3', '3', '2', '4', '1', '5', '0', '2', '4', '1', '6', '3']}
READ = """() => ({ status: document.querySelector('#statusText').textContent, moves: window.meterMoves?.length ?? 0, move: Number(document.querySelector('#moveInfo').textContent.match(/\\d+/)?.[0] ?? -1),
  info: document.querySelector('#searchInfo').textContent.trim(), error: document.querySelector('#aiErrorText').textContent })"""


def ms(value):
    return f'{value:.0f}' if value >= 100 else f'{value:.1f}' if value >= 10 else f'{value:.2f}'


server, url = serve(isolated=visit == 'later', more=CARD_PATCHES if where == 'card' else None)
with sync_playwright() as pw:
    options = {'headless': not (where == 'gpu' and os.environ.get('GPU_WINDOW'))}
    if engine == 'chromium':
        options['args'] = GPU if where == 'gpu' else ['--disable-gpu']
        if where == 'gpu' and CHANNEL:
            options['channel'] = CHANNEL
    browser = getattr(pw, engine).launch(**options)
    look = pw.devices[{'webkit': 'iPhone 13', 'chromium': 'Pixel 7'}[engine]] if device == 'phone' else {'viewport': {'width': 1280, 'height': 900}}
    for spec in rounds:
        rows, cols, mode = spec.split(',')
        settings = {'rows': int(rows), 'cols': int(cols), 'connect': 4, 'opponent': 'neural', 'startingPlayer': 2, 'chaosMode': mode == 'chaos'}
        context = browser.new_context(**look, service_workers='block', reduced_motion='reduce')
        context.add_init_script(f"if (location.protocol === 'http:') {{ localStorage.setItem('connect4-chaos.settings.v1', JSON.stringify({json.dumps(settings)})); localStorage.setItem('connect4-chaos.download.neural-opponent', 'yes'); }}")
        context.add_init_script(TIMERS)
        page = context.new_page()
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)[:200]))
        page.on('console', lambda m: errors.append(m.text[:200]) if m.type == 'error' else None)
        started = time.time()
        page.goto(url, wait_until='domcontentloaded', timeout=60_000)
        label = f'{engine} {device} {visit} {rows}x{cols} {mode}'

        def turn(target):
            end = time.time() + 240
            while time.time() < end:
                seen = page.evaluate(READ)
                if seen['error'] or 'wins' in seen['status'] or 'raw' in seen['status'] or (seen['move'] >= target and seen['status'] == 'Red to move'):
                    return seen
                page.wait_for_timeout(150)
            raise SystemExit(f'nothing after 240 s: {seen}')

        seen = turn(1)
        if seen['error']:
            print(f'{label}: {seen["error"]} {errors}')
            context.close()
            continue
        print(f'{label}: ready and moved after {time.time() - started:.1f} s; isolated {page.evaluate("crossOriginIsolated")}, cores reported {page.evaluate("navigator.hardwareConcurrency")} | {seen["info"][:110]}', flush=True)
        target = 1
        for reply in replies[mode]:
            if seen['moves'] >= moves or seen['error'] or 'wins' in seen['status'] or 'raw' in seen['status']:
                break
            spot = {'cw': '#rotateCwButton', 'flip': '#flipButton'}.get(reply) or f'.cell[data-column="{reply}"]'
            element = page.locator(spot).first
            element.tap() if device == 'phone' else element.click()
            target += 2
            seen = turn(target)
        done = page.evaluate('window.meterMoves ?? []')
        if not done:
            print(f'{label}: no searched move. {seen} {errors}')
            context.close()
            continue
        rows_ = []
        for move in done:
            each = move['each']
            body = sum(call['body'] for call in each)
            run = sum(call['run'] for call in each)
            rows_.append({'move': move['elapsed'], 'network': run, 'planes': body - run, 'messages': move['evaluate'] - body, 'timer': move['timer'], 'drawing': move['progress'],
                          'search': move['elapsed'] - move['evaluate'] - move['timer'] - move['progress']})
        whole = sum(row['move'] for row in rows_)
        parts = ' + '.join(f'{name} {ms(statistics.mean(row[name] for row in rows_))} ({100 * sum(row[name] for row in rows_) / whole:.2f}%)' for name in ['network', 'planes', 'messages', 'timer', 'drawing', 'search'])
        print(f'{label}: {done[-1]["backend"]}, batch {done[-1]["batch"]}, {len(done)} moves of {ms(statistics.mean(row["move"] for row in rows_))} ms = {parts}', flush=True)
        print(f'   simulations {[move["simulations"] for move in done]} of {[move["planned"] for move in done]}, positions {[move["positions"] for move in done]}, calls {[move["calls"] for move in done]}, one position now {ms(done[-1]["perEvaluation"])} ms'
              f' | search of each move {[round(row["search"], 1) for row in rows_]} | network of each move {[round(row["network"]) for row in rows_]}')
        calls = [call for move in done for call in move['each']]
        if calls:
            def middle(pick):
                return ms(statistics.median(pick(call) for call in calls))
            print(f'   {len(calls)} calls, medians in ms: network {middle(lambda c: c["run"])}, planes and tensors {middle(lambda c: c["body"] - c["run"])}, post {middle(lambda c: c["posted"] - c["sent"])}, to the worker {middle(lambda c: c["received"] - c["posted"])}, opened {middle(lambda c: c["opened"] - c["received"])}, '
                  f'back {middle(lambda c: c["heard"] - c["answered"])}, opened {middle(lambda c: c["read"] - c["heard"])}; there and back without the worker\'s own time {middle(lambda c: (c["read"] - c["sent"]) - (c["answered"] - c["opened"]))}; the timer {ms(sum(m["timer"] for m in done) / max(1, sum(m["timers"] for m in done)))} a round in {sum(m["timers"] for m in done)}')
        if errors:
            print('   errors', errors[:4])
        context.close()
    browser.close()
server.shutdown()
