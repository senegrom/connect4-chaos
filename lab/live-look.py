"""Plays a few moves against Brutal on a phone-sized screen and takes a picture: live-look.py <url> <chromium|webkit> <picture.png> [chaos|classic]"""
import json, sys, time
from playwright.sync_api import sync_playwright
url, engine, picture, *more = sys.argv[1:]; chaos = 'classic' not in more
moves = ['3', '2', 'cw', '4', '3', '5'] if chaos else ['3', '3', '2', '4', '1', '5']
READ = """() => { const text = (s) => document.querySelector(s)?.textContent.trim() ?? ''; return { status: text('#statusText'), move: Number(text('#moveInfo').match(/\\d+/)?.[0] ?? -1), info: text('#searchInfo'),
  panel: text('#evaluationLabel'), error: text('#aiErrorText'), wide: document.documentElement.scrollWidth - innerWidth, build: document.querySelector('meta[name="build"]')?.content ?? '' }; }"""
with sync_playwright() as pw:
    browser = getattr(pw, engine).launch(headless=True, args=['--disable-gpu'] if engine == 'chromium' else [])
    context = browser.new_context(**pw.devices['iPhone 13' if engine == 'webkit' else 'Pixel 7'], reduced_motion='reduce')
    context.add_init_script(f"if (location.hostname) localStorage.setItem('connect4-chaos.settings.v1', JSON.stringify({json.dumps(dict(rows=6, cols=7, connect=4, opponent='brutal', startingPlayer=1, chaosMode=chaos))}));")
    page = context.new_page(); errors = []
    page.on('pageerror', lambda e: errors.append(str(e))); page.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
    page.goto(url, wait_until='domcontentloaded', timeout=60_000); page.wait_for_timeout(1500); target = 0
    for move in moves:
        spot = page.locator({'cw': '#rotateCwButton'}[move] if move == 'cw' else f'.cell[data-column="{move}"]').first
        began = time.time(); spot.tap(); target += 2
        while True:
            s = page.evaluate(READ)
            if s['error'] or 'wins' in s['status'] or 'raw' in s['status'] or (s['move'] >= target and not s['status'].startswith('AI')): break
            if time.time() - began > 60: raise SystemExit(f'nothing after a minute: {s}')
            page.wait_for_timeout(25)
        print(f"{move:>2}: {1000 * (time.time() - began):.0f} ms | {s['info'][:90]} | {s['panel']} | {s['status']}")
        if s['error'] or 'wins' in s['status']: break
    page.evaluate('scrollTo(0, 0)'); page.wait_for_timeout(300); page.screenshot(path=picture)
    print('sideways overflow', s['wide'], '| errors', errors, s['error']); browser.close()
