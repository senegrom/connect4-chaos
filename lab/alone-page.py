"""The search alone inside a browser, on the recorded moves: alone-page.py <webkit|chromium> <recording.json, in the site's folder> <seconds for each line>"""
import sys

from playwright.sync_api import sync_playwright

from labsite import serve

engine, recording, seconds = sys.argv[1:]
server, url = serve(clocks=False)
with sync_playwright() as pw:
    browser = getattr(pw, engine).launch(headless=True)
    page = browser.new_page()
    page.on('console', lambda message: print(f'{engine} {message.text}', flush=True))
    page.goto(url + 'blank.html')
    page.evaluate("""async ([recording, seconds]) => {
      const { load, report } = await import('/lab/alone.mjs');
      const { watchTimers } = await import('/lab/common.mjs');
      watchTimers();
      await report(load(await (await fetch(recording)).json()), seconds, (line) => console.log(line));
    }""", ['/' + recording, float(seconds)])
    browser.close()
server.shutdown()
