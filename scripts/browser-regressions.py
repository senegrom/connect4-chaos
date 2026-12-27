#!/usr/bin/env python3
"""Real-page regression tests. Run against Chromium or WebKit, including touch.

Install: python -m pip install -r scripts/browser-requirements.txt
         python -m playwright install --with-deps chromium webkit
Run:     python scripts/browser-regressions.py --browser chromium
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import traceback
from time import monotonic

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
CONFIG = {"rows": 6, "cols": 7, "connect": 4, "opponent": "human", "startingPlayer": 1, "chaosMode": False}


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *_args):
        pass


@contextmanager
def site():
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(ROOT)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


NEURAL_STUB = """
let phase = 'idle';
export const DOWNLOAD_BYTES = { model: 1, runtime: 1 };
export const neuralLoadState = () => phase;
export const reloadAddsThreads = async () => false;
export const invalidateNeuralNetwork = () => { phase = 'idle'; };
export const cancelNeuralLoad = () => { phase = 'idle'; window.cancelledLoads = (window.cancelledLoads || 0) + 1; };
export const simulationsFor = () => 75;
export const recordSearch = (_network, _elapsed, evaluations) => { window.recordedEvaluations = evaluations; };
export async function loadNeuralNetwork({ onProgress }) {
  phase = 'loading';
  onProgress({ stage: 'session', backend: 'wasm' });
  const network = { backend: 'wasm', perEvaluation: 10, evaluate: async () => {
    const evaluation = window.evaluations = (window.evaluations || 0) + 1;
    await new Promise(resolve => setTimeout(resolve, 15));
    // A test holds the search here, in the evaluation after the last it allows.
    while (evaluation > (window.allowedEvaluations ?? Infinity)) await new Promise(resolve => setTimeout(resolve, 10));
    return { policy: new Float32Array(13), value: new Float32Array(3), q: new Float32Array(39) };
  }};
  if (window.automaticNeural) { phase = 'ready'; return network; }
  // Deliberately ignores cancellation to exercise late native completion.
  return new Promise(resolve => { window.finishNeuralStartup = () => { phase = 'ready'; resolve(network); }; });
}
"""


# The start of an element's one line of text that is painted before its
# ellipsis. WebKit gives text an ellipsis hides no true geometry, so the text
# is measured with the ellipsis off, keeping the ellipsis's own width free.
VISIBLE_START = """(selector) => {
  const line = document.querySelector(selector);
  const text = line.textContent;
  const style = getComputedStyle(line);
  const context = document.createElement('canvas').getContext('2d');
  context.font = `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
  const right = line.getBoundingClientRect().right
    - (line.scrollWidth > line.clientWidth ? context.measureText('…').width : 0);
  line.style.textOverflow = 'clip';
  const range = document.createRange();
  let shown = 0;
  while (shown < text.length) {
    range.setStart(line.firstChild, 0);
    range.setEnd(line.firstChild, shown + 1);
    if (range.getBoundingClientRect().right > right + 0.5) break;
    shown += 1;
  }
  line.style.textOverflow = '';
  return text.slice(0, shown);
}"""


# The repeats of a held key, as the page left them: the element that had the
# focus, the key, and whether the page cancelled what the browser would do.
RECORD_REPEATS = """() => {
  window.repeats = [];
  addEventListener('keydown', (event) => {
    if (event.repeat) repeats.push([event.target.id, event.key, event.defaultPrevented]);
  });
}"""


# The scroll position once the page has come to rest: no transition is
# running and three frames in a row find the same position. The page opens
# with transitions of its own (under reduced motion every property takes 1 ms
# to change), and WebKit brings a focused element into view only in the frame
# after focus() returns. Either can end frames later, and when the page above
# the viewport gets shorter WebKit keeps what is in view where it is and moves
# the scroll position instead. null: no rest within 600 frames.
SETTLED_SCROLL = """() => new Promise((resolve) => {
  let last = null;
  let steady = 0;
  let frames = 0;
  const frame = () => {
    const moving = document.getAnimations()
      .some((animation) => animation.pending || animation.playState === 'running');
    steady = !moving && scrollY === last ? steady + 1 : 0;
    last = scrollY;
    frames += 1;
    if (steady === 3) resolve(scrollY);
    else if (frames === 600) resolve(null);
    else requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
})"""


def wait_for(page, expression: str, timeout_ms: int = 30_000):
    # Playwright's in-page wait_for_function evaluates predicates from a timer,
    # which conflicts with this application's no-unsafe-eval CSP. Poll through
    # the automation evaluation API instead; keep the page policy unchanged.
    deadline = monotonic() + timeout_ms / 1000
    while monotonic() < deadline:
        if page.evaluate(expression):
            return
        page.wait_for_timeout(50)
    raise AssertionError(f"Timed out waiting for: {expression}")


def run(browser_name: str, executable: str | None):
    results = []
    failures = []
    page_number = 0
    with site() as url, sync_playwright() as pw:
        launch = {"headless": True}
        if executable:
            launch["executable_path"] = executable
        browser = getattr(pw, browser_name).launch(**launch)

        @contextmanager
        def page_for(config=None, mobile=False, init=None, runtime=None,
                     service_workers="block", width=None):
            nonlocal page_number
            page_number += 1
            context = browser.new_context(
                service_workers=service_workers,
                viewport={"width": width or (390 if mobile else 1280), "height": 844 if mobile else 800},
                is_mobile=mobile, has_touch=mobile, reduced_motion="reduce",
            )
            if config is not None:
                # Init scripts also run on about:blank, where storage throws.
                context.add_init_script("if (location.protocol === 'http:' "
                    "&& !localStorage.getItem('connect4-chaos.settings.v1')) "
                    f"localStorage.setItem('connect4-chaos.settings.v1', JSON.stringify({json.dumps(config)}));")
            if init:
                context.add_init_script(init)
            page = context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            if runtime:
                page.route("**/src/neural-client.js", lambda route: route.fulfill(
                    status=200, content_type="text/javascript", body=runtime))
            try:
                yield page, errors
                assert not errors, f"Uncaught page errors: {errors}"
            except Exception as error:
                failures.append(f"Context {page_number}: {traceback.format_exc()}")
                print(f"FAIL [{browser_name}] context {page_number}: {error}", flush=True)
                output = ROOT / 'browser-results'
                output.mkdir(exist_ok=True)
                try:
                    diagnostics = page.evaluate("""() => {
                      const frame = document.querySelector('#boardFrame');
                      const board = document.querySelector('#gameBoard');
                      const style = frame && getComputedStyle(frame);
                      return { viewport: [innerWidth, innerHeight], frame: frame?.getBoundingClientRect().toJSON(),
                        board: board?.getBoundingClientRect().toJSON(), frameStyle: style && {
                          width: style.width, maxWidth: style.maxWidth, transform: style.transform,
                          rows: style.getPropertyValue('--rows'), cols: style.getPropertyValue('--cols'),
                          height: style.getPropertyValue('--board-height'), cell: style.getPropertyValue('--height-cell')
                        }};
                    }""")
                    (output / f'{browser_name}-{page_number}-diagnostics.json').write_text(
                        json.dumps({"failure": traceback.format_exc(), "pageErrors": errors, "layout": diagnostics}, indent=2))
                    page.screenshot(path=str(output / f'{browser_name}-{page_number}.png'), full_page=True)
                    (output / f'{browser_name}-{page_number}.html').write_text(page.content())
                    (output / f'{browser_name}-{page_number}-errors.json').write_text(json.dumps(errors))
                except Exception:
                    pass
            finally:
                context.close()

        def passed(name):
            results.append(name)
            print(f"PASS [{browser_name}] {name}", flush=True)

        with page_for() as (page, _):
            page.goto(url)
            page.wait_for_selector(".cell")
            assert page.locator(".cell").count() == 42
            summary = page.locator("#activeRulesSummary").inner_text()
            assert summary.startswith("Classic · 6×7"), summary
            passed("fresh desktop launch")

        with page_for({**CONFIG, "rows": 4, "cols": 10, "chaosMode": True}) as (page, _):
            page.goto(url)
            page.locator("#rotateCwButton").click()
            wait_for(page, "document.querySelector('#gameBoard').getAttribute('aria-rowcount') === '10'")
            wait_for(page, "!document.querySelector('#undoButton').disabled")
            # Wait for the final layout, not an intermediate frame of the transform.
            wait_for(page, "document.querySelector('#gameBoard').getBoundingClientRect().height <= 515")
            size = page.locator("#gameBoard").bounding_box()
            assert size["height"] <= 800 - 18 * 16 + 3, size
            assert page.locator("#gameBoard").get_attribute("aria-colcount") == "4"
            page.locator("#undoButton").click()
            assert page.locator("#gameBoard").get_attribute("aria-rowcount") == "4"
            page.locator("#restartButton").click()
            assert "Move 0" in page.locator("#moveInfo").text_content()
            passed("tall rotated board fits desktop; undo and restart restore orientation")

        with page_for(CONFIG, mobile=True) as (page, _):
            page.goto(url)
            assert page.locator("#settingsBody").is_hidden()
            page.locator("#cell-5-2").tap()
            wait_for(page, "document.querySelector('#moveInfo').textContent.includes('Move 1') && !document.querySelector('#undoButton').disabled")
            page.locator("#cell-5-3").tap()
            wait_for(page, "document.querySelector('#moveInfo').textContent.includes('Move 2') && !document.querySelector('#undoButton').disabled")
            page.reload()
            wait_for(page, "document.querySelector('#moveInfo').textContent.includes('Move 2')")
            assert page.locator(".cell.red").count() == 1
            assert page.locator(".cell.yellow").count() == 1
            page.locator("#undoButton").tap()
            page.reload()
            wait_for(page, "document.querySelector('#moveInfo').textContent.includes('Move 1')")
            assert page.locator(".cell.yellow").count() == 0
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            icon = page.locator('link[rel="apple-touch-icon"]').get_attribute("href")
            assert page.request.get(url + icon.removeprefix("./")).ok
            manifest = page.request.get(url + "manifest.json").json()
            assert manifest["display"] == "standalone"
            passed("mobile touch, reload, undo, no overflow and install assets")

        mobile_failures_before = len(failures)
        for rows, cols in [(10, 10), (10, 4), (4, 10)]:
            with page_for({**CONFIG, "rows": rows, "cols": cols, "chaosMode": True}, mobile=True) as (page, _):
                page.goto(url)
                page.locator("#rotateCwButton").tap()
                # Reduced motion shortens transitions to 1 ms rather than
                # removing them, so for a frame the board still has the width
                # of its old orientation: measure once the frame has settled.
                wait_for(page, f"document.querySelector('#gameBoard').getAttribute('aria-rowcount') === '{cols}' && !document.querySelector('#undoButton').disabled"
                         " && document.querySelector('#boardFrame').getAnimations({subtree: true}).length === 0")
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (rows, cols)
                box = page.locator(".cell").first.bounding_box()
                assert box["width"] >= 24, box
                assert abs(box["width"] - box["height"]) < 1, box
        if len(failures) == mobile_failures_before:
            passed("mobile 10×10 and rectangular rotations retain usable square cells")

        worker = """
        window.Worker = class extends EventTarget {
          postMessage({requestId}) {
            this.requestId = requestId; window.testWorker = this;
            setTimeout(() => this.dispatchEvent(new MessageEvent('message', {data: {
              kind: 'progress', requestId, progress: {solver: 'bitboard-exact', score: 0, solved: false, nodes: 5}
            }})), 0);
          }
          terminate() {}
        };
        """
        with page_for({**CONFIG, "opponent": "medium", "startingPlayer": 2}, init=worker) as (page, _):
            page.goto(url)
            wait_for(page, "document.querySelector('#exactBadge').textContent === 'Searching'")
            assert "draw" not in page.locator("#exactResultText").inner_text()
            page.evaluate("""testWorker.dispatchEvent(new MessageEvent('message', {data: {
              kind: 'result', requestId: testWorker.requestId,
              result: {action: {type: 'drop', column: 3}, solver: 'bitboard-exact', solved: true, score: 0}
            }}))""")
            wait_for(page, "document.querySelector('#statusText').textContent === 'Red to move'")
            assert page.locator("#exactBadge").text_content() == "Proved"
            page.locator("#cell-5-2").click()
            wait_for(page, "document.querySelector('#exactBadge').textContent === 'Searching'")
            assert "draw" not in page.locator("#exactResultText").inner_text()
            passed("unfinished proof is not a draw; completed proof invalidates after human move")

        with page_for({**CONFIG, "opponent": "neural", "startingPlayer": 2}, mobile=True, runtime=NEURAL_STUB) as (page, _):
            page.goto(url)
            page.locator("#downloadConfirmButton").tap()
            wait_for(page, "typeof finishNeuralStartup === 'function'")
            page.locator("#downloadCancelButton").tap()
            assert not page.locator("#downloadDialog").is_visible()
            wait_for(page, "document.querySelector('#statusText').textContent === 'AI unavailable'")
            page.evaluate("finishNeuralStartup()")
            page.wait_for_timeout(150)
            assert page.locator(".cell.yellow").count() == 0
            assert "Move 0" in page.locator("#moveInfo").text_content()
            assert page.evaluate("cancelledLoads") == 1
            page.locator("#settingsToggle").tap()
            page.locator("#opponentInput").select_option("human")
            page.locator('#settingsForm [type="submit"]').tap()
            assert page.locator("#aiRecovery").is_hidden()
            passed("mobile Cancel during startup prevents late moves and restores human controls")

        with page_for({**CONFIG, "opponent": "neural", "startingPlayer": 2}, runtime=NEURAL_STUB) as (page, _):
            page.goto(url)
            page.locator("#downloadConfirmButton").click()
            wait_for(page, "typeof finishNeuralStartup === 'function'")
            page.evaluate("window.oldStartup = finishNeuralStartup; document.querySelector('#restartButton').click()")
            wait_for(page, "finishNeuralStartup !== oldStartup")
            page.evaluate("oldStartup()")
            page.wait_for_timeout(100)
            assert page.locator("#downloadDialog").is_visible(), "old completion closed the replacement dialog"
            page.locator("#downloadCancelButton").click()
            assert page.locator(".cell.yellow").count() == 0
            passed("restart invalidates an old startup without closing the new dialog")

        # The stub holds the search after its root and two simulations, so
        # Move now lands before the minimum of 16, and the page must show the
        # press at once rather than look as if it ignored it.
        with page_for({**CONFIG, "opponent": "neural", "startingPlayer": 2}, runtime=NEURAL_STUB,
                      init="window.automaticNeural = true; window.allowedEvaluations = 3;") as (page, _):
            page.goto(url)
            page.locator("#downloadConfirmButton").click()
            wait_for(page, "window.evaluations === 4")
            button = page.locator("#moveNowButton")
            offer = "Play the best move found so far, once the search has its minimum"
            assert button.get_attribute("title") == offer, button.get_attribute("title")
            button.click()
            assert button.is_disabled() and button.text_content() == "Moving…", button.text_content()
            # Readable while it waits, once its fade has run (reduced motion
            # shortens it to 1 ms, but keeps it), and promising no move at once.
            wait_for(page, "document.querySelector('#moveNowButton').getAnimations().length === 0")
            assert float(page.evaluate("getComputedStyle(document.querySelector('#moveNowButton')).opacity")) >= 0.75
            waiting = "The AI moves once its search has its minimum"
            assert button.get_attribute("title") == waiting, button.get_attribute("title")
            # The thinking line is hidden from screen readers: the board, which
            # takes the focus the button held, says the press registered.
            heard = page.locator("#selectedColumnStatus").text_content()
            assert heard.startswith("Move now: the AI moves once its search has its minimum."), heard
            # At its next simulation the search says it moves after its
            # minimum, and the bar measures against that.
            page.evaluate("window.allowedEvaluations = 4")
            wait_for(page, "document.querySelector('#thinkingProgress').textContent.startsWith('Moving after')")
            note = "Moving after 16 simulations, the minimum, on wasm"
            assert page.locator("#thinkingProgress").text_content() == note
            assert page.locator("#searchInfo").text_content() == f"{note} · 19%"
            assert page.evaluate("document.querySelector('#thinkingBar').value") == 3 / 16
            page.evaluate("window.allowedEvaluations = Infinity")
            wait_for(page, "document.querySelector('#statusText').textContent === 'Red to move'")
            # The reports count the work the stub did: the root and 16.
            info = page.locator("#searchInfo").text_content()
            actual = page.evaluate("window.recordedEvaluations")
            assert actual == 17, (actual, info)
            assert f"{actual - 1} simulations" in info, (actual, info)
            # The panel names what it shows: the network's own estimate, from
            # the work actually done, and the network alone for the position
            # the move made. The stub's zero logits are a third each.
            assert page.locator("#evaluationDescription").inner_text() == f"Neural network estimate after {actual - 1} simulations"
            assert page.locator("#evaluationLabel").inner_text() == "AI\u00a033%\u00a0· Draw\u00a034%\u00a0· You\u00a033%"
            assert page.locator("#evaluationNetwork").inner_text() == "Network alone: AI\u00a033%\u00a0· Draw\u00a034%\u00a0· You\u00a033%"
            # Past the minimum, the next search stops at its next simulation:
            # 21, neither the minimum nor the stub's 75.
            page.evaluate("window.evaluations = 0; window.allowedEvaluations = 21")
            page.locator('.cell[data-column="3"]').first.click()
            wait_for(page, "window.evaluations === 22")
            page.locator("#moveNowButton").click()
            page.evaluate("window.allowedEvaluations = Infinity")
            wait_for(page, "document.querySelector('#statusText').textContent === 'Red to move'")
            info = page.locator("#searchInfo").text_content()
            actual = page.evaluate("window.recordedEvaluations")
            assert actual == 22, (actual, info)
            assert f"{actual - 1} simulations" in info, (actual, info)
            assert page.locator("#evaluationDescription").inner_text() == f"Neural network estimate after {actual - 1} simulations"
            passed("Move now before the minimum shows at once and moves after it; the reports and the analysis "
                   "count the work done")

        # A phone shows only the start of the thinking line, which must hold
        # the count Move now waits for and the start of its unit: a note cut
        # to "16 s…" reads as seconds. How much more fits depends on the font:
        # Segoe UI shows "16 simulation…" here, and DejaVu Sans, wider and a
        # common Linux default, has room for "16 sim…". A tap in WebKit never
        # focuses the button, so the press is announced without the board's
        # focus there.
        with page_for({**CONFIG, "opponent": "neural", "startingPlayer": 2}, mobile=True, width=360,
                      runtime=NEURAL_STUB,
                      init="window.automaticNeural = true; window.allowedEvaluations = 3;") as (page, _):
            page.goto(url)
            page.locator("#downloadConfirmButton").tap()
            wait_for(page, "window.evaluations === 4")
            page.locator("#moveNowButton").tap()
            heard = page.locator("#selectedColumnStatus").text_content()
            assert heard.startswith("Move now: the AI moves once its search has its minimum."), heard
            page.evaluate("window.allowedEvaluations = 4")
            wait_for(page, "document.querySelector('#thinkingProgress').textContent.startsWith('Moving after')")
            shown = page.evaluate(VISIBLE_START, "#thinkingProgress")
            assert "16 si" in shown, shown
            page.evaluate("window.allowedEvaluations = Infinity")
            wait_for(page, "document.querySelector('#statusText').textContent === 'Red to move'")
            passed("a 360 px phone shows the count Move now waits for, and the press is announced")

        # Enter presses Move now as the key goes down, and the board takes the
        # focus of the disabled button. A key that stays down repeats, and the
        # board dropped a disc for the player at the first repeat after the
        # AI's move. Playwright sends a key that is already down as a repeat.
        with page_for({**CONFIG, "opponent": "neural", "startingPlayer": 2}, runtime=NEURAL_STUB,
                      init="window.automaticNeural = true; window.allowedEvaluations = 21;") as (page, _):
            page.goto(url)
            page.locator("#downloadConfirmButton").click()
            wait_for(page, "window.evaluations === 22")
            page.evaluate(RECORD_REPEATS)
            page.locator("#moveNowButton").focus()
            page.keyboard.down("Enter")
            assert page.evaluate("document.activeElement.id") == "gameBoard"
            page.evaluate("window.allowedEvaluations = Infinity")
            wait_for(page, "document.querySelector('#statusText').textContent === 'Red to move'")
            assert page.locator("#gameBoard").get_attribute("aria-disabled") == "false"
            for _ in range(3):
                page.keyboard.down("Enter")
            page.wait_for_timeout(100)
            assert page.evaluate("repeats") == [["gameBoard", "Enter", True]] * 3
            assert page.locator("#moveInfo").text_content().startswith("Move 1 ")
            assert page.locator(".cell.red").count() == 0
            # Released and pressed again, the key plays the player's own move.
            page.keyboard.up("Enter")
            page.keyboard.press("Enter")
            wait_for(page, "document.querySelectorAll('.cell.red').length === 1")
            passed("an Enter still held from Move now plays no move for the player")

        # One press is one action, however long the key stays down. A Space
        # held on the board dropped a disc for the other player as well, and a
        # held F flipped for both in turn. To a button every repeat of Enter
        # is another click, which opened and shut the settings; Space is the
        # button's own, and presses it once, when the key comes up.
        with page_for({**CONFIG, "chaosMode": True}) as (page, _):
            page.goto(url)
            page.wait_for_selector(".cell")
            page.evaluate(RECORD_REPEATS)

            def hold(key, move):
                # The round is idle at this move, so a repeat could act.
                wait_for(page, f"document.querySelector('#moveInfo').textContent.startsWith('Move {move} ')"
                         " && document.querySelector('#gameBoard').getAttribute('aria-busy') === 'false'")
                for _ in range(3):
                    page.keyboard.down(key)
                page.keyboard.up(key)
                page.wait_for_timeout(100)
                info = page.locator("#moveInfo").text_content()
                assert info.startswith(f"Move {move} "), (key, info)

            page.locator("#gameBoard").focus()
            # Read at rest, before and after: read as focus() returned, the
            # position was one the opening layout had yet to leave, and the
            # check failed on WebKit with no key's doing.
            scrolled = page.evaluate(SETTLED_SCROLL)
            assert scrolled is not None, "the page did not come to rest after it loaded"
            page.keyboard.down("Space")
            hold("Space", 1)
            assert page.evaluate(SETTLED_SCROLL) == scrolled, "a held Space scrolled the page"
            page.keyboard.down("f")
            hold("f", 2)
            toggle = page.locator("#settingsToggle")
            toggle.focus()
            page.keyboard.down("Enter")
            hold("Enter", 2)
            assert toggle.get_attribute("aria-expanded") == "true", "a held Enter pressed the button again"
            page.keyboard.down("Space")
            hold("Space", 2)
            assert toggle.get_attribute("aria-expanded") == "false", "a held Space did not press the button once"
            assert page.evaluate("repeats") == (
                [["gameBoard", " ", True]] * 3 + [["gameBoard", "f", True]] * 3
                + [["settingsToggle", "Enter", True]] * 3 + [["settingsToggle", " ", False]] * 3)
            passed("a key held down acts once: Space on the board, the F shortcut, Enter and Space on a button")

        # A dialog focuses one of its buttons as it opens, and the download
        # prompt the one that agrees. Opened by the AI's turn while the key
        # that played the player's move was still down, it was answered by
        # that key: by Enter at its next repeat, by Space as it came up.
        prompt_failures_before = len(failures)
        for key, name in (("Enter", "Enter"), ("Space", " ")):
            with page_for({**CONFIG, "opponent": "neural"}, runtime=NEURAL_STUB) as (page, _):
                page.goto(url)
                page.wait_for_selector(".cell")
                page.evaluate(RECORD_REPEATS)
                page.locator("#gameBoard").focus()
                page.keyboard.down(key)
                page.wait_for_selector("#downloadDialog[open]")
                assert page.evaluate("document.activeElement.id") == "downloadConfirmButton"
                for _ in range(3):
                    page.keyboard.down(key)
                page.keyboard.up(key)
                page.wait_for_timeout(100)
                assert page.evaluate("repeats") == [["downloadConfirmButton", name, True]] * 3
                assert page.locator("#downloadConfirmButton").is_visible(), f"{key} answered the prompt"
                assert page.evaluate("localStorage.getItem('connect4-chaos.download.neural-opponent')") is None
                page.locator("#downloadCancelButton").click()
        if len(failures) == prompt_failures_before:
            passed("the key that played a move does not answer the download prompt its reply opens")

        # The site makes itself cross-origin isolated through a service worker
        # so WebAssembly inference can use several threads. The embedder
        # policy that isolation requires also governs Web Workers, and this
        # game runs its AI in one: if the worker's script were served without
        # a resource policy it would fail to start and no opponent would move
        # at all. Every other scenario blocks service workers so its request
        # stubs are honoured; this one keeps them, which is the only place
        # that combination is exercised.
        with page_for({**CONFIG, "opponent": "medium", "startingPlayer": 1},
                      service_workers="allow") as (page, _):
            page.goto(url)
            wait_for(page, "!!navigator.serviceWorker.controller")
            page.goto(url)          # isolation is decided when a page is navigated to
            wait_for(page, "self.crossOriginIsolated === true")
            page.locator("#cell-5-3").click()
            # The AI answering at all means its worker started under the
            # embedder policy; the move number is the proof.
            wait_for(page, "document.querySelector('#moveInfo').textContent.includes('Move 2')",
                     timeout_ms=60_000)
            assert page.evaluate("self.crossOriginIsolated") is True
            passed("the isolation worker leaves the AI's own Web Worker able to start")

        # Resolve a delayed catalog after the user chooses another opponent.
        with page_for({**CONFIG, "rows": 4, "cols": 4, "opponent": "perfect"}) as (page, _):
            pending = []
            page.route("**/data/perfect-classic/manifest.json", lambda route: pending.append(route))
            page.goto(url, wait_until="domcontentloaded")
            page.locator("#settingsToggle").click()
            assert page.locator("#opponentInput").input_value() == "perfect"
            assert page.locator('#settingsForm [type="submit"]').is_disabled()
            page.locator("#opponentInput").select_option("easy")
            assert pending
            pending[0].fulfill(status=200, content_type="application/json",
                               body=(ROOT / "data/perfect-classic/manifest.json").read_text())
            wait_for(page, "!document.querySelector('#perfectOpponentOption').disabled")
            assert page.locator("#opponentInput").input_value() == "easy"
            assert "forgiving" in page.locator("#opponentHint").inner_text()
            passed("late catalog cannot override a newer opponent selection")

        browser.close()
    if failures:
        raise AssertionError("Browser regression failures:\n" + "\n".join(failures))
    print(f"{len(results)} browser regression scenarios passed ({browser_name}).", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--browser", choices=["chromium", "webkit"], default="chromium")
    parser.add_argument("--executable", default=None)
    args = parser.parse_args()
    run(args.browser, args.executable)