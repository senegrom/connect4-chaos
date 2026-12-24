import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { cp, mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import { PERFECT_CHAOS_RELEASED_POLICIES } from '../src/perfect-chaos-prefix.js';
import { createBuildCheck, OutdatedBuildError, RELOAD_MESSAGE } from '../src/site-build.js';

function clock() {
  let time = 1_000;
  return { now: () => time, advance(ms) { time += ms; } };
}

test('an unstamped page loads as it always has, without asking the site', async () => {
  const check = createBuildCheck({ build: 'dev', currentBuild: () => assert.fail('nothing to compare') });
  assert.equal(check.stamped, false);
  assert.equal(await check.isOutdated(), false);
  await check.ensureCurrent();
});

test('a newer deploy is found once and then stays found', async () => {
  const time = clock();
  let deployed = { build: 'abc123' };
  let asked = 0;
  const outdated = [];
  const check = createBuildCheck({ build: 'abc123', now: time.now, onOutdated: (found) => outdated.push(found),
    currentBuild: async () => { asked += 1; return deployed; } });
  assert.equal(check.stamped, true);
  assert.equal(await check.isOutdated(), false);
  // A minute passes between questions; the page does not ask on every move.
  deployed = { build: 'def456', refresh: ['src/app.js'] };
  assert.equal(await check.isOutdated(), false);
  assert.equal(asked, 1);
  time.advance(60_000);
  assert.equal(await check.isOutdated(), true);
  // The page renews its cached code once, as soon as it knows.
  assert.deepEqual(outdated, [{ build: 'def456', refresh: ['src/app.js'] }]);
  await assert.rejects(check.ensureCurrent(), (error) => error instanceof OutdatedBuildError
    && error.name === 'OutdatedBuildError' && error.message === RELOAD_MESSAGE);
  deployed = { build: 'abc123' };
  time.advance(60_000);
  assert.equal(await check.isOutdated(), true, 'a page that fell behind reloads, whatever the site says next');
  assert.equal(asked, 2);
});

test('concurrent loads share one question', async () => {
  let asked = 0;
  let answer;
  const check = createBuildCheck({ build: 'abc123', onOutdated() {},
    currentBuild: () => { asked += 1; return new Promise((resolve) => { answer = resolve; }); } });
  const first = check.isOutdated();
  const second = check.ensureCurrent();
  await Promise.resolve();
  answer({ build: 'def456' });
  assert.equal(await first, true);
  await assert.rejects(second, OutdatedBuildError);
  assert.equal(asked, 1);
});

test('a site that cannot be asked keeps the loaded build running, and is asked again later', async () => {
  const time = clock();
  const answers = [() => { throw new TypeError('Failed to fetch'); }, () => null, () => ({ build: 'def456' })];
  const check = createBuildCheck({ build: 'abc123', now: time.now, onOutdated() {},
    currentBuild: async () => answers.shift()() });
  assert.equal(await check.isOutdated(), false, 'offline');
  time.advance(60_000);
  assert.equal(await check.isOutdated(), false, 'no build.json');
  time.advance(60_000);
  assert.equal(await check.isOutdated(), true);
});

// A reload revalidates the page, but a new tab, or a relaunch of the
// installed app, which has no reload control, can open the cached old page.
// The page renews what build.json lists, and Reload waits for that.
test('a newer deploy renews the page build.json lists, and Reload waits for it', async (t) => {
  const fetched = [];
  let arrive;
  const arriving = new Promise((resolve) => { arrive = resolve; });
  t.mock.method(globalThis, 'fetch', async (url, init) => {
    fetched.push([String(url), init?.cache]);
    if (String(url).endsWith('build.json')) {
      return new Response(JSON.stringify({ build: 'def456', refresh: ['', 'index.html', '../outside.js', 7] }));
    }
    if (String(url).endsWith('/')) throw new TypeError('Failed to fetch');
    await arriving;
    return new Response('');
  });
  const reloads = [];
  const check = createBuildCheck({ build: 'abc123', reloadPage: () => reloads.push('reload') });
  assert.equal(await check.isOutdated(), true);
  const renewed = fetched.filter(([, cache]) => cache === 'reload').map(([url]) => url);
  // Only the site's own paths: nothing outside it, nothing that is not a path.
  assert.deepEqual(renewed, [new URL('../', import.meta.url).href, new URL('../index.html', import.meta.url).href]);
  const reloading = check.reload();
  await new Promise((resolve) => setTimeout(resolve, 10));
  assert.deepEqual(reloads, [], 'not while the page is still arriving, although the other renewal failed');
  arrive();
  await reloading;
  assert.deepEqual(reloads, ['reload']);
});

// Only reloading helps a page a deploy left behind: Retry and Use Brutal load
// code from the newer site and arrive back at the same message.
test('a page that fell behind the site offers Reload in place of Retry', async () => {
  const source = await readFile(new URL('../src/app.js', import.meta.url), 'utf8');
  const start = source.indexOf('function renderAiRecovery(');
  // As index.html has them.
  const control = (hidden = false) => ({ hidden, disabled: false });
  const elements = { aiRecovery: { hidden: true, contains: () => false }, retryAiButton: control(),
    reloadPageButton: control(true), switchBrutalButton: control(), undoAiButton: control() };
  const state = { config: { opponent: 'perfect' }, status: 'playing', currentPlayer: 2, aiThinking: false, aiError: null };
  const context = vm.createContext({ elements, state, YELLOW: 2, RELOAD_MESSAGE, document: {},
    isAiGame: () => true, findUndoIndex: () => 0 });
  vm.runInContext(source.slice(start, source.indexOf('\n}\n', start) + 2), context);
  const shown = () => Object.entries(elements).filter(([name, element]) => name !== 'aiRecovery' && !element.hidden)
    .map(([name]) => name);
  state.aiError = 'The selected AI worker failed. Retry the move.';
  context.renderAiRecovery();
  assert.deepEqual(shown(), ['retryAiButton', 'switchBrutalButton', 'undoAiButton']);
  state.aiError = RELOAD_MESSAGE;
  context.renderAiRecovery();
  assert.deepEqual(shown(), ['reloadPageButton', 'undoAiButton']);
  // Reload goes through the check, which waits for the renewals first.
  const reloads = [];
  context.siteBuild = { reload: async () => { reloads.push('reload'); } };
  const reload = source.indexOf('function reloadPage(');
  vm.runInContext(source.slice(reload, source.indexOf('\n}\n', reload) + 2), context);
  context.reloadPage();
  assert.deepEqual(reloads, ['reload']);
  assert.equal(elements.reloadPageButton.disabled, true, 'pressed once');
});

// The analysis panel still sent such a page to Retry, which it no longer shows.
test('the analysis panel sends a page that fell behind the site to Reload', async () => {
  const source = await readFile(new URL('../src/app.js', import.meta.url), 'utf8');
  const start = source.indexOf('function renderEvaluation(');
  const text = () => ({ textContent: '' });
  const elements = { evaluationPanel: { hidden: true }, evaluationLabel: text(), evaluationDescription: text() };
  const state = { config: { opponent: 'perfect' }, status: 'playing', aiThinking: false, aiError: null };
  const context = vm.createContext({ elements, state, RELOAD_MESSAGE, isAiGame: () => true,
    renderAiRecovery() {}, setAnalysisMode() {}, renderSearchInfo() {} });
  vm.runInContext(source.slice(start, source.indexOf('\n}\n', start) + 2), context);
  state.aiError = 'The selected AI worker failed. Retry the move.';
  context.renderEvaluation();
  assert.equal(elements.evaluationDescription.textContent, 'Retry or change opponent from the status line.');
  state.aiError = RELOAD_MESSAGE;
  context.renderEvaluation();
  assert.equal(elements.evaluationLabel.textContent, 'Analysis unavailable');
  assert.equal(elements.evaluationDescription.textContent, 'Reload the page from the status line.');
});

// The neural opponent asks before its first download, and its worker starts
// once the player agrees. A deploy can land while the question is open; the
// worker then loaded the newer site's modules into this page.
test('the neural worker starts only after a check that follows its download question', async () => {
  const app = await readFile(new URL('../src/app.js', import.meta.url), 'utf8');
  const neural = await readFile(new URL('../src/neural-app.js', import.meta.url), 'utf8');
  const start = app.indexOf('async function runNeuralMove(');
  const move = app.slice(start, app.indexOf('\n}\n', start) + 2);
  assert.ok(move.includes("import('./neural-app.js')"));
  for (const deployed of ['abc123', 'def456']) {
    const time = clock();
    let build = 'abc123';
    const events = [];
    const neuralContext = vm.createContext({ DOWNLOAD_BYTES: { model: 1, runtime: 1 },
      immediateWinningActions: () => [], neuralLoadState: () => 'idle', waitFor: (promise) => promise,
      async requestDownload() {
        events.push('question');
        // Answered minutes later, after whatever the site did meanwhile.
        time.advance(300_000);
        build = deployed;
        return true;
      },
      showDownloadProgress: () => { events.push('progress'); return { close() {} }; },
      loadNeuralNetwork: async () => { events.push('worker'); throw new Error('no network in this test'); } });
    vm.runInContext(neural.slice(neural.indexOf('export async function')).replace('export ', ''), neuralContext);
    const request = { id: 1, roundVersion: 0, controller: new AbortController(),
      position: { board: [[0]], currentPlayer: 2, connect: 4, chaosMode: false } };
    const state = { aiRequest: request, aiRequestId: 1, version: 0, aiError: null };
    const context = vm.createContext({ state,
      siteBuild: createBuildCheck({ build: 'abc123', now: time.now, onOutdated() {}, currentBuild: async () => ({ build }) }),
      importNeuralApp: async () => ({ runNeuralRequest: neuralContext.runNeuralRequest }),
      stopAiWithError(message) { state.aiError = message; },
      finishAiRequest() {}, renderAiState() {}, renderStatus() {}, renderSearchInfo() {} });
    vm.runInContext(move.replace("import('./neural-app.js')", 'importNeuralApp()'), context);
    await context.runNeuralMove(request);
    if (deployed === 'abc123') {
      assert.deepEqual(events, ['question', 'progress', 'worker']);
      assert.match(state.aiError, /^The neural opponent failed: no network in this test/);
    } else {
      assert.deepEqual(events, ['question'], 'no worker from the newer site');
      assert.equal(state.aiError, RELOAD_MESSAGE, 'the page asks for a reload, which Reload answers');
    }
  }
});

// A page restored from the cache without asking the site can be an older
// index.html than its app.js, which Pages serves whatever build the URL
// names. Such a page lacks an element app.js looks up and stopped before it
// drew the board; it now reloads, once.
test('app.js reloads a page that lacks its elements, once', async () => {
  const source = await readFile(new URL('../src/app.js', import.meta.url), 'utf8');
  const markup = await readFile(new URL('../index.html', import.meta.url), 'utf8');
  const section = source.slice(source.indexOf('const elements = {'),
    source.indexOf('const settings = createSettingsController(elements);'));
  const older = markup.replace(/\n\s*<button id="reloadPageButton"[^\n]*/, '');
  assert.notEqual(older, markup);
  const run = (page, stored = new Map(), storage = {
    getItem: (key) => (stored.has(key) ? stored.get(key) : null),
    setItem: (key, value) => stored.set(key, value),
    removeItem: (key) => stored.delete(key),
  }) => {
    let reloads = 0;
    const document = { querySelector: (selector) => (page.includes(`id="${selector.slice(1)}"`) ? {} : null) };
    const context = { document, sessionStorage: storage, location: { reload: () => { reloads += 1; } } };
    context.globalThis = context;
    let error = null;
    try {
      vm.runInNewContext(section, context);
    } catch (thrown) {
      error = thrown;
    }
    return { reloads, error, stored };
  };

  const current = run(markup, new Map([['connect4-chaos.page-reload', '1']]));
  assert.deepEqual([current.reloads, current.error, [...current.stored]], [0, null, []],
    'the page this code ships with runs, and clears the flag for a later deploy');

  const stale = run(older);
  assert.equal(stale.reloads, 1);
  assert.match(String(stale.error?.message), /older than its code/);
  assert.deepEqual([...stale.stored], [['connect4-chaos.page-reload', '1']]);

  const again = run(older, stale.stored);
  assert.deepEqual([again.reloads, again.error], [0, null], 'the reloaded page does not reload again');

  const blocked = run(older, new Map(), { getItem() { throw new Error('denied'); } });
  assert.deepEqual([blocked.reloads, blocked.error], [0, null], 'without session storage nothing guards a loop');
});

// A worker outlives the check that let it start. The opening book, the 6x7
// strategy and the Brutal Chaos policy modules loaded on first use, from
// whatever the site served by then: a Perfect round resumed past the
// strategy's handoff imported it a round later, after a deploy.
test('a worker loads every module it runs as it starts', async () => {
  for (const entry of ['ai-worker.js', 'neural-worker.js']) {
    const graph = new Set();
    const visit = async (file) => {
      if (graph.has(file)) return;
      graph.add(file);
      const text = await readFile(new URL(`../src/${file}`, import.meta.url), 'utf8');
      assert.doesNotMatch(text, /\bimport\(\s*['"`]\./, `${file}, which ${entry} runs, imports a module on first use`);
      for (const [, imported] of text.matchAll(/\bfrom\s*'\.\/([\w.-]+\.js)'/g)) await visit(imported);
    };
    await visit(entry);
    assert.ok(graph.size > 5, `${entry} imports ${[...graph]}`);
  }
});

// The page loads the certificate's layers one by one as Brutal needs them: a
// layer missing from the site stops the round with an error, and one that no
// page asks for only makes every deploy larger.
test('the site holds exactly the Chaos layers that Brutal plays', async (t) => {
  const script = await readFile(new URL('../scripts/build-site.sh', import.meta.url), 'utf8');
  const start = script.indexOf('SITE="$site" node --input-type=module');
  const step = script.slice(start, script.indexOf(' -eq 8\n', start) + ' -eq 8\n'.length);
  const site = await mkdtemp(join(tmpdir(), 'connect4-layers-'));
  t.after(() => rm(site, { recursive: true, force: true }));
  const folder = (role) => join(site, 'data/perfect-chaos-prefix', role);
  const build = (cwd) => spawnSync('bash', ['-euo', 'pipefail', '-c', step], { cwd,
    env: { ...process.env, site: site.replaceAll('\\', '/') }, encoding: 'utf8' });
  assert.notEqual(build(site).status, 0, 'without the list there is no site');
  const run = build(fileURLToPath(new URL('..', import.meta.url)));
  assert.equal(run.status, 0, run.stderr);
  for (const role of ['red', 'yellow']) {
    const shipped = {};
    for (const file of await readdir(folder(role))) shipped[file] = (await readFile(join(folder(role), file))).length;
    assert.deepEqual(shipped, Object.fromEntries(Object.entries(PERFECT_CHAOS_RELEASED_POLICIES[role])
      .map(([file, { bytes }]) => [file, bytes])), role);
  }
});

// Runs the step of scripts/build-site.sh that stamps the build, on a copy of
// the site's page and code. Without the build in its URLs, a page loaded
// after a deploy ran any older module its HTTP cache still held for up to
// ten minutes - the stamped site-build.js new, a lazily loaded module old.
async function stampSite(t, extraModules = {}) {
  const script = await readFile(new URL('../scripts/build-site.sh', import.meta.url), 'utf8');
  const start = script.lastIndexOf("node -e '") + "node -e '".length;
  const step = script.slice(start, script.indexOf("\n'", start));
  const site = await mkdtemp(join(tmpdir(), 'connect4-site-'));
  t.after(() => rm(site, { recursive: true, force: true }));
  for (const entry of ['index.html', 'styles.css', 'src']) {
    await cp(fileURLToPath(new URL(`../${entry}`, import.meta.url)), join(site, entry), { recursive: true });
  }
  for (const [file, text] of Object.entries(extraModules)) await writeFile(join(site, 'src', file), text);
  const run = spawnSync(process.execPath, ['-e', step], { env: { ...process.env, SITE: site, COMMIT: 'feedc0de' }, encoding: 'utf8' });
  return { site, run };
}

test('the deployed site names its build in every module URL', async (t) => {
  const { site, run } = await stampSite(t);
  assert.equal(run.status, 0, run.stderr);
  const deployed = JSON.parse(await readFile(join(site, 'build.json'), 'utf8'));
  assert.match(deployed.build, /^[0-9a-f]{12}$/);
  const version = `?v=${deployed.build}`;
  assert.deepEqual(deployed.refresh, ['', 'index.html'], 'the page itself, which a relaunch can take from the cache');
  const page = await readFile(join(site, 'index.html'), 'utf8');
  assert.ok(page.includes(`src="./src/app.js${version}"`) && page.includes(`href="./styles.css${version}"`));
  const modules = (await readdir(join(site, 'src'))).filter((file) => file.endsWith('.js'));
  let references = 0;
  for (const file of modules) {
    const text = await readFile(join(site, 'src', file), 'utf8');
    for (const [literal, name] of text.matchAll(/['"`]\.\/([\w.-]+\.js)[^'"`]*['"`]/g)) {
      assert.ok(modules.includes(name), `${file} names ${literal}`);
      assert.ok(literal.endsWith(`${version}${literal[0]}`), `${file} loads ${literal}`);
      references += 1;
    }
  }
  assert.ok(references > 50, `${references} module references`);
  const app = await readFile(join(site, 'src/app.js'), 'utf8');
  assert.ok(app.includes(`new URL('./ai-worker.js${version}', import.meta.url)`), 'the AI worker');
  assert.ok(app.includes(`import('./neural-app.js${version}')`), 'a lazily loaded module');
  assert.ok((await readFile(join(site, 'src/neural-client.js'), 'utf8'))
    .includes(`new URL('./neural-worker.js${version}', import.meta.url)`), 'the neural worker');
  // Its registration is compared by URL, and a new URL every deploy would
  // register it again; it is not a module of the page.
  assert.ok((await readFile(join(site, 'src/cross-origin-isolation.js'), 'utf8'))
    .includes("new URL('../cross-origin-isolation-worker.js', import.meta.url)"), 'the isolation worker');
  assert.ok((await readFile(join(site, 'src/site-build.js'), 'utf8')).includes(`const BUILD = '${deployed.build}';`));
});

test('the build refuses a module it cannot give the build\'s URL', async (t) => {
  const { run } = await stampSite(t, { 'extra.js': "export const load = () => import('../src/engine.js');\n" });
  assert.notEqual(run.status, 0);
  assert.match(run.stderr, /src\/extra\.js loads a module by a URL without the build/);
});

// The build deletes the directory it is given before it copies the site in,
// and a guard that refused only some shapes of path let .git, src or a
// Windows drive path through. It runs here on a copy of the script, which
// works in its own directory, so a guard that let a name through could delete
// only this test's directories.
test('the build deletes no output directory but one whose name starts with _site', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'connect4-site-output-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  await mkdir(join(root, 'scripts'));
  await cp(fileURLToPath(new URL('../scripts/build-site.sh', import.meta.url)), join(root, 'scripts/build-site.sh'));
  const build = (output) => spawnSync('bash', ['scripts/build-site.sh', output], { cwd: root, encoding: 'utf8' });
  const outside = join(root, 'outside');
  // A drive path is absolute only on Windows; elsewhere it names a directory
  // inside the copy, which an unguarded build would delete just the same.
  const drive = process.platform === 'win32'
    ? [outside.replaceAll('\\', '/'), outside] : ['C:/outside', join(root, 'C:', 'outside')];
  for (const [output, target] of [['.git', join(root, '.git')], ['./.git', join(root, '.git')],
    ['src', join(root, 'src')], ['_site/../src', join(root, 'src')], [outside, outside], drive]) {
    await mkdir(target, { recursive: true });
    await writeFile(join(target, 'kept'), '');
    const run = build(output);
    assert.notEqual(run.status, 0, output);
    assert.match(run.stderr, /^Refusing to build into /, output);
    assert.ok(existsSync(join(target, 'kept')), `building into ${output} deleted ${target}`);
  }
  // The names it accepts get past the guard; with no site to copy here, the
  // build then stops at the first file it copies.
  for (const output of ['_site', '_site-smoke']) {
    const run = build(output);
    assert.notEqual(run.status, 0, output);
    assert.doesNotMatch(run.stderr, /Refusing/, output);
    assert.match(run.stderr, /index\.html/, output);
  }
});
