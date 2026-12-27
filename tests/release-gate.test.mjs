import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import test from 'node:test';

import { job, needs, runKeys, scripts, workflow } from './workflows.mjs';

// How CI gates Pages.
const ci = workflow('ci.yml');
const browser = workflow('browser-regressions.yml');
// Only a push to main, or CI started by hand on main, assembles the site and deploys it.
const ON_MAIN = "github.ref == 'refs/heads/main' && (github.event_name == 'push' || github.event_name == 'workflow_dispatch')";

// The README promises that Pages deploys only after every CI job passes on
// the same commit, and pages.needs is all that holds it to that: main has no
// branch protection. A job dropped from the list, or a new one never added,
// could fail and the site would still deploy.
test('Pages needs every other CI job', () => {
  // Any line this far in starts a job. One with a comment after the name, say,
  // is then a name that Pages does not need, and no job that nobody sees.
  const jobs = [...ci.slice(ci.indexOf('\njobs:\n')).matchAll(/^  ([^ #].*?):?$/gm)].map(([, name]) => name);
  assert.deepEqual(needs(ci, 'pages')?.sort(), jobs.filter((name) => name !== 'pages').sort());
  // The smoke loads the assembled artifact, so a file the site needs but the
  // artifact omits, or a module URL left unstamped, fails in a browser here.
  assert.match(job(ci, 'test'), /bash scripts\/build-site\.sh _site\n +BROWSER_SMOKE_ROOT=_site npm run test:browser\n/);
});

// The site is assembled while the checks still run and deployed after them, so
// these two jobs decide what reaches players. They are pinned line by line,
// but for comments and the releases of the actions, and so are the settings
// above the jobs, which hold for these two as well. With a ref or a repository
// the checkout would take another commit than the one the checks ran on. A
// step more could change the site after its assembly. Without the condition a
// pull request would upload for Pages, and with always() a failed check would
// not stop the deploy. Unless the numbers are compared, any other job could put
// its own artifact in the place of the site. A failed check can be run again
// for 30 days, and the deploy then takes the artifact of the first attempt: it
// has to last as long.
test('the site job assembles this commit\'s site on main alone, and the pages job deploys nothing else', () => {
  const plain = (text) => text.replace(/^ *#.*\n/gm, '').replace(/^\n/gm, '')
    .replace(/^( +uses: actions\/[\w-]+)@[0-9a-f]{40} # v[\d.]+$/gm, '$1');
  assert.equal(plain(ci.slice(0, ci.indexOf('\njobs:\n'))), `name: CI
on:
  push:
    branches: [main]
  pull_request:
  workflow_dispatch:
permissions:
  contents: read
concurrency:
  group: ci-\${{ github.ref }}
  cancel-in-progress: true
`);
  assert.equal(plain(job(ci, 'site')), `  site:
    if: ${ON_MAIN}
    runs-on: ubuntu-latest
    timeout-minutes: 10
    outputs:
      artifact: \${{ steps.upload.outputs.artifact_id }}
    steps:
      - name: Check out repository
        uses: actions/checkout
        with:
          persist-credentials: false
      - name: Set up Node.js
        uses: actions/setup-node
        with:
          node-version: 24
      - name: Assemble static site
        run: bash scripts/build-site.sh _site
      - name: Upload Pages artifact
        id: upload
        uses: actions/upload-pages-artifact
        with:
          path: _site
          retention-days: 30
`);
  // The test above holds what it needs.
  assert.equal(plain(job(ci, 'pages')).replace(/^    needs: .*\n/m, ''), `  pages:
    if: ${ON_MAIN}
    runs-on: ubuntu-latest
    timeout-minutes: 5
    permissions:
      pages: write
      id-token: write
    environment:
      name: github-pages
      url: \${{ steps.deployment.outputs.page_url }}
    steps:
      - name: Check that the artifact is the site job's
        run: |
          found="$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/artifacts?name=github-pages" --jq '.artifacts[].id')"
          echo "The site job uploaded $UPLOADED. The run holds $found."
          test "$found" = "$UPLOADED"
        env:
          GH_TOKEN: \${{ github.token }}
          UPLOADED: \${{ needs.site.outputs.artifact }}
      - name: Deploy
        id: deployment
        uses: actions/deploy-pages
`);
});

// The ways of passing a failed check that the tests below know, as they are
// found in the text of a job or of a workflow. continue-on-error or `||` on a
// flaky browser leg or smoke would let a commit whose checks fail deploy.
// always() or !cancelled() would run a later step, or the deploy itself, after
// a check failed.
function masks(text) {
  const found = [];
  for (const [mask, pattern] of [
    ['continue-on-error', /continue-on-error:/], ['||', /\|\|/], ['always()', /always\(/],
    ['!cancelled()', /!cancelled\(/],
    // scripts/browser_evidence.py then lists a suite's unexpected page and
    // console errors and passes it. The name alone is refused, wherever it
    // is set: an env block, the script itself, a line written to GITHUB_ENV.
    ['C4_BROWSER_ERRORS', /C4_BROWSER_ERRORS/],
    // errexit or pipefail switched off, wherever it stands among the options
    // of a `set` or a `shopt`. The script then runs on past a failed command
    // and exits as its last one does, or a pipeline exits as its last
    // command does.
    ['set +e', /\bset\b[^\n;&|]*\s\+(?:[a-zA-Z]*e[a-zA-Z]*\b|[a-zA-Z]*o +errexit\b)/],
    ['set +o pipefail', /\bset\b[^\n;&|]*\s\+[a-zA-Z]*o +pipefail\b/],
    ['shopt -u', /\bshopt\b[^\n;&|]*\s-[a-zA-Z]*u[a-zA-Z]*\b[^\n;&|]*\b(?:errexit|pipefail)\b/],
  ]) {
    if (pattern.test(text)) found.push(mask);
  }
  // The runner starts a step that names `shell: bash` with -e and pipefail.
  // Any other named shell could run on past a failed command.
  for (const [, shell] of text.matchAll(/^[ -]*shell:(.*)$/gm)) {
    if (shell.trim() !== 'bash') found.push(`shell: ${shell.trim()}`);
  }
  // A step that names no shell gets `bash -e` on a Linux or macOS runner. On
  // a Windows runner it gets a shell that exits as its last command does, and
  // what it gets on any other is not known here.
  for (const [, value] of text.matchAll(/^[ -]*runs-on:(.*)$/gm)) {
    const runner = value.replace(/\s+#.*$/, '').trim();
    if (!/^(?:ubuntu|macos)-[\w.]+$/.test(runner)) found.push(`runs-on: ${runner}`);
  }
  // A step written in a way scripts() passes over, in flow style say, would
  // keep its script from the two rules below.
  const read = scripts(text);
  if (read.length !== runKeys(text)) found.push('a run: key this test cannot read');
  for (const { script, shell } of read) {
    // A comment may hold a `|` or a `!`.
    const commands = script.replace(/^#.*$/gm, '');
    // `bash -e` has no pipefail: `check | tee log` exits as tee does.
    if (shell !== 'bash' && /(?<!\|)\|(?!\|)/.test(commands)) found.push('a pipe without pipefail');
    // A command behind `!` never ends its script, however it exits.
    if (/^["']?! /m.test(commands)) found.push('! check');
  }
  return found;
}

// What Pages waits for in a CI workflow, each text by its name: the settings
// above the jobs, each job the pages job needs and, read whole, each workflow
// one of those calls. A workflow with triggers of its own, as codeql.yml is,
// is no job of CI's: Pages does not wait for it, and it is not read here.
function gates(source = ci, load = workflow) {
  // The settings above the jobs apply to each of them: an env block there
  // reaches every script, though not a workflow that a job calls.
  const found = [['ci.yml, above its jobs', source.slice(0, source.indexOf('\njobs:\n'))]];
  const visit = (name, text) => {
    found.push([name, text]);
    // Every job-level uses: line. A called workflow this test cannot follow,
    // a quoted path or another repository's, would fall out of every check
    // below, so it fails here instead.
    for (const [, value] of text.matchAll(/^    uses:(.*)$/gm)) {
      const target = value.trim();
      const file = target.match(/^\.\/\.github\/workflows\/([\w.-]+\.yml)(?:\s+#.*)?$/)?.[1];
      assert.ok(file, `${name} calls ${JSON.stringify(target)}, which this test cannot follow`);
      visit(file, load(file));
    }
  };
  for (const name of needs(source, 'pages')) visit(name, job(source, name));
  return found;
}

// Each text Pages waits for that holds a mask, with the masks it holds. The
// `||` in the site job's condition is none; conditions() holds it to that job.
function masked(source, load) {
  return gates(source, load).map(([name, text]) => [name, masks(text.replace(ON_MAIN, ''))])
    .filter(([, found]) => found.length > 0);
}

// Every `if:` condition in the texts Pages waits for.
function conditions(source, load) {
  return gates(source, load)
    .flatMap(([, text]) => [...text.matchAll(/^[ -]*if:(.*)$/gm)].map(([, condition]) => condition.trim()));
}

// A job Pages needs gates nothing once it cannot fail, so none of them, and
// no workflow one of them calls, may hold a mask that masks() knows. Any
// condition could skip a check: one is on the evidence upload after a failure,
// the other on the site job, which checks nothing and without which nothing
// deploys.
//
// This is a tripwire for those masks, not proof that a failed check fails
// its job. It reads the workflows' text and runs nothing, so it cannot see a
// check that hides its own failure: one behind `!` anywhere but at the start
// of a line, one inside an `if`, one before `&&` on a line that is not its
// script's last, one sent to the background with `&`, one inside `$(...)` as
// another command's argument, or an action, a program or an npm script that
// exits 0 whatever happened in it. Nor can it see a check that was taken
// out, or a setting kept outside these files. The tests below, and those of
// the scripts the jobs run, pin the checks that must be there.
test('no job Pages needs passes a failed check in a way this test knows', () => {
  assert.deepEqual(masked(), [], 'a job Pages needs, or a workflow one of them calls, lets a failed check pass');
  assert.deepEqual(conditions(), ['failure()', ON_MAIN], 'a condition could skip a check, or run a step after one failed');
});

// The test above reads the real workflows, where it finds nothing, as it
// also would if it read too little of them. In this CI Pages needs a job of
// steps and a job that calls a workflow, which calls another: a mask or a
// condition is found in each of them, and above the jobs.
test('the gate reads the settings above the jobs, each job Pages needs and each workflow one calls', () => {
  const reads = (where) => {
    const env = (place) => (place === where ? '    env:\n      C4_BROWSER_ERRORS: report\n' : '');
    const check = (place) => `    runs-on: ubuntu-latest\n${env(place)}    steps:\n      - run: npm test\n`
      + `        if: github.ref == '${place}'\n`;
    const files = {
      'called.yml': `on:\n  workflow_call:\njobs:\n  inner:\n${env('called.yml')}`
        + `    uses: ./.github/workflows/nested.yml # as CI calls it\n  beside:\n${check('called.yml')}`,
      'nested.yml': `on:\n  workflow_call:\njobs:\n  deepest:\n${check('nested.yml')}`,
    };
    const source = `name: CI\n${where === 'above' ? 'env:\n  C4_BROWSER_ERRORS: report\n' : ''}\njobs:\n`
      + `  check:\n${check('check')}  calls:\n    uses: ./.github/workflows/called.yml\n`
      + '  pages:\n    needs: [check, calls]\n    runs-on: ubuntu-latest\n';
    return [masked(source, (name) => files[name]), conditions(source, (name) => files[name])];
  };
  const [none, found] = reads('nowhere');
  assert.deepEqual(none, [], 'this CI holds no mask yet');
  assert.deepEqual(found, ["github.ref == 'check'", "github.ref == 'called.yml'", "github.ref == 'nested.yml'"],
    'one condition in each job of steps that Pages waits for');
  for (const [where, name] of [['above', 'ci.yml, above its jobs'], ['check', 'check'], ['called.yml', 'called.yml'],
    ['nested.yml', 'nested.yml']]) {
    assert.deepEqual(reads(where)[0], [[name, ['C4_BROWSER_ERRORS']]], where);
  }
});

// The tests above pass when masks() finds nothing, as they also would if
// masks() could find nothing. Each mask here is in a step such as a later
// edit could add to a job Pages needs. All but the last four used to pass,
// when the test looked for those four alone.
test('each known way of passing a failed check is found in a step that uses it', () => {
  // Steps of these keys, the first key of each after its list item's dash.
  const steps = (...list) => ['    steps:', ...list.flatMap(([first, ...keys]) => [`      - ${first}`,
    ...keys.map((key) => `        ${key}`)])].join('\n');
  const step = (...keys) => steps(keys);
  const piped = ['a pipe without pipefail'];
  for (const [text, found] of [
    [step('name: UI regressions', 'run: python scripts/browser_evidence.py scripts/ui-browser-regressions.py', 'env:',
      '  C4_BROWSER_ERRORS: report'), ['C4_BROWSER_ERRORS']],
    ['env:\n  C4_BROWSER_ERRORS: report\n', ['C4_BROWSER_ERRORS']],
    [step('run: echo "C4_BROWSER_ERRORS=report" >> "$GITHUB_ENV"'), ['C4_BROWSER_ERRORS']],
    // A pipe, however its step is written: after the dash or below it, in a
    // block, under a bare key, on a line the command goes on to, between
    // quotes, after a dash and three spaces.
    [step('run: npm run ci | tee ci.log'), piped],
    [step('name: Check and test', 'run: npm run ci | tee ci.log'), piped],
    [step('run: |', '  npm run ci 2>&1 | tee ci.log', '  echo done'), piped],
    [step('run: | # the checks', '  npm run ci 2>&1 | tee ci.log'), piped],
    [step('run:', '  npm run ci | tee ci.log'), piped],
    [step('name: Check and test', 'run: npm run ci 2>&1', '  | tee ci.log'), piped],
    [step('name: Check and test', 'run: "npm run ci 2>&1', '  | tee ci.log"'), piped],
    [step('name: Check and test', '"run": npm run ci | tee ci.log'), piped],
    ['    steps:\n      -   name: Check and test\n          run: npm run ci | tee ci.log', piped],
    ['    steps:\n      -   run: npm run ci | tee ci.log\n          name: Check and test', piped],
    // A step is no safer for the bash that the step above it, or below it, names.
    [steps(['run: npm run check', 'shell: bash'], ['run: npm run ci | tee ci.log']), piped],
    [steps(['run: npm run ci | tee ci.log'], ['shell: bash', 'run: npm run check']), piped],
    // A step this test cannot read is a mask for as long as it cannot.
    ['    steps:\n      - { name: Check, run: "npm run ci | tee ci.log" }', ['a run: key this test cannot read']],
    [step('run: |', '  set +e', '  npm run ci', '  echo done'), ['set +e']],
    [step('run: |', '  set -x +e', '  npm run ci', '  echo done'), ['set +e']],
    [step('run: |', '  set +o errexit', '  npm run ci', '  echo done'), ['set +e']],
    [step('run: |', '  set -x +o errexit', '  npm run ci', '  echo done'), ['set +e']],
    [step('run: |', '  set +o pipefail', '  npm run ci | tee ci.log', 'shell: bash'), ['set +o pipefail']],
    [step('shell: bash', 'run: |', '  set -u +o pipefail', '  npm run ci | tee ci.log'), ['set +o pipefail']],
    [step('run: |', '  shopt -u -o errexit', '  npm run ci', '  echo done'), ['shopt -u']],
    [step('shell: bash', 'run: |', '  shopt -uo pipefail', '  npm run ci | tee ci.log'), ['shopt -u']],
    [step('run: |', '  ! npm run ci', '  echo done'), ['! check']],
    [step('run: npm run ci', 'shell: bash {0}'), ['shell: bash {0}']],
    ['defaults:\n  run:\n    shell: sh\n', ['shell: sh']],
    [`    runs-on: windows-latest\n${step('run: npm run ci')}`, ['runs-on: windows-latest']],
    [`    runs-on: \${{ matrix.os }}\n${step('run: npm run ci')}`, ['runs-on: ${{ matrix.os }}']],
    [step('run: npm run ci', 'continue-on-error: true'), ['continue-on-error']],
    [step('run: npm run ci || true'), ['||']],
    [step('run: node scripts/require-no-skips.mjs node-test.tap', 'if: always()'), ['always()']],
    [step('run: node scripts/require-no-skips.mjs node-test.tap', 'if: ${{ !cancelled() }}'), ['!cancelled()']],
  ]) {
    assert.deepEqual(masks(text), found, text);
  }
  // None of these is one: a block scalar's `|`, with a comment after it or
  // without, a comment that holds a `|`, a `!` or a `run:`, a `|` under
  // another key of the step, a set that switches nothing off, and a pipeline
  // in a step that names bash, before its script or after it, on the runners
  // the jobs use.
  for (const text of [
    step('run: |', '  # tee | nothing', '  # ! nothing', '  npm run ci', '  set -x', '  set -e +x'),
    step('run: |', '  # to run: npm test', '  npm run ci'),
    step('run: npm run ci', 'env:', "  SKIPPED: 'slow|flaky'"),
    step('run: |', '  shopt -s nullglob', '  shopt -u nullglob', '  npm run ci'),
    step('run: | # the checks', '  npm run ci'),
    step('shell: bash', 'run: |', '  set -euo pipefail', '  git ls-files | sort | sha256sum'),
    step('name: Count the files', 'run: git ls-files | wc -l', 'shell: bash'),
    `    runs-on: ubuntu-24.04\n${step('run: npm run ci')}`,
    `    runs-on: macos-latest # for clang\n${step('run: npm run ci')}`,
  ]) {
    assert.deepEqual(masks(text), [], text);
  }
});

// Pages waits for CI's jobs alone, so nothing but CI's own pages job may be
// able to deploy: until 2026-09-08 a workflow with a trigger of its own did. A
// workflow that CI calls can also be run by hand, where a deploy job in it
// would wait for nothing, and a second deploying job in CI would not wait
// for the jobs beside it. Nor may any job but the site job upload an artifact
// named github-pages, or overwrite one: the pages job would refuse to deploy
// it, and no release would get out. One workflow stands apart from CI: CodeQL
// scans on its own triggers (#141). A new workflow fails here until CI calls
// it or it is put with that one.
test('nothing but the pages job of CI can deploy the site, and nothing but its site job upload it', () => {
  const deploys = /pages: write|id-token: write|write-all|deploy-pages|upload-pages-artifact|github-pages|overwrite:/;
  const others = readdirSync(new URL('../.github/workflows/', import.meta.url)).filter((name) => name !== 'ci.yml').sort();
  const called = gates().map(([name]) => name);
  assert.deepEqual(others.filter((name) => !called.includes(name)), ['codeql.yml'],
    'a workflow that CI does not call, and that this test does not know');
  for (const name of others) {
    assert.doesNotMatch(workflow(name), deploys, `${name} could deploy the site, or upload another`);
  }
  const jobs = [...ci.slice(ci.indexOf('\njobs:\n')).matchAll(/^  ([\w-]+):$/gm)].map(([, name]) => name);
  for (const [name, text] of [['above its jobs', ci.slice(0, ci.indexOf('\njobs:\n'))],
    ...jobs.filter((name) => !['site', 'pages'].includes(name)).map((name) => [`the ${name} job`, job(ci, name)])]) {
    assert.doesNotMatch(text, deploys, `ci.yml, ${name}, could deploy the site without waiting for the other jobs, or upload another`);
  }
});

test('Pages requires a full replay of the classic catalog on the same commit, every time', () => {
  assert.ok(needs(ci, 'pages')?.includes('classic-policies'), 'separate workflows do not gate deployment');
  assert.doesNotMatch(job(ci, 'pages'), /always\(|!cancelled\(|continue-on-error:/);
  const gate = job(ci, 'classic-policies');
  assert.match(gate, /uses: \.\/\.github\/workflows\/verify-perfect-classic-policies\.yml/);
  assert.doesNotMatch(gate, /^    (if|continue-on-error):/m);

  // On this commit and no other, with nothing that could pass for a replay:
  // no path filter, no condition, and no cache to remember an earlier run by.
  const classic = workflow('verify-perfect-classic-policies.yml');
  const triggers = classic.slice(classic.indexOf('\non:\n'), classic.indexOf('\npermissions:'));
  assert.equal(triggers.trim(), 'on:\n  workflow_call:\n  workflow_dispatch:');
  const verify = job(classic, 'verify');
  assert.match(verify, /ref: \$\{\{ github\.sha \}\}/);
  assert.doesNotMatch(verify, /^[ -]*(if|continue-on-error):/m);
  assert.doesNotMatch(verify, /actions\/cache/);
  // The runner replays the whole catalog against the published root values. An
  // option more could cap its nodes, which makes a sample of the proof, or
  // name other root values, and a line before it could end the script.
  const steps = scripts(verify);
  assert.deepEqual(steps.map(({ shell }) => shell), ['bash']);
  assert.deepEqual(steps[0].script.split('\n').filter((line) => !line.startsWith('#')), ['set -euo pipefail',
    'node scripts/verify-perfect-classic-parallel.mjs \\', '--reference data/perfect-classic/manifest.json \\', '--workers 4']);
});

test('Pages requires the same-commit Chaos prefix certificate replay', () => {
  assert.ok(needs(ci, 'pages')?.includes('chaos-prefix'), 'the prefix replay must gate deployment');
  const gate = job(ci, 'chaos-prefix');
  assert.match(gate, /uses: \.\/\.github\/workflows\/verify-perfect-chaos-prefix\.yml/);
  assert.doesNotMatch(gate, /^    (if|continue-on-error):/m);

  // Called unconditionally from CI rather than on a path filter, so no change
  // the replay depends on can slip past it.
  const prefix = workflow('verify-perfect-chaos-prefix.yml');
  const triggers = prefix.slice(prefix.indexOf('\non:\n'), prefix.indexOf('\npermissions:'));
  assert.match(triggers, /  workflow_call:/);
  assert.match(triggers, /  workflow_dispatch:/);
  assert.doesNotMatch(triggers, /  (push|pull_request):|paths:/);
  const verify = job(prefix, 'verify');
  assert.match(verify, /ref: \$\{\{ github\.sha \}\}/);
  // No page plays the certificate. Another test checks its digests, but nothing
  // except this replay proves it.
  assert.deepEqual(scripts(verify), [{ shell: 'bash',
    script: 'set -euo pipefail\nnpm run chaos:prefix:verify\nnpm run chaos:prefix:verify-reference' }]);
  const { scripts: named } = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
  assert.equal(named['chaos:prefix:verify-reference'], 'node scripts/perfect-chaos-prefix.mjs verify-reference');
  assert.doesNotMatch(verify, /^[ -]*(if|continue-on-error):/m);
  assert.doesNotMatch(verify, /\|\| true/);
});

test('Pages requires the proofs of the 6x7 strategy and of the 5x7 Chaos win', () => {
  assert.ok(needs(ci, 'pages')?.includes('strategy-proof'));
  const gate = job(ci, 'strategy-proof');
  const commands = scripts(gate).map(({ script }) => script);
  assert.deepEqual(commands, ['npm run strategy:prove', 'npm run chaos:win:verify']);
  assert.equal(runKeys(gate), commands.length);
  assert.doesNotMatch(gate, /^[ -]*(if|continue-on-error):/m);
  // Each without an argument that would have it check less, or another file.
  const { scripts: named } = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
  assert.equal(named['strategy:prove'], 'node scripts/perfect-strategy.mjs prove --input assets/perfect-strategy.bin');
  assert.equal(named['chaos:win:verify'], 'node scripts/perfect-chaos-win.mjs');
});

test('Pages requires the neural strength benchmark, run on the real network', () => {
  assert.ok(needs(ci, 'pages')?.includes('neural-strength'), 'a network or search that plays worse must not deploy');
  const gate = job(ci, 'neural-strength');
  // A benchmark that skipped would pass having measured nothing.
  assert.match(gate, /tests\/strength\/neural-strength\.mjs && node scripts\/require-no-skips\.mjs node-test\.tap/);
  assert.match(gate, /NEURAL_MODEL_DOWNLOAD: '1'/);
  assert.doesNotMatch(gate, /^[ -]*(if|continue-on-error):/m);
  assert.doesNotMatch(gate, /\|\| true/);
});

test('Pages requires the search to be what its source compiles to', () => {
  assert.ok(needs(ci, 'pages')?.includes('search'), 'a module that differs from its source must not deploy');
  const gate = job(ci, 'search');
  for (const command of ['blood check', 'blood lint', 'blood test', 'node scripts/build-search.mjs --check']) {
    assert.ok(gate.includes(command), command);
  }
  // The compiler is one release, and no other file than the one it was checked with.
  assert.match(gate, /releases\/download\/v0\.0\.21\//);
  assert.match(gate, /d04da5052614a835d88a8b8f8e6a49d1a0351bdb8d20b0428f71d397247ab53c .*\| sha256sum --check$/m);
  assert.doesNotMatch(gate, /^[ -]*(if|continue-on-error):/m);
  assert.doesNotMatch(gate, /\|\| true/);
});

test('Pages requires the same-commit Darwin native builds, unconditionally', () => {
  assert.ok(needs(ci, 'pages')?.includes('native-portability'));
  assert.doesNotMatch(job(ci, 'pages'), /always\(|!cancelled\(|continue-on-error:/);
  const call = job(ci, 'native-portability');
  assert.match(call, /uses: \.\/\.github\/workflows\/native-portability\.yml/);
  assert.doesNotMatch(call, /^    (if|continue-on-error):/m);
  const portability = workflow('native-portability.yml');
  assert.match(portability, /  workflow_call:/);
  const darwin = job(portability, 'darwin');
  assert.match(darwin, /runs-on: macos-/);
  // The gate exists to build with clang; CXX is what selects it.
  assert.match(darwin, /^ +CXX: clang\+\+$/m);
  assert.doesNotMatch(darwin, /^[ -]*(if|continue-on-error):/m);
  assert.doesNotMatch(darwin, /\|\| true/);
  // A runner without a compiler turns these tests into skips; the TAP report
  // and require-no-skips turn any skip back into a failure.
  for (const command of ['tests/native-toolchain.test.mjs', 'tests/perfect-chaos-layered.test.js',
    'tests/perfect-chaos-paired.test.js', '--test-reporter-destination=node-test.tap',
    'node scripts/require-no-skips.mjs node-test.tap', 'npm run classic:verify', 'npm run classic:policy:verify',
    'npm run chaos:prefix:verify']) {
    assert.ok(darwin.includes(command), `Darwin gate must exercise ${command}`);
  }
});

test('training CI runs the arena wrapper and CLI regression tests', () => {
  assert.match(job(ci, 'training-regressions'), /python -m neural\.test_modal_arena/);
  const pages = needs(ci, 'pages');
  assert.ok(pages?.includes('test') && pages.includes('training-regressions'));
});

test('every browser scenario suite uses the shared pre-teardown evidence runner', () => {
  // Every scripts/*-regressions.py, so a new suite cannot run outside it.
  const suites = readdirSync(new URL('../scripts/', import.meta.url))
    .filter((name) => name.endsWith('-regressions.py')).map((name) => name.slice(0, -'.py'.length));
  assert.ok(suites.includes('model-cache-browser-regressions') && suites.length >= 8, suites.join(', '));
  for (const suite of suites) {
    assert.ok(browser.includes(`python scripts/browser_evidence.py scripts/${suite}.py --browser`), suite);
  }
  assert.match(browser, /python scripts\/test-browser-evidence\.py --browser/);
  assert.match(browser, /path: browser-results\//);
  assert.doesNotMatch(browser, /if-no-files-found: ignore/);
});
