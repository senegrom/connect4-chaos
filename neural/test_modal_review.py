"""Post-merge driver/CLI regressions; no Modal account, GPU or network needed.

Load both complete production modules. Only the Modal boundary, clock and
lineage reader are mocked. The timeout hierarchy mirrors the public SDK:
modal.exception.TimeoutError is distinct from Python's polling TimeoutError.
"""
from contextlib import redirect_stderr, redirect_stdout
import inspect
import io
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from .test_support import (FULL, OUTCOMES, ROLES, ROOT, SMALL, scripted_driver, sdk_exceptions,
                           volume_entries)
from .training_config import ARENA_GAMES, ARENA_SEED, ARENA_SHAPES, ARENA_SIMS, FUNCTION_TIMEOUT_HOURS

# What the SDK raises when this client cannot reach Modal's API: no word
# about the call, which keeps running.
CLIENT_ERRORS = ('ServiceError', 'InternalError', 'ResourceExhaustedError', 'ConnectionError')


class DriverPollingTests(unittest.TestCase):
    def run_driver(self, role, error_name, *, stopping, message='connection lost: deadline timed out; service unavailable'):
        exceptions = sdk_exceptions()
        error_type = getattr(exceptions, error_name, None)
        if error_type is None:
            error_type = {'pending': TimeoutError, 'connection': ConnectionError}[error_name]
        terminal = error_name not in ('pending', 'connection') + CLIENT_ERRORS
        failed = []
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stop = root / 'modal-loop.stop'

            def outcome(call):
                # A scripted call is pending on its first poll, so the error
                # comes on the second. Terminal results stay failed forever;
                # transient failures and empty polls must be collected from
                # this SAME call.
                if call.index == 0:
                    if terminal or call.polls == 2:
                        failed.append(call.object_id)
                        if stopping:
                            stop.touch()
                        return error_type(message)
                    if not stopping:
                        stop.touch()
                elif terminal and not stopping:
                    stop.touch()  # a replacement was safely submitted
                return OUTCOMES[role](call)

            # An arena every generation, or none, where another role is polled.
            state = scripted_driver(root, argv=SMALL[:10] + ['1' if role == 'arena' else '0', '1'],
                                    script={role: outcome}, exceptions=exceptions, max_ticks=20)
            self.assertIsNone(state.error)
            self.assertTrue(stop.exists())
        self.assertTrue(state.logs[-1].startswith('loop end:'))
        self.assertEqual(len(failed), 1, 'polled the same completed failure again')
        first = state.calls[role][0]
        if terminal:
            self.assertEqual(first.polls, 2)
            self.assertEqual(len(state.calls[role]), 1 if stopping else 2)
            self.assertTrue(any(f'{role} ' in line and 'failed:' in line for line in state.logs))
            if role == 'learner':
                self.assertTrue(all(call.args[1] == 'initial.pt' for call in state.calls['learner']))
                self.assertTrue(all(call.args[0] == 1 for call in state.calls['learner']))
                if stopping:
                    self.assertIn('next gen 1, model initial.pt', state.logs[-1])
        else:
            self.assertEqual(len(state.calls[role]), 1, 'duplicated a pending or uncertain job')
            self.assertEqual(first.polls, 3)
            if error_name != 'pending':
                self.assertTrue(any('still tracked' in line for line in state.logs))

    def test_terminal_timeouts_drain_all_roles(self):
        for role in ROLES:
            for name in ('FunctionTimeoutError', 'OutputExpiredError'):
                with self.subTest(role=role, error=name):
                    self.run_driver(role, name, stopping=True)

    def test_other_completed_failures_ignore_misleading_transport_words(self):
        for role in ROLES:
            for name in ('RemoteError', 'ExecutionError', 'InternalFailure', 'DeserializationError'):
                with self.subTest(role=role, error=name):
                    self.run_driver(role, name, stopping=True)

    def test_terminal_failure_below_the_cap_releases_slot_for_replacement(self):
        # One failure is replaced; C4_MAX_FAILURES in a row stop submission
        # instead (FailureCapTests), where this used to replace forever.
        for role in ROLES:
            for name in ('FunctionTimeoutError', 'InternalFailure'):
                with self.subTest(role=role, error=name):
                    self.run_driver(role, name, stopping=False)

    def test_pending_and_transient_calls_are_not_replaced(self):
        for role in ROLES:
            for name in ('pending', 'connection') + CLIENT_ERRORS:
                for stopping in (False, True):
                    with self.subTest(role=role, error=name, stopping=stopping):
                        self.run_driver(role, name, stopping=stopping)

    def test_api_errors_without_transport_words_keep_the_call(self):
        # Modal raises ServiceError('') for an UNAVAILABLE or CANCELLED
        # gRPC status after its own retries, and InternalError('Internal
        # server error') for INTERNAL. Read as completed failures, three in
        # one poll stopped the loop and released calls that kept running.
        for role in ROLES:
            for name in CLIENT_ERRORS:
                for message in ('', 'Internal server error', 'rate limit exceeded'):
                    with self.subTest(role=role, error=name, message=message):
                        self.run_driver(role, name, stopping=False, message=message)

    def test_exception_subclasses_are_classified_by_type_not_exact_name(self):
        exceptions = sdk_exceptions()
        class CustomTimeout(exceptions.FunctionTimeoutError):
            pass
        modal = ModuleType('modal')
        modal.exception = exceptions
        modal.Function = SimpleNamespace(from_name=lambda *args: object())
        modal.Volume = SimpleNamespace(from_name=lambda *args: object())
        with tempfile.TemporaryDirectory() as temporary, \
                patch.dict(sys.modules, {'modal': modal, 'modal.exception': exceptions}), \
                patch.dict(os.environ, {'C4_NEURAL_ROOT': temporary}), \
                patch.object(sys, 'argv', ['modal_loop.py', 'initial.pt', '1']):
            loaded = runpy.run_path(str(ROOT / 'neural/modal_loop.py'), run_name='classification_test')
            loaded['connect']()         # the driver imports Modal when it starts
            for message in ('', 'timed out', 'deadline', 'connectionerror', 'unavailable'):
                with self.subTest(message=message):
                    self.assertFalse(loaded['is_transient'](CustomTimeout(message)))


class FailureCapTests(unittest.TestCase):
    def test_consecutive_failures_in_one_role_stop_submission_and_drain(self):
        for role in ROLES:
            with self.subTest(role=role), tempfile.TemporaryDirectory() as temp:
                state = scripted_driver(Path(temp), script={role: lambda call: dict(exit=1, err='boom')})
                self.assertIsNone(state.error)
                self.assertEqual(len(state.calls[role]), 3, 'one call per allowed failure, then no more')
                self.assertTrue(any(f'{role} failed 3 times in a row' in line for line in state.logs))
                self.assertTrue(state.logs[-1].startswith('loop end:'))
                self.assertEqual(state.journal['calls'], [])

    def test_the_cap_is_configurable_and_a_success_resets_the_count(self):
        codes = [1, 1, 0, 1, 1, 0]
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), script={'actor': lambda call: dict(
                exit=codes[call.index], shard='s.pt.gz', seconds=1, out='1 games, 1 positions')},
                stop_when=lambda state: len(state.calls['actor']) >= len(codes))
        self.assertIsNone(state.error)
        self.assertEqual(len(state.calls['actor']), len(codes))
        self.assertFalse(any('times in a row' in line for line in state.logs))
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), env={'C4_MAX_FAILURES': '1'},
                                    script={'actor': lambda call: dict(exit=1, err='boom')})
        self.assertEqual(len(state.calls['actor']), 1)
        self.assertTrue(any('actor failed 1 times in a row' in line for line in state.logs))

    def test_spawn_failures_count_unless_transient(self):
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), spawn_errors={
                'actor': lambda attempt: RuntimeError("App 'connect4-chaos' not found")})
        self.assertEqual((state.attempts['actor'], len(state.calls['actor'])), (3, 0))
        self.assertTrue(any('actor failed 3 times in a row' in line for line in state.logs))
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), spawn_errors={
                'actor': lambda attempt: ConnectionError('connection lost') if attempt <= 5 else None},
                stop_when=lambda state: len(state.calls['actor']) >= 1)
        self.assertEqual((state.attempts['actor'], len(state.calls['actor'])), (6, 1))
        self.assertFalse(any('times in a row' in line for line in state.logs))

    def test_failed_learner_checkpoint_is_removed_unless_only_evaluation_failed(self):
        results = [dict(exit=1, model='big1-half.pt', seconds=1, lines=[], err='optimizer save failed'),
                   dict(exit=1, model='big1-good.pt', adopted=True, seconds=1, lines=[], err='evaluation failed')]
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), script={'learner': lambda call: results[call.index]
                                                        if call.index < 2 else dict(exit=0, model='big2-ok.pt',
                                                                                    seconds=1, lines=[])},
                                    stop_when=lambda state: len(state.calls['learner']) >= 3)
        self.assertIsNone(state.error)
        # The half-saved run is deleted and the same generation retried; the
        # run that failed only its evaluation is the next generation's parent.
        self.assertEqual(state.removed, ['models/big1-half.pt', 'models/big1-half.pt.opt'])
        self.assertEqual([call.args[:2] for call in state.calls['learner']],
                         [(1, 'initial.pt'), (1, 'initial.pt'), (2, 'big1-good.pt')])
        self.assertTrue(any('adopted models/big1-good.pt' in line for line in state.logs))
        self.assertTrue(any('removed the retained models/big1-half.pt' in line for line in state.logs))


class DriverStartTests(unittest.TestCase):
    def test_missing_initial_checkpoint_fails_before_any_spawn(self):
        def not_found(path, exceptions):
            raise exceptions.NotFoundError(path)
        def absent(path, exceptions):
            raise FileNotFoundError(path)
        for listing in (lambda path, exceptions: [], not_found, absent):
            with self.subTest(listing=listing), tempfile.TemporaryDirectory() as temp:
                state = scripted_driver(Path(temp), listing=listing)
                self.assertIsInstance(state.error, FileNotFoundError)
                self.assertIn('models/initial.pt is not on the Volume', str(state.error))
                self.assertEqual(state.spawned, 0)
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), stop_when=lambda state: True)
        self.assertEqual([call.args[0] for call in state.volume.listdir.call_args_list],
                         ['models/initial.pt', 'datasets-v3', 'replay-gpu'])
        self.assertIsNone(state.error)

    def test_bad_arguments_fail_before_the_preflight_or_any_spawn(self):
        # Deep plies at or below the others' 64 simulations (14) invert the
        # playout cap: the "deep" ones would be the shallow ones.
        bad = {1: ('initial', 'models/initial.pt'), 2: ('-1',), 10: ('0',), 14: ('64', '32'), 16: ('-0.5', 'inf'),
               17: ('2', 'yes'), 18: ('1.5', '-0.1', 'nan'), 19: ('softmax',), 20: ('-1', 'nan'),
               21: ('', '../elsewhere')}
        for index, values in bad.items():
            for value in values:
                argv = list(FULL)
                argv[index - 1] = value
                with self.subTest(argument=index, value=value), tempfile.TemporaryDirectory() as temp:
                    state = scripted_driver(Path(temp), argv=argv)
                    self.assertIsInstance(state.error, ValueError)
                    state.volume.listdir.assert_not_called()
                    self.assertEqual(state.spawned, 0)
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), argv=FULL, env={'C4_MAX_FAILURES': '0'})
            self.assertIsInstance(state.error, ValueError)

    def test_why_the_driver_stopped_reaches_its_log(self):
        # Raised alone, each reason reached only stderr, which the launcher
        # sends to a file the next launch overwrites, after printing the
        # driver's pid; modal-loop.log still ended with the last "loop end".
        later = {'version': 2, 'run': dict(gen=4, model='big3-b.pt', positions=0, prefilling=False), 'calls': [
            dict(id='fc-learner-later', role='learner', gen=4, init='big3-b.pt', spawned=1, restored=False)]}
        writes = []

        def write_journal(*args):
            # The fourth write meets a bug.
            writes.append(args)
            if len(writes) == 4:
                raise TypeError('a bug')

        cases = {'a bad argument': (dict(argv=['initial', '1']), ValueError),
                 'no initial model': (dict(listing=lambda path, exceptions: []), FileNotFoundError),
                 'no exact corpus': (dict(listing=lambda path, exceptions: [] if path == 'datasets-v3'
                                          else volume_entries(path)), FileNotFoundError),
                 'a later learner in the journal': (dict(journal=later), ValueError),
                 'an error in the loop': (dict(argv=['initial.pt', '1', '2'],
                                               overrides={'write_journal': write_journal}), TypeError),
                 'a killed driver': (dict(crash_after=1), KeyboardInterrupt)}
        for case, (options, error) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as temp:
                state = scripted_driver(Path(temp), **options)
                self.assertIsInstance(state.error, error)
                reason = type(state.error).__name__ + (f': {state.error}' if str(state.error) else '')
                self.assertEqual(state.logs[-1], f'driver stopped: {reason}')

    def test_a_start_that_cannot_read_its_settings_or_import_modal_says_so_in_its_log(self):
        # main() logs what it raises, but the arguments and the environment
        # were parsed, and Modal imported, as the module loaded: each of
        # these ended the driver before main() was called, and the log still
        # ended with the last run's "loop end". Start-Process quotes nothing,
        # so -Shapes '6x7c4chaos, 6x7c4classic' reached the driver in two
        # halves: 24 arguments where the launcher passes 23, and on a shorter
        # command line the second half in the place of an integer.
        halves = FULL[:12] + ['6x7c4chaos,', '6x7c4classic'] + FULL[13:]
        cases = {'the 23 arguments of the launcher, one of them in two': (
                     dict(argv=halves + ['0', '0']), ValueError, '24 arguments, and the driver takes 23 at most'),
                 'a value in two on a shorter command line': (
                     dict(argv=halves), ValueError,
                     "argument 14 (target_sims) must be an integer, not '6x7c4classic'"),
                 'a learning rate that is no number': (
                     dict(argv=['initial.pt', '1', '1', '1', '10', '64', 'fast']), ValueError,
                     "argument 7 (lr) must be a number, not 'fast'"),
                 'no arguments': (dict(argv=[]), ValueError, 'argument 1 (init model) is missing'),
                 'no first generation': (dict(argv=['initial.pt']), ValueError, 'argument 2 (first gen) is missing'),
                 'no modal package': (dict(installed=False), ImportError, 'modal')}
        for name, value in (('C4_MAX_FAILURES', 'three'), ('C4_REPLAY_GZIP_LEVEL', 'fast')):
            cases[f'{name} that is no integer'] = (dict(env={name: value}), ValueError,
                                                   f'{name} must be an integer, not {value!r}')
        for case, (options, error, text) in cases.items():
            with self.subTest(case), tempfile.TemporaryDirectory() as temp:
                state = scripted_driver(Path(temp), **options)
                self.assertIsInstance(state.error, error)
                self.assertIn(text, str(state.error))
                self.assertEqual(state.logs, [f'driver stopped: {type(state.error).__name__}: {state.error}'])
                state.volume.listdir.assert_not_called()
                self.assertEqual((state.spawned, state.journal), (0, None))

    def test_a_killed_driver_leaves_a_journal_of_the_calls_in_flight(self):
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), argv=['initial.pt', '1', '2'], crash_after=1,
                                    script={'actor': lambda call: TimeoutError()})
        self.assertIsInstance(state.error, KeyboardInterrupt)
        journaled = {(entry['role'], entry['id']) for entry in state.journal['calls']}
        self.assertEqual(journaled, {('learner', 'fc-learner-0'), ('actor', 'fc-actor-0'), ('actor', 'fc-actor-1')})
        learner = next(entry for entry in state.journal['calls'] if entry['role'] == 'learner')
        self.assertEqual((learner['gen'], learner['init']), (1, 'initial.pt'))
        self.assertTrue(any('driver exiting with 3 calls in flight' in line for line in state.logs))

    def test_failures_of_reattached_calls_do_not_count(self):
        journal = {'version': 2, 'run': dict(gen=1, model='initial.pt', positions=None, prefilling=False), 'calls': [
            dict(id=f'fc-actor-old{n}', role='actor', seed=n, model='big0-a.pt', spawned=1, restored=False) for n in range(3)]}
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), argv=['initial.pt', '1', '3'], journal=journal,
                                    script={'actor': lambda call: dict(exit=1, err='boom') if call.index < 0
                                            else dict(exit=0, shard='s.pt.gz', seconds=1, out='1 games, 1 positions')},
                                    stop_when=lambda state: len(state.calls['actor']) >= 3)
        self.assertIsNone(state.error)
        self.assertFalse(any('times in a row' in line for line in state.logs))
        self.assertEqual(len(state.calls['actor']), 3)

    def test_unreadable_journal_refuses_to_start(self):
        run = dict(gen=1, model='initial.pt', positions=None, prefilling=False)
        call = dict(id='fc-learner-0', role='learner', gen=1, init='initial.pt', spawned=1)
        good = dict(version=2, run=run, calls=[call])
        bad = [[], dict(good, version=1), dict(version=2, calls=[]), dict(version=2, run=run),
               # As the driver before 2026-12-22 left it.
               dict(version=1, calls=[], pacing=dict(gen=2, model='a.pt', positions=4))]
        bad += [dict(good, run=dict(run, **change)) for change in
                (dict(positions=-1), dict(positions=1.5), dict(positions=True), dict(prefilling=None))]
        bad += [dict(good, run={key: value for key, value in run.items() if key != gone}) for gone in run]
        bad += [dict(good, calls=[dict(call, **change)]) for change in
                (dict(role='tester'), dict(spawned=None), dict(gen='1'))]
        bad += [dict(good, calls=[{key: value for key, value in call.items() if key != gone}])
                for gone in ('id', 'role', 'spawned', 'gen')]
        for text in ('not json', *map(json.dumps, bad)):
            with self.subTest(journal=text), tempfile.TemporaryDirectory() as temp:
                state = scripted_driver(Path(temp), journal=text)
                self.assertIsInstance(state.error, ValueError)
                self.assertIn('call journal', str(state.error))
                self.assertEqual(state.spawned, 0)
                self.assertEqual(state.journal_text, text, 'an unreadable journal is left for a person')


class DriverRecoveryTests(unittest.TestCase):
    CEILINGS = {'actor': 100, 'learner': 100, 'arena': 100}
    RESULT = dict(exit=0, seconds=1, lines=[])

    def test_calls_within_their_ceiling_are_not_cancelled(self):
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), overrides={'CEILING_SECONDS': self.CEILINGS}, clock=True,
                                    stop_when=lambda state: len(state.calls['learner']) >= 4)
        self.assertIsNone(state.error)
        self.assertEqual(state.cancelled, [])
        self.assertFalse(any('no result' in line or 'times in a row' in line for line in state.logs))

    def test_a_corpus_without_training_shards_fails_before_any_spawn(self):
        def corpus(names):
            def listing(path, exceptions):
                if path != 'datasets-v3':
                    return volume_entries(path)
                if names is None:
                    raise exceptions.NotFoundError(path)
                return [SimpleNamespace(path=f'{path}/{name}') for name in names]
            return listing
        # Missing, empty, held-out shards only, and files that are not shards.
        for names in (None, (), ('classic-4x4-c4-0000.pt',), ('notes.txt', 'classic-4x4-c4.pt')):
            with self.subTest(names=names), tempfile.TemporaryDirectory() as temp:
                state = scripted_driver(Path(temp), listing=corpus(names))
                self.assertIsInstance(state.error, FileNotFoundError)
                self.assertIn('datasets-v3/ on the Volume holds no exact training shards', str(state.error))
                self.assertEqual(state.spawned, 0)

    def test_an_empty_replay_holds_the_first_learner_until_a_window_is_written(self):
        # A learner that finds no replay trains on the exact rows alone. Two
        # actors, a 250-position window and no pacing after the first
        # generation; every actor reports 100 positions.
        argv = ['initial.pt', '1', '2', '1', '10', '64', '4e-4', '250', '0', '64', '0', '1']
        empty = lambda path, exceptions: [] if path == 'replay-gpu' else volume_entries(path)
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), argv=argv, listing=empty,
                                    stop_when=lambda state: len(state.calls['learner']) >= 1)
        self.assertIsNone(state.error)
        self.assertIn('new run: 0 of 250 fresh positions for a whole replay window', state.logs)
        first = next(i for i, line in enumerate(state.logs) if line.startswith('learner spawned'))
        self.assertGreaterEqual(sum(line.startswith('actor ') and ' done ' in line for line in state.logs[:first]), 3)
        # Exact-only training (replay fraction 0) needs no window.
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), argv=argv + ['all', '0', '0.25', '0', '1', '0'], listing=empty,
                                    stop_when=lambda state: len(state.calls['learner']) >= 1)
        self.assertIsNone(state.error)
        self.assertFalse(any('is empty' in line for line in state.logs))
        first = next(i for i, line in enumerate(state.logs) if line.startswith('learner spawned'))
        self.assertFalse(any(line.startswith('actor ') and ' done ' in line for line in state.logs[:first]))

    def test_actors_whose_cancel_fails_at_the_last_generation_stay_tracked(self):
        # UNTIL_GEN 1: once generation 1 is published the actors are
        # cancelled. One whose cancel raised used to be dropped from the
        # journal while its H100 kept running.
        with tempfile.TemporaryDirectory() as temp:
            # The actor is still running when generation 1 is published.
            slow = lambda call: TimeoutError() if call.polls < 4 else dict(
                exit=0, shard=f'{call.object_id}.pt.gz', seconds=1, out='self-play: 1 games, 100 positions',
                shard_bytes=1)
            state = scripted_driver(Path(temp), argv=FULL + ['1'], script={'actor': slow},
                                    cancel_errors={'actor': RuntimeError('cancel refused')})
        self.assertIsNone(state.error)
        self.assertTrue(any('cancel failed (RuntimeError: cancel refused); still tracked' in line
                            for line in state.logs))
        tracked = next(i for i, line in enumerate(state.logs) if 'still tracked' in line)
        self.assertTrue(any(line.startswith('actor ') and ' done ' in line for line in state.logs[tracked:]))
        self.assertEqual(state.journal['calls'], [])
        self.assertTrue(state.logs[-1].startswith('loop end:'))

    def test_replay_staging_losses_reach_the_log(self):
        # Corrupt archives were skipped every generation, older shards filled
        # the window, and the log said only how many positions staged.
        staged = dict(self.RESULT, skipped_shards=2, excluded_shards=1,
                      replay_errors=['gpu-sp-9-9.pt.gz: EOFError: Compressed file ended'])
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), script={'learner': lambda call: dict(
                staged, model=f'big{call.args[0]}-ok.pt')}, stop_when=lambda state: len(state.calls['learner']) >= 1)
        self.assertIsNone(state.error)
        self.assertTrue(any('replay staging skipped 2 unreadable and excluded 1 ineligible shards: '
                            'gpu-sp-9-9.pt.gz: EOFError: Compressed file ended' in line for line in state.logs))

    def test_a_failed_learner_is_retried_without_waiting_for_fresh_positions(self):
        # Its spawn used up the pacing it waited for; the retry used to wait
        # for another MIN_NEW positions while the log said "retry in 120 s".
        argv = ['initial.pt', '1', '1', '1', '10', '64', '4e-4', '4000000', '250', '64', '0', '1']
        def learner(call):
            if call.index == 1:
                return dict(self.RESULT, exit=1, err='boom')
            return dict(self.RESULT, model=f'big{call.args[0]}-ok.pt')
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), argv=argv, script={'learner': learner},
                                    stop_when=lambda state: len(state.calls['learner']) >= 3)
        self.assertIsNone(state.error)
        self.assertEqual([call.args[0] for call in state.calls['learner']], [1, 2, 2])
        failure = next(i for i, line in enumerate(state.logs) if line.startswith('learner gen 2 exit=1'))
        retry = next(i for i, line in enumerate(state.logs) if line.startswith('learner spawned fc-learner-2'))
        self.assertFalse(any(line.startswith('actor ') and ' done ' in line for line in state.logs[failure:retry]))
        self.assertFalse(any('learner pacing' in line for line in state.logs[failure:retry]))

    def test_the_first_generation_follows_the_initial_models_lineage(self):
        # A wrong one publishes lineage whose generations do not increase,
        # and read_history then refuses the whole chain.
        lineage = {'models/initial.pt.lineage.json': dict(version=1, model='initial.pt', parent='seed.pt',
                                                           generation=4)}
        for gen in ('1', '4', '6'):
            with self.subTest(gen=gen), tempfile.TemporaryDirectory() as temp:
                state = scripted_driver(Path(temp), argv=['initial.pt', gen, *SMALL[2:]], lineage=lineage)
                self.assertIsInstance(state.error, ValueError)
                self.assertIn('generation 4 by its lineage, so the first generation is 5', str(state.error))
                self.assertEqual(state.spawned, 0)
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), argv=['initial.pt', '5', *SMALL[2:]], lineage=lineage,
                                    stop_when=lambda state: True)
        self.assertIsNone(state.error)
        # A record that cannot be read leaves the generation unchecked.
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), argv=['initial.pt', '9', *SMALL[2:]],
                                    lineage={'models/initial.pt.lineage.json': ConnectionError('unavailable')},
                                    stop_when=lambda state: True)
        self.assertIsNone(state.error)
        self.assertTrue(any('could not read the lineage of initial.pt' in line for line in state.logs))


class CliDirectoryTests(unittest.TestCase):
    def setUp(self):
        class Image:
            def __getattr__(self, name):
                return lambda *args, **kwargs: self
        self.functions, self.options = {}, {}
        owner = self
        class App:
            def function(self, **options):
                def decorate(fn):
                    owner.functions[fn.__name__] = fn
                    owner.options[fn.__name__] = options
                    fn.remote = Mock(return_value=dict(exit=0, out='', stdout='', lines=[], err=''))
                    fn.spawn = Mock(return_value=SimpleNamespace(object_id='fc-submitted'))
                    return fn
                return decorate
            def local_entrypoint(self):
                return lambda fn: fn
        modal = ModuleType('modal')
        modal.App = lambda name: App()
        # A Volume on which every path lists as itself: each checkpoint a
        # test names is there unless the test says otherwise.
        self.volume = SimpleNamespace(listdir=Mock(side_effect=lambda path: [SimpleNamespace(path=path)]),
                                      reload=Mock(), commit=Mock())
        self.exceptions = modal.exception = sdk_exceptions()
        modal.Volume = SimpleNamespace(from_name=lambda *args, **kwargs: self.volume)
        modal.Image = SimpleNamespace(debian_slim=lambda **kwargs: Image())
        with patch.dict(sys.modules, {'modal': modal}):
            loaded = runpy.run_path(str(ROOT / 'neural/modal_app.py'), run_name='cli_test')
        self.main = loaded['main']

    def invoke(self, task, **options):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.main(task, **options)

    def output_directory(self, task, *, spawn=False):
        name = 'selfplay_gpu' if task == 'selfplay-gpu' else task
        call = getattr(self.functions[name], 'spawn' if spawn else 'remote').call_args
        return call.args[4 if task == 'selfplay-gpu' else 6]

    def bound(self, name, call):
        """A recorded call's arguments by the parameter of function `name`
        that each one reaches, with the defaults the call leaves to it."""
        arguments = inspect.signature(self.functions[name]).bind(*call.args, **call.kwargs)
        arguments.apply_defaults()
        return dict(arguments.arguments)

    def test_manual_selfplay_default_matches_remote_and_consumers(self):
        self.invoke('selfplay-gpu', model='big1.pt')
        self.assertEqual(self.output_directory('selfplay-gpu'), 'replay-gpu')
        default = inspect.signature(self.functions['selfplay_gpu']).parameters['out_subdir'].default
        self.assertEqual(self.output_directory('selfplay-gpu'), default)
        self.invoke('learn', model='big1.pt')
        self.assertEqual(self.functions['learn'].remote.call_args.kwargs['replay_subdir'], default)

    def test_exact_data_commands_retain_existing_defaults_in_both_modes(self):
        for task in ('dataset', 'prepare'):
            for spawn in (False, True):
                with self.subTest(task=task, spawn=spawn):
                    self.invoke(task, spawn=spawn)
                    self.assertEqual(self.output_directory(task, spawn=spawn), 'datasets')

    def test_explicit_output_directories_are_never_rewritten(self):
        for task in ('selfplay-gpu', 'dataset', 'prepare'):
            for directory in ('datasets', 'replay-gpu', 'experiment/replay', ''):
                for spawn in ((False,) if task == 'selfplay-gpu' else (False, True)):
                    with self.subTest(task=task, directory=directory, spawn=spawn):
                        self.invoke(task, model='big1.pt', out_subdir=directory, spawn=spawn)
                        self.assertEqual(self.output_directory(task, spawn=spawn), directory)

    def test_explicit_consumer_replay_directory_is_preserved(self):
        self.invoke('learn', model='big1.pt', replay_subdir='experiment/replay')
        self.assertEqual(self.functions['learn'].remote.call_args.kwargs['replay_subdir'], 'experiment/replay')

    def test_the_polled_functions_return_their_exceptions_as_failed_results(self):
        # Raised, a remote exception reached every poll of the driver as
        # itself: a TimeoutError read as "still running" and a connection
        # error as an outage, so a failed call held its slot for ever.
        cases = {'selfplay_gpu': lambda run: run('big1.pt', 0, 'all', 1),
                 'learn': lambda run: run(1, 'big0.pt', replay_window=-1),
                 'arena': lambda run: run('a.pt,b.pt', 'c.pt')}
        for name, invoke in cases.items():
            with self.subTest(function=name):
                result = invoke(self.functions[name])
                self.assertEqual(result['exit'], -1)
                self.assertIn('ValueError', result['err'])
                self.assertEqual((result['out'], result['lines']), ('', []))

    def test_the_driver_waits_two_timeouts_of_each_polled_function(self):
        # The driver restated these timeouts, and nothing compared the two: a
        # longer learner timeout in modal_app.py alone would have the driver
        # cancel learners still within it, and train the generation again.
        roles = {'selfplay_gpu': 'actor', 'learn': 'learner', 'arena': 'arena'}
        self.assertEqual({name: self.options[name]['timeout'] for name in roles},
                         {name: FUNCTION_TIMEOUT_HOURS[role] * 3600 for name, role in roles.items()})
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), stop_when=lambda state: True)
        self.assertIsNone(state.error)
        self.assertEqual(state.module['CEILING_SECONDS'],
                         {role: 2 * self.options[name]['timeout'] + 2 * 3600 for name, role in roles.items()})

    def test_bad_random_openings_are_refused_before_a_gpu_starts(self):
        # A limit of 0 used to open a share of the games with one random move
        # all the same; a share or limit out of range ran unchecked.
        for options in ({'random_plies': -1}, {'random_plies': 1.5}, {'random_share': 1.5},
                        {'random_share': float('nan')}):
            with self.subTest(**options), self.assertRaisesRegex(ValueError, 'random_'):
                self.invoke('selfplay-gpu', model='big1.pt', **options)
            result = self.functions['selfplay_gpu']('big1.pt', 1, 'all', 1, **options)
            self.assertEqual(result['exit'], -1)
            self.assertIn('ValueError: random_', result['err'])
        self.functions['selfplay_gpu'].remote.assert_not_called()
        self.invoke('selfplay-gpu', model='big1.pt', random_share=0.0, random_plies=0)
        self.assertEqual(self.functions['selfplay_gpu'].remote.call_args.args[12:14], (0.0, 0))

    def test_arena_needs_two_checkpoints_before_a_container_starts(self):
        # Model B is --subdir, whose default names a table directory.
        for options in ({}, {'model': 'a.pt'}, {'subdir': 'b.pt'}, {'model': 'a.pt', 'subdir': 'chaos-4x4-c4'}):
            with self.subTest(options=options), self.assertRaisesRegex(SystemExit, '--subdir <b>.pt'):
                self.invoke('arena', **options)
        self.functions['arena'].remote.assert_not_called()
        self.invoke('arena', model='a.pt', subdir='b.pt')
        self.assertEqual(self.functions['arena'].remote.call_args.args[:2], ('a.pt', 'b.pt'))

    def test_arena_refuses_an_odd_number_of_games_before_a_container_starts(self):
        # Every opening is played twice, with the colours swapped; the arena
        # refused an odd count only once both networks were on its GPU.
        for games in (5, 1, 0, -2):
            with self.subTest(games=games), \
                    self.assertRaisesRegex(SystemExit, 'arena --games must be a positive even number'):
                self.invoke('arena', model='a.pt', subdir='b.pt', games=games)
        self.functions['arena'].remote.assert_not_called()
        self.invoke('arena', model='a.pt', subdir='b.pt', games=2)
        self.assertEqual(self.bound('arena', self.functions['arena'].remote.call_args)['games'], 2)

    def test_tasks_that_load_a_checkpoint_need_one_before_a_container_starts(self):
        # Each failed only in its GPU container, the learner after staging
        # its replay window and loading the whole corpus.
        for task, name, parameter in (('selfplay-gpu', 'selfplay_gpu', 'model_name'), ('learn', 'learn', 'init_model'),
                                      ('measure', 'measure', 'model_name')):
            for options in ({}, {'model': 'big1'}, {'model': 'chaos-4x4-c4'}):
                with self.subTest(task=task, options=options), \
                        self.assertRaisesRegex(SystemExit, f'{task} needs a checkpoint under models/'):
                    self.invoke(task, **options)
            self.functions[name].remote.assert_not_called()
            self.invoke(task, model='big1.pt')
            self.assertEqual(self.bound(name, self.functions[name].remote.call_args)[parameter], 'big1.pt')

    def test_a_checkpoint_path_or_a_name_not_on_the_volume_is_refused_before_a_container_starts(self):
        # Only the name's ending was checked. `--model models/<name>.pt`, the
        # spelling gpu-test takes, and a mistyped name each started the GPU
        # container: the learner failed after staging its replay window and
        # loading the corpus, and a checkpoint in a directory under models/
        # trained the whole generation before its lineage refused the name.
        tasks = {'selfplay-gpu': 'selfplay_gpu', 'learn': 'learn', 'measure': 'measure', 'arena': 'arena'}
        listed = self.volume.listdir
        present = listed.side_effect

        def checkpoints(task, name):
            return dict(model=name, subdir='b.pt') if task == 'arena' else dict(model=name)

        def refused(option, name):
            return re.escape(f"{option} takes the file name of a checkpoint in models/, <name>.pt, not {name!r}")

        for task in tasks:
            for name in ('models/big1.pt', 'older/big1.pt', 'older\\big1.pt', '.pt'):
                with self.subTest(task=task, model=name), self.assertRaisesRegex(SystemExit, refused('--model', name)):
                    self.invoke(task, **checkpoints(task, name))
            listed.assert_not_called()
            # Not there: an empty listing, either error a listing raises for
            # a missing path, and a listing of some other file.
            for answer in ([], FileNotFoundError('models/big1.pt'), self.exceptions.NotFoundError('models/big1.pt'),
                           [SimpleNamespace(path='models/big1.pt.opt')]):
                listed.side_effect = answer if isinstance(answer, Exception) else lambda path, answer=answer: answer
                with self.subTest(task=task, listing=answer), \
                        self.assertRaisesRegex(SystemExit, 'models/big1.pt is not on the Volume'):
                    self.invoke(task, **checkpoints(task, 'big1.pt'))
            # A listing that fails says nothing about the checkpoint, and
            # the run ends on its error.
            listed.side_effect = ConnectionError('UNAVAILABLE')
            with self.subTest(task=task, listing='unreachable'), self.assertRaisesRegex(ConnectionError, 'UNAVAILABLE'):
                self.invoke(task, **checkpoints(task, 'big1.pt'))
            listed.side_effect = present
            listed.reset_mock()
        # The arena's second checkpoint is --subdir.
        with self.assertRaisesRegex(SystemExit, refused('--subdir', 'models/b.pt')):
            self.invoke('arena', model='a.pt', subdir='models/b.pt')
        listed.side_effect = lambda path: [SimpleNamespace(path=path)] if path == 'models/a.pt' else []
        with self.assertRaisesRegex(SystemExit, 'models/b.pt is not on the Volume'):
            self.invoke('arena', model='a.pt', subdir='b.pt')
        listed.side_effect = present
        listed.reset_mock()
        for task, name in tasks.items():
            self.functions[name].remote.assert_not_called()
            # A checkpoint that is there costs one listing of its own path,
            # asked of Modal's API with no container.
            self.invoke(task, **checkpoints(task, 'big1.pt'))
            self.functions[name].remote.assert_called_once()
            self.assertEqual([call.args for call in listed.call_args_list],
                             [('models/big1.pt',)] + [('models/b.pt',)] * (task == 'arena'))
            listed.reset_mock()

    def test_the_solver_and_prepare_refuse_a_misspelt_mode_whoever_calls_them(self):
        # main() refuses it, but the corpus is rebuilt by a script that
        # spawns these functions by name: there the solver would solve Chaos
        # for hours into the directory named for classic tables, and prepare
        # built its sidecars before the dataset step refused the mode.
        with patch.object(subprocess, 'run') as run, patch.object(os, 'makedirs') as makedirs, \
                patch('builtins.open', side_effect=AssertionError('the solver log was opened')):
            for name, arguments in (('solve_8', (5, 7, 4, 'Classic', -1, 'classic-5x7-c4')),
                                    ('solve_32', (5, 7, 4, 'classic ', -1, 'classic-5x7-c4')),
                                    ('prepare', ('classic-5x7-c4', 5, 7, 4, 'Classic', 150000, 'datasets-v3'))):
                with self.subTest(function=name), self.assertRaisesRegex(ValueError, 'mode must be chaos or classic'):
                    self.functions[name](*arguments)
        run.assert_not_called()
        makedirs.assert_not_called()
        self.volume.reload.assert_not_called()

    def test_a_misspelt_mode_is_refused_before_a_container_starts(self):
        # The solver takes any mode but "classic" for Chaos, into a directory
        # named after the mode: --mode Classic would solve Chaos for hours.
        for task in ('solve', 'prepare', 'dataset'):
            for mode in ('Classic', 'classic ', 'chess', ''):
                for spawn in (False, True):
                    with self.subTest(task=task, mode=mode, spawn=spawn), \
                            self.assertRaisesRegex(SystemExit, '--mode must be chaos or classic'):
                        self.invoke(task, mode=mode, spawn=spawn)
        for name in ('solve_8', 'prepare', 'dataset'):
            self.functions[name].remote.assert_not_called()
            self.functions[name].spawn.assert_not_called()
        self.invoke('solve', rows=5, columns=7, mode='classic', spawn=True)
        self.assertEqual(self.functions['solve_8'].spawn.call_args.args, (5, 7, 4, 'classic', -1, 'classic-5x7-c4'))

    def test_the_loops_settings_reach_the_parameters_they_name(self):
        # Every launcher setting gets a value of its own, which no default
        # has, and is followed from the launcher's argument list through the
        # driver to every function it spawns. A swapped or dropped argument
        # anywhere on the way trained at the wrong setting or the default,
        # and nothing failed.
        settings = dict(Init='initial.pt', Gen='6', K='2', Games='8', Steps='17', Batch='9', Lr='3e-4',
                        Window='250', MinNew='13', Sims='5', ArenaEvery='3', ArenaLag='1', Shapes='6x7c4chaos',
                        TargetSims='11', TargetShare='0.3', Entropy='0.2', QSeed='0', ReplayFraction='0.6',
                        PolicyTarget='gumbel', RootValueWeight='0.4', ExactSubdir='exact/v9', UntilGen='7',
                        ActionValueWeight='0.7')
        launcher = (ROOT / 'scripts/launch-modal-loop.ps1').read_text(encoding='utf-8')
        launched = re.search(r"\$args = @\((.*)\)", launcher)[1].split(', ')
        self.assertEqual(launched[:2], ["'-m'", "'neural.modal_loop'"])
        # Start-Process is handed that list quoted (LauncherTests runs it).
        self.assertIn(' -ArgumentList $quoted ', launcher)
        argv = [settings[item.strip('"$')] for item in launched[2:]]

        def listing(path, exceptions):
            if path == 'exact/v9':
                return [SimpleNamespace(path='exact/v9/classic-4x4-c4-0001.pt', size=1, mtime=0)]
            return volume_entries(path)
        with tempfile.TemporaryDirectory() as temp:
            state = scripted_driver(Path(temp), argv=argv, listing=listing,
                                    env={'DISTILL_HOLDOUT_CONFIGS': '4x4c3classic', 'C4_REPLAY_GZIP_LEVEL': '6'})
        self.assertIsNone(state.error)
        # Generations 6 and 7, the second from the first's checkpoint, which
        # the arena plays against the initial model.
        learner = dict(steps=17, batch=9, lr=3e-4, replay_fraction=0.6, replay_window=250, exact_subdir='exact/v9',
                       replay_subdir='replay-gpu', profile_steps=0, entropy_bonus=0.2, root_value_weight=0.4,
                       allow_no_exact=False, holdout_configs='4x4c3classic', warmup_steps=-1, action_value_weight=0.7)
        self.assertEqual([self.bound('learn', call) for call in state.calls['learner']],
                         [dict(learner, gen=6, init_model='initial.pt'), dict(learner, gen=7, init_model='big6-ok.pt')])
        self.assertEqual([self.bound('arena', call) for call in state.calls['arena']],
                         [dict(model_a='big6-ok.pt', model_b='initial.pt', games=ARENA_GAMES, sims=ARENA_SIMS,
                               shapes=ARENA_SHAPES, seed=ARENA_SEED, sims_b=-1)])
        # Two actors for each generation, writing where the learner reads.
        # Each plays the newest checkpoint with a seed of its own, as logged.
        actors = [self.bound('selfplay_gpu', call) for call in state.calls['actor']]
        models = [arguments.pop('model_name') for arguments in actors]
        seeds = [arguments.pop('seed') for arguments in actors]
        self.assertEqual(models, ['initial.pt'] * 2 + ['big6-ok.pt'] * 2)
        self.assertEqual(len(set(seeds)), 4)
        for n, (seed, model) in enumerate(zip(seeds, models)):
            self.assertIn(f'actor spawned fc-actor-{n} seed={seed} model={model}', state.logs)
        actor = dict(games=8, shapes='6x7c4chaos', out_subdir='replay-gpu', sims=5, target_sims=11, target_share=0.3,
                     graphs=True, profile=False, channels_last=True, fused=True, random_share=0.5, random_plies=4,
                     q_seed=False, policy_target='gumbel', gzip_level=6)
        self.assertEqual(actors, [actor] * 4)

    def test_a_manual_runs_settings_reach_the_parameters_they_name(self):
        # The same for each task that passes settings on.
        with patch.dict(os.environ, {'DISTILL_HOLDOUT_CONFIGS': '4x4c3classic', 'C4_REPLAY_GZIP_LEVEL': '6'}):
            self.invoke('selfplay-gpu', model='a.pt', games=8, shapes='6x7c4chaos', seed=3, out_subdir='replay-x',
                        sims=5, target_sims=11, target_share=0.3, graphs=False, profile=True, channels_last=False,
                        fused=True, random_share=0.6, random_plies=2, q_seed=False, policy_target='gumbel')
            self.invoke('learn', gen=6, model='a.pt', steps=7, batch=9, lr=3e-4, replay_window=250,
                        exact_subdir='exact/v9', replay_subdir='replay-x', profile_steps=2, entropy_bonus=0.2,
                        root_value_weight=0.4, action_value_weight=0.7, allow_no_exact=True)
            self.invoke('measure', model='a.pt', sims=5, positions=99, exact_subdir='exact/v9', q_seed=False)
            self.invoke('arena', model='a.pt', subdir='b.pt', games=8, sims=5, shapes='6x7c4chaos', seed=3, sims_b=11)
        called = {name: self.bound(name, self.functions[name].remote.call_args)
                  for name in ('selfplay_gpu', 'learn', 'measure', 'arena')}
        self.assertEqual(called, dict(
            selfplay_gpu=dict(model_name='a.pt', games=8, shapes='6x7c4chaos', seed=3, out_subdir='replay-x', sims=5,
                              target_sims=11, target_share=0.3, graphs=False, profile=True, channels_last=False,
                              fused=True, random_share=0.6, random_plies=2, q_seed=False, policy_target='gumbel',
                              gzip_level=6),
            # --task learn has no replay fraction option: it trains at the learner's default.
            learn=dict(gen=6, init_model='a.pt', steps=7, batch=9, lr=3e-4, replay_fraction=0.75, replay_window=250,
                       exact_subdir='exact/v9', replay_subdir='replay-x', profile_steps=2, entropy_bonus=0.2,
                       root_value_weight=0.4, allow_no_exact=True, holdout_configs='4x4c3classic', warmup_steps=-1,
                       action_value_weight=0.7),
            measure=dict(model_name='a.pt', sims=5, positions=99, exact_subdir='exact/v9', q_seed=False),
            arena=dict(model_a='a.pt', model_b='b.pt', games=8, sims=5, shapes='6x7c4chaos', seed=3, sims_b=11)))
        # The four switches go by position, and with two values to a switch
        # some agree in any one call: over these two calls each has a pair of
        # values no other switch has, and leaves its default at least once.
        self.invoke('selfplay-gpu', model='a.pt', graphs=False, profile=True, channels_last=True, fused=False)
        switches = self.bound('selfplay_gpu', self.functions['selfplay_gpu'].remote.call_args)
        self.assertEqual([switches[name] for name in ('graphs', 'profile', 'channels_last', 'fused')],
                         [False, True, True, False])


@unittest.skipUnless(sys.platform == 'win32' and shutil.which('powershell.exe'),
                     'the launcher is a Windows PowerShell script')
class LauncherTests(unittest.TestCase):
    def test_a_value_with_a_space_reaches_the_driver_as_one_argument(self):
        # Start-Process joins its argument list with spaces and quotes
        # nothing, so -Shapes '6x7c4chaos, 6x7c4classic' reached the driver as
        # two arguments, with every later one shifted by one: an integer's
        # place held text, and the driver died before it could log why. The
        # launcher starts `python -m neural.modal_loop` in the directory
        # above its own, so a copy of it runs beside a stand-in driver that
        # records the arguments it is given. An empty value stopped
        # Start-Process itself; the last one holds what quoting must escape:
        # a quote, a backslash before one and a backslash at the end.
        values = {'Shapes': '6x7c4chaos, 6x7c4classic', 'PolicyTarget': '', 'ExactSubdir': 'exact \\"v9" \\'}
        launcher = (ROOT / 'scripts/launch-modal-loop.ps1').read_text(encoding='utf-8')
        # The copy starts its stand-in under a module name of its own.
        # Started under the driver's, the stand-in was a driver, for the
        # second or more that it lives, to the launcher's guard against a
        # second one and to anything else that finds drivers by their command
        # line: a real launch in that moment was refused. Only the module in
        # the argument list is renamed, so the copy's guard still looks for a
        # real driver, and this test is skipped while one runs.
        started = "$args = @('-m', 'neural.modal_loop', "
        self.assertEqual(launcher.count(started), 1, 'the launcher starts python -m neural.modal_loop')
        guard = re.compile(re.search(r"\$_\.CommandLine -match '([^']+)'", launcher)[1], re.IGNORECASE)
        self.assertRegex('python.exe -m neural.modal_loop big504-808970a6d2.pt 505', guard)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            root = Path(temp)
            for directory in ('scripts', 'neural'):
                (root / directory).mkdir()
            (root / 'scripts/launch-modal-loop.ps1').write_text(
                launcher.replace(started, started.replace('neural.modal_loop', 'neural.argv_probe')), encoding='utf-8')
            (root / 'neural/__init__.py').write_text('', encoding='utf-8')
            # It stays for a moment, as a driver does while the launcher
            # lowers its priority, and leaves the record whole or not at all:
            # its arguments, and the command line it was started with.
            (root / 'neural/argv_probe.py').write_text(
                'import json, os, sys, time\n'
                'time.sleep(1)\n'
                'with open("argv.part", "w", encoding="utf-8") as out:\n'
                '    json.dump(dict(argv=sys.argv[1:], command=sys.orig_argv), out)\n'
                'os.replace("argv.part", "argv.json")\n', encoding='utf-8')
            (root / 'launch.ps1').write_text(
                f"& '{root}\\scripts\\launch-modal-loop.ps1' -Init 'big1-ok.pt' -Gen 2 "
                + ' '.join(f"-{name} '{value}'" for name, value in values.items()) + '\nexit $LASTEXITCODE\n',
                encoding='utf-8')
            environment = {name: value for name, value in os.environ.items() if name != 'PYTHONPATH'}
            environment.update(C4_NEURAL_ROOT=str(root / 'run'), C4_MODAL_PYTHON=sys.executable)
            launch = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
                                     '-File', str(root / 'launch.ps1')], capture_output=True, text=True,
                                    env=environment, timeout=300)
            if 'loop driver already running' in launch.stdout:
                self.skipTest('a loop driver is running on this machine, and the launcher starts no second one')
            self.assertEqual(launch.returncode, 0, launch.stdout + launch.stderr)
            self.assertIn('loop driver pid', launch.stdout)
            recorded = root / 'argv.json'
            deadline = time.monotonic() + 120
            while not recorded.exists() and time.monotonic() < deadline:
                time.sleep(0.2)
            self.assertTrue(recorded.exists(), 'the stand-in driver never ran')
            record = json.loads(recorded.read_text(encoding='utf-8'))
            time.sleep(0.5)                 # the stand-in exits, and lets go of the directory
        # The guard that finds a driver by its command line does not find the stand-in.
        self.assertNotRegex(' '.join(record['command']), guard)
        argv = record['argv']
        # The launcher's own argument list, each setting where the driver reads it.
        names = [item.strip('"$') for item in re.search(r"\$args = @\((.*)\)", launcher)[1].split(', ')[2:]]
        self.assertEqual(len(argv), len(names), argv)
        given = dict(zip(names, argv))
        self.assertEqual({name: given[name] for name in ('Init', 'Gen', *values, 'UntilGen')},
                         dict(Init='big1-ok.pt', Gen='2', **values, UntilGen='0'))


if __name__ == '__main__':
    unittest.main()
