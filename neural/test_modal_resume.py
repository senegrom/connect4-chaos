"""The driver's journal, which is the run: killed and resumed at any point, with
calls that never answer, a client that cannot reach Modal, and a journal file
that cannot be written."""
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .test_support import OUTCOMES, ROLES, ROOT, function, scripted_driver, sdk_exceptions, volume_entries

LOOP = ROOT / 'neural/modal_loop.py'

ARGV = ['2', '1', '10', '64', '4e-4', '4000000', '1000', '64', '0', '1']      # two actors, 1000 positions a generation
EMPTY = lambda path, exceptions: [] if path == 'replay-gpu' else volume_entries(path)


def drive(init, gen, *, journal=None, argv=ARGV, **options):
    with tempfile.TemporaryDirectory() as temp:
        return scripted_driver(Path(temp), argv=[init, str(gen), *argv], journal=journal, **options)


class ResumeTests(unittest.TestCase):
    def test_a_driver_killed_in_any_pass_loses_no_call_and_no_count(self):
        window = ARGV[:5] + ['250'] + ARGV[6:]                                # and killed while it fills the window
        for argv, listing in ((ARGV, None), (window, EMPTY)):
            for killed in range(1, 30):
                with self.subTest(killed=killed, prefill=listing is EMPTY):
                    before = drive('initial.pt', 1, argv=argv, listing=listing, crash_after=killed)
                    run, held = before.journal['run'], before.journal['calls']
                    learner = [call for call in held if call['role'] == 'learner']
                    after = drive(run['model'], run['gen'], argv=argv, journal=before.journal,
                                  finished={call['id'] for call in held},
                                  restored_args={call['id']: (call['gen'], call['init']) for call in learner},
                                  stop_when=lambda state: len(state.calls['learner']) >= 1)
                    self.assertIsNone(after.error)
                    self.assertLessEqual({call['id'] for call in held}, set(after.collected), 'every call is read')
                    first = after.calls['learner'][0].args[0]
                    self.assertEqual(first, run['gen'] + bool(learner), 'no generation is trained twice')
                    spawn = next(i for i, line in enumerate(after.logs) if line.startswith('learner spawned'))
                    fresh = 100 * sum(line.startswith('actor ') and ' done ' in line for line in after.logs[:spawn])
                    if run['positions'] is not None:
                        self.assertGreaterEqual(run['positions'] + fresh, 250 if run['prefilling'] else 1000)

    def test_self_play_that_finished_meanwhile_counts_towards_the_learner_that_trains_on_it(self):
        # Two actors ended while the driver was down and the learner is due
        # already. Spawned before they are read, it would train on their
        # shards and leave their positions to the generation after it.
        actors = [dict(id=f'fc-actor-old{n}', role='actor', seed=n, model='big5.pt', spawned=1, restored=False)
                  for n in range(2)]
        journal = dict(version=2, run=dict(gen=6, model='big5.pt', positions=1000, prefilling=False), calls=actors)
        state = drive('big5.pt', 6, journal=journal, finished={call['id'] for call in actors},
                      stop_when=lambda state: len(state.calls['learner']) >= 1)
        self.assertIsNone(state.error)
        spawned = next(line for line in state.logs if line.startswith('learner spawned'))
        self.assertIn('gen=6 init=big5.pt (fresh positions since last spawn: 1200)', spawned)

    def test_a_restart_still_waits_for_the_first_replay_window(self):
        # No pacing between generations, so only the window holds the learner:
        # 150 of its 250 positions are missing, and the shards already written
        # must not end the wait.
        argv = [*ARGV[:5], '250', '0', *ARGV[7:]]
        journal = dict(version=2, run=dict(gen=6, model='big5.pt', positions=100, prefilling=True), calls=[])
        state = drive('big5.pt', 6, argv=argv, journal=journal, stop_when=lambda state: len(state.calls['learner']) >= 1)
        self.assertIsNone(state.error)
        self.assertIn('resumed: 100 of 250 fresh positions for a whole replay window', state.logs)
        first = next(i for i, line in enumerate(state.logs) if line.startswith('learner spawned'))
        self.assertGreaterEqual(sum(line.startswith('actor ') and ' done ' in line for line in state.logs[:first]), 2)

    def test_a_start_that_names_another_run_is_refused(self):
        for held in ([], [dict(id='fc-learner-old', role='learner', gen=521, init='big520.pt', spawned=1, restored=False)]):
            journal = dict(version=2, run=dict(gen=521, model='big520.pt', positions=300, prefilling=False), calls=held)
            # Another run, the next generation, and either half of the right name.
            for init, gen in (('big504.pt', 505), ('big521.pt', 522), ('big520.pt', 522), ('big504.pt', 521)):
                state = drive(init, gen, journal=journal)
                self.assertIsInstance(state.error, ValueError)
                self.assertIn('start with -Init big520.pt -Gen 521', str(state.error))
                self.assertEqual((state.spawned, state.cancelled, state.journal), (0, [], journal))


class TroubleTests(unittest.TestCase):
    CEILINGS = dict(CEILING_SECONDS=dict(actor=100, learner=100, arena=100))

    def test_only_an_answer_gives_up_an_overdue_call(self):
        network = lambda call: ConnectionError('UNAVAILABLE') if call.age < 190 else OUTCOMES[call.kind](call)
        state = drive('initial.pt', 1, script=dict(actor=network, learner=network), overrides=self.CEILINGS, clock=True,
                      stop_when=lambda state: any('learner gen 1 done' in line for line in state.logs))
        self.assertIsNone(state.error)
        self.assertEqual((state.cancelled, len(state.calls['learner'])), ([], 1), 'an outage gives up nothing')
        lost = lambda call: TimeoutError()
        for cancel in (None, ConnectionError('UNAVAILABLE')):
            state = drive('initial.pt', 1, script=dict(actor=lost), overrides=self.CEILINGS, clock=True,
                          cancel_errors=dict(actor=cancel))
            self.assertTrue(any('actor failed 3 times in a row' in line for line in state.logs))
            self.assertEqual(state.journal['calls'], [])
            # Each was cancelled before its slot was given to another: left
            # alone, it would go on running, paid for and unread.
            actors = [call for call in state.calls['actor']]
            self.assertTrue(actors and all(call.cancels == 1 for call in actors))

    def test_an_error_of_this_client_keeps_every_call(self):
        exceptions = sdk_exceptions()
        exceptions.AuthError = type('AuthError', (exceptions.Error,), {})
        once = lambda call: exceptions.AuthError('token') if call.polls == 2 else OUTCOMES[call.kind](call)
        state = drive('initial.pt', 1, exceptions=exceptions, script=dict(actor=once, learner=once),
                      stop_when=lambda state: len(state.calls['learner']) >= 2)
        self.assertIsNone(state.error)
        self.assertFalse(any('failed' in line for line in state.logs))

    def test_the_spend_limit_stops_the_loop(self):
        exceptions = sdk_exceptions()
        limit = lambda attempt: exceptions.ResourceExhaustedError('workspace billing cycle spend limit reached')
        state = drive('initial.pt', 1, exceptions=exceptions, spawn_errors=dict(actor=limit))
        self.assertIsNone(state.error)
        self.assertEqual((state.attempts['actor'], len(state.collected)), (1, 1), 'the learner in flight is read')

    def test_a_journal_that_cannot_be_written_is_written_later(self):
        real, writes = Path.replace, []

        def replace(self, target):
            writes.append(target)
            if len(writes) in (2, 5):
                raise PermissionError(13, 'Access is denied')
            return real(self, target)
        with patch.object(Path, 'replace', replace):
            state = drive('initial.pt', 1, stop_when=lambda state: len(state.calls['learner']) >= 2)
        self.assertIsNone(state.error)
        self.assertEqual(state.journal['calls'], [])

    def test_a_call_that_failed_is_gone_from_the_journal_of_a_driver_killed_while_it_waits(self):
        # The backoff after a failure is inside a pass, before the pass ends
        # with the journal written.
        for role, delay in (('actor', 30), ('learner', 120)):
            with self.subTest(role):
                def stop(state):
                    if state.ticks[-1] == delay:
                        raise KeyboardInterrupt
                state = drive('initial.pt', 1, script={role: lambda call: dict(exit=1, err='')}, stop_when=stop)
                self.assertIsInstance(state.error, KeyboardInterrupt)
                gone = f'fc-{role}-0'
                self.assertIn(gone, state.collected)
                self.assertNotIn(gone, [call['id'] for call in state.journal['calls']])

    def test_every_call_is_in_the_journal_before_the_next_one_is_paid_for(self):
        with tempfile.TemporaryDirectory() as temp:
            journal, held = Path(temp) / 'modal-loop.calls.json', []

            def attempt(_number):
                held.append([call['id'] for call in json.loads(journal.read_text(encoding='utf-8'))['calls']])
            state = scripted_driver(Path(temp), argv=['initial.pt', '1', '3', *ARGV[1:]], crash_after=1,
                                    spawn_errors={role: attempt for role in ROLES})
        self.assertEqual(state.spawns, ['learner'] + ['actor'] * 3)
        self.assertEqual(held, [[], ['fc-learner-0'], ['fc-learner-0', 'fc-actor-0'],
                                ['fc-learner-0', 'fc-actor-0', 'fc-actor-1']])

    def test_an_interrupted_write_leaves_the_last_journal(self):
        with tempfile.TemporaryDirectory() as temp:
            journal = Path(temp) / 'modal-loop.calls.json'
            write = function(LOOP, 'write_journal', dict(JOURNAL=journal, json=json))
            write(dict(gen=3), {})
            real = Path.write_text

            def cut_short(path, text, **options):
                real(path, text[:20], **options)
                raise KeyboardInterrupt
            with patch.object(Path, 'write_text', cut_short), self.assertRaises(KeyboardInterrupt):
                write(dict(gen=4), {})
            self.assertEqual(json.loads(journal.read_text(encoding='utf-8'))['run'], dict(gen=3))


class GuardTests(unittest.TestCase):
    def test_a_success_starts_every_roles_count_of_failures_again(self):
        # Two failures, a success, two failures: never three in a row.
        failing = lambda ok: lambda call: ok(call) if call.index % 3 == 2 else dict(exit=1, err='')
        for role in ROLES:
            with self.subTest(role):
                state = drive('initial.pt', 1, argv=['1', '1', '10', '64', '4e-4', '4000000', '0', '64', '1', '1'],
                              script={role: failing(OUTCOMES[role])}, max_ticks=900,
                              stop_when=lambda state: len(state.calls[role]) >= 8)
                self.assertIsNone(state.error)
                self.assertGreaterEqual(len(state.calls[role]), 8)
                self.assertFalse(any('times in a row' in line for line in state.logs))

    def test_no_failure_of_a_reattached_call_counts(self):
        # Whatever ended a previous driver may have ended its calls too.
        detail = dict(actor=dict(seed=1, model='big5.pt'), learner=dict(gen=6, init='big5.pt'),
                      arena=dict(newer='big5.pt', older='big4.pt'))
        exceptions = sdk_exceptions()
        for role in ROLES:
            for how in (dict(exit=1, err=''), exceptions.RemoteError('its container is gone')):
                with self.subTest(role=role, how=how):
                    held = [dict(id=f'fc-{role}-old', role=role, spawned=1, restored=False, **detail[role])]
                    journal = dict(version=2, run=dict(gen=6, model='big5.pt', positions=0, prefilling=False), calls=held)
                    fails = lambda call: how if call.object_id == held[0]['id'] else OUTCOMES[role](call)
                    state = drive('big5.pt', 6, journal=journal, finished={held[0]['id']}, exceptions=exceptions,
                                  env={'C4_MAX_FAILURES': '1'}, script={role: fails},
                                  stop_when=lambda state: len(state.ticks) >= 4)
                    self.assertIsNone(state.error)
                    self.assertTrue(any('exit=1' in line or 'RemoteError' in line for line in state.logs))
                    self.assertFalse(any('times in a row' in line for line in state.logs), state.logs)

    def test_settings_no_run_could_use_are_refused(self):
        for position, value, message in ((0, '0', 'must be positive'), (2, '0', 'must be positive'), (3, '0', 'must be positive'),
                                         (5, '0', 'must be positive'), (6, '-1', 'pacing nonnegative')):
            argv = [*ARGV[:position], value, *ARGV[position + 1:]]
            with self.subTest(argv=argv):
                state = drive('initial.pt', 1, argv=argv)
                self.assertIsInstance(state.error, ValueError)
                self.assertIn(message, str(state.error))
                self.assertEqual(state.spawned, 0)
        full = [*ARGV, 'all', '0', '0.25', '0', '1', '0.75', 'visits', '0', 'datasets-v3']
        state = drive('big5.pt', 6, argv=[*full, '5'])
        self.assertIn('until_gen 5 comes before the first generation 6', str(state.error))

    def test_each_start_deals_its_games_from_seeds_of_its_own(self):
        state = drive('initial.pt', 1, crash_after=1)
        # The harness starts every driver at second 1234.
        self.assertEqual([call.args[3] for call in state.calls['actor']], [123401, 123402])

    def test_the_log_keeps_every_line(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'modal-loop.log'
            log = function(LOOP, 'log', dict(LOG=path, time=SimpleNamespace(strftime=lambda _format: 'now'), print=lambda *_, **__: None))
            log('first')
            log('second')
            self.assertEqual(path.read_text(encoding='utf-8'), 'now first\nnow second\n')

    def test_a_network_call_that_never_returns_is_given_up(self):
        with_timeout = function(LOOP, 'with_timeout', dict(threading=threading))
        released, started = threading.Event(), time.monotonic()
        with self.assertRaisesRegex(TimeoutError, 'wait exceeded 0.05s'):
            with_timeout(0.05, released.wait, 20)
        self.assertLess(time.monotonic() - started, 10)
        released.set()
        self.assertEqual(with_timeout(5, lambda value: value + 1, 2), 3)
        with self.assertRaises(ZeroDivisionError):
            with_timeout(5, lambda: 1 / 0)


if __name__ == '__main__':
    unittest.main()
