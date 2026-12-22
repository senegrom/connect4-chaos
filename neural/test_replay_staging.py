"""Modal replay staging through real filtering, CPU training and checkpoint IO."""
from __future__ import annotations

from contextlib import redirect_stdout
import gzip
import inspect
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from . import distill
from .data_split import validation_mask
from .model import PolicyValueNet
from .test_review import shard
from .test_support import container_paths, function
from .training_config import validate_selfplay

ROOT = Path(__file__).resolve().parents[1]


def replay(shapes, *, marker=0.25):
    data = shard(shapes, replay=True)
    data['root_value'] = torch.arange(len(shapes), dtype=torch.float32) / 100 + marker
    return data


class ReplayStagingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        shapes = [(r, c, 4, False) for r in range(4, 8) for c in range(4, 8)]
        cls.eligible = [s for s in shapes if not validation_mask(shard([s])['planes'])[0]]
        cls.reserved = next(s for s in shapes if validation_mask(shard([s])['planes'])[0])

    def invoke(self, newest, *, holdout='', window=8, older=None, corrupt=False, same_time=False, tested=True):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tables = root / 'tables'
            models = tables / 'models'; models.mkdir(parents=True)
            exact = tables / 'exact'; exact.mkdir()
            archive = tables / 'replay'; archive.mkdir()
            torch.save(shard([self.eligible[0]] * 8), exact / 'exact-0001.pt')
            if tested:
                r, c, k, _ = self.reserved
                torch.save(shard([self.reserved] * 2, split='validation'), exact / f'{r}x{c}c{k}classic-0000.pt')
            net = PolicyValueNet(4, 1, 4)
            initial = net.stem[0].weight.detach().clone()
            torch.save({'model': net.state_dict(), 'arch': (4, 1, 4)}, models / 'init.pt')
            older = older if older is not None else replay([self.eligible[0]] * 8, marker=0.5)
            # Insert z before a: equal mtimes must still match load_shards' name order.
            records = [('z-old', older, 1000), ('a-new', newest, 1000 if same_time else 2000)]
            for name, payload, mtime in records:
                buffer = io.BytesIO(); torch.save(payload, buffer)
                path = archive / f'gpu-sp-{name}.pt.gz'
                path.write_bytes(gzip.compress(buffer.getvalue()))
                os.utime(path, (mtime, mtime))
            if corrupt:
                path = archive / 'gpu-sp-corrupt.pt.gz'
                path.write_bytes(b'truncated gzip')
                os.utime(path, (3000, 3000))
            volume = SimpleNamespace(reload=Mock(), commit=Mock())
            seen = {}
            load = distill.load_shards
            def observed_load(paths, **kwargs):
                train, held = load(paths, **kwargs)
                seen['roots'] = [float(v) for s in train if s.get('source') == 'selfplay'
                                 for v in s['root_value']]
                seen['files'] = sorted(p.name for p in (root / 'tmp/replay-7').glob('*.pt'))
                return train, held
            def run(command, **kwargs):
                output = io.StringIO()
                with patch.object(sys, 'argv', command[2:]), patch.dict(os.environ, kwargs['env'], clear=True), \
                        patch.object(distill, 'load_shards', side_effect=observed_load), \
                        patch.object(torch.cuda, 'is_available', return_value=False), redirect_stdout(output):
                    distill.main()
                return subprocess.CompletedProcess(command, 0, output.getvalue(), '')
            learn = function(ROOT / 'neural/modal_app.py', 'learn', dict(
                Path=container_paths(root), os=os, time=time, TABLES=str(tables), tables=volume,
                LEARNER_GPU='cpu', subprocess=SimpleNamespace(run=run)))
            env = {'DISTILL_PERSIST_OPTIMIZER': '0', 'DISTILL_INIT_OPT': '', 'DISTILL_PROFILE_STEPS': '0'}
            # The container's own environment is not the caller's: the holdout
            # arrives as an argument, and a stray variable here is ignored.
            with patch.dict(os.environ, dict(env, DISTILL_HOLDOUT_CONFIGS='all'), clear=True):
                result = learn(7, 'init.pt', steps=2, batch=4, replay_window=window,
                               exact_subdir='exact', replay_subdir='replay', holdout_configs=holdout)
            self.assertEqual(result['exit'], 0)
            self.assertIsNotNone(result['model'])
            saved = torch.load(models / result['model'], weights_only=True)
            self.assertFalse(torch.equal(initial, saved['model']['stem.0.weight']))
            self.assertTrue(all(torch.isfinite(t).all() for t in saved['model'].values()))
            volume.commit.assert_called_once()
            # Direct-loader reference includes the older files, not just the
            # wrapper's selected subset. Compare exactly which rows trained.
            baseline = root / 'all-replay'; baseline.mkdir()
            for name, payload, mtime in records:
                path = baseline / f'gpu-sp-{name}.pt'
                torch.save(payload, path); os.utime(path, (mtime, mtime))
            with patch.dict(os.environ, dict(env, DISTILL_REPLAY_WINDOW=str(window),
                                             DISTILL_HOLDOUT_CONFIGS=holdout), clear=True), \
                    redirect_stdout(io.StringIO()):
                train, _ = load(f'{exact};{baseline}', seed=7)   # the learner seeds with its generation
            expected = [float(v) for s in train if s.get('source') == 'selfplay' for v in s['root_value']]
            self.assertEqual(seen['roots'], expected)
            self.assertEqual(result['replay_positions'], len(expected))
            self.assertTrue(any(f'keeping {len(expected)} newest eligible positions' in s
                                for s in result['lines']) or not expected)
            self.assertFalse((root / 'tmp/replay-7').exists())
            return result, seen

    def test_whole_board_holdout_does_not_starve_older_replay(self):
        excluded = self.eligible[1]
        r, c, k, _ = excluded
        result, seen = self.invoke(replay([excluded] * 8), holdout=f'{r}x{c}c{k}classic')
        self.assertEqual(result['replay_positions'], 8)
        self.assertEqual(result['excluded_shards'], 1)
        self.assertEqual(result['skipped_shards'], 0)
        self.assertEqual(seen['files'], ['gpu-sp-z-old.pt'])
        self.assertTrue(any('replay fraction 0.75' in s for s in result['lines']))

    def test_rotated_chaos_holdout_uses_the_training_predicate(self):
        shapes = [(r, c, 4, True) for r in range(4, 7) for c in range(4, 7) if r != c]
        excluded = next(s for s in shapes if not validation_mask(shard([s])['planes'])[0])
        r, c, k, _ = excluded
        result, _ = self.invoke(replay([excluded] * 8), holdout=f'{c}x{r}c{k}chaos')
        self.assertEqual(result['replay_positions'], 8)
        self.assertEqual(result['excluded_shards'], 1)

    def test_partial_window_counts_eligible_rows_and_samples_the_cut_shard(self):
        result, seen = self.invoke(replay([self.eligible[0], self.reserved] * 4), window=6)
        self.assertEqual(result['replay_positions'], 6)
        self.assertEqual(result['replay_shards'], 2)
        self.assertEqual(len(seen['roots']), 6)
        # The older shard is cut: two distinct rows of it, drawn with the
        # generation's seed (invoke() checks the draw against the loader).
        older = replay([self.eligible[0]] * 8, marker=0.5)['root_value'].tolist()
        self.assertEqual(len(set(seen['roots'][-2:])), 2)
        self.assertLessEqual(set(seen['roots'][-2:]), set(older))

    def test_reserved_positions_train_on_a_board_without_a_test_set(self):
        # Nothing is ever measured on them there, and one in ten rows of
        # nearly every board used to be lost.
        result, seen = self.invoke(replay([self.reserved] * 8), tested=False)
        self.assertEqual((result['replay_positions'], result['replay_shards'], result['excluded_shards']), (8, 1, 0))
        self.assertEqual(seen['files'], ['gpu-sp-a-new.pt'])
        kept, _ = self.invoke(replay([self.reserved] * 8), tested=True)
        self.assertEqual((kept['replay_positions'], kept['replay_shards'], kept['excluded_shards']), (8, 1, 1))

    def test_eligible_newest_shard_alone_fills_the_window(self):
        result, seen = self.invoke(replay([self.eligible[0]] * 12), window=8)
        self.assertEqual(result['replay_shards'], 1)
        self.assertEqual(result['excluded_shards'], 0)
        self.assertEqual(seen['files'], ['gpu-sp-a-new.pt'])
        self.assertEqual(len(set(seen['roots'])), 8)
        self.assertLessEqual(set(seen['roots']), set(replay([self.eligible[0]] * 12)['root_value'].tolist()))

    def test_corrupt_shards_do_not_prevent_filling_the_eligible_window(self):
        result, _ = self.invoke(replay([self.reserved] * 8), corrupt=True)
        self.assertEqual(result['skipped_shards'], 1)
        self.assertEqual(result['excluded_shards'], 1)
        self.assertEqual(result['replay_positions'], 8)

    def test_archive_exhaustion_and_zero_window_report_actual_eligible_counts(self):
        result, _ = self.invoke(replay([self.reserved] * 8), older=replay([self.eligible[0]] * 3))
        self.assertEqual(result['replay_positions'], 3)
        result, seen = self.invoke(replay([self.eligible[0]] * 8), window=0, corrupt=True)
        self.assertEqual(result['replay_positions'], 0)
        self.assertEqual(result['replay_shards'], 0)
        self.assertEqual(result['skipped_shards'], 0)
        self.assertEqual(seen['files'], [])

    def test_equal_mtimes_use_the_same_tie_order_as_the_loader(self):
        result, seen = self.invoke(replay([self.eligible[0]] * 8), same_time=True)
        self.assertEqual(result['replay_positions'], 8)
        self.assertEqual(seen['files'], ['gpu-sp-a-new.pt'])

    def learn_draws(self, gen):
        """Exact rows that the real learner wrapper and CPU trainer draw for one generation."""
        return self.learn_run(gen)[1]

    def learn_run(self, gen, *, sidecar=None, **options):
        """The real learner wrapper and CPU trainer for one generation: its
        result, and the exact rows it drew. `sidecar` puts optimizer state
        beside the initial checkpoint, 'valid' or 'corrupt'."""
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tables = root / 'tables'
            models = tables / 'models'; models.mkdir(parents=True)
            exact = tables / 'exact'; exact.mkdir()
            (tables / 'replay').mkdir()
            torch.save(shard([self.eligible[0]] * 64), exact / 'exact-0001.pt')
            net = PolicyValueNet(4, 1, 4)
            torch.save({'model': net.state_dict(), 'arch': (4, 1, 4)}, models / 'init.pt')
            if sidecar == 'valid':
                optimizer = distill.create_optimizer(net, 4e-4, 'cpu')
                sum(parameter.square().sum() for parameter in net.parameters()).backward()
                optimizer.step()
                torch.save({'optimizer': optimizer.state_dict(), 'format': 1}, models / 'init.pt.opt')
            elif sidecar == 'corrupt':
                (models / 'init.pt.opt').write_bytes(b'not a torch checkpoint')
            draws, seeds = [], []
            real = distill.draw_rows

            def recorded(generator, replay_idx, exact_idx, n_replay, n_exact, device):
                rows = real(generator, replay_idx, exact_idx, n_replay, n_exact, device)
                draws.extend(rows[n_replay:].tolist())
                return rows

            def run(command, **kwargs):
                seeds.append(kwargs['env'].get('DISTILL_SEED'))
                output = io.StringIO()
                with patch.object(sys, 'argv', command[2:]), patch.dict(os.environ, kwargs['env'], clear=True), \
                        patch.object(distill, 'draw_rows', side_effect=recorded), \
                        patch.object(torch.cuda, 'is_available', return_value=False), redirect_stdout(output):
                    distill.main()
                return subprocess.CompletedProcess(command, 0, output.getvalue(), '')

            learn = function(ROOT / 'neural/modal_app.py', 'learn', dict(
                Path=container_paths(root), os=os, time=time, TABLES=str(tables),
                tables=SimpleNamespace(reload=Mock(), commit=Mock()),
                LEARNER_GPU='cpu', subprocess=SimpleNamespace(run=run)))
            with patch.dict(os.environ, {'DISTILL_PERSIST_OPTIMIZER': '0', 'DISTILL_PROFILE_STEPS': '0'},
                            clear=True):
                result = learn(gen, 'init.pt', steps=6, batch=8, replay_window=0,
                               exact_subdir='exact', replay_subdir='replay', **options)
            self.assertEqual(result['exit'], 0)
            self.assertEqual(seeds, [str(gen)])
            self.assertIn(f'sampler seed {gen} (DISTILL_SEED)', result['lines'])
            return result, draws

    def test_each_generation_draws_its_own_exact_rows(self):
        seventh, eighth, again = self.learn_draws(7), self.learn_draws(8), self.learn_draws(7)
        self.assertEqual(len(seventh), 48)
        self.assertNotEqual(seventh, eighth)
        self.assertEqual(seventh, again)

    def test_the_caller_sees_whether_the_optimizer_moments_came_back(self):
        # learn() kept the warm-up line alone, and it gave "no optimizer
        # moments to resume" as its reason even when they were restored and
        # DISTILL_WARMUP_STEPS set it.
        result, _ = self.learn_run(7, sidecar='valid', warmup_steps=3)
        lines = result['lines']
        self.assertTrue(any(line.startswith('optimizer moments restored from ') for line in lines), lines)
        self.assertIn('learning-rate warm-up over 3 steps: set by DISTILL_WARMUP_STEPS', lines)
        self.assertFalse(any('no optimizer moments' in line for line in lines), lines)
        result, _ = self.learn_run(7, sidecar='corrupt')
        lines = result['lines']
        self.assertTrue(any(line.startswith('optimizer sidecar ignored: ') for line in lines), lines)
        self.assertIn('learning-rate warm-up over 1 steps: no optimizer moments to resume', lines)

    def test_sampler_seed_comes_from_the_caller_or_fresh_entropy(self):
        self.assertEqual(distill.sampler_seed({'DISTILL_SEED': ' 12 '}), (12, 'DISTILL_SEED'))
        with patch.object(os, 'urandom', return_value=bytes(range(8))) as entropy:
            seed, source = distill.sampler_seed({})
        entropy.assert_called_once_with(8)
        self.assertEqual((seed, source), (int.from_bytes(bytes(range(8)), 'little') >> 1, 'os.urandom'))
        for bad in ('-1', 'seven', str(2 ** 63)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                distill.sampler_seed({'DISTILL_SEED': bad})

    def test_missing_exact_corpus_fails_before_staging_unless_allowed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tables = root / 'tables'
            (tables / 'replay').mkdir(parents=True)
            (tables / 'present').mkdir()
            (tables / 'models').mkdir()
            (tables / 'models' / 'init.pt').write_bytes(b'')    # the learner checks that it is there
            commands = []

            def run(command, **kwargs):
                commands.append((command, kwargs['env']))
                return subprocess.CompletedProcess(command, 0, '', '')

            volume = SimpleNamespace(reload=Mock(), commit=Mock())
            learn = function(ROOT / 'neural/modal_app.py', 'learn', dict(
                Path=container_paths(root), os=os, time=time, TABLES=str(tables), tables=volume,
                LEARNER_GPU='cpu', subprocess=SimpleNamespace(run=run)))
            with patch.dict(os.environ, DISTILL_HOLDOUT_CONFIGS=''):
                with self.assertRaisesRegex(FileNotFoundError, 'missing/ is not on the Volume'):
                    learn(7, 'init.pt', replay_window=0, exact_subdir='missing', replay_subdir='replay')
                self.assertEqual(commands, [])
                self.assertFalse((root / 'tmp' / 'replay-7').exists())
                learn(7, 'init.pt', replay_window=0, exact_subdir='missing', replay_subdir='replay',
                      allow_no_exact=True)
                learn(8, 'init.pt', replay_window=0, exact_subdir='present', replay_subdir='replay')
                learn(9, 'init.pt', replay_window=0, exact_subdir='present', replay_subdir='replay',
                      warmup_steps=0)
            (allowed, allowed_env), (present, present_env), (_, explicit_env) = commands
            self.assertEqual(allowed[3], str(root / 'tmp' / 'replay-7'))
            self.assertEqual(allowed_env['DISTILL_ALLOW_NO_EXACT'], '1')
            self.assertEqual(present[3], f"{tables / 'present'};{root / 'tmp' / 'replay-8'}")
            self.assertEqual(present_env['DISTILL_ALLOW_NO_EXACT'], '0')
            # The warm-up is the trainer's call unless the caller sets one.
            self.assertNotIn('DISTILL_WARMUP_STEPS', present_env)
            self.assertEqual(explicit_env['DISTILL_WARMUP_STEPS'], '0')
            volume.reload.reset_mock()
            for bad in ('', '/', '../elsewhere', 'a/../b'):
                with self.subTest(exact_subdir=bad), self.assertRaisesRegex(ValueError, 'exact_subdir'):
                    learn(7, 'init.pt', exact_subdir=bad)
            volume.reload.assert_not_called()

    def test_a_checkpoint_the_lineage_or_the_volume_refuses_fails_before_staging(self):
        # The trainer loads the checkpoint after the staged window and the
        # whole corpus, so a name that is not on the Volume failed minutes
        # into the GPU's time. One in a directory under models/ loaded,
        # trained the whole generation and failed in its lineage, which takes
        # a file name; so did a generation the lineage cannot record.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tables = root / 'tables'
            for directory in ('datasets-v3', 'replay-gpu', 'models/older'):
                (tables / directory).mkdir(parents=True)
            for name in ('init.pt', 'older/big6.pt'):
                (tables / 'models' / name).write_bytes(b'')
            run = Mock()
            volume = SimpleNamespace(reload=Mock(), commit=Mock())
            learn = function(ROOT / 'neural/modal_app.py', 'learn', dict(
                Path=container_paths(root), os=os, time=time, TABLES=str(tables), tables=volume,
                LEARNER_GPU='cpu', subprocess=SimpleNamespace(run=run)))
            with patch.dict(os.environ, DISTILL_HOLDOUT_CONFIGS=''):
                for init in ('older/big6.pt', 'models/init.pt', 'older\\big6.pt'):
                    with self.subTest(init_model=init), self.assertRaisesRegex(ValueError, 'not a path'):
                        learn(7, init, replay_window=0)
                for gen in (-1, '7', 7.0, True):
                    with self.subTest(gen=gen), self.assertRaisesRegex(ValueError, 'generation'):
                        learn(gen, 'init.pt', replay_window=0)
                volume.reload.assert_not_called()
                with self.assertRaisesRegex(FileNotFoundError, 'models/big6.pt is not on the Volume'):
                    learn(7, 'big6.pt', replay_window=0)
                run.assert_not_called()
                self.assertFalse((root / 'tmp').exists(), 'no replay was staged')
                # The checkpoint is looked for once the Volume is reloaded,
                # and no earlier: a warm container sees one that another
                # container has published since only then. Here big7.pt
                # arrives with the reload, and the trainer is started from it.
                volume.reload.side_effect = lambda: (tables / 'models' / 'big7.pt').write_bytes(b'')
                run.return_value = subprocess.CompletedProcess([], 0, '', '')
                self.assertEqual(learn(8, 'big7.pt', replay_window=0)['exit'], 0)
                run.assert_called_once()
                self.assertEqual(run.call_args.kwargs['env']['DISTILL_INIT'], f'{tables}/models/big7.pt')

    def test_bad_configuration_fails_before_volume_or_shard_work(self):
        volume = SimpleNamespace(reload=Mock())
        learn = function(ROOT / 'neural/modal_app.py', 'learn', dict(
            Path=Path, os=os, time=time, TABLES='/unused', tables=volume,
            LEARNER_GPU='cpu', subprocess=Mock()))
        for window, holdout in [(-1, ''), (True, ''), (1, 'all'), (1, 'not-a-shape')]:
            with self.subTest(window=window, holdout=holdout):
                with self.assertRaises(ValueError):
                    learn(7, 'init.pt', replay_window=window, holdout_configs=holdout)
        volume.reload.assert_not_called()


    def test_actor_wrapper_compresses_at_the_requested_level_and_names_its_gpu(self):
        # gzip records its level in the header's XFL byte: 4 fastest, 2 best, 0 other.
        payload = replay([(8, 8, 4, False)] * 4)
        for level, xfl in ((None, 4), (9, 2), (5, 0)):
            with self.subTest(level=level), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)

                def run(command, **kwargs):
                    buffer = io.BytesIO()
                    torch.save(payload, buffer)
                    (Path(command[4]) / 'gpu-sp-3-1.pt').write_bytes(buffer.getvalue())
                    return subprocess.CompletedProcess(
                        command, 0, 'gpu: Fake GPU 80GB\nself-play [x]: 1 games, 4 positions\n', '')

                volume = SimpleNamespace(reload=Mock(), commit=Mock())
                fn = function(ROOT / 'neural/modal_app.py', 'selfplay_gpu', dict(
                    Path=container_paths(root, ('/tmp/selfplay-',)), TABLES=str(root), tables=volume, os=os, time=time,
                    subprocess=SimpleNamespace(run=run), validate_selfplay=validate_selfplay,
                    DEFAULT_SIMS=128, ACTOR_GPU='H100'))
                # Never read in the container: the level is an argument.
                with patch.dict(os.environ, C4_REPLAY_GZIP_LEVEL='9'):
                    result = fn('model.pt', 1, 'all', 3, **({} if level is None else {'gzip_level': level}))
                self.assertEqual(result['gpu'], 'Fake GPU 80GB')
                archive = (root / 'replay-gpu' / result['shard']).read_bytes()
                self.assertEqual(archive[8], xfl)
                self.assertEqual(result['shard_bytes'], len(archive))
                restored = torch.load(io.BytesIO(gzip.decompress(archive)), weights_only=True)
                self.assertTrue(torch.equal(restored['planes'], payload['planes']))
        volume = SimpleNamespace(reload=Mock())
        fn = function(ROOT / 'neural/modal_app.py', 'selfplay_gpu', dict(
            Path=Path, TABLES='/unused', tables=volume, os=os, time=time,
            validate_selfplay=validate_selfplay, DEFAULT_SIMS=128))
        for bad in (-1, 10, 1.5, True):
            with self.subTest(gzip_level=bad), self.assertRaisesRegex(ValueError, 'gzip_level'):
                fn('model.pt', 1, 'all', 3, gzip_level=bad)
        volume.reload.assert_not_called()

    def test_every_setting_reaches_the_trainers_environment(self):
        # The trainers read their settings from these variables alone: one a
        # wrapper dropped trained at the trainer's default, one it swapped at
        # the other's value, and every run still succeeded. Each number and
        # name is a value of its own that no default has.
        commands = []
        switches = dict(graphs='SELFPLAY_GRAPHS', profile='SELFPLAY_PROFILE', channels_last='SELFPLAY_CHANNELS_LAST',
                        fused='SELFPLAY_FUSED', q_seed='MCTS_Q_SEED')

        def run(command, **kwargs):
            commands.append((command, kwargs['env']))
            return subprocess.CompletedProcess(command, 0, '', '')

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for directory in ('exact', 'replay', 'models'):
                (root / directory).mkdir()
            for name in ('a.pt', 'a.pt.opt'):
                (root / 'models' / name).write_bytes(b'')
            container = dict(TABLES=str(root), tables=SimpleNamespace(reload=Mock(), commit=Mock()), os=os,
                             time=time, subprocess=SimpleNamespace(run=run))
            actor = function(ROOT / 'neural/modal_app.py', 'selfplay_gpu', dict(
                container, Path=container_paths(root, ('/tmp/selfplay-',)), validate_selfplay=validate_selfplay,
                DEFAULT_SIMS=128))
            learn = function(ROOT / 'neural/modal_app.py', 'learn', dict(
                container, Path=container_paths(root), LEARNER_GPU='cpu'))
            with patch.dict(os.environ, {}, clear=True):
                actor('a.pt', 8, '6x7c4chaos', 3, out_subdir='replay', sims=5, target_sims=11, target_share=0.3,
                      graphs=False, profile=True, channels_last=False, fused=False, random_share=0.6,
                      random_plies=2, q_seed=False, policy_target='gumbel')
                learn(6, 'a.pt', steps=7, batch=9, lr=3e-4, replay_fraction=0.6, replay_window=250,
                      exact_subdir='exact', replay_subdir='replay', profile_steps=2, entropy_bonus=0.2,
                      root_value_weight=0.4, allow_no_exact=True, holdout_configs='4x4c3classic', warmup_steps=5,
                      action_value_weight=0.7)
                # A switch has two values, so four of the five above are off
                # together, where two that traded variables would not show.
                # Turned one at a time from its default, each must move its
                # own variable alone.
                defaults = {name: parameter.default for name, parameter in inspect.signature(actor).parameters.items()}
                actor('a.pt', 8, '6x7c4chaos', 3)
                for switch in switches:
                    actor('a.pt', 8, '6x7c4chaos', 3, **{switch: not defaults[switch]})
        (actor_command, actor_env), (learn_command, learn_env), (_, default_env), *turned = commands
        self.assertEqual(actor_command[-3:], ['8', '6x7c4chaos', '3'])
        self.assertEqual(actor_env, dict(
            PYTHONPATH='/repo', SELFPLAY_SIMS='5', SELFPLAY_TARGET_SIMS='11', SELFPLAY_TARGET_SHARE='0.3',
            SELFPLAY_GRAPHS='0', SELFPLAY_PROFILE='1', SELFPLAY_CHANNELS_LAST='0', SELFPLAY_FUSED='0',
            SELFPLAY_RANDOM_OPENING_SHARE='0.6', SELFPLAY_RANDOM_OPENING_PLIES='2', MCTS_Q_SEED='0',
            SELFPLAY_POLICY_TARGET='gumbel'))
        self.assertEqual(learn_command[-2:], ['7', '9'])
        self.assertEqual(learn_env, dict(
            PYTHONPATH='/repo', DISTILL_INIT=f'{root}/models/a.pt', DISTILL_INIT_OPT=str(root / 'models' / 'a.pt.opt'),
            DISTILL_SEED='6', DISTILL_LR='0.0003', DISTILL_REPLAY_FRACTION='0.6', DISTILL_REPLAY_WINDOW='250',
            DISTILL_PROFILE_STEPS='2', DISTILL_ENTROPY_BONUS='0.2', DISTILL_HOLDOUT_CONFIGS='4x4c3classic',
            DISTILL_ROOT_VALUE_WEIGHT='0.4', DISTILL_ACTION_VALUE_WEIGHT='0.7', DISTILL_ALLOW_NO_EXACT='1',
            DISTILL_WARMUP_STEPS='5'))
        for (switch, variable), (_, env) in zip(switches.items(), turned, strict=True):
            moved = {name for name in env.keys() | default_env.keys() if env.get(name) != default_env.get(name)}
            self.assertEqual(moved, {variable}, switch)
        # And each is a variable its trainer reads: a name changed on one side
        # alone is the same silent default.
        for env, modules in ((actor_env, ('gpu_selfplay', 'gpu_mcts')), (learn_env, ('distill',))):
            read = {name for module in modules for name in re.findall(
                r'environ\.get\("(\w+)"', (ROOT / 'neural' / f'{module}.py').read_text(encoding='utf-8'))}
            self.assertEqual(set(env) - {'PYTHONPATH'} - read, set(), f'set but not read by {", ".join(modules)}')

    def test_success_only_lineage_publication_in_real_learner_wrapper(self):
        for exit_code in (0, 1):
            with self.subTest(exit_code=exit_code), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)

                def run(command, **kwargs):
                    out = Path(command[4])
                    out.mkdir(parents=True)
                    (out / 'distilled.pt').write_bytes(b'completed checkpoint')
                    return subprocess.CompletedProcess(command, exit_code, '', 'evaluation failed' if exit_code else '')

                volume = SimpleNamespace(reload=Mock(), commit=Mock())
                (root / 'datasets-v3').mkdir()      # the learner refuses a missing exact corpus
                (root / 'models').mkdir()
                (root / 'models' / 'seed.pt').write_bytes(b'')      # and a missing checkpoint
                fn = function(ROOT / 'neural/modal_app.py', 'learn', dict(
                    Path=container_paths(root), TABLES=str(root), tables=volume, os=os, time=time,
                    subprocess=SimpleNamespace(run=run), LEARNER_GPU='cpu'))
                with patch.dict(os.environ, DISTILL_HOLDOUT_CONFIGS=''):
                    result = fn(7, 'seed.pt', steps=1, replay_window=0)
                model = result['model']
                self.assertTrue((root / 'models' / model).exists())
                sidecar = root / 'models' / f'{model}.lineage.json'
                self.assertEqual(sidecar.exists(), exit_code == 0)
                if sidecar.exists():
                    record = json.loads(sidecar.read_text())
                    self.assertEqual((record['model'], record['parent'], record['generation']), (model, 'seed.pt', 7))
                volume.commit.assert_called_once()


if __name__ == '__main__':
    unittest.main()
