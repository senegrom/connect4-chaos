"""CPU regressions for the training throughput/compactness optimizations."""
from __future__ import annotations

import inspect
import os
from pathlib import Path
import random
import re
import runpy
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch

from . import build_dataset, distill, gpu_mcts
from .chaos_game import empty_state, successors, NOT_TERMINAL
from .gpu_env import BoardBatch, step
from .gpu_history import DenseHistory, history_counts
from .gpu_selfplay import _finish_shard
from .model import FusedInferenceNet, PolicyValueNet
from .test_review import shard

ROOT = Path(__file__).resolve().parents[1]


class OptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_dense_history_counts_resets_and_compacts_search_view(self):
        history = DenseHistory(3, 12, 'cpu')
        games = torch.tensor([0, 1, 2])
        hashes = torch.tensor([11, 21, 31])
        history.append_or_reset(games, hashes, torch.tensor([False, False, True]))
        self.assertEqual(history_counts(history.search_view(games), hashes).tolist(), [1, 1, 0])
        history.append_or_reset(games, torch.tensor([12, 22, 32]),
                                torch.tensor([False, True, False]))
        self.assertEqual(history.lengths.tolist(), [2, 0, 1])
        view = history.search_view(games)
        # Full capacity, no host read of the widest era: a graph-replayed
        # search compares against every slot and masks by length.
        self.assertEqual(tuple(view.hashes.shape), (3, 12))
        self.assertEqual(history_counts(view, torch.tensor([11, 21, 32])).tolist(), [1, 0, 1])

    def test_dense_history_counts_every_repeat(self):
        history = DenseHistory(2, 8, 'cpu')
        games = torch.tensor([0, 1])
        for hashes in (torch.tensor([5, 7]), torch.tensor([5, 8]), torch.tensor([6, 7])):
            history.append_or_reset(games, hashes, torch.zeros(2, dtype=torch.bool))
        query = torch.tensor([5, 7])
        self.assertEqual(history_counts(history.search_view(games), query).tolist(), [2, 2])

    def test_selfplay_shard_is_compact_implicit_q_and_discards_caps(self):
        plies, games = 4, 3
        planes = torch.arange(plies * games * 7 * 10 * 10, dtype=torch.int64).reshape(
            plies, games, 7, 10, 10).remainder(11).to(torch.uint8)
        legal = torch.ones(plies, games, 13, dtype=torch.bool)
        policy = torch.full((plies, games, 13), 1 / 13)
        valid = torch.ones(plies, games, dtype=torch.bool)
        outcomes = torch.tensor([1, -1, 9])
        end_ply = torch.tensor([2, 3, -1])
        result, capped, positions = _finish_shard(planes, legal, policy, valid, outcomes, end_ply)
        self.assertEqual(capped, 1)
        self.assertEqual(positions, 8)  # 4 recorded plies for each completed game in this fixture
        self.assertEqual(result['planes'].dtype, torch.uint8)
        self.assertEqual(result['wdl'].dtype, torch.uint8)
        self.assertEqual(result['q_default'], 3)
        self.assertNotIn('q', result)
        self.assertEqual(len(result['wdl']), positions)

    def test_replay_trains_on_its_stored_partition_with_the_q_default(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ,
                DISTILL_HOLDOUT_CONFIGS='', DISTILL_REPLAY_WINDOW='20'):
            root = Path(temp)
            replay = shard([(5, 5, 4, False)] * 20, replay=True)
            replay.pop('q')
            replay['q_default'] = 3
            # Identical rows hash alike: only the stored mask splits them.
            replay['validation'] = torch.arange(20) % 2 == 0
            torch.save(replay, root/'gpu-sp-optimized.pt')
            train, held = distill.load_shards(root)
            self.assertFalse(held)
            self.assertEqual(sum(len(s['wdl']) for s in train), 20, 'no test set, nothing to keep out')
            # A test set of the board, on either side of it in Chaos, does.
            for index, (board, rows) in enumerate(((  '6x6c4classic', 20), ('5x5c4chaos', 20), ('5x5c4classic', 10))):
                torch.save(shard([(5, 5, 4, False)], split='validation'), root/f'{board}-0000.pt')
                train, held = distill.load_shards(root)
                self.assertEqual((len(held), sum(len(s['wdl']) for s in train)), (index + 1, rows), board)
            self.assertTrue(all('q' not in s and s.get('q_default') == 3 for s in train))
            self.assertEqual(distill.tested_boards([root, root]),
                             [(5, 5, 4, False), (5, 5, 4, True), (6, 6, 4, False)])

    def test_builder_output_is_compact_and_loads(self):
        states = []
        rng = random.Random(903)
        state = empty_state(4, 5)
        while len(states) < 100:
            edges = [edge for edge in successors(state, 4, True) if edge.terminal == NOT_TERMINAL]
            if not edges:
                state = empty_state(4, 5)
                continue
            state = rng.choice(edges).child
            states.append(state)
        class Table:
            def __init__(self, *_args, **_kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *_exc): pass
            def validate(self): pass
            def sample_state(self, rng): return rng.choice(states), 0
            def edge_value_for_mover(self, _edge): return 0
        with tempfile.TemporaryDirectory() as temp, patch.object(build_dataset, 'PairTable', Table), \
                patch.object(build_dataset, 'SHARD', 16):
            root = Path(temp)
            build_dataset.build(root, 32, 'fixture:4:5:4:chaos')
            held = torch.load(root/'4x5c4chaos-0000.pt', weights_only=True)
            train = torch.load(root/'4x5c4chaos-0001.pt', weights_only=True)
            for saved in (held, train):
                self.assertEqual(saved['planes'].dtype, torch.uint8)
                self.assertEqual(saved['planes_scale'], 10)
                self.assertEqual(saved['wdl'].dtype, torch.uint8)
                self.assertEqual(saved['q'].dtype, torch.uint8)
            loaded, validation = distill.load_shards(root)
            self.assertTrue(loaded and validation)

    def test_compact_learner_staging_and_optimizer_portable_fallback(self):
        n = 9
        tensors = (
            torch.zeros(n, 7, 10, 10, dtype=torch.uint8),
            torch.ones(n, 13, dtype=torch.bool),
            torch.zeros(n, 13),
            torch.ones(n, dtype=torch.uint8),
            torch.full((n, 13), 3, dtype=torch.uint8),
            torch.arange(3), torch.arange(3, n),
        )
        staged, resident = distill.stage_training_tensors(*tensors, 'cpu')
        self.assertFalse(resident)
        self.assertEqual([t.dtype for t in staged[:5]],
                         [torch.uint8, torch.bool, torch.float32, torch.uint8, torch.uint8])
        model = torch.nn.Linear(3, 2)
        optimizer = distill.create_optimizer(model, 1e-3, 'cpu')
        loss = model(torch.ones(2, 3)).sum(); loss.backward(); optimizer.step()
        state = optimizer.state_dict()
        replacement = torch.nn.Linear(3, 2)
        replacement.load_state_dict(model.state_dict())
        restored = distill.create_optimizer(replacement, 2e-3, 'cpu')
        restored.load_state_dict(state)
        self.assertTrue(restored.state)

    def test_mcts_simulation_step_reads_nothing_back_to_the_host(self):
        # The step a CUDA graph captures: fixed shapes and masked writes only.
        source = inspect.getsource(gpu_mcts._simulate)
        for forbidden in ('bool(', '.item(', '.tolist(', '.nonzero(', '.any()'):
            self.assertNotIn(forbidden, source)
        driver = inspect.getsource(gpu_mcts._run)
        self.assertIn('CHECK_EVERY', driver)  # the only host read, amortized over simulations

    def test_the_fused_network_computes_the_network_it_fuses(self):
        # Every CUDA actor and arena evaluates FusedInferenceNet, not the
        # network the learner trains and exports. Its two cuDNN ops exist only
        # on CUDA, so here they compute what they are defined to: ReLU of
        # conv + bias, plus alpha * z for the residual. A dropped bias or
        # residual, a wrong padding or a swapped weight then shows as another
        # network. Whether a torch release still computes that on the GPU is
        # test_graph_search's check.
        def convolution_relu(x, weight, bias, stride, padding, dilation, groups):
            return torch.relu(torch.nn.functional.conv2d(x, weight, bias, stride, padding, dilation, groups))

        def convolution_add_relu(x, weight, z, alpha, bias, stride, padding, dilation, groups):
            out = torch.nn.functional.conv2d(x, weight, bias, stride, padding, dilation, groups)
            return torch.relu(out + (1.0 if alpha is None else alpha) * z)

        torch.manual_seed(5)
        net = PolicyValueNet(16, 2, 8)
        for module in net.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                # Far from the identity, so a fold that loses one shows.
                module.running_mean.uniform_(-1, 1)
                module.running_var.uniform_(0.5, 2)
                module.weight.data.uniform_(0.5, 1.5)
                module.bias.data.uniform_(-1, 1)
        net.eval()
        board = BoardBatch([6, 4, 10, 5], [7, 4, 10, 9], [4, 3, 5, 4], [True, False, True, False], 'cpu')
        for action in (3, 0, 2, 3):
            board, _outcome = step(board, torch.full((4,), action), check=True)
        rep1 = torch.tensor([True, False, False, True])
        planes, legal = board.planes(rep1, torch.zeros(4, dtype=torch.bool)), board.legal()
        with torch.no_grad(), patch.object(torch, 'cudnn_convolution_relu', convolution_relu), \
                patch.object(torch, 'cudnn_convolution_add_relu', convolution_add_relu):
            # In float32, only the folding's rounding separates the two.
            fused = FusedInferenceNet(net, torch.float32)(planes, legal)
            plain = net(planes, legal)
        for name, got, want in zip(('policy', 'value', 'q'), fused, plain):
            finite = torch.isfinite(want)              # an illegal action is -inf in both
            with self.subTest(head=name):
                self.assertTrue(torch.allclose(got, want, atol=1e-4), float((got - want)[finite].abs().max()))

    def test_ci_and_both_modal_images_install_the_same_pins(self):
        # One file pins what CI tests and what Modal runs; the images used to
        # take whatever torch and numpy were newest on the day they built.
        pins = {}
        for line in (ROOT/'neural/requirements.txt').read_text(encoding='utf-8').splitlines():
            line = line.split('#', 1)[0].strip()
            if line:
                name, version = line.split('==')
                pins[name] = version
        self.assertEqual(set(pins), {'torch', 'numpy', 'onnx'})
        self.assertTrue(all(re.fullmatch(r'\d+(\.\d+)+', version) for version in pins.values()), pins)
        ci = (ROOT/'.github/workflows/ci.yml').read_text(encoding='utf-8')
        job = ci.split('\n  training-regressions:\n', 1)[1].split('\n  native-portability:', 1)[0]
        installs = [line.strip() for line in job.splitlines() if line.strip().startswith('pip install')]
        # torch from the PyTorch CPU index alone, the rest from PyPI alone.
        self.assertEqual(installs, ['pip install --index-url https://download.pytorch.org/whl/cpu '
                                    "\"$(grep '^torch==' neural/requirements.txt)\"",
                                    'pip install -r neural/requirements.txt'])
        calls = []

        class Image:
            def __getattr__(self, name):
                def method(*args, **kwargs):
                    calls.append((name, args, kwargs))
                    return self
                return method

        modal = types.ModuleType('modal')
        modal.App = lambda name: types.SimpleNamespace(function=lambda **options: (lambda fn: fn),
                                                        local_entrypoint=lambda: (lambda fn: fn))
        modal.Volume = types.SimpleNamespace(from_name=lambda *args, **kwargs: object())
        modal.Image = types.SimpleNamespace(debian_slim=lambda **kwargs: Image())
        with patch.dict(sys.modules, {'modal': modal}):
            runpy.run_path(str(ROOT/'neural/modal_app.py'), run_name='image_test')
        installs = [(args, kwargs) for name, args, kwargs in calls if name == 'pip_install_from_requirements']
        self.assertEqual([Path(args[0]) for args, _ in installs], [ROOT/'neural/requirements.txt'] * 2)
        self.assertEqual([kwargs.get('extra_index_url') for _, kwargs in installs],
                         ['https://download.pytorch.org/whl/cpu', None])   # solver image, GPU image
        self.assertFalse([call for call in calls if call[0] == 'pip_install'], 'an unpinned install remains')


if __name__ == '__main__':
    unittest.main()
