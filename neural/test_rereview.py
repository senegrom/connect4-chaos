"""CPU regressions for the cutoff bootstrap, disjoint data and strict replay cap."""
from __future__ import annotations

import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch

from . import build_dataset, distill, gpu_mcts
from .chaos_game import NOT_TERMINAL, empty_state, successors, to_planes
from .data_split import SPLIT_VERSION, state_is_validation, validation_mask
from .gpu_env import ACTIONS, BoardBatch, hash_keys, step
from .gpu_selfplay import all_shapes
from .search_quality import boards_from_planes
from .test_review import shard


def positions(count=500):
    rng = random.Random(86420)
    state = empty_state(4, 5)
    found = []
    while len(found) < count:
        edges = [e for e in successors(state, 4, True) if e.terminal == NOT_TERMINAL]
        if not edges or state.pieces > 16:
            state = empty_state(4, 5)
            continue
        state = rng.choice(edges).child
        found.append(state)
    return found


def data(states):
    result = shard([(s.rows, s.columns, 4, True) for s in states])
    result['planes'] = (torch.tensor([to_planes(s, 4, True) for s in states]) * 10).round().to(torch.uint8)
    return result


class RereviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.states = positions()

    def test_scalar_batch_mirrored_and_repetition_share_partition(self):
        planes = data(self.states)['planes']
        expected = torch.tensor([state_is_validation(s, 4, True) for s in self.states])
        self.assertTrue(bool(expected.any()) and bool((~expected).any()))
        self.assertTrue(torch.equal(validation_mask(planes), expected))
        with self.assertRaisesRegex(ValueError, 'uint8'):
            validation_mask(planes.float() / 10)
        zeros = torch.zeros(len(planes), 13)
        mirrored, *_ = distill.mirror_batch(planes.float() / 10, zeros, zeros, zeros)
        mirrored[:, 5:] = 1
        self.assertTrue(torch.equal(validation_mask((mirrored * 10).round().to(torch.uint8)), expected))
        # A known encoding pins the partition across Python processes/platforms.
        self.assertFalse(state_is_validation(empty_state(5, 5), 4, False))

    def test_the_mirror_moves_every_target_with_its_action(self):
        # load_batch mirrors every second batch, so each action's policy,
        # legality and Q target must move with it: a drop to the mirrored
        # column, each rotation to the other one, the flip to itself. The test
        # above mirrors all-zero targets, which no permutation can get wrong.
        generator = torch.Generator().manual_seed(7)
        shapes = all_shapes()
        picks = [shapes[i] for i in torch.randint(len(shapes), (300,), generator=generator).tolist()]
        board = BoardBatch(*map(list, zip(*picks)), 'cpu')
        snapshots = []
        for _ in range(12):
            # Random legal moves, a drop three times as likely as a transform.
            weights = board.legal().float()
            weights[:, 10:] *= 0.3
            child, outcome = step(board, torch.multinomial(weights, 1, generator=generator).squeeze(1))
            board = child.select((outcome == NOT_TERMINAL).nonzero().squeeze(1))
            none = torch.zeros(len(board), dtype=torch.bool)
            snapshots.append(board.planes(none, none))
        planes = torch.cat(snapshots)
        board = boards_from_planes(planes, 'cpu')
        legal = board.legal()
        # Each action's targets carry its own number, so the permutation reads off.
        numbered = torch.arange(ACTIONS).expand(len(planes), ACTIONS)
        m_planes, m_legal, m_policy, m_q = distill.mirror_batch(planes, legal, numbered.float(), numbered)
        mirrored = boards_from_planes(m_planes, 'cpu')
        self.assertTrue(torch.equal(m_legal, mirrored.legal()))
        self.assertTrue(torch.equal(m_q, m_policy.long()))
        for action in range(ACTIONS):
            with self.subTest(action=action):
                rows = legal[:, action].nonzero().squeeze(1)
                moved = (m_policy[rows] == action).float().argmax(dim=1)
                child, outcome = step(board.select(rows), torch.full((len(rows),), action))
                m_child, m_outcome = step(mirrored.select(rows), moved)
                self.assertTrue(torch.equal(outcome, m_outcome))
                # The mirrored move leads to the mirror image of the child.
                none = torch.zeros(len(rows), dtype=torch.bool)
                back, *_ = distill.mirror_batch(m_child.planes(none, none), m_legal[rows],
                                                m_policy[rows], m_q[rows])
                same = (back == child.planes(none, none)).flatten(1).all(dim=1)
                self.assertTrue(bool(same[outcome == NOT_TERMINAL].all()))
        # Over a thousand positions can rotate, so rotations left unswapped show.
        self.assertGreater(int(legal[:, ACTIONS - 1].sum()), 1000)

    def test_builder_and_appends_use_disjoint_positions(self):
        pool = self.states
        class Table:
            def __init__(self, *_args, **_kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *_exc): pass
            def validate(self): pass
            def sample_state(self, rng): return rng.choice(pool), 0
            def edge_value_for_mover(self, _edge): return 0
        with tempfile.TemporaryDirectory() as temp, patch.object(build_dataset, 'PairTable', Table), \
                patch.object(build_dataset, 'SHARD', 64):
            root = Path(temp)
            build_dataset.build(root, 128, 'fixture:4:5:4:chaos')
            build_dataset.build(root, 64, 'fixture:4:5:4:chaos', start_index=2)
            shards = [torch.load(root/f'4x5c4chaos-{index:04d}.pt', weights_only=True) for index in range(3)]
            for index, saved in enumerate(shards):
                self.assertEqual(saved['split_version'], SPLIT_VERSION)
                self.assertEqual(saved['split'], 'validation' if index == 0 else 'train')
                self.assertTrue(bool((validation_mask(saved['planes']) == (index == 0)).all()))
            self.assertFalse(torch.equal(shards[1]['planes'], shards[2]['planes']), 'each shard draws its own rows')
            # A shard is kept whole or refused: this call wants one row of it.
            with self.assertRaisesRegex(SystemExit, 'already exists with 64 rows, not 1'):
                build_dataset.build(root, 1, 'fixture:4:5:4:chaos')

            # Modal starts a preempted call again from the top, and it used to
            # refuse its own finished shards for ever.
            again = root / 'again'
            again.mkdir()
            save, saves = torch.save, []

            def interrupted(*args):
                saves.append(args)
                if len(saves) == 2:
                    raise KeyboardInterrupt
                return save(*args)
            with patch.object(torch, 'save', interrupted), self.assertRaises(KeyboardInterrupt):
                build_dataset.build(again, 192, 'fixture:4:5:4:chaos')
            self.assertEqual([path.name for path in again.glob('*.pt')], ['4x5c4chaos-0000.pt'])
            with patch.object(torch, 'save', side_effect=save) as written:
                build_dataset.build(again, 192, 'fixture:4:5:4:chaos')
            self.assertEqual(written.call_count, 2, 'the finished shard is not drawn again')
            for index, whole in enumerate(shards):
                resumed = torch.load(again/f'4x5c4chaos-{index:04d}.pt', weights_only=True)
                for key in ('planes', 'legal', 'policy', 'wdl', 'q'):
                    self.assertTrue(torch.equal(resumed[key], whole[key]), (index, key))

    def test_replay_cap_samples_the_cut_shard_across_its_plies(self):
        # Self-play shards are ply-major (row i here is ply i // 4 of four
        # games), and the cap used to keep the tail: the last plies alone.
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ,
                DISTILL_HOLDOUT_CONFIGS='', DISTILL_REPLAY_WINDOW='10'):
            root = Path(temp)
            replay = shard([(5, 5, 4, False)] * 100, True)
            replay['wdl'] = torch.arange(100)
            replay['policy'][:, 0] = torch.arange(100)
            replay['q'][:, 0] = torch.arange(100)
            replay['legal'][:, 0] = torch.arange(100) % 2 == 0
            # Repetition flags do not affect the partition.
            replay['planes'][:, 5, 0, 0] = torch.arange(100)
            torch.save(replay, root/'gpu-sp-new.pt')
            picked = []
            for seed in (5, 5, 6):
                # Tiny chunks make the sample span several of them.
                with patch.object(distill, 'SPLIT_CHUNK', 8):
                    train, held = distill.load_shards(root, seed=seed)
                self.assertFalse(held)
                rows = torch.cat([s['wdl'] for s in train]).tolist()
                self.assertEqual(len(rows), 10)
                self.assertEqual(len(set(rows)), 10)
                for s in train:
                    self.assertTrue(torch.equal(s['policy'][:, 0].long(), s['wdl']))
                    self.assertTrue(torch.equal(s['q'][:, 0], s['wdl']))
                    self.assertTrue(torch.equal(s['legal'][:, 0], s['wdl'] % 2 == 0))
                    self.assertTrue(torch.equal(s['planes'][:, 5, 0, 0].long(), s['wdl']))
                picked.append(rows)
            self.assertEqual(picked[0], picked[1], 'the same seed keeps the same rows')
            self.assertNotEqual(picked[0], picked[2], 'another seed keeps other rows')
            self.assertTrue(any(row < 50 for row in picked[0]), 'the early plies are represented')

    def test_cut_shard_sample_is_uniform_and_unseeded_caps_keep_the_head(self):
        replay = shard([(5, 5, 4, False)] * 40, True)
        replay['wdl'] = torch.arange(40)
        replay['validation'] = torch.zeros(40, dtype=torch.bool)
        counts = torch.zeros(40)
        with patch.object(distill, 'SPLIT_CHUNK', 8):
            for seed in range(400):
                rows = torch.cat([c['wdl'] for c in distill.filtered_chunks(replay, [], limit=10, seed=seed, tested=[])])
                self.assertEqual(len(set(rows.tolist())), 10)
                counts[rows] += 1
            # Validation reads keep taking the first rows, in order.
            head = torch.cat([c['wdl'] for c in distill.filtered_chunks(replay, [], limit=10, tested=[])])
        # 400 draws of 10 of 40 rows keep each row 100 times in expectation.
        self.assertGreater(float(counts.min()), 60)
        self.assertLess(float(counts.max()), 140)
        self.assertEqual(head.tolist(), list(range(10)))
        with self.assertRaisesRegex(ValueError, 'boards that have an exact test set'):
            list(distill.filtered_chunks(replay, []))

    def test_replay_window_is_applied_after_filtering_and_across_files(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ,
                DISTILL_HOLDOUT_CONFIGS='6x6c4classic', DISTILL_REPLAY_WINDOW='7'):
            root = Path(temp)
            for index in range(3):
                file = root/f'gpu-sp-{index}.pt'
                torch.save(shard([(5,5,4,False)] * 5 + [(6,6,4,False)] * 20, True), file)
                os.utime(file, (index + 1, index + 1))
            train, _ = distill.load_shards(root)
            self.assertEqual(sum(len(s['planes']) for s in train), 7)
            self.assertEqual({s['mtime'] for s in train}, {2, 3})
            with patch.dict(os.environ, DISTILL_REPLAY_WINDOW='0'):
                with self.assertRaisesRegex(ValueError, 'No training positions'):
                    distill.load_shards(root)
            with patch.dict(os.environ, DISTILL_REPLAY_WINDOW='-1'):
                with self.assertRaisesRegex(ValueError, 'non-negative'):
                    distill.load_shards(root)

    def test_missing_or_blank_shard_directories_fail_instead_of_globbing_nothing(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ,
                DISTILL_HOLDOUT_CONFIGS='', DISTILL_REPLAY_WINDOW='10'):
            root = Path(temp)
            torch.save(shard([(5, 5, 4, False)] * 3, True), root/'gpu-sp-1.pt')
            with self.assertRaisesRegex(FileNotFoundError, 'datasets-v3'):
                distill.load_shards(f'{root/"datasets-v3"};{root}')
            for spec in (f'{root};', f';{root}', ' '):
                with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, 'empty shard directory'):
                    distill.load_shards(spec)

    def test_production_depth_cutoff_bootstraps_without_extra_inference(self):
        self.check_cutoff(gpu_mcts.MAX_DEPTH)

    def test_odd_cutoff_and_other_games_terminal_values_are_preserved(self):
        self.check_cutoff(7, mixed=True)

    def check_cutoff(self, depth, mixed=False):
        rng = random.Random(271828)
        state = empty_state(10, 10)
        actions = []
        for _ in range(depth + 1):
            edge = rng.choice([e for e in successors(state, 5, False) if e.terminal == NOT_TERMINAL])
            actions.append(int(edge.action.removeprefix('drop')))
            state = edge.child
        calls = []
        def evaluator(_net, planes, legal):
            pieces = planes[:, :2].sum((1,2,3)).long()
            selected = torch.tensor([actions[int(n)] if i == 0 else 3 for i, n in enumerate(pieces)])
            calls.append(len(planes))
            logits = torch.full((len(planes), ACTIONS), -30.0)
            logits[torch.arange(len(planes)), selected] = 30.0
            wdl = torch.tensor([[-30.0, -30.0, 30.0]]).expand(len(planes), -1)
            q = torch.full((len(planes), ACTIONS, 3), -30.0); q[:, :, 0] = 30.0
            return logits, wdl, q
        board = BoardBatch([10, 6] if mixed else [10], [10, 7] if mixed else [10],
                           [5, 4] if mixed else [5], [False] * (2 if mixed else 1), 'cpu')
        if mixed:
            tactic = BoardBatch([6], [7], [4], [False], 'cpu')
            for col in (0,6,1,5,2,4):
                tactic, outcome = step(tactic, torch.tensor([col]))
                self.assertEqual(int(outcome[0]), NOT_TERMINAL)
            for field in ('mover','opponent','heights','pieces'):
                getattr(board, field)[1] = getattr(tactic, field)[0]
        zeros = torch.zeros(len(board), dtype=torch.bool)
        keys = hash_keys('cpu', generator=torch.Generator().manual_seed(73))
        with patch.object(gpu_mcts, 'MAX_DEPTH', depth):
            forest = gpu_mcts.search_tree(None, evaluator, board, zeros, zeros, depth + 1, False, keys=keys)
        node = 0
        for level in range(depth - 1):
            node = int(forest.child[0, node, actions[level]])
            self.assertGreaterEqual(node, 0)
        edge = (0, node, actions[depth - 1])
        self.assertEqual(float(forest.visits[edge]), 2)
        self.assertEqual(float(forest.value_sum[edge]), -2)
        # The sync-free step evaluates the network on every simulation and
        # discards the result for rows that did not expand: root, one per
        # expanding simulation, and one masked call for the cut-off simulation.
        self.assertEqual(len(calls), depth + 2)
        self.assertEqual(float(forest.visits[0,0].sum()), depth + 1)
        if mixed:
            self.assertEqual(int(forest.edge_terminal[1,0,3]), 1)
            self.assertEqual(float(forest.value_sum[1,0,3]), float(forest.visits[1,0,3]))


if __name__ == '__main__': unittest.main()
