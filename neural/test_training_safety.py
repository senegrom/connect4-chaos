"""Real CPU-training regressions for ancestry and optimizer recovery."""
from __future__ import annotations

import copy
from contextlib import redirect_stdout
import io
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from . import distill
from .model import PolicyValueNet
from .data_split import SPLIT_VERSION
from .training_provenance import training_provenance
from .optimizer_recovery import checked_adamw_state, require_finite_model, restore_optimizer


def shard(rows=5, cols=5, connect=4):
    planes = torch.zeros(4, 7, 10, 10, dtype=torch.uint8)       # scaled by 10
    planes[:, 2, :rows, :cols] = 10
    planes[:, 3] = connect
    legal = torch.zeros(4, 13, dtype=torch.bool)
    legal[:, :cols] = True
    return dict(planes=planes, legal=legal, policy=legal.float() / cols,
                wdl=torch.ones(4, dtype=torch.long), q=torch.ones(4, 13, dtype=torch.long),
                config=(rows, cols, connect))


class TrainingSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def train(self, root, name, *, parent=None, holdouts="", sidecar=None, reset=False,
              data=None, held=(), corrupt_step=False, steps=2, extra_env=None, rates=None):
        output = root / name
        args = ["distill", "fixture", str(output), str(steps), "2"]
        env = dict(DISTILL_INIT=str(parent) if parent else "",
                   DISTILL_INIT_OPT=str(sidecar) if sidecar else "",
                   DISTILL_HOLDOUT_CONFIGS=holdouts, DISTILL_LR="0.001",
                   DISTILL_RESET_OPTIMIZER="1" if reset else "0",
                   DISTILL_PROFILE_STEPS="0", DISTILL_PERSIST_OPTIMIZER="1")
        env.update(extra_env or {})
        # The cleared environment must keep a hidden GPU hidden: a CUDA
        # initialisation inside would otherwise see every card, and torch
        # keeps that device count for the rest of the process.
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            env.setdefault("CUDA_VISIBLE_DEVICES", os.environ["CUDA_VISIBLE_DEVICES"])
        log = io.StringIO()
        step = torch.optim.AdamW.step

        def update(optimizer, *args, **kwargs):
            if rates is not None:
                rates.append(float(optimizer.param_groups[0]["lr"]))
            result = step(optimizer, *args, **kwargs)
            if corrupt_step:
                with torch.no_grad():
                    optimizer.param_groups[0]["params"][0].fill_(float("nan"))
            return result

        with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", args), \
                patch.object(torch.cuda, "is_available", return_value=False), \
                patch.object(distill, "PolicyValueNet", side_effect=lambda *arch:
                             PolicyValueNet(*(arch or (4, 1, 4)))), \
                patch.object(distill, "load_shards",
                             return_value=([copy.deepcopy(data or shard())], copy.deepcopy(list(held)))), \
                patch.object(torch.optim.AdamW, "step", update), redirect_stdout(log):
            distill.main()
        checkpoint = torch.load(output / "distilled.pt", weights_only=True)
        require_finite_model(checkpoint["model"])
        return checkpoint, log.getvalue()

    def test_scratch_and_clean_warmstart_preserve_only_lifetime_exclusions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first, _ = self.train(root, "first", holdouts="4x6c4chaos,4x4c3classic")
            parent = root / "first/distilled.pt"
            second, _ = self.train(root, "second", parent=parent,
                                  holdouts="6x4c4chaos,4x4c3classic,8x8c5classic")
            self.assertEqual(second["data_split_version"], SPLIT_VERSION)
            self.assertEqual(second["holdout_configs"], first["holdout_configs"])
            self.assertIn("8x8c5classic", second["training_provenance"]["run_holdout_configs"])
            dropped, _ = self.train(root, "dropped", parent=parent)
            self.assertEqual(dropped["holdout_configs"], "")
            again, _ = self.train(root, "again", parent=root / "dropped/distilled.pt",
                                 holdouts="4x4c3classic")
            self.assertEqual(again["holdout_configs"], "")

    def test_previously_trained_board_cannot_become_a_lifetime_holdout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            parent, _ = self.train(root, "parent", data=shard(4, 4, 3))
            child, _ = self.train(root, "child", parent=root / "parent/distilled.pt",
                                 holdouts="4x4c3classic", data=shard(5, 5, 4))
            self.assertEqual(child["holdout_configs"], "")
            self.assertEqual(child["training_provenance"]["run_holdout_configs"], "4x4c3classic")
            self.assertFalse(torch.equal(parent["model"]["stem.0.weight"], child["model"]["stem.0.weight"]))

    def test_legacy_unknown_and_unsupported_lineages_never_gain_clean_claims(self):
        variants = [{}, {"data_split_version": SPLIT_VERSION, "holdout_configs": "4x4c3classic"},
                    {"data_split_version": "future", "holdout_configs": "4x4c3classic"},
                    {**training_provenance(None, "4x4c3classic"), "data_split_version": "future"}]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for index, metadata in enumerate(variants):
                with self.subTest(metadata=metadata):
                    path = root / f"legacy-{index}.pt"
                    torch.save(dict(model=PolicyValueNet(4, 1, 4).state_dict(), arch=(4, 1, 4), **metadata), path)
                    child, log = self.train(root, f"child-{index}", parent=path, holdouts="4x4c3classic")
                    self.assertEqual(child["data_split_version"], "")
                    self.assertEqual(child["holdout_configs"], "")
                    self.assertEqual(child["training_provenance"]["status"], "unknown")
                    self.assertIn("validation provenance: unknown", log)
                    grandchild = training_provenance(child, "4x4c3classic")
                    self.assertEqual(grandchild["training_provenance"]["status"], "unknown")

    def test_valid_optimizer_restores_moments_and_current_execution_settings(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.train(root, "parent")
            sidecar = root / "parent/optimizer.pt"
            saved = torch.load(sidecar, weights_only=True)
            # A sidecar from a GPU host must not force CPU capture/fused options.
            saved["optimizer"]["param_groups"][0].update(capturable=True, fused=True)
            torch.save(saved, sidecar)
            result, log = self.train(root, "child", parent=root / "parent/distilled.pt", sidecar=sidecar)
            self.assertIn("optimizer moments restored", log)
            state = torch.load(root / "child/optimizer.pt", weights_only=True)["optimizer"]
            self.assertEqual(float(next(iter(state["state"].values()))["step"]), 4)
            self.assertFalse(state["param_groups"][0]["capturable"])
            self.assertIsNotNone(result)

    def test_invalid_sidecars_are_discarded_before_real_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.train(root, "parent")
            parent = root / "parent/distilled.pt"
            baseline, _ = self.train(root, "baseline", parent=parent)
            valid = torch.load(root / "parent/optimizer.pt", weights_only=True)
            variants = {"missing": {}, "format": dict(valid, format=99)}
            for field in ("exp_avg", "exp_avg_sq", "step"):
                for value in (float("nan"), float("inf")):
                    bad = copy.deepcopy(valid)
                    next(iter(bad["optimizer"]["state"].values()))[field].fill_(value)
                    variants[f"{field}-{value}"] = bad
            bad = copy.deepcopy(valid)
            next(iter(bad["optimizer"]["state"].values()))["exp_avg"] = torch.zeros(1)
            variants["shape"] = bad
            bad = copy.deepcopy(valid)
            del next(iter(bad["optimizer"]["state"].values()))["exp_avg_sq"]
            variants["missing-moment"] = bad
            bad = copy.deepcopy(valid)
            next(iter(bad["optimizer"]["state"].values()))["exp_avg_sq"].fill_(-1)
            variants["negative-variance"] = bad
            bad = copy.deepcopy(valid)
            bad["optimizer"]["param_groups"][0]["eps"] = float("nan")
            variants["nan-hyperparameter"] = bad
            for name, payload in variants.items():
                with self.subTest(name=name):
                    path = root / f"{name}.opt"
                    torch.save(payload, path)
                    child, log = self.train(root, name, parent=parent, sidecar=path)
                    self.assertIn("optimizer sidecar ignored", log)
                    for key in baseline["model"]:
                        self.assertTrue(torch.equal(baseline["model"][key], child["model"][key]), key)
            path = root / "truncated.opt"
            path.write_bytes(b"not a torch checkpoint")
            _, log = self.train(root, "truncated", parent=parent, sidecar=path)
            self.assertIn("optimizer sidecar ignored", log)

    def test_other_width_state_is_rejected_despite_same_parameter_list_length(self):
        net = PolicyValueNet(8, 1, 4)
        optimizer = distill.create_optimizer(net, 0.001, "cpu")
        sum(parameter.square().sum() for parameter in net.parameters()).backward()
        optimizer.step()
        small = distill.create_optimizer(PolicyValueNet(4, 1, 4), 0.001, "cpu")
        self.assertEqual(len(optimizer.param_groups[0]["params"]), len(small.param_groups[0]["params"]))
        with self.assertRaisesRegex(ValueError, "shape/dtype"):
            checked_adamw_state(small, optimizer.state_dict())

    def test_a_partially_failed_load_cannot_leak_state(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.train(root, "parent")
            made = []
            def factory():
                optimizer = distill.create_optimizer(PolicyValueNet(4, 1, 4), 0.001, "cpu")
                made.append(optimizer)
                return optimizer
            original = torch.optim.AdamW.load_state_dict
            def fail_after_load(optimizer, state):
                original(optimizer, state)
                raise RuntimeError("post-load failure")
            with patch.object(torch.optim.AdamW, "load_state_dict", fail_after_load):
                result = restore_optimizer(factory, root / "parent/optimizer.pt", log=lambda *a, **k: None)
            self.assertEqual(len(made), 2)
            self.assertIs(result, made[-1])
            self.assertTrue(made[0].state)
            self.assertFalse(result.state)

    def test_reset_skips_sidecar_and_nonfinite_weights_never_replace_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.train(root, "parent")
            _, log = self.train(root, "reset", parent=root / "parent/distilled.pt",
                                sidecar=root / "missing.opt", reset=True)
            self.assertNotIn("sidecar", log)
            output = root / "blocked"
            output.mkdir()
            checkpoint = output / "distilled.pt"
            checkpoint.write_bytes(b"previous completed model")
            with self.assertRaisesRegex(ValueError, "Non-finite model"):
                self.train(root, "blocked", parent=root / "parent/distilled.pt", corrupt_step=True, steps=1)
            self.assertEqual(checkpoint.read_bytes(), b"previous completed model")
            self.assertFalse((output / "optimizer.pt").exists())
            self.assertFalse(list(output.glob("*.partial")))

    def test_a_warm_start_without_optimizer_moments_warms_its_learning_rate_up(self):
        # The first generation after an ONNX import has weights but no AdamW
        # moments: full-size steps from the first batch would knock it about.
        cosine = [0.0005 * (1 + math.cos(math.pi * (step - 1) / 10)) for step in range(1, 11)]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.train(root, "parent")
            parent, sidecar = root / "parent/distilled.pt", root / "parent/optimizer.pt"
            runs = {"fresh": dict(parent=parent), "resumed": dict(parent=parent, sidecar=sidecar),
                    "scratch": {}, "off": dict(parent=parent, extra_env={"DISTILL_WARMUP_STEPS": "0"}),
                    "explicit": dict(parent=parent, sidecar=sidecar, extra_env={"DISTILL_WARMUP_STEPS": "5"})}
            seen = {}
            for name, options in runs.items():
                rates = []
                _, log = self.train(root, name, steps=10, rates=rates, **options)
                seen[name] = (rates, log)
        warmups = {"fresh": 2, "resumed": 0, "scratch": 0, "off": 0, "explicit": 5}   # 2 = a fifth of 10 steps
        # The line gave "no optimizer moments to resume" as its reason even
        # when the override set it after the moments were restored.
        reasons = {"fresh": "no optimizer moments to resume", "explicit": "set by DISTILL_WARMUP_STEPS"}
        for name, warmup in warmups.items():
            rates, log = seen[name]
            expected = [rate * min(1.0, step / warmup) if warmup else rate
                        for step, rate in enumerate(cosine, start=1)]
            with self.subTest(run=name):
                for got, want in zip(rates, expected, strict=True):
                    self.assertAlmostEqual(got, want, places=12)
                self.assertEqual(f"warm-up over {warmup} steps" in log, bool(warmup))
                if warmup:
                    self.assertIn(f"warm-up over {warmup} steps: {reasons[name]}\n", log)
        self.assertIn("optimizer moments restored", seen["explicit"][1])
        self.assertEqual(distill.warmup_length(6000, warm_start=True, resumed=False, environ={}),
                         (1000, "no optimizer moments to resume"))
        self.assertEqual(distill.warmup_length(6000, warm_start=True, resumed=True, environ={}), (0, None))
        with self.assertRaises(ValueError):
            distill.warmup_length(10, warm_start=True, resumed=False, environ={"DISTILL_WARMUP_STEPS": "-1"})

    def test_the_header_counts_held_out_boards_and_positions(self):
        # It printed the number of chunks of SPLIT_CHUNK rows the loader cut
        # the held-out shards into, seven for each 25,000-row shard. Two
        # chunks of one board here; the Chaos and classic 4x4 boards share a
        # config, and only the planes tell them apart.
        chaos = shard(4, 4, 3)
        chaos["planes"][:, 4] = 10
        with tempfile.TemporaryDirectory() as temp:
            _, log = self.train(Path(temp), "held", held=[shard(), shard(), shard(4, 4, 3), chaos])
        self.assertIn("held-out boards: 3 (16 positions)", log)
        self.assertEqual(sorted(line.split("]")[0] for line in log.splitlines() if line.startswith("[held ")),
                         ["[held 4x4 c3 chaos", "[held 4x4 c3 classic", "[held 5x5 c4 classic"])

    def test_replay_only_training_needs_an_explicit_opt_in(self):
        # Exact rows are the Q head's only supervision; without them a run
        # used to train and publish with a Q loss of exactly zero.
        replay = dict(shard(), source="selfplay", q_default=3)
        del replay["q"]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError, "no exact-table training rows"):
                self.train(root, "refused", data=replay)
            self.assertFalse((root / "refused" / "distilled.pt").exists())
            checkpoint, log = self.train(root, "allowed", data=replay,
                                         extra_env={"DISTILL_ALLOW_NO_EXACT": "1"})
            self.assertIn("exact 0, replay 4", log)
            self.assertIn("q 0.0000", log)

    def test_the_root_value_term_pulls_the_value_head_towards_the_search(self):
        # The resume recipe also trains the value head's win minus loss
        # towards each self-play row's search value (-RootValueWeight 0.5).
        # Every row here is a draw by its outcome and worth 0.9 to its mover
        # by the search, so against the same run without the term, only the
        # term moves the value; taken with the wrong sign it pulls towards a loss.
        replay = dict(shard(), source="selfplay", q_default=3,
                      root_value=torch.full((4,), 0.9, dtype=torch.float16))
        del replay["q"]
        expectation = {}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            torch.manual_seed(3)
            torch.save({"model": PolicyValueNet(4, 1, 4).state_dict(), "arch": (4, 1, 4)}, root / "parent.pt")
            for weight in ("0", "20"):
                checkpoint, _log = self.train(root, f"weight-{weight}", parent=root / "parent.pt", data=replay,
                                              steps=30, extra_env={"DISTILL_ALLOW_NO_EXACT": "1",
                                                                   "DISTILL_ROOT_VALUE_WEIGHT": weight})
                net = PolicyValueNet(4, 1, 4)
                net.load_state_dict(checkpoint["model"])
                with torch.no_grad():
                    _logits, values, _q = net.eval()(replay["planes"].float() / 10, replay["legal"])
                probabilities = torch.softmax(values[0], dim=0)
                expectation[weight] = float(probabilities[2] - probabilities[0])
        self.assertGreater(expectation["20"], expectation["0"] + 0.1, expectation)

    def test_search_values_teach_the_q_head_on_boards_without_exact_rows(self):
        # Self-play has no exact value for any move, so these boards never
        # taught the Q head, which seeds the search of every one of them. The
        # value the search found for a move does, by its visits, with the sign
        # of the player to move, and moving with its column when the learner
        # mirrors the board.
        data = shard()
        data["planes"][:, 0, 2:5, 1] = 10                                  # own pieces in column 1,
        data["planes"][:, 1, 2:5, 3] = 10                                  # the opponent's in column 3
        values, visits = torch.zeros(4, 13, dtype=torch.float16), torch.zeros(4, 13, dtype=torch.uint8)
        values[:, 1], visits[:, 1] = 0.9, 20
        values[:, 3], visits[:, 3] = -0.9, 20
        values[:, 2] = 0.9                                                 # recorded, but never tried
        replay = dict(data, source="selfplay", q_default=3, action_value=values, visits=visits)
        del replay["q"]
        expected = {}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            torch.manual_seed(3)
            torch.save({"model": PolicyValueNet(4, 1, 4).state_dict(), "arch": (4, 1, 4)}, root / "parent.pt")
            for weight in ("0", "20"):
                checkpoint, log = self.train(root, f"weight-{weight}", parent=root / "parent.pt", data=replay,
                                             steps=150, extra_env={"DISTILL_ALLOW_NO_EXACT": "1", "DISTILL_LR": "0.01",
                                                                   "DISTILL_ACTION_VALUE_WEIGHT": weight})
                self.assertIn("q 0.0000", log)
                net = PolicyValueNet(4, 1, 4)
                net.load_state_dict(checkpoint["model"])
                planes, legal = replay["planes"][:1].float() / 10, replay["legal"][:1]
                mirrored, _ = distill.mirror_batch(planes, legal)
                with torch.no_grad():
                    q = torch.softmax(net.eval()(torch.cat([planes, mirrored]), legal.expand(2, -1))[2], dim=2)
                expected[weight] = (q[:, :, 2] - q[:, :, 0])
            # A value without a visit is no value: it adds nothing to the loss.
            untried = dict(replay, action_value=torch.full_like(values, 0.9), visits=torch.zeros_like(visits))
            _checkpoint, log = self.train(root, "untried", parent=root / "parent.pt", data=untried, steps=3,
                                          extra_env={"DISTILL_ALLOW_NO_EXACT": "1", "DISTILL_ACTION_VALUE_WEIGHT": "20"})
            self.assertIn("actions 0.0000", log)
        for row, (good, bad) in enumerate(((1, 3), (3, 1))):               # as recorded, then mirrored
            self.assertGreater(float(expected["20"][row, good]), float(expected["20"][row, bad]) + 0.5, expected)
            self.assertLess(abs(float(expected["0"][row, good] - expected["0"][row, bad])), 0.3, expected)

    def test_bad_model_buffers_are_checked_before_serialization(self):
        state = PolicyValueNet(4, 1, 4).state_dict()
        state["stem.1.running_var"].fill_(float("inf"))
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "running_var"):
                distill.save_checkpoint({"model": state}, Path(temp) / "model.pt")
            self.assertEqual(list(Path(temp).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
