"""The bodies of the container functions that build tables and exact shards, play
and measure: the command each one runs, and its dealings with the Volume. A
container sees what others wrote there only after a reload, and what it writes
itself is kept only by a commit. No Modal, no network and no GPU."""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .test_support import container_paths, function
from .training_config import DEFAULT_SIMS, validate_mode, validate_selfplay

APP = Path(__file__).with_name("modal_app.py")


class ContainerFunctionTests(unittest.TestCase):
    def container(self, name, *, results=(), helpers=(), on_run=None):
        """The function `name`, with a Volume and a subprocess that note what
        happens to them, in order, in self.events. `results` are the
        subprocesses' exit codes and outputs, 0 and nothing by default."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tables = self.root / "tables"
        self.tables.mkdir()
        self.events = []
        left = list(results)

        def run(command, **options):
            self.events.append(command)
            self.options = options
            if on_run:
                on_run(command)
            code, out = left.pop(0) if left else (0, "")
            return subprocess.CompletedProcess(command, code, out, "its last words")

        volume = SimpleNamespace(reload=lambda: self.events.append("reload"), commit=lambda: self.events.append("commit"))
        namespace = dict(TABLES=str(self.tables), tables=volume, os=os, time=time, json=json,
                         subprocess=SimpleNamespace(run=run, PIPE=subprocess.PIPE),
                         Path=container_paths(self.root, ("/tmp/selfplay-",)), validate_selfplay=validate_selfplay,
                         validate_mode=validate_mode, DEFAULT_SIMS=DEFAULT_SIMS)
        for helper in helpers:
            function(APP, helper, namespace)
        return function(APP, name, namespace)

    def test_a_solve_runs_the_solver_as_asked_and_keeps_its_tables(self):
        noise = 'progress\n{"rootValue": 1, "states": 7}\n'
        for name, threads in (("solve_8", "8"), ("solve_32", "32")):
            with self.subTest(name):
                solve = self.container(name, results=[(0, noise)], helpers=("_solver_args", "_run_solver"))
                result = solve(5, 7, 4, "classic", 3, "classic-5x7-c4")
                out = f"{self.tables}/classic-5x7-c4"
                self.assertEqual(self.events, [
                    ["/opt/chaos-paired", "--rows", "5", "--columns", "7", "--connect", "4", "--threads", threads,
                     "--verbose", "--output", out, "--classic", "--discover-through", "3"], "commit"])
                self.assertEqual((result["exit"], result["summary"]), (0, {"rootValue": 1, "states": 7}))
                self.assertTrue((Path(out) / "solver.log").exists())
        solve = self.container("solve_8", results=[(1, "")], helpers=("_solver_args", "_run_solver"))
        result = solve(4, 5, 3, "chaos", -1, "chaos-4x5-c3")
        # Tables a failed solve finished are kept: the next one resumes from them.
        self.assertEqual(self.events[0][-2:], ["--output", f"{self.tables}/chaos-4x5-c3"])
        self.assertEqual((self.events[1:], result["exit"], result["summary"]), (["commit"], 1, None))

    def test_exact_shards_are_drawn_from_the_table_named(self):
        dataset = self.container("dataset", results=[(0, "dataset complete")])
        result = dataset("chaos-5x7-c4", 5, 7, 4, "chaos", 150_000, "exact/v9", start_index=6)
        self.assertEqual(self.events, [
            "reload", ["python", "-m", "neural.build_dataset", f"{self.tables}/exact/v9", "150000",
                       f"{self.tables}/chaos-5x7-c4:5:7:4:chaos"], "commit"])
        self.assertEqual((self.options["cwd"], self.options["env"]["DATASET_START_INDEX"]), ("/repo", "6"))
        self.assertEqual((result["exit"], result["out"], result["err"]), (0, "dataset complete", "its last words"))
        # An interrupted call left whole shards, which the next one goes on from.
        self.container("dataset", results=[(1, "")])("chaos-5x7-c4", 5, 7, 4, "chaos", 1, "exact/v9")
        self.assertEqual(self.events[-1], "commit")

    def test_prepare_builds_the_sidecars_before_the_shards_that_read_them(self):
        arguments = ("chaos-5x7-c4", 5, 7, 4, "chaos", 150_000, "exact/v9")
        sidecars = lambda: ["python", "/repo/scripts/build-pair-rank-sidecars.py", f"{self.tables}/chaos-5x7-c4"]
        result = self.container("prepare")(*arguments)
        self.assertEqual(self.events, [
            "reload", sidecars(), "commit",
            ["python", "-m", "neural.build_dataset", f"{self.tables}/exact/v9", "150000",
             f"{self.tables}/chaos-5x7-c4:5:7:4:chaos"], "commit"])
        self.assertEqual((result["exit"], result["stage"]), (0, "dataset"))
        result = self.container("prepare", results=[(2, "")])(*arguments)
        self.assertEqual(self.events, ["reload", sidecars()], "no shards are drawn without sidecars")
        self.assertEqual((result["exit"], result["stage"], result["err"]), (2, "sidecars", "its last words"))

    def test_an_actor_publishes_its_shard_whole(self):
        def play(command):
            Path(command[4], "gpu-sp-3-1.pt").write_bytes(b"a finished shard")

        actor = self.container("selfplay_gpu", results=[(0, "gpu: H100\nself-play: 8 games, 90 positions")], on_run=play)
        opened, real = [], gzip.open
        with patch.object(gzip, "open", side_effect=lambda path, *rest, **options: opened.append(path) or real(path, *rest, **options)):
            result = actor("a.pt", 8, "6x7c4chaos", 3, out_subdir="replay-x")
        # Reloaded first: the checkpoint may be newer than the container.
        self.assertEqual([event if isinstance(event, str) else event[2:4] for event in self.events],
                         ["reload", ["neural.gpu_selfplay", f"{self.tables}/models/a.pt"], "commit"])
        published = self.tables / "replay-x" / "gpu-sp-3-1.pt.gz"
        self.assertEqual(gzip.decompress(published.read_bytes()), b"a finished shard")
        # The learner lists the directory at any time: a shard is written
        # under another name and appears finished.
        self.assertEqual(opened, [published.with_name("gpu-sp-3-1.pt.gz.partial")])
        self.assertEqual([path.name for path in published.parent.iterdir()], [published.name])
        self.assertEqual((result["exit"], result["shard"], result["gpu"], result["shard_bytes"]),
                         (0, published.name, "H100", published.stat().st_size))
        self.assertFalse((self.root / "tmp/selfplay-3").exists(), "the container's own copy is gone")

        actor = self.container("selfplay_gpu", results=[(1, "gpu: H100")], on_run=play)
        result = actor("a.pt", 8, "6x7c4chaos", 3)
        self.assertEqual((result["exit"], result["shard"], result["err"]), (1, None, "its last words"))
        self.assertNotIn("commit", self.events, "a failed run publishes nothing")

    def test_a_measurement_reads_the_checkpoint_and_corpus_it_names(self):
        measure = self.container("measure", results=[(0, "blunders")])
        result = measure(" big7.pt ", sims=5, positions=99, exact_subdir="exact/v9", q_seed=False)
        self.assertEqual(self.events, ["reload", ["python", "-m", "neural.search_quality", f"{self.tables}/models/big7.pt",
                                                  f"{self.tables}/exact/v9", "5", "99"]])
        self.assertEqual((self.options["env"]["MCTS_Q_SEED"], result["out"]), ("0", "blunders"))
        for name in ("", "a.pt,b.pt"):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "one checkpoint"):
                measure(name)

    def test_a_gpu_test_finds_its_checkpoint_on_the_volume(self):
        run = self.container("gpu_test", results=[(0, "ok")])
        run("test_gpu_mcts", "models/a.pt cuda 32")
        self.assertEqual(self.events, ["reload", ["python", "-m", "neural.test_gpu_mcts", f"{self.tables}/models/a.pt",
                                                  "cuda", "32"]])


if __name__ == "__main__":
    unittest.main()
