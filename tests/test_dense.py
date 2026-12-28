import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gartymoe import autotune, session
from gartymoe.autotune import Candidate, Goals, choose
from gartymoe.dense import DenseTuner
from gartymoe.gguf import read_model
from gartymoe.hardware import Device
from gartymoe.memory import Usage
from tests.test_core import write_gguf

N = 20  # layers, the last one for MTP


def fake_estimate(k):
    """100 MiB for each layer and for the output, 10 MiB of context for each layer and 32768 tokens, and what the batch takes."""
    split, context, batch = [int(x) for x in k.get("--tensor-split").split(",")], int(k.get("--ctx-size")) / 32768, int(k.get("--ubatch-size"))
    assert int(k.get("-ngl")) == sum(split) and len(split) == len(k.get("--device").split(","))
    out = {d: Usage(100 * n, round(10 * n * context), batch) for d, n in zip(k.get("--device").split(","), split)}
    cpu = N + 1 - sum(split)
    return {**out, "Host": Usage(100 * cpu, round(10 * cpu * context), 50)}


class Dense(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.estimate = mock.patch("gartymoe.dense.estimate", side_effect=fake_estimate).start()
        mock.patch("gartymoe.autotune.free_port", return_value=8080).start()  # slow on Windows
        self.addCleanup(mock.patch.stopall)
        tensors = [("token_embd.weight", (64, 32), 0)] + [(f"blk.{i}.ffn_up.weight", (64, 32), 0) for i in range(N)]
        write_gguf(self.dir / "m.gguf", "qwen35", tensors, {"block_count": N, "nextn_predict_layers": 1, "context_length": 262144})
        self.model = read_model(self.dir / "m.gguf")
        self.model.size = 100 * (N + 1) << 20

    def tuner(self, *free, ram=20000, **goals):
        devices = [Device(f"CUDA{i}", "g", "gpu", 24000, f) for i, f in enumerate(free)] + [Device("CPU", "cpu", "cpu", 32000, ram)]
        base = autotune.base_config("server", self.model, devices, "h:1")
        return DenseTuner(base, self.model, devices, Goals(**{"vram_margin_mib": 0, "ram_reserve_mib": 0, **goals}), self.dir / "out", progress=lambda _: None)

    def test_one_card_when_it_is_enough(self):
        t = self.tuner(9000, 9000)
        k, _, stats = t.prepare(Candidate(32768, 512, 3))
        self.assertEqual((k.get("--device"), k.get("-ngl"), k.get("--rpc")), ("CUDA0", "21", ""))
        self.assertEqual(stats["layers_used_per_pass"], {"CUDA0": 20})
        self.assertEqual((k.get("--spec-draft-n-ubatch"), k.get("--fit"), k.get("-ctk")), ("512", "off", "q8_0"))
        self.assertNotIn("LLAMA_QSA_CHUNK", k.env)
        self.assertLessEqual(self.estimate.call_count, 3)

    def test_split(self):
        """The first card gets all that it can hold, never more than the limit."""
        t = self.tuner(2000, 2000)
        found = t.layout(Candidate(65536, 512, 3))
        self.assertEqual((found.counts, found.cpu), ((12, 9), 0))  # (2000 - 512) / 120
        t.shrink["CUDA0"] = 300
        self.assertEqual(t.layout(Candidate(65536, 512, 3)).counts, (9, 12))
        t = self.tuner(2000, 2000, vram_limit_mib={"CUDA0": 1000}, vram_margin_mib=100)
        self.assertEqual(t.layout(Candidate(65536, 512, 3)).counts[0], 3)

    def test_smaller_batch_before_system_memory(self):
        t = self.tuner(1800, 1800)
        self.assertEqual(t.largest(Candidate(32768, 512, 3)).ubatch, 512)
        self.assertEqual(t.largest(Candidate(131072, 512, 3)).ubatch, 256)
        c = t.largest(Candidate(262144, 512, 3))  # some layers go to the system memory anyway
        self.assertEqual((c.ubatch, t.layout(c).cpu > 0, c.threads), (512, True, max(4, (os.cpu_count() or 2) // 2)))
        self.assertEqual(t.largest(Candidate(32768, 512, 3)).threads, 4)
        self.assertIn("CPU", t.prepare(c)[2]["layers_used_per_pass"])
        with self.assertRaises(autotune.PlacementError):
            self.tuner(1800, 1800, ram=3000).largest(Candidate(262144, 512, 3))
        with self.assertRaises(autotune.PlacementError):
            self.tuner(300).layout(Candidate(262144, 512, 3))

    def test_largest_whole_context(self):
        """The largest context without a layer in system memory is measured even if it is not a usual one."""
        t = self.tuner(1800, 1800)
        found = t.contexts()
        self.assertIn(t.whole, found)
        self.assertNotIn(t.whole, autotune.CONTEXTS)
        self.assertFalse(t.layout(t.largest(Candidate(t.whole, 512, 3))).cpu)
        self.assertTrue(t.layout(Candidate(t.whole + 8192, 128, 3)).cpu)
        self.assertNotIn(t.whole, self.tuner(1800, 1800, max_context=65536).contexts()[:-1])

    def test_search(self):
        def run(tuner, k, r, log):
            if r.candidate.context == 32768:
                raise session.SessionError("arret")
            r.speed = 60 - 2 * abs(r.candidate.draft - 4) - math.log2(r.candidate.context / 32768) - 2 * r.layers_used.get("CPU", 0)
        with mock.patch.object(DenseTuner, "run", run):
            for level in autotune.LEVELS:
                t = self.tuner(1800, 1800, level=level, balance=0.5)
                rs = t.search()
                self.assertLessEqual(t.measured, autotune.LEVELS[level][0])
                self.assertIn(t.whole, {r.candidate.context for r in rs})
                best = choose(rs, t.goals)
                self.assertNotIn("CPU", best.layers_used)
                self.assertEqual(best.experts_mib, {})
                if level != "rapide":
                    self.assertEqual(best.candidate.draft, 4)
                again = self.tuner(1800, 1800, level=level, balance=0.5)
                again.base.args = t.base.args
                again.search()
                self.assertEqual(again.measured, 0)

    def test_without_mtp(self):
        write_gguf(self.dir / "s.gguf", "llama", [("token_embd.weight", (64, 32), 0), ("blk.0.ffn_up.weight", (64, 32), 0)], {"block_count": 1, "context_length": 32768})
        self.model = read_model(self.dir / "s.gguf")
        with mock.patch("gartymoe.dense.estimate", return_value={"CUDA0": Usage(10, 10, 10)}):
            t = self.tuner(1000)
            k, _, _ = t.prepare(t.largest(t.candidate(32768)))
            self.assertEqual((k.get("--spec-type"), k.get("-ctkd")), ("", ""))
            self.assertEqual(t.steps(t.candidate(32768))["draft"], ())


if __name__ == "__main__":
    unittest.main()
