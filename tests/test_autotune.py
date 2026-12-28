import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from gartymoe import autotune, hardware, session
from gartymoe.autotune import Candidate, Goals, Result, Tuner, choose, pareto
from gartymoe.config import Config
from gartymoe.gguf import read_model
from gartymoe.hardware import Device
from gartymoe.memory import Usage
from tests.test_core import activity, moe_tensors, write_gguf


class FakeTuner(Tuner):
    """A machine with a known speed: the best settings are draft 2, 4 threads, and the context costs experts."""
    real_limit = 10_000  # MiB of experts that really fit on the GPU

    def dense(self, c):
        return {"CUDA0": Usage(100, c.context // 1024, c.ubatch)}

    def run(self, k, r, log):
        c = r.candidate
        if r.experts_mib["CUDA0"] > self.real_limit:
            log.write_text("allocating on device 0: cudaMalloc failed: out of memory", encoding="utf-8")
            raise session.SessionError("arret")
        r.speed = 60 - 5 * abs(c.draft - 2) - abs(c.threads - 4) - 0.02 * r.experts_mib.get("CPU", 0) - 0.1 * r.experts_mib.get("RPC0", 0)


class Autotune(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        path = self.dir / "m.gguf"
        # 2 main layers and 1 MTP layer, 16 experts of 6 MiB each
        tensors = [(n, (1024, 2048, 16), t) for n, _, t in moe_tensors(range(3), 16)]
        write_gguf(path, "qwen4exp", tensors, {"block_count": 3, "nextn_predict_layers": 1, "expert_count": 16, "expert_used_count": 2, "context_length": 1048576})
        self.model = read_model(path)
        self.activity = activity()

    def tuner(self, free=1000, ram=20000, rpc=True, cls=FakeTuner, **goals):
        devices = [Device("CUDA0", "gpu", "gpu", 2000, free), Device("RPC0", "rpc", "rpc", 6000, 5500), Device("CPU", "cpu", "cpu", 32000, ram)]
        base = Config("server", ["-m", str(self.model.path), "--device", "CUDA0,RPC0", "--rpc", "h:1", "-ub", "512"])
        return cls(base, self.model, devices, self.activity, Goals(use_rpc=rpc, vram_margin_mib=0, ram_reserve_mib=0, **goals), self.dir / "out", progress=lambda _: None)

    def test_front_and_choice(self):
        rs = [Result(Candidate(c), "ok", s) for c, s in ((100, 50), (200, 48), (400, 30), (300, 20), (100, 40))] + [Result(Candidate(999), "crash", 99)]
        self.assertEqual([(r.candidate.context, r.speed) for r in pareto(rs)], [(100, 50), (200, 48), (400, 30)])
        self.assertEqual(choose(rs, Goals(balance=0)).speed, 50)
        self.assertEqual(choose(rs, Goals(balance=1)).candidate.context, 400)
        self.assertEqual(choose(rs, Goals(balance=1, min_speed=45)).candidate.context, 200)
        self.assertEqual(choose(rs, Goals(balance=0, min_context=150)).candidate.context, 200)
        self.assertIsNone(choose(rs, Goals(min_speed=60)))

    def test_cursor(self):
        rs = [Result(Candidate(c), "ok", s) for c, s in ((262144, 69.2), (655360, 65.1), (786432, 58.2), (1048576, 46.6))]  # measured
        self.assertEqual([choose(rs, Goals(balance=b)).candidate.context for b in (0, 0.5, 1)], [262144, 655360, 1048576])
        same = [Result(Candidate(c), "ok", s) for c, s in ((131072, 67.5), (196608, 67.45), (262144, 67.4))]  # measured, a model that fits on one GPU
        self.assertEqual([choose(same, Goals(balance=b)).candidate.context for b in (0, 0.3, 1)], [131072, 262144, 262144])

    def test_noise_is_not_a_gain(self):
        class Noisy(FakeTuner):
            def run(self, k, r, log):
                r.speed = 60 + (1 if r.candidate.draft == 3 else 0)
        t = self.tuner(cls=Noisy, level="approfondi")
        self.assertEqual({r.candidate.draft for r in t.search() if r.candidate.threads != 4}, {2})

    def test_quick_search_explores_contexts(self):
        rs = self.tuner(level="rapide").search()
        self.assertEqual(len({r.candidate.context for r in rs}), len(rs))

    def test_memory_plan(self):
        t = self.tuner()
        _, plan, stats = t.prepare(Candidate(262144, 32))
        self.assertNotIn("RPC0", plan.devices)  # the system memory is enough
        self.assertLessEqual(stats["experts_mib"]["CUDA0"], 1000 - 100 - 256 - 32)
        small = t.prepare(Candidate(786432, 32))[2]
        self.assertLess(small["experts_mib"]["CUDA0"], stats["experts_mib"]["CUDA0"])
        with self.assertRaises(autotune.PlacementError):
            t.targets(Candidate(1048576, 32))
        self.assertNotIn(1048576, t.contexts())

    def test_remote_only_without_ram(self):
        k, plan, stats = self.tuner(free=400, ram=50).prepare(Candidate(262144, 32))
        self.assertIn("RPC0", plan.devices)
        self.assertLess(k.args.index("--rpc"), k.args.index("--device"))
        self.assertEqual(sum(stats["experts_mib"].values()), round(self.tuner().total_mib))
        with self.assertRaises(autotune.PlacementError):
            self.tuner(free=400, ram=50, rpc=False).prepare(Candidate(262144, 32))

    def test_search(self):
        for level in autotune.LEVELS:
            t = self.tuner(level=level, balance=0.0)
            rs = t.search()
            self.assertLessEqual(t.measured, autotune.LEVELS[level][0])
            best = choose(rs, t.goals)
            self.assertEqual((best.candidate.draft, best.candidate.threads), (2, 4))
            self.assertGreaterEqual(len({r.candidate.context for r in rs}), 2)
            again = self.tuner(level=level, balance=0.0)
            again.search()
            self.assertEqual(again.measured, 0)  # known results are used again

    def test_update_keeps_results(self):
        """An update with the same engine keeps the results, and their launchers start the engine of the new version."""
        old = self.tuner(level="rapide")
        folders = [old.folder / name for name in ("0.1", "0.2", "0.3")]
        for i, f in enumerate(folders):
            f.mkdir()
            (f / "llama-server.exe").write_bytes(b"server")
            (f / "llama.dll").write_bytes(b"other" if i == 2 else b"same")
            os.utime(f / "llama.dll", (1000 * (i + 1),) * 2)
        paths = []
        for i, f in enumerate(folders):
            t = self.tuner(level="rapide")
            t.base.server = str(f / "llama-server.exe")
            t.store = autotune.Store(t.folder, t.model, t.devices, t.base.server)
            paths.append(t.store.path)
            rs = t.search()
            self.assertEqual(t.measured == 0, i == 1)
            for r in rs:
                if r.launcher:
                    self.assertIn(str(f), Path(r.launcher).read_text(encoding="utf-8"))
        self.assertEqual(paths[0], paths[1])
        self.assertNotEqual(paths[1], paths[2])

    def test_known(self):
        """What another PC can start: the fastest of each context, only if its files are still there and are the ones of this model."""
        t = self.tuner(level="rapide")
        rs = [r for r in t.search() if r.ok]
        found = autotune.known(t.folder)
        self.assertEqual({x["context"]: x["speed"] for x in found}, {c: max(r.speed for r in rs if r.candidate.context == c) for c in {r.candidate.context for r in rs}})
        self.assertTrue(all(t.model.fingerprint[:8] in x["saved"] for x in found))  # not shared with another model
        saved = Path(found[0]["saved"])
        k = Config.load(saved)
        k.set("-m", str(saved))
        k.save(saved)
        r = next(r for r in rs if Path(r.launcher).with_suffix(".config.json") == saved)
        self.assertFalse(t.relocate(r))  # written by another model: measured again
        self.assertNotIn(str(saved), [x["saved"] for x in autotune.known(t.folder)])
        k.set("-m", "missing.gguf")
        k.save(saved)
        self.assertNotIn(str(saved), [x["saved"] for x in autotune.known(t.folder)])

    def test_load(self):
        text = "NVIDIA RTX, 100, 12288, 7, 41, 30.6\nOld card, 5, 100, [N/A], 40, [Not Supported]\nError\n"
        self.assertEqual(hardware.parse_load(text), [{"name": "NVIDIA RTX", "used": 100, "total": 12288, "load": 7, "temperature": 41, "watts": 31},
                                                     {"name": "Old card", "used": 5, "total": 100, "load": None, "temperature": 40, "watts": None}])
        self.assertGreater(hardware.Monitor().read()["ram_total"], 100)

    def test_allocation_failure(self):
        class Tight(FakeTuner):
            real_limit = 150
        t = self.tuner(cls=Tight)
        r = t.measure(Candidate(262144, 32))
        self.assertTrue(r.ok or r.status == "memory")
        self.assertGreater(t.shrink["CUDA0"], 0)

    def test_fast_reading(self):
        """The large batches change the launcher, and a smaller one is used when they do not fit."""
        t = self.tuner(free=3000)
        self.assertEqual(t.largest(Candidate(262144)).ubatch, 512)
        self.assertEqual(self.tuner(free=620).largest(Candidate(262144)).ubatch, 256)
        self.assertEqual(self.tuner().largest(Candidate(786432)).ubatch, 128)
        with self.assertRaises(autotune.PlacementError):
            self.tuner().largest(Candidate(1048576))
        t = self.tuner(free=700)
        fast, plan, _ = t.prepare(Candidate(65536, 512))
        slow, _, _ = self.tuner(free=300).prepare(Candidate(65536, 32))
        self.assertIn("CPU", plan.devices)
        self.assertEqual((fast.env.get("LLAMA_QSA_CHUNK"), "--no-op-offload" in fast.args, fast.get("--spec-draft-n-ubatch")), ("32", False, "32"))
        self.assertEqual((slow.env.get("LLAMA_QSA_CHUNK"), "--no-op-offload" in slow.args), (None, True))
        # the remote experts only work with the small batches
        self.assertEqual(self.tuner(free=900, ram=30).largest(Candidate(262144)).ubatch, 32)

    def test_reading_counts(self):
        """A little less speed for a much faster reading, but the front keeps the speed of the writing."""
        fast, slow = Result(Candidate(100, 512), "ok", 58, prompt_speed=700), Result(Candidate(100, 32), "ok", 60, prompt_speed=400)
        self.assertEqual(pareto([slow, fast]), [fast])
        far = Result(Candidate(200, 512), "ok", 50, prompt_speed=100)
        self.assertEqual(pareto([slow, far, fast]), [fast, far])
        self.assertGreater(len(autotune.reading_text(4096)), 12000)

    def test_limits(self):
        t = self.tuner(vram_limit_mib={"CUDA0": 450})
        self.assertLessEqual(t.targets(Candidate(262144, 32))[0].budget_mib, 450 - 388)
        with self.assertRaises(autotune.AutotuneError):
            self.tuner(balance=2)
        with self.assertRaises(autotune.AutotuneError):
            self.tuner(min_context=1048576).search()



if __name__ == "__main__":
    unittest.main()
