import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from gartymoe import hardware
from gartymoe.activity import DECODE, PREFILL, Activity, ActivityError, merge, read_legacy_csv, read_trace
from gartymoe.autotune import neutral_activity, write_launcher
from gartymoe.config import Config
from gartymoe.gguf import GGML_TYPES, GGUFError, list_models, read_model, short_name
from gartymoe.placement import Plan, PlacementError, Target, build_plan, by_frequency, device_mib, evaluate, read_legacy_tiers

MODEL = {"arch": "qwen4exp", "name": "t", "fingerprint": "f", "n_layer": 3, "n_auxiliary": 1, "n_expert": 16, "n_expert_used": 2}


def gguf_string(s):
    return struct.pack("<Q", len(s.encode())) + s.encode()


def write_gguf(path, arch, tensors, kv, n_tensors=None, extra=None):
    """The weights, never read, are zeros. An empty arch gives the metadata of a file that is not the first of a split model."""
    meta = {**({"general.architecture": arch, "general.name": "test"} if arch else {}), **{f"{arch}.{k}": v for k, v in kv.items()}, **(extra or {})}
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors) if n_tensors is None else n_tensors, len(meta) + 1)
    for k, v in meta.items():
        out += gguf_string(k) + (struct.pack("<I", 8) + gguf_string(v) if isinstance(v, str) else struct.pack("<II", 4, v))
    tokens = [f"t{i}" for i in range(5000)]  # skipped array of strings
    out += gguf_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(map(gguf_string, tokens))
    offset = 0
    for name, shape, kind in tensors:
        out += gguf_string(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape) + struct.pack("<IQ", kind, offset)
        _, block, size = GGML_TYPES[kind]
        offset += (int(np.prod(shape)) // block * size + 31) // 32 * 32
    with open(path, "wb") as f:
        f.write(out)
        f.truncate((len(out) + 31) // 32 * 32 + offset)


def write_split(folder, name, parts, kv, total=None):
    """Same metadata as llama-gguf-split."""
    paths, total = [], sum(map(len, parts)) if total is None else total
    for i, tensors in enumerate(parts):
        paths.append(Path(folder) / f"{name}-{i + 1:05}-of-{len(parts):05}.gguf")
        write_gguf(paths[-1], "" if i else "qwen4exp", tensors, {} if i else kv, extra={"split.no": i, "split.count": len(parts), "split.tensors.count": total})
    return paths


def moe_tensors(layers, n_expert, kind=8):
    return [(f"blk.{i}.ffn_{p}_exps.weight", (64, 32, n_expert), kind) for i in layers for p in ("up", "gate", "down")]


def activity(seed=0, n_pass=200, n_expert=16, hot=4):
    """The first `hot` experts are frequent; expert `hot` and the next one are always used together in a few passes."""
    rng = np.random.default_rng(seed)
    used = np.zeros((n_pass, 2, n_expert), bool)
    for p in range(n_pass):
        for il in range(2):
            used[p, il, rng.choice(hot, 2, replace=False)] = True
            if rng.random() < 0.2:
                used[p, il, hot:hot + 2] = True
    counts = np.zeros((2, 2, n_expert), np.uint64)
    counts[DECODE] = used.sum(0)
    return Activity(MODEL, counts, np.packbits(used, axis=2, bitorder="little"), np.full(n_pass, DECODE, np.uint8), np.full(n_pass, 1, np.uint16),
                    (np.arange(n_pass) // 50).astype(np.uint32), {"name": "test"})


class TempCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class GGUF(TempCase):
    def test_moe(self):
        write_gguf(self.dir / "m.gguf", "qwen4exp", moe_tensors([1, 2, 3], 16), {"block_count": 4, "nextn_predict_layers": 1, "expert_count": 16, "expert_used_count": 2})
        m = read_model(self.dir / "m.gguf")
        self.assertEqual([layer.index for layer in m.main_layers], [1, 2])
        self.assertTrue(m.layers[-1].auxiliary)
        self.assertEqual(m.layers[0].expert_bytes, 3 * 64 * 32 // 32 * 34)
        self.assertIsNone(m.unsupported_reason())

    def test_dense_first_layers(self):
        write_gguf(self.dir / "d.gguf", "deepseek2", moe_tensors([1, 2], 16), {"block_count": 3, "expert_count": 16, "expert_used_count": 2})
        m = read_model(self.dir / "d.gguf")
        self.assertIsNone(m.unsupported_reason())
        self.assertIn("deepseek2", m.caution())
        self.assertEqual([n > 0 for n in m.expert_sizes], [False, True, True])
        size, a = np.array(m.expert_sizes, float), neutral_activity(m)
        self.assertFalse(a.usage()[:, 0].any())
        half = size.sum() * 8 / 2**20
        plan = build_plan(a, size, [Target("CUDA0", half, 0.05, 0.006), Target("CPU", half * 2, 0.08, 0.06)])
        self.assertEqual(plan.device.shape, (3, 16))
        self.assertTrue((plan.device[0] == 0).all())
        self.assertAlmostEqual(device_mib(plan.device, size, 2)[0], half, delta=half / 8)
        plan.export_engine(self.dir / "d.placement")
        self.assertEqual((self.dir / "d.placement").read_text().count("\nlayer,"), 3)

    def test_dense_and_unknown(self):
        tensors, kv = [("token_embd.weight", (64, 32), 0), ("blk.0.ffn_up.weight", (64, 32), 0)], {"block_count": 1, "context_length": 4096}
        write_gguf(self.dir / "d.gguf", "gemma3", tensors, kv)
        m = read_model(self.dir / "d.gguf")
        self.assertTrue(m.dense)
        self.assertIsNone(m.unsupported_reason())
        self.assertIn("dense", m.caution())
        # an embedding model, the vision part of another model, and a MoE model without its experts
        for arch, t, more in (("qwen3", tensors, {**kv, "pooling_type": 3}), ("bert", tensors, kv), ("clip", tensors[1:], {}), ("llama", tensors, {**kv, "expert_count": 8})):
            write_gguf(self.dir / "e.gguf", arch, t, more)
            m = read_model(self.dir / "e.gguf")
            self.assertFalse(m.dense)
            self.assertIn("expert" if "expert_count" in more else "n'est pas un modele", m.unsupported_reason())
        write_gguf(self.dir / "o.gguf", "llama", [(f"blk.0.ffn_{k}.{i}.weight", (64, 32), 0) for k in ("up", "gate", "down") for i in range(8)], {"block_count": 1, "expert_count": 8})
        self.assertIn("trop ancien", read_model(self.dir / "o.gguf").unsupported_reason())
        write_gguf(self.dir / "u.gguf", "mixtral-like", moe_tensors([0], 8), {"block_count": 1, "expert_count": 8})
        self.assertIn("non validee", read_model(self.dir / "u.gguf").unsupported_reason())

    KV = {"block_count": 12, "expert_count": 16, "expert_used_count": 2}

    def test_split_same_as_single(self):
        write_gguf(self.dir / "one.gguf", "qwen4exp", moe_tensors(range(12), 16), self.KV)
        one = read_model(self.dir / "one.gguf")
        paths = write_split(self.dir, "m", [moe_tensors([i], 16) for i in range(12)], self.KV)
        for p in (paths[0], paths[6], paths[-1]):  # any part can be selected
            m = read_model(p)
            self.assertEqual((m.path, m.files), (paths[0], paths))
            self.assertEqual((m.layers, m.size, m.fingerprint, m.n_expert), (one.layers, one.size, one.fingerprint, one.n_expert))
        self.assertEqual(list_models(self.dir), [paths[0], self.dir / "one.gguf"])

    def test_split_missing(self):
        paths = write_split(self.dir, "m", [moe_tensors([i], 16) for i in range(12)], self.KV)
        paths[0].unlink()
        paths[4].unlink()
        with self.assertRaisesRegex(GGUFError, "2 partie.*sur 12.*m-00001-of-00012.*m-00005-of-00012"):
            read_model(paths[7])
        self.assertEqual(list_models(self.dir), [paths[0]])

    def test_split_many_missing(self):
        write_gguf(self.dir / "m-00002-of-60000.gguf", "", [], {})
        with self.assertRaisesRegex(GGUFError, "59999 partie.* et 59994 autres"):
            read_model(self.dir / "m-00002-of-60000.gguf")

    def test_split_incompatible(self):
        a = write_split(self.dir, "a", [moe_tensors([0], 16), moe_tensors([1], 16)], self.KV)
        b = write_split(self.dir, "b", [moe_tensors([0], 16), moe_tensors([1], 16), moe_tensors([2], 16)], self.KV)
        original = a[1].read_bytes()
        a[1].write_bytes(b[1].read_bytes())  # part of a model in 3 files
        with self.assertRaisesRegex(GGUFError, "a-00002.*partie 2 sur 3"):
            read_model(a[0])
        a[1].write_bytes(a[0].read_bytes())  # same part twice
        with self.assertRaisesRegex(GGUFError, "a-00002.*partie 1 sur 2"):
            read_model(a[0])
        a[1].write_bytes(original[:-1])  # interrupted download
        with self.assertRaisesRegex(GGUFError, "a-00002.*incomplet"):
            read_model(a[0])
        c = write_split(self.dir, "c", [moe_tensors([0], 16), moe_tensors([1], 16)], self.KV, total=9)
        with self.assertRaisesRegex(GGUFError, "6 tenseurs trouves, 9 attendus"):
            read_model(c[0])
        d = write_split(self.dir, "d", [moe_tensors([0], 16), moe_tensors([0], 16)], self.KV)
        with self.assertRaisesRegex(GGUFError, "deja present"):
            read_model(d[0])
        renamed = self.dir / "renamed.gguf"
        renamed.write_bytes(b[1].read_bytes())
        with self.assertRaisesRegex(GGUFError, "partie 2 d'un modele en 3 fichiers"):
            read_model(renamed)

    def test_split_launch(self):
        paths = write_split(self.dir, "m x", [moe_tensors([i], 16) for i in range(3)], self.KV)
        for name in ("c.json", "c.bat"):
            c = Config("llama-server.exe", ["--model", str(paths[2]), "--device", "CUDA0"])
            c.save(self.dir / name) if name.endswith("json") else (self.dir / name).write_text(c.to_bat(), encoding="utf-8", newline="")
            c = Config.load(self.dir / name)
            self.assertEqual(c.get("-m"), str(paths[0]))
            self.assertIn(paths[0].name, c.to_bat())
            self.assertIn(paths[0].name, c.to_shell())
        paths[1].unlink()
        self.assertTrue(any("m x-00002-of-00003" in p for p in c.problems()))

    def test_invalid(self):
        (self.dir / "x.gguf").write_bytes(b"nope")
        with self.assertRaises(GGUFError):
            read_model(self.dir / "x.gguf")
        write_gguf(self.dir / "c.gguf", "qwen4exp", [], {"block_count": 1}, n_tensors=5)
        with self.assertRaisesRegex(GGUFError, "tronque"):
            read_model(self.dir / "c.gguf")


class Traces(TempCase):
    def record(self, first, layers, n_tokens=1, n_outputs=1):
        body = struct.pack("<4HiI", 0, n_tokens, n_outputs, len(layers), first, 0)
        for il, rows in layers.items():
            body += struct.pack("<3H", il, len(rows), len(rows[0])) + b"".join(struct.pack(f"<{len(r)}H", *r) for r in rows)
        return struct.pack("<I", len(body)) + body

    def test_binary(self):
        data = b"MOETRACE" + struct.pack("<4I", 1, 3, 16, 0)
        data += self.record(0, {0: [[1, 2]] * 5, 1: [[3, 4]]}, 5, 1)  # prompt: the last layer has one row
        data += self.record(5, {0: [[1, 5]], 1: [[3, 15]]})
        data += self.record(6, {2: [[7, 8]]})                         # MTP
        data += self.record(0, {0: [[9, 1]], 1: [[0, 1]]})            # second request
        (self.dir / "t").write_bytes(data + self.record(1, {0: [[1, 2]]})[:-3])  # cut
        a = read_trace(self.dir / "t", MODEL)
        self.assertEqual(a.counts[PREFILL, 0, 1], 5)
        self.assertEqual(a.counts[DECODE, 1, 15], 1)
        self.assertEqual(a.group.tolist(), [0, 0, 1])
        self.assertEqual(a.request_counts(1, 2)[DECODE, 0, 9], 1)
        self.assertEqual(a.meta["auxiliary_counts"][0][7], 1)
        self.assertTrue(a.usage()[0, 0, 5])
        with self.assertRaises(ActivityError):
            read_trace(self.dir / "t", {**MODEL, "n_expert": 32})

    def test_legacy_repeats(self):
        block = lambda il, ids: "".join(f"{il},{e},1\n" for e in ids)
        text = "layer,expert,count\n"
        for ids in ([1, 2], [2, 9]):
            for il in (0, 1):
                text += block(il, ids) * 3
            text += block(2, ids)
        (self.dir / "t.csv").write_text(text)
        a = read_legacy_csv(self.dir / "t.csv", MODEL)
        self.assertEqual(a.meta["passes"], 2)
        self.assertEqual(int(a.counts.sum()), 8)

    def test_save_and_merge(self):
        a = activity()
        a.save(self.dir / "a.npz")
        b = Activity.load(self.dir / "a.npz")
        np.testing.assert_array_equal(a.usage(), b.usage())
        m = merge([(a, 3), (activity(1), 1)])
        self.assertAlmostEqual(np.mean(m.group < 4), 0.75, delta=0.02)
        with self.assertRaises(ActivityError):
            merge([(a, 1), (Activity(**{**a.__dict__, "model": {**MODEL, "fingerprint": "g"}}), 1)])
        (self.dir / "b.npz").write_bytes(b"x")
        with self.assertRaises(ActivityError):
            Activity.load(self.dir / "b.npz")


class Placement(TempCase):
    size = np.array([2.0**20, 2.0**20])

    def test_budget_and_result(self):
        a = activity()
        targets = [Target("CUDA0", 8, .03, .006), Target("CPU", 100, .1, .06)]
        plan = build_plan(a, self.size, targets)
        self.assertLessEqual((plan.device == 0).sum(), 8)
        self.assertTrue((plan.device[:, :4] == 0).all())
        old = evaluate(by_frequency(a, self.size, targets), a.usage(), targets)["estimated_ms"]
        self.assertLessEqual(evaluate(plan.device, a.usage(), targets)["estimated_ms"], old + 1e-6)

    def test_variable_sizes(self):
        a = activity()
        a.used[:, 1] = np.packbits(np.eye(16, dtype=bool)[0], bitorder="little")  # layer 1 needs one expert only
        a.counts[DECODE, 1] = 0
        a.counts[DECODE, 1, 0] = 200
        plan = build_plan(a, self.size, [Target("CUDA0", 7, .03, .006), Target("CPU", 100, .1, .06)])
        self.assertTrue((plan.device[0, :6] == 0).all())
        self.assertEqual(plan.device[1, 0], 0)

    def test_too_small(self):
        with self.assertRaises(PlacementError):
            build_plan(activity(), self.size, [Target("CUDA0", 4, .03, .006), Target("CPU", 4, .1, .06)])

    def test_files(self):
        plan = build_plan(activity(), self.size, [Target("CUDA0", 8, .03, .006), Target("CPU", 100, .1, .06)])
        plan.save(self.dir / "p.json")
        again = Plan.load(self.dir / "p.json")
        np.testing.assert_array_equal(plan.device, again.device)
        again.export_engine(self.dir / "p.placement")
        lines = (self.dir / "p.placement").read_text().splitlines()
        self.assertEqual(lines[:3], ["moe-placement,1", "model,qwen4exp,3,16", "devices,CUDA0,CPU"])
        self.assertEqual(len(lines[3].split(",")), 18)
        again.device[0, 0] = 5
        with self.assertRaises(PlacementError):
            again.export_engine(self.dir / "bad")

    def test_legacy_tiers(self):
        rows = [f"{il},{e},{e + 1},0,0" for il in range(2) for e in range(16)]
        (self.dir / "t.csv").write_text("layer,expert,rank,tier,count\n" + "\n".join(rows))
        plan = read_legacy_tiers(self.dir / "t.csv", MODEL, [8, 6, 2], ["CUDA0", "CUDA1", "RPC0"])
        self.assertEqual(np.bincount(plan.device[0]).tolist(), [8, 6, 2])
        self.assertEqual(plan.device[0, [7, 8, 13, 14]].tolist(), [0, 1, 1, 2])


class Launch(TempCase):
    BAT = ('@echo off\r\ncd /d "C:\\dir a" || goto :error\r\nset "LLAMA_EXPERT_TIERS=C:\\x y.csv"\r\nset "OTHER=1"\r\n'
           '"C:\\dir a\\llama-server.exe" ^\r\n-m "C:\\m 1.gguf" ^\r\n--rpc 10.0.0.1:1 --device "CUDA0,CUDA1,RPC0" --tensor-split "60,40,0" ^\r\n'
           '-ot "a=CPU,^b$=CUDA0" --unknown-option 7\r\npause\r\n')

    def config(self):
        (self.dir / "s.bat").write_bytes(self.BAT.encode())
        return Config.load(self.dir / "s.bat")

    def test_read(self):
        c = self.config()
        self.assertEqual(c.cwd, "C:\\dir a")
        self.assertEqual(c.server, "C:\\dir a\\llama-server.exe")
        self.assertEqual(c.get("--model"), "C:\\m 1.gguf")
        self.assertEqual(c.get("-ot"), "a=CPU,^b$=CUDA0")
        self.assertEqual(c.get("--unknown-option"), "7")
        self.assertEqual(c.env, {"LLAMA_EXPERT_TIERS": "C:\\x y.csv"})

    def test_round_trip(self):
        c = self.config()
        (self.dir / "o.bat").write_text(c.to_bat(), newline="")
        self.assertEqual(Config.load(self.dir / "o.bat"), c)
        c.save(self.dir / "o.json")
        self.assertEqual(Config.load(self.dir / "o.json"), c)

    def test_access(self):
        """The address of the launchers of both systems changes, and the application measures without a key."""
        c = self.config()
        c.args += ["--api-key", "old", "--host", "10.0.0.1"]
        c.env["LLAMA_API_KEY"] = "old"
        c.close_access()
        self.assertEqual((c.get("--host"), c.get("--api-key"), c.env.get("LLAMA_API_KEY")), ("127.0.0.1", "", None))
        for name, text in (("a.bat", c.to_bat()), ("a.sh", c.to_shell())):
            (self.dir / name).write_text(text, encoding="utf-8", newline="")
            out = write_launcher(SimpleNamespace(launcher=str(self.dir / name)), self.dir / ("o" + name), {"LLAMA_API_KEY": "k1"}, "0.0.0.0", 9123).read_text(encoding="utf-8")
            self.assertRegex(out, r"--port[\s\\^]+9123\s")
            self.assertRegex(out, r"--host[\s\\^]+0\.0\.0\.0\s")
            self.assertNotIn("127.0.0.1", out)
            self.assertIn("LLAMA_API_KEY=k1", out)
        opened = Config.load(self.dir / "oa.bat")
        self.assertEqual((opened.get("--host"), opened.env["LLAMA_API_KEY"]), ("0.0.0.0", "k1"))
        self.assertFalse([p for p in opened.problems() if "reseau" in p])
        opened.env.clear()
        self.assertTrue([p for p in opened.problems() if "reseau" in p])
        self.assertEqual(short_name(Path("a,b-IQ4_XS-00001-of-00002.gguf")), "a-b-IQ4_XS")

    def test_placement(self):
        c = self.config()
        c.use_placement("p", ["CUDA0", "CUDA1", "CPU"])
        self.assertEqual((c.get("--device"), c.get("--tensor-split"), c.get("--rpc")), ("CUDA0,CUDA1", "60,40", ""))
        self.assertIn("--no-op-offload", c.args)
        self.assertEqual(c.env, {"LLAMA_EXPERT_PLACEMENT": "p"})
        c = self.config()
        c.use_placement("p", ["CUDA1", "RPC0"])
        self.assertEqual((c.get("--tensor-split"), c.get("--rpc")), ("40,0", "10.0.0.1:1"))


class Hardware(unittest.TestCase):
    def test_match(self):
        devices = hardware.parse_devices("Available devices:\n  CUDA0: GPU B (16283 MiB, 15172 MiB free)\n  CUDA1: GPU A (12287 MiB, 11253 MiB free)\n  RPC0: 10.0.0.1:1 (6000 MiB, 5000 MiB free)\n")
        self.assertEqual([d.kind for d in devices], ["gpu", "gpu", "rpc"])
        hardware.attach_nvidia(devices, hardware.parse_nvidia_smi("GPU A, GPU-1, 04, 12288, 3, 2\nGPU B, GPU-2, 07, 16311, 4, 8\n"))
        self.assertEqual((devices[0].uuid, devices[1].link), ("GPU-2", "PCIe 3.0 x2"))
        hardware.attach_nvidia(devices[1:2], hardware.parse_nvidia_smi("GPU A, GPU-1, 04, 1, 3, 2\nGPU A, GPU-3, 05, 1, 3, 2\n"))
        self.assertIn("identiques", devices[1].note)


if __name__ == "__main__":
    unittest.main()
