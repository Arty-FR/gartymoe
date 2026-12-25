import struct
import unittest

import numpy as np

from expert_profiler import learn
from expert_profiler.activity import DECODE, Activity
from expert_profiler.placement import Target

from .test_core import MODEL, TempCase


def session(rng, hot, n_pass=200):
    """Each pass uses two experts among the hot ones."""
    used = np.zeros((n_pass, 2, 16), bool)
    for p in range(n_pass):
        for il in range(2):
            used[p, il, rng.choice(hot, 2, replace=False)] = True
    counts = np.zeros((2, 2, 16), np.uint64)
    counts[DECODE] = used.sum(0)
    return Activity(MODEL, counts, np.packbits(used, axis=2, bitorder="little"), np.full(n_pass, DECODE, np.uint8), np.ones(n_pass, np.uint16), np.zeros(n_pass, np.uint32), {"passes": n_pass})


def record(n_pass):
    """File of the engine: 3 layers, 16 experts."""
    out = b"MOETRACE" + struct.pack("<4I", 1, 3, 16, 0)
    for p in range(n_pass):
        body = struct.pack("<4HiI", 0, 1, 1, 2, p, p) + b"".join(struct.pack("<5H", il, 1, 2, 4, 5) for il in range(2))
        out += struct.pack("<I", len(body)) + body
    return out


class Learn(TempCase):
    def test_gather(self):
        folder = learn.folder_of(self.dir, MODEL)
        env = learn.recording(folder)
        self.assertEqual(env["LLAMA_EXPERT_TRACE_EVERY"], "16")
        (folder / "100-99999991.bin").write_bytes(record(50))
        (folder / "101-99999992.bin").write_bytes(record(3))  # too short
        (folder / "102-99999993.bin").write_bytes(b"")
        (folder / "103-99999994.bin").write_bytes(record(40)[:-5])  # the server was stopped while writing
        self.assertEqual(learn.gather(folder, MODEL, lambda _: None), 2)
        self.assertEqual(sorted(f.name for f in folder.iterdir()), ["100-99999991.npz", "103-99999994.npz"])
        found = learn.sessions(folder, MODEL)
        self.assertEqual([a.meta["passes"] for a in found], [50, 39])
        self.assertEqual(found[0].counts[DECODE][0, 4], 50)
        self.assertEqual(learn.sessions(folder, {**MODEL, "fingerprint": "other"}), [])
        learn.forget(folder)
        self.assertEqual(list(folder.iterdir()), [])

    def test_choose(self):
        rng, size = np.random.default_rng(0), np.full(2, 2.0**20)
        targets = [Target("CUDA0", 8, 0.05, 0.006), Target("CPU", 64, 0.08, 0.06)]  # 4 experts per layer on the GPU
        general = session(rng, range(16))
        _, name, gains = learn.choose([session(rng, [1, 5, 9, 12]) for _ in range(6)], general, size, [targets])
        self.assertNotEqual(name, "general")
        self.assertGreater(gains[0], 1.5)
        self.assertIsNone(learn.choose([general] * 4, general, size, [targets]))
        # the habits changed: the recent sessions refuse the placement of the old ones
        old = [session(rng, [1, 5, 9, 12]) for _ in range(8)] + [session(rng, [0, 2, 3, 4]) for _ in range(2)]
        recent = session(rng, [0, 2, 3, 4])
        activity, name, gains = learn.choose(old, recent, size, [targets])
        self.assertEqual((name, gains), ("general", [1.0]))
        self.assertIs(activity, recent)


if __name__ == "__main__":
    unittest.main()
