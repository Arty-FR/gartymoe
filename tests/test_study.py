import itertools
import unittest

import numpy as np

from expert_profiler import study
from expert_profiler.activity import DECODE, Activity
from expert_profiler.placement import Target
from tests.test_core import MODEL


def data(effect, seed=0, n_expert=128, passes=60):
    """The language moves the use of the experts by `effect`, the topic has no effect."""
    rng = np.random.default_rng(seed)
    items = [{"language": l, "topic": t, "activity": a} for l, t, a in itertools.product(("fr", "en", "zh"), ("t1", "t2", "t3"), ("a1", "a2"))]
    base = rng.gumbel(size=(2, n_expert))
    shift = {l: rng.normal(size=(2, n_expert)) * effect for l in ("fr", "en", "zh")}
    used = np.zeros((len(items) * passes, 2, n_expert), bool)
    for g, item in enumerate(items):
        for p in range(passes):
            score = base + shift[item["language"]] + rng.gumbel(size=(2, n_expert))
            np.put_along_axis(used[g * passes + p], np.argsort(-score, 1)[:, :8], True, 1)
    n = len(used)
    counts = np.zeros((2, 2, n_expert), np.uint64)
    counts[DECODE] = used.sum(0)
    model = {**MODEL, "n_expert": n_expert}
    a = Activity(model, counts, np.packbits(used, axis=2, bitorder="little"), np.full(n, DECODE, np.uint8), np.ones(n, np.uint16), np.repeat(np.arange(len(items)), passes).astype(np.uint32), {})
    return a, {"name": "t", "factors": ["language", "topic", "activity"], "items": items}


class Study(unittest.TestCase):
    def test_files(self):
        for name, n in (("langues", 80), ("programmation", 40)):
            d = study.load(name)
            self.assertEqual(len(d["items"]), n)
            cells = {tuple(i[f] for f in d["factors"]) for i in d["items"]}
            self.assertEqual(len(cells), n)  # full factorial, one prompt per cell
            self.assertEqual(n, np.prod([len({i[f] for i in d["items"]}) for f in d["factors"]]))

    def test_effect_found(self):
        a, s = data(1.0)
        size = np.full(2, 2.0**20)
        r = study.analyse(a, s, [Target("G", 100, .05, .006), Target("CPU", 1000, .04, .05)], size, permutations=99)
        self.assertLess(r["effects"]["language"]["p"], 0.05)
        self.assertGreater(r["effects"]["language"]["share"], 3 * r["effects"]["language"]["chance"])
        self.assertGreater(r["effects"]["topic"]["p"], 0.05)
        self.assertGreater(r["pairs"]["fr-en"]["divergence"], 2 * r["noise"]["fr"]["divergence"])
        self.assertLess(r["pairs"]["fr-en"]["overlap"], r["noise"]["fr"]["overlap"])
        self.assertLess(r["placement"]["fr"]["specialised"], r["placement"]["fr"]["other"])

    def test_no_effect(self):
        p = []
        for seed in range(8):  # one draw out of 20 is below 0.05 by chance
            a, s = data(0.0, seed, passes=30)
            r = study.analyse(a, s, permutations=99)
            p.append(r["effects"]["language"]["p"])
        self.assertLessEqual(sum(x <= 0.05 for x in p), 2)
        self.assertGreater(np.median(p), 0.1)
        self.assertAlmostEqual(r["pairs"]["fr-en"]["divergence"], r["noise"]["fr"]["divergence"], delta=0.04)


if __name__ == "__main__":
    unittest.main()
